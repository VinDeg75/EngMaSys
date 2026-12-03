from __future__ import annotations

import math
import random
from dataclasses import replace
from statistics import median
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from core.da_price_forecaster import DYNAMIC_PRICE_FORECAST_HOURS, DayAheadPriceForecaster
from core.forecasters import (
    OPEN_METEO_ARCHIVE_LAG_DAYS,
    OpenMeteoForecaster,
    TariffAdapter,
    quarter_hours,
    temperature_adjusted_pv_kw,
    timestamp_strings,
)
from core.learner import LoadLearner
from core.modbus_client import SolisModbusClient
from core.models import CycleResult, EMSConfig, ForecastData, PVForecastData, SystemState
from core.optimizer import optimize_schedule, self_use_schedule
from core.storage import EMSStorage

BRUSSELS = ZoneInfo("Europe/Brussels")
PRICE_FORECAST_HORIZON_HOURS = 72


class EMSEngine:
    def __init__(self, config: EMSConfig) -> None:
        config.validate()
        self.config = config
        self.storage = EMSStorage(config.database_path)
        self.learner = LoadLearner(self.storage)
        self.weather = OpenMeteoForecaster(config, self.storage)
        self.tariffs = TariffAdapter(config)
        self.da_price_forecaster = self._create_da_price_forecaster()

    def configure(self, config: EMSConfig) -> None:
        config.validate()
        self.config = config
        self.storage = EMSStorage(config.database_path)
        self.learner = LoadLearner(self.storage)
        self.weather = OpenMeteoForecaster(config, self.storage)
        self.tariffs = TariffAdapter(config)
        self.da_price_forecaster = self._create_da_price_forecaster()

    def _create_da_price_forecaster(self) -> DayAheadPriceForecaster:
        model_path = (
            None
            if str(self.config.database_path) == ":memory:"
            else self.storage.path.parent / "da_forecaster_model.json"
        )
        return DayAheadPriceForecaster(
            self.config,
            self.storage,
            model_path=model_path,
        )

    def _simulation(self, stamps: list[datetime]) -> tuple[list[float], list[float], list[float]]:
        seed = int(stamps[0].strftime("%Y%m%d"))
        rng = random.Random(seed)
        load, pv, prices = [], [], []
        for stamp in stamps:
            hour = stamp.hour + stamp.minute / 60
            base_load = 0.55 + (0.55 if 6.5 <= hour < 9 else 0) + (0.85 if 17 <= hour < 21 else 0)
            load.append(round(max(0.25, base_load + rng.uniform(-0.08, 0.08)), 3))
            solar = max(0.0, math.sin(math.pi * (hour - 6) / 14))
            ambient_temperature = self._simulation_air_temperature(stamp)
            pv.append(round(sum(
                temperature_adjusted_pv_kw(
                    float(string["peak_kw"]),
                    1000.0 * solar,
                    ambient_temperature,
                    self.config.pv_temperature_coefficient_pct_per_c,
                    self.config.pv_noct_c,
                    performance_ratio=0.82,
                )
                for string in self.config.pv_strings
            ), 3))
            price = 0.18 + 0.09 * math.sin((hour - 17) * math.pi / 12) + (0.08 if 17 <= hour < 21 else 0)
            prices.append(round(max(-0.05, price), 4))
        return load, pv, prices

    @staticmethod
    def _simulation_air_temperature(stamp: datetime) -> float:
        hour = stamp.hour + stamp.minute / 60
        seasonal = 12.0 + 8.0 * math.cos(2 * math.pi * (stamp.timetuple().tm_yday - 200) / 365)
        daily = 3.0 * math.sin(2 * math.pi * (hour - 9) / 24)
        return seasonal + daily

    def pv_five_day_forecast(self, hours: int = 120) -> PVForecastData:
        now = datetime.now(BRUSSELS)
        local_hour = now.replace(minute=0, second=0, microsecond=0)
        first_utc = local_hour.astimezone(timezone.utc)
        stamps = [
            (first_utc + timedelta(hours=index)).astimezone(BRUSSELS)
            for index in range(hours)
        ]
        if not self.config.offline_simulation:
            return self.weather.fetch_pv_forecast(local_hour, hours)
        _, pv_kw, _ = self._simulation(stamps)
        return PVForecastData(
            timestamps=timestamp_strings(stamps),
            pv_kw=pv_kw,
            temperature_c=[self._simulation_air_temperature(stamp) for stamp in stamps],
            source="Simulatie met synthetische luchttemperatuur",
        )

    def _forecast(
        self,
        stamps: list[datetime],
        observed_load_kw: float,
    ) -> tuple[ForecastData, list[str]]:
        labels = timestamp_strings(stamps)
        simulated_load, simulated_pv, simulated_prices = self._simulation(stamps)
        warnings: list[str] = []
        estimated_prices = [False] * len(stamps)
        price_available = [True] * len(stamps)
        tariff_formula = "agilior_online_v1"
        if self.config.offline_simulation:
            if self.config.da_price_forecast_enabled:
                warnings.append(
                    "DA-prijsforecaster is ingeschakeld maar offline-simulatie gebruikt "
                    "synthetische tarieven voor de optimizer."
                )
            loads, pv, supplier_prices = simulated_load, simulated_pv, simulated_prices
            temperature_c = [self._simulation_air_temperature(stamp) for stamp in stamps]
            export_prices = [self.config.feed_in_price_eur_kwh] * len(stamps)
            source = "simulation"
        else:
            loads = self.learner.predict(stamps, observed_load_kw)
            try:
                pv, temperature_c = self.weather.fetch_pv_and_temperature(stamps)
                pv_source = "Open-Meteo"
            except Exception as exc:
                previous = self.storage.load_forecast("latest")
                if (
                    previous is None
                    or previous.get("pv_configuration") != self._pv_cache_configuration()
                    or len(previous.get("pv_kw", [])) != len(stamps)
                ):
                    raise RuntimeError(f"Open-Meteo faalde en er is geen passende cache: {exc}") from exc
                pv = previous["pv_kw"]
                cached_temperature = previous.get("temperature_c", [])
                if len(cached_temperature) == len(stamps):
                    temperature_c = cached_temperature
                else:
                    temperature_c = [self._simulation_air_temperature(stamp) for stamp in stamps]
                    warnings.append(
                        "PV-cache bevat geen temperatuurreeks; synthetische temperatuur gebruikt "
                        "voor optionele verwarmingslast."
                    )
                pv_source = "PV-cache"
                warnings.append(f"Open-Meteo-fout; laatst bekende PV-voorspelling gebruikt: {exc}")
            if self.config.tariff_provider == "simulation":
                supplier_prices = simulated_prices
                export_prices = [self.config.feed_in_price_eur_kwh] * len(stamps)
                tariff_source = "simulatietarieven"
            elif self.config.tariff_provider == "energy_knights":
                used_da_forecast = False
                if self.config.da_price_forecast_enabled:
                    try:
                        da_rows = self.da_price_forecaster.get_72h_price_forecast(stamps)
                        if [row["timestamp"] for row in da_rows] != labels:
                            raise ValueError("DA-prijsprognose is niet op de horizon uitgelijnd")
                        blended_prices = [row["blended_eur_mwh"] for row in da_rows]
                        available_prices = [
                            float(price) for price in blended_prices if price is not None
                        ]
                        if not available_prices:
                            raise ValueError("DA-prijsraming bevat geen bekende prijswaarden")
                        neutral_belpex = median(available_prices)
                        belpex_prices = [
                            neutral_belpex if price is None else float(price)
                            for price in blended_prices
                        ]
                        supplier_prices, export_prices = (
                            self.tariffs.belpex_prices_to_energy_knights(belpex_prices)
                        )
                        estimated_prices = [
                            row["official_epex_eur_mwh"] is None
                            and row["predicted_eur_mwh"] is not None
                            for row in da_rows
                        ]
                        price_available = [
                            row.get("price_available", row["blended_eur_mwh"] is not None)
                            for row in da_rows
                        ]
                        tariff_source_prices = (
                            "Energy Knights Agilior Online + 48-uurs CWE-DA-prijsraming "
                            "+ gepubliceerde EPEX-prijzen"
                        )
                        if self.da_price_forecaster.last_forecast_warning:
                            warnings.append(
                                "Officiële prijsbron valt terug op lokale cache: "
                                f"{self.da_price_forecaster.last_forecast_warning}"
                            )
                        tariff_source = tariff_source_prices
                        tariff_formula = "da_trend_agilior_online_v1"
                        used_da_forecast = True
                    except Exception as exc:
                        warnings.append(
                            f"DA-prijsforecaster niet beschikbaar; bestaande prijsraming gebruikt: {exc}"
                        )
                if not used_da_forecast:
                    try:
                        (
                            supplier_prices,
                            export_prices,
                            estimated_prices,
                            estimate_method,
                            estimate_warnings,
                            price_available,
                        ) = (
                            self.tariffs.fetch_energy_knights_prices_with_estimates(
                                stamps,
                                forecast_d2=self.config.forecast_d2_prices_enabled,
                            )
                        )
                        warnings.extend(estimate_warnings)
                        tariff_source = (
                            "Energy Knights Agilior Online + Energy-Charts.info Belgische day-aheadprijzen"
                        )
                        if any(estimated_prices):
                            tariff_source += f" + {estimate_method}"
                    except Exception as exc:
                        previous = self.storage.load_forecast("latest")
                        expected_formulas = {"agilior_online_v1"}
                        if self.config.da_price_forecast_enabled:
                            expected_formulas.add("da_trend_agilior_online_v1")
                        if (
                            previous is None
                            or previous.get("tariff_provider") != "energy_knights"
                            or previous.get("tariff_formula") not in expected_formulas
                            or len(previous.get("import_price_eur_kwh", [])) != len(stamps)
                        ):
                            raise RuntimeError(f"Tariefprovider faalde en er is geen passende cache: {exc}") from exc
                        supplier_prices = previous["import_price_eur_kwh"]
                        export_prices = previous.get(
                            "export_price_eur_kwh",
                            [self.config.feed_in_price_eur_kwh] * len(stamps),
                        )
                        estimated_prices = previous.get("estimated_price", [False] * len(stamps))
                        price_available = previous.get("price_available", [True] * len(stamps))
                        tariff_source = "tariefcache"
                        warnings.append(f"Tarief-API-fout; laatst bekende tarieven gebruikt: {exc}")
            else:
                try:
                    supplier_prices = self.tariffs.fetch_import_prices(stamps)
                    export_prices = [self.config.feed_in_price_eur_kwh] * len(stamps)
                    tariff_source = self.config.tariff_provider
                except Exception as exc:
                    previous = self.storage.load_forecast("latest")
                    if (
                        previous is None
                        or previous.get("tariff_provider") != self.config.tariff_provider
                        or previous.get("tariff_url") != self.config.tariff_url
                        or len(previous.get("import_price_eur_kwh", [])) != len(stamps)
                    ):
                        raise RuntimeError(f"Tariefprovider faalde en er is geen passende cache: {exc}") from exc
                    supplier_prices = previous["import_price_eur_kwh"]
                    export_prices = previous.get(
                        "export_price_eur_kwh",
                        [self.config.feed_in_price_eur_kwh] * len(stamps),
                    )
                    tariff_source = "tariefcache"
                    warnings.append(f"Tarief-API-fout; laatst bekende tarieven gebruikt: {exc}")
            source = f"{pv_source} + {tariff_source}"
        base_loads = loads
        ev_load_kw = self._ev_load_profile(stamps)
        heating_load_kw = self._heating_load_profile(temperature_c)
        loads = [
            base + ev + heating
            for base, ev, heating in zip(base_loads, ev_load_kw, heating_load_kw)
        ]
        if self.config.ev_enabled:
            warnings.append(
                f"EV-laadbehoefte van {self.config.ev_daily_charge_kwh:.1f} kWh/dag "
                "is over het ingestelde laadvenster verdeeld."
            )
        if self.config.electric_heating_enabled:
            warnings.append(
                f"Elektrische verwarmingslast is toegevoegd op basis van buitentemperatuur "
                f"en setpoint {self.config.heating_setpoint_c:.1f} °C."
            )
        if (
            not self.config.offline_simulation
            and self.config.tariff_provider == "energy_knights"
            and not self.config.forecast_d2_prices_enabled
            and not self.config.da_price_forecast_enabled
        ):
            d2_start = stamps[0].astimezone(BRUSSELS).date() + timedelta(days=2)
            hidden_indices = [
                index
                for index, stamp in enumerate(stamps)
                if stamp.astimezone(BRUSSELS).date() >= d2_start
                and estimated_prices[index]
                and price_available[index]
            ]
            if hidden_indices:
                official_indices = [
                    index
                    for index, is_estimated in enumerate(estimated_prices)
                    if not is_estimated and price_available[index]
                ]
                reference_indices = official_indices or [
                    index for index, is_available in enumerate(price_available) if is_available
                ]
                neutral_import = median(
                    [supplier_prices[index] for index in reference_indices]
                ) if reference_indices else self.config.feed_in_price_eur_kwh
                neutral_export = median(
                    [export_prices[index] for index in reference_indices]
                ) if reference_indices else self.config.feed_in_price_eur_kwh
                for index in hidden_indices:
                    supplier_prices[index] = neutral_import
                    export_prices[index] = neutral_export
                    estimated_prices[index] = False
                    price_available[index] = False
                warnings.append(
                    "D+2-prijsprognose uitgeschakeld; gecachte D+2-ramingen zijn verborgen "
                    "en vervangen door een neutrale referentieprijs voor de optimizer."
                )
        forecast_cutoff = stamps[0] + timedelta(hours=DYNAMIC_PRICE_FORECAST_HOURS)
        capped_estimates = [
            index
            for index, stamp in enumerate(stamps)
            if stamp >= forecast_cutoff
            and estimated_prices[index]
            and price_available[index]
        ]
        if capped_estimates:
            for index in capped_estimates:
                estimated_prices[index] = False
                price_available[index] = False
            warnings.append(
                f"Dynamische prijsramingen zijn beperkt tot {DYNAMIC_PRICE_FORECAST_HOURS} uur; "
                "daarna blijven alleen gepubliceerde day-aheadprijzen beschikbaar."
            )
        unavailable_indices = [
            index for index, available in enumerate(price_available) if not available
        ]
        if unavailable_indices:
            reference_indices = [
                index
                for index, available in enumerate(price_available)
                if available and not estimated_prices[index]
            ] or [
                index for index, available in enumerate(price_available) if available
            ]
            if not reference_indices:
                raise RuntimeError("Geen bekende prijs beschikbaar als neutrale referentie")
            neutral_import = median(
                [supplier_prices[index] for index in reference_indices]
            )
            neutral_export = median(
                [export_prices[index] for index in reference_indices]
            )
            for index in unavailable_indices:
                supplier_prices[index] = neutral_import
                export_prices[index] = neutral_export
            if not capped_estimates:
                warnings.append(
                    "Niet-beschikbare kwartierprijzen (waaronder ongepubliceerde uren na "
                    "48 uur) zijn voor de optimizer vervangen door neutrale referentieprijzen."
                )
        if any(estimated_prices):
            warnings.append(
                "Ongepubliceerde day-aheadprijzen zijn modelramingen, geen officiële "
                "EUPHEMIA-uitkomsten; de optimizer gebruikt deze ramingen."
            )
        negative_import = sum(price < 0 for price in supplier_prices)
        negative_export = sum(price < 0 for price in export_prices)
        if negative_import or negative_export:
            negative_messages = []
            if negative_import:
                negative_messages.append(f"afnameprijs negatief in {negative_import} kwartieren")
            if negative_export:
                negative_messages.append(
                    f"injectieprijs negatief in {negative_export} kwartieren; export kan geld kosten"
                )
            estimated_negative = sum(
                is_estimated and (supplier < 0 or injection < 0)
                for is_estimated, supplier, injection in zip(
                    estimated_prices, supplier_prices, export_prices
                )
            )
            suffix = (
                f"; {estimated_negative} daarvan zijn voorspellingen"
                if estimated_negative else ""
            )
            warnings.append(
                "GEVAARLIJKE NEGATIEVE TARIEVEN: "
                + ", ".join(negative_messages)
                + suffix
            )
            if negative_export:
                warnings.append(
                    "De optimizer blokkeert netinjectie bij negatieve injectieprijzen en plant "
                    "PV-afregeling waar nodig; fysieke PV-afregeling is niet live aangestuurd."
                )
        forecast = ForecastData(
            timestamps=labels,
            load_kw=loads,
            pv_kw=pv,
            import_price_eur_kwh=supplier_prices,
            export_price_eur_kwh=export_prices,
            source=source,
            estimated_price=estimated_prices,
            price_available=price_available,
            temperature_c=temperature_c,
            ev_load_kw=ev_load_kw,
            heating_load_kw=heating_load_kw,
        )
        self.storage.save_forecast("latest", {
            "pv_kw": forecast.pv_kw,
            "temperature_c": forecast.temperature_c,
            "pv_configuration": self._pv_cache_configuration(),
            "import_price_eur_kwh": forecast.import_price_eur_kwh,
            "export_price_eur_kwh": forecast.export_price_eur_kwh,
            "estimated_price": forecast.estimated_price,
            "price_available": forecast.price_available,
            "tariff_provider": "simulation" if self.config.offline_simulation else self.config.tariff_provider,
            "tariff_formula": tariff_formula if (
                not self.config.offline_simulation
                and self.config.tariff_provider == "energy_knights"
            ) else None,
            "tariff_url": self.config.tariff_url,
        })
        return forecast, warnings

    def _ev_load_profile(self, stamps: list[datetime]) -> list[float]:
        loads = [0.0] * len(stamps)
        if not self.config.ev_enabled or not stamps:
            return loads
        start_hour = self.config.ev_plug_in_hour
        end_hour = self.config.ev_departure_hour
        sessions: dict[date, list[int]] = {}
        for index, stamp in enumerate(stamps):
            local = stamp.astimezone(BRUSSELS)
            hour = local.hour + local.minute / 60
            if start_hour < end_hour:
                session_date = local.date() if start_hour <= hour < end_hour else None
            elif hour >= start_hour:
                session_date = local.date()
            elif hour < end_hour:
                session_date = local.date() - timedelta(days=1)
            else:
                session_date = None
            if session_date is not None:
                sessions.setdefault(session_date, []).append(index)

        for session_date, indices in sessions.items():
            end_date = session_date if end_hour > start_hour else session_date + timedelta(days=1)
            session_start = datetime(
                session_date.year, session_date.month, session_date.day,
                start_hour, tzinfo=BRUSSELS,
            )
            session_end = datetime(
                end_date.year, end_date.month, end_date.day,
                end_hour, tzinfo=BRUSSELS,
            )
            full_window_quarters = int(
                (session_end.astimezone(timezone.utc) - session_start.astimezone(timezone.utc))
                .total_seconds() // 900
            )
            available_energy = self.config.ev_daily_charge_kwh * min(
                1.0,
                len(indices) / full_window_quarters,
            )
            power_kw = available_energy / (len(indices) * 0.25)
            for index in indices:
                loads[index] = min(self.config.ev_max_charge_kw, power_kw)
        return loads

    def _heating_load_profile(self, temperatures_c: list[float]) -> list[float]:
        if not self.config.electric_heating_enabled:
            return [0.0] * len(temperatures_c)
        loads: list[float] = []
        for temperature in temperatures_c:
            thermal_kw = max(
                0.0,
                self.config.heating_setpoint_c - temperature,
            ) * self.config.heating_heat_loss_kw_per_c
            if self.config.heating_system_type == "heat_pump":
                cop = max(
                    1.0,
                    min(6.0, self.config.heat_pump_cop_at_7c + 0.07 * (temperature - 7.0)),
                )
            else:
                cop = 1.0
            loads.append(min(self.config.heating_max_power_kw, thermal_kw / cop))
        return loads

    def _pv_cache_configuration(self) -> dict[str, object]:
        return {
            "model": "open-meteo-gti-compass-azimuth-v1",
            "latitude": self.config.latitude,
            "longitude": self.config.longitude,
            "strings": self.config.pv_strings,
            "temperature_coefficient_pct_per_c": self.config.pv_temperature_coefficient_pct_per_c,
            "noct_c": self.config.pv_noct_c,
        }

    def run_cycle(self) -> CycleResult:
        if not self.config.dry_run:
            raise RuntimeError("Live EMS is unavailable until live telemetry and verified RAM-register mapping are configured")
        now = datetime.now(BRUSSELS)
        horizon_hours = PRICE_FORECAST_HORIZON_HOURS
        stamps = quarter_hours(now, count=horizon_hours * 4)
        if self.config.modbus_enabled:
            state = SolisModbusClient(self.config).read_state(now)
        else:
            load, pv, _ = self._simulation(stamps)
            state = SystemState(
                timestamp=now.isoformat(),
                soc_percent=55.0,
                pv_kw=pv[0],
                load_kw=load[0],
                grid_kw=max(0.0, load[0] - pv[0]),
                battery_kw=0.0,
                mode="DRY-RUN",
            )
        if self.config.p1_enabled:
            from core.p1_client import HomeWizardP1Client

            p1_reading = HomeWizardP1Client(self.config).read()
            state.grid_kw = p1_reading.grid_kw
            if not self.config.modbus_enabled:
                state.load_kw = LoadLearner.calculate_load(
                    state.pv_kw,
                    state.grid_kw,
                    state.battery_kw,
                )
        current_month = now.strftime("%Y-%m")
        current_monthly_peak_kw = self.storage.get_monthly_peak(current_month)
        trading_active = (
            self.config.trading_enabled
            and self.config.trading_profile != "max_self_consumption"
        )
        minimum_trade_soc_percent = (
            max(self.config.battery_min_soc, self.config.battery_reserve_soc)
            if trading_active else self.config.battery_min_soc
        )
        self.learner.observe(now, state.pv_kw, state.grid_kw, state.battery_kw)
        forecast, warnings = self._forecast(stamps, state.load_kw)
        if self.config.p1_enabled and not self.config.modbus_enabled:
            warnings.insert(0, "P1-netvermogen is actueel; PV-, SoC- en batterijmetingen zijn gesimuleerd")
        if not self.config.modbus_enabled and not self.config.offline_simulation:
            warnings.insert(0, "Geen Modbus-meetwaarden geconfigureerd; actuele status is gesimuleerd")
        if not trading_active:
            schedule = self_use_schedule(forecast, state, self.config)
        else:
            try:
                schedule = optimize_schedule(
                    forecast,
                    state,
                    self.config,
                    current_monthly_peak_kw=current_monthly_peak_kw,
                )
            except Exception as exc:
                warnings.append(f"Optimizer unavailable; using self-use fallback: {exc}")
                schedule = self_use_schedule(forecast, state, self.config)
        if schedule.optimizer_details.get("feasible_incumbent_used"):
            warnings.append(
                "MILP-tijdslimiet bereikt; een haalbare planning wordt gebruikt, "
                "maar optimaliteit is niet bewezen."
            )
        SolisModbusClient(self.config).write_battery_setpoint(schedule.battery_kw[0])
        self.storage.audit("cycle", {
            "mode": state.mode,
            "solver": schedule.solver_status,
            "first_setpoint_kw": schedule.battery_kw[0],
        })
        return CycleResult(
            state,
            forecast,
            schedule,
            warnings,
            current_monthly_peak_kw=current_monthly_peak_kw,
            capacity_peak_floor_kw=self.config.capacity_peak_kw,
            minimum_trade_soc_percent=minimum_trade_soc_percent,
            minimum_home_soc_percent=self.config.battery_min_soc,
        )

    def simulate_day_profile(self, day: datetime | None = None) -> CycleResult:
        day = (day or datetime.now(BRUSSELS)).astimezone(BRUSSELS).replace(
            hour=0, minute=0, second=0, microsecond=0,
        )
        stamps = quarter_hours(day, count=96)
        loads, pv, _ = self._simulation(stamps)
        for stamp, load, generation in zip(stamps, loads, pv):
            self.learner.observe(stamp, generation, load - generation, 0.0)
        return self.run_cycle()


    def simulate_historical_period(
        self,
        reference_date: str | date,
        days: int = 2,
        initial_soc_percent: float = 50.0,
    ) -> CycleResult:
        if isinstance(reference_date, str):
            try:
                reference_date = date.fromisoformat(reference_date)
            except ValueError as exc:
                raise ValueError("Referentiedatum moet YYYY-MM-DD zijn") from exc
        if not isinstance(reference_date, date) or isinstance(reference_date, datetime):
            raise ValueError("Referentiedatum moet een geldige kalenderdatum zijn")
        if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 3:
            raise ValueError("Historische simulatie ondersteunt 1 tot en met 3 dagen")
        if not math.isfinite(initial_soc_percent) or not 0 <= initial_soc_percent <= 100:
            raise ValueError("Begin-SoC moet tussen 0 en 100% liggen")
        if self.config.tariff_provider != "energy_knights":
            raise ValueError("Historische simulatie vereist de Energy Knights-prijsprovider")

        end_date = reference_date + timedelta(days=days)
        if end_date > datetime.now(BRUSSELS).date():
            raise ValueError("De volledige simulatieperiode moet in het verleden liggen")
        latest_archive_date = datetime.now(BRUSSELS).date() - timedelta(
            days=OPEN_METEO_ARCHIVE_LAG_DAYS
        )
        if end_date > latest_archive_date:
            latest_reference_date = latest_archive_date - timedelta(days=days)
            raise ValueError(
                "Open-Meteo publiceert historische weerdata met vertraging. "
                f"Kies voor {days} simulatie dag(en) een referentiedatum tot en met "
                f"{latest_reference_date.isoformat()}."
            )
        start = datetime.combine(reference_date, datetime.min.time(), BRUSSELS)
        end = datetime.combine(end_date, datetime.min.time(), BRUSSELS)
        interval_count = int(
            (end.astimezone(timezone.utc) - start.astimezone(timezone.utc))
            .total_seconds() // 900
        )
        stamps = quarter_hours(start, count=interval_count)
        pv_kw, temperature_c = self.weather.fetch_historical_pv_and_temperature(stamps)
        import_prices, export_prices = self.tariffs.fetch_energy_knights_prices(stamps)

        predicted_loads = self.learner.predict(stamps)
        measured_samples = self.storage.get_load_measurements(start, end)
        measured_by_quarter: dict[int, list[float]] = {}
        for stamp, load_kw in measured_samples:
            quarter_epoch = int(stamp.astimezone(timezone.utc).timestamp()) // 900
            measured_by_quarter.setdefault(quarter_epoch, []).append(load_kw)
        base_loads = []
        for index, stamp in enumerate(stamps):
            quarter_epoch = int(stamp.astimezone(timezone.utc).timestamp()) // 900
            samples = measured_by_quarter.get(quarter_epoch)
            base_loads.append(
                sum(samples) / len(samples) if samples else predicted_loads[index]
            )
        ev_load_kw = self._ev_load_profile(stamps)
        heating_load_kw = self._heating_load_profile(temperature_c)
        load_kw = [
            base + ev + heating
            for base, ev, heating in zip(base_loads, ev_load_kw, heating_load_kw)
        ]
        forecast = ForecastData(
            timestamps=timestamp_strings(stamps),
            load_kw=load_kw,
            pv_kw=pv_kw,
            import_price_eur_kwh=import_prices,
            export_price_eur_kwh=export_prices,
            source="Open-Meteo historische heranalyse + gerealiseerde Energy Knights-prijzen",
            estimated_price=[False] * len(stamps),
            price_available=[True] * len(stamps),
            temperature_c=temperature_c,
            ev_load_kw=ev_load_kw,
            heating_load_kw=heating_load_kw,
        )
        state = SystemState(
            timestamp=start.isoformat(),
            soc_percent=initial_soc_percent,
            pv_kw=pv_kw[0],
            load_kw=load_kw[0],
            mode="HISTORICAL SIM",
        )
        warnings = [
            "Historische simulatie gebruikt achteraf bekende prijzen en heranalyseweer "
            "(perfecte voorkennis); resultaten zijn een bovengrens, geen toenmalige forecast.",
            "PV is uit historische straling en ingestelde PV-strings gemodelleerd, niet uit "
            "een gemeten omvormerproductie.",
            f"{len(measured_by_quarter)} kwartieren huishoudverbruik kwamen uit lokale metingen; "
            "overige kwartieren gebruiken het geleerde verbruiksprofiel.",
        ]
        if self.config.ev_enabled:
            warnings.append("EV-laden is als vaste energiebehoefte over het ingestelde venster verdeeld.")
        if self.config.electric_heating_enabled:
            warnings.append("Verwarmingsverbruik is als extra last uit de buitentemperatuur geschat.")

        trading_active = (
            self.config.trading_enabled
            and self.config.trading_profile != "max_self_consumption"
        )
        if trading_active:
            simulation_config = replace(
                self.config,
                solver_time_limit_seconds=max(self.config.solver_time_limit_seconds, 3.0),
            )
            try:
                schedule = optimize_schedule(forecast, state, simulation_config)
                schedule.source = "historical-backtest"
            except Exception as exc:
                warnings.append(f"Historische MILP faalde; zelfverbruiksfallback gebruikt: {exc}")
                schedule = self_use_schedule(forecast, state, self.config)
        else:
            schedule = self_use_schedule(forecast, state, self.config)
        minimum_trade_soc_percent = (
            max(self.config.battery_min_soc, self.config.battery_reserve_soc)
            if trading_active else self.config.battery_min_soc
        )
        return CycleResult(
            state,
            forecast,
            schedule,
            warnings,
            current_monthly_peak_kw=0.0,
            capacity_peak_floor_kw=self.config.capacity_peak_kw,
            minimum_trade_soc_percent=minimum_trade_soc_percent,
            minimum_home_soc_percent=self.config.battery_min_soc,
        )
