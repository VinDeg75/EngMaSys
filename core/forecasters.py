from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import requests

from core.models import EMSConfig, ForecastData, PVForecastData
from core.storage import EMSStorage

BRUSSELS = ZoneInfo("Europe/Brussels")
OPEN_METEO_ARCHIVE_LAG_DAYS = 5


class ForecastError(RuntimeError):
    pass


class HistoricalWeatherUnavailableError(ForecastError):
    pass


class OpenMeteoForecaster:
    def __init__(self, config: EMSConfig, storage: EMSStorage, timeout: float = 8.0) -> None:
        self.config = config
        self.storage = storage
        self.timeout = timeout

    def fetch_pv(self, timestamps: list[datetime]) -> list[float]:
        return self.fetch_pv_and_temperature(timestamps)[0]

    def fetch_pv_and_temperature(
        self,
        timestamps: list[datetime],
    ) -> tuple[list[float], list[float]]:
        if not timestamps:
            return [], []
        first = timestamps[0].astimezone(timezone.utc)
        last = timestamps[-1].astimezone(timezone.utc)
        forecast_days = (last.date() - first.date()).days + 1
        hourly_times, hourly_pv_kw, hourly_temperature_c = self._fetch_pv_hourly(
            forecast_days=forecast_days,
        )
        by_time = dict(zip(hourly_times, hourly_pv_kw))
        forecast: list[float] = []
        temperatures: list[float] = []
        for stamp in timestamps:
            hour = stamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if hour not in by_time:
                raise ForecastError(f"Open-Meteo mist een PV-voorspelling voor {stamp.isoformat()}")
            forecast.append(by_time[hour])
        by_temperature = dict(zip(hourly_times, hourly_temperature_c))
        for stamp in timestamps:
            hour = stamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if hour not in by_temperature:
                raise ForecastError(f"Open-Meteo mist een temperatuurprognose voor {stamp.isoformat()}")
            temperatures.append(by_temperature[hour])
        return forecast, temperatures

    def fetch_historical_pv_and_temperature(
        self,
        timestamps: list[datetime],
    ) -> tuple[list[float], list[float]]:
        if not timestamps:
            return [], []
        utc_start = timestamps[0].astimezone(timezone.utc)
        utc_end = timestamps[-1].astimezone(timezone.utc)
        response = requests.get(
            self.config.historical_weather_url,
            params={
                "latitude": self.config.latitude,
                "longitude": self.config.longitude,
                "start_date": utc_start.date().isoformat(),
                "end_date": utc_end.date().isoformat(),
                "hourly": "temperature_2m,shortwave_radiation,direct_radiation,diffuse_radiation",
                "timezone": "UTC",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        hourly = response.json().get("hourly", {})
        raw_times = hourly.get("time", [])
        raw_temperature = hourly.get("temperature_2m", [])
        raw_ghi = hourly.get("shortwave_radiation", [])
        raw_direct = hourly.get("direct_radiation", [])
        raw_diffuse = hourly.get("diffuse_radiation", [])
        if not raw_times or not (
            len(raw_times) == len(raw_temperature) == len(raw_ghi)
            == len(raw_direct) == len(raw_diffuse)
        ):
            raise ForecastError("Open-Meteo archive gaf geen volledige historische stralingsdata")

        by_hour: dict[datetime, tuple[float, float, float, float]] = {}
        for raw_time, temp, ghi, direct, diffuse in zip(
            raw_times, raw_temperature, raw_ghi, raw_direct, raw_diffuse
        ):
            stamp = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            else:
                stamp = stamp.astimezone(timezone.utc)
            temperature_value = _finite_market_value(temp)
            ghi_value = _finite_market_value(ghi)
            direct_value = _finite_market_value(direct)
            diffuse_value = _finite_market_value(diffuse)
            if any(value is None for value in (
                temperature_value, ghi_value, direct_value, diffuse_value
            )):
                raise ForecastError(f"Open-Meteo archive heeft ongeldige data op {stamp.isoformat()}")
            by_hour[stamp] = (
                float(temperature_value),
                float(ghi_value),
                float(direct_value),
                float(diffuse_value),
            )

        pv_kw: list[float] = []
        temperatures: list[float] = []
        for stamp in timestamps:
            hour = stamp.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            if hour not in by_hour:
                raise HistoricalWeatherUnavailableError(
                    f"Open-Meteo heeft nog geen volledige archiefdata voor {stamp.isoformat()}. "
                    f"Recente data kan minstens {OPEN_METEO_ARCHIVE_LAG_DAYS} dagen vertraagd zijn; "
                    "kies een oudere periode en probeer opnieuw."
                )
            temperature, ghi, direct, diffuse = by_hour[hour]
            generation = 0.0
            midpoint = hour + timedelta(minutes=30)
            for string in self.config.pv_strings:
                irradiance = plane_of_array_irradiance(
                    ghi,
                    direct,
                    diffuse,
                    midpoint,
                    self.config.latitude,
                    self.config.longitude,
                    float(string["tilt"]),
                    float(string["azimuth"]),
                )
                generation += temperature_adjusted_pv_kw(
                    float(string["peak_kw"]),
                    irradiance,
                    temperature,
                    self.config.pv_temperature_coefficient_pct_per_c,
                    self.config.pv_noct_c,
                )
            pv_kw.append(generation)
            temperatures.append(temperature)
        return pv_kw, temperatures

    def fetch_pv_forecast(self, start: datetime, hours: int = 120) -> PVForecastData:
        if hours <= 0:
            raise ValueError("PV forecast horizon must contain at least one hour")
        if start.tzinfo is None:
            start = start.replace(tzinfo=BRUSSELS)
        first_hour = start.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        target_times = [first_hour + timedelta(hours=index) for index in range(hours)]
        forecast_days = (target_times[-1].date() - first_hour.date()).days + 1
        hourly_times, hourly_pv_kw, hourly_temperature_c = self._fetch_pv_hourly(
            forecast_days=forecast_days,
        )
        by_pv = dict(zip(hourly_times, hourly_pv_kw))
        by_temperature = dict(zip(hourly_times, hourly_temperature_c))
        missing = [stamp for stamp in target_times if stamp not in by_pv or stamp not in by_temperature]
        if missing:
            raise ForecastError(f"Open-Meteo mist PV- of temperatuurdata voor {missing[0].isoformat()}")
        return PVForecastData(
            timestamps=[stamp.astimezone(BRUSSELS).isoformat() for stamp in target_times],
            pv_kw=[by_pv[stamp] for stamp in target_times],
            temperature_c=[by_temperature[stamp] for stamp in target_times],
            source="Open-Meteo GTI + luchttemperatuurcorrectie",
        )

    def _fetch_pv_hourly(
        self,
        forecast_days: int,
    ) -> tuple[list[datetime], list[float], list[float]]:
        total_by_time: dict[datetime, float] = {}
        temperature_by_time: dict[datetime, float] = {}
        expected_times: list[datetime] | None = None
        for string in self.config.pv_strings:
            response = requests.get(
                self.config.forecast_url,
                params={
                    "latitude": self.config.latitude,
                    "longitude": self.config.longitude,
                    "hourly": "global_tilted_irradiance,temperature_2m",
                    "tilt": string["tilt"],
                    "azimuth": open_meteo_azimuth(float(string["azimuth"])),
                    "forecast_days": forecast_days,
                    "timezone": "UTC",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            hourly = response.json().get("hourly", {})
            raw_times = hourly.get("time", [])
            irradiance = hourly.get("global_tilted_irradiance", [])
            temperatures = hourly.get("temperature_2m", [])
            if not raw_times or not (len(raw_times) == len(irradiance) == len(temperatures)):
                raise ForecastError("Open-Meteo response has no usable irradiance/temperature series")

            times = []
            for value in raw_times:
                stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                times.append(
                    stamp.replace(tzinfo=timezone.utc)
                    if stamp.tzinfo is None else stamp.astimezone(timezone.utc)
                )
            if expected_times is not None and times != expected_times:
                raise ForecastError("Open-Meteo returned misaligned hourly series for PV strings")
            expected_times = times
            for stamp, raw_gti, raw_temperature in zip(times, irradiance, temperatures):
                try:
                    gti = max(0.0, float(raw_gti or 0.0))
                    temperature = float(raw_temperature)
                except (TypeError, ValueError) as exc:
                    raise ForecastError(f"Invalid Open-Meteo value at {stamp.isoformat()}") from exc
                if not math.isfinite(gti) or not math.isfinite(temperature):
                    raise ForecastError(f"Non-finite Open-Meteo value at {stamp.isoformat()}")
                total_by_time[stamp] = total_by_time.get(stamp, 0.0) + temperature_adjusted_pv_kw(
                    float(string["peak_kw"]),
                    gti,
                    temperature,
                    self.config.pv_temperature_coefficient_pct_per_c,
                    self.config.pv_noct_c,
                )
                temperature_by_time[stamp] = temperature
        times = sorted(total_by_time)
        return times, [total_by_time[stamp] for stamp in times], [
            temperature_by_time[stamp] for stamp in times
        ]


def open_meteo_azimuth(compass_azimuth: float) -> float:
    """Convert compass bearings (north=0°, east=90°) to Open-Meteo's south-relative angle."""
    return compass_azimuth % 360.0 - 180.0


def _finite_market_value(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _median_feature(features: list[dict[str, float]], name: str) -> float | None:
    values = [feature[name] for feature in features if name in feature]
    return median(values) if values else None


def _positive_price_slope(samples: list[tuple[float, float]]) -> float:
    if len(samples) < 8:
        return 0.0
    mean_load = sum(load for load, _ in samples) / len(samples)
    mean_price = sum(price for _, price in samples) / len(samples)
    variance = sum((load - mean_load) ** 2 for load, _ in samples)
    if variance <= 0:
        return 0.0
    covariance = sum(
        (load - mean_load) * (price - mean_price)
        for load, price in samples
    )
    return max(0.0, min(0.05, covariance / variance))


def temperature_adjusted_pv_kw(
    peak_kw: float,
    irradiance_w_m2: float,
    air_temperature_c: float,
    coefficient_pct_per_c: float,
    noct_c: float,
    performance_ratio: float = 0.86,
) -> float:
    irradiance_w_m2 = max(0.0, irradiance_w_m2)
    cell_temperature_c = air_temperature_c + (noct_c - 20.0) * irradiance_w_m2 / 800.0
    temperature_factor = max(
        0.0,
        1.0 + coefficient_pct_per_c / 100.0 * (cell_temperature_c - 25.0),
    )
    return peak_kw * irradiance_w_m2 / 1000.0 * performance_ratio * temperature_factor


def plane_of_array_irradiance(
    global_horizontal_w_m2: float,
    direct_horizontal_w_m2: float,
    diffuse_horizontal_w_m2: float,
    timestamp: datetime,
    latitude: float,
    longitude: float,
    panel_tilt: float,
    panel_azimuth: float,
) -> float:
    utc = timestamp.astimezone(timezone.utc)
    fractional_hour = utc.hour + utc.minute / 60 + utc.second / 3600
    day_angle = 2 * math.pi / 365 * (
        utc.timetuple().tm_yday - 1 + (fractional_hour - 12) / 24
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(day_angle)
        - 0.032077 * math.sin(day_angle)
        - 0.014615 * math.cos(2 * day_angle)
        - 0.040849 * math.sin(2 * day_angle)
    )
    declination = (
        0.006918
        - 0.399912 * math.cos(day_angle)
        + 0.070257 * math.sin(day_angle)
        - 0.006758 * math.cos(2 * day_angle)
        + 0.000907 * math.sin(2 * day_angle)
        - 0.002697 * math.cos(3 * day_angle)
        + 0.00148 * math.sin(3 * day_angle)
    )
    true_solar_minutes = (
        fractional_hour * 60 + equation_of_time + 4 * longitude
    ) % 1440
    hour_angle = math.radians(true_solar_minutes / 4 - 180)
    latitude_rad = math.radians(latitude)
    cos_zenith = (
        math.sin(latitude_rad) * math.sin(declination)
        + math.cos(latitude_rad) * math.cos(declination) * math.cos(hour_angle)
    )
    elevation = math.asin(max(-1.0, min(1.0, cos_zenith)))
    if elevation <= 0:
        return 0.0
    solar_azimuth = math.degrees(math.atan2(
        math.sin(hour_angle),
        math.cos(hour_angle) * math.sin(latitude_rad)
        - math.tan(declination) * math.cos(latitude_rad),
    )) + 180
    elevation_sine = max(0.1, math.sin(elevation))
    direct_normal = min(1400.0, max(0.0, direct_horizontal_w_m2) / elevation_sine)
    tilt_rad = math.radians(panel_tilt)
    incidence_cosine = (
        math.sin(elevation) * math.cos(tilt_rad)
        + math.cos(elevation) * math.sin(tilt_rad)
        * math.cos(math.radians(solar_azimuth - panel_azimuth))
    )
    sky_diffuse = max(0.0, diffuse_horizontal_w_m2) * (1 + math.cos(tilt_rad)) / 2
    ground_reflected = max(0.0, global_horizontal_w_m2) * 0.2 * (1 - math.cos(tilt_rad)) / 2
    return max(
        0.0,
        direct_normal * max(0.0, incidence_cosine) + sky_diffuse + ground_reflected,
    )


class TariffAdapter:
    def __init__(self, config: EMSConfig, timeout: float = 8.0) -> None:
        self.config = config
        self.timeout = timeout

    def fetch_import_prices(self, timestamps: list[datetime]) -> list[float]:
        if self.config.tariff_provider == "energy_knights":
            return self.fetch_energy_knights_prices(timestamps)[0]
        if not self.config.tariff_url:
            raise ForecastError("No live tariff endpoint configured")
        response = requests.get(self.config.tariff_url, timeout=self.timeout)
        response.raise_for_status()
        payload: Any = response.json()
        entries = payload
        if isinstance(payload, dict):
            entries = payload.get("prices", payload.get("data", payload.get("results")))
        if not isinstance(entries, list):
            raise ForecastError("Tariff response must contain a prices list")

        by_time: dict[str, float] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_time = entry.get("timestamp", entry.get("start", entry.get("datetime")))
            raw_price = entry.get("price", entry.get("value"))
            if raw_time is None or raw_price is None:
                continue
            stamp = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=BRUSSELS)
            stamp = stamp.astimezone(timezone.utc)
            by_time[int(stamp.timestamp())] = (
                float(raw_price) * self.config.tariff_price_scale
            )
        prices = []
        for stamp in timestamps:
            key = int(stamp.timestamp())
            if key not in by_time:
                raise ForecastError(f"Tariff response is missing quarter-hour {stamp.isoformat()}")
            prices.append(by_time[key])
        return prices

    def fetch_energy_knights_prices(
        self,
        timestamps: list[datetime],
    ) -> tuple[list[float], list[float]]:
        belpex_prices = self._fetch_belpex_prices(timestamps)
        return self._energy_knights_prices(belpex_prices)

    def fetch_energy_knights_prices_with_estimates(
        self,
        timestamps: list[datetime],
        forecast_d2: bool = True,
    ) -> tuple[list[float], list[float], list[bool], str, list[str], list[bool]]:
        if not timestamps:
            return [], [], [], "geen prijzen", [], []
        start = timestamps[0].astimezone(BRUSSELS).date()
        end = timestamps[-1].astimezone(BRUSSELS).date() + timedelta(days=1)
        d2_start = start + timedelta(days=2)
        market_prices = self._fetch_belpex_price_map(start - timedelta(days=28), end)
        prices_by_day_slot: dict[date, dict[int, list[float]]] = {}
        for epoch, price in market_prices.items():
            local = datetime.fromtimestamp(epoch, BRUSSELS)
            slot = local.hour * 4 + local.minute // 15
            prices_by_day_slot.setdefault(local.date(), {}).setdefault(slot, []).append(price)

        belpex_prices: list[float] = []
        estimated: list[bool] = []
        price_available: list[bool] = []
        for stamp in timestamps:
            epoch = int(stamp.timestamp())
            if epoch in market_prices:
                belpex_prices.append(market_prices[epoch])
                estimated.append(False)
                price_available.append(True)
                continue
            local = stamp.astimezone(BRUSSELS)
            if not forecast_d2 and local.date() >= d2_start:
                belpex_prices.append(0.0)
                estimated.append(False)
                price_available.append(False)
                continue
            slot = local.hour * 4 + local.minute // 15
            historical_values = []
            for weeks_ago in range(1, 5):
                historical_day = local.date() - timedelta(days=7 * weeks_ago)
                samples = prices_by_day_slot.get(historical_day, {}).get(slot, [])
                if samples:
                    historical_values.append(sum(samples) / len(samples))
            if len(historical_values) < 2:
                raise ForecastError(
                    f"Onvoldoende historische prijzen om {local.isoformat()} te schatten"
                )
            belpex_prices.append(median(historical_values))
            estimated.append(True)
            price_available.append(True)

        estimate_method = "officiële day-aheadprijzen"
        warnings: list[str] = []
        if not all(price_available):
            published_prices = [
                market_prices[int(stamp.timestamp())]
                for stamp in timestamps
                if int(stamp.timestamp()) in market_prices
            ]
            neutral_price = median(published_prices or list(market_prices.values()))
            belpex_prices = [
                price if available else neutral_price
                for price, available in zip(belpex_prices, price_available)
            ]
            warnings.append(
                "D+2-prijsprognose uitgeschakeld; ontbrekende prijzen worden niet getoond "
                "en de optimizer gebruikt hiervoor een neutrale referentieprijs."
            )
        if any(estimated):
            estimate_method = "historische medianen"
            try:
                power_by_day_slot = self._fetch_market_fundamentals(start - timedelta(days=28), end)
                solar_forecast = self._fetch_solar_generation_forecast(start, end)
                adjusted_prices, adjusted_count = self._adjust_prices_with_fundamentals(
                    timestamps,
                    belpex_prices,
                    estimated,
                    prices_by_day_slot,
                    power_by_day_slot,
                    solar_forecast,
                    start,
                )
                belpex_prices = adjusted_prices
                if adjusted_count:
                    estimate_method = "modelraming: historische mediaan + PV-/residuallastcorrectie"
                    warnings.append(
                        "Dit is geen officiële EUPHEMIA-prijs: de D+2-modelraming gebruikt "
                        "historische prijzen en beschikbare productiegegevens."
                    )
                else:
                    warnings.append(
                        "Geen bruikbare PV-/marktdata voor de correctie; de D+2-modelraming "
                        "gebruikt alleen historische medianen en is geen officiële EUPHEMIA-prijs."
                    )
            except (ForecastError, requests.RequestException, ValueError, TypeError) as exc:
                warnings.append(
                    "Marktfundamentals niet beschikbaar; D+2 is een historische-mediaanraming, "
                    f"geen officiële EUPHEMIA-prijs: {exc}"
                )

        purchase, injection = self._energy_knights_prices(belpex_prices)
        return purchase, injection, estimated, estimate_method, warnings, price_available

    def _energy_knights_prices(self, belpex_prices: list[float]) -> tuple[list[float], list[float]]:
        vat_factor = 1.0 + float(self.config.vat_electricity_pct) / 100.0
        purchase_prices = [
            (price * 1.03 + 7.0) / 1000.0 * vat_factor
            for price in belpex_prices
        ]
        injection_prices = [
            (price - 12.0) / 1000.0 if self.config.energy_knights_solar_option else 0.0
            for price in belpex_prices
        ]
        return purchase_prices, injection_prices

    def belpex_prices_to_energy_knights(
        self,
        belpex_prices: list[float],
    ) -> tuple[list[float], list[float]]:
        return self._energy_knights_prices(belpex_prices)

    def _fetch_belpex_prices(self, timestamps: list[datetime]) -> list[float]:
        start = timestamps[0].astimezone(BRUSSELS).date()
        end = timestamps[-1].astimezone(BRUSSELS).date() + timedelta(days=1)
        by_time = self._fetch_belpex_price_map(start, end)
        prices: list[float] = []
        for stamp in timestamps:
            key = int(stamp.timestamp())
            if key not in by_time:
                raise ForecastError(f"Spotprijs ontbreekt voor kwartier {stamp.isoformat()}")
            prices.append(by_time[key])
        return prices

    def _fetch_belpex_price_map(self, start: date, end: date) -> dict[int, float]:
        response = requests.get(
            self.config.energy_market_url,
            params={
                "bzn": "BE",
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload: Any = response.json()
        epochs = payload.get("unix_seconds", [])
        raw_prices = payload.get("price", [])
        unit = str(payload.get("unit", "")).lower().replace(" ", "")
        if len(epochs) != len(raw_prices) or not epochs:
            raise ForecastError("Energy-Charts leverde geen geldige Belgische spotprijsreeks")
        if unit not in {"eur/mwh", "eur/kwh"}:
            raise ForecastError(f"Niet-ondersteunde prijsunit van Energy-Charts: {unit or 'onbekend'}")
        factor = 1.0 if unit == "eur/mwh" else 1000.0
        by_time: dict[int, float] = {}
        for epoch, raw_price in zip(epochs, raw_prices):
            if raw_price is None:
                continue
            by_time[int(float(epoch))] = float(raw_price) * factor
        return by_time

    def fetch_belpex_price_map(self, start: date, end: date) -> dict[int, float]:
        """Return Belgian day-ahead spot prices in EUR/MWh keyed by UTC epoch."""
        return self._fetch_belpex_price_map(start, end)

    def _fetch_market_fundamentals(
        self,
        start: date,
        end: date,
    ) -> dict[date, dict[int, list[dict[str, float]]]]:
        response = requests.get(
            self._energy_charts_url("/v2/public_power"),
            params={"country": "be", "start": start.isoformat(), "end": end.isoformat()},
            timeout=self.timeout,
        )
        response.raise_for_status()
        rows = response.json().get("data", [])
        if not isinstance(rows, list) or not rows:
            raise ForecastError("Energy-Charts leverde geen Belgische productiemix")

        by_day_slot: dict[date, dict[int, list[dict[str, float]]]] = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("values"), dict):
                continue
            stamp = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=BRUSSELS)
            local = stamp.astimezone(BRUSSELS)
            values = row["values"]
            solar = _finite_market_value(values.get("solar")) or 0.0
            wind = sum(
                _finite_market_value(values.get(key)) or 0.0
                for key in ("wind_onshore", "wind_offshore")
            )
            residual_load = _finite_market_value(values.get("residual_load"))
            if residual_load is None:
                load = _finite_market_value(values.get("load"))
                if load is None:
                    continue
                residual_load = load - solar - wind
            hydro = sum(
                _finite_market_value(values.get(key)) or 0.0
                for key in (
                    "hydro_run_of_river",
                    "hydro_pumped_storage",
                    "hydro_pumped_storage_consumption",
                )
            )
            features = {
                "net_load_mw": residual_load - hydro,
                "solar_mw": solar,
            }
            day_slots = by_day_slot.setdefault(local.date(), {})
            for quarter in range(4):
                slot = local.hour * 4 + quarter
                day_slots.setdefault(slot, []).append(features)
        if not by_day_slot:
            raise ForecastError("Energy-Charts leverde geen bruikbare marktproductiegegevens")
        return by_day_slot

    def _fetch_solar_generation_forecast(
        self,
        start: date,
        end: date,
    ) -> dict[tuple[date, int], float]:
        response = requests.get(
            self._energy_charts_url("/v2/public_power_forecast"),
            params={
                "country": "be",
                "production_type": "solar",
                "forecast_type": "current",
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        rows = response.json().get("data", [])
        if not isinstance(rows, list) or not rows:
            raise ForecastError("Energy-Charts leverde geen Belgische PV-prognose voor D+2")
        forecast: dict[tuple[date, int], float] = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("values"), dict):
                continue
            stamp = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=BRUSSELS)
            local = stamp.astimezone(BRUSSELS)
            solar = _finite_market_value(row["values"].get("solar"))
            if solar is not None:
                forecast[(local.date(), local.hour)] = solar
        return forecast

    def _adjust_prices_with_fundamentals(
        self,
        timestamps: list[datetime],
        baseline_prices: list[float],
        estimated: list[bool],
        prices_by_day_slot: dict[date, dict[int, list[float]]],
        power_by_day_slot: dict[date, dict[int, list[dict[str, float]]]],
        solar_forecast: dict[tuple[date, int], float],
        history_start: date,
    ) -> tuple[list[float], int]:
        training_by_slot: dict[int, list[tuple[float, float]]] = {}
        for day, quarter_prices in prices_by_day_slot.items():
            if not history_start - timedelta(days=28) <= day < history_start:
                continue
            features_by_slot = power_by_day_slot.get(day, {})
            for slot, prices in quarter_prices.items():
                net_load = _median_feature(features_by_slot.get(slot, []), "net_load_mw")
                if net_load is not None:
                    training_by_slot.setdefault(slot, []).append((net_load, median(prices)))

        adjusted = baseline_prices.copy()
        adjusted_count = 0
        for index, stamp in enumerate(timestamps):
            if not estimated[index]:
                continue
            local = stamp.astimezone(BRUSSELS)
            slot = local.hour * 4 + local.minute // 15
            comparable_days = [
                local.date() - timedelta(days=7 * week)
                for week in range(1, 5)
            ]
            comparable_net_load = []
            comparable_solar = []
            for day in comparable_days:
                features = power_by_day_slot.get(day, {}).get(slot, [])
                net_load = _median_feature(features, "net_load_mw")
                solar = _median_feature(features, "solar_mw")
                if net_load is not None and solar is not None:
                    comparable_net_load.append(net_load)
                    comparable_solar.append(solar)
            forecast_solar = solar_forecast.get((local.date(), local.hour))
            samples = training_by_slot.get(slot, [])
            if (
                forecast_solar is None
                or len(comparable_net_load) < 2
                or len(samples) < 8
            ):
                continue
            base_net_load = median(comparable_net_load)
            expected_net_load = base_net_load + median(comparable_solar) - forecast_solar
            slope = _positive_price_slope(samples)
            adjustment = max(-75.0, min(75.0, slope * (expected_net_load - base_net_load)))
            adjusted[index] += adjustment
            adjusted_count += 1
        return adjusted, adjusted_count

    def _energy_charts_url(self, path: str) -> str:
        parts = urlsplit(self.config.energy_market_url)
        return f"{parts.scheme}://{parts.netloc}{path}"


def quarter_hours(start: datetime, count: int = 96) -> list[datetime]:
    aligned = start.replace(minute=(start.minute // 15) * 15, second=0, microsecond=0)
    if aligned.tzinfo is None:
        return [aligned + timedelta(minutes=15 * index) for index in range(count)]
    utc_start = aligned.astimezone(timezone.utc)
    return [
        (utc_start + timedelta(minutes=15 * index)).astimezone(aligned.tzinfo)
        for index in range(count)
    ]


def timestamp_strings(timestamps: list[datetime]) -> list[str]:
    return [stamp.isoformat() for stamp in timestamps]
