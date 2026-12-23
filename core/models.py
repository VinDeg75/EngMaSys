from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EMSConfig:
    latitude: float = 50.958
    longitude: float = 3.596
    location_address: str = ""
    location_municipality: str = "Nazareth-De Pinte"
    location_postal_code: str = ""
    fluvius_operator: str = "fluvius_imewo"
    fluvius_capacity_tariff_eur_kw_month: float = 4.5167485
    fluvius_kwh_tariff_eur_kwh: float = 0.0259311
    electricity_network_tariff_eur_kwh: float = 0.0523
    excise_electricity_eur_kwh: float = 0.0825
    vat_electricity_pct: float = 6.0
    fluvius_tariff_year: int = 2026
    fluvius_tariff_source_url: str = (
        "https://www.fluvius.be/sites/fluvius/files/2025-11/"
        "distributienettarieven-elektriciteit-afname-fluvius-imewo-01012026-31122026.xlsx"
    )
    pv_capacity_kw: float = 13.92
    panel_tilt: int = 45
    panel_azimuth: int = 148
    pv_strings: list[dict[str, Any]] = field(default_factory=list)
    pv_temperature_coefficient_pct_per_c: float = -0.35
    pv_noct_c: float = 45.0
    battery_capacity_kwh: float = 60.0
    battery_max_power_kw: float = 10.0
    battery_min_soc: float = 15.0
    battery_reserve_soc: float = 25.0
    battery_max_soc: float = 100.0
    trading_enabled: bool = True
    trading_profile: str = "trading"
    monthly_soc_targets: dict[str, float] = field(default_factory=lambda: {
        "1": 80.0, "2": 80.0, "3": 70.0, "4": 60.0,
        "5": 55.0, "6": 55.0, "7": 55.0, "8": 55.0,
        "9": 60.0, "10": 70.0, "11": 80.0, "12": 80.0,
    })
    comfort_forecast_hours: int = 48
    self_use_forecast_hours: int = 48
    smart_charge_price_mode: str = "relative"
    smart_charge_discount_pct: float = 20.0
    smart_charge_fixed_price_eur_kwh: float = 0.12
    smart_charge_target_soc: float = 80.0
    minimum_trade_profit_eur_kwh: float = 0.04
    minimum_trade_energy_kwh: float = 0.5
    forecast_d2_prices_enabled: bool = True
    da_price_forecast_enabled: bool = False
    ttf_gas_eur_mwh: float = 35.0
    ets_co2_eur_ton: float = 70.0
    da_calibration_window_days: int = 90
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    grid_limit_kw: float = 17.3
    capacity_peak_kw: float = 2.5
    degradation_cost_eur_kwh: float = 0.02
    dry_run: bool = True
    offline_simulation: bool = True
    modbus_enabled: bool = False
    modbus_inverter_model: str = "solis_s6_eh3p"
    modbus_host: str = "127.0.0.1"
    modbus_port: int = 1502
    modbus_unit_id: int = 1
    modbus_registers: dict[str, dict[str, Any]] = field(default_factory=dict)
    volatile_control_register: int | None = None
    p1_enabled: bool = False
    p1_provider: str = "homewizard"
    p1_host: str = ""
    p1_port: int = 80
    p1_timeout_seconds: float = 3.0
    ev_enabled: bool = False
    ev_daily_charge_kwh: float = 8.0
    ev_max_charge_kw: float = 7.4
    ev_plug_in_hour: int = 18
    ev_departure_hour: int = 7
    electric_heating_enabled: bool = False
    heating_system_type: str = "resistance"
    heating_setpoint_c: float = 20.0
    heating_heat_loss_kw_per_c: float = 0.2
    heating_max_power_kw: float = 6.0
    heat_pump_cop_at_7c: float = 3.0
    database_path: str = "ems_data.sqlite"
    forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    historical_weather_url: str = "https://archive-api.open-meteo.com/v1/archive"
    tariff_provider: str = "energy_knights"
    tariff_url: str | None = None
    tariff_price_scale: float = 1.0
    energy_knights_product: str = "agilior_online"
    energy_knights_solar_option: bool = True
    energy_market_url: str = "https://api.energy-charts.info/price"
    feed_in_price_eur_kwh: float = 0.04
    solver_time_limit_seconds: float = 3.0

    def __post_init__(self) -> None:
        profile_aliases = {
            "balanced": "trading", "max_trading": "trading",
            "gemoedsrust": "confort", "paranoia": "confort",
            "max_self_consumption": "self_use",
        }
        self.trading_profile = profile_aliases.get(self.trading_profile, self.trading_profile)
        if not self.pv_strings:
            self.pv_strings = [{
                "name": "PV 1",
                "peak_kw": self.pv_capacity_kw,
                "azimuth": self.panel_azimuth,
                "tilt": self.panel_tilt,
            }]
        if self.pv_strings:
            self.pv_capacity_kw = sum(float(string["peak_kw"]) for string in self.pv_strings)
            self.panel_azimuth = int(self.pv_strings[0]["azimuth"])
            self.panel_tilt = int(self.pv_strings[0]["tilt"])

    def validate(self) -> None:
        if not 1 <= self.modbus_port <= 65535:
            raise ValueError("Modbus-poort moet tussen 1 en 65535 liggen")
        if self.modbus_inverter_model not in {"solis_s6_eh3p", "solis_s6_eh1p"}:
            raise ValueError("Onbekend Solis-omvormermodel")
        if not 0 <= self.modbus_unit_id <= 255:
            raise ValueError("Modbus unit-ID moet tussen 0 en 255 liggen")
        if self.p1_provider != "homewizard":
            raise ValueError("Momenteel wordt alleen de HomeWizard P1 lokale API ondersteund")
        if not 1 <= self.p1_port <= 65535:
            raise ValueError("P1-poort moet tussen 1 en 65535 liggen")
        if not isfinite(self.p1_timeout_seconds) or self.p1_timeout_seconds <= 0:
            raise ValueError("P1-timeout moet groter dan nul zijn")
        if self.p1_enabled and not self.p1_host.strip():
            raise ValueError("Vul het IP-adres van de HomeWizard P1-meter in")
        if self.tariff_provider not in {"simulation", "energy_knights", "custom_json"}:
            raise ValueError("Onbekende tariefprovider")
        if not isfinite(self.tariff_price_scale) or self.tariff_price_scale <= 0:
            raise ValueError("Tarief schaalfactor moet groter dan nul zijn")
        if (
            not isfinite(self.latitude)
            or not isfinite(self.longitude)
            or not -90 <= self.latitude <= 90
            or not -180 <= self.longitude <= 180
        ):
            raise ValueError("Breedtegraad of lengtegraad valt buiten het geldige bereik")
        if self.tariff_provider == "custom_json" and not self.tariff_url:
            raise ValueError("Vul een API-endpoint in voor de gekozen tariefprovider")
        if self.energy_knights_product != "agilior_online":
            raise ValueError("Dit EMS ondersteunt momenteel Energy Knights Agilior Online")
        if self.fluvius_operator not in {
            "", "fluvius_antwerpen", "fluvius_halle_vilvoorde", "fluvius_imewo",
            "fluvius_kempen", "fluvius_limburg", "fluvius_midden_vlaanderen",
            "fluvius_west", "fluvius_zenne_dijle",
        }:
            raise ValueError("Onbekend Fluvius-netgebied")
        if (
            not isfinite(self.fluvius_capacity_tariff_eur_kw_month)
            or self.fluvius_capacity_tariff_eur_kw_month < 0
            or not isfinite(self.fluvius_kwh_tariff_eur_kwh)
            or self.fluvius_kwh_tariff_eur_kwh < 0
        ):
            raise ValueError("Fluvius- en Energy Knights-tarieven moeten geldige getallen zijn")
        if not isinstance(self.energy_knights_solar_option, bool):
            raise ValueError("Energy Knights Solar-optie moet ja of nee zijn")
        if not isinstance(self.trading_enabled, bool):
            raise ValueError("Handelsplanning moet ja of nee zijn")
        if (
            not isinstance(self.trading_profile, str)
            or self.trading_profile not in {"confort", "trading", "self_use"}
        ):
            raise ValueError("Onbekend handelsprofiel")
        if not isinstance(self.monthly_soc_targets, dict):
            raise ValueError("Maandelijkse SoC-equalizer moet een object zijn")
        for month, target in self.monthly_soc_targets.items():
            if str(month) not in {str(index) for index in range(1, 13)}:
                raise ValueError("Maand in SoC-equalizer moet 1 tot 12 zijn")
            if not isfinite(float(target)) or not 0 <= float(target) <= 100:
                raise ValueError("Doel-SoC in SoC-equalizer moet tussen 0 en 100% liggen")
        if not isinstance(self.comfort_forecast_hours, int) or not 24 <= self.comfort_forecast_hours <= 48:
            raise ValueError("Confort-voorspelvenster moet 24 tot 48 uur zijn")
        if not isinstance(self.self_use_forecast_hours, int) or not 24 <= self.self_use_forecast_hours <= 48:
            raise ValueError("Self-use-voorspelvenster moet 24 tot 48 uur zijn")
        if self.smart_charge_price_mode not in {"relative", "fixed"}:
            raise ValueError("Slimme laadprijs moet 'relative' of 'fixed' zijn")
        if not isinstance(self.forecast_d2_prices_enabled, bool):
            raise ValueError("D+2-prijsprognose moet ja of nee zijn")
        if not isinstance(self.da_price_forecast_enabled, bool):
            raise ValueError("DA-prijsforecaster moet ja of nee zijn")
        if self.da_price_forecast_enabled and self.tariff_provider != "energy_knights":
            raise ValueError("DA-prijsforecaster vereist de Energy Knights-prijsprovider")
        if (
            not isfinite(self.ttf_gas_eur_mwh)
            or self.ttf_gas_eur_mwh < 0
            or not isfinite(self.ets_co2_eur_ton)
            or self.ets_co2_eur_ton < 0
        ):
            raise ValueError("TTF-gas- en ETS-prijzen moeten niet-negatieve eindige bedragen zijn")
        if (
            not isinstance(self.da_calibration_window_days, int)
            or isinstance(self.da_calibration_window_days, bool)
            or self.da_calibration_window_days not in {30, 90, 180, 365}
        ):
            raise ValueError("Kalibratievenster moet 30, 90, 180 of 365 dagen zijn")
        if not isinstance(self.ev_enabled, bool) or not isinstance(self.electric_heating_enabled, bool):
            raise ValueError("EV- en elektrische-verwarmingsopties moeten ja of nee zijn")
        if (
            not isinstance(self.ev_plug_in_hour, int)
            or isinstance(self.ev_plug_in_hour, bool)
            or not isinstance(self.ev_departure_hour, int)
            or isinstance(self.ev_departure_hour, bool)
            or not 0 <= self.ev_plug_in_hour <= 23
            or not 0 <= self.ev_departure_hour <= 23
            or self.ev_plug_in_hour == self.ev_departure_hour
        ):
            raise ValueError("EV-laadvenster vereist verschillende uren tussen 0 en 23")
        ev_window_hours = (self.ev_departure_hour - self.ev_plug_in_hour) % 24
        if (
            not isfinite(self.ev_daily_charge_kwh)
            or self.ev_daily_charge_kwh < 0
            or not isfinite(self.ev_max_charge_kw)
            or self.ev_max_charge_kw <= 0
            or (
                self.ev_enabled
                and (
                    self.ev_daily_charge_kwh <= 0
                    or self.ev_daily_charge_kwh > self.ev_max_charge_kw * ev_window_hours
                )
            )
        ):
            raise ValueError("EV-dagenergie moet positief zijn en binnen laadvermogen/-venster passen")
        if self.heating_system_type not in {"resistance", "heat_pump"}:
            raise ValueError("Onbekend type elektrisch verwarmingssysteem")
        if (
            not isfinite(self.heating_setpoint_c)
            or not 10 <= self.heating_setpoint_c <= 30
            or not isfinite(self.heating_heat_loss_kw_per_c)
            or self.heating_heat_loss_kw_per_c < 0
            or not isfinite(self.heating_max_power_kw)
            or self.heating_max_power_kw <= 0
            or not isfinite(self.heat_pump_cop_at_7c)
            or not 1 <= self.heat_pump_cop_at_7c <= 6
            or (
                self.electric_heating_enabled
                and self.heating_heat_loss_kw_per_c <= 0
            )
        ):
            raise ValueError("Instellingen voor elektrische verwarming of warmtepomp zijn ongeldig")
        if (
            not isfinite(self.pv_temperature_coefficient_pct_per_c)
            or not -1.0 <= self.pv_temperature_coefficient_pct_per_c < 0
            or not isfinite(self.pv_noct_c)
            or not 20 <= self.pv_noct_c <= 80
        ):
            raise ValueError("PV-temperatuurcoëfficiënt of NOCT valt buiten het geldige bereik")
        if not isfinite(self.battery_capacity_kwh) or self.battery_capacity_kwh <= 0:
            raise ValueError("Batterijcapaciteit moet groter dan nul zijn")
        if not isfinite(self.battery_max_power_kw) or self.battery_max_power_kw <= 0:
            raise ValueError("Maximaal batterijvermogen moet groter dan nul zijn")
        if (
            not isfinite(self.smart_charge_discount_pct)
            or not 0 <= self.smart_charge_discount_pct <= 100
            or not isfinite(self.smart_charge_fixed_price_eur_kwh)
            or self.smart_charge_fixed_price_eur_kwh < 0
            or not isfinite(self.smart_charge_target_soc)
            or not self.battery_min_soc <= self.smart_charge_target_soc <= self.battery_max_soc
        ):
            raise ValueError("Slimme laadinstellingen liggen buiten het geldige bereik")
        if (
            not isfinite(self.minimum_trade_profit_eur_kwh)
            or self.minimum_trade_profit_eur_kwh < 0
        ):
            raise ValueError("Minimum handelswinst moet een niet-negatief, eindig bedrag zijn")
        if (
            not isfinite(self.minimum_trade_energy_kwh)
            or self.minimum_trade_energy_kwh <= 0
            or self.minimum_trade_energy_kwh > self.battery_max_power_kw * 0.25
        ):
            raise ValueError(
                "Minimum handelsenergie moet positief zijn en haalbaar binnen één kwartier"
            )
        if (
            not isfinite(self.electricity_network_tariff_eur_kwh)
            or self.electricity_network_tariff_eur_kwh < 0
            or not isfinite(self.excise_electricity_eur_kwh)
            or self.excise_electricity_eur_kwh < 0
            or not isfinite(self.vat_electricity_pct)
            or not 0 <= self.vat_electricity_pct <= 100
        ):
            raise ValueError("Net-, accijns- en btw-tarieven moeten geldige niet-negatieve bedragen zijn")
        if (
            not isfinite(self.charge_efficiency)
            or not 0 < self.charge_efficiency <= 1
            or not isfinite(self.discharge_efficiency)
            or not 0 < self.discharge_efficiency <= 1
        ):
            raise ValueError("Laad- en ontlaadrendement moeten tussen 0 en 100% liggen")
        if (
            not isfinite(self.battery_min_soc)
            or not isfinite(self.battery_reserve_soc)
            or not isfinite(self.battery_max_soc)
            or not 0 <= self.battery_min_soc <= self.battery_max_soc <= 100
            or not 0 <= self.battery_reserve_soc <= 100
        ):
            raise ValueError("Batterijreserve moet tussen 0 en 100% liggen en de SoC-limieten moeten geldig zijn")
        if not isinstance(self.fluvius_tariff_year, int) or not 2020 <= self.fluvius_tariff_year <= 2100:
            raise ValueError("Fluvius-tariefjaar moet een geldig jaar zijn")
        if not self.pv_strings:
            raise ValueError("Configureer minstens één PV-string")
        for index, string in enumerate(self.pv_strings, 1):
            try:
                peak_kw = float(string["peak_kw"])
                tilt = float(string["tilt"])
                azimuth = float(string["azimuth"])
                name = str(string["name"]).strip()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"PV-string {index} mist geldige naam, kWp, tilt of azimut") from exc
            if not name or peak_kw <= 0 or not 0 <= tilt <= 90 or not -180 <= azimuth <= 180:
                raise ValueError(f"PV-string {index}: naam, kWp, tilt (0–90°) of azimut (-180–180°) is ongeldig")
            if not all(isfinite(value) for value in (peak_kw, tilt, azimuth)):
                raise ValueError(f"PV-string {index}: waarden moeten eindige getallen zijn")
        required = {"soc_percent", "pv_kw", "load_kw"}
        if not isinstance(self.modbus_registers, dict):
            raise ValueError("Modbus-registers moeten een mapping zijn")
        if self.modbus_enabled and not required.issubset(self.modbus_registers):
            missing = ", ".join(sorted(required - self.modbus_registers.keys()))
            raise ValueError(f"Modbus-uitlezing vereist registers voor: {missing}")
        for metric, register in self.modbus_registers.items():
            if metric not in {"soc_percent", "pv_kw", "load_kw", "grid_kw", "battery_kw"}:
                raise ValueError(f"Onbekende Modbus-meetwaarde: {metric}")
            if not isinstance(register, dict):
                raise ValueError(f"Modbus-register voor {metric} moet een mapping zijn")
            try:
                address = int(register["address"])
                scale = float(register.get("scale", 1.0))
                register_type = register.get("type", "input")
                words = int(register.get("words", 1))
                word_order = register.get("word_order", "big")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Modbus-register voor {metric} is ongeldig") from exc
            if (
                not 0 <= address <= 65535
                or not isfinite(scale)
                or scale <= 0
                or register_type not in {"input", "holding"}
                or words not in {1, 2}
                or word_order not in {"big", "little"}
                or address + words > 65536
            ):
                raise ValueError(f"Modbus-register voor {metric}: adres, schaal of registertype is ongeldig")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EMSConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            values: Any = yaml.safe_load(handle) or {}
        if not isinstance(values, dict):
            raise ValueError("EMS configuration must be a YAML mapping")
        known = cls.__dataclass_fields__
        config = cls(**{key: value for key, value in values.items() if key in known})
        config.validate()
        return config


@dataclass
class SystemState:
    timestamp: str
    soc_percent: float
    pv_kw: float
    load_kw: float
    grid_kw: float = 0.0
    battery_kw: float = 0.0
    mode: str = "DRY-RUN"


@dataclass
class ForecastData:
    timestamps: list[str]
    load_kw: list[float]
    pv_kw: list[float]
    import_price_eur_kwh: list[float]
    export_price_eur_kwh: list[float]
    source: str = "simulation"
    estimated_price: list[bool] = field(default_factory=list)
    price_available: list[bool] = field(default_factory=list)
    temperature_c: list[float] = field(default_factory=list)
    ev_load_kw: list[float] = field(default_factory=list)
    heating_load_kw: list[float] = field(default_factory=list)


@dataclass
class PVForecastData:
    timestamps: list[str]
    pv_kw: list[float]
    temperature_c: list[float]
    source: str = "Open-Meteo"


@dataclass
class ScheduleResult:
    timestamps: list[str]
    battery_kw: list[float]
    soc_percent: list[float]
    import_kw: list[float]
    export_kw: list[float]
    objective_eur: float
    solver_status: str
    source: str = "milp"
    plan_explanations: list[dict[str, str | float]] = field(default_factory=list)
    optimizer_details: dict[str, Any] = field(default_factory=dict)
    pv_curtail_kw: list[float] = field(default_factory=list)


@dataclass
class CycleResult:
    state: SystemState
    forecast: ForecastData
    schedule: ScheduleResult
    warnings: list[str] = field(default_factory=list)
    current_monthly_peak_kw: float = 0.0
    capacity_peak_floor_kw: float = 2.5
    minimum_trade_soc_percent: float = 25.0
    minimum_home_soc_percent: float = 15.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": vars(self.state),
            "forecast": vars(self.forecast),
            "schedule": vars(self.schedule),
            "warnings": self.warnings,
            "current_monthly_peak_kw": self.current_monthly_peak_kw,
            "capacity_peak_floor_kw": self.capacity_peak_floor_kw,
            "minimum_trade_soc_percent": self.minimum_trade_soc_percent,
            "minimum_home_soc_percent": self.minimum_home_soc_percent,
        }
