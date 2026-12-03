from __future__ import annotations

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import requests

from core.forecasters import ForecastError, TariffAdapter
from core.models import EMSConfig
from core.storage import EMSStorage

BRUSSELS = ZoneInfo("Europe/Brussels")
CACHE_SECONDS = 30 * 60
DYNAMIC_PRICE_FORECAST_HOURS = 48
FEATURE_NAMES = (
    "be_wind_cf",
    "be_offshore_wind_cf",
    "de_wind_cf",
    "nl_wind_cf",
    "cwe_wind_cf",
    "cwe_solar_wm2",
    "be_hdd_15",
    "fr_hdd_15",
    "marginal_gas_eur_mwh",
    "gas_x_residual_proxy",
    "hour_sin_24",
    "hour_cos_24",
    "hour_sin_12",
    "hour_cos_12",
    "is_saturday",
    "is_sunday",
    "is_be_public_holiday",
)

NODES: dict[str, dict[str, Any]] = {
    "be_central": {
        "latitude": 50.90,
        "longitude": 4.40,
        "minutely": ("temperature_2m", "shortwave_radiation"),
        "hourly": ("wind_speed_100m",),
    },
    "be_offshore": {
        "latitude": 51.55,
        "longitude": 2.95,
        "minutely": (),
        "hourly": ("wind_speed_100m",),
    },
    "de_north": {
        "latitude": 53.50,
        "longitude": 8.50,
        "minutely": ("shortwave_radiation",),
        "hourly": ("wind_speed_100m",),
    },
    "nl_coast": {
        "latitude": 52.45,
        "longitude": 4.55,
        "minutely": ("shortwave_radiation",),
        "hourly": ("wind_speed_100m",),
    },
    "fr_north_central": {
        "latitude": 47.90,
        "longitude": 1.90,
        "minutely": ("temperature_2m", "shortwave_radiation"),
        "hourly": (),
    },
}

logger = logging.getLogger(__name__)


class DayAheadPriceForecaster:
    def __init__(
        self,
        config: EMSConfig,
        storage: EMSStorage,
        model_path: str | Path | None = None,
        timeout: float = 12.0,
    ) -> None:
        self.config = config
        self.storage = storage
        self.tariffs = TariffAdapter(config, timeout=timeout)
        self.timeout = timeout
        self.model_path = Path(model_path) if model_path is not None else None
        self._model: dict[str, Any] | None = None
        self._holidays = holidays.country_holidays("BE")
        self.last_forecast_warning: str | None = None
        self.last_official_source: str | None = None
        self._load_model()

    def get_72h_price_forecast(
        self,
        timestamps: list[datetime] | None = None,
        force_weather_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        stamps = timestamps or self._forecast_timestamps()
        if len(stamps) != 288:
            raise ValueError("DA-prijsprognose vereist exact 288 kwartieren")
        weather = self._fetch_forecast_weather(stamps, force=force_weather_refresh)
        features = self._feature_rows(stamps, weather)
        prediction_count = min(len(stamps), DYNAMIC_PRICE_FORECAST_HOURS * 4)
        predicted = self._predict(features[:prediction_count])
        official_prices, official_source, warning = self._official_prices(stamps)
        self.last_forecast_warning = warning
        self.last_official_source = official_source

        rows: list[dict[str, Any]] = []
        for index, (stamp, feature) in enumerate(zip(stamps, features)):
            official = official_prices.get(int(stamp.timestamp()))
            prediction = float(predicted[index]) if index < prediction_count else None
            blended = official if official is not None else prediction
            rows.append({
                "timestamp": stamp.isoformat(),
                "predicted_eur_mwh": prediction,
                "official_epex_eur_mwh": official,
                "blended_eur_mwh": float(blended) if blended is not None else None,
                "price_available": blended is not None,
                "cwe_wind_cf": feature["cwe_wind_cf"],
                "cwe_solar_wm2": feature["cwe_solar_wm2"],
                "be_temperature_c": weather["be_central"]["temperature_2m"][index],
                "fr_temperature_c": weather["fr_north_central"]["temperature_2m"][index],
            })
        return rows

    def get_emhass_price_forecast(self, timestamps: list[datetime] | None = None) -> list[float]:
        """Return the blended Belgian spot forecast in €/kWh for EMHASS."""
        rows = self.get_72h_price_forecast(timestamps)
        return [price / 1000.0 for price in self._complete_blended_prices(rows)]

    def _complete_blended_prices(self, rows: list[dict[str, Any]]) -> list[float]:
        available = [
            float(row["blended_eur_mwh"])
            for row in rows
            if row["blended_eur_mwh"] is not None
        ]
        if not available:
            raise ForecastError("Geen bekende of voorspelde day-aheadprijzen beschikbaar")
        neutral = float(np.median(available))
        return [
            float(row["blended_eur_mwh"])
            if row["blended_eur_mwh"] is not None else neutral
            for row in rows
        ]

    def get_emhass_price_forecasts(
        self,
        timestamps: list[datetime] | None = None,
    ) -> dict[str, list[float]]:
        rows = self.get_72h_price_forecast(timestamps)
        belpex_prices = self._complete_blended_prices(rows)
        purchase, injection = self.tariffs.belpex_prices_to_energy_knights(belpex_prices)
        return {
            "load_cost_forecast": purchase,
            "prod_price_forecast": injection,
        }

    def model_status(self) -> dict[str, Any]:
        if self._model is None:
            return {
                "calibrated": False,
                "status": "Heuristic Fallback",
                "training_days": 0,
                "mae_eur_mwh": None,
                "r2": None,
                "last_updated": None,
            }
        return {
            "calibrated": True,
            "status": f"Calibrated on {self._model['training_days']} days",
            "training_days": self._model["training_days"],
            "mae_eur_mwh": self._model["mae_eur_mwh"],
            "r2": self._model["r2"],
            "last_updated": self._model["last_updated"],
        }

    def calibrate_model(self) -> dict[str, Any]:
        days = self.config.da_calibration_window_days
        end_date = datetime.now(BRUSSELS).date() - timedelta(days=5)
        start_date = end_date - timedelta(days=days)
        start = datetime.combine(start_date, time.min, BRUSSELS)
        end = datetime.combine(end_date, time.min, BRUSSELS)
        start_epoch = int(start.astimezone(timezone.utc).timestamp())
        end_epoch = int(end.astimezone(timezone.utc).timestamp())
        samples = self.storage.get_da_training_samples(start_epoch, end_epoch)

        try:
            timestamps = self._quarter_hour_timestamps(start, end)
            prices = self._fetch_historical_prices(start_date, end_date)
            weather = self._fetch_historical_weather(timestamps)
            features = self._feature_rows(timestamps, weather)
            epochs = [int(stamp.timestamp()) for stamp in timestamps]
            price_values = self._interpolate_prices(prices, epochs)
            fresh_samples = [
                (epoch, price, feature)
                for epoch, price, feature in zip(epochs, price_values, features)
                if math.isfinite(price)
            ]
            self.storage.store_da_training_samples(fresh_samples)
            samples = self.storage.get_da_training_samples(start_epoch, end_epoch)
        except (ForecastError, requests.RequestException, ValueError, KeyError) as exc:
            if not samples:
                self._activate_heuristic_fallback()
                return self.model_status() | {
                    "message": f"Historische kalibratie-data niet beschikbaar: {exc}"
                }
            logger.warning("Using cached DA training samples; refresh failed: %s", exc)

        training_dates = {
            datetime.fromtimestamp(epoch, timezone.utc).astimezone(BRUSSELS).date()
            for epoch, _, _ in samples
        }
        training_days = len(training_dates)
        if training_days < 14:
            self._activate_heuristic_fallback()
            return self.model_status() | {
                "message": (
                    f"Historische EPEX-data bevatten slechts {training_days} dagen; "
                    "minstens 14 dagen zijn vereist."
                )
            }

        matrix = np.asarray([
            [sample[2].get(name, 0.0) for name in FEATURE_NAMES]
            for sample in samples
        ], dtype=float)
        target = np.asarray([sample[1] for sample in samples], dtype=float)
        means = matrix.mean(axis=0)
        scales = matrix.std(axis=0)
        scales[scales < 1e-9] = 1.0
        normalized = (matrix - means) / scales
        centered_target = target - target.mean()
        alpha = 10.0
        coefficients = np.linalg.solve(
            normalized.T @ normalized + alpha * np.eye(len(FEATURE_NAMES)),
            normalized.T @ centered_target,
        )
        intercept = float(target.mean())
        fitted = normalized @ coefficients + intercept
        residuals = target - fitted
        total_variance = float(np.sum((target - target.mean()) ** 2))
        r2 = 1.0 - float(np.sum(residuals**2)) / total_variance if total_variance else 0.0
        self._model = {
            "feature_names": list(FEATURE_NAMES),
            "coefficients": coefficients.tolist(),
            "means": means.tolist(),
            "scales": scales.tolist(),
            "intercept": intercept,
            "training_days": training_days,
            "training_start": start_date.isoformat(),
            "training_end": end_date.isoformat(),
            "r2": r2,
            "mae_eur_mwh": float(np.mean(np.abs(residuals))),
            "last_updated": datetime.now(BRUSSELS).isoformat(),
        }
        self._save_model()
        return self.model_status() | {
            "training_start": self._model["training_start"],
            "training_end": self._model["training_end"],
            "message": "Ridge-model getraind en lokaal opgeslagen.",
        }

    def _activate_heuristic_fallback(self) -> None:
        self._model = None
        if self.model_path is not None:
            self.model_path.unlink(missing_ok=True)

    def _forecast_timestamps(self) -> list[datetime]:
        now = datetime.now(BRUSSELS)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        utc_start = start.astimezone(timezone.utc)
        return [
            (utc_start + timedelta(minutes=15 * index)).astimezone(BRUSSELS)
            for index in range(288)
        ]

    @staticmethod
    def _quarter_hour_timestamps(start: datetime, end: datetime) -> list[datetime]:
        utc_start = start.astimezone(timezone.utc)
        utc_end = end.astimezone(timezone.utc)
        intervals = int((utc_end - utc_start).total_seconds() // 900)
        return [
            (utc_start + timedelta(minutes=15 * index)).astimezone(BRUSSELS)
            for index in range(intervals)
        ]

    def _fetch_forecast_weather(
        self,
        timestamps: list[datetime],
        force: bool = False,
    ) -> dict[str, dict[str, list[float]]]:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                name: executor.submit(self._forecast_node, name, node, timestamps, force)
                for name, node in NODES.items()
            }
            return {name: future.result() for name, future in futures.items()}

    def _forecast_node(
        self,
        name: str,
        node: dict[str, Any],
        timestamps: list[datetime],
        force: bool = False,
    ) -> dict[str, list[float]]:
        cache_key = f"da_weather_forecast_{name}"
        cached = None if force else self.storage.load_recent_forecast(cache_key, CACHE_SECONDS)
        if cached is not None:
            old_epochs = np.asarray(cached.get("timestamps", []), dtype=float)
            target_epochs = np.asarray(
                [int(stamp.timestamp()) for stamp in timestamps],
                dtype=float,
            )
            old_series = cached.get("series", {})
            if (
                old_epochs.size >= 2
                and old_series
                and old_epochs[0] - CACHE_SECONDS <= target_epochs[0]
                and old_epochs[-1] + CACHE_SECONDS >= target_epochs[-1]
            ):
                try:
                    return {
                        variable: np.interp(
                            target_epochs,
                            old_epochs,
                            np.asarray(values, dtype=float),
                        ).tolist()
                        for variable, values in old_series.items()
                    }
                except (TypeError, ValueError):
                    logger.warning("Ignoring malformed DA weather cache for %s", name)
        params: dict[str, Any] = {
            "latitude": node["latitude"],
            "longitude": node["longitude"],
            "forecast_days": max(
                3,
                (
                    timestamps[-1].astimezone(BRUSSELS).date()
                    - timestamps[0].astimezone(BRUSSELS).date()
                ).days + 1,
            ),
            "timezone": "UTC",
            "wind_speed_unit": "ms",
        }
        if node["minutely"]:
            params["minutely_15"] = ",".join(node["minutely"])
        hourly_fields = tuple(dict.fromkeys((*node["minutely"], *node["hourly"])))
        if hourly_fields:
            params["hourly"] = ",".join(hourly_fields)
        response = requests.get(
            self.config.forecast_url,
            params=params,
            timeout=self.timeout,
        )
        response.raise_for_status()
        series = self._parse_weather_series(response.json(), node, timestamps)
        self.storage.save_forecast(cache_key, {
            "timestamps": [int(stamp.timestamp()) for stamp in timestamps],
            "series": series,
        })
        return series

    def _fetch_historical_weather(
        self,
        timestamps: list[datetime],
    ) -> dict[str, dict[str, list[float]]]:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                name: executor.submit(
                    self._historical_node,
                    node,
                    timestamps,
                )
                for name, node in NODES.items()
            }
            return {name: future.result() for name, future in futures.items()}

    def _historical_node(
        self,
        node: dict[str, Any],
        timestamps: list[datetime],
    ) -> dict[str, list[float]]:
        fields = tuple(dict.fromkeys((*node["minutely"], *node["hourly"])))
        params = {
            "latitude": node["latitude"],
            "longitude": node["longitude"],
            "start_date": timestamps[0].astimezone(timezone.utc).date().isoformat(),
            "end_date": timestamps[-1].astimezone(timezone.utc).date().isoformat(),
            "hourly": ",".join(fields),
            "timezone": "UTC",
            "wind_speed_unit": "ms",
        }
        response = requests.get(
            self.config.historical_weather_url,
            params=params,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._parse_weather_series(response.json(), node, timestamps)

    def _parse_weather_series(
        self,
        payload: dict[str, Any],
        node: dict[str, Any],
        timestamps: list[datetime],
    ) -> dict[str, list[float]]:
        target_epochs = np.asarray([stamp.timestamp() for stamp in timestamps], dtype=float)
        output: dict[str, list[float]] = {}
        for variable in (*node["minutely"], *node["hourly"]):
            source = payload.get("minutely_15", {})
            raw_times = source.get("time", [])
            raw_values = source.get(variable, [])
            if raw_times:
                minutely_epochs = [
                    self._parse_utc_epoch(raw_time) for raw_time in raw_times
                ]
                if (
                    min(minutely_epochs) > target_epochs[0]
                    or max(minutely_epochs) < target_epochs[-1]
                ):
                    source = payload.get("hourly", {})
                    raw_times = source.get("time", [])
                    raw_values = source.get(variable, [])
            if not raw_times or not raw_values:
                source = payload.get("hourly", {})
                raw_times = source.get("time", [])
                raw_values = source.get(variable, [])
            if not raw_times or len(raw_times) != len(raw_values):
                raise ForecastError(f"Open-Meteo mist {variable} voor node")
            source_epochs = np.asarray([
                self._parse_utc_epoch(raw_time) for raw_time in raw_times
            ], dtype=float)
            values = np.asarray([
                np.nan if raw is None else float(raw)
                for raw in raw_values
            ], dtype=float)
            valid = np.isfinite(values)
            if not np.any(valid):
                raise ForecastError(f"Open-Meteo heeft geen geldige {variable}-waarden")
            output[variable] = np.interp(
                target_epochs,
                source_epochs[valid],
                values[valid],
            ).tolist()
        return output

    @staticmethod
    def _parse_utc_epoch(raw_time: Any) -> float:
        stamp = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).timestamp()

    def _fetch_historical_prices(self, start: date, end: date) -> dict[int, float]:
        start_epoch = int(datetime.combine(start, time.min, BRUSSELS).timestamp())
        end_epoch = int(datetime.combine(end, time.min, BRUSSELS).timestamp())
        try:
            prices = self._finite_prices(self.tariffs.fetch_belpex_price_map(start, end))
            if prices:
                cached = self.storage.get_da_epex_prices(start_epoch, end_epoch)
                cached.update(prices)
                self.storage.store_da_epex_prices(prices)
                return cached
        except (ForecastError, requests.RequestException, ValueError, KeyError) as exc:
            cached = self.storage.get_da_epex_prices(start_epoch, end_epoch)
            if cached:
                logger.warning("Using cached historical EPEX prices; refresh failed: %s", exc)
                return cached
            raise
        return self.storage.get_da_epex_prices(start_epoch, end_epoch)

    def _official_prices(
        self,
        timestamps: list[datetime],
    ) -> tuple[dict[int, float], str, str | None]:
        start = timestamps[0].astimezone(BRUSSELS).date()
        end = timestamps[-1].astimezone(BRUSSELS).date() + timedelta(days=1)
        start_epoch = int(timestamps[0].timestamp())
        end_epoch = int(timestamps[-1].timestamp()) + 900
        cached = self.storage.get_da_epex_prices(start_epoch, end_epoch)
        try:
            prices = self._finite_prices(self.tariffs.fetch_belpex_price_map(start, end))
            if prices:
                cached.update(prices)
                self.storage.store_da_epex_prices(prices)
                return cached, "Energy-Charts BE", None
            if cached:
                return cached, "lokale Energy-Charts-cache", "Energy-Charts gaf geen actuele prijspunten terug."
            return {}, "Energy-Charts BE", None
        except (ForecastError, requests.RequestException, ValueError, KeyError) as exc:
            if not cached:
                raise RuntimeError(f"Officiële Belgische EPEX-prijzen niet beschikbaar: {exc}") from exc
            return cached, "lokale Energy-Charts-cache", str(exc)

    @staticmethod
    def _wind_capacity_factor(speed_m_s: float) -> float:
        if not 3.0 <= speed_m_s <= 25.0:
            return 0.0
        return min(1.0, max(0.0, ((speed_m_s - 3.0) / 9.5) ** 2.2))

    def _feature_rows(
        self,
        timestamps: list[datetime],
        weather: dict[str, dict[str, list[float]]],
    ) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        marginal_gas = self.config.ttf_gas_eur_mwh / 0.55 + self.config.ets_co2_eur_ton * 0.37
        for index, stamp in enumerate(timestamps):
            be_wind = self._wind_capacity_factor(weather["be_central"]["wind_speed_100m"][index])
            be_offshore = self._wind_capacity_factor(weather["be_offshore"]["wind_speed_100m"][index])
            de_wind = self._wind_capacity_factor(weather["de_north"]["wind_speed_100m"][index])
            nl_wind = self._wind_capacity_factor(weather["nl_coast"]["wind_speed_100m"][index])
            solar = (
                0.45 * weather["de_north"]["shortwave_radiation"][index]
                + 0.25 * weather["nl_coast"]["shortwave_radiation"][index]
                + 0.20 * weather["be_central"]["shortwave_radiation"][index]
                + 0.10 * weather["fr_north_central"]["shortwave_radiation"][index]
            )
            be_temperature = weather["be_central"]["temperature_2m"][index]
            fr_temperature = weather["fr_north_central"]["temperature_2m"][index]
            renewable_proxy = min(1.0, max(
                0.0,
                0.20 * be_wind + 0.15 * be_offshore + 0.30 * de_wind
                + 0.20 * nl_wind + 0.15 * min(1.0, solar / 800.0),
            ))
            residual_proxy = 1.0 - renewable_proxy
            local = stamp.astimezone(BRUSSELS)
            hour = local.hour + local.minute / 60.0
            angle_24 = 2 * math.pi * hour / 24
            angle_12 = 2 * math.pi * hour / 12
            rows.append({
                "be_wind_cf": be_wind,
                "be_offshore_wind_cf": be_offshore,
                "de_wind_cf": de_wind,
                "nl_wind_cf": nl_wind,
                "cwe_wind_cf": (be_wind + de_wind + nl_wind) / 3,
                "cwe_solar_wm2": solar,
                "be_hdd_15": max(0.0, 15.0 - be_temperature),
                "fr_hdd_15": max(0.0, 15.0 - fr_temperature),
                "marginal_gas_eur_mwh": marginal_gas,
                "gas_x_residual_proxy": marginal_gas * residual_proxy,
                "hour_sin_24": math.sin(angle_24),
                "hour_cos_24": math.cos(angle_24),
                "hour_sin_12": math.sin(angle_12),
                "hour_cos_12": math.cos(angle_12),
                "is_saturday": float(local.weekday() == 5),
                "is_sunday": float(local.weekday() == 6),
                "is_be_public_holiday": float(local.date() in self._holidays),
            })
        return rows

    def _predict(self, rows: list[dict[str, float]]) -> list[float]:
        matrix = np.asarray([
            [row.get(name, 0.0) for name in FEATURE_NAMES]
            for row in rows
        ], dtype=float)
        if self._model is None:
            return self._heuristic(rows)
        normalized = (matrix - np.asarray(self._model["means"])) / np.asarray(self._model["scales"])
        return (normalized @ np.asarray(self._model["coefficients"]) + self._model["intercept"]).tolist()

    def _heuristic(self, rows: list[dict[str, float]]) -> list[float]:
        prices: list[float] = []
        for row in rows:
            renewable = min(1.0, max(
                0.0,
                0.20 * row["be_wind_cf"]
                + 0.15 * row["be_offshore_wind_cf"]
                + 0.30 * row["de_wind_cf"]
                + 0.20 * row["nl_wind_cf"]
                + 0.15 * min(1.0, row["cwe_solar_wm2"] / 800.0),
            ))
            price = (
                8.0
                + 0.78 * row["gas_x_residual_proxy"]
                - 18.0 * renewable
                + 1.2 * row["be_hdd_15"]
                + 1.6 * row["fr_hdd_15"]
            )
            prices.append(price)
        return prices

    @staticmethod
    def _interpolate_prices(
        prices: dict[int, float],
        target_epochs: list[int],
    ) -> list[float]:
        if not prices:
            return [math.nan] * len(target_epochs)
        source_epochs = np.asarray(sorted(prices), dtype=float)
        source_prices = np.asarray([prices[int(epoch)] for epoch in source_epochs], dtype=float)
        return np.interp(target_epochs, source_epochs, source_prices).tolist()

    @staticmethod
    def _finite_prices(prices: dict[int, float]) -> dict[int, float]:
        return {
            int(epoch): float(price)
            for epoch, price in prices.items()
            if math.isfinite(float(price))
        }

    def _load_model(self) -> None:
        if self.model_path is None or not self.model_path.exists():
            return
        model = json.loads(self.model_path.read_text(encoding="utf-8"))
        if model.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError(f"DA forecaster model has incompatible features: {self.model_path}")
        arrays = [
            model.get("coefficients"),
            model.get("means"),
            model.get("scales"),
        ]
        if any(not isinstance(values, list) or len(values) != len(FEATURE_NAMES) for values in arrays):
            raise ValueError(f"DA forecaster model has invalid scaler or coefficient dimensions: {self.model_path}")
        numeric_values = [
            *arrays[0],
            *arrays[1],
            *arrays[2],
            model.get("intercept"),
        ]
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in numeric_values
        ):
            raise ValueError(f"DA forecaster model contains non-finite parameters: {self.model_path}")
        self._model = model

    def _save_model(self) -> None:
        if self.model_path is None or self._model is None:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.model_path.with_suffix(self.model_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._model, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.model_path)
