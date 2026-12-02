from __future__ import annotations

from datetime import datetime
from math import exp

from core.storage import EMSStorage


class LoadLearner:
    def __init__(self, storage: EMSStorage, alpha: float = 0.2) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.storage = storage
        self.alpha = alpha

    @staticmethod
    def day_type(timestamp: datetime) -> str:
        return "weekend" if timestamp.weekday() >= 5 else "weekday"

    @staticmethod
    def quarter(timestamp: datetime) -> int:
        return timestamp.hour * 4 + timestamp.minute // 15

    @staticmethod
    def calculate_load(pv_kw: float, grid_kw: float, battery_kw: float) -> float:
        """Recover house load; grid and battery power are positive for import/charging."""
        return max(0.0, pv_kw + grid_kw - battery_kw)

    def observe(
        self,
        timestamp: datetime,
        pv_kw: float,
        grid_kw: float,
        battery_kw: float,
    ) -> float:
        load_kw = self.calculate_load(pv_kw, grid_kw, battery_kw)
        day_type = self.day_type(timestamp)
        quarter = self.quarter(timestamp)
        self.storage.update_profile(day_type, quarter, load_kw, self.alpha)
        self.storage.record_measurement(timestamp.isoformat(), day_type, quarter, load_kw)
        return load_kw

    def predict(self, timestamps: list[datetime], observed_load_kw: float | None = None) -> list[float]:
        profiles = {
            "weekday": self.storage.get_profile("weekday"),
            "weekend": self.storage.get_profile("weekend"),
        }
        raw = [
            profiles[self.day_type(stamp)].get(self.quarter(stamp), 0.6)
            for stamp in timestamps
        ]
        if observed_load_kw is None or not timestamps:
            return raw

        recent = timestamps[0]
        profile_load = profiles[self.day_type(recent)].get(self.quarter(recent), 0.6)
        if profile_load < 0.15 or observed_load_kw < 0:
            return raw
        ratio = min(2.0, max(0.5, observed_load_kw / profile_load))
        if abs(ratio - 1.0) < 0.2:
            return raw

        return [
            max(0.0, load * (1.0 + (ratio - 1.0) * exp(-index / 8)))
            if index < 12 else load
            for index, load in enumerate(raw)
        ]
