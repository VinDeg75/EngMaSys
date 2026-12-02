from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import requests

from core.models import EMSConfig


@dataclass(frozen=True)
class P1Reading:
    grid_kw: float
    active_power_w: float
    meter_model: str | None


class HomeWizardP1Client:
    def __init__(self, config: EMSConfig) -> None:
        self.config = config

    def read(self) -> P1Reading:
        response = requests.get(
            f"http://{self.config.p1_host}:{self.config.p1_port}/api/v1/data",
            timeout=self.config.p1_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or "active_power_w" not in payload:
            raise ValueError("HomeWizard P1-response mist active_power_w; controleer de meter/API")
        try:
            active_power_w = float(payload["active_power_w"])
        except (TypeError, ValueError) as exc:
            raise ValueError("HomeWizard P1 active_power_w is geen geldig getal") from exc
        if not isfinite(active_power_w):
            raise ValueError("HomeWizard P1 active_power_w moet eindig zijn")
        meter_model = payload.get("meter_model")
        return P1Reading(
            grid_kw=active_power_w / 1000.0,
            active_power_w=active_power_w,
            meter_model=str(meter_model) if meter_model else None,
        )
