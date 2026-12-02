from __future__ import annotations

from copy import deepcopy
from typing import Any


_S6_HYBRID_READ_ONLY_REGISTERS: dict[str, dict[str, Any]] = {
    "soc_percent": {
        "type": "input",
        "address": 33139,
        "words": 1,
        "word_order": "big",
        "scale": 1.0,
        "signed": False,
    },
    "pv_kw": {
        "type": "input",
        "address": 33057,
        "words": 2,
        "word_order": "big",
        "scale": 0.001,
        "signed": False,
    },
    "load_kw": {
        "type": "input",
        "address": 33147,
        "words": 1,
        "word_order": "big",
        "scale": 0.001,
        "signed": False,
    },
}

_SUPPORTED_MODELS = {"solis_s6_eh3p", "solis_s6_eh1p"}


def default_modbus_registers(model: str) -> dict[str, dict[str, Any]]:
    if model not in _SUPPORTED_MODELS:
        raise ValueError(f"Geen standaard Modbus-profiel beschikbaar voor model: {model}")
    return deepcopy(_S6_HYBRID_READ_ONLY_REGISTERS)
