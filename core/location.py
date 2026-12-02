from __future__ import annotations

import threading
import time
import re
from typing import Any

import requests

from core.fluvius import operator_for_municipality

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_POSTCODE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_request_lock = threading.Lock()
_last_request_at = 0.0


def _municipality(address: dict[str, Any]) -> str:
    for key in ("municipality", "city", "town", "village", "county"):
        value = address.get(key)
        if value:
            return str(value)
    return ""


def geocode_address(query: str, timeout: float = 10.0) -> list[dict[str, Any]]:
    global _last_request_at
    query = query.strip()
    if len(query) < 5:
        raise ValueError("Vul een volledig adres in (straat, huisnummer en gemeente)")
    postcode_match = _POSTCODE.search(query)
    requested_postcode = postcode_match.group(1) if postcode_match else ""
    with _request_lock:
        wait = 1.0 - (time.monotonic() - _last_request_at)
        if wait > 0:
            time.sleep(wait)
        response = requests.get(
            NOMINATIM_URL,
            params={
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "countrycodes": "be",
                "limit": 10,
                "accept-language": "nl",
            },
            headers={"User-Agent": "EngMaSys-EMS/1.0 (local energy management application)"},
            timeout=timeout,
        )
        _last_request_at = time.monotonic()
    response.raise_for_status()
    candidates = []
    for item in response.json():
        address = item.get("address") or {}
        postal_code = str(address.get("postcode", ""))
        if requested_postcode and requested_postcode not in _POSTCODE.findall(postal_code):
            continue
        municipality = _municipality(address)
        candidates.append({
            "display_name": item.get("display_name", ""),
            "latitude": float(item["lat"]),
            "longitude": float(item["lon"]),
            "municipality": municipality,
            "postal_code": postal_code,
            "province": str(address.get("state", "")),
            "fluvius_operator": operator_for_municipality(municipality),
        })
    return candidates
