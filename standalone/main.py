from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import yaml

from core.engine import BRUSSELS, EMSEngine
from core.fluvius import FluviusTariffProvider
from core.forecasters import HistoricalWeatherUnavailableError
from core.location import geocode_address
from core.modbus_client import SolisModbusClient
from core.modbus_profiles import default_modbus_registers
from core.models import EMSConfig
from core.p1_client import HomeWizardP1Client

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
engine = EMSEngine(EMSConfig.from_yaml(ROOT / "config.yaml"))
latest: dict[str, Any] | None = None


async def scheduler() -> None:
    global latest
    while True:
        try:
            result = await asyncio.to_thread(engine.run_cycle)
            latest = result.to_dict()
        except Exception:
            logger.exception("Scheduled EMS cycle failed")
        now = datetime.now().astimezone()
        seconds_to_boundary = (15 - now.minute % 15) * 60 - now.second - now.microsecond / 1_000_000
        await asyncio.sleep(max(1, seconds_to_boundary))


async def p1_sampler() -> None:
    while True:
        config = engine.config
        if config.p1_enabled:
            try:
                reading = await asyncio.to_thread(HomeWizardP1Client(config).read)
                engine.storage.record_grid_sample(datetime.now(BRUSSELS), reading.grid_kw)
            except Exception:
                logger.warning("P1 monthly-peak sample failed", exc_info=True)
        now = datetime.now(BRUSSELS)
        next_minute = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
        await asyncio.sleep(max(1.0, (next_minute - now).total_seconds()))


@asynccontextmanager
async def lifespan(_: FastAPI):
    tasks = [asyncio.create_task(scheduler()), asyncio.create_task(p1_sampler())]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="Solis EMS", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "standalone" / "static" / "index.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    if latest is None:
        raise HTTPException(status_code=503, detail="EMS is calculating its first plan")
    return latest


@app.get("/api/forecast/pv-five-days")
def pv_five_day_forecast() -> dict[str, Any]:
    try:
        return asdict(engine.pv_five_day_forecast())
    except Exception as exc:
        logger.warning("Five-day PV forecast failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"PV-voorspelling ophalen mislukt: {exc}") from exc


@app.get("/api/forecast/config")
def get_da_forecast_config() -> dict[str, Any]:
    config = engine.config
    return {
        "da_price_forecast_enabled": config.da_price_forecast_enabled,
        "ttf_gas_eur_mwh": config.ttf_gas_eur_mwh,
        "ets_co2_eur_ton": config.ets_co2_eur_ton,
        "da_calibration_window_days": config.da_calibration_window_days,
    }


@app.put("/api/forecast/config")
def save_da_forecast_config(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "da_price_forecast_enabled",
        "ttf_gas_eur_mwh",
        "ets_co2_eur_ton",
        "da_calibration_window_days",
    }
    unknown = set(payload) - allowed
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Onbekende DA-instellingen: {', '.join(sorted(unknown))}",
        )
    values = asdict(engine.config)
    values.update(payload)
    try:
        config = EMSConfig(**values)
        config.validate()
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    temporary_path = ROOT / "config.yaml.tmp"
    try:
        temporary_path.write_text(
            yaml.safe_dump(asdict(config), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        os.replace(temporary_path, ROOT / "config.yaml")
        engine.configure(config)
    except (OSError, sqlite3.Error) as exc:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Could not save DA forecast configuration")
        raise HTTPException(status_code=500, detail=f"DA-instellingen opslaan mislukt: {exc}") from exc
    return get_da_forecast_config()


@app.get("/api/forecast/da-trend")
async def da_price_trend(force: bool = False) -> dict[str, Any]:
    try:
        rows = await asyncio.to_thread(
            engine.da_price_forecaster.get_72h_price_forecast,
            None,
            force,
        )
        return {
            "rows": rows,
            "model": engine.da_price_forecaster.model_status(),
            "official_price_source": engine.da_price_forecaster.last_official_source,
            "warning": engine.da_price_forecaster.last_forecast_warning,
            "refreshed_at": datetime.now().astimezone().isoformat(),
        }
    except Exception as exc:
        logger.warning("72-hour DA price forecast failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"DA-prijsprognose ophalen mislukt: {exc}") from exc


@app.post("/api/forecast/calibrate")
async def calibrate_da_price_model() -> dict[str, Any]:
    try:
        result = await asyncio.to_thread(engine.da_price_forecaster.calibrate_model)
        return {"model": result}
    except Exception as exc:
        logger.exception("DA price model calibration failed")
        raise HTTPException(status_code=502, detail=f"DA-model kalibreren mislukt: {exc}") from exc


@app.get("/api/forecast/da-trend/emhass")
async def da_price_emhass_export() -> dict[str, Any]:
    try:
        forecasts = await asyncio.to_thread(
            engine.da_price_forecaster.get_emhass_price_forecasts
        )
        return forecasts
    except Exception as exc:
        logger.warning("DA EMHASS price export failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"EMHASS-prijsexport mislukt: {exc}") from exc


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return asdict(engine.config)


@app.put("/api/config")
def save_config(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = EMSConfig.__dataclass_fields__.keys()
    unknown = set(payload) - set(allowed)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Onbekende configuratievelden: {', '.join(sorted(unknown))}")
    if payload.get("dry_run", True) is not True:
        raise HTTPException(status_code=409, detail="Live-bediening blijft vergrendeld; dry_run moet ingeschakeld blijven.")
    values = asdict(engine.config)
    values.update(payload)
    try:
        config = EMSConfig(**values)
        config.validate()
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    temporary_path = ROOT / "config.yaml.tmp"
    try:
        temporary_path.write_text(
            yaml.safe_dump(asdict(config), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        os.replace(temporary_path, ROOT / "config.yaml")
        engine.configure(config)
    except (OSError, sqlite3.Error) as exc:
        temporary_path.unlink(missing_ok=True)
        logger.exception("Could not save EMS configuration")
        raise HTTPException(status_code=500, detail=f"Configuratie opslaan mislukt: {exc}") from exc
    return asdict(engine.config)


@app.get("/api/config/modbus-profile/{model}")
def get_modbus_profile(model: str) -> dict[str, Any]:
    try:
        return {"modbus_registers": default_modbus_registers(model)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/location/geocode")
def geocode(payload: dict[str, Any]) -> dict[str, Any]:
    address = payload.get("address")
    if not isinstance(address, str):
        raise HTTPException(status_code=422, detail="Vul een adres in")
    try:
        return {"results": geocode_address(address)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HistoricalWeatherUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Address geocoding failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Adres opzoeken mislukt: {exc}") from exc


@app.post("/api/config/fluvius-tariff")
def fetch_fluvius_tariff(payload: dict[str, Any]) -> dict[str, Any]:
    operator = payload.get("operator")
    year = payload.get("year")
    if not isinstance(operator, str) or not isinstance(year, int):
        raise HTTPException(status_code=422, detail="Fluvius-netgebied en tariefjaar zijn vereist")
    try:
        tariff = FluviusTariffProvider().fetch(operator, year)
        return asdict(tariff)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Fluvius tariff lookup failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Fluvius-tarieven ophalen mislukt: {exc}") from exc


@app.post("/api/config/test-modbus")
def test_modbus() -> dict[str, Any]:
    try:
        state = SolisModbusClient(engine.config).read_state(datetime.now().astimezone())
        return {"ok": True, "readings": asdict(state)}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Modbus read test failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Modbus uitlezen mislukt: {exc}") from exc


@app.post("/api/config/test-p1")
def test_p1() -> dict[str, Any]:
    try:
        reading = HomeWizardP1Client(engine.config).read()
        month = datetime.now(BRUSSELS).strftime("%Y-%m")
        monthly_peak_kw = engine.storage.get_monthly_peak(month)
        return {
            "ok": True,
            "grid_kw": reading.grid_kw,
            "monthly_peak_kw": monthly_peak_kw,
            "active_power_w": reading.active_power_w,
            "meter_model": reading.meter_model,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("HomeWizard P1 read test failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"HomeWizard P1 uitlezen mislukt: {exc}") from exc


@app.post("/api/recalculate")
async def recalculate() -> dict[str, Any]:
    global latest
    try:
        latest = (await asyncio.to_thread(engine.run_cycle)).to_dict()
        return latest
    except Exception as exc:
        logger.exception("Manual EMS cycle failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/simulate")
async def simulate() -> dict[str, Any]:
    global latest
    try:
        latest = (await asyncio.to_thread(engine.simulate_day_profile)).to_dict()
        return latest
    except Exception as exc:
        logger.exception("Day-profile simulation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/simulate/historical")
async def simulate_historical(payload: dict[str, Any]) -> dict[str, Any]:
    reference_date = payload.get("reference_date")
    days = payload.get("days", 2)
    initial_soc_percent = payload.get("initial_soc_percent", 50.0)
    if not isinstance(reference_date, str):
        raise HTTPException(status_code=422, detail="Referentiedatum moet YYYY-MM-DD zijn")
    if not isinstance(days, int) or isinstance(days, bool):
        raise HTTPException(status_code=422, detail="Aantal dagen moet een geheel getal zijn")
    if not isinstance(initial_soc_percent, (int, float)) or isinstance(initial_soc_percent, bool):
        raise HTTPException(status_code=422, detail="Begin-SoC moet een getal zijn")
    try:
        result = await asyncio.to_thread(
            engine.simulate_historical_period,
            reference_date,
            days,
            float(initial_soc_percent),
        )
        return result.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Historical EMS simulation failed")
        raise HTTPException(status_code=502, detail=f"Historische simulatie mislukt: {exc}") from exc


@app.post("/api/mode")
def set_mode(payload: dict[str, Any]) -> dict[str, str]:
    if payload.get("dry_run") is not True:
        raise HTTPException(
            status_code=409,
            detail="Live mode is locked: live telemetry and verified volatile RAM register mapping are not configured.",
        )
    engine.config.dry_run = True
    return {"mode": "DRY-RUN"}


def main() -> None:
    import uvicorn

    uvicorn.run("standalone.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
