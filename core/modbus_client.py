from __future__ import annotations

import inspect
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from core.models import EMSConfig
from core.models import SystemState

logger = logging.getLogger(__name__)


class SolisModbusClient:
    """Conservative Modbus writer; refuses writes without an explicitly verified RAM register."""

    def __init__(self, config: EMSConfig) -> None:
        self.config = config

    def read_state(self, timestamp: datetime) -> SystemState:
        required = {"soc_percent", "pv_kw", "load_kw"}
        missing = required - self.config.modbus_registers.keys()
        if missing:
            raise ValueError(f"Configureer Modbus-registers voor: {', '.join(sorted(missing))}")
        from pymodbus.client import ModbusTcpClient

        client = ModbusTcpClient(
            self.config.modbus_host,
            port=self.config.modbus_port,
            timeout=3,
        )
        try:
            if not client.connect():
                raise ConnectionError(
                    f"Kan geen verbinding maken met Modbus-proxy "
                    f"{self.config.modbus_host}:{self.config.modbus_port}"
                )
            values = {
                metric: self._read_register(client, metric, register)
                for metric, register in self.config.modbus_registers.items()
            }
        finally:
            client.close()

        pv_kw = values["pv_kw"]
        load_kw = values["load_kw"]
        battery_kw = values.get("battery_kw", 0.0)
        grid_kw = values.get("grid_kw", load_kw - pv_kw + battery_kw)
        return SystemState(
            timestamp=timestamp.astimezone(ZoneInfo("Europe/Brussels")).isoformat(),
            soc_percent=values["soc_percent"],
            pv_kw=pv_kw,
            load_kw=load_kw,
            grid_kw=grid_kw,
            battery_kw=battery_kw,
            mode="DRY-RUN",
        )

    def _read_register(self, client: object, metric: str, config: dict[str, object]) -> float:
        address = int(config["address"])
        register_type = str(config.get("type", "input"))
        method = getattr(
            client,
            "read_input_registers" if register_type == "input" else "read_holding_registers",
        )
        parameters = inspect.signature(method).parameters
        unit_key = next(
            (key for key in ("device_id", "slave", "unit") if key in parameters),
            None,
        )
        words = int(config.get("words", 1))
        kwargs = {"count": words}
        if unit_key:
            kwargs[unit_key] = self.config.modbus_unit_id
        response = method(address, **kwargs)
        if response.isError() or len(response.registers) < words:
            raise RuntimeError(f"Modbus uitlezen van {metric} op register {address} is mislukt: {response}")
        registers = response.registers[:words]
        if config.get("word_order", "big") == "little":
            registers = list(reversed(registers))
        raw_value = 0
        for word in registers:
            raw_value = (raw_value << 16) | int(word)
        bit_count = 16 * words
        if config.get("signed", False) and raw_value >= 1 << (bit_count - 1):
            raw_value -= 1 << bit_count
        return raw_value * float(config.get("scale", 1.0))

    def write_battery_setpoint(self, power_kw: float) -> None:
        if self.config.dry_run:
            logger.info("DRY-RUN: would request battery setpoint %.2f kW", power_kw)
            return
        register = self.config.volatile_control_register
        if register is None:
            raise RuntimeError("Live write refused: no verified volatile RAM register is configured")
        if not 0 <= register <= 65535:
            raise ValueError("volatile_control_register must be between 0 and 65535")

        from pymodbus.client import ModbusTcpClient

        raw_value = round(power_kw * 100)
        if not -32768 <= raw_value <= 32767:
            raise ValueError("Setpoint exceeds the configured signed 16-bit register range")
        encoded = raw_value if raw_value >= 0 else raw_value + 65536
        client = ModbusTcpClient(self.config.modbus_host, port=self.config.modbus_port, timeout=3)
        try:
            if not client.connect():
                raise ConnectionError(f"Unable to connect to Modbus proxy at {self.config.modbus_host}:{self.config.modbus_port}")
            parameters = inspect.signature(client.write_register).parameters
            unit_key = "device_id" if "device_id" in parameters else "slave"
            response = client.write_register(
                register,
                encoded,
                **{unit_key: self.config.modbus_unit_id},
            )
            if response.isError():
                raise RuntimeError(f"Solis rejected the volatile-register write: {response}")
        finally:
            client.close()
