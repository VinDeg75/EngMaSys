import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from core.engine import BRUSSELS, EMSEngine
from core.models import EMSConfig


class HistoricalSimulationTests(unittest.TestCase):
    def test_ev_load_covers_configured_daily_energy_across_overnight_window(self):
        config = EMSConfig(
            database_path=":memory:",
            ev_enabled=True,
            ev_daily_charge_kwh=6.5,
            ev_max_charge_kw=7.4,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        start = datetime(2026, 1, 1, 18, 0, tzinfo=BRUSSELS)
        stamps = [start + timedelta(minutes=15 * index) for index in range(96)]

        loads = engine._ev_load_profile(stamps)

        self.assertAlmostEqual(sum(loads[:52]) * 0.25, 6.5)
        self.assertTrue(all(load == 0 for load in loads[52:]))

    def test_heating_load_uses_lower_electric_power_for_heat_pump(self):
        resistance = EMSEngine(EMSConfig(
            database_path=":memory:",
            electric_heating_enabled=True,
            heating_system_type="resistance",
        ))
        heat_pump = EMSEngine(EMSConfig(
            database_path=":memory:",
            electric_heating_enabled=True,
            heating_system_type="heat_pump",
            heat_pump_cop_at_7c=3.0,
        ))
        self.addCleanup(resistance.storage.close)
        self.addCleanup(heat_pump.storage.close)

        resistance_kw = resistance._heating_load_profile([7.0])[0]
        heat_pump_kw = heat_pump._heating_load_profile([7.0])[0]

        self.assertAlmostEqual(resistance_kw, 2.6)
        self.assertAlmostEqual(heat_pump_kw, resistance_kw / 3)

    def test_historical_simulation_uses_archives_without_live_modbus_writes(self):
        config = EMSConfig(
            database_path=":memory:",
            offline_simulation=False,
            tariff_provider="energy_knights",
            trading_enabled=False,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        start_date = datetime.now(BRUSSELS).date() - timedelta(days=7)
        start = datetime.combine(start_date, datetime.min.time(), BRUSSELS)
        stamps = [start + timedelta(minutes=15 * index) for index in range(96)]
        engine.weather.fetch_historical_pv_and_temperature = Mock(
            return_value=([0.0] * 96, [5.0] * 96)
        )
        engine.tariffs.fetch_energy_knights_prices = Mock(
            return_value=([0.2] * 96, [0.05] * 96)
        )
        engine.learner.predict = Mock(return_value=[1.0] * 96)

        with patch("core.modbus_client.SolisModbusClient.write_battery_setpoint") as write:
            result = engine.simulate_historical_period(start_date.isoformat(), days=1)

        engine.weather.fetch_historical_pv_and_temperature.assert_called_once_with(stamps)
        engine.tariffs.fetch_energy_knights_prices.assert_called_once_with(stamps)
        write.assert_not_called()
        self.assertEqual(result.state.mode, "HISTORICAL SIM")
        self.assertEqual(len(result.forecast.timestamps), 96)
        self.assertTrue(any("perfecte voorkennis" in warning for warning in result.warnings))

    def test_historical_period_rejects_future_ranges(self):
        engine = EMSEngine(EMSConfig(database_path=":memory:"))
        self.addCleanup(engine.storage.close)

        with self.assertRaisesRegex(ValueError, "volledige simulatieperiode"):
            engine.simulate_historical_period(datetime.now(BRUSSELS).date().isoformat(), days=1)

    def test_historical_period_rejects_ranges_inside_open_meteo_archive_delay(self):
        engine = EMSEngine(EMSConfig(database_path=":memory:"))
        self.addCleanup(engine.storage.close)
        engine.weather.fetch_historical_pv_and_temperature = Mock()
        recent_date = datetime.now(BRUSSELS).date() - timedelta(days=3)

        with self.assertRaisesRegex(ValueError, "publiceert historische weerdata met vertraging"):
            engine.simulate_historical_period(recent_date.isoformat(), days=1)

        engine.weather.fetch_historical_pv_and_temperature.assert_not_called()


if __name__ == "__main__":
    unittest.main()
