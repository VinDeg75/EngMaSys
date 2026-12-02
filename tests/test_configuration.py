import unittest

from core.models import EMSConfig


class ConfigurationTests(unittest.TestCase):
    def test_pv_string_peak_totals_are_derived(self):
        config = EMSConfig(pv_strings=[
            {"name": "Oost", "peak_kw": 5.2, "azimuth": 90, "tilt": 35},
            {"name": "Zuid", "peak_kw": 4.8, "azimuth": 180, "tilt": 45},
        ])
        config.validate()
        self.assertAlmostEqual(config.pv_capacity_kw, 10.0)

    def test_modbus_requires_core_telemetry_registers_when_enabled(self):
        config = EMSConfig(modbus_enabled=True)
        with self.assertRaisesRegex(ValueError, "Modbus-uitlezing vereist"):
            config.validate()

    def test_modbus_unit_id_must_fit_the_protocol_range(self):
        config = EMSConfig(modbus_unit_id=1333062267300059)
        with self.assertRaisesRegex(ValueError, "unit-ID moet tussen 0 en 255"):
            config.validate()

    def test_solis_modbus_model_choices_are_validated(self):
        for model in ("solis_s6_eh3p", "solis_s6_eh1p"):
            with self.subTest(model=model):
                EMSConfig(modbus_inverter_model=model).validate()
        with self.assertRaisesRegex(ValueError, "Onbekend Solis-omvormermodel"):
            EMSConfig(modbus_inverter_model="unknown").validate()

    def test_battery_capacity_and_reserve_are_validated(self):
        EMSConfig(battery_capacity_kwh=60, battery_min_soc=10, battery_reserve_soc=30).validate()
        with self.assertRaisesRegex(ValueError, "Batterijcapaciteit"):
            EMSConfig(battery_capacity_kwh=0).validate()
        EMSConfig(battery_min_soc=10, battery_reserve_soc=5).validate()
        with self.assertRaisesRegex(ValueError, "Batterijreserve"):
            EMSConfig(battery_reserve_soc=101).validate()
        with self.assertRaisesRegex(ValueError, "Handelsplanning"):
            EMSConfig(trading_enabled="yes").validate()

    def test_minimum_trade_profit_and_quarter_energy_are_validated(self):
        EMSConfig(minimum_trade_profit_eur_kwh=0.04, minimum_trade_energy_kwh=0.5).validate()
        with self.assertRaisesRegex(ValueError, "handelswinst"):
            EMSConfig(minimum_trade_profit_eur_kwh=-0.01).validate()
        with self.assertRaisesRegex(ValueError, "handelsenergie"):
            EMSConfig(minimum_trade_energy_kwh=3.0).validate()

    def test_trading_profile_and_d2_forecast_option_are_validated(self):
        for profile in ("max_trading", "balanced", "max_self_consumption"):
            EMSConfig(trading_profile=profile).validate()
        EMSConfig(forecast_d2_prices_enabled=False).validate()
        with self.assertRaisesRegex(ValueError, "Onbekend handelsprofiel"):
            EMSConfig(trading_profile="unknown").validate()
        with self.assertRaisesRegex(ValueError, r"D\+2-prijsprognose"):
            EMSConfig(forecast_d2_prices_enabled="yes").validate()

    def test_da_forecast_inputs_and_calibration_window_are_validated(self):
        EMSConfig(
            da_price_forecast_enabled=True,
            ttf_gas_eur_mwh=35,
            ets_co2_eur_ton=70,
            da_calibration_window_days=90,
        ).validate()
        with self.assertRaisesRegex(ValueError, "DA-prijsforecaster"):
            EMSConfig(da_price_forecast_enabled="yes").validate()
        with self.assertRaisesRegex(ValueError, "TTF-gas- en ETS"):
            EMSConfig(ttf_gas_eur_mwh=-1).validate()
        with self.assertRaisesRegex(ValueError, "Kalibratievenster"):
            EMSConfig(da_calibration_window_days=60).validate()

    def test_energy_knights_product_uses_builtin_adapter(self):
        config = EMSConfig(tariff_provider="energy_knights")
        config.validate()

    def test_custom_tariff_provider_requires_endpoint(self):
        config = EMSConfig(tariff_provider="custom_json")
        with self.assertRaisesRegex(ValueError, "API-endpoint"):
            config.validate()


if __name__ == "__main__":
    unittest.main()
