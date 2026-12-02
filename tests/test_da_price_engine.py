import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock

from core.engine import BRUSSELS, EMSEngine
from core.models import EMSConfig


class DaPriceEngineTests(unittest.TestCase):
    def test_enabled_da_forecast_is_converted_to_energy_knights_prices(self):
        config = EMSConfig(
            database_path=":memory:",
            offline_simulation=False,
            tariff_provider="energy_knights",
            da_price_forecast_enabled=True,
        )
        engine = EMSEngine(config)
        self.addCleanup(engine.storage.close)
        start = datetime(2026, 11, 26, 0, 0, tzinfo=BRUSSELS)
        stamps = [start + timedelta(minutes=15 * index) for index in range(288)]
        engine.learner.predict = Mock(return_value=[1.0] * len(stamps))
        engine.weather.fetch_pv_and_temperature = Mock(
            return_value=([0.0] * len(stamps), [5.0] * len(stamps))
        )
        rows = [
            {
                "timestamp": stamp.isoformat(),
                "blended_eur_mwh": 100.0 if index == 0 else 200.0,
                "official_epex_eur_mwh": 100.0 if index == 0 else None,
            }
            for index, stamp in enumerate(stamps)
        ]
        engine.da_price_forecaster.get_72h_price_forecast = Mock(return_value=rows)

        forecast, warnings = engine._forecast(stamps, observed_load_kw=1.0)

        engine.da_price_forecaster.get_72h_price_forecast.assert_called_once_with(stamps)
        self.assertAlmostEqual(forecast.import_price_eur_kwh[0], 0.1166)
        self.assertAlmostEqual(forecast.export_price_eur_kwh[0], 0.088)
        self.assertAlmostEqual(forecast.import_price_eur_kwh[1], 0.22578)
        self.assertEqual(forecast.estimated_price[0], False)
        self.assertEqual(forecast.estimated_price[1], True)
        self.assertTrue(any("geen officiële" in warning.lower() for warning in warnings))


if __name__ == "__main__":
    unittest.main()
