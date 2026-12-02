import unittest
from datetime import datetime, timedelta, timezone

from core.storage import EMSStorage


class StorageTests(unittest.TestCase):
    def test_day_ahead_market_prices_and_training_features_are_persisted(self):
        storage = EMSStorage(":memory:")
        epoch = 1_795_737_600
        storage.store_da_epex_prices({epoch: 75.0})
        storage.store_da_training_samples([
            (epoch, 75.0, {"wind_cf": 0.4, "gas_cost": 82.0}),
        ])

        self.assertEqual(storage.get_da_epex_prices(epoch, epoch + 900), {epoch: 75.0})
        self.assertEqual(
            storage.get_da_training_samples(epoch, epoch + 900),
            [(epoch, 75.0, {"wind_cf": 0.4, "gas_cost": 82.0})],
        )
        storage.close()

    def test_recent_forecast_cache_obeys_its_ttl(self):
        storage = EMSStorage(":memory:")
        storage.save_forecast("da_weather_forecast_test", {"wind": [5.0]})

        self.assertEqual(
            storage.load_recent_forecast("da_weather_forecast_test", 1800),
            {"wind": [5.0]},
        )
        with storage._connect() as db:
            db.execute(
                "UPDATE forecasts SET saved_at = '2000-01-01 00:00:00' WHERE name = ?",
                ("da_weather_forecast_test",),
            )
        self.assertIsNone(storage.load_recent_forecast("da_weather_forecast_test", 1800))
        storage.close()

    def test_month_peak_uses_completed_quarters_and_ignores_export(self):
        storage = EMSStorage(":memory:")
        start = datetime(2026, 11, 26, 10, 0, tzinfo=timezone(timedelta(hours=1)))
        for index in range(12):
            storage.record_grid_sample(start + timedelta(minutes=index), 4.0)
        self.assertEqual(storage.get_monthly_peak("2026-11"), 0.0)

        storage.record_grid_sample(start + timedelta(minutes=15), 0.0)
        self.assertEqual(storage.get_monthly_peak("2026-11"), 4.0)
        self.assertEqual(storage.get_monthly_peak("2026-12"), 0.0)

        second_quarter = start + timedelta(minutes=15)
        for index in range(12):
            storage.record_grid_sample(second_quarter + timedelta(minutes=index), -3.0)
        storage.record_grid_sample(second_quarter + timedelta(minutes=15), 0.0)
        self.assertEqual(storage.get_monthly_peak("2026-11"), 4.0)
        storage.close()


if __name__ == "__main__":
    unittest.main()
