import unittest
from datetime import datetime, timedelta, timezone

from core.learner import LoadLearner
from core.storage import EMSStorage


class LoadLearnerTests(unittest.TestCase):
    def setUp(self):
        self.storage = EMSStorage(":memory:")
        self.addCleanup(self.storage.close)
        self.learner = LoadLearner(self.storage)
        self.stamp = datetime(2026, 11, 23, 8, 15, tzinfo=timezone.utc)

    def test_ewma_updates_profile_by_alpha(self):
        self.learner.observe(self.stamp, pv_kw=0, grid_kw=1, battery_kw=0)
        self.learner.observe(self.stamp + timedelta(days=7), pv_kw=0, grid_kw=3, battery_kw=0)
        profile = self.storage.get_profile("weekday")
        self.assertAlmostEqual(profile[self.learner.quarter(self.stamp)], 1.4)

    def test_intraday_bias_decays_and_stops_after_three_hours(self):
        times = [self.stamp + timedelta(minutes=15 * index) for index in range(13)]
        for stamp in times:
            self.learner.observe(stamp, pv_kw=0, grid_kw=1, battery_kw=0)
        predictions = self.learner.predict(times, observed_load_kw=2)
        self.assertAlmostEqual(predictions[0], 2)
        self.assertGreater(predictions[4], 1)
        self.assertEqual(predictions[12], 1)

    def test_load_calculation_removes_battery_charge(self):
        self.assertEqual(self.learner.calculate_load(pv_kw=4, grid_kw=2, battery_kw=1), 5)


if __name__ == "__main__":
    unittest.main()
