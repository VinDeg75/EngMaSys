import unittest
from unittest.mock import Mock, patch

from core.models import EMSConfig
from core.p1_client import HomeWizardP1Client


class HomeWizardP1Tests(unittest.TestCase):
    def test_signed_power_is_converted_to_kw_with_export_negative(self):
        response = Mock()
        response.json.return_value = {
            "active_power_w": -543,
            "meter_model": "ISKRA meter",
        }
        config = EMSConfig(p1_enabled=True, p1_host="192.168.129.7")
        with patch("core.p1_client.requests.get", return_value=response) as get:
            reading = HomeWizardP1Client(config).read()
        self.assertEqual(reading.grid_kw, -0.543)
        self.assertEqual(reading.meter_model, "ISKRA meter")
        get.assert_called_once_with(
            "http://192.168.129.7:80/api/v1/data",
            timeout=3.0,
        )

    def test_missing_active_power_is_reported(self):
        response = Mock()
        response.json.return_value = {"meter_model": "P1"}
        with patch("core.p1_client.requests.get", return_value=response):
            with self.assertRaisesRegex(ValueError, "active_power_w"):
                HomeWizardP1Client(
                    EMSConfig(p1_enabled=True, p1_host="192.168.129.7")
                ).read()


if __name__ == "__main__":
    unittest.main()
