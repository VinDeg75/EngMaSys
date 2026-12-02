import unittest

from core.modbus_profiles import default_modbus_registers


class ModbusProfileTests(unittest.TestCase):
    def test_supported_solis_hybrids_get_read_only_telemetry_registers(self):
        expected = {
            "soc_percent": (33139, 1, 1.0),
            "pv_kw": (33057, 2, 0.001),
            "load_kw": (33147, 1, 0.001),
        }
        for model in ("solis_s6_eh3p", "solis_s6_eh1p"):
            with self.subTest(model=model):
                profile = default_modbus_registers(model)
                self.assertEqual(set(profile), set(expected))
                for metric, (address, words, scale) in expected.items():
                    self.assertEqual(profile[metric]["type"], "input")
                    self.assertEqual(profile[metric]["address"], address)
                    self.assertEqual(profile[metric]["words"], words)
                    self.assertEqual(profile[metric]["scale"], scale)

    def test_profiles_are_independent_copies(self):
        profile = default_modbus_registers("solis_s6_eh3p")
        profile["soc_percent"]["address"] = 1
        self.assertEqual(default_modbus_registers("solis_s6_eh1p")["soc_percent"]["address"], 33139)

    def test_unknown_model_has_no_profile(self):
        with self.assertRaisesRegex(ValueError, "Geen standaard Modbus-profiel"):
            default_modbus_registers("unknown")


if __name__ == "__main__":
    unittest.main()
