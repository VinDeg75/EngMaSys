import unittest

from core.models import EMSConfig
from core.modbus_client import SolisModbusClient


class FakeResponse:
    registers = [0xFFFF, 0xFFFE]

    @staticmethod
    def isError():
        return False


class FakeModbusClient:
    def __init__(self):
        self.request = None

    def read_input_registers(self, address, count=1, device_id=None):
        self.request = (address, count, device_id)
        return FakeResponse()


class ModbusClientTests(unittest.TestCase):
    def test_reads_signed_32_bit_value_with_scale_and_unit_id(self):
        client = SolisModbusClient(EMSConfig(modbus_unit_id=7))
        fake = FakeModbusClient()
        value = client._read_register(
            fake,
            "pv_kw",
            {
                "address": 120,
                "type": "input",
                "words": 2,
                "word_order": "big",
                "scale": 0.5,
                "signed": True,
            },
        )
        self.assertEqual(value, -1.0)
        self.assertEqual(fake.request, (120, 2, 7))


if __name__ == "__main__":
    unittest.main()
