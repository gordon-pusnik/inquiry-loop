import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("memory", Path(__file__).resolve().parents[1] / "scripts/memory.py")
memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)


class BudgetTest(unittest.TestCase):
    config = dict(parameters=8_000_000_000, weight_bits=4, layers=32, kv_heads=8,
                  head_dim=128, context=4096, cache_bits=16, overhead_bytes=2**30,
                  ram_bytes=5 * 2**30, vram_bytes=5 * 2**30, unified=True)

    def test_shared_capacity(self):
        result = memory.estimate(**self.config)
        self.assertEqual(result["weights"], 4_000_000_000)
        self.assertEqual(result["kv_cache"], 536_870_912)
        self.assertEqual(result["required"], 5_610_612_736)
        self.assertFalse(result["fits_ram"])
        self.assertFalse(result["fits_gpu"])

    def test_grouped_query_and_precision(self):
        for changes, expected in [({"kv_heads": 32}, 2**31), ({"cache_bits": 8}, 2**28),
                                  ({"context": 8192}, 2**30), ({"head_dim": 64}, 2**28),
                                  ({"layers": 16}, 2**28)]:
            self.assertEqual(memory.estimate(**{**self.config, **changes})["kv_cache"], expected)

    def test_discrete_and_invalid(self):
        config = dict(self.config, unified=False, vram_bytes=8 * 2**30)
        self.assertTrue(memory.estimate(**config)["fits_gpu"])
        with self.assertRaises(ValueError):
            memory.estimate(**dict(config, kv_heads=0))
