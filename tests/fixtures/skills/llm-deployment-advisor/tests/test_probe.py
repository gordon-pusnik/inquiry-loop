import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "hardware_probe.py"
spec = importlib.util.spec_from_file_location("hardware_probe", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTest(unittest.TestCase):
    def test_report(self):
        output = subprocess.check_output([sys.executable, "-I", str(SCRIPT)], text=True)
        self.assertEqual(set(json.loads(output)), {"os", "cpu", "ram", "disk", "gpu"})

    def test_unified_memory(self):
        with patch.object(probe.platform, "system", return_value="Darwin"), patch.object(
                probe, "read", side_effect=["Apple M1 Pro", str(32 * 2**30),
                                           "page size of 16384 bytes\nPages free: 65536.\nPages inactive: 65536."]):
            result = probe.report()
        self.assertEqual(result["ram"], {"total_gb": 32, "available_gb": 2})
        self.assertEqual(result["gpu"][0]["memory_type"], "unified")
        self.assertIsNone(result["gpu"][0]["vram_gb"])

    def test_missing_tools(self):
        with patch.object(probe.platform, "system", return_value="Darwin"), patch.object(probe, "read", return_value=""):
            result = probe.report()
        self.assertIsNone(result["ram"]["total_gb"])
        self.assertIsNone(result["gpu"])
