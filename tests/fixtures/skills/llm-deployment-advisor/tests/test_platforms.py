"""Synthetic host inputs. These tests never require the target OS or GPU."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("probe", Path(__file__).resolve().parents[1] / "scripts/hardware_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class PlatformTest(unittest.TestCase):
    def test_linux_units(self):
        def contents(path):
            if path.name == "meminfo":
                return "MemTotal: 16777216 kB\nMemAvailable: 4194304 kB\n"
            return "model name : Sample CPU"
        with patch.object(probe.platform, "system", return_value="Linux"), \
             patch.object(Path, "read_text", contents), patch.object(Path, "glob", return_value=[]), \
             patch.object(probe, "read", return_value="Sample GPU, 8192"):
            result = probe.report()
        self.assertEqual(result["ram"], dict(total_gb=16, available_gb=4))
        self.assertEqual(result["gpu"][0]["vram_gb"], 8)
        self.assertEqual(result["gpu"][0]["memory_type"], "dedicated")

    def test_malformed_tools(self):
        with patch.object(probe, "read", return_value="malformed"), patch.object(Path, "glob", return_value=[]):
            self.assertIsNone(probe.linux_gpu())
            self.assertEqual(probe.mac_memory(), (None, None))

    def test_windows_manual_fallback(self):
        with patch.object(probe.platform, "system", return_value="Windows"):
            report = probe.report()
        self.assertEqual(report["os"]["system"], "Windows")
        self.assertIsNone(report["gpu"])
        self.assertIsNone(report["ram"]["total_gb"])
