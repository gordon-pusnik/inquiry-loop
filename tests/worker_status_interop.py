"""Offline integration suite. Run explicitly with python3 -m tests.worker_status_interop."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from inquiry_loop.paths import PROJECT_ROOT
from inquiry_loop.worker_status import WorkerStatusError, parse_worker_status
from tests.test_worker_status_fixtures import FIXTURES, sample


def canonical(value):
    # Compare JSON types as well as values (Python considers False equal to 0).
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


class WorkerStatusInterop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.bridge = Path(directory) / "roundtrip"
        subprocess.run(
            ["go", "build", "-mod=readonly", "-o", cls.bridge, FIXTURES.parent / "testdata/roundtrip.go"],
            cwd=PROJECT_ROOT, env=dict(os.environ, GOPROXY="off", GOTOOLCHAIN="local"),
            check=True, timeout=120,
        )

    def go(self, payload):
        return subprocess.run([self.bridge], input=payload, stdout=subprocess.PIPE,
                              check=True, timeout=10).stdout

    def check_snapshot(self, payload, valid):
        # Give both readers the original wire bytes before any reserialization.
        go_output = self.go(payload)
        if not valid:
            self.assertIsNone(json.loads(go_output))
            with self.assertRaises(WorkerStatusError):
                parse_worker_status(payload)
            return
        expected = canonical(json.loads(payload))
        python_output = canonical(parse_worker_status(payload))
        self.assertEqual(python_output, expected)
        self.assertEqual(canonical(parse_worker_status(go_output)), expected)
        self.assertEqual(canonical(parse_worker_status(self.go(python_output))), expected)

    def test_shared_corpus(self):
        for group in ("valid", "invalid-schema", "invalid-semantic"):
            cases = sorted((FIXTURES / group).glob("*.json"))
            self.assertTrue(cases, group)
            for case in cases:
                with self.subTest(case=case.name):
                    self.check_snapshot(case.read_bytes(), group == "valid")

    def test_large_integer_and_optional_values(self):
        snapshot = sample("valid/macos-busy")
        snapshot["metrics"] = {"memory_used_bytes": 2**53 + 1, "cpu_percent": 0, "power_watts": None}
        self.check_snapshot(canonical(snapshot), True)

    def test_wire_errors(self):
        data = canonical(sample("valid/linux-available"))
        for name, payload in {
            "trailing document": data + b" {}",
            "duplicate key": b'{"version":"v1",' + data[1:],
            "invalid UTF-8": data + b"\xff",
            "UTF-16": data.decode().encode("utf-16"),
            "UTF-32": data.decode().encode("utf-32"),
            "UTF-8 with BOM": data.decode().encode("utf-8-sig"),
        }.items():
            with self.subTest(case=name):
                self.check_snapshot(payload, False)


if __name__ == "__main__":
    unittest.main()
