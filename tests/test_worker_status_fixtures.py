"""Check the shared example data independently of the production readers."""
import json
from pathlib import Path
import unittest


FIXTURES = Path(__file__).resolve().parents[1] / "contracts" / "worker-status" / "fixtures"


def sample(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


class WorkerStatusFixtures(unittest.TestCase):
    def test_same_model_on_distinct_hosts(self):
        mac = sample("valid/macos-busy")
        linux = sample("valid/linux-available")
        self.assertEqual((mac["os"], linux["os"]), ("macos", "linux"))
        self.assertNotEqual(mac["worker_id"], linux["worker_id"])
        self.assertEqual(mac["observed_at"], linux["observed_at"])
        self.assertNotIn("metrics", linux)
        first, second = mac["runtimes"][0], linux["runtimes"][0]
        self.assertEqual(first["runtime_id"], second["runtime_id"])
        self.assertEqual(first["model"], second["model"])
        self.assertIsNotNone(first["model"]["revision"])
        for worker, free in ((mac, 0), (linux, 1)):
            self.assertIs(worker["healthy"], True)
            runtime = worker["runtimes"][0]
            self.assertEqual(runtime["readiness"], "ready")
            self.assertEqual(runtime["slots"]["total"] - runtime["slots"]["occupied"], free)

    def test_missing_null_and_zero(self):
        metrics = sample("valid/unknown")["metrics"]
        self.assertEqual(metrics["cpu_percent"], 0)
        self.assertIsNone(metrics["gpu_percent"])
        self.assertNotIn("power_watts", metrics)
        runtime = sample("valid/partial-knowledge")["runtimes"][0]
        self.assertIsNone(runtime["model"]["revision"])
        self.assertIsNone(runtime["slots"]["occupied"])

    def test_semantic_counterexamples(self):
        first, second = sample("invalid-semantic/duplicate-runtime-id")["runtimes"]
        self.assertEqual(first["runtime_id"], second["runtime_id"])
        self.assertNotEqual(first, second)
        slots = sample("invalid-semantic/occupied-above-total")["runtimes"][0]["slots"]
        self.assertGreater(slots["occupied"], slots["total"])
