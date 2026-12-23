"""Exercise the shared v1 corpus and the Python reader's input boundary."""
import copy
import json
import unittest

from inquiry_loop.worker_status import WorkerStatusError, parse_worker_status, validate_worker_status
from tests.test_worker_status_fixtures import FIXTURES, sample


class WorkerStatusTests(unittest.TestCase):
    def test_shared_fixtures(self):
        for group, reason in (("valid", None), ("invalid-schema", "version|Invalid worker status"),
                              ("invalid-semantic", "Duplicate runtime ID|Occupied slots")):
            paths = sorted((FIXTURES / group).glob("*.json"))
            self.assertTrue(paths)
            for path in paths:
                with self.subTest(case=path.stem):
                    payload = path.read_bytes()
                    if reason:
                        with self.assertRaisesRegex(WorkerStatusError, reason):
                            parse_worker_status(payload)
                    else:
                        self.assertEqual(parse_worker_status(payload), json.loads(payload))

    def test_wire_encoding(self):
        status = sample("valid/linux-available")
        text = json.dumps(status)
        self.assertEqual(parse_worker_status(text.encode("utf-8")), status)
        for encoding in ("utf-16", "utf-32", "utf-8-sig"):
            with self.subTest(encoding=encoding), self.assertRaises(WorkerStatusError):
                parse_worker_status(text.encode(encoding))

    def test_version_precedes_schema(self):
        for value in (None, [], {}, {"version": 1}, {"version": "v2", "runtimes": False}):
            with self.subTest(value=value), self.assertRaisesRegex(WorkerStatusError, "version"):
                validate_worker_status(value)

    def test_runtime_identity_is_local_and_validation_does_not_mutate(self):
        status = sample("valid/macos-busy")
        other = copy.deepcopy(status["runtimes"][0])
        other["runtime_id"] = "secondary"
        status["runtimes"].append(other)
        original = copy.deepcopy(status)
        validate_worker_status(status)
        self.assertEqual(status, original)
        other["runtime_id"] = status["runtimes"][0]["runtime_id"]
        with self.assertRaisesRegex(WorkerStatusError, "Duplicate runtime ID"):
            validate_worker_status(status)

    def test_slot_boundaries(self):
        status = sample("valid/linux-available")
        slots = status["runtimes"][0]["slots"]
        for total, occupied in ((0, 0), (None, 1), (1, None), (2147483647, 2147483647)):
            slots.update(total=total, occupied=occupied)
            validate_worker_status(status)
        for total, occupied in ((0, 1), (True, 0), (1, -1), (1, 0.5), (2147483648, 0)):
            slots.update(total=total, occupied=occupied)
            with self.subTest(slots=slots), self.assertRaises(WorkerStatusError):
                validate_worker_status(status)

    def test_reject_nonfinite_metrics_and_malformed_json(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            status = sample("valid/macos-busy")
            status["metrics"]["gpu_temperature_celsius"] = value
            with self.assertRaises(WorkerStatusError):
                parse_worker_status(json.dumps(status))
        for payload in ("{", b"\xff", '{"version":"v2","version":"v1"}'):
            with self.assertRaises(WorkerStatusError):
                parse_worker_status(payload)

    def test_unknown_fields_and_bad_dates_do_not_leak_values(self):
        for path, field in (((), "observed_at"), (("metrics",), "private"),
                            (("runtimes", 0, "model"), "private")):
            with self.subTest(path=path):
                status = sample("valid/macos-busy")
                obj = status
                for key in path:
                    obj = obj[key]
                obj[field] = "private data"
                with self.assertRaises(WorkerStatusError) as caught:
                    validate_worker_status(status)
                self.assertNotIn("private", str(caught.exception))
