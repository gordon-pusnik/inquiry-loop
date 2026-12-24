from contextlib import redirect_stdout
import io
import json
import os
import unittest
from unittest.mock import patch

from inquiry_loop import cli, worker_monitor


class WorkerMonitorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, INQUIRY_WORKER_PORT="9876"))
        self.connection = self.enterContext(patch.object(worker_monitor, "HTTPConnection"))
        self.response = self.connection.return_value.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.data = dict(state="ready", active=0, observed_at="2026-12-24T01:02:03.123456789Z",
                         prompt="private")

    def test_cli(self):
        self.response.read.return_value = json.dumps(self.data).encode()
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--worker-status"]), 0)
        self.connection.assert_called_once_with("127.0.0.1", 9876, timeout=3)
        self.connection.return_value.request.assert_called_once_with("GET", "/status")
        self.assertIn("2026-12-24 01:02:03", output.getvalue())
        self.assertNotIn("private", output.getvalue())
        self.assertEqual(worker_monitor.status_rows()["Active requests"], "0")
        self.connection.side_effect = ConnectionRefusedError("private")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--worker-status"]), 1)
        self.assertNotIn("private", output.getvalue())
        self.assertIn("Unavailable", output.getvalue())

    def test_invalid_data(self):
        for changes in (dict(active=True), dict(active=-1), dict(state="private"),
                        dict(state="loading"), dict(observed_at="private")):
            self.response.read.return_value = json.dumps(self.data | changes).encode()
            self.assertEqual(worker_monitor.status_rows()["Worker"], "Unavailable")
        self.response.status = 302
        self.assertEqual(worker_monitor.status_rows()["Worker"], "Unavailable")
