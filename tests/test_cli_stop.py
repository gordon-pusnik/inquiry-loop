import contextlib
import io
import os
import time
import unittest
from unittest.mock import patch

from inquiry_loop import cli
from inquiry_loop.backends.stub_eng import StubModel


@unittest.skipUnless(hasattr(os, "openpty"), "requires a pseudo-terminal")
class StopTests(unittest.TestCase):
    def test_escape_stops_only_current_request(self):
        import termios

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        terminal = os.fdopen(slave)
        self.addCleanup(terminal.close)
        original = termios.tcgetattr(slave)

        def workflow(request, model, *, context, **kwargs):
            if request == "next":
                context.check_cancelled()
                return "second answer"
            os.write(master, b"\x1b[A")
            time.sleep(0.12)
            context.check_cancelled()
            os.write(master, b"\x1b")
            for _ in range(100):
                time.sleep(0.01)
                context.check_cancelled()
            return "unexpected answer"

        with (patch("sys.stdin", terminal), patch("builtins.input", side_effect=["next", "/quit"]),
              patch.object(cli, "_code_workflow", return_value=workflow),
              contextlib.redirect_stdout(io.StringIO()) as output):
            cli.run_interactive(StubModel(), "first", backend="stub")
        flags = termios.ICANON | termios.ECHO | termios.ISIG
        self.assertEqual(termios.tcgetattr(slave)[3] & flags, original[3] & flags)
        self.assertIn("Request stopped.", output.getvalue())
        self.assertIn("second answer", output.getvalue())
        self.assertNotIn("unexpected answer", output.getvalue())


class OneShotStopTests(unittest.TestCase):
    def test_saved_request_discards_late_answer(self):
        import tempfile
        from pathlib import Path

        def workflow(request, model, *, context, **kwargs):
            context.cancellation.cancel()
            return "late answer"

        with (tempfile.TemporaryDirectory() as root,
              patch.object(cli, "_code_workflow", return_value=workflow),
              contextlib.redirect_stdout(io.StringIO()) as output):
            path = Path(root) / "sessions.sqlite3"
            self.assertEqual(cli.main(["--stub", "--db", str(path), "first"]), 130)
            with contextlib.closing(cli.SessionStore(path)) as store:
                sid = store.list_sessions()[0]["id"]
                self.assertEqual(store.runs(sid)[0]["status"], "interrupted")
            self.assertNotIn("late answer", output.getvalue())
