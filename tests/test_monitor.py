"""Standalone monitoring, with scripted engines and no real inference."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from inquiry_loop import cli, monitor
from inquiry_loop.dashboard import snapshot
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.web.app import create_app


class MonitorTests(unittest.TestCase):
    def test_direct_engine_without_local_session(self):
        for engine in ("moe", "strata"):
            with (patch.object(monitor, "discover") as find,
                  patch("inquiry_loop.dashboard.engine_metrics", return_value={
                      "engine": {"model": "shared"}, "live": {"active": 1},
                      "requests": [{"output_tokens": 12, "text": "private"}]}) as fetch,
                  redirect_stdout(io.StringIO()) as out):
                cli.main(["--dashboard", "--engine", engine, "--base-url", "http://localhost:8091/v1", "--json"])
            fetch.assert_called_once_with(engine, None, "http://localhost:8091/v1")
            find.assert_not_called()
            item, = json.loads(out.getvalue())
            self.assertEqual(item, {"backend": engine, "source": "server", "model": "shared",
                                    "live": {"active": 1}, "requests": [{"output_tokens": 12}]})
            self.assertIn("SERVER", monitor.panel(item, 100)[0])

    def test_direct_server_watch_retries_after_outage(self):
        out = io.StringIO()
        with (redirect_stdout(out), patch.object(out, "isatty", return_value=True),
              patch("sys.stdin", io.StringIO()),
              patch("inquiry_loop.dashboard.engine_metrics", side_effect=[
                  TimeoutError(), {"engine": {"model": "reconnected"}}]),
              patch.object(monitor.time, "sleep", side_effect=[None, KeyboardInterrupt])):
            self.assertEqual(cli.main(["--dashboard", "--engine", "moe"]), 0)
        self.assertIn("Metrics unavailable", out.getvalue())
        self.assertIn("reconnected", out.getvalue())
        self.assertNotIn("Unloaded", out.getvalue())

    def test_entry_does_not_load_a_model_or_open_a_database(self):
        with (patch.object(cli, "create_model") as create, patch.object(cli, "SessionStore") as store,
              patch.object(monitor, "discover", return_value=[]) as find, redirect_stdout(io.StringIO()) as out):
            self.assertEqual(cli.main(["--dashboard", "--pid", "23", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue()), [])
        find.assert_called_once_with(23)
        create.assert_not_called()
        store.assert_not_called()

    def test_watch_refreshes_and_restores_terminal_on_interrupt(self):
        out = io.StringIO()
        with (redirect_stdout(out), patch.object(out, "isatty", return_value=True),
              patch("sys.stdin", io.StringIO()),
              patch.object(monitor, "discover", side_effect=[[], [{"source": "cli", "pid": 99}]]),
              patch.object(monitor.time, "sleep", side_effect=[None, KeyboardInterrupt])):
            self.assertEqual(cli.main(["--dashboard"]), 0)
        self.assertIn("Waiting for local", out.getvalue())
        self.assertIn("CLI 99", out.getvalue())
        self.assertTrue(out.getvalue().endswith("\033[?25h\033[?1049l"))

    def test_private_data_and_control_characters_filtered(self):
        model = SimpleNamespace(model_id="/private/model.gguf", max_tokens=1024,
            last_stats={"prompt_tokens": 10, "text": "private", "generation_tps": float("nan")},
            dashboard_snapshot=lambda: {
                "engine": {"context": 2048, "key": "private"},
                "live": {"state": "busy\033[2J", "generated": 4, "prompt": "private"},
                "requests": [{"time": 120, "output_tokens": 5, "message": "private"}] * 20})
        item = snapshot("llama", model, "chat", True, "123456789")
        self.assertNotIn("private", json.dumps(item))
        self.assertNotIn("\033", str(item["live"]["state"]))
        self.assertEqual(item["session"], "12345678")
        self.assertEqual(item["last"], {"prompt_tokens": 10})
        self.assertEqual(len(item["requests"]), 12)
        lines = monitor.panel(dict(item, source="web", pid=12), 80)
        self.assertIn("model.gguf", lines[0])
        self.assertIn("generated 4", " ".join(lines))

    def test_server_metrics_use_active_address_and_fail_independently(self):
        model = SimpleNamespace(base_url="http://localhost:8091/v1", model="fixture")
        for backend in ("moe", "strata"):
            with patch(f"inquiry_loop.backends.{backend}_eng.dashboard_metrics") as query:
                query.return_value = {"hardware": {"gpu_util": 0}, "live": {"queued": 2}}
                data = snapshot(backend, model, "code", True)
                query.assert_called_once_with(model.base_url)
                self.assertEqual(data["hardware"]["gpu_util"], 0)
                query.side_effect = TimeoutError("private")
                data = snapshot(backend, model, "code", False)
                self.assertTrue(data["unavailable"])
                self.assertNotIn("private", str(data))

    def test_context_uses_current_counts_then_falls_back_to_last_call(self):
        item = {"engine": {"context": 1000}, "live": {"context_used": 0},
                "last": {"prompt_tokens": 400, "completion_tokens": 100}}
        self.assertIn("0 / 1,000 tokens  0%", monitor.context_bar(item, 80))
        item.pop("live")
        self.assertIn("500 / 1,000 tokens  50%", monitor.context_bar(item, 80))
        item.pop("engine")
        self.assertEqual(monitor.context_bar(item, 80), "")

    def test_local_statistics_require_no_provider_request(self):
        for backend in ("mlx", "airllm", "openai"):
            model = SimpleNamespace(model="fixture", last_stats={"generation_tokens": 40, "generation_seconds": 2})
            info = snapshot(backend, model, "chat", False)
            self.assertEqual(info["last"]["completion_tokens"], 40)
            self.assertEqual(info["last"]["generation_tps"], 20)
            self.assertFalse(info["busy"])

    def test_cli_follows_busy_state_and_mode_without_tracing(self):
        snapshots = []
        @contextmanager
        def capture(source, collect):
            self.assertEqual(source, "cli")
            snapshots.append(collect())
            def respond(*args, **kwargs):
                snapshots.append(collect())
                return ModelResponse([], "ok")
            model.respond.side_effect = respond
            yield
            snapshots.append(collect())

        model = SimpleNamespace(model="fixture", respond=Mock(), close=Mock())
        with (patch.object(monitor, "publish", capture), patch("builtins.input", side_effect=["/chat", "hello", "/quit"]),
              redirect_stdout(io.StringIO())):
            cli.run_interactive(model, backend="openai")
        self.assertEqual([(s["mode"], s["busy"]) for s in snapshots],
                         [("code", False), ("chat", True), ("chat", False)])

    def test_multiple_publishers_and_web_lifecycle(self):
        with (tempfile.TemporaryDirectory(dir=None if os.name == "nt" else "/tmp") as temp,
              patch.object(monitor, "directory", return_value=Path(temp))):
            # Some sandboxed CI jobs prohibit binding even a private Unix socket.
            if os.name != "nt":
                with monitor.socket(monitor.AF_UNIX) as probe:
                    try:
                        probe.bind(temp + "/test")
                    except PermissionError:
                        self.skipTest("Unix sockets blocked by sandbox")
            collect = Mock(return_value={"backend": "mlx", "busy": True})
            with monitor.publish("cli", collect):
                collect.assert_not_called()
                with TestClient(create_app(db=None, backend="stub")):
                    rows = monitor.discover(os.getpid())
                    self.assertEqual({row["source"] for row in rows}, {"cli", "web"})
                    self.assertEqual(monitor.discover(os.getpid() + 1), [])
                    self.assertEqual(next(row for row in rows if row["source"] == "web")["backend"], "stub")
                    collect.assert_called_once()
                self.assertEqual(len(monitor.discover()), 1)
            self.assertFalse(list(Path(temp).glob("*.sock")))
            self.assertFalse(list(Path(temp).glob("*.pipe")))

    @unittest.skipUnless(os.name == "nt", "Windows named pipes")
    def test_windows_cross_process_poll_and_crash_cleanup(self):
        script = """
import os, sys
from inquiry_loop import monitor
with monitor.publish('cli', lambda: {'backend':'stub', 'busy':True}):
    print(os.getpid(), flush=True)
    sys.stdin.readline()
    os._exit(42)
"""
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root):
            with subprocess.Popen([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                                  stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as child:
                try:
                    pid = int(child.stdout.readline())  # The venv launcher can have its own PID.
                    for _ in range(10):
                        self.assertEqual(monitor.discover(pid), [
                            {"pid": pid, "source": "cli", "backend": "stub", "busy": True}])
                    child.communicate("\n", timeout=10)
                    self.assertEqual(child.returncode, 42)
                finally:
                    if child.poll() is None:
                        child.kill()
            self.assertEqual(list(monitor.directory().iterdir()), [])

    @unittest.skipUnless(os.name == "nt", "Windows named pipes")
    def test_windows_wrong_token_does_not_collect(self):
        from inquiry_loop import windows_monitor
        collect = Mock(return_value={"backend": "stub"})
        with (tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root),
              monitor.publish("web", collect)):
            path, = monitor.directory().glob("*.pipe")
            with patch.object(windows_monitor, "read_token", return_value=bytes(32)):
                self.assertTrue(monitor.read_instance(path)["unavailable"])
            collect.assert_not_called()
            self.assertEqual(monitor.read_instance(path)["backend"], "stub")

    @unittest.skipUnless(os.name == "nt", "Windows console")
    def test_windows_keyboard_timeout_special_keys_and_interrupt(self):
        with (patch("sys.stdin", Mock(isatty=Mock(return_value=True))),
              patch("msvcrt.kbhit", return_value=True),
              patch("msvcrt.getwch", side_effect=["\xe0", "Q", "\t", " ", "r", "q", "\x03"]),
              monitor.keyboard() as read):
            self.assertEqual([read() for _ in range(4)], [b"\t", b" ", b"r", b"q"])
            with self.assertRaises(KeyboardInterrupt):
                read()
            with patch.object(monitor.time, "monotonic", side_effect=[1, 5]):
                self.assertIsNone(read())

    def test_restricted_environment_does_not_block_normal_sessions(self):
        with patch.object(monitor, "directory", side_effect=PermissionError):
            with monitor.publish("cli", Mock()):
                pass
