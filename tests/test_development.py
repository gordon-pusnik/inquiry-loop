from contextlib import redirect_stdout
import os
import io
import json
from pathlib import Path
import tarfile
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.development import DevelopmentRunner, _workspace_archive, configured_image
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.web.workspace import run_development_agent, workspace_tools


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_unittest_scope_and_wrong_suite_completion(self):
        def discover(path):
            args = {"program": "python3", "args": ["-m", "unittest", "discover", "-s", path]}
            return ModelResponse([{"id": path, "function": {"name": "run_workspace",
                                  "arguments": json.dumps(args)}}], "")

        result = {"stderr": ".....\nRan 5 tests in 0.000s\n\nOK", "exit_code": 0}
        for corrected in (False, True):
            with self.subTest(corrected=corrected):
                model = Mock()
                steps = [discover("python/testing")]
                if corrected:
                    steps.append(discover("python/capstone/testing"))
                model.respond.side_effect = [*steps, ModelResponse([], "Capstone passed.")]
                context = agent.RunContext()
                answer = agent.run_agent("Complete the Capstone test suite", model, context=context,
                                         tools={"run_workspace": Mock(return_value=result)}, verbose=False)
                self.assertIn("Inspect the test files", model.respond.call_args_list[1].args[0][0]["content"])
                self.assertIn("5 tests", answer)
                if corrected:
                    self.assertEqual(context.status, agent.RunStatus.COMPLETED)
                    self.assertIn("python/capstone/testing", answer)
                else:
                    self.assertEqual(context.status, agent.RunStatus.INCOMPLETE)
                    self.assertIn("python/testing", answer)
                    self.assertNotIn("Capstone passed", answer)

    def test_unittest_loader_errors_are_not_executed_tests(self):
        from inquiry_loop.development import unittest_scope

        args = {"program": "python3", "args": ["-m", "unittest", "discover", "-v"]}
        output = ("test_cli (unittest.loader._FailedTest.test_cli) ... ERROR\n"
                  "ERROR: test_cli (unittest.loader._FailedTest.test_cli)\n"
                  "Ran 1 test in 0.000s\nFAILED (errors=1)")
        for total in (1, 2):
            summary, hint = unittest_scope("Run tests", args, {
                "stderr": output.replace("Ran 1 test", f"Ran {total} tests"), "exit_code": 1})
            self.assertIn("loader error", summary)
            self.assertEqual("No actual test cases ran" in summary, total == 1)
            self.assertIn("Rerun discovery", hint)

    def test_development_image_precedence(self):
        settings = self.root / ".env"
        with patch("inquiry_loop.paths.ENV_FILE", settings), patch.dict(os.environ):
            os.environ.pop("INQUIRY_DEV_IMAGE", None)
            self.assertIsNone(configured_image())
            settings.write_text("INQUIRY_DEV_IMAGE=fixture:local\n")
            self.assertEqual(configured_image(), "fixture:local")
            os.environ["INQUIRY_DEV_IMAGE"] = "exported"
            self.assertEqual(configured_image(), "exported")
            self.assertEqual(configured_image("override"), "override")
            self.assertIsNone(configured_image(""))
            os.environ["INQUIRY_DEV_IMAGE"] = "  "
            self.assertIsNone(configured_image())

    def test_moe_cli_uses_dotenv_before_model_creation_and_run(self):
        settings = self.root / ".env"
        settings.write_text("INQUIRY_DEV_IMAGE=rust:local\n")
        model = Mock(model_id="fixture")
        model.respond.side_effect = [
            ModelResponse([{"id": "compile", "function": {"name": "run_workspace",
                           "arguments": '{"program":"rustc","args":["--version"]}'}}], ""),
            ModelResponse([], "Done.")]
        with (patch("inquiry_loop.paths.ENV_FILE", settings), patch.dict(os.environ),
              patch("inquiry_loop.agent.create_engine_model", return_value=model) as engine,
              patch("inquiry_loop.web.workspace.DevelopmentRunner") as runner,
              patch("builtins.input", side_effect=["/status", "Check Rust", "/quit"]),
              redirect_stdout(io.StringIO()) as out):
            os.environ.pop("INQUIRY_DEV_IMAGE", None)
            runner.return_value.run.return_value = {"exit_code": 0}
            self.assertEqual(cli.main(["--llm=moe", "--interactive", "--no-trace"]), 0)
        self.assertIn("Enabled for Code (rust:local)", out.getvalue())
        self.assertIn("run_workspace", [s["function"]["name"] for s in engine.call_args.kwargs["tool_schemas"]])
        self.assertEqual(runner.call_args.args[1], "rust:local")
        runner.return_value.run.assert_called_once_with(program="rustc", args=["--version"])
        self.assertIn("run_workspace", model.respond.call_args.args[0][0]["content"])

    def test_python_execution_guidance_depends_on_available_tools(self):
        tools = workspace_tools(self.root)
        with patch.object(agent, "run_shell") as host:
            with self.assertRaisesRegex(ValueError, "Development tools are disabled"):
                tools["run_shell"]("python3 python/core/core.py")
            tools["run_workspace"] = Mock()
            for cmd in ("python3 python/core/core.py", "python3 -m unittest", "cargo test", "./hello"):
                with self.assertRaisesRegex(ValueError, "Use run_workspace"):
                    tools["run_shell"](cmd)
            host.assert_not_called()
            tools["run_workspace"].assert_not_called()

    def test_image_flags_override_environment(self):
        for flags, status in [(["--dev-image", "override"], "Enabled for Code (override)"),
                              (["--no-dev-image"], "Disabled")]:
            with (self.subTest(flags=flags), patch.dict(os.environ, INQUIRY_DEV_IMAGE="default"),
                  patch("builtins.input", side_effect=["/status", "/quit"]),
                  redirect_stdout(io.StringIO()) as out):
                self.assertEqual(cli.main(["--stub", "-i", "--no-trace", *flags]), 0)
                self.assertIn("Development tools: " + status, out.getvalue())

    def test_snapshot_contains_source_without_protected_files_or_links(self):
        (self.root / "hello.py").write_bytes(b'print("hello")\n')
        (self.root / ".env").write_text("PRIVATE=fixture")
        if os.name == "nt":
            import _winapi
            outside = Path(self.enterContext(TemporaryDirectory()))
            private = outside / "private.py"
            private.write_text("private")
            _winapi.CreateJunction(str(outside), str(self.root / "alias"))
            (self.root / "hard.py").hardlink_to(private)
            (self.root / "TARGET").mkdir()
        else:
            (self.root / "alias.py").symlink_to(self.root / "hello.py")
        (self.root / "target").mkdir(exist_ok=True)
        (self.root / "target" / "cached").touch()
        output = io.BytesIO()
        _workspace_archive(self.root, output, lambda path: path.name == ".env", lambda: None)
        with tarfile.open(fileobj=output) as archive:
            self.assertEqual(archive.getnames(), ["hello.py"])
            self.assertEqual(archive.extractfile("hello.py").read(), b'print("hello")\n')

    def test_command_limits_and_cancellation(self):
        runner = DevelopmentRunner(self.root, "fixture", excluded=lambda _: False,
                                   check_cancelled=lambda: None)
        runner.docker = [sys.executable, "-I", "-c"]
        result = runner._command(["import sys; print('hello'); print('world', file=sys.stderr)"])
        self.assertEqual((result["stdout"].strip(), result["stderr"].strip()), ("hello", "world"))
        result = runner._command(["import sys; sys.stderr.write('x'*50000)"])
        self.assertTrue(result["output_limit_exceeded"])
        self.assertEqual(len(result["stderr"]), 8000)
        self.assertTrue(runner._command(["import time; time.sleep(10)"], timeout=0.1)["timed_out"])
        runner.check_cancelled = Mock(side_effect=[None, None, RequestCancelled])
        with self.assertRaises(RequestCancelled):
            runner._command(["import time; time.sleep(10)"])

    @unittest.skipUnless(os.getenv("INQUIRY_TEST_DEV_IMAGE"), "Requires a local test image")
    def test_live_offline_build_and_cancel(self):
        from inquiry_loop.workspace_files import protected, session_file

        folder = self.root / "projet été"
        folder.mkdir()
        source = folder / "main.c"
        source.write_bytes(b"int main(void) { return 42; }\r\n")
        db = self.root / "sessions.db"
        for name in (".env", ".git/config", ".agent/log", "sessions.db", "sessions.db-wal",
                     "sessions.db.locks/a", ".venv/secret", "target/artifact"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("private")
        runner = DevelopmentRunner(self.root, os.environ["INQUIRY_TEST_DEV_IMAGE"],
                                   excluded=lambda p: protected(p.parts) or session_file(self.root / p, db),
                                   check_cancelled=lambda: None)
        self.addCleanup(runner.close)
        # Some Docker Desktop kernels expose dormant tunnel devices even with network=none.
        result = runner.run("python3", ["-c", """
import os, socket
from pathlib import Path
up = [name for _, name in socket.if_nameindex()
      if int(Path('/sys/class/net', name, 'flags').read_text(), 16) & 1]
print(os.getuid(), os.listdir('.'), up)
"""])
        self.assertEqual(result["stdout"].strip(), "65534 ['projet été'] ['lo']", result)
        network = subprocess.check_output([*runner.docker, "inspect", "--format",
                                           "{{.HostConfig.NetworkMode}}", runner.container])
        self.assertEqual(network.strip(), b"none")
        result = runner.run("cc", ["main.c", "-o", "demo"], cwd=folder.name)
        self.assertEqual(result["exit_code"], 0, result)
        self.assertEqual(runner.run("./demo", cwd=folder.name)["exit_code"], 42)
        self.assertFalse((folder / "demo").exists())
        self.assertEqual(runner.run_skill("print(123)", [])["stdout"].strip(), "123")
        name = runner.container
        deadline = time.monotonic() + 1
        def stop():
            if time.monotonic() >= deadline:
                raise RequestCancelled
        runner.check_cancelled = stop
        with self.assertRaises(RequestCancelled):
            runner.run("python3", ["-c", "import time; time.sleep(30)"])
        self.assertIsNone(runner.container)
        remaining = subprocess.check_output([*runner.docker, "ps", "-a", "--filter", "name=" + name, "-q"])
        self.assertFalse(remaining.strip())

    def test_go_server_timeout_requires_confirmed_cleanup(self):
        runner = DevelopmentRunner(self.root, "fixture", excluded=lambda _: False, check_cancelled=lambda: None)
        output = "GET localhost:9003/ -> ERROR\nServers are running. Press Ctrl+C to stop."
        for code, text, expected in [(0, output, True), (1, output, False), (0, "still compiling", False)]:
            runner.container, runner.dirty = "fixture", False
            timeout = dict(stdout=text, stderr="", exit_code=-9, timed_out=True, output_limit_exceeded=False)
            cleanup = dict(exit_code=code, timed_out=False, output_limit_exceeded=False)
            with patch.object(runner, "_command", side_effect=[timeout, cleanup]):
                result = runner.run("go", ["run", "main.go"])
            self.assertEqual(result.get("server_stopped", False), expected)
            self.assertEqual(result["stdout"], text)
            self.assertTrue(result["timed_out"])

    def test_runner_keeps_same_container_until_closed(self):
        runner = DevelopmentRunner(self.root, "dev-image", excluded=lambda path: False,
                                   check_cancelled=lambda: None)
        result = {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False,
                  "output_limit_exceeded": False}
        if os.name == "nt":
            tools = Path(self.enterContext(TemporaryDirectory()))
            (tools / "docker.exe").touch()
            self.enterContext(patch.dict(os.environ, PATH=str(tools)))
        with (patch("inquiry_loop.development.shutil.which", return_value="/usr/bin/docker"),
              patch.object(runner, "_command", return_value=result) as command):
            runner.run("g++", ["main.cpp", "-o", "hello"])
            name = runner.container
            runner.run("./hello")
            runner.close()
        create, start, stage, compile_, run, remove = [call.args[0] for call in command.call_args_list]
        if os.name == "nt":
            self.assertEqual(runner.docker, [str(tools / "docker.exe"), "--host",
                                             "npipe:////./pipe/dockerDesktopLinuxEngine"])
        self.assertIn("--network=none", create)
        self.assertIn("--read-only", create)
        self.assertIn("--pull=never", create)
        self.assertNotIn("--mount", create)
        self.assertEqual(start, ["start", name])
        self.assertEqual(stage[:3], ["exec", "-i", name])
        self.assertEqual(compile_[3:], [name, "g++", "main.cpp", "-o", "hello"])
        self.assertEqual(run[3:], [name, "./hello"])
        self.assertEqual(remove, ["rm", "-fv", name])

    def test_runner_accepts_go_tests(self):
        runner = DevelopmentRunner(self.root, "dev-image", excluded=lambda path: False,
                                   check_cancelled=lambda: None)
        runner.container = "fixture-container"
        runner.dirty = False
        with patch.object(runner, "_command", return_value={"timed_out": False,
                                                          "output_limit_exceeded": False}) as command:
            runner.run("go", ["test", "./..."])
        command.assert_called_once_with(["exec", "--workdir", "/workspace", "fixture-container",
                                         "go", "test", "./..."])

    def test_code_tool_saves_source_and_returns_runner_output(self):
        def call(name, args):
            return {"id": name, "function": {"name": name, "arguments": json.dumps(args)}}

        model = Mock()
        model.respond.side_effect = [
            ModelResponse([call("write_file", {"path": "hello.py", "content": 'print("hello")\n'})], ""),
            ModelResponse([call("run_workspace", {"program": "python3", "args": ["hello.py"]})], ""),
            ModelResponse([], "Done."),
        ]
        with patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory:
            runner = factory.return_value
            runner.run.return_value = {"exit_code": 0, "stdout": "hello\n"}
            self.assertEqual(run_development_agent("Run it", model, root=self.root,
                                                   image="dev-image", verbose=False), "Done.")
        self.assertEqual((self.root / "hello.py").read_text(), 'print("hello")\n')
        runner.run.assert_called_once_with(program="python3", args=["hello.py"])
        self.assertIn("run_workspace for Python scripts, tests", model.respond.call_args.args[0][0]["content"])
        runner.close.assert_called_once()
        self.assertIn("hello", model.respond.call_args.args[0][-1]["content"])
        self.assertIn("error", agent.run_shell("python3 hello.py"))

    def test_cli_passes_enabled_tool_schema_and_uses_development_workflow(self):
        model = Mock()
        call = {"id": "build", "function": {"name": "run_workspace",
                                          "arguments": '{"program":"make","args":["test"]}'}}
        model.respond.side_effect = [ModelResponse([call], ""), ModelResponse([], "Build completed.")]
        with (patch("inquiry_loop.agent.create_engine_model", return_value=model) as engine,
              patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory,
              patch("builtins.print")):
            factory.return_value.run.return_value = {"exit_code": 0}
            self.assertEqual(cli.main(["--dev-image", "dev-image", "--no-trace", "Build it"]), 0)
        names = [tool["function"]["name"] for tool in engine.call_args.kwargs["tool_schemas"]]
        self.assertIn("run_workspace", names)
        factory.return_value.run.assert_called_once_with(program="make", args=["test"])

    def test_cancelled_command_removes_its_container(self):
        runner = DevelopmentRunner(self.root, "dev-image", excluded=lambda path: False,
                                   check_cancelled=lambda: None)
        runner.container = "fixture-container"
        runner.dirty = False
        with patch.object(runner, "_command", side_effect=[RequestCancelled, {"exit_code": 0}]) as command:
            with self.assertRaises(RequestCancelled):
                runner.run("python3", ["hello.py"])
        self.assertEqual(command.call_args.args[0], ["rm", "-fv", "fixture-container"])
        self.assertFalse(command.call_args.kwargs["check"])
