import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.development import DevelopmentRunner, _workspace_archive
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.web.workspace import run_development_agent


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_snapshot_contains_source_without_protected_files_or_links(self):
        (self.root / "hello.py").write_text('print("hello")\n')
        (self.root / ".env").write_text("PRIVATE=fixture")
        (self.root / "alias.py").symlink_to(self.root / "hello.py")
        (self.root / "target").mkdir()
        (self.root / "target" / "cached").touch()
        output = io.BytesIO()
        _workspace_archive(self.root, output, lambda path: path.name == ".env", lambda: None)
        with tarfile.open(fileobj=output) as archive:
            self.assertEqual(archive.getnames(), ["hello.py"])
            self.assertEqual(archive.extractfile("hello.py").read(), b'print("hello")\n')

    def test_runner_keeps_same_container_until_closed(self):
        runner = DevelopmentRunner(self.root, "dev-image", excluded=lambda path: False,
                                   check_cancelled=lambda: None)
        result = {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False,
                  "output_limit_exceeded": False}
        with (patch("inquiry_loop.development.shutil.which", return_value="/usr/bin/docker"),
              patch.object(runner, "_command", return_value=result) as command):
            runner.run("g++", ["main.cpp", "-o", "hello"])
            name = runner.container
            runner.run("./hello", [])
            runner.close()
        create, start, stage, compile_, run, remove = [call.args[0] for call in command.call_args_list]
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
