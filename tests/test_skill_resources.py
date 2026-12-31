from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.actions import _run_chat
from inquiry_loop.development import DevelopmentRunner
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.skills.resources import FILE_LIMIT, PAGE_SIZE, SkillResources
from inquiry_loop.web.controller import Controller
from inquiry_loop.web.workspace import run_development_agent


class Model:
    tool_schemas = agent.TOOL_SCHEMAS

    def __init__(self, *calls):
        self.calls = iter(calls)
        self.schemas = []
        self.results = []

    def respond(self, messages, **kwargs):
        self.schemas.append({s["function"]["name"] for s in self.tool_schemas})
        if messages[-1]["role"] == "tool":
            self.results.append(json.loads(messages[-1]["content"]))
        call = next(self.calls, None)
        if not call:
            return [], "Done"
        name, args = call
        return [{"id": str(len(self.schemas)), "function": {"name": name,
                 "arguments": json.dumps({"name": "sample", **args})}}], ""


READ = ("read_skill_file", {"path": "references/check.md"})
RUN = ("run_skill_script", {"path": "scripts/check.py", "args": ["two words"]})


class ResourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.dict(os.environ, HOME=str(self.root), USERPROFILE=str(self.root), INQUIRY_SKILL_PATH=""))
        self.skill = self.root / ".inquiry-loop/skills/sample"
        self.project = self.root / "project"
        self.project.mkdir()
        for sub in ("references", "assets", "scripts"):
            (self.skill / sub).mkdir(parents=True)
        self.definition = self.skill / "SKILL.md"
        self.definition.write_text("""---
name: sample
description: Fixture
---
Use [checklist](./references/check.md), assets/template.txt and `scripts/check.py`.
See [details](details.md). Test assets/link, assets/dir/file, assets/hard,
assets/large, assets/db, assets/binary, scripts/link.py and scripts/sample.sh.
""")
        (self.skill / "references/check.md").write_text("Check the edges.")
        (self.skill / "details.md").write_text("Details")
        (self.skill / "assets/template.txt").write_text("Title: {{name}}")
        (self.skill / "scripts/check.py").write_text("print('ok')")
        self.skills = ManualSkills(self.project)
        self.active = {"sample": self.skills.entries["sample"]}
        self.files = SkillResources(self.active, self.skill / "assets/db")

    def test_checklist_template_and_paging(self):
        def read(path, **kwargs):
            return self.files.read(name="sample", path=path, **kwargs)
        self.assertEqual(read("./references/check.md")["content"], "Check the edges.")
        self.assertEqual(read("assets/template.txt")["content"], "Title: {{name}}")
        self.assertEqual(read("details.md")["content"], "Details")
        (self.skill / "details.md").write_text("x" * PAGE_SIZE + "end")
        first = read("details.md")
        self.assertFalse(first["eof"])
        self.assertEqual(read("details.md", offset=first["next_offset"])["content"], "end")
        self.definition.write_text(self.definition.read_text() + "new version")
        with self.assertRaisesRegex(ValueError, "changed"):
            read("details.md")

    def test_resource_boundaries(self):
        external = self.root / "file"
        external.write_text("outside")
        assets = self.skill / "assets"
        (assets / "link").symlink_to(external)
        (assets / "dir").symlink_to(self.root)
        os.link(external, assets / "hard")
        (assets / "large").write_bytes(b"x" * (FILE_LIMIT + 1))
        (assets / "binary").write_bytes(b"hello\x00")
        (assets / "db").write_text("secret")
        (assets / "other").write_text("unlisted")
        for path in ("../file", str(external), "assets/../details.md", "assets/link",
                     "assets/dir/file", "assets/hard", "assets/large", "assets/db",
                     "assets/binary", "assets/other", ".env", "references//check.md"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.files.read(name="sample", path=path)
        with self.assertRaises(ValueError):
            self.files.read(name="other", path="details.md")

    def test_helper_requires_runner_and_valid_script(self):
        with self.assertRaises(ValueError):
            self.files.run(name="sample", **RUN[1])
        runner = Mock()
        files = SkillResources(self.active, runner=runner)
        (self.skill / "scripts/link.py").symlink_to(self.skill / "scripts/check.py")
        for path in ("scripts/link.py", "scripts/sample.sh", "details.md", "scripts/../check.py"):
            with self.assertRaises(ValueError):
                files.run(name="sample", path=path)
        runner.run_skill.assert_not_called()

    def test_development_only_on_explicit_tool_call(self):
        with patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory:
            runner = factory.return_value
            runner.run_skill.return_value = {"exit_code": 0, "stdout": "ok"}
            task, fn = self.skills.prepare("$sample Check", "code", run_development_agent, Mock())
            fn(task, Model(), root=self.project, image="test", verbose=False)
            runner.run_skill.assert_not_called()
            model = Model(RUN)
            fn(task, model, root=self.project, image="test", verbose=False)
            runner.run_skill.assert_called_once_with("print('ok')", ["two words"])
            self.assertIn("run_skill_script", model.schemas[0])
            self.assertEqual(model.results[0]["stdout"], "ok")
            self.assertEqual(model.results[0]["environment"], "Docker container")

    def test_runner_stages_only_source_on_stdin(self):
        runner = DevelopmentRunner(self.project, "test", excluded=lambda p: False, check_cancelled=lambda: None)
        runner.dirty = False
        runner.container = "fixture"
        def command(argv, *, stdin):
            self.assertEqual(argv, ["exec", "-i", "--workdir", "/workspace", "fixture",
                                    "python3", "-I", "-", "two words"])
            self.assertEqual(stdin.read(), b"print('ok')")
            return {"timed_out": False, "output_limit_exceeded": False}
        with patch.object(runner, "_command", side_effect=command):
            SkillResources(self.active, runner=runner).run(name="sample", **RUN[1])
            with self.assertRaises(ValueError):
                runner.run_skill("pass", ["bad\x00"])

    def test_auto_resources_require_activation(self):
        self.skills.command("/skill", ["trust", "sample"], "code")
        self.skills.command("/skill", ["auto"], "code")
        task, fn = self.skills.prepare("Check", "code", agent.run_agent, Mock())
        model = Model(READ, ("load_skill", {}), READ, RUN)
        fn(task, model, workspace_root=self.project, verbose=False)
        self.assertNotIn("read_skill_file", model.schemas[0])
        self.assertIn("error", model.results[0])
        self.assertIn("read_skill_file", model.schemas[2])
        self.assertEqual(model.results[2]["content"], "Check the edges.")
        self.assertNotIn("run_skill_script", model.schemas[3])
        self.assertIn("error", model.results[3])

    def test_manual_cli_and_web(self):
        terminal, browser = Model(READ), Model(READ)
        with patch("builtins.input", side_effect=["$sample Check", "/quit"]), redirect_stdout(io.StringIO()):
            cli.run_interactive(terminal, backend="stub")
        web = Controller(db=None, workspace=self.project, backend="stub", model=None,
                         model_path=None, base_url=None, max_steps=4)
        self.addCleanup(web.close)
        web.models = InteractiveModels(None, "stub", browser)
        web.dispatch("/code", Mock())
        web.dispatch("$sample Check", Mock())
        self.assertEqual(terminal.results, browser.results)
        self.assertEqual(browser.results[0]["content"], "Check the edges.")

    def test_restricted_modes_do_not_bind_tools(self):
        for mode in ("chat", "research"):
            _, fn = self.skills.prepare("$sample Explain", mode, _run_chat, Mock())
            self.assertEqual(set(fn.keywords), {"skill_prompt"})
            self.assertNotIn("Check the edges.", fn.keywords["skill_prompt"])
