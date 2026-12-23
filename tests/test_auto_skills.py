import copy
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop import agent, cli
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.web.controller import Controller


class Scripted:
    def __init__(self, *names):
        self.tool_schemas = agent.TOOL_SCHEMAS
        self.calls = iter(names)
        self.prompts = []
        self.schemas = []

    def respond(self, messages, **kwargs):
        self.prompts.append(copy.deepcopy(messages))
        self.schemas.append(getattr(self, "tool_schemas", None) or self.tools)
        name = next(self.calls, None)
        if name is None:
            return [], "Done"
        return [{"id": str(len(self.prompts)), "function": {
            "name": "load_skill", "arguments": json.dumps({"name": name})}}], ""


class AutoSkillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.dict(os.environ, HOME=str(self.root), INQUIRY_SKILL_PATH=""))
        self.path = self.fixture("local", "Private guidance")
        self.fixture("blocked", "Unavailable", "disable-model-invocation: true\n")
        self.skills = ManualSkills(self.root)
        self.command("auto")
        self.notices = []

    def fixture(self, name, body, extra=""):
        path = self.root / ".skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {name}\ndescription: Description of {name}\n{extra}---\n{body}")
        return path

    def command(self, *args):
        return self.skills.command("/skill", args, "code")

    def execute(self, model, request="Review these changes"):
        task, workflow = self.skills.prepare(request, "code", agent.run_agent, self.notices.append)
        context = agent.RunContext()
        workflow(task, model, workspace_root=self.root, verbose=False, context=context, max_steps=8)
        return context.messages

    def test_progressive_loading_and_deduplication(self):
        model = Scripted("code-review", "code-review")
        history = self.execute(model)
        self.assertEqual(model.schemas[0][-1]["function"]["name"], "load_skill")
        self.assertIs(model.tool_schemas, agent.TOOL_SCHEMAS)
        self.assertNotIn("load_skill", str(model.tool_schemas))
        for i, prompt in enumerate(model.prompts):
            system = prompt[0]["content"]
            self.assertIn("Review a diff", system)
            self.assertEqual(system.count("Start with the requested diff"), int(i > 0))
            self.assertNotIn("smallest reproduction", system)
        self.assertNotIn("Start with the requested diff", str(history))
        self.assertIn("already_loaded", str(history))
        self.assertEqual(sum("Skill (auto)" in n for n in self.notices), 1)
        self.assertIn("SKILL.md", self.notices[-1])
        self.assertIn("tokens", self.notices[-1])

    def test_unrelated_and_flat_responses_schema(self):
        model = Scripted()
        del model.tool_schemas
        model.tools = [{"type": "function", "name": "list_dir"}]
        self.execute(model, "What is two plus two?")
        self.assertEqual(len(model.prompts), 1)
        self.assertEqual(model.schemas[0][-1]["name"], "load_skill")
        self.assertNotIn("smallest reproduction", str(model.prompts))
        self.assertEqual(len(model.tools), 1)

    def test_trust_and_revision(self):
        model = Scripted("local", "blocked")
        history = self.execute(model)
        self.assertNotIn("Description of", model.prompts[0][0]["content"])
        self.assertIn("Skill unavailable", str(history))
        with self.assertRaisesRegex(ValueError, "manual only"):
            self.command("trust", "blocked")
        self.command("trust", "local")
        model = Scripted("local")
        self.execute(model)
        self.assertIn("Private guidance", model.prompts[-1][0]["content"])
        self.command("untrust", "local")
        model = Scripted()
        self.execute(model)
        self.assertNotIn("Description of local", str(model.prompts))
        self.command("trust", "local")
        self.path.write_text(self.path.read_text() + " edited")
        self.assertIn("changed or unavailable", str(self.execute(Scripted("local"))))
        self.skills.refresh()
        self.assertEqual(self.skills.trust_status(self.skills.entries["local"]), "untrusted")

    def test_budget_and_small_windows(self):
        self.fixture("oversize", "x" * 10000)
        self.skills.refresh()
        self.command("trust", "oversize")
        model = Scripted("oversize")
        self.assertIn("context budget", str(self.execute(model)))
        self.assertNotIn("x" * 100, str(model.prompts))
        small = Scripted()
        small.max_context_tokens = 1024
        self.execute(small)
        self.assertNotIn("load_skill", str(small.schemas))
        self.assertNotIn("Optional skills", str(small.prompts))

    def test_combined_limit_and_catalog_bound(self):
        for i in range(40):
            self.fixture(f"extra{i:02}", str(i) + "z" * 2750)
        self.skills.refresh()
        for i in range(40):
            self.command("trust", f"extra{i:02}")
        model = Scripted("extra00", "extra01", "extra39")
        history = self.execute(model)
        self.assertIn("Description of extra00", str(model.prompts[0]))
        self.assertNotIn("Description of extra39", str(model.prompts[0]))
        self.assertIn("0" + "z" * 100, str(model.prompts[-1]))
        self.assertNotIn("1" + "z" * 100, str(model.prompts[-1]))
        self.assertIn("context budget", str(history))
        self.assertIn("Skill unavailable", str(history))

    def test_manual_precedence_and_fallback(self):
        model = Scripted()
        model.supports_tools = False
        self.execute(model)
        self.assertIn("Manual selection", self.notices[-1])
        self.execute(model, "$debugging Fix this")
        self.assertIn("smallest reproduction", str(model.prompts[-1]))
        for action in ("code-review", "off", "manual"):
            self.command(action)
            self.execute(model := Scripted())
            self.assertNotIn("load_skill", str(model.schemas))
            self.assertNotIn("Optional skills", str(model.prompts))

    def test_interactive_and_web(self):
        commands = ["/code", "/skill auto", "Debug failure", "/skill manual", "Another task"]
        terminal = Scripted("debugging")
        with (patch("builtins.input", side_effect=commands + ["/quit"]),
              redirect_stdout(io.StringIO()) as output):
            cli.run_interactive(terminal, backend="stub")
        self.assertIn("Skill (auto): debugging", output.getvalue())
        browser = Scripted("debugging")
        web = Controller(db=None, workspace=self.root, backend="stub", model=None,
                         model_path=None, base_url=None, max_steps=5)
        web.models = InteractiveModels(None, "stub", browser)
        self.addCleanup(web.close)
        events = []
        for text in commands:
            web.dispatch(text, lambda kind, data: events.append((kind, data)))
        self.assertIn("Skill (auto): debugging", str(events))
        for model in (terminal, browser):
            self.assertIn("smallest reproduction", str(model.prompts[1]))
            self.assertNotIn("Optional skills", str(model.prompts[-1]))
            self.assertNotIn("load_skill", str(model.schemas[-1]))
