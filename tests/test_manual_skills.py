import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import cli, research
from inquiry_loop.actions import _run_chat
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.response_types import ModelResponse, RunContext
from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.web.controller import Controller
from tests.test_interactive import ReusableModel
from tests.test_research import OBSERVATION, QUESTION


class ManualSkillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.dict(os.environ, HOME=str(self.root), INQUIRY_SKILL_PATH=""))
        self.skills = ManualSkills(self.root)

    def test_cli_and_browser_match(self):
        commands = ["/chat", "/skills technical-writing", "$technical-writing Rewrite",
                    "Plain", "/skill technical-writing", "Pinned", "/skill clear", "Plain again",
                    "/code", "$debugging Fix", "/skill off", "Ordinary"]
        terminal = ReusableModel()
        with (patch("builtins.input", side_effect=commands + ["/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output,
              patch("inquiry_loop.cli.Path.cwd", return_value=self.root)):
            cli.run_interactive(terminal, backend="stub")
        self.assertIn("Skill (once)", output.getvalue())
        self.assertIn("Pinned skill: technical-writing", output.getvalue())

        browser = ReusableModel()
        controller = Controller(db=None, workspace=self.root, backend="stub", model=None,
                                model_path=None, base_url=None, max_steps=4)
        controller.models = InteractiveModels(None, "stub", browser)
        self.addCleanup(controller.close)
        events = []
        for command in commands:
            controller.dispatch(command, lambda kind, data: events.append((kind, data)))
        self.assertFalse(controller.state()["skills_enabled"])
        self.assertEqual([data["text"] for kind, data in events if kind == "request"],
                         ["Rewrite", "Plain", "Pinned", "Plain again", "Fix", "Ordinary"])
        for model in (terminal, browser):
            self.assertEqual(len(model.histories), 6)
            self.assertEqual(model.tool_permissions[:4], [False] * 4)
            for i, prompt in enumerate(model.histories):
                self.assertEqual("User-selected skill" in prompt[0]["content"], i in (0, 2, 4))
            self.assertIn("smallest reproduction", model.histories[4][0]["content"])
        self.assertEqual(terminal.histories[:4], browser.histories[:4])

    def test_scope_and_revalidation(self):
        self.assertEqual({row["key"] for row in self.skills.choices("code")},
                         {"code-review", "debugging", "technical-writing", "python-testing", "skill-creator"})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.skills.command("/skill", ["debugging"], "chat")
        self.skills.command("/skill", ["debugging"], "code")
        self.assertIn("no pin", self.skills.status("chat"))
        task, workflow = self.skills.prepare("$python-testing Test", "code", Mock(), Mock())
        self.assertEqual(task, "Test")
        self.assertIn("observable assertion", workflow.keywords["skill_prompt"])
        self.assertIn("debugging", self.skills.status("code"))
        self.skills.command("/skill", ["off"], "code")
        self.assertFalse(self.skills.pins)
        self.assertEqual(self.skills.select("$debugging literal", "code"), ("$debugging literal", "", ""))
        self.skills.command("/skill", ["manual"], "code")
        self.assertTrue(self.skills.enabled)

    def test_extra_root_and_duplicates(self):
        for name in (".skills", "external"):
            folder = self.root / name / "check"
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text(f"---\nname: check\ndescription: Inspect\n---\n{name}")
        with patch.dict(os.environ, INQUIRY_SKILL_PATH=str(self.root / "external")):
            self.skills.command("/skills", [], "chat")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.skills.command("/skill", ["check"], "chat")
        keys = [k for k in self.skills.entries if k.startswith("check@")]
        self.assertEqual(len(keys), 2)
        self.skills.command("/skill", [keys[0]], "chat")
        path = self.skills.entries[keys[0]].path
        path.write_text(path.read_text() + " changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.skills.prepare("Task", "chat", _run_chat, Mock())

    def test_chat_checkpoint_excludes_guidance(self):
        context = RunContext()
        task, workflow = self.skills.prepare("$technical-writing Explain", "chat", _run_chat, Mock())
        workflow(task, ReusableModel(), max_steps=2, metrics=None, context=context)
        self.assertEqual(context.messages[0], {"role": "user", "content": "Explain"})
        self.assertNotIn("User-selected skill", str(context.messages))

    def test_research_only_applies_skill_at_synthesis(self):
        task, workflow = self.skills.prepare("$deep-research " + QUESTION, "research",
                                             research.run_research, Mock())
        search = Mock(return_value=OBSERVATION)
        model = Mock()
        model.respond.return_value = ModelResponse([], "gpt-oss-120b and gpt-oss-20b [S1].", {})
        workflow(task, model, search_fn=search)
        search.assert_called_once_with(QUESTION, max_results=8, provider="tavily")
        prompt = model.respond.call_args.args[0]
        self.assertIn("independent confirmation", prompt[0]["content"])
        self.assertIn("Cite each factual claim", prompt[0]["content"])
