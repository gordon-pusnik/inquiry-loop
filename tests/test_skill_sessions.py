"""Pins are session metadata. Only a validated selection enters the next system prompt."""

import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import cli
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.session_store import SessionRunner, SessionStore
from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.web.controller import Controller
from tests.test_sessions import Model as SessionModel


class Model(SessionModel):
    def respond(self, messages, **kwargs):
        return super().respond(messages)


MARKER = "Only this skill says amber."


class SkillSessionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.enterContext(contextlib.chdir(self.root))
        self.enterContext(patch.dict(os.environ, HOME=str(self.root), INQUIRY_DEV_IMAGE="",
                                    INQUIRY_SKILL_PATH="", INQUIRY_COMPACT_KEEP_TURNS="1",
                                    INQUIRY_MODEL_SUMMARIES="false"))
        self.path = self.root / "sessions.sqlite3"
        self.store = SessionStore(self.path)
        self.addCleanup(self.store.close)
        self.file = self.root / ".skills/local/SKILL.md"
        self.file.parent.mkdir(parents=True)
        self.file.write_text("---\nname: local\ndescription: Test pin\n---\n" + MARKER)

    def terminal(self, model, *commands, sid=None, single=None):
        args = ["--llm=mlx", "--db", str(self.path)]
        if sid:
            args.extend(["--resume", sid])
        args.append(single or "--interactive")
        with (patch("inquiry_loop.cli.create_model", return_value=model),
              patch("builtins.input", side_effect=[*commands, "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(args), 0)
        return output.getvalue()

    def web(self, model):
        web = Controller(db=self.path, workspace=self.root, backend="mlx", model=None,
                         model_path=None, base_url=None, max_steps=6)
        self.addCleanup(web.close)
        web.models = InteractiveModels(None, "mlx", model)
        return web

    def pin(self):
        self.terminal(Model(), "/skill local", "First")
        return self.store.list_sessions()[0]["id"]

    def test_persists_without_body_and_survives_compaction(self):
        model = Model([ModelResponse([], "old reply " * 250)] * 3)
        self.terminal(model, "/skill local", "First", "$debugging Second", "Third", "/compact")
        self.assertEqual([str(h).count(MARKER) for h in model.histories], [1, 0, 1])
        sid = self.store.list_sessions()[0]["id"]
        snapshot = self.store.get_session(sid)
        self.assertGreater(snapshot["compact_through"], 0)
        self.assertNotIn(MARKER, snapshot["history_json"])
        self.assertNotIn("smallest reproduction", snapshot["history_json"])
        self.assertEqual(self.store.skill_pin(sid)[:2], (str(self.file), "local"))
        resumed = Model()
        self.assertIn("Restored pinned skill", self.terminal(resumed, sid=sid, single="Continue"))
        self.assertEqual(str(resumed.histories[0]).count(MARKER), 1)
        self.assertLess(len(resumed.histories[0][2]["content"]), 300)
        self.assertNotIn("smallest reproduction", str(resumed.histories))

    def test_cli_to_web_clear_and_new(self):
        sid = self.pin()
        model = Model()
        web = self.web(model)
        emit = Mock()
        web.dispatch("/resume " + sid, emit)
        self.assertIn("Pinned skill: local", web.state()["skill_status"])
        web.dispatch("Second", emit)
        web.dispatch("/chat", emit)
        web.dispatch("Third", emit)
        web.dispatch("/code", emit)
        web.dispatch("Fourth", emit)
        web.dispatch("/new", emit)
        web.dispatch("Fresh", emit)
        self.assertEqual([str(h).count(MARKER) for h in model.histories], [1, 0, 1, 0])
        self.assertIsNotNone(self.store.skill_pin(sid))
        web.dispatch("/resume " + sid, emit)
        web.dispatch("/skill clear", emit)
        self.assertIsNone(self.store.skill_pin(sid))
        next_model = Model()
        self.terminal(next_model, sid=sid, single="Continue")
        self.assertNotIn(MARKER, str(next_model.histories))

    def test_stale_pin_never_follows_another_source(self):
        sid = self.pin()
        duplicate = self.root / ".agents/skills/local/SKILL.md"
        duplicate.parent.mkdir(parents=True)
        duplicate.write_text(self.file.read_text().replace(MARKER, "Unwanted substitute"))
        same = Model()
        self.terminal(same, sid=sid, single="Original source")
        self.assertIn(MARKER, str(same.histories))
        self.file.write_text(self.file.read_text() + " changed")
        for remove in (False, True):
            if remove:
                self.file.unlink()
            model = Model()
            output = self.terminal(model, sid=sid, single="Continue")
            self.assertIn("changed or is missing", output)
            self.assertNotIn("User-selected skill", str(model.histories))
            self.assertNotIn("Unwanted substitute", str(model.histories))

    def test_untrust_removes_matching_pin_without_restoring_auto_trust(self):
        self.terminal(Model(), "/skill trust local", "/skill local", "First")
        sid = self.store.list_sessions()[0]["id"]
        web = self.web(Model())
        web.dispatch("/resume " + sid, Mock())
        item = next(s for s in web.state()["skills"] if s["key"] == "local")
        self.assertEqual(item["trust"], "untrusted")
        web.dispatch("/skill untrust local", Mock())
        self.assertIsNone(self.store.skill_pin(sid))
        self.assertNotIn("Pinned", web.state()["skill_status"])

    def test_scope_and_cascade(self):
        sid = self.pin()
        with self.assertRaisesRegex(ValueError, "working directory"):
            SessionRunner(self.store, "mlx", "test-model", sid, cwd=self.root.parent)
        with self.assertRaisesRegex(ValueError, "backend/model"):
            SessionRunner(self.store, "mlx", "different", sid)
        skills = ManualSkills(self.root)
        for model, expected in [("test-model", True), ("second", False), ("test-model", True)]:
            runner = SessionRunner(self.store, "mlx", model, sid if expected else None)
            skills.connect(runner, "code", ("mlx", model), Mock())
            self.assertEqual("code" in skills.pins, expected)
        self.store.delete_session(sid)
        self.assertIsNone(self.store.skill_pin(sid))

    def test_expired_tool_output_uses_receipt_without_rewriting_history(self):
        self.file.write_text(self.file.read_text() + " See references/example.md")
        file = self.file.parent / "references/example.md"
        file.parent.mkdir()
        file.write_text("Ephemeral checklist text")
        args = json.dumps({"name": "local", "path": "references/example.md"})
        call = {"id": "fetch", "type": "function", "function": {"name": "read_skill_file", "arguments": args}}
        model = Model([ModelResponse([call], ""), ModelResponse([], "Checked"), ModelResponse([], "Finished")])
        model.tool_schemas = [{"type": "function", "function": {"name": "read_file"}}]
        self.terminal(model, "$local Check", "Next")
        self.assertIn("Ephemeral checklist text", str(model.histories[1]))
        self.assertNotIn("Ephemeral checklist text", str(model.histories[2]))
        self.assertIn("expired", str(model.histories[2]))
        sid = self.store.list_sessions()[0]["id"]
        self.assertIn("Ephemeral checklist text", self.store.get_session(sid)["history_json"])
        self.assertIsNone(self.store.skill_pin(sid))

    def test_too_large_pin_does_not_silently_truncate(self):
        self.file.write_text(self.file.read_text() + "x" * 5000)
        model = Model()
        model.max_context_tokens = 1024
        output = self.terminal(model, "/chat", "/skill local", "Test", "/skill clear", "Retry")
        self.assertIn("1024-token window", output)
        self.assertEqual(len(model.histories), 1)
        self.assertNotIn(MARKER, str(model.histories))

    def test_pin_before_lazy_load_and_auto_compaction(self):
        model = Model([ModelResponse([], "long answer " * 350)] * 3)
        web = self.web(model)
        web.models = InteractiveModels(lambda *args, **kwargs: model, None, None)
        emit = Mock()
        web.dispatch("/skill local", emit)
        self.assertIsNone(web.models.model)
        self.assertFalse(self.store.list_sessions())
        web.dispatch("First", emit)
        sid = web.state()["session"]
        self.assertEqual(self.store.skill_pin(sid)[0], str(self.file))
        web.dispatch("Second", emit)
        other = Model()
        with patch.dict(os.environ, INQUIRY_CONTEXT_LIMIT="500", INQUIRY_AUTO_COMPACT="true", INQUIRY_HISTORY_PREVIEW_CHARS="1024",
                        INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="0"):
            output = self.terminal(other, sid=sid, single="Continue")
        self.assertIn("Auto-compaction", output)
        self.assertEqual(str(other.histories[0]).count(MARKER), 1)
        self.assertLess(len(other.histories[0][2]["content"]), 4200)

    def test_no_trace_model_switch_and_off(self):
        skills = ManualSkills(self.root)
        skills.connect(None, "code", ("mlx", "one"), Mock())
        skills.command("/skill", ["local"], "code")
        skills.connect(None, "code", ("mlx", "two"), Mock())
        self.assertNotIn("code", skills.pins)
        skills.connect(None, "code", ("mlx", "one"), Mock())
        self.assertIn("code", skills.pins)
        self.assertFalse(self.store.list_sessions())
        sid = self.pin()
        self.terminal(Model(), "/skill off", sid=sid)
        self.assertIsNone(self.store.skill_pin(sid))

    def test_v5_migration(self):
        path = self.root / "old.sqlite3"
        with contextlib.closing(SessionStore(path)) as store:
            sid = store.create_session("mlx", "test-model")
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.execute("DROP TABLE session_skill_pins")
            db.execute("PRAGMA user_version=5")
        with contextlib.closing(SessionStore(path)) as store:
            self.assertIsNone(store.skill_pin(sid))
            self.assertEqual(store.get_session(sid)["model"], "test-model")
