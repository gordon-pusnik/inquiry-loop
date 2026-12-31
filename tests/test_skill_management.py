import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.response_types import ModelTokenLimitError, RunContext
from inquiry_loop.token_budget import TokenBudget
from inquiry_loop.skills import discover
from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.web.controller import Controller


DEFINITION = """---
name: python-review
description: Review Python diffs for regressions.
metadata:
  version: "1"
---
Check the [checklist](references/check.md) before reviewing.
"""
DRAFT = dict(definition=DEFINITION, activate="Review my Python diff", skip="Explain slicing",
             files=["references/check.md\nVerify exception boundaries."])
READ = ("read_skill_file", {"name": "python-review", "path": "references/check.md"})


class Model:
    tool_schemas = agent.TOOL_SCHEMAS

    def __init__(self, *calls):
        self.calls = iter(calls)
        self.schemas = []
        self.prompts = []

    def respond(self, messages, **kwargs):
        self.schemas.append({s["function"]["name"] for s in self.tool_schemas})
        self.prompts.append(str(messages))
        call = next(self.calls, None)
        if isinstance(call, Exception):
            raise call
        if not call:
            return [], "Done"
        name, args = call
        return [{"id": str(len(self.schemas)), "function": {"name": name,
                 "arguments": json.dumps(args)}}], ""


class ManagementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(contextlib.chdir(self.root))
        self.enterContext(patch.dict(os.environ, HOME=str(self.root), INQUIRY_DEV_IMAGE="", INQUIRY_SKILL_PATH=""))
        self.skills = ManualSkills(self.root)
        self.manager = self.skills.manager
        self.folder = self.root / ".skills/python-review"

    def apply(self):
        self.manager.command(["apply", self.manager.pending.token])

    def author(self, model):
        self.skills.refresh()
        _, selection, _ = self.skills.select("$skill-creator Create a review skill", "code")
        return agent.run_agent("Create a review skill", model, selected_skill=selection,
                               skill_author=(self.manager, Mock()), verbose=False,
                               context=RunContext(budget=TokenBudget()))

    def test_split_pair_then_incremental_update(self):
        self.manager.draft(**{**DRAFT, "files": ["references/check.md", "original"]})
        self.apply()
        model = Model(("stage_skill_file", dict(path="tests/check.py", content="assert True")),
                      ("draft_skill", dict(definition=DEFINITION + "More checks.", activate="Review")), None)
        self.author(model)
        self.assertEqual(self.manager.pending.after["references/check.md"], b"original")
        self.assertEqual(self.manager.pending.after["tests/check.py"], b"assert True")
        self.assertFalse((self.folder / "tests").exists())

    def test_empty_output_recovers_with_structured_draft(self):
        files = [dict(path="references/check.md", content="Check inputs")]
        model = Model(ModelTokenLimitError("limit", cause="output"),
                      ("draft_skill", {**DRAFT, "files": files}), None)
        self.author(model)
        self.assertIn("Omit unchanged files", model.prompts[1])
        self.assertIn("stage_skill_file", model.schemas[1])
        self.assertEqual(self.manager.pending.after["references/check.md"], b"Check inputs")
        self.assertFalse(self.folder.exists())

    def test_validation_failure_survives_exhausted_retry(self):
        limit = ModelTokenLimitError("limit", cause="output")
        model = Model(("draft_skill", {**DRAFT, "files": ["scripts/bad.py"]}), limit, limit)
        result = self.author(model)
        self.assertIn("scripts/bad.py", result)
        self.assertIn("output limit", result)
        self.assertIsNone(self.manager.pending)

    def test_saved_examples_survive_restart_and_can_be_cleared(self):
        self.manager.draft(**DRAFT)
        self.apply()
        manager = ManualSkills(self.root).manager
        fields = json.loads(manager.command(["fields", "python-review"]))
        self.assertEqual(fields["activate"], DRAFT["activate"])
        self.assertEqual(fields["skip"], DRAFT["skip"])
        manager.build(dict(fields, activate="Review this patch", skip=""))
        manager.apply(manager.pending.token)
        saved = manager.builder_fields("python-review")
        self.assertEqual(saved["activate"], "Review this patch")
        self.assertEqual(saved["skip"], "")
        manager.build(dict(saved, activate="Review again"))
        manager.apply(manager.pending.token)
        with self.assertRaisesRegex(ValueError, "changed"):
            manager.build(saved)
        (self.folder / ".inquiry-loop-managed").write_text("inquiry-loop-v1\n")
        self.assertEqual(manager.builder_fields("python-review")["activate"], "")

    def test_builder_without_skip_tests_only_the_matching_request(self):
        fields = dict(name="python-review", description="Review Python", instructions="Inspect the diff.",
                      activate="Review my Python diff")
        preview = self.manager.command(["build", json.dumps(fields)])
        self.assertNotIn("Should skip", preview)
        model = Model(("load_skill", {"name": "python-review"}))
        result = self.skills.command("/skill", ["test"], "code", model=model)
        self.assertIn("PASS · activate", result)
        self.assertEqual(len(model.schemas), 1)

    def test_web_generated_skill_is_written_and_usable_without_skip(self):
        draft = {k: v for k, v in DRAFT.items() if k != "skip"}
        model = Model(("draft_skill", draft), None, READ)
        web = Controller(db=None, workspace=self.root, backend="mlx", model=None,
                         model_path=None, base_url=None, max_steps=6)
        self.addCleanup(web.close)
        web.models = InteractiveModels(None, "mlx", model)
        emit = Mock()
        web.dispatch("/code", emit)
        web.dispatch("$skill-creator Create a new Code-only workspace skill named python-review. "
                     "Omit the optional skip example. Brief: Inspect the diff.", emit)
        change = web.state()["skill_change"]
        self.assertNotIn("Should skip", change["preview"])
        self.assertFalse(self.folder.exists())
        web.dispatch("/skill apply " + change["token"], emit)
        path = self.folder / "SKILL.md"
        self.assertEqual(path.read_text(), DEFINITION)
        self.assertIn(str(path), str(emit.call_args_list))
        web.dispatch("$python-review Review this Python diff", emit)
        self.assertIn("Verify exception boundaries", model.prompts[-1])

    def test_portable_draft_export_and_reimport(self):
        fixture = Path(__file__).resolve().parent / "fixtures/skills/llm-deployment-advisor"
        def contents(folder):
            return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
                    if p.is_file() and p.name != ".inquiry-loop-managed"}

        original = contents(fixture)
        companions = [path + "\n" + data.decode() for path, data in original.items() if path != "SKILL.md"]
        self.manager.draft(definition=original["SKILL.md"].decode(), activate="Estimate memory", files=companions)
        draft = self.manager.pending
        self.assertTrue(self.manager.state()["can_export_draft"])
        self.assertIn("Added tests/test_probe.py", draft.preview)
        self.assertEqual(draft.after, original)
        destination = self.root / "release copy"
        for token, path in [("stale", destination), (draft.token, self.root / ".skills" / "copy"),
                            (draft.token, self.root / "missing" / "copy")]:
            with self.assertRaises((ValueError, OSError)):
                self.manager.command(["export-draft", token, str(path)])
            self.assertIs(self.manager.pending, draft)
        command = ["export-draft", draft.token, str(destination)]
        self.skills.command("/skill", command, "code")
        self.manager.command(["discard"])
        self.assertIs(self.manager.pending, draft)
        self.assertFalse(destination.exists())
        self.manager.command(command)
        self.apply()
        self.assertIs(self.manager.pending, draft)
        self.assertFalse(self.manager.root.exists())
        self.assertEqual(contents(destination), original)
        self.assertFalse((destination / ".inquiry-loop-managed").exists())
        self.manager.command(["discard"])
        clean = self.root / "another workspace"
        clean.mkdir()
        moved = destination.rename(clean / fixture.name)
        other = ManualSkills(clean).manager
        (moved / ".DS_Store").write_bytes(b"\0finder metadata")
        other.command(["import", moved.name])
        other.apply(other.pending.token)
        installed = other.root / fixture.name
        self.assertEqual(contents(installed), original)
        (installed / ".DS_Store").write_bytes(b"\0finder metadata")
        self.assertEqual(other.builder_fields(moved.name)["name"], moved.name)
        (installed / ".DS_Store").unlink()
        (moved / "CHANGELOG.md").unlink()
        (moved / "README.md").write_text("Changed")
        preview = other.command(["update", moved.name, moved.name])
        self.assertIn("Deleted CHANGELOG.md", preview)
        self.assertIn("Modified README.md", preview)
        other.command(["discard"])
        self.assertEqual(contents(installed), original)

    def test_nonportable_draft_paths(self):
        for paths in [("tests/A.py", "tests/a.py"), ("tests/Foo/a", "tests/foo/b"),
                      ("tests/CON.txt",), ("tests/aux:stream",), ("tests/file.",),
                      ("tests/local", "tests/local/nested"), ("tests/../bad",),
                      ("tests/é", "tests/e\u0301"), ("tests/a", "tests/a")]:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                self.manager.draft(**{**DRAFT, "files": DRAFT["files"] + [p + "\ntext" for p in paths]})
            self.assertFalse(self.folder.exists())

    def test_cli_verify_draft_without_image_preserves_preview(self):
        self.manager.draft(**{**DRAFT, "definition": DEFINITION + "\nRun scripts/smoke.py",
                              "files": [*DRAFT["files"], "scripts/smoke.py\nprint(1)"]})
        draft = self.manager.pending
        args = ["verify", draft.token, "scripts/smoke.py"]
        with self.assertRaises(ValueError):
            self.skills.command("/skill", args, "chat")
        result = self.skills.command("/skill", args, "code")
        self.assertIn("Python syntax · Passed", result)
        self.assertIn("Blocked", result)
        self.assertIs(self.manager.pending, draft)
        self.assertFalse(self.folder.exists())

    def test_round_trip(self):
        model = Model(("draft_skill", DRAFT), None, ("load_skill", {"name": "python-review"}), None, READ)
        output = io.StringIO()
        commands = iter(["$skill-creator Create a Python review skill", "/skill test", "apply",
                         "$python-review Review my diff", "/quit"])

        def answer(*args):
            cmd = next(commands)
            if cmd == "apply":
                self.assertFalse(self.folder.exists())
                token = re.search(r"/skill apply ([0-9a-f]{12})", output.getvalue())
                self.assertIsNotNone(token, output.getvalue()[-900:])
                return token.group()
            return cmd

        with (patch("builtins.input", side_effect=answer), contextlib.redirect_stdout(output),
              patch("inquiry_loop.cli.create_model", return_value=model)):
            self.assertEqual(cli.main(["--llm=mlx", "--interactive"]), 0)
        self.assertIn("PASS · activate", output.getvalue())
        self.assertIn("PASS · skip", output.getvalue())
        self.assertIn("draft_skill", model.schemas[0])
        self.assertNotIn("write_file", model.schemas[0])
        self.assertEqual(model.schemas[2:4], [{"load_skill"}] * 2)
        self.assertIn("Verify exception boundaries", model.prompts[-1])
        browser = Model(READ)
        web = Controller(db=None, workspace=self.root, backend="mlx", model=None,
                         model_path=None, base_url=None, max_steps=6)
        self.addCleanup(web.close)
        web.models = InteractiveModels(None, "mlx", browser)
        emit = Mock()
        web.dispatch("/code", emit)
        web.dispatch("$python-review Review this Python diff", emit)
        self.assertIn("Verify exception boundaries", browser.prompts[-1])
        exports = self.root / "portable skills"
        exports.mkdir()
        web.dispatch("/skill export python-review 'portable skills/python-review'", emit)
        change = web.state()["skill_change"]
        self.assertIn("references/check.md", change["preview"])
        web.dispatch("/skill apply " + change["token"], emit)
        self.assertIsNone(web.state()["skill_change"])
        skill = discover(extra_roots=[exports]).resolve("python-review")
        self.assertEqual(skill.path.read_text(), DEFINITION)
        self.assertEqual((skill.path.parent / "references/check.md").read_text(), "Verify exception boundaries.")
        self.assertFalse((skill.path.parent / ".inquiry-loop-managed").exists())

    def test_auto_creator_cannot_write_even_in_load_batch(self):
        class MixedBatch(Model):
            def respond(self, messages, **kwargs):
                calls, text = super().respond(messages, **kwargs)
                if len(self.prompts) == 1:
                    calls.insert(0, {"id": "other", "function": {"name": "write_file",
                                     "arguments": json.dumps({"path": "unexpected", "content": "oops"})}})
                return calls, text

        model = MixedBatch(("load_skill", {"name": "skill-creator"}), ("draft_skill", DRAFT))
        self.skills.command("/skill", ["auto"], "code")
        task, workflow = self.skills.prepare("Create a Python review skill", "code", agent.run_agent, Mock())
        workflow(task, model, workspace_root=self.root, verbose=False, max_steps=6)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertFalse(self.folder.exists())
        self.assertIn("draft_skill", model.schemas[1])
        self.assertNotIn("write_file", model.schemas[1])
        self.assertEqual(self.manager.pending.name, "python-review")

    def test_failed_activation_checks_never_dispatch_tools(self):
        self.manager.draft(**DRAFT)
        model = Model(None, ("write_file", {"path": "unexpected", "content": "oops"}))
        report = self.skills.command("/skill", ("test",), "code", model=model)
        self.assertEqual(report.count("FAIL"), 2)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertFalse(self.folder.exists())

    def test_import_update_and_archive(self):
        source = self.root / ".claude/skills/test"
        (source / "references").mkdir(parents=True)
        (source / "SKILL.md").write_text(DEFINITION)
        (source / "references/check.md").write_text("Original")
        self.skills.refresh()
        self.manager.command(["import", "@python-review"])
        self.apply()
        original = self.folder / "SKILL.md"
        (source / "SKILL.md").write_text(DEFINITION + "New")
        self.manager.command(["update", "python-review", str(source)])
        self.apply()
        self.assertTrue(original.read_text().endswith("New"))
        for action in ("disable", "enable", "remove"):
            self.manager.command([action, "python-review"])
            self.apply()
            self.assertEqual(original.exists(), action == "enable")
            self.assertEqual(self.manager.inventory(), [] if action == "remove" else [
                {"name": "python-review", "disabled": action == "disable"}])
        self.assertEqual((source / "SKILL.md").read_text(), DEFINITION + "New")
        self.assertTrue(list(self.folder.parent.glob(".removed-*/SKILL.md")))

    def test_rejects_unsafe_or_stale_changes(self):
        self.manager.draft(**DRAFT)
        with self.assertRaises(ValueError):
            self.manager.apply("wrong")
        self.apply()
        path = self.folder / "SKILL.md"
        for definition in ("invalid", DEFINITION + "[missing](references/missing.md)"):
            with self.assertRaises(ValueError):
                self.manager.draft(**{**DRAFT, "definition": definition})
            self.assertIsNone(self.manager.pending)
            self.assertEqual(path.read_text(), DEFINITION)
        self.manager.draft(**{**DRAFT, "definition": DEFINITION + "Changed"})
        path.write_text(DEFINITION + "Concurrent")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.apply()
        self.assertTrue(path.read_text().endswith("Concurrent"))
        (self.folder / "link").symlink_to(path)
        with self.assertRaises(ValueError):
            self.manager.command(["remove", "python-review"])
        with self.assertRaises(ValueError):
            self.manager.command(["import", "../outside"])
        with self.assertRaises(ValueError):
            self.skills.command("/skill", ["manage"], "chat")
