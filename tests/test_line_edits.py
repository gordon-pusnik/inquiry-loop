"""Offline coverage of the shared Code line editor."""
from contextlib import chdir
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent
from inquiry_loop.prompt_usage import compact_observations
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.tool_recovery import ToolRecovery
from inquiry_loop.web.workspace import run_development_agent, workspace_tools


def call(name, **args):
    return ModelResponse([{"id":name, "function":{"name":name, "arguments":json.dumps(args)}}], "")


class LineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "demo"
        self.path.write_bytes("First\r\n  second\r\nthird".encode())
        self.tools = workspace_tools(self.root, db=self.root / "sessions.db")
        self.read = self.tools["read_file"]
        self.edit = self.tools["edit_lines"]

    def test_receipts_cannot_be_written_but_can_be_repaired(self):
        receipt = "[Previous write completed (1024 bytes); original content omitted from prompt.]"
        target = self.root / "test_cli.py"
        with self.assertRaisesRegex(ValueError, "history placeholder"):
            self.tools["write_file"](target.name, receipt)
        self.assertFalse(target.exists())
        original = self.path.read_bytes()
        self.read("demo")
        for marker in (receipt, "[Completed line edit. Content omitted. Read file before editing.]",
                       "[Previous matched text omitted from prompt.]"):
            content = f"import unittest\r\n    {marker}\r\n"
            with self.assertRaisesRegex(ValueError, "history placeholder"):
                agent.write_file(self.path, content)
            with self.assertRaisesRegex(ValueError, "history placeholder"):
                self.edit("demo", content, 1, 2)
            self.assertEqual(self.path.read_bytes(), original)
        target.write_text(receipt)
        self.tools["write_file"](target.name, "import unittest", old_text=receipt)
        self.assertEqual(target.read_text(), "import unittest")

    def test_placeholder_rejection_reaches_model_before_corrected_write(self):
        model = Mock()
        model.respond.side_effect = [
            call("write_file", path="new.py", content="[Previous write completed (1136 bytes); original content omitted from prompt.]"),
            call("write_file", path="new.py", content="import unittest"),
            ModelResponse([], "Saved")]
        agent.run_agent("Create tests", model, tools=self.tools, verbose=False)
        self.assertIn("history placeholder", str(model.respond.call_args_list[1].args[0]))
        self.assertEqual((self.root / "new.py").read_text(), "import unittest")

    def test_qwen_full_replacement_requires_fresh_read(self):
        model = Mock(inspect_after_write=True)
        model.respond.side_effect = [
            call("write_file", path="new.py", content="first"),
            call("write_file", path="./new.py", content="blind replacement"),
            call("read_file", path="new.py"),
            call("write_file", path="new.py", content="reviewed"),
            ModelResponse([], "Saved")]
        context = agent.RunContext()
        agent.run_agent("Create tests", model, tools=self.tools, context=context, verbose=False)
        results = [json.loads(m["content"]) for m in context.messages if m["role"] == "tool"]
        self.assertIn("File already saved", results[1]["error"])
        self.assertEqual(results[2]["content"], "first")
        self.assertEqual((self.root / "new.py").read_text(), "reviewed")

    def test_numbered_pages_and_split_line(self):
        a = self.read("demo", numbered=True, limit=9)
        self.assertEqual(a["content"], "1: First\n2:   s")
        self.assertEqual(a["next_offset"], 9)
        with self.assertRaisesRegex(ValueError, "complete"):
            self.edit("demo", "replacement", 2)
        b = self.read("demo", numbered=True, offset=a["next_offset"])
        self.assertEqual(b["content"], "2: econd\n3: third")
        self.assertEqual(a["revision"], b["revision"])
        result = self.edit("demo", "✓ second\nthird\nfourth", 2, 3)
        self.assertEqual((result["lines_removed"], result["lines_added"]), (2, 3))
        self.assertEqual(self.path.read_bytes(), "First\r\n  ✓ second\r\n  third\r\n  fourth".encode())
        with self.assertRaises(ValueError):
            self.edit("demo", "other", 2)

    def test_multiline_replacement_requires_explicit_original_range(self):
        original = b"import json\nimport os\n\nclass TaskManager:\n    pass\n"
        self.path.write_bytes(original)
        self.read("demo")
        for newline in ("\n", "\r\n", "\r"):
            block = newline.join(["import json", "import os", "from datetime import datetime", ""])
            with self.assertRaisesRegex(ValueError, "end_line"):
                self.edit("demo", block, 1)
            self.assertEqual(self.path.read_bytes(), original)
        self.edit("demo", block, 1, 2)
        self.assertEqual(self.path.read_bytes(), original.replace(b"import os\n", b"import os\nfrom datetime import datetime\n"))
        self.read("demo")
        self.edit("demo", "import csv\n", 1)
        self.assertTrue(self.path.read_text().startswith("import csv\nimport os\n"))

    def test_markdown_row_cannot_overwrite_other_sections(self):
        path = self.root / "README.md"
        original = ("| Section | Status |\n| --- | --- |\n| IO & CLI | ✅ |\n"
                    "| Modules | ✅ |\n| Capstone | ❌ |\n")
        path.write_text(original)
        self.read(path.name)
        replacement = "| Capstone | ✅ |"
        for first, last in [(3, 4), (3, 3), (4, 5), (3, 5)]:
            with self.subTest(first=first, last=last), self.assertRaisesRegex(ValueError, "first cell"):
                self.edit(path.name, replacement, first, last)
            self.assertEqual(path.read_text(), original)
        page = self.read(path.name, numbered=True)
        self.assertIn("5: | Capstone | ❌ |", page["content"])
        self.edit(path.name, replacement + "\n", 5)
        self.assertEqual(path.read_text(), original.replace("❌", "✅"))

    def test_read_required_and_stale_same_size_rejected(self):
        with self.assertRaises(ValueError):
            self.edit("demo", "changed", 1)
        self.read("demo")
        original = self.path.read_bytes().replace(b"First", b"Other")
        self.path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.edit("demo", "changed", 1)
        self.assertEqual(self.path.read_bytes(), original)

    def test_insert_delete_append_and_empty(self):
        self.read("demo")
        self.edit("demo", "new", 2, operation="insert")
        self.assertEqual(self.path.read_bytes(), b"First\r\nnew\r\n  second\r\nthird")
        self.read("demo")
        self.edit("demo", "", 2, 3)
        self.read("demo")
        self.edit("demo", "last", operation="append")
        self.assertEqual(self.path.read_bytes(), b"First\r\nthird\r\nlast")
        self.read("demo")
        self.edit("demo", "", 1, 3)
        self.read("demo")
        self.edit("demo", "hello\n", operation="append")
        self.assertEqual(self.path.read_bytes(), b"hello\n")

    def test_recovery_blocks_completed_line_edit(self):
        guard = ToolRecovery(agent.TOOL_SCHEMAS)
        args = dict(path="demo", start_line=1, content="updated")
        guard.observe({"name": "edit_lines", "id": "original"}, args, {"bytes_written": 20})
        guard.guard_context_retry()
        guard.validate(call("read_file", path="demo", numbered=True), self.tools)
        with self.assertRaisesRegex(ValueError, "completed edit_lines"):
            guard.validate(call("edit_lines", **args, operation="replace", end_line=1), self.tools)

    def test_append_replay_after_reread(self):
        self.read("demo")
        self.edit("demo", "last", operation="append")
        self.read("demo")
        with self.assertRaisesRegex(ValueError, "already succeeded"):
            self.edit("demo", "last", operation="append")
        self.assertEqual(self.path.read_text().count("last"), 1)

    def test_bounds_and_unread_anchor(self):
        self.read("demo", limit=6)
        for args in (dict(start_line=True), dict(start_line=0), dict(start_line=1, end_line=4),
                     dict(start_line=2, end_line=1), dict(operation="append"),
                     dict(start_line=2, operation="insert"), dict(operation="bad")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.edit("demo", "new", **args)
        with self.assertRaisesRegex(ValueError, "identical"):
            self.edit("demo", "First", 1)
        self.assertEqual(self.path.read_bytes(), b"First\r\n  second\r\nthird")

    def test_workspace_restrictions(self):
        self.read("demo")
        for path in ("../demo", ".env", ".git/config", str(self.path), "sessions.db"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.edit(path, "oops", 1)
        (self.root / "alias").symlink_to(self.path)
        with self.assertRaises(ValueError):
            self.edit("alias", "oops", 1)
        os.link(self.path, self.root / "hard")
        self.read("demo")
        with self.assertRaises(ValueError):
            self.edit("demo", "oops", 1)

    def test_cli_web_and_development(self):
        for mode in ("cli", "web", "docker"):
            with self.subTest(mode=mode), patch("inquiry_loop.web.workspace.DevelopmentRunner") as runner:
                self.path.write_text("rows\n| Concurrency | ❌ |\n")
                model = Mock()
                model.respond.side_effect = [call("read_file", path="demo", numbered=True),
                    call("edit_lines", path="demo", start_line=2, content="| Concurrency | ✅ |"),
                    ModelResponse([], "Saved")]
                if mode == "docker":
                    runner.return_value.dirty = False
                    run_development_agent("Update", model, root=self.root, image="local", verbose=False)
                    self.assertTrue(runner.return_value.dirty)
                else:
                    with chdir(self.root):
                        agent.run_agent("Update", model, tools=self.tools if mode == "web" else None,
                                        workspace_root=self.root, verbose=False)
                self.assertEqual(self.path.read_text(), "rows\n| Concurrency | ✅ |\n")

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true")
    def test_large_edit_receipt(self):
        self.read("demo")
        args = dict(path="demo", start_line=1, content="x"*1500)
        result = self.edit(**args)
        messages = [{"role":"assistant", "tool_calls":call("edit_lines", **args).tool_calls},
                    {"role":"tool", "tool_call_id":"edit_lines", "content":json.dumps(result)}]
        compact = compact_observations(messages)
        self.assertNotIn(args["content"], str(compact))
        self.assertIn(args["content"], str(messages))
