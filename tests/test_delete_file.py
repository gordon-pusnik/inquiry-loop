"""Deletion tests operate only on disposable workspace fixtures."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.web.workspace import run_development_agent, workspace_tools


def deletion(path):
    return ModelResponse([{"id": "remove", "function": {
        "name": "delete_file", "arguments": json.dumps({"path": path})}}], "")


class DeleteFileTests(unittest.TestCase):
    def setUp(self):
        parent = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = parent / "project"
        self.root.mkdir()
        self.enterContext(contextlib.chdir(self.root))
        self.db = self.root / "sessions.db"
        self.delete = workspace_tools(self.root, db=self.db)["delete_file"]

    def test_cli_deletes_one_literal_relative_path(self):
        self.assertIn("delete_file", [s["function"]["name"] for s in agent.TOOL_SCHEMAS])
        Path("tmp").mkdir()
        file = Path("tmp/old draft.txt")
        file.write_text("test")
        Path("tmp/other.txt").touch()
        model = Mock(model_id="fixture")
        model.respond.side_effect = [deletion(str(file)), ModelResponse([], "Done.")]
        with patch("inquiry_loop.cli.create_model", return_value=model), patch("builtins.print"):
            self.assertEqual(cli.main(["--db", str(self.db), "Delete tmp/old draft.txt"]), 0)
        self.assertFalse(file.exists())
        self.assertTrue(Path("tmp/other.txt").exists())
        result = json.loads(model.respond.call_args.args[0][-1]["content"])
        self.assertEqual(result, {"deleted": True, "path": str(self.root / file)})

    def test_cli_protects_custom_session_database(self):
        model = Mock(model_id="fixture")
        model.respond.side_effect = [deletion(self.db.name), ModelResponse([], "Blocked.")]
        with patch("inquiry_loop.cli.create_model", return_value=model), patch("builtins.print"):
            self.assertEqual(cli.main(["--db", str(self.db), "Delete sessions.db"]), 0)
        self.assertIn("session storage", model.respond.call_args.args[0][-1]["content"])
        self.assertTrue(self.db.exists())

    def test_both_interfaces_reject_escapes_links_and_reserved_paths(self):
        Path("sub").mkdir()
        Path("sub/keep").touch()
        Path("alias").symlink_to("sub")
        Path("link").symlink_to("sub/keep")
        Path("hard").hardlink_to("sub/keep")
        Path("../outside").touch()
        Path("external").symlink_to("..")
        protected = [".env", ".ENV.local", ".git/config", ".agent/state"]
        for file in protected:
            Path(file).parent.mkdir(exist_ok=True)
            Path(file).touch()
        for delete in (self.delete, agent.TOOLS["delete_file"]):
            for path in ["", ".", "sub", "../outside", str(self.root.parent / "outside"), "external/outside",
                         "link", "hard", "sub/keep", "missing", "sub/../link", *protected]:
                with self.subTest(path=path), self.assertRaises((OSError, ValueError)):
                    delete(path)
            with self.assertRaises(TypeError):
                delete(path="outside", root="..")
        self.assertTrue(Path("../outside").exists())
        self.assertTrue(Path("link").is_symlink())
        Path("sub/normal").touch()
        with self.assertRaises(OSError):
            self.delete("alias/normal")
        self.assertTrue(Path("sub/normal").exists())
        for file in ["sessions.db", "sessions.db-wal", "sessions.db.locks/lock"]:
            Path(file).parent.mkdir(exist_ok=True)
            Path(file).touch()
            with self.assertRaisesRegex(ValueError, "session storage"):
                self.delete(file)

    def test_development_copy_refreshes_after_delete(self):
        Path("obsolete.py").touch()
        model = Mock()
        model.respond.side_effect = [deletion("obsolete.py"), ModelResponse([], "Done.")]
        with patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory:
            factory.return_value.dirty = False
            run_development_agent("Remove obsolete.py", model, root=self.root, image="fixture", verbose=False)
            self.assertTrue(factory.return_value.dirty)
        self.assertFalse(Path("obsolete.py").exists())

    def test_restructure_in_both_interfaces(self):
        for tools in (agent.TOOLS, workspace_tools(self.root, db=self.db)):
            Path("old").mkdir()
            Path("old/file").write_bytes(b"\xff\x00")
            with self.assertRaises(OSError):
                tools["remove_dir"]("old")
            result = tools["move_file"](src="old/file", dst="new file")
            self.assertTrue(result["moved"])
            self.assertEqual(Path("new file").read_bytes(), b"\xff\x00")
            tools["remove_dir"]("old")
            self.assertFalse(Path("old").exists())
            tools["delete_file"]("new file")

    def test_move_preserves_existing_paths(self):
        tools = workspace_tools(self.root, db=self.db)
        Path("source").write_text("original")
        Path("occupied").write_text("keep")
        Path("alias").symlink_to("..")
        Path("dangling").symlink_to("missing")
        for dst in ("occupied", "dangling", "../escape", "alias/escape", ".env", "sessions.db",
                    "missing/file", None, "bad\0path", str(self.root / "absolute")):
            with self.subTest(dst=dst), self.assertRaises((OSError, ValueError)):
                tools["move_file"]("source", dst)
            self.assertEqual(Path("source").read_text(), "original")
        self.assertEqual(Path("occupied").read_text(), "keep")
        for src in ("alias", "dangling", ".", "sessions.db", ".git"):
            for name, args in (("remove_dir", ()), ("move_file", ("new",))):
                with self.assertRaises((OSError, ValueError)):
                    tools[name](src, *args)

    def test_development_move_and_remove(self):
        Path("old").mkdir()
        Path("old/file").touch()
        model = Mock()
        model.respond.side_effect = [
            ModelResponse([{"id": name, "function": {"name": name, "arguments": json.dumps(args)}}], "")
            for name, args in [("move_file", {"src": "old/file", "dst": "new"}),
                               ("remove_dir", {"path": "old"})]
        ] + [ModelResponse([], "Done.")]
        with patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory:
            factory.return_value.dirty = False
            run_development_agent("Move old/file to new and remove old", model,
                                  root=self.root, image="fixture", verbose=False)
            self.assertTrue(factory.return_value.dirty)
        self.assertTrue(Path("new").is_file())
        self.assertFalse(Path("old").exists())
