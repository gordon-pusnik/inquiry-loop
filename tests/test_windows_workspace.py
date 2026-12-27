"""Exercise NTFS containment with disposable local folders, without symlink privileges."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from inquiry_loop.web.workspace import workspace_tools
from inquiry_loop.skills.loader import read_skill
from inquiry_loop.workspace_instructions import read_workspace_instructions


@unittest.skipUnless(os.name == "nt", "Windows handles and junctions")
class WindowsWorkspaceTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = base / "projet été"
        self.root.mkdir()
        self.outside = base / "outside"
        self.outside.mkdir()
        self.secret = self.outside / "private.txt"
        self.secret.write_bytes(b"do not touch")
        self.tools = workspace_tools(self.root, db=self.root / "session.db")

    def assert_blocked(self, path):
        for tool, args in (("read_file", ()), ("write_file", ("oops",)), ("delete_file", ()),
                           ("search_file", ("private",)), ("read_file_image", ())):
            with self.subTest(tool=tool, path=path), self.assertRaises((ValueError, OSError)):
                self.tools[tool](path, *args)

    def test_reserved_aliases_and_streams(self):
        for name in (".env", ".ENV.test", ".Git/config", ".agent/file", "session.db",
                     "Session.DB-WAL", "session.Db.LOCKS/first"):
            target = self.root / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(b"protected")
            self.assert_blocked(name.swapcase())
            self.assertEqual(target.read_bytes(), b"protected")
        for path in ("../outside/private.txt", str(self.secret), r"\outside\private.txt",
                     r"C:relative", r"\\server\share\file", r"\\?\C:\file", "name:stream",
                     "NUL.txt", "COM1", ".git. /config", ".env ", "file.", "x/../y"):
            self.assert_blocked(path)
        self.assertEqual(self.secret.read_bytes(), b"do not touch")

    def test_junction_and_hard_link(self):
        import _winapi
        _winapi.CreateJunction(str(self.outside), str(self.root / "external"))
        (self.root / "hard").hardlink_to(self.secret)
        self.assert_blocked("external/private.txt")
        self.assert_blocked("hard")
        for tool in ("list_tree", "list_dir"):
            with self.assertRaises((OSError, ValueError)):
                self.tools[tool]("external")
        for command in ("cat external/private.txt", "mkdir -p external/new", "head hard"):
            with self.assertRaises((OSError, ValueError)):
                self.tools["run_shell"](command)
        self.assertEqual(self.tools["list_tree"]()["entries"], [])
        self.assertFalse((self.outside / "new").exists())
        self.assertEqual(self.secret.read_bytes(), b"do not touch")

    def test_parent_swap_and_revision_conflict(self):
        import _winapi
        from inquiry_loop.windows_workspace import pin
        parent = self.root / "folder"
        parent.mkdir()
        file = parent / "private.txt"
        file.write_bytes(b"old")
        self.tools["read_file"]("folder/private.txt")
        with pin(parent), self.assertRaises(OSError):
            parent.rename(self.root / "moved")
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.tools["write_file"]("folder/private.txt", "oops")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.tools["delete_file"]("folder/private.txt")
        self.assertEqual(file.read_bytes(), b"changed")
        parent.rename(self.root / "moved")
        _winapi.CreateJunction(str(self.outside), str(parent))
        with self.assertRaises((OSError, ValueError)):
            self.tools["edit_lines"]("folder/private.txt", "oops", 1)
        self.assert_blocked("folder/private.txt")
        self.assertEqual(self.secret.read_bytes(), b"do not touch")

    def test_unicode_crlf_and_git(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.tools["run_shell"]('mkdir -p "sous dossier"')
        path = "sous dossier/élève.txt"
        self.tools["write_file"](path, "été\r\nsuite\r\n")
        subprocess.run(["git", "add", "--", path], cwd=self.root, check=True)
        self.assertEqual(self.tools["read_file"](path)["content"], "été\nsuite\n")
        self.tools["edit_lines"](path, "hiver", 1)
        self.assertEqual((self.root / path).read_bytes(), b"hiver\r\nsuite\r\n")
        self.assertIn("+hiver", self.tools["run_shell"](f'git diff -- "{path}"')["stdout"])
        self.assertIn(path, self.tools["list_tree"]()["entries"])
        self.tools["delete_file"](path)
        self.assertFalse((self.root / path).exists())

    def test_git_does_not_return_protected_files_or_hard_links(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

        git("init", "-q")
        file = self.root / "demo.txt"
        file.write_text("original")
        (self.root / ".ENV").write_text("secret")
        git("add", "--", "demo.txt", ".ENV")
        git("-c", "user.name=Test", "-c", "user.email=test@example.test",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Baseline")
        run = self.tools["run_shell"]
        for command in ("git status --short", "git log -1 --oneline", "git show HEAD", "git diff"):
            result = run(command)
            self.assertEqual(result["exit_code"], 0, result)
            self.assertNotIn("secret", result["stdout"])
        file.write_text("updated")
        self.assertIn("+updated", run("git diff")["stdout"])
        file.unlink()
        file.hardlink_to(self.secret)
        for command in ("git diff", "git diff -- demo.txt", "git diff -- .ENV", "git diff ../outside"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                run(command)

    def test_junction_root_and_skill_export_rejected(self):
        import _winapi
        from inquiry_loop.skills.manual import ManualSkills
        from inquiry_loop.web.app import create_app
        link = self.root / "link"
        _winapi.CreateJunction(str(self.outside), str(link))
        with self.assertRaises((ValueError, OSError)):
            create_app(workspace=link, backend="stub", db=None)
        skills = ManualSkills(self.root)
        with self.assertRaises((ValueError, OSError)):
            skills.manager.command(["export", "code-review", "link/new"])
        self.assertFalse((self.outside / "new").exists())

    def test_instruction_and_skill_links(self):
        import _winapi
        (self.root / "AGENTS.md").hardlink_to(self.secret)
        self.assertEqual(read_workspace_instructions(self.root)[0], "")
        _winapi.CreateJunction(str(self.outside), str(self.root / ".skills"))
        with self.assertRaises((OSError, ValueError)):
            read_skill(self.root / ".skills")
