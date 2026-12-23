import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop.skills import discover
from inquiry_loop.skills.loader import MAX_BYTES


class SkillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.project = self.root / ".skills"

    def scan(self, *extra):
        with patch("inquiry_loop.skills.BUNDLED", self.root / "bundled"):
            return discover(self.root, home=self.root, extra_roots=extra)

    def fixture(self, folder, fields="", name="review"):
        folder.mkdir(parents=True)
        path = folder / "SKILL.md"
        path.write_text(f"---\nname: {name}\ndescription: Review changes\n{fields}---\nRead the diff.\n")
        return path

    def test_portable_sources_and_read_only_discovery(self):
        self.fixture(self.project / "one", "modes: [code]\n", "native")
        codex = self.root / ".agents/skills/review"
        self.fixture(codex, "metadata:\n  short-description: Review\n")
        (codex / "agents").mkdir()
        (codex / "agents/openai.yaml").write_text("policy:\n  allow_implicit_invocation: false\n")
        self.fixture(self.root / ".claude/skills/check",
                     "allowed-tools: Read\nhooks: {}\ndisable-model-invocation: true\n", "check")
        self.fixture(self.root / ".inquiry-loop/skills/personal", name="personal")
        external = self.root / ".codex/skills"
        self.fixture(external / "other", "custom: [one, two]\n", "other")

        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.root.rglob("*")}

        before = snapshot()
        registry = self.scan(external, external)
        self.assertEqual(before, snapshot())
        self.assertEqual([s.name for s in registry.skills],
                         ["personal", "native", "review", "check", "other"])
        self.assertEqual(registry.resolve("native").load(), "Read the diff.")
        self.assertEqual(registry.resolve("other").metadata["custom"], ["one", "two"])
        self.assertIn("policy", registry.resolve("review").warnings[0])
        self.assertEqual(len(registry.resolve("check").warnings), 3)
        self.assertEqual(len(registry.diagnostics), 5)

    def test_ambiguity_and_changed_file(self):
        path = self.fixture(self.project / "one")
        self.fixture(self.root / ".agents/skills/one")
        registry = self.scan()
        with self.assertRaisesRegex(LookupError, "Ambiguous"):
            registry.resolve("review")
        skill = registry.resolve("review", source=self.project)
        path.write_text(path.read_text() + "Changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            skill.load()
        with self.assertRaises(LookupError):
            self.scan().resolve("absent")

    def test_same_source_duplicates_require_path(self):
        path = self.fixture(self.project / "one")
        self.fixture(self.project / "two")
        registry = self.scan()
        with self.assertRaises(LookupError):
            registry.resolve("review", source=self.project)
        self.assertEqual(registry.resolve("review", path=path).path, path)

    def test_invalid_neighbors(self):
        self.fixture(self.project / "valid")
        bad = [b"---\nname: missing\n---\nBody", b"\xff", b"x" * (MAX_BYTES + 1),
               b"no header", b"---\nname: test", b"---\nname: ok\ndescription: ok\n---\n"]
        fields = ["broken: [", "name: duplicate", "modes: [invalid]",
                  "custom: !!python/object:os.system {}", "a: &a 1\nb: *a"]
        for i, data in enumerate(bad):
            self.fixture(self.project / str(i)).write_bytes(data)
        for i, field in enumerate(fields):
            self.fixture(self.project / f"field{i}", field + "\n")
        registry = self.scan()
        self.assertEqual(len(registry.skills), 1)
        self.assertEqual(len(registry.diagnostics), len(bad) + len(fields))

    def test_links_and_non_regular_files(self):
        outside = self.fixture(self.root / "outside/real")
        self.project.mkdir()
        (self.project / "linked").symlink_to(outside.parent)
        (self.root / ".agents").symlink_to(self.root / "outside")
        for kind in ("symlink", "hardlink", "fifo"):
            path = self.project / kind / "SKILL.md"
            path.parent.mkdir()
            if kind == "symlink":
                path.symlink_to(outside)
            elif kind == "hardlink":
                os.link(outside, path)
            else:
                os.mkfifo(path)
        registry = self.scan()
        self.assertFalse(registry.skills)
        self.assertEqual(len(registry.diagnostics), 5)
