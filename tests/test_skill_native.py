"""Native checks only use audited fixtures with temporary workspaces."""
import contextlib
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import cli
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.skills import native
from inquiry_loop.skills.manual import ManualSkills


@unittest.skipUnless(sys.platform in ("darwin", "linux"), "POSIX native checks")
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.skills = ManualSkills(self.root)
        self.manager = self.skills.manager
        self.path = "scripts/test file.py"
        self.draft("import os,sys\nprint(sys.argv[1:], os.getenv('FAKE_API_KEY'), os.getcwd())")

    def draft(self, script):
        self.manager.draft(definition=f"---\nname: demo\ndescription: test\n---\nRun {self.path}",
                           activate="demo", files=[self.path + "\n" + script])
        self.key = self.manager.pending.token

    def review(self):
        return native.prepare(self.manager, self.key, self.path, ["one word", "$(no-shell)"])

    def test_advisor_requires_explicit_selection_and_current_source(self):
        self.manager.command(["discard"])
        name = "llm-deployment-advisor"
        self.manager.build(dict(name=name, description="Advise", instructions="Run scripts/hardware_probe.py",
                                files=["scripts/hardware_probe.py\nprint(1)"], activate="advise"))
        self.manager.apply(self.manager.pending.token)
        self.skills.command("/skill", [name], "code")
        approve = Mock()
        _, pinned = self.skills.prepare("Advise", "code", Mock(), Mock(), approve_probe=approve)
        self.assertNotIn("host_probe", pinned.keywords)

        def change_source(review):
            (self.manager.root / name / review.path).write_text("print(2)")
            return True

        _, explicit = self.skills.prepare("$" + name + " Advise", "code", Mock(), Mock(),
                                          approve_probe=change_source)
        with patch.object(native, "_run") as run:
            self.assertEqual(explicit.keywords["host_probe"](lambda: None)["status"], "Unavailable")
            run.assert_not_called()
        approve.assert_not_called()

    def test_probe_only_shares_validated_fields(self):
        from tests.test_skill_validation import HOST
        import json
        data = dict(HOST, serial="secret", gpu=[{"model": "Apple", "private": "secret"}])
        result = native._measurements(json.dumps(data))
        self.assertEqual(result["status"], "Blocked")
        self.assertEqual(result["ram"], HOST["ram"])
        self.assertNotIn("secret", str(result))
        self.assertEqual(native._measurements("secret")["status"], "Failed")
        self.assertNotIn("secret", str(native._measurements("secret")))

    def test_environment_literal_args_and_cleanup(self):
        with patch.dict(os.environ, FAKE_API_KEY="private"):
            review = self.review()
            self.assertIn("import os,sys", review.text)
            self.assertIn("$(no-shell)", review.text)
            result = native.execute(self.manager, review)
        self.assertIn("['one word', '$(no-shell)'] None", result)
        self.assertIn(str(review.root), result)
        self.assertFalse(review.root.exists())
        self.assertFalse(self.manager.root.exists())

    def test_decline_and_stale(self):
        with patch("builtins.input", return_value=""), patch("inquiry_loop.skills.native._run") as run, \
                contextlib.redirect_stdout(None):
            self.assertIn("declined", cli._native_check(self.skills, [self.key, self.path], "code"))
            review = self.review()
            with self.assertRaisesRegex(ValueError, "changed"):
                native.execute(self.manager, replace(review, args=("different",)))
            self.manager.pending.after[self.path] = b"print('changed')"
            with self.assertRaisesRegex(ValueError, "changed"):
                native.execute(self.manager, review)
            with patch("time.monotonic", return_value=review.expires + 1), self.assertRaises(ValueError):
                native.execute(self.manager, review)
            run.assert_not_called()

    def test_installed_source_change(self):
        self.manager.apply(self.key)
        self.key = "@demo"
        review = self.review()
        (self.manager.root / "demo" / self.path).write_text("print(2)")
        with self.assertRaisesRegex(ValueError, "changed"):
            native.execute(self.manager, review)

    def test_limits_and_stop(self):
        self.draft("print('a' * 50000)")
        with self.assertRaisesRegex(RuntimeError, "output limit"):
            native.execute(self.manager, self.review())
        self.draft("import time; time.sleep(8)")
        review = self.review()
        with patch.object(native, "TIMEOUT", .15), self.assertRaisesRegex(RuntimeError, "timed out"):
            native.execute(self.manager, review)
        self.assertFalse(review.root.exists())
        with self.assertRaises(RequestCancelled):
            native.execute(self.manager, self.review(), Mock(side_effect=[None, None, RequestCancelled()]))

    @unittest.skipUnless(os.getenv("INQUIRY_TEST_NATIVE") == "1", "opt-in local compiler smoke tests")
    def test_native_compilers(self):
        from tests.test_skill_verification import FIXTURES
        for ext, (source, _) in FIXTURES.items():
            with self.subTest(ext=ext):
                self.path = "scripts/main." + ext
                self.draft(source)
                result = native.execute(self.manager, native.prepare(self.manager, self.key, self.path))
                self.assertIn("Native execution completed.", result, result)
