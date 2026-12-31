import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop.cancellation import Cancellation, RequestCancelled
from inquiry_loop.skills.manual import ManualSkills
from tests.test_skill_management import Model
from tests.test_skill_validation import HOST


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.skills = ManualSkills(self.root)
        self.manager = self.skills.manager
        self.path = "scripts/hardware_probe.py"
        self.fields = dict(name="advisor", description="Advise", instructions="Run " + self.path,
                           activate="advise", files=[self.path + "\nprint('original')"])
        self.manager.build(self.fields)
        self.manager.apply(self.manager.pending.token)
        self.manager.build(dict(self.manager.builder_fields("advisor"),
                                files=[self.path + "\nprint("]))
        self.token = self.manager.pending.token
        self.manager.command(["validate", self.token])
        self.fix = ("repair_helper", dict(path=self.path, old_text="print(", new_text="print(1)"))

    def repair(self, model, **options):
        return self.skills.command("/skill", ["repair", self.token], "code", model=model, **options)

    @patch("inquiry_loop.skills.verification.DevelopmentRunner")
    def test_failed_probe_repaired_and_retested(self, runner):
        runner.return_value.run.return_value = dict(stdout=json.dumps(HOST), stderr="", exit_code=0,
                                                    timed_out=False, output_limit_exceeded=False)
        model = Model(self.fix)
        result = self.repair(model, image="test")
        self.assertEqual(model.schemas, [{"repair_helper"}])
        self.assertIn("Invalid Python source", model.prompts[0])
        self.assertIn("+print(1)", result)
        self.assertIn("Output · Passed", result)
        self.assertIn("native · runtime · Untested", result)
        self.assertNotEqual(self.token, self.manager.pending.token)
        self.assertEqual((self.manager.root / "advisor" / self.path).read_text(), "print('original')")
        with self.assertRaises(ValueError):
            self.manager.apply(self.token)

    def test_unfixable_draft_preserved(self):
        bad = ("repair_helper", dict(path="../other.py", old_text="print(", new_text="print(1)"))
        model = Model(bad, bad, self.fix)
        draft = self.manager.pending
        result = self.repair(model)
        self.assertEqual(len(model.prompts), 2)
        self.assertIn("Unresolved failure", result)
        self.assertIn("Only a supplied helper", result)
        self.assertIs(self.manager.pending, draft)
        self.assertFalse((self.root / "other.py").exists())

    def test_interrupt_retains_revision(self):
        cancellation = Cancellation()
        class Interrupted(Model):
            def respond(self, *args, **kwargs):
                cancellation.cancel()
                return super().respond(*args, **kwargs)
        with self.assertRaises(RequestCancelled):
            self.repair(Interrupted(self.fix), cancellation=cancellation)
        self.assertEqual(self.manager.pending.token, self.token)

    @unittest.skipUnless(os.getenv("INQUIRY_TEST_DEV_IMAGE"), "requires local development image")
    def test_live_retest(self):
        # A deterministic, synthetic output fixture checks the contract, never actual host hardware.
        fix = ("repair_helper", dict(path=self.path, old_text="print(", new_text=f"print({json.dumps(HOST)!r})"))
        result = self.repair(Model(fix), image=os.environ["INQUIRY_TEST_DEV_IMAGE"])
        self.assertIn("Output · Passed", result)
