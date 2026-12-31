import copy
import json
import os
import shutil
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop.skills.manual import ManualSkills
from inquiry_loop.skills.validation import hardware_output
from inquiry_loop.skills import native
from tests.test_skill_management import Model


HOST = {"os": {"system": "Darwin", "machine": "arm64", "release": "27"},
        "cpu": {"cores": 10, "model": "Apple M1 Pro"},
        "ram": {"total_gb": 32, "available_gb": 12},
        "disk": {"free_gb": 0}, "gpu": [{"model": "Apple", "memory_type": "unified", "vram_gb": None}]}


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.skills = ManualSkills(self.root)
        self.manager = self.skills.manager
        self.path = "scripts/hardware_probe.py"
        self.fields = dict(name="advisor", description="Private description", instructions="Run " + self.path,
                           activate="private prompt", files=[self.path + "\nprint('private script')"])
        self.manager.build(self.fields)
        self.token = self.manager.pending.token

    def report(self):
        return json.loads(self.manager.command(["report", self.token]))

    def outcomes(self):
        return {(row["environment"], row["check"]): row["status"] for row in self.report()["checks"]}

    def test_contract(self):
        self.assertEqual(hardware_output(json.dumps(HOST))[0], "Passed")
        for invalid in ("garbage", "null", "{}", "[]", '{"ram":0}'):
            self.assertEqual(hardware_output(invalid)[0], "Failed")
        for key, value in [("total_gb", 0), ("total_gb", True), ("total_gb", float("inf")),
                           ("available_gb", -1), ("available_gb", 33)]:
            self.assertEqual(hardware_output(json.dumps(dict(HOST, ram={**HOST["ram"], key: value})))[0], "Failed")
        other = copy.deepcopy(HOST)
        other["gpu"][0]["vram_gb"] = 32
        self.assertEqual(hardware_output(json.dumps(other))[0], "Failed")
        self.assertEqual(hardware_output(json.dumps(dict(HOST, units="MiB")))[0], "Failed")
        self.assertEqual(hardware_output(json.dumps(dict(HOST, gpu=None)))[0], "Blocked")

    @patch("inquiry_loop.skills.verification.DevelopmentRunner")
    def test_zero_exit_does_not_certify_invalid_output(self, runner):
        for output in ("private junk", json.dumps(dict(HOST, ram={"total_gb": 0}))):
            runner.return_value.run.return_value = dict(stdout=output, stderr="private log", exit_code=0,
                                                        timed_out=False, output_limit_exceeded=False)
            result = self.manager.command(["validate", self.token], image="private image")
            self.assertIn("Output · Failed", result)
            outcomes = self.outcomes()
            self.assertEqual(outcomes["docker", "runtime"], "Passed")
            self.assertEqual(outcomes["docker", "output"], "Failed")
            self.assertEqual(outcomes["native", "runtime"], "Untested")
            self.assertNotIn("private", json.dumps(self.report()))
            self.assertNotIn(self.token, json.dumps(self.report()))

    def test_model_result_and_revision(self):
        self.skills.command("/skill", ["test"], "code", model=Model(("load_skill", {"name": "advisor"})))
        self.manager.command(["validate", self.token])
        self.assertEqual(self.outcomes()["model", "activate"], "Passed")
        self.assertEqual(self.outcomes()["model", "skip"], "Not applicable")
        self.assertEqual(self.outcomes()["docker", "compile"], "Blocked")
        digest = self.report()["package_sha256"]
        self.manager.command(["discard"])
        self.manager.build(dict(self.fields, description="new"))
        with self.assertRaises(ValueError):
            self.report()
        self.token = self.manager.pending.token
        self.assertNotEqual(self.report()["package_sha256"], digest)
        self.assertEqual(self.outcomes()["model", "activate"], "Untested")

    @unittest.skipUnless(os.getenv("INQUIRY_TEST_DEV_IMAGE"), "Docker integration")
    def test_live_advisor_package(self):
        self.manager.command(["discard"])
        shutil.copytree(Path(__file__).parent / "fixtures/skills/llm-deployment-advisor", self.root / "advisor")
        self.manager.command(["import", "advisor"])
        self.token = self.manager.pending.token
        self.manager.command(["validate", self.token], image=os.environ["INQUIRY_TEST_DEV_IMAGE"])
        checks = self.report()["checks"]
        tests = [r for r in checks if r.get("role") == "test" and r["environment"] == "docker"
                 and r["check"] == "runtime"]
        self.assertEqual([r["status"] for r in tests], ["Passed"] * 3, checks)
        self.assertTrue(all(r["status"] == "Untested" for r in checks if
                            r["environment"] == "native" and r["check"] == "runtime"))
        self.assertFalse(self.manager.root.exists())

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "Native review")
    def test_host_and_container_stay_separate(self):
        for output, status in [(json.dumps(HOST), "Passed"), ("bad json", "Failed")]:
            review = native.prepare(self.manager, self.token, self.path)
            with patch.object(native, "_run", return_value=(0, output)):
                native.execute(self.manager, review)
            self.manager.command(["validate", self.token])
            self.assertEqual(self.outcomes()["native", "output"], status)
            self.assertEqual(self.outcomes()["docker", "output"], "Untested")
            self.assertNotIn("Apple", json.dumps(self.report()))
