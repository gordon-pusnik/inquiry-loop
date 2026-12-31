"""Draft verification uses a new offline container for each selected source."""
import os
import unittest
from unittest.mock import patch

from inquiry_loop.skills.verification import verify


FIXTURES = {
    "py": ('print("ok")', 'assert False'),
    "rs": ('fn main() { println!("ok"); }', 'fn main() { assert!(false); }'),
    "c": ('#include <stdio.h>\nint main(void){puts("ok");}', 'int main(void){return 3;}'),
    "cpp": ('#include <iostream>\nint main(){std::cout<<"ok";}', 'int main(){return 3;}'),
    "go": ('package main\nfunc main(){println("ok")}', 'package main\nfunc main(){panic("failure")}'),
}


def package(ext, index=0):
    path = "scripts/check." + ext
    return {"SKILL.md": b"---\nname: check\ndescription: Verify\n---\nRun " + path.encode(),
            path: FIXTURES[ext][index].encode()}, path


class VerificationTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("INQUIRY_TEST_DEV_IMAGE"), "requires a local Docker development image")
    def test_live(self):
        for ext in FIXTURES:
            for i, outcome in enumerate(("Passed", "Failed")):
                with self.subTest(ext=ext, outcome=outcome):
                    report = verify(*package(ext, i), os.environ["INQUIRY_TEST_DEV_IMAGE"])
                    self.assertIn("Execute · " + outcome, report, report)

    @unittest.skipUnless(os.getenv("INQUIRY_TEST_DEV_IMAGE"), "requires a local Docker development image")
    def test_live_python_tests_and_package_isolation(self):
        from pathlib import Path
        root = Path(__file__).parent / "fixtures/skills/llm-deployment-advisor"
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        image = os.environ["INQUIRY_TEST_DEV_IMAGE"]
        path = "tests/test_probe.py"
        report = verify(files, path, image)
        self.assertIn("Ran 3 tests", report, report)
        self.assertIn("Result · Passed", report)
        files[path] = b"import unittest"
        self.assertIn("No tests executed", verify(files, path, image))
        files["scripts/check.py"] = (b"from pathlib import Path\nassert Path('SKILL.md').exists()\n"
                                     b"assert not Path('agent.py').exists()\nassert not Path('.env').exists()")
        self.assertIn("Result · Passed", verify(files, "scripts/check.py", image))

    def test_no_runner_and_malformed_python(self):
        files, path = package("py")
        report = verify(files, path, None)
        self.assertIn("Python syntax · Passed", report)
        self.assertIn("Blocked", report)
        self.assertNotIn("Execute · Passed", report)
        files[path] = b"def bad("
        self.assertIn("syntax · Failed", verify(files, path, None))
        for invalid in ("../check.py", "SKILL.md", "scripts/missing.py"):
            with self.assertRaises(ValueError):
                verify(files, invalid, None)

    @patch("inquiry_loop.skills.verification.DevelopmentRunner")
    def test_stages_and_cleanup(self, runner):
        from inquiry_loop.cancellation import RequestCancelled
        ok = dict(exit_code=0, stdout="", stderr="", timed_out=False, output_limit_exceeded=False)
        for stage, changes, reason in [
            (0, {"exit_code": 127}, "Toolchain unavailable"),
            (1, {"exit_code": 1}, "Compile · Failed"),
            (2, {"exit_code": 3}, "Execute · Failed"),
            (2, {"timed_out": True}, "Timeout"),
            (2, {"output_limit_exceeded": True}, "Output limit exceeded"),
        ]:
            with self.subTest(reason=reason):
                runner.reset_mock()
                instance = runner.return_value
                instance.run.side_effect = [ok] * stage + [{**ok, **changes}]
                report = verify(*package("rs"), "fixture")
                self.assertIn(reason, report)
                self.assertNotIn("Result · Passed", report)
                self.assertEqual(instance.run.call_count, stage + 1)
                instance.close.assert_called_once()
        runner.reset_mock()
        instance.run.side_effect = RequestCancelled
        with self.assertRaises(RequestCancelled):
            verify(*package("py"), "fixture")
        instance.close.assert_called_once()

    def test_readiness(self):
        from inquiry_loop.skills.verification import readiness
        with patch("inquiry_loop.development.shutil.which", return_value=None):
            self.assertIn("Docker CLI", readiness("fixture"))
        with patch("inquiry_loop.development.shutil.which", return_value="/usr/bin/docker"), \
             patch("inquiry_loop.development.DevelopmentRunner._command") as command:
            for error, expected in [("No such image", "Missing local Docker image"),
                                    ("Cannot connect", "Docker engine unavailable")]:
                command.return_value = dict(exit_code=1, stderr=error, timed_out=False)
                self.assertIn(expected, readiness("fixture"))
