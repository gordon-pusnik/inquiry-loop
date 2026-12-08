from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, mock_open, patch

from inquiry_loop import agent


class ToolTests(unittest.TestCase):
    def test_shell_syntax_is_literal(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "marker"
            result = agent.run_shell(f"echo allowed; touch {marker}")
            self.assertFalse(marker.exists())
            self.assertIn("; touch", result["stdout"])
            result = agent.run_shell(f"echo $(touch {marker}) > {marker}")
            self.assertFalse(marker.exists())
            self.assertIn("$(touch", result["stdout"])

    def test_command_validation_and_quoted_arguments(self):
        for command in ("", "   ", "python --version", "echo '"):
            with self.subTest(command=command):
                self.assertIn("error", agent.run_shell(command))
        self.assertEqual(agent.run_shell('echo "hello world"')["stdout"], "hello world\n")

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_agent_can_run_git_through_shell_tool(self):
        model = Mock()
        model.respond.side_effect = [
            ([{"id": "git", "function": {"name": "run_shell", "arguments": '{"command":"git --version"}'}}], ""),
            ([], "Git is available."),
        ]
        answer = agent.run_agent("Check the Git version", model, verbose=False)
        self.assertEqual(answer, "Git is available.")
        observation = json.loads(model.respond.call_args.args[0][-1]["content"])
        self.assertEqual(observation["exit_code"], 0)
        self.assertTrue(observation["stdout"].startswith("git version "))
        self.assertFalse(observation["timed_out"])

    def test_read_preview_is_bounded(self):
        opened = mock_open(read_data="x" * 4001)
        with patch("builtins.open", opened):
            result = agent.read_file("large.txt")
        opened().read.assert_called_once_with(4001)
        self.assertEqual(result["content"], "x" * 4000)
        self.assertTrue(result["truncated"])

    def test_read_exact_limit_is_not_truncated(self):
        with patch("builtins.open", mock_open(read_data="x" * 4000)):
            self.assertFalse(agent.read_file("exact.txt")["truncated"])

    def test_verbose_write_shows_only_path_and_preserves_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.txt"
            content = "First line\nSecond line\n"
            arguments = json.dumps({"path": str(path), "content": content})
            model = Mock()
            model.respond.side_effect = [
                ([{"id": "write", "function": {"name": "write_file", "arguments": arguments}}], ""),
                ([], "Done."),
            ]
            output = io.StringIO()

            with redirect_stdout(output):
                answer = agent.run_agent("Write a file", model)

            self.assertEqual(answer, "Done.")
            expected_args = {"path": str(path)}
            self.assertEqual(output.getvalue(), f"[step 1] write_file({expected_args})\n")
            self.assertEqual(path.read_text(encoding="utf-8"), content)
            transcript = model.respond.call_args.args[0]
            self.assertEqual(transcript[-2]["tool_calls"][0]["function"]["arguments"], arguments)

    def test_utf8_byte_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unicode.txt"
            result = agent.write_file(str(path), "é🙂\n")
            self.assertEqual(result["bytes_written"], len(path.read_bytes()))
            self.assertEqual(path.read_text(), "é🙂\n")

    def test_write_file_replaces_unique_excerpt_and_preserves_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.txt"
            original = b"Heading\r\nOld\r\nText\r\nFooter\r\n"
            path.write_bytes(original)
            result = agent.write_file(str(path), "New\nLines", old_text="Old\nText")
            self.assertEqual(path.read_bytes(), b"Heading\r\nNew\r\nLines\r\nFooter\r\n")
            self.assertEqual(result["bytes_written"], len(path.read_bytes()))

    def test_write_file_rejects_missing_or_repeated_excerpt_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.txt"
            original = b"before before\n"
            path.write_bytes(original)
            for excerpt in ("", "missing", "before"):
                with self.subTest(excerpt=excerpt), self.assertRaises(ValueError):
                    agent.write_file(str(path), "after", old_text=excerpt)
                self.assertEqual(path.read_bytes(), original)

    @unittest.skipUnless(os.name == "posix", "uses /dev/zero")
    def test_infinite_output_is_stopped(self):
        result = agent.run_shell("cat /dev/zero")
        self.assertLessEqual(len(result["stdout"]), 4000)
        self.assertTrue(result["output_limit_exceeded"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_blocked_command_times_out(self):
        with tempfile.TemporaryDirectory() as directory:
            fifo = Path(directory) / "fifo"
            os.mkfifo(fifo)
            with patch.object(agent, "SHELL_TIMEOUT", 0.1):
                result = agent.run_shell(f"cat {fifo}")
            self.assertTrue(result["timed_out"])

    def test_stub_flow(self):
        result = agent.run_agent("List files", agent.StubModel(), verbose=False)
        self.assertTrue(result.startswith("Done."))


if __name__ == "__main__":
    unittest.main()
