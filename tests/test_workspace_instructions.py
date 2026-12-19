import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, cli
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.workspace_instructions import MAX_BYTES, read_workspace_instructions


class WorkspaceInstructionsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.rules = self.root / "AGENTS.md"
        self.model = Mock(model_id="fixture")
        self.model.respond.return_value = ModelResponse([], "Done.")

    def test_cli_reloads_root_rules_per_code_request_and_reports_status(self):
        self.rules.write_text("Use the first test command.")

        def edit_rules():
            self.rules.write_text("Use the updated test command.")
            return "Second Code request"

        commands = iter([lambda: "/status", lambda: "First Code request", edit_rules,
                         lambda: "/chat", lambda: "A Chat request", lambda: "/quit"])
        output = io.StringIO()
        with (contextlib.chdir(self.root), patch.object(cli, "create_model", return_value=self.model),
              patch("builtins.input", side_effect=lambda _: next(commands)()),
              contextlib.redirect_stdout(output)):
            self.assertEqual(cli.main(["--interactive", "--no-trace", "--no-dev-image"]), 0)
        self.assertIn("Workspace instructions: AGENTS.md ready for Code requests", output.getvalue())
        first, second, chat = [call.args[0] for call in self.model.respond.call_args_list]
        self.assertIn("Use the first test command.", first[0]["content"])
        self.assertIn("Use the updated test command.", second[0]["content"])
        self.assertNotIn("Use the first test command.", second[0]["content"])
        self.assertNotIn("AGENTS.md", str(chat))

    def test_oversized_rules_are_reported_and_task_still_runs(self):
        self.rules.write_bytes(b"A" * (MAX_BYTES + 1))
        warn = Mock()
        answer = agent.run_agent("Task", self.model, workspace_root=self.root, verbose=False,
                                 metrics=RequestMetrics(warn=warn))
        self.assertEqual(answer, "Done.")
        warn.assert_called_once_with("Root AGENTS.md exceeds the 16 KiB limit")
        self.assertNotIn("Workspace instructions from", self.model.respond.call_args.args[0][0]["content"])

    def test_only_regular_utf8_root_file_is_loaded(self):
        self.assertEqual(read_workspace_instructions(self.root), ("", "No root AGENTS.md"))
        outside = Path(self.enterContext(TemporaryDirectory())) / "private"
        outside.write_text("Private instructions")
        self.rules.symlink_to(outside)
        instructions, status = read_workspace_instructions(self.root)
        self.assertFalse(instructions)
        self.assertIn("without links", status)
        self.rules.unlink()
        self.rules.write_bytes(b"\xff")
        self.assertEqual(read_workspace_instructions(self.root), ("", "Root AGENTS.md must be UTF-8"))
