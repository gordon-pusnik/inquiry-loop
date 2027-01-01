"""Code-mode recovery with scripted completions and real, temporary workspace edits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent
from inquiry_loop.cancellation import Cancellation, RequestCancelled
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import InvalidToolCallError, ModelResponse, ModelTokenLimitError, RunContext, RunStatus
from inquiry_loop.tool_recovery import ToolRecovery
from inquiry_loop.token_budget import TokenBudget
from inquiry_loop.web.workspace import workspace_tools


def interrupted(text=None):
    return ModelTokenLimitError("Truncated", cause="output", has_tools=True, text=text)


def call(identifier, name, **args):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def operation(*calls):
    return ModelResponse(list(calls), "", finish_reason="tool_calls")


class ToolRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.context = RunContext(budget=TokenBudget(), emit=lambda name, data: self.events.append((name, data)))
        self.metrics = RequestMetrics()
        self.model = Mock()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "draft.txt"
        self.path.write_bytes(b"Header\r\nOld\r\nFooter\r\n")
        self.tools = workspace_tools(self.root)
        self.write = self.tools["write_file"] = Mock(wraps=self.tools["write_file"])
        self.edit = call("edit", "write_file", path="draft.txt", old_text="Old", content="New")
        self.done = ModelResponse([], "Done.")

    def execute(self, *answers, steps=8):
        self.model.respond.side_effect = answers
        return agent.run_agent("Edit draft", self.model, tools=self.tools, context=self.context,
                               max_steps=steps, metrics=self.metrics, verbose=False)

    def test_rust_warning_noop_compiles_before_next_model_turn(self):
        path = "rust/05_structs_enums/01_structs_enums.rs"
        source = "fn main() { let x = 1; }"
        (self.root / path).parent.mkdir(parents=True)
        (self.root / path).write_text(source)
        runner = self.tools["run_workspace"] = Mock(side_effect=[
            {"exit_code": 0, "stderr": "warning: unused variable x"},
            {"exit_code": 0, "stderr": ""}])
        self.model.respond.side_effect = [
            operation(call("read", "read_file", path=path)),
            operation(call("same", "write_file", path=path, content=source)),
            operation(call("edit", "edit_lines", path=path, start_line=1, content="fn main() {}")),
            operation(call("verify", "run_workspace", program="rustc", args=[path])),
            self.done]
        agent.run_agent("05_structs_enums is also generating warnings, please fix", self.model,
                        tools=self.tools, context=self.context, verbose=False)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(runner.call_args_list[0].kwargs, {
            "program": "rustc", "args": ["--emit=metadata", "--out-dir", "/tmp", "./" + path]})
        prompt = self.model.respond.call_args_list[2].args[0]
        self.assertIn("warning: unused variable x", prompt[-1]["content"])
        self.assertIn("edit_lines", prompt[0]["content"])
        self.assertEqual((self.root / path).read_text(), "fn main() {}")
        self.assertEqual(sum(bool(d.get("automatic")) for k, d in self.events if k == "tool_started"), 1)

    def rust_warning_run(self, *attempts):
        self.source = "fn main() { let x = 1; }"
        self.rust = self.root / "demo.rs"
        self.rust.write_text(self.source)
        self.tools["run_workspace"] = Mock(return_value={"exit_code": 0, "stderr": "warning: unused variable x"})
        self.model.respond.side_effect = [
            operation(call("read", "read_file", path="demo.rs")),
            operation(call("same", "write_file", path="demo.rs", content=self.source)),
            *attempts]
        return agent.run_agent("Fix warnings", self.model, tools=self.tools,
                               context=self.context, verbose=False)

    def test_revised_full_write_after_diagnostic_requires_original(self):
        fixed = "fn main() { let _x = 1; }"
        self.rust_warning_run(operation(call("fix", "write_file", path="demo.rs", content=fixed)), self.done)
        self.assertEqual(self.rust.read_text(), fixed)
        self.assertEqual(self.write.call_args.kwargs["old_text"], self.source)

    def test_targeted_write_after_diagnostic_with_line_editor_enabled(self):
        self.rust_warning_run(operation(call("fix", "write_file", path="demo.rs",
                                             old_text="let x", content="let _x")), self.done)
        self.assertIn("let _x", self.rust.read_text())

    def test_unchanged_rust_retries_finish_without_final_gateway_request(self):
        result = self.rust_warning_run(*(operation(call(str(i), "write_file", path="demo.rs",
                                                      content="fn main() { let x = 1; }")) for i in range(3)))
        self.assertEqual(self.model.respond.call_count, 5)
        self.write.assert_called_once()
        self.assertEqual(self.context.status, RunStatus.TOOL_ERROR_LIMIT)
        self.assertIn("warning: unused variable x", result)
        self.assertEqual(self.rust.read_text(), self.source)

    def test_program_success_cannot_hide_unused_rust_fields(self):
        warning = "warning: fields `active` and `sign_in_count` are never read"
        self.tools["run_workspace"] = Mock(side_effect=[
            {"exit_code": 0, "stderr": warning}, {"exit_code": 0, "stderr": "", "stdout": "OK"}])
        self.model.respond.side_effect = [
            operation(call("compile", "run_workspace", program="rustc", args=["demo.rs"])),
            operation(call("run", "run_workspace", program="./demo", args=[])),
            ModelResponse([], "The code now compiles with zero warnings.")]
        result = agent.run_agent("05_structs_enums is also generating warnings, please fix",
                                 self.model, tools=self.tools, context=self.context, verbose=False)
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertIn(warning, result)
        self.assertNotIn("zero warnings", result)
        self.assertIn("Derived Debug", self.model.respond.call_args.args[0][0]["content"])

    def test_only_clean_same_source_recompile_clears_warning(self):
        from inquiry_loop.tool_recovery import RustWarningChecks
        checks = RustWarningChecks("Please fix compiler warnings")
        clean = {"exit_code": 0, "stderr": ""}
        args = {"program": "rustc", "args": ["src/demo.rs"]}
        checks.observe(args, dict(clean, stderr="warning: dead code"))
        checks.observe(dict(args, args=["other.rs"]), clean)
        self.assertIn("dead code", checks.report())
        checks.observe(dict(args, args=["-Awarnings", "src/demo.rs"]), clean)
        self.assertTrue(checks.pending)
        checks.observe(dict(args, cwd="src", args=["./demo.rs"]), clean)
        self.assertFalse(checks.pending)
        checks.saved("./src/demo.rs")
        self.assertIn("Source changed", checks.report())
        checks.observe(args, dict(clean, output_limit_exceeded=True))
        self.assertTrue(checks.pending)
        checks.observe(args, clean)
        self.assertFalse(checks.pending)

    def test_no_argument_executable_recovery_matches_explicit_empty_args(self):
        from inquiry_loop.development import DEVELOPMENT_SCHEMA

        guard = ToolRecovery([DEVELOPMENT_SCHEMA])
        args = {"program": "./validation_tests"}
        tool = {"run_workspace": Mock()}
        self.assertIsNone(guard.validate(operation(call("one", "run_workspace", **args)), tool))
        guard.observe({"id": "one", "name": "run_workspace"}, args, {"exit_code": 0})
        guard.check_outcome()
        with self.assertRaisesRegex(ValueError, "repeating a completed"):
            guard.validate(operation(call("two", "run_workspace", **args, args=[])), tool)

    def test_rust_diagnostic_scope(self):
        from inquiry_loop.tool_recovery import UnchangedWriteRecovery
        guard = UnchangedWriteRecovery("src/demo.rs", {"run_workspace": Mock()})
        for request in ("Explain warnings", "Fix warnings without compiling", "Fix formatting"):
            self.assertIsNone(guard.rust_diagnostic(request, self.root))
        (self.root / "Cargo.toml").touch()
        self.assertIsNone(guard.rust_diagnostic("Fix warnings", self.root))

    def test_unchanged_rust_write_inspect_edit_and_recompile(self):
        from inquiry_loop.development import DEVELOPMENT_SCHEMA
        source = self.root / "demo.rs"
        original = "fn main() { let x = 1; }\n"
        source.write_text(original)
        schemas = self.model.tool_schemas = [*agent.TOOL_SCHEMAS, DEVELOPMENT_SCHEMA]
        runner = self.tools["run_workspace"] = Mock(side_effect=[
            {"exit_code": 0, "stderr": "warning: unused variable x"},
            {"exit_code": 0, "stderr": ""}])
        def compile_step(i):
            return operation(call(i, "run_workspace", program="rustc", args=["--emit=metadata", "demo.rs"]))
        self.execute(operation(call("read", "read_file", path="demo.rs")),
                     operation(call("same", "write_file", path="demo.rs", content=original)),
                     compile_step("check"),
                     operation(call("number", "read_file", path="demo.rs", numbered=True)),
                     operation(call("fix", "edit_lines", path="demo.rs", start_line=1, content="fn main() {}")),
                     compile_step("verify"), self.done)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual(source.read_text().strip(), "fn main() {}")
        self.assertEqual(runner.call_count, 2)
        self.assertIs(self.model.tool_schemas, schemas)
        hint = self.model.respond.call_args_list[2].args[0][0]["content"]
        self.assertNotIn("edit_lines", hint.split("proposed identical content")[-1])
        self.assertIn("edit_lines", self.model.respond.call_args_list[3].args[0][0]["content"])
        for word in ("rustc", "stderr", "run_workspace"):
            self.assertIn(word, hint)

    def test_unchanged_gateway_rejection_without_retry_reports_next_step(self):
        self.context.budget = TokenBudget(retries=0)
        same = call("same", "write_file", path="draft.txt", content="Header\r\nOld\r\nFooter\r\n")
        result = self.execute(operation(same), InvalidToolCallError("undeclared tool"))
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertIn("draft.txt", result)
        self.assertIn("engine rejected", result)
        self.write.assert_called_once()

    def test_unchanged_batch_blocks_repeats_and_reports_file(self):
        same = lambda i: call(i, "write_file", path="draft.txt", content="Header\r\nOld\r\nFooter\r\n")
        result = self.execute(operation(same("a"), same("b")), operation(same("c")), operation(self.edit))
        self.write.assert_called_once()
        self.assertIs(self.model.respond.call_args.kwargs["allow_tools"], False)
        self.assertEqual(self.context.status, RunStatus.TOOL_ERROR_LIMIT)
        for word in ("draft.txt", "write_file", "identical", "edit_lines"):
            self.assertIn(word, result)

    def test_recovery_filters_both_schema_formats_without_mutating_model(self):
        from inquiry_loop.tool_recovery import restricted_model
        for attr, schemas in (("tools", [s["function"] for s in agent.TOOL_SCHEMAS]),
                              ("tool_schemas", agent.TOOL_SCHEMAS)):
            setattr(self.model, attr, schemas)
            limited = restricted_model(self.model, {"read_file"})
            self.assertEqual(len(getattr(limited, attr)), 1)
            self.assertIs(getattr(self.model, attr), schemas)

    def test_capstone_malformed_then_empty_output_limit_after_write(self):
        self.model.retry_tool_without_thinking = True
        self.model.max_tokens = 2048
        read = operation(call("inspect", "read_file", path="draft.txt", numbered=True))
        limit = ModelTokenLimitError("length", cause="output", completion_tokens=2048)
        edit = operation(call("small", "edit_lines", path="draft.txt", start_line=3, content="End"))
        self.execute(InvalidToolCallError("bad"), operation(self.edit), limit, read, edit, self.done, steps=6)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual(self.metrics.recoveries, 2)
        self.assertEqual((self.context.malformed_calls, self.context.token_retries_used), (1, 1))
        retry = self.model.respond.call_args_list[3]
        self.assertEqual(retry.kwargs["output_limit"], 2048)
        self.assertIn("small sections", retry.args[0][0]["content"])
        self.assertNotIn("output_limit", self.model.respond.call_args_list[4].kwargs)
        self.write.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"Header\r\nNew\r\nEnd\r\n")

    def test_incomplete_reports_only_successful_writes_once(self):
        limit = ModelTokenLimitError("length", cause="output")
        result = self.execute(operation(self.edit), limit, limit)
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertIn("Successful writes", result)
        self.assertEqual(result.count("draft.txt"), 1)
        self.write.assert_called_once()

    def test_higher_allowances_apply_to_distinct_steps(self):
        self.context.budget = TokenBudget(retries=2, malformed_retries=2)
        def read(i):
            return operation(call(str(i), "read_file", path="draft.txt", offset=i))
        self.execute(InvalidToolCallError("first"), read(1), interrupted(), read(2),
                     InvalidToolCallError("third"), read(3), interrupted(), read(4), self.done, steps=9)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual(self.metrics.recoveries, 4)
        self.assertEqual(self.model.respond.call_count, 9)

    def test_malformed_retry_cannot_chain_into_answer_recovery(self):
        self.execute(InvalidToolCallError("bad"), ModelTokenLimitError("empty", cause="output"))
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertEqual(self.model.respond.call_count, 2)
        self.assertEqual(self.context.token_retries_used, 0)

    def test_higher_allowance_does_not_chain_retries(self):
        self.context.budget = TokenBudget(retries=3, malformed_retries=3)
        self.execute(interrupted(), interrupted())
        self.assertEqual(self.model.respond.call_count, 2)
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)

    def test_malformed_retries_can_be_disabled_independently(self):
        self.context.budget = TokenBudget(malformed_retries=0)
        with self.assertRaises(InvalidToolCallError):
            self.execute(InvalidToolCallError("bad"))
        self.assertEqual(self.context.recovery_calls, 0)

    def test_invalid_tool_call_after_python_run(self):
        runner = self.tools["run_workspace"] = Mock(return_value={"exit_code":0, "stderr":"SyntaxWarning"})
        run = call("run", "run_workspace", program="python3", args=["core.py"])
        self.execute(operation(run), InvalidToolCallError("rejected"), operation(self.edit), self.done, steps=4)
        runner.assert_called_once()
        self.write.assert_called_once()
        self.assertEqual(self.metrics.recoveries, 1)
        retry = self.model.respond.call_args_list[2].args[0]
        self.assertIn("valid JSON", retry[0]["content"])
        self.assertIn("SyntaxWarning", retry[-1]["content"])

    def test_repeated_invalid_call_stops_after_one_retry(self):
        with self.assertRaises(InvalidToolCallError):
            self.execute(InvalidToolCallError("first"), InvalidToolCallError("second"))
        self.assertEqual(self.model.respond.call_count, 2)
        self.write.assert_not_called()

    def test_mixed_response_discards_text_then_saves_one_targeted_edit(self):
        answer = self.execute(interrupted("secret fragment"), operation(self.edit), self.done, steps=3)
        self.assertEqual(answer, "Done.")
        self.write.assert_called_once_with(path="draft.txt", old_text="Old", content="New")
        self.assertEqual(self.path.read_bytes(), b"Header\r\nNew\r\nFooter\r\n")
        first, retry, final = self.model.respond.call_args_list
        self.assertIn("one smaller operation", retry.args[0][0]["content"])
        self.assertNotIn("one smaller operation", first.args[0][0]["content"])
        self.assertNotIn("one smaller operation", final.args[0][0]["content"])
        self.assertNotIn("secret fragment", str([self.events, self.context.messages, self.model.respond.call_args_list]))
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual((self.metrics.calls, self.metrics.recoveries), (3, 1))
        self.assertEqual([k for k, _ in self.events].count("tool_recovery"), 1)
        self.assertEqual([k for k, _ in self.events].count("tool_started"), 1)

    def test_truncated_code_block_retries_with_a_small_tool_operation(self):
        long_answer = ModelTokenLimitError("Truncated", cause="output",
                                            text="Here is the code:\n```rust\nfn main() {")
        check = call("check", "run_workspace", program="rustc", args=["draft.rs"])
        workspace = self.tools["run_workspace"] = Mock(return_value={"exit_code": 0})
        answer = self.execute(long_answer, operation(check), self.done, steps=3)
        self.assertEqual(answer, "Done.")
        workspace.assert_called_once()
        retry = self.model.respond.call_args_list[1].args[0]
        self.assertIn("request one small tool operation", retry[0]["content"].lower())
        self.assertNotIn("Here is the code", str(retry))
        self.assertEqual([kind for kind, _ in self.events].count("tool_recovery"), 1)

    def test_second_truncated_code_block_is_incomplete(self):
        long_answer = ModelTokenLimitError("Truncated", cause="output",
                                            text="Here is the code:\n```rust\nfn main() {")
        answer = self.execute(long_answer, long_answer)
        self.assertIn("last verified step", answer)
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertEqual(self.model.respond.call_count, 2)
        self.write.assert_not_called()

    def test_second_truncation_stops_without_changes(self):
        answer = self.execute(interrupted(), interrupted(), operation(self.edit))
        self.assertEqual(self.context.status, RunStatus.INCOMPLETE)
        self.assertIn("discarded", answer)
        self.assertEqual(self.model.respond.call_count, 2)
        self.write.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"Header\r\nOld\r\nFooter\r\n")
        self.assertFalse(self.context.messages)

    def test_recovery_does_not_repeat_completed_deletion(self):
        delete = self.tools["delete_file"] = Mock(wraps=self.tools["delete_file"])
        with self.assertRaisesRegex(ValueError, "repeating a completed delete_file"):
            self.execute(operation(call("first", "delete_file", path="draft.txt")), interrupted(),
                         operation(call("retry", "delete_file", path="./draft.txt")))
        delete.assert_called_once_with(path="draft.txt")
        self.assertFalse(self.path.exists())

    def test_completed_command_not_reexecuted_and_result_retained(self):
        shell = self.tools["run_shell"] = Mock(return_value={"stdout": "ready", "exit_code": 0})
        self.execute(operation(call("cmd", "run_shell", command="echo ready")), interrupted(),
                     operation(self.edit), self.done)
        shell.assert_called_once()
        self.write.assert_called_once()
        retry = self.model.respond.call_args_list[2].args[0]
        self.assertEqual(retry[-1]["tool_call_id"], "cmd")
        self.assertEqual(json.loads(retry[-1]["content"])["stdout"], "ready")

    def test_renamed_command_replay_is_blocked_even_after_an_intermediate_read(self):
        shell = self.tools["run_shell"] = Mock(return_value={"exit_code": 0})
        with self.assertRaisesRegex(ValueError, "repeating a completed run_shell"):
            self.execute(operation(call("one", "run_shell", command="mkdir folder")), interrupted(),
                         operation(call("read", "list_dir")), operation(call("two", "run_shell",
                                                                              command='mkdir   "folder"')))
        shell.assert_called_once()

    def test_workspace_failure_after_recovery_allows_fix_and_retest(self):
        error = "ModuleNotFoundError: No module named 'models'"
        runner = self.tools["run_workspace"] = Mock(side_effect=[
            {"exit_code": 1, "stderr": error, "timed_out": False, "output_limit_exceeded": False},
            {"exit_code": 0, "stderr": ""},
        ])
        args = dict(program="python3", args=["-c", "import python.capstone.manager"])
        self.execute(InvalidToolCallError("bad"), operation(call("ls", "list_dir")),
                     operation(call("test", "run_workspace", **args)), operation(self.edit),
                     operation(call("retest", "run_workspace", **args)), self.done)
        prompt = self.model.respond.call_args_list[3].args[0]
        result = next(m for m in prompt if m.get("tool_call_id") == "test")
        self.assertEqual(json.loads(result["content"])["stderr"], error)
        self.write.assert_called_once()
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)

    def test_failed_workspace_check_cannot_replay_without_change(self):
        runner = self.tools["run_workspace"] = Mock(return_value={"exit_code": 1})
        self.execute(operation(call("first", "run_workspace", program="make", args=[])),
                     interrupted(), operation(call("second", "run_workspace", program="make", args=[])),
                     operation(self.edit), self.done)
        runner.assert_called_once()
        self.write.assert_called_once()
        result = next(m for m in self.context.messages if m.get("tool_call_id") == "second")
        self.assertIn("save a fix", json.loads(result["content"])["error"])
        self.assertEqual(self.context.status, RunStatus.COMPLETED)

    def test_blocked_failed_checks_count_toward_tool_error_limit(self):
        runner = self.tools["run_workspace"] = Mock(return_value={"exit_code": 1})
        calls = [operation(call(str(i), "run_workspace", program="make", args=[])) for i in range(4)]
        self.execute(interrupted(), *calls, ModelResponse([], "Tests failed."))
        runner.assert_called_once()
        self.assertEqual(self.context.status, RunStatus.TOOL_ERROR_LIMIT)

    def test_discovery_waits_for_outstanding_placeholders(self):
        args = {"program": "python3", "args": ["-m", "unittest", "discover"]}
        marker = "[Previous write completed (1024 bytes); original content omitted from prompt.]"
        stderr = "".join(f'  File "/workspace/tests/{name}.py", line 1\n    {marker}\nSyntaxError\n'
                         for name in ("test_cli", "test_logging"))
        guard = ToolRecovery(agent.TOOL_SCHEMAS).discovery
        guard.observe(args, {"exit_code": 1, "stderr": stderr})
        self.assertIn("test_cli.py", guard.block(args))
        guard.saved("tests/test_manager.py")
        guard.saved("tests/test_cli.py")
        self.assertIn("test_logging.py", guard.block(args))
        guard.saved("tests/test_logging.py")
        self.assertIsNone(guard.block(args))

    def test_recovery_names_python_files_from_test_traceback(self):
        guard = ToolRecovery(agent.TOOL_SCHEMAS)
        args = {"program": "python3", "args": ["-m", "unittest", "discover"]}
        guard.observe({"id": "test", "name": "run_workspace"}, args, {
            "exit_code": 1, "stderr": 'File "/workspace/python/capstone/testing/test_cli.py", line 1\nSyntaxError'})
        prompt = guard.prompt([{"role": "system", "content": "Code"},
                               {"role": "user", "content": "Fix tests"}])
        self.assertIn("test_cli.py", prompt[0]["content"])

    def test_workspace_incomplete_result_still_stops_recovery(self):
        for result in ({}, {"exit_code": -9}, {"exit_code": 1, "timed_out": True},
                       {"exit_code": 1, "output_limit_exceeded": True}):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "run_workspace is uncertain"):
                self.context = RunContext(budget=TokenBudget())
                self.tools["run_workspace"] = Mock(return_value=result)
                self.execute(interrupted(), operation(call("check", "run_workspace", program="make", args=[])))

    def test_workspace_defaults_cannot_bypass_replay_guard(self):
        workspace = self.tools["run_workspace"] = Mock(return_value={"exit_code": 0})
        with self.assertRaisesRegex(ValueError, "repeating a completed run_workspace"):
            self.execute(operation(call("one", "run_workspace", program="make", args=[])), interrupted(),
                         operation(call("two", "run_workspace", cwd="./", args=[], program="make")))
        workspace.assert_called_once()

    def test_repeated_write_with_new_id_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "repeating a completed write_file"):
            self.execute(operation(self.edit), interrupted(),
                         operation(call("again", "write_file", content="New", old_text="Old", path="./draft.txt")))
        self.write.assert_called_once()

    @patch.dict("os.environ", INQUIRY_CONTEXT_COMPACTION="true")
    def test_compacted_edit_does_not_weaken_replay_guard(self):
        args = dict(path="draft.txt", old_text="Old", content="x" * 1024)
        with self.assertRaisesRegex(ValueError, "repeating a completed write_file"):
            self.execute(operation(call("edit", "write_file", **args)), interrupted(),
                         operation(call("repeat", "write_file", **args)))
        self.write.assert_called_once_with(**args)
        self.assertEqual(self.path.read_bytes(), b"Header\r\n" + b"x" * 1024 + b"\r\nFooter\r\n")
        for attempt in self.model.respond.call_args_list[1:]:
            receipt = json.loads(attempt.args[0][-2]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(set(receipt), {"path", "old_text", "content"})
            self.assertNotIn("operation", receipt)
            self.assertIn("omitted", receipt["old_text"])
            self.assertIn("omitted", receipt["content"])

    def test_rejected_shell_chain_after_recovery_can_use_workspace(self):
        runner = self.tools["run_workspace"] = Mock(return_value={"exit_code": 0})
        command = "cd python && python3 -m unittest discover -s testing -v"
        args = dict(cwd="python", program="python3", args=["-m", "unittest", "discover", "-s", "testing", "-v"])
        with patch.object(agent, "run_shell") as host:
            self.execute(InvalidToolCallError("bad"), operation(call("ls", "list_dir")),
                         operation(call("bad", "run_shell", command=command)),
                         operation(call("fixed", "run_workspace", **args)), self.done)
            host.assert_not_called()
        result = next(m for m in self.context.messages if m.get("tool_call_id") == "bad")
        self.assertIn(json.dumps(args), json.loads(result["content"])["error"])
        runner.assert_called_once_with(**args)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)

    def test_cli_rejected_shell_does_not_block_later_recovery(self):
        self.tools["run_shell"] = agent.run_shell
        self.execute(operation(call("bad", "run_shell", command="cd python && pwd")),
                     interrupted(), operation(call("ls", "list_dir")), self.done)
        self.assertEqual(self.context.status, RunStatus.COMPLETED)

    def test_stopped_demo_allows_inspection_and_fix_but_no_commands(self):
        workspace = self.tools["run_workspace"] = Mock(return_value={
            "exit_code": -9, "timed_out": True, "server_stopped": True,
            "stdout": "unsupported protocol scheme", "output_limit_exceeded": False})
        shell = self.tools["run_shell"] = Mock()
        self.execute(interrupted(),
                     operation(call("server", "run_workspace", program="go", args=["run", "main.go"])),
                     operation(call("read", "read_file", path="draft.txt")),
                     operation(self.edit),
                     operation(call("again", "run_workspace", program="go", args=["run", "."])),
                     operation(call("shell", "run_shell", command="go run .")), self.done)
        self.assertIn("unsupported protocol scheme", str(self.model.respond.call_args_list[2]))
        self.assertIn("New", self.path.read_text())
        workspace.assert_called_once()
        shell.assert_not_called()

    def test_uncertain_command_stops_before_recovery(self):
        shell = self.tools["run_shell"] = Mock(return_value={"timed_out": True})
        with self.assertRaisesRegex(ValueError, "outcome of an earlier run_shell is uncertain"):
            self.execute(operation(call("cmd", "run_shell", command="mkdir demo")), interrupted(),
                         operation(self.edit))
        self.assertEqual(self.model.respond.call_count, 2)
        shell.assert_called_once()
        self.write.assert_not_called()

    def test_missing_excerpt_then_invalid_call_recovers_with_numbered_edit(self):
        miss = call("miss", "write_file", path="draft.txt", old_text="missing", content="New")
        read = call("read", "read_file", path="draft.txt", numbered=True)
        edit = call("lines", "edit_lines", path="draft.txt", start_line=2, content="New")
        self.execute(operation(miss), InvalidToolCallError("incomplete"), operation(read),
                     operation(edit), self.done)
        hint = self.model.respond.call_args_list[1].args[0][0]["content"]
        self.assertIn("read_file(numbered=true)", hint)
        self.assertIn("edit_lines", hint)
        self.assertIn("draft.txt", hint)
        self.assertEqual(self.metrics.recoveries, 1)
        self.write.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"Header\r\nNew\r\nFooter\r\n")

    def test_uncertain_write_stops_before_recovery(self):
        self.write.side_effect = OSError("disk full")
        with self.assertRaisesRegex(ValueError, "earlier write_file is uncertain"):
            self.execute(operation(self.edit), interrupted(), operation(self.edit))
        self.write.assert_called_once()
        self.assertEqual(self.metrics.recoveries, 0)

    def test_malformed_or_multiple_replacements_are_rejected_before_dispatch(self):
        for arguments in ('{', '[]', '{"path":"a","content":"X","content":"Y"}',
                          '{"path":"draft.txt","content":42}', '{"path":"draft.txt"}'):
            with self.subTest(arguments=arguments):
                self.set_context()
                invalid = call("invalid", "write_file")
                invalid["function"]["arguments"] = arguments
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    self.execute(interrupted(), operation(invalid))
        self.set_context()
        with self.assertRaisesRegex(ValueError, "one complete tool call"):
            self.execute(interrupted(), operation(self.edit, call("two", "list_dir")))
        self.write.assert_not_called()
        self.assertNotIn("tool_started", [name for name, _ in self.events])

    def set_context(self):
        self.context = RunContext(budget=TokenBudget(), emit=lambda name, data: self.events.append((name, data)))

    def test_cancellation_between_attempts(self):
        cancel = self.context.cancellation = Cancellation()
        self.context.emit = lambda name, data: cancel.cancel() if name == "tool_recovery" else None
        with self.assertRaises(RequestCancelled):
            self.execute(interrupted(), operation(self.edit))
        self.model.respond.assert_called_once()
        self.assertEqual(self.metrics.recoveries, 0)
        self.write.assert_not_called()

    def test_no_retry_without_room_for_final_answer(self):
        result = self.execute(interrupted(), operation(self.edit), steps=2)
        self.assertIn("discarded", result)
        self.model.respond.assert_called_once()
        self.write.assert_not_called()

    def test_no_retry_for_unrelated_failure_or_disabled_policy(self):
        for error, policy in ((TimeoutError(), TokenBudget()), (ValueError("malformed"), TokenBudget()),
                              (interrupted(), None), (interrupted(), TokenBudget(retries=0))):
            with self.subTest(error=error, policy=policy):
                self.model.reset_mock()
                self.context = RunContext(budget=policy)
                with self.assertRaises(type(error)):
                    self.execute(error, operation(self.edit))
                self.model.respond.assert_called_once()
        self.write.assert_not_called()

    def test_context_retry_cannot_replay_completed_command(self):
        self.context.previous_messages = [{"role": "user", "content": "previous"},
                                          {"role": "assistant", "content": "previous answer"}]
        shell = self.tools["run_shell"] = Mock(return_value={"exit_code": 0})
        with self.assertRaisesRegex(ValueError, "repeating a completed run_shell"):
            self.execute(operation(call("first", "run_shell", command="mkdir folder")),
                         ModelTokenLimitError("overflow", cause="context"),
                         operation(call("second", "run_shell", command="mkdir folder")))
        shell.assert_called_once()
        self.assertEqual(self.metrics.recoveries, 1)

    def test_local_omissions_persist_and_are_counted_once(self):
        self.context.previous_messages = [{"role": "user", "content": "old question"},
                                          {"role": "assistant", "content": "old answer"}]
        limit = ModelTokenLimitError("cut off", cause="output", has_tools=True,
                                     budget_stats={"history_turns_omitted": 1})
        self.execute(limit, operation(self.edit), self.done)
        for item in self.model.respond.call_args_list[1:]:
            self.assertNotIn("old question", str(item.args[0]))
        self.assertEqual(self.metrics.history_turns_omitted, 1)
        self.assertEqual(self.context.messages[0]["content"], "old question")

    def test_retry_consumes_only_remaining_timeout(self):
        self.model.recovery_timeout = 10
        with patch("inquiry_loop.response_types.time") as clock:
            clock.monotonic.side_effect = [1, 5, 6]
            self.execute(interrupted(), self.done)
        self.assertEqual(self.model.respond.call_args.kwargs["retry_timeout"], 5)
