"""Deterministic prompt compaction with no inference dependencies."""
import copy
import json
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.prompt_usage import compact_observations, prompt_estimates
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext
from inquiry_loop.token_budget import TokenBudget


TEXT = json.dumps({"content": "private data" * 400})


def pair(identifier, name="read_file", args='{"path":"file"}', result=TEXT):
    call = {"id": identifier, "function": {"name": name, "arguments": args}}
    return [{"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": identifier, "content": result}]


@patch.dict("os.environ", INQUIRY_CONTEXT_COMPACTION="true")
class PromptUsageTests(unittest.TestCase):
    def test_only_prompt_changes_and_replay_stays_attached(self):
        messages = [{"role": "system", "content": "Keep"}, {"role": "user", "content": "Read"},
                    *pair("a"), *pair("b"), *pair("c")]
        messages[2]["_replay_items"] = [{"type": "function_call", "call_id": "a"}]
        saved = copy.deepcopy(messages)
        prompt = compact_observations(messages)
        self.assertEqual(messages, saved)
        self.assertEqual(prompt[0:3], saved[0:3])
        self.assertEqual(prompt[-2:], saved[-2:])
        self.assertEqual([m["tool_call_id"] for m in prompt if m["role"] == "tool"], ["a", "b", "c"])
        self.assertIn("duplicate", json.loads(prompt[3]["content"]))
        self.assertEqual(prompt[3]["content"], prompt[5]["content"])
        stats = prompt_estimates(messages, prompt)
        self.assertEqual(stats["duplicate_results"], 2)
        self.assertEqual(stats["estimated_tokens_saved"], (len(TEXT) - len(prompt[3]["content"])) * 2 // 4)
        self.assertNotIn("private data", str(stats))
        with patch.dict("os.environ", INQUIRY_CONTEXT_COMPACTION="false"):
            self.assertIs(compact_observations(messages), messages)

    def test_preserves_changed_results_errors_actions_images_and_unpaired_calls(self):
        for name in ("run_shell", "write_file", "read_file_image", "unknown"):
            calls = pair("a", name) + pair("b", name)
            self.assertEqual(compact_observations(calls), calls)
        for value in [json.dumps({"error": TEXT}), json.dumps({"status": "error", "detail": TEXT}),
                      "invalid" * 100, "{}", [{"type": "image_url", "image_url": {"url": TEXT}}]]:
            calls = pair("a", result=value) + pair("b", result=value)
            self.assertEqual(compact_observations(calls), calls)
        for second in [pair("b", result=TEXT.upper()), pair("b", args="{}"), pair("b", "list_dir")]:
            calls = pair("a") + second
            self.assertEqual(compact_observations(calls), calls)
        calls = pair("a") + pair("b")
        calls[1]["tool_call_id"] = "invalid"
        self.assertEqual(compact_observations(calls), calls)

    def test_write_receipt_keeps_ids_and_counts_savings_separately(self):
        text = "é" * 1024
        args = json.dumps({"path": "file", "content": text})
        result = json.dumps({"path": "file", "bytes_written": 2048})
        messages = pair("a") + pair("b") + pair("save", "write_file", args, result)
        original = copy.deepcopy(messages)
        prompt = compact_observations(messages)
        self.assertEqual(messages, original)
        self.assertEqual(prompt[-1], messages[-1])
        call = prompt[-2]["tool_calls"][0]
        self.assertEqual(call["id"], "save")
        receipt = call["function"]["arguments"]
        self.assertEqual(json.loads(receipt), {"path": "file", "operation": "write", "status": "completed",
                                             "bytes_written": 2048, "content_omitted": True})
        stats = prompt_estimates(messages, prompt)
        self.assertEqual((stats["writes_compacted"], stats["duplicate_results"]), (1, 1))
        self.assertEqual(stats["estimated_tokens_saved"],
                         (len(TEXT) - len(prompt[1]["content"]) + len(args) - len(receipt)) // 4)
        self.assertEqual(stats["estimated_arguments_by_tool"]["write_file"], (len(receipt) + 3) // 4)
        with patch.dict("os.environ", INQUIRY_CONTEXT_COMPACTION="false"):
            self.assertEqual(compact_observations(messages), original)

    def test_ambiguous_failed_and_native_writes_keep_original_arguments(self):
        args = json.dumps({"path": "file", "content": "x" * 1024})
        success = json.dumps({"path": "file", "bytes_written": 1024})
        for result in [{"path": "file", "bytes_written": 0}, {"error": "failed"},
                       {"path": "file", "bytes_written": 1024, "error": "partial"},
                       {"path": "other", "bytes_written": 1024}, {"path": "file", "bytes_written": True}]:
            messages = pair("save", "write_file", args, json.dumps(result))
            self.assertEqual(compact_observations(messages), messages)
        for invalid in [args[:-1], args[:-1] + ', "path": "file"}', args.replace('"path"', '"unknown"')]:
            messages = pair("save", "write_file", invalid, success)
            self.assertEqual(compact_observations(messages), messages)
        messages = pair("save", "write_file", args, success)
        messages[1]["tool_call_id"] = "wrong"
        self.assertEqual(compact_observations(messages), messages)
        messages = pair("a") + pair("save", "write_file", args, success)
        messages[0]["_replay_items"] = [{"type": "function_call", "call_id": "save", "arguments": args}]
        self.assertEqual(compact_observations(messages), messages)

    def test_argument_summary_ranks_known_tools_without_exposing_unknown_names(self):
        messages = pair("a", args="1234") + pair("b", "private name", "12345678") + pair("c", args="12345678")
        metrics = RequestMetrics()
        metrics.record_attempt(Mock(), {}, messages, messages)
        summary = metrics.token_summary()
        self.assertIn("Estimated arguments by tool read_file 3, other 2", summary)
        self.assertNotIn("private name", str(metrics.as_dict()))

    def test_distinguishes_history_request_and_arguments_across_turns(self):
        messages = [{"role": "user", "content": "past"}, *pair("a", args="1234", result="abcd"),
                    {"role": "assistant", "content": "answered"}, {"role": "user", "content": "read more"},
                    *pair("b", args="x" * 32000, result="efgh")]
        stats = prompt_estimates(messages, messages)
        self.assertEqual(stats["estimated_tokens"], {
            "instructions": 0, "history": 3, "current_request": 3, "tool_arguments": 8001,
            "tool_names": 5, "observations": 2})
        self.assertNotIn("answered", str(stats))
        self.assertNotIn("xxxx", str(stats))

    def test_visible_text_only_and_backend_omissions(self):
        messages = [{"role": "user", "content": "old"}, *pair("a"), {"role": "assistant", "content": "done"},
                    {"role": "system", "content": "01234567"},
                    {"role": "user", "content": [{"type": "text", "text": "abcd"}, {"type": "image_url", "url": TEXT}]},
                    *pair("b")]
        stats = prompt_estimates(messages, compact_observations(messages), omitted=1)
        self.assertEqual(stats["duplicate_results"], 0)
        self.assertEqual(stats["estimated_tokens"], {"instructions": 2, "history": 0, "current_request": 1,
                                                     "tool_arguments": 4, "tool_names": 3,
                                                     "observations": (len(TEXT) + 3) // 4})

    @patch.dict("os.environ", INQUIRY_CONTEXT_LIMIT="32768", INQUIRY_COMPACT_THRESHOLD="0.8")
    def test_pressure_and_estimates_across_failed_recovery(self):
        def stop(prompt):
            return ModelTokenLimitError("limit", prompt_tokens=prompt, completion_tokens=4096,
                                        max_tokens=4096, cause="output")
        model = Mock(max_context_tokens=None, respond=Mock(side_effect=[stop(64959), stop(63819)]))
        metrics = RequestMetrics()
        events = []
        context = RunContext(budget=TokenBudget(), emit=lambda kind, data: events.append((kind, data)))
        context.respond(model, pair("a") + pair("b"), metrics=metrics, answer_mode="code")
        summaries = [data["summary"] for kind, data in events if kind == "model_token_limit"]
        self.assertEqual(model.respond.call_count, 2)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(str(summaries).count("High context usage"), 1)
        for summary in summaries:
            self.assertIn("estimated tokens saved", summary)
            self.assertIn("duplicate results compacted 1", summary)
        self.assertNotIn("private data", str(metrics.as_dict()))

    @patch.dict("os.environ", INQUIRY_CONTEXT_LIMIT="100", INQUIRY_COMPACT_THRESHOLD="0.8")
    def test_pressure_warnings_reset_after_recovery(self):
        warn = Mock()
        metrics = RequestMetrics(warn=warn)
        model = Mock(max_context_tokens=None)
        for amount in [80, 97, 100, 112, 75, 90]:
            model.respond.return_value = ModelResponse([{"id": "tool"}], "", {"prompt_tokens": amount})
            RunContext().respond(model, [], metrics=metrics)
        self.assertEqual(warn.call_count, 3)
