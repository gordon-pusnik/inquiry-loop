"""Automatic compaction is deterministic, request-local and independent of recovery."""
import copy
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.auto_compaction import estimate_prompt, prepare_prompt
from inquiry_loop.prompt_usage import compact_observations
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext
from inquiry_loop.token_budget import TokenBudget


def transcript(count=3):
    messages = [{"role": "system", "content": "Instructions"}]
    for i in range(count):
        messages.extend([{"role": "user", "content": f"Objective {i}"},
                         {"role": "assistant", "content": "Details " * 150}])
    return [*messages, {"role": "user", "content": "Current request"}]


def prepare(messages, **options):
    return prepare_prompt(messages, SimpleNamespace(**options), allow_tools=True, continuation=False, selection={})


@patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_AUTO_COMPACT="true",
            INQUIRY_CONTEXT_LIMIT="1400", INQUIRY_COMPACT_THRESHOLD="0.8", INQUIRY_COMPACT_TARGET="0.50",
            INQUIRY_COMPACT_KEEP_TURNS="1", INQUIRY_HISTORY_PREVIEW_CHARS="1024",
            INQUIRY_OBSERVATION_PREVIEW_CHARS="1024")
class AutoCompactionTests(unittest.TestCase):
    def test_pressure_reduces_only_older_answers_without_changing_source(self):
        messages = transcript()
        saved = copy.deepcopy(messages)
        prompt, info = prepare(messages)
        self.assertEqual(messages, saved)
        self.assertEqual(prompt, prepare(messages)[0])
        self.assertTrue(info["target_met"])
        self.assertEqual(info["target"], 700)
        self.assertEqual(info["estimated_before"], estimate_prompt(messages, None, True))
        self.assertEqual(info["estimated_after"], estimate_prompt(prompt, None, True))
        self.assertLess(info["estimated_after"], info["estimated_before"])
        self.assertEqual(prompt[5:], messages[5:])
        self.assertEqual([m for m in prompt if m["role"] != "assistant"],
                         [m for m in messages if m["role"] != "assistant"])

    @patch.dict(os.environ, INQUIRY_COMPACT_TARGET="0.79")
    def test_stops_at_target_and_respects_smaller_backend_window(self):
        messages = transcript()
        prompt, info = prepare(messages, max_context_tokens=1350)
        self.assertEqual(info["limit"], 1350)
        self.assertTrue(info["target_met"])
        self.assertLess(len(prompt[2]["content"]), 1200)
        self.assertEqual(prompt[3:], messages[3:])
        self.assertEqual(prepare(messages, max_context_tokens=100000)[1]["limit"], 1400)

    @patch.dict(os.environ, INQUIRY_CONTEXT_LIMIT="1000")
    def test_inclusive_boundary_and_no_eligible_history(self):
        messages = [{"role": "user", "content": "x" * (794 * 3)}]
        prompt, info = prepare(messages)
        self.assertEqual(info["estimated_before"], 800)
        self.assertEqual(info["estimated_after"], 800)
        self.assertFalse(info["target_met"])
        self.assertEqual(prompt, messages)
        messages[0]["content"] = messages[0]["content"][:-3]
        self.assertIsNone(prepare(messages)[1])
        self.assertIsNotNone(prepare(messages, tool_schemas=[{"name": "list_dir"}])[1])

    def test_skips_unknown_window_invalid_settings_and_disabled_policy(self):
        messages = transcript()
        for settings in [{"INQUIRY_COMPACT_TARGET": "nan"}, {"INQUIRY_COMPACT_TARGET": "0.8"},
                         {"INQUIRY_COMPACT_THRESHOLD": "invalid"}, {"INQUIRY_COMPACT_KEEP_TURNS": "-1"},
                         {"INQUIRY_CONTEXT_COMPACTION": "false"}, {"INQUIRY_CONTEXT_LIMIT": "0"}, {}]:
            with self.subTest(settings=settings), patch.dict(os.environ, settings):
                if not settings:
                    del os.environ["INQUIRY_CONTEXT_LIMIT"]
                prompt, info = prepare(messages)
                self.assertEqual(prompt, compact_observations(messages))
                self.assertIn("skipped", info)
        for settings in [{"INQUIRY_AUTO_COMPACT": "false"}, {"INQUIRY_CONTEXT_LIMIT": "65536"}]:
            with patch.dict(os.environ, settings):
                self.assertEqual(prepare(messages), (messages, None))

    def test_preserves_native_replay_and_current_tool_results(self):
        messages = transcript()
        messages[2]["_replay_items"] = [{"type": "message", "content": "original"}]
        pair = [{"role": "assistant", "tool_calls": [{"id": "old", "function": {
            "name": "read_file", "arguments": '{"path":"file"}'}}]},
                {"role": "tool", "tool_call_id": "old", "content": json.dumps({"path": "file", "content": "x"*1800})}]
        messages[4:4] = pair
        active = copy.deepcopy(pair)
        active[0]["tool_calls"][0]["id"] = active[1]["tool_call_id"] = "new"
        active[1]["content"] = active[1]["content"].replace("x", "y")
        messages.extend(active)
        prompt, info = prepare(messages)
        self.assertFalse(info["target_met"])
        self.assertEqual(prompt[2], messages[2])
        self.assertEqual(prompt[4], messages[4])
        self.assertIn("partial_preview", json.loads(prompt[5]["content"]))
        self.assertEqual(prompt[-2:], active)
        self.assertEqual(prompt[5]["tool_call_id"], "old")

    def test_continuation_reuses_selection_and_never_infers_to_compact(self):
        model = SimpleNamespace(respond=Mock(side_effect=[
            ModelTokenLimitError("limit", cause="output", text="A partial answer"),
            ModelResponse([], " ends here.", {"prompt_tokens": 710, "completion_tokens": 8})]))
        metrics = RequestMetrics(warn=Mock())
        RunContext(budget=TokenBudget()).respond(model, transcript(), metrics=metrics, answer_mode="chat")
        first, retry = model.respond.call_args_list
        self.assertEqual(first.args[0], retry.args[0][:-2])
        self.assertEqual((metrics.calls, metrics.recoveries), (2, 1))
        self.assertEqual(metrics.attempts[-1]["prompt_tokens"], 710)
        self.assertIn("estimated prompt", metrics.token_summary())
        self.assertNotIn("Details", str(metrics.as_dict()))
        metrics.warn.assert_called_once()
