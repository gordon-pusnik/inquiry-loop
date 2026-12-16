"""Earlier assistant excerpts are request-local and never replace saved history."""
import copy
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.prompt_usage import compact_observations, prompt_estimates
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext
from inquiry_loop.token_budget import TokenBudget


DETAILS = ("Decision: use SQLite. Never edit the config.\n"
           "Updated src/agent.py and tests.\nPending: validate offline mode.")
ANSWER = "Opening " + "a" * 1500 + "\n" + DETAILS + "\nprivate middle\n" + "b" * 1500 + " Closing"


def conversation(count):
    messages = [{"role": "system", "content": "System instructions"}]
    for i in range(count):
        messages.extend([{"role": "user", "content": f"Goal {i}"}, {"role": "assistant", "content": ANSWER}])
    return messages + [{"role": "user", "content": "Current request"}]


@patch.dict("os.environ", INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="4",
            INQUIRY_HISTORY_PREVIEW_CHARS="1024")
class HistoryCompactionTests(unittest.TestCase):
    def test_only_old_answers_change_and_savings_follow_omissions(self):
        messages = conversation(6)
        original = copy.deepcopy(messages)
        prompt = compact_observations(messages)
        self.assertEqual(messages, original)
        self.assertEqual(prompt, compact_observations(messages))
        self.assertEqual(prompt[:2], original[:2])
        self.assertEqual(prompt[3], original[3])
        self.assertEqual(prompt[5:], original[5:])
        excerpt = prompt[2]["content"]
        self.assertLessEqual(len(excerpt), 1024)
        self.assertIn("Opening", excerpt)
        self.assertIn("Closing", excerpt)
        self.assertNotIn("private middle", excerpt)
        for detail in DETAILS.splitlines():
            for sentence in detail.split(". "):
                self.assertIn(sentence, excerpt)
        for omitted in (0, 1, 2):
            stats = prompt_estimates(messages, prompt, omitted=omitted)
            expected = (2 - omitted) * (len(ANSWER) - len(excerpt)) // 4
            self.assertEqual(stats["history_turns_compacted"], 2 - omitted)
            self.assertEqual(stats["estimated_history_tokens_saved"], expected)
            self.assertEqual(stats["estimated_tokens_saved"], expected)
            self.assertEqual(stats["writes_compacted"], 0)

    def test_short_answers_invalid_settings_and_disabled_policy(self):
        messages = conversation(5)
        for settings in ({"INQUIRY_CONTEXT_COMPACTION": "false"}, {"INQUIRY_COMPACT_KEEP_TURNS": "-1"},
                         {"INQUIRY_COMPACT_KEEP_TURNS": "invalid"}, {"INQUIRY_HISTORY_PREVIEW_CHARS": "0"},
                         {"INQUIRY_HISTORY_PREVIEW_CHARS": "2048"}):
            with self.subTest(settings=settings), patch.dict("os.environ", settings):
                self.assertEqual(compact_observations(messages), messages)
        messages[2]["content"] = "x" * 2048
        self.assertEqual(compact_observations(messages), messages)

    @patch.dict("os.environ", INQUIRY_COMPACT_KEEP_TURNS="0")
    def test_preserves_tool_pairs_native_replay_and_unfinished_turns(self):
        messages = conversation(2)
        messages[2]["_replay_items"] = [{"type": "message"}]
        messages[4:4] = [{"role": "assistant", "tool_calls": [{"id": "one", "function": {
            "name": "list_dir", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "one", "content": "{}"}]
        prompt = compact_observations(messages)
        self.assertEqual(prompt[:6], messages[:6])
        self.assertNotEqual(prompt[6], messages[6])
        messages[5]["tool_call_id"] = "missing"
        self.assertEqual(compact_observations(messages), messages)

    def test_continuation_does_not_move_the_retention_boundary(self):
        messages = conversation(5)
        model = Mock(respond=Mock(side_effect=[ModelTokenLimitError("limit", cause="output", text="A partial answer"),
                                               ModelResponse([], " ends here.")]))
        metrics = RequestMetrics()
        RunContext(budget=TokenBudget()).respond(model, messages, answer_mode="chat", metrics=metrics)
        initial, retry = model.respond.call_args_list
        self.assertEqual(initial.args[0], retry.args[0][:-2])
        self.assertEqual([attempt["history_turns_compacted"] for attempt in metrics.attempts], [1, 1])
        self.assertIn("history turns compacted 1", metrics.token_summary())
        self.assertNotIn("SQLite", str(metrics.as_dict()))
