"""Exercise optional summary generation with real session checkpoints and scripted inference."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.actions import _run_chat
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.history_summaries import prepare_summaries
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext, RunStatus
from inquiry_loop.session_store import SessionRunner, SessionStore


LONG = "Keep this goal. " + "details " * 1400 + "Testing pending."
NOTE = "Testing is still pending."


class HistorySummaries(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true",
            INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_AUTO_COMPACT="false",
            INQUIRY_HISTORY_PREVIEW_CHARS="1024", INQUIRY_COMPACT_KEEP_TURNS="1",
            INQUIRY_SUMMARY_MAX_TOKENS="192"))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.db"
        self.open_session()
        self.model = SimpleNamespace(model_id="fixture", respond=Mock())
        self.ask(LONG)
        self.ask("Recent answer.")
        self.assertEqual(self.model.respond.call_count, 2)

    def open_session(self, sid=None):
        self.store = SessionStore(self.path)
        self.addCleanup(self.store.close)
        self.runner = SessionRunner(self.store, "strata", "fixture", sid, mode="chat")

    def ask(self, *responses, steps=4, status=RunStatus.COMPLETED):
        self.metrics = RequestMetrics(warn=Mock())
        self.model.respond.side_effect = [ModelResponse([], r) if isinstance(r, str) else r for r in responses]
        result = self.runner.run("User goal", self.model, _run_chat, self.metrics, steps)
        self.assertEqual(result.status, status, result.error)
        return self.model.respond.call_args.args[0]

    def test_capped_tool_free_and_cached_across_restart(self):
        prompt = self.ask(NOTE, "Done.")
        call = self.model.respond.call_args_list[-2]
        self.assertEqual(call.kwargs, {"allow_tools": False, "output_limit": 192})
        data = json.loads(call.args[0][1]["content"])["earlier_answer"]
        self.assertLess(len(data), 8300)
        self.assertTrue(data.startswith("Keep this goal.") and data.endswith("Testing pending."))
        self.assertIn(NOTE, prompt[1]["content"])
        self.assertEqual(prompt[3]["content"], "Recent answer.")
        self.assertEqual(prompt[0]["content"], "User goal")
        self.assertTrue(self.metrics.attempts[0]["history_summary"])
        self.assertEqual(self.metrics.attempts[1]["history_turns_compacted"], 1)
        self.assertNotIn(NOTE, str(self.metrics.as_dict()))
        sid = self.runner.sid
        self.open_session(sid)
        self.assertEqual(json.loads(self.store.get_session(sid)["history_json"])[1]["content"], LONG)
        self.assertEqual(self.ask("Again.", steps=1)[1], prompt[1])
        self.assertEqual(self.metrics.calls, 1)
        self.assertIn("1 cached", self.metrics.token_summary())
        self.store.delete_session(sid)
        self.assertFalse(self.store.history_summaries(sid))

    def test_only_one_new_summary_each_request(self):
        self.ask(LONG, steps=1)
        self.ask("More.", steps=1)
        self.assertIn("no spare step", self.metrics.token_summary())
        first = self.ask(NOTE, "Answer.")
        self.assertIn("Excerpts", first[5]["content"])
        second = self.ask("Another note.", "Answer.")
        self.assertEqual(second[1], first[1])
        self.assertIn("Another note.", second[5]["content"])
        self.assertIn("1 cached, 1 generated", self.metrics.token_summary())

    def test_bad_summary_cannot_execute_tools_or_replace_history(self):
        for bad in ("", "<think>hidden</think>", "x" * 2000, ModelResponse([{"id": "bad"}], NOTE),
                    ModelResponse([], NOTE, finish_reason="length"), RuntimeError("secret"),
                    ModelTokenLimitError("too long", text=NOTE, length_stop=True)):
            with self.subTest(response=type(bad)):
                self.assertIn("Excerpts", self.ask(bad, "Answer.")[1]["content"])
                self.assertFalse(self.store.history_summaries(self.runner.sid))
                self.assertIn("generation unsuccessful", self.metrics.token_summary())
                self.assertEqual(self.metrics.calls, 2)

    def test_cache_validates_source_and_opt_in(self):
        self.ask(NOTE, "Answer.")
        with patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="false"):
            self.assertIn("Excerpts", self.ask("Answer.")[1]["content"])
        with patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="false"):
            self.assertEqual(self.ask("Answer.")[1]["content"], LONG)
        self.store.save_history_summary(self.runner.sid, 1, "stale", "stale text")
        self.assertIn("Updated.", self.ask("Updated.", "Answer.")[1]["content"])

    def test_image_replay_and_structured_turns_are_skipped(self):
        for user, answer, replay in [
            ({"image": {"path": "private.png"}}, LONG, {}),
            ({}, LONG, {"1": [{"type": "message"}]}),
            ({}, "<tool_call>" + LONG, {}),
        ]:
            with self.subTest(image=bool(user), replay=bool(replay)):
                context = RunContext(previous_messages=[
                    {"role": "user", "content": "Question", **user},
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": "Recent"},
                    {"role": "assistant", "content": "Recent answer."},
                ], replay_items=replay)
                spent = prepare_summaries(self.store, self.runner.sid, self.model, context, RequestMetrics(), 4)
                self.assertEqual(spent, 0)
                self.assertFalse(context.summaries)
                self.assertEqual(self.model.respond.call_count, 2)

    def test_configured_cap_and_budget_leave_one_step_for_the_task(self):
        with patch.dict(os.environ, INQUIRY_SUMMARY_MAX_TOKENS="96"):
            self.model.respond.side_effect = [ModelResponse([], NOTE), ModelResponse([], "Final.")]
            workflow = Mock(wraps=_run_chat)
            result = self.runner.run("Question", self.model, workflow, RequestMetrics(), 2)
            self.assertEqual(result.answer, "Final.")
            self.assertEqual(workflow.call_args.kwargs["max_steps"], 1)
            self.assertEqual(self.model.respond.call_args_list[-2].kwargs["output_limit"], 96)
            self.assertNotIn("output_limit", self.model.respond.call_args.kwargs)

    def test_cancel_stops_before_task(self):
        self.ask(RequestCancelled(), status=RunStatus.INTERRUPTED)
        self.assertEqual(self.metrics.calls, 1)
        self.assertFalse(self.store.history_summaries(self.runner.sid))

    def test_manual_compaction_does_not_generate_and_auto_can_tighten(self):
        self.runner.compact(self.model, [])
        self.assertEqual(self.model.respond.call_count, 2)
        self.assertIn(NOTE, self.ask(NOTE, "Answer.")[1]["content"])
        self.runner.compact(self.model, ["off"])
        with patch.dict(os.environ, INQUIRY_AUTO_COMPACT="true", INQUIRY_CONTEXT_LIMIT="100"):
            self.assertIn(NOTE, self.ask("Next.")[1]["content"])
