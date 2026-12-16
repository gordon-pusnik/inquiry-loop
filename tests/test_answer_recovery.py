"""Scripted completions, no network or local model required."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inquiry_loop import agent, research
from inquiry_loop.actions import _run_chat
from inquiry_loop.answer_recovery import join_answer
from inquiry_loop.cancellation import Cancellation, RequestCancelled
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError, RunContext, RunStatus
from inquiry_loop.session_store import SessionRunner, SessionStore
from inquiry_loop.token_budget import TokenBudget


def stop(text=None, **kwargs):
    return ModelTokenLimitError("output stop", cause="output", text=text, **kwargs)


def scripted(*answers):
    return Mock(respond=Mock(side_effect=answers))


class AnswerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.context = RunContext(budget=TokenBudget(), emit=lambda name, data: self.events.append((name, data)))
        self.metrics = RequestMetrics()

    def chat(self, model, steps=3):
        return _run_chat("Question", model, max_steps=steps, context=self.context, metrics=self.metrics)

    def test_continuation_preserves_question_and_saves_one_answer(self):
        prefix = "The answer starts here. The important detail is"
        model = scripted(stop(prefix), ModelResponse([], "The important detail is blue."))
        answer = self.chat(model)
        self.assertEqual(answer, prefix + " blue.")
        self.assertEqual(self.context.status, RunStatus.COMPLETED)
        self.assertEqual(self.context.messages, [{"role": "user", "content": "Question"},
                                                 {"role": "assistant", "content": answer}])
        first, second = model.respond.call_args_list
        self.assertEqual(second.args[0][:-2], first.args[0])
        self.assertEqual(second.args[0][-2]["content"], prefix)
        estimates = self.metrics.attempts[-1]["estimated_tokens"]
        self.assertEqual(estimates["history"], 0)
        self.assertEqual(estimates["current_request"], 2)
        self.assertEqual(estimates["current_assistant"], (len(prefix) + 3) // 4)
        self.assertEqual(estimates["instructions"], (len(second.args[0][-1]["content"]) + 3) // 4)
        self.assertFalse(second.kwargs["allow_tools"])
        self.assertEqual((self.metrics.calls, self.metrics.recoveries), (2, 1))
        self.assertEqual([k for k, _ in self.events].count("model_response"), 1)
        self.assertNotIn("Continue the unfinished", json.dumps(self.events))

    def test_join_preserves_split_word_and_rejects_repeated_ending(self):
        self.assertEqual(join_answer("The rain falls main", "ly in Spain."), "The rain falls mainly in Spain.")
        self.assertIsNone(join_answer("The rain falls.", "The rain falls."))
        self.assertEqual(join_answer("The correct answer is yes", "."), "The correct answer is yes.")

    def test_large_answer_sends_bounded_tail_without_truncating_result(self):
        prefix = "begin " + "a long passage " * 400
        model = scripted(stop(prefix), ModelResponse([], "and the end."))
        self.assertEqual(self.chat(model), prefix + "and the end.")
        self.assertEqual(model.respond.call_args.args[0][-2]["content"], prefix[-2048:])

    def test_partial_never_replayed_or_persisted(self):
        for ending in (stop(" more"), ModelResponse([], ""), ModelResponse([], "Private prefix"),
                       ModelTokenLimitError("No space", cause="context")):
            with (self.subTest(ending=ending), tempfile.TemporaryDirectory() as folder,
                  patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})):
                store = SessionStore(Path(folder) / "test.sqlite3")
                self.addCleanup(store.close)
                runner = SessionRunner(store, "stub", "fixture")
                model = scripted(ModelResponse([], "saved"), stop("Private prefix"), ending)
                runner.run("old", model, _run_chat, RequestMetrics(), 3)
                result = runner.run("new", model, _run_chat, RequestMetrics(), 3)
                self.assertEqual(result.status, RunStatus.INCOMPLETE)
                self.assertIn("Incomplete answer", result.answer)
                self.assertIn("Private prefix", result.answer)
                self.assertEqual(result.stats["calls"], 2)
                self.assertEqual(model.respond.call_count, 3)
                history = json.loads(store.get_session(result.session_id)["history_json"])
                self.assertEqual([m["content"] for m in history], ["old", "saved"])
                self.assertNotIn("Private prefix", str(store.events(result.run_id)))
                self.assertNotIn("Private prefix", str(store.runs(result.session_id)))

    def test_unsafe_fragments_never_enter_prose_path(self):
        for failure in (stop(None, has_tools=True), stop("Visible", has_tools=True),
                        stop('{"name":"write_file"'), stop("<tool_call>private"),
                        stop("Here is code:\n```python\ndef f("), stop(None, structured=True)):
            with self.subTest(failure=failure):
                model = scripted(failure)
                with self.assertRaises(ModelTokenLimitError):
                    self.chat(model)
                model.respond.assert_called_once()

    def test_unknown_empty_stop_regenerates_only_from_original_prompt(self):
        model = scripted(stop(reasoning_tokens=42), ModelResponse([], "Short answer"))
        self.assertEqual(self.chat(model), "Short answer")
        retry = model.respond.call_args
        self.assertFalse(retry.kwargs["allow_tools"])
        self.assertIn("brief final answer", retry.args[0][0]["content"])
        self.assertEqual(retry.args[0][1:], [{"role": "user", "content": "Question"}])
        self.assertEqual(self.metrics.attempts[0]["reasoning_tokens"], 42)

    def test_hidden_reasoning_never_enters_retry_or_trace(self):
        model = scripted(stop("<think>private thoughts"), ModelResponse([], "Brief result."))
        self.assertEqual(self.chat(model), "Brief result.")
        self.assertNotIn("private thoughts", str([model.respond.call_args_list, self.events, self.context.messages]))

    def test_no_retry_after_deadline(self):
        model = scripted(stop("Visible prefix"))
        model.recovery_timeout = 10
        with patch("inquiry_loop.response_types.time.monotonic", side_effect=[1, 1, 12]):
            self.assertIn("Incomplete answer", self.chat(model))
        model.respond.assert_called_once()

    def test_cancellation_before_continuation(self):
        cancel = self.context.cancellation = Cancellation()
        self.context.emit = lambda kind, data: cancel.cancel() if kind == "answer_recovery" else None
        model = scripted(stop("visible"))
        with self.assertRaises(RequestCancelled):
            self.chat(model)
        model.respond.assert_called_once()
        self.assertFalse(self.context.messages)

    def test_limits_and_disabled_policy(self):
        for policy, steps in ((None, 3), (TokenBudget(retries=0), 3), (TokenBudget(), 1)):
            self.context = RunContext(budget=policy)
            model = scripted(stop("A partial answer"))
            if policy is None:
                with self.assertRaises(ModelTokenLimitError):
                    self.chat(model, steps)
            else:
                self.assertIn("Incomplete answer", self.chat(model, steps))
            model.respond.assert_called_once()

    def test_context_retry_and_continuation_share_one_call(self):
        self.context.previous_messages = [{"role": "user", "content": "old"},
                                          {"role": "assistant", "content": "prior answer"}]
        model = scripted(ModelTokenLimitError("overflow", cause="context"), stop("Current answer"))
        self.assertIn("Incomplete answer", self.chat(model))
        self.assertEqual(model.respond.call_count, 2)
        self.assertEqual(self.metrics.recoveries, 1)

    def test_code_finishes_after_one_tool_and_does_not_repeat_it(self):
        call = {"id": "call", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
        tool = Mock(return_value={"entries": ["one"]})
        model = scripted(ModelResponse([call], ""), stop("There is "), ModelResponse([], "one file."))
        answer = agent.run_agent("inspect", model, context=self.context, max_steps=3,
                                 tools={"list_dir": tool}, metrics=self.metrics, verbose=False)
        self.assertEqual(answer, "There is one file.")
        tool.assert_called_once()
        retry = model.respond.call_args
        self.assertFalse(retry.kwargs["allow_tools"])
        self.assertEqual(retry.args[0][-3]["tool_call_id"], "call")
        self.assertEqual(self.metrics.calls, 3)
        self.assertEqual(self.context.messages[-1]["content"], answer)

    def test_unexpected_tool_on_retry_is_never_dispatched(self):
        tool = Mock()
        call = {"id": "x", "function": {"name": "write_file", "arguments": "{}"}}
        model = scripted(stop("The assessment is "), ModelResponse([call], ""))
        with self.assertRaisesRegex(ValueError, "tool-free"):
            agent.run_agent("review", model, context=self.context, tools={"write_file": tool}, verbose=False)
        tool.assert_not_called()

    def test_research_rechecks_citations_and_never_repeats_search(self):
        for citation in ("[S1].", "[S99]."):
            search = Mock(return_value={"status": "ok", "results": [
                {"title": "Example", "url": "https://example.test/page", "snippet": "Useful evidence."}]})
            model = scripted(stop("The result is supported "), ModelResponse([], citation))
            def run():
                return research.run_research("What is supported?", model, search_fn=search,
                                             context=RunContext(budget=TokenBudget()))
            if citation == "[S1].":
                self.assertIn("[S1](<https://example.test/page>)", run())
            else:
                with self.assertRaisesRegex(ValueError, "citation IDs"):
                    run()
            search.assert_called_once()
            self.assertFalse(model.respond.call_args.kwargs["allow_tools"])

    def test_structured_planner_does_not_recover(self):
        model = scripted(stop("This is unfinished"))
        with self.assertRaises(ModelTokenLimitError):
            research._respond(model, [], 1, self.context, self.metrics)
        model.respond.assert_called_once()
