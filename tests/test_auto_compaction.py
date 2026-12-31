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
    @patch.dict(os.environ, INQUIRY_CONTEXT_LIMIT="8000", INQUIRY_ACTIVE_COMPACT_THRESHOLD="0.55",
                INQUIRY_ACTIVE_COMPACT_TARGET="0.40", INQUIRY_ACTIVE_KEEP_READS="2",
                INQUIRY_ACTIVE_PREVIEW_CHARS="300")
    def test_active_settings_and_statistics(self):
        messages = transcript(0)
        for path in ("a", "b", "c"):
            messages.extend([
                {"role":"assistant", "tool_calls":[{"id":path, "function":{
                    "name":"read_file", "arguments":json.dumps({"path":path})}}]},
                {"role":"tool", "tool_call_id":path,
                 "content":json.dumps({"path":path, "content":path * 5000})}])
        prompt, info = prepare(messages)
        self.assertEqual(info["target"], 3200)
        self.assertEqual(info["threshold"], 0.55)
        self.assertEqual(prompt[-4:], messages[-4:])
        self.assertEqual(len(json.loads(prompt[3]["content"])["partial_preview"]["first"]), 150)
        metrics = RequestMetrics()
        metrics.record_attempt(SimpleNamespace(), {}, messages, prompt, preflight=info)
        stats = metrics.attempts[-1]
        self.assertEqual(stats["active_reads_compacted"], 1)
        self.assertEqual(stats["older_observations_compacted"], 0)
        self.assertEqual(stats["estimated_active_tokens_saved"], stats["estimated_tokens_saved"])
        self.assertIn("active reads compacted 1", metrics.token_summary())
        self.assertNotIn("aaaaa", str(metrics.as_dict()))
        with patch.dict(os.environ, INQUIRY_ACTIVE_PREVIEW_CHARS="0"):
            self.assertEqual(prepare(messages)[0], messages)
            with patch.dict(os.environ, INQUIRY_CONTEXT_LIMIT="1400"):
                history = transcript()
                self.assertNotEqual(prepare(history + messages[2:])[0][:len(history)], history)
        for key, value in (("KEEP_READS","0"), ("COMPACT_TARGET","0.7"), ("PREVIEW_CHARS","bad")):
            with patch.dict(os.environ, {"INQUIRY_ACTIVE_" + key:value}):
                self.assertIn("skipped", prepare(messages)[1])

    def test_search_only_pressure_and_context_retry(self):
        messages = transcript(0)
        for i in range(11):
            query = f"model variant {i}"
            row = dict(title="Model", url=f"https://example.org/{i}", snippet="data " * 1000)
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": str(i), "function": {
                    "name": "search_web", "arguments": json.dumps({"query": query})}}]},
                {"role": "tool", "tool_call_id": str(i), "content": json.dumps(
                    dict(status="ok", query=query, results=[row]))}])
        original = copy.deepcopy(messages)
        limit = ModelTokenLimitError("overflow", cause="context", prompt_tokens=34469,
                                     context_size=32768, max_tokens=4096)
        model = SimpleNamespace(respond=Mock(side_effect=[limit, ModelResponse([], "ok")]))
        context = RunContext(budget=TokenBudget())
        self.assertEqual(context.respond(model, messages).text, "ok")
        first, retry = [c.args[0] for c in model.respond.call_args_list]
        for prompt in (first, retry):
            self.assertEqual(prompt[-2:], original[-2:])
            data = json.loads(prompt[3]["content"])
            self.assertIn("partial_preview", data)
            self.assertEqual(data["results"][0]["url"], "https://example.org/0")
            self.assertEqual(data["query"], "model variant 0")
        self.assertLess(estimate_prompt(retry, model, True), estimate_prompt(first, model, True))
        self.assertEqual(context.recovery_calls, 1)
        self.assertEqual(messages, original)
        messages[3]["content"] = json.dumps({"status": "error", "error": "failed " * 500})
        self.assertEqual(prepare(messages)[0][3], messages[3])
        with patch.dict(os.environ, INQUIRY_ACTIVE_PREVIEW_CHARS="0"):
            self.assertEqual(prepare(messages)[0], messages)

    def test_overflow_tightens_active_reads_with_one_retry(self):
        messages = transcript(0)
        for path in ("a", "b"):
            messages.extend([
                {"role":"assistant", "tool_calls":[{"id":path, "function":{
                    "name":"read_file", "arguments":json.dumps({"path":path})}}]},
                {"role":"tool", "tool_call_id":path,
                 "content":json.dumps({"path":path, "content":path * 5000})}])
        saved = copy.deepcopy(messages)
        for window, cap in [(6000, 512), (1400, 128)]:
            events = []
            context = RunContext(budget=TokenBudget(), emit=lambda k, v: events.append((k,v)))
            metrics = RequestMetrics(warn=Mock())
            error = ModelTokenLimitError("overflow", cause="context", prompt_tokens=6200,
                                         context_size=window, max_tokens=200)
            model = SimpleNamespace(respond=Mock(side_effect=[error, ModelResponse([], "ok")]))
            with patch.dict(os.environ, INQUIRY_CONTEXT_LIMIT=str(window)):
                context.respond(model, messages, metrics=metrics)
            first, retry = [c.args[0] for c in model.respond.call_args_list]
            self.assertLess(estimate_prompt(retry, model, True), estimate_prompt(first, model, True))
            self.assertEqual(len(json.loads(retry[3]["content"])["partial_preview"]["first"]), cap//2)
            self.assertEqual(retry[-2:], saved[-2:])
            self.assertEqual(messages, saved)
            self.assertEqual((metrics.recoveries, context.recovery_calls), (1,1))
            self.assertEqual(events[0][1]["read_preview_chars"], cap)
            self.assertEqual(context.prepare_prompt(model, messages, True, False, {})[0], retry)

        for settings, batch in [({"INQUIRY_AUTO_COMPACT":"false"}, messages),
                                ({"INQUIRY_OBSERVATION_PREVIEW_CHARS":"0"}, messages),
                                ({}, messages[:-2])]:
            model = SimpleNamespace(respond=Mock(side_effect=error))
            with patch.dict(os.environ, settings), self.assertRaises(ModelTokenLimitError):
                RunContext(budget=TokenBudget()).respond(model, batch)
            self.assertEqual(model.respond.call_count, 1)

    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true", INQUIRY_WORKING_NOTE_MAX_CHARS="100")
    def test_working_note_suspension_is_per_request(self):
        from inquiry_loop.history_summaries import prepare_working_note

        os.environ.pop("INQUIRY_WORKING_NOTE_MAX_FAILURES", None)
        pages = [{"role": "tool", "content": json.dumps({"path": str(i), "content": "a"*5000})}
                 for i in range(6)]
        messages = [{"role": "user", "content": "Review"}, *pages]
        preview = {"first": "a"*300, "last": "b"*300, "omitted_characters": 4400}
        excerpt = {"content": json.dumps({"partial_preview": preview})}

        def request():
            context = RunContext()
            context.prepare_prompt = Mock(side_effect=lambda *args: args[-1].update({
                i-len(pages): (page, excerpt) for i, page in enumerate(pages)}))
            return context

        context = request()
        metrics = RequestMetrics(warn=Mock())
        model = SimpleNamespace(respond=Mock(side_effect=[
            RuntimeError("offline"), ModelResponse([], "Useful note. " * 20),
            ModelResponse([], ""), ModelTokenLimitError("limit", cause="output"),
            ModelResponse([], "Fresh request.")]))
        for failures in (1, 0, 1, 2):
            self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 1)
            self.assertEqual(context.working_note_failures, failures)
        for _ in range(3):
            self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 0)
        self.assertEqual(context.prepare_prompt.call_count, 4)
        self.assertEqual(model.respond.call_count, 4)
        self.assertEqual(sum("suspended" in c.args[0] for c in metrics.warn.call_args_list), 1)
        self.assertIn("1 generated, 3 fallback, 1 shortened, suspended", metrics.token_summary())
        self.assertEqual(metrics.as_dict()["attempts"][-1]["working_notes_suspended"], 2)
        self.assertEqual(prepare_working_note(model, request(), None, messages, "Review"), 1)

        for setting, limit in (("1", 1), ("3", 3), ("0", 2), ("bad", 2)):
            with patch.dict(os.environ, INQUIRY_WORKING_NOTE_MAX_FAILURES=setting):
                context = request()
                model = SimpleNamespace(respond=Mock(side_effect=RuntimeError("offline")))
                for _ in range(5):
                    prepare_working_note(model, context, None, messages, "Review")
                self.assertEqual(model.respond.call_count, limit)

    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true", INQUIRY_SUMMARY_MAX_TOKENS="256",
                INQUIRY_WORKING_NOTE_MAX_CHARS="768")
    def test_long_working_notes_keep_complete_sentences_without_another_call(self):
        from inquiry_loop.history_summaries import prepare_working_note

        page = {"role": "tool", "content": json.dumps({"path": "demo", "content": "a"*4000})}
        messages = [{"role": "user", "content": "Review"}, page, {"role": "tool"}]
        parts = {"first": "a"*512, "last": "b"*512, "omitted_characters": 2976}
        excerpt = {"content": json.dumps({"partial_preview": parts})}
        expected = "First finding. " + "x"*725 + "."
        for size in (1002, 1100, 1056):
            with self.subTest(size=size):
                note = (expected + " More details " + "z"*size)[:size]
                context = RunContext()
                context.prepare_prompt = lambda *args: args[-1].update({-2: (page, excerpt)})
                metrics = RequestMetrics(warn=Mock())
                model = SimpleNamespace(respond=Mock(return_value=ModelResponse([], note)))
                self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 1)
                model.respond.assert_called_once()
                content = context.working_notes[id(page)]
                self.assertLessEqual(len(content), len(excerpt["content"]))
                self.assertEqual(json.loads(content)["working_note_at_read_time_unverified"], expected)
                metrics.warn.assert_called_with(f"Working note shortened from {size:,} to 741 characters.")
                self.assertIn("1 generated, 0 fallback, 1 shortened", metrics.token_summary())
                self.assertNotIn(expected, str(metrics.attempts))

    def test_word_boundary_and_serialized_preview_limit(self):
        from inquiry_loop.history_summaries import _fit_working_note, _note_prefix

        self.assertEqual(_note_prefix("keep these words please", 16), "keep these words")
        self.assertEqual(_note_prefix("keep these words please", 10), "keep these")
        self.assertEqual(_note_prefix("No split. Next.", 9), "No split.")
        self.assertEqual(_note_prefix("longidentifier", 5), "")
        preview = {"partial_preview": {"first": "a"*170, "last": "b"*170, "omitted_characters": 1}}
        budget = len(json.dumps(preview))
        text = "Résumé " * 40
        content, kept = _fit_working_note(preview, budget, text.strip(), 768)
        self.assertLessEqual(len(content), budget)
        self.assertLess(kept, len(text.strip()))
        self.assertEqual(text[kept], " ")
        for key in ("first", "last"):
            self.assertGreaterEqual(len(json.loads(content)["partial_preview"][key]), 64)

    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true", INQUIRY_SUMMARY_MAX_TOKENS="256",
                INQUIRY_WORKING_NOTE_MAX_CHARS="768")
    def test_working_note_character_limit_and_preview_budget(self):
        from inquiry_loop.history_summaries import prepare_working_note

        page = {"role": "tool", "content": json.dumps({"path": "demo", "content": "source"*700})}
        messages = [{"role": "user", "content": "Review"}, page, {"role": "tool"}]
        for size, side, failure in [(538, 512, None), (546, 512, None), (768, 512, None),
                                    (769, 512, "maximum 768"), (538, 100, "preview budget")]:
            with self.subTest(size=size, side=side):
                preview = {"first": "a"*side, "last": "b"*side, "omitted_characters": 2000}
                excerpt = {"content": json.dumps({"partial_preview": preview})}
                context = RunContext()
                context.prepare_prompt = lambda *args: args[-1].update({-2: (page, excerpt)})
                metrics = RequestMetrics()
                model = SimpleNamespace(respond=Mock(return_value=ModelResponse([], "x"*size)))
                self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 1)
                call = model.respond.call_args
                self.assertIn("614 characters or fewer. Maximum 768", call.args[0][0]["content"])
                self.assertEqual(call.kwargs["output_limit"], 256)
                content = context.working_notes[id(page)]
                if failure:
                    self.assertIsNone(content)
                    self.assertIn(failure, metrics.attempts[-1]["working_note_fallback"])
                else:
                    self.assertLessEqual(len(content), len(excerpt["content"]))
                    self.assertEqual(json.loads(content)["working_note_at_read_time_unverified"], "x"*size)
        for limit in ("0", "-1", "invalid"):
            with patch.dict(os.environ, INQUIRY_WORKING_NOTE_MAX_CHARS=limit):
                model = Mock()
                self.assertEqual(prepare_working_note(model, RunContext(), None, messages, "Review"), 0)
                model.respond.assert_not_called()

    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true", INQUIRY_SUMMARY_MAX_TOKENS="192")
    def test_working_note_fallback_is_specific_and_redacted(self):
        from inquiry_loop.history_summaries import prepare_working_note

        os.environ.pop("INQUIRY_WORKING_NOTE_MAX_CHARS", None)
        page = {"role": "tool", "content": json.dumps({"path": "demo", "content": "private source"})}
        preview = {"partial_preview": {"first": "a"*64, "last": "b"*64, "omitted_characters": 100}}
        excerpt = {"content": json.dumps(preview)}
        messages = [{"role": "user", "content": "Review"}, page, {"role": "tool"}]
        wrapped = RuntimeError("private")
        wrapped.__cause__ = ConnectionError("private")
        for result, expected in [
            (wrapped, "connection failed"),
            (ModelTokenLimitError("private", cause="output"), "output limit reached (192 tokens)"),
            (ModelTokenLimitError("private", cause="context"), "context limit reached"),
            (ModelResponse([], "private", finish_reason="length"), "output limit reached (192 tokens)"),
            (ModelResponse([], "x"*501), "note too long (501 characters, maximum 500)"),
            (ModelResponse([], "private"), "note would exceed the file preview budget"),
            (ModelResponse([], "{}"), "response failed plain-text validation"),
            (ModelResponse([], ""), "empty response"),
            (ModelResponse([{}], ""), "model requested a tool"),
            (RuntimeError("private"), "model request failed"),
            (TimeoutError("private"), "request timed out"),
        ]:
            with self.subTest(expected=expected):
                context = RunContext()
                context.prepare_prompt = lambda *args: args[-1].update({-2: (page, excerpt)})
                metrics = RequestMetrics(warn=Mock())
                model = SimpleNamespace(respond=Mock(side_effect=[result]))
                self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 1)
                self.assertEqual(metrics.attempts[-1]["working_note_fallback"], expected)
                self.assertFalse(metrics.attempts[-1]["working_note_generated"])
                metrics.warn.assert_called_with(f"Working note unavailable ({expected}). Keeping the file preview.")
                self.assertNotIn("private", str(metrics.attempts))
                self.assertEqual(prepare_working_note(model, context, metrics, messages, "Review"), 0)

    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="true", INQUIRY_SUMMARY_MAX_TOKENS="128")
    def test_working_note_is_scoped_to_compacted_page_and_step_budget(self):
        from inquiry_loop.agent import run_agent

        def read(path):
            return ModelResponse([{"id": path, "function": {"name": "read_file",
                                  "arguments": json.dumps({"path": path})}}], "")

        for steps, note in [(5, ModelResponse([], "Parser lacks validation.")),
                            (5, read("unexpected")), (5, RuntimeError("offline")), (4, None)]:
            with self.subTest(steps=steps, note=note):
                responses = [read("a"), read("b")]
                if note is not None:
                    responses.append(note)
                responses.extend([read("c"), ModelResponse([], "Done.")])
                model = SimpleNamespace(respond=Mock(side_effect=responses))
                reader = Mock(side_effect=lambda path: {"path":path, "content":path * 5000})
                context = RunContext()
                metrics = RequestMetrics(warn=Mock())
                run_agent("Review parser", model, max_steps=steps, tools={"read_file":reader},
                          metrics=metrics, context=context, verbose=False)
                self.assertEqual(reader.call_count, 3)
                self.assertEqual(model.respond.call_count, steps)
                self.assertEqual(metrics.calls, steps)
                if note is not None:
                    self.assertIn("Working notes · 1 generated" if isinstance(note, ModelResponse) and not note.tool_calls
                                  else "Working notes · 0 generated, 1 fallback", metrics.token_summary())
                if note is not None:
                    call = model.respond.call_args_list[2]
                    self.assertEqual(call.kwargs, {"allow_tools":False, "output_limit":128})
                    self.assertEqual(json.loads(call.args[0][1]["content"])["source"], "a"*5000)
                for call in model.respond.call_args_list[-2:]:
                    page = json.loads(next(m["content"] for m in call.args[0] if m["role"] == "tool"))
                    self.assertIn("partial_preview", page)
                    self.assertEqual("Parser lacks validation." in str(page),
                                     isinstance(note, ModelResponse) and not note.tool_calls)
                self.assertNotIn("Parser lacks validation.", str(context.messages))
                self.assertIn("a"*5000, str(context.messages))

    def test_active_reads_under_pressure(self):
        messages = transcript(0)
        for name in ("first", "second", "last"):
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": name, "function": {
                    "name": "read_file", "arguments": json.dumps({"path": name})}}]},
                {"role": "tool", "tool_call_id": name, "content": json.dumps({
                    "path": name, "offset": 100, "next_offset": 5100, "content": name[0] * 5000})}])
        saved = copy.deepcopy(messages)
        selection = {}
        prompt, info = prepare_prompt(messages, None, allow_tools=True, continuation=False, selection=selection)
        self.assertLess(info["estimated_after"], info["estimated_before"])
        self.assertEqual(messages, saved)
        self.assertEqual(prompt[-2:], messages[-2:])
        for i in (3, 5):
            preview = json.loads(prompt[i]["content"])
            self.assertEqual(preview["next_offset"], 5100)
            self.assertEqual(preview["partial_preview"]["omitted_characters"], 3976)
            self.assertEqual(prompt[i]["tool_call_id"], messages[i]["tool_call_id"])
        retry, _ = prepare_prompt(messages + [{"role":"assistant"}, {"role":"user"}], None,
                                  allow_tools=False, continuation=True, selection=selection)
        self.assertEqual(retry[:-2], prompt)
        for settings in ({"INQUIRY_AUTO_COMPACT":"false"}, {"INQUIRY_CONTEXT_LIMIT":"32768"},
                         {"INQUIRY_OBSERVATION_PREVIEW_CHARS":"0"}):
            with patch.dict(os.environ, settings):
                self.assertEqual(prepare(messages)[0], saved)
        messages[2]["_replay_items"] = [{"type":"function_call", "call_id":"first"}]
        messages[5]["content"] = json.dumps({"error":"failed", "content":"x"*5000, "path":"second"})
        self.assertEqual(prepare(messages)[0], messages)

    def test_actual_count_triggers_earlier_compaction_only_in_same_request(self):
        messages = transcript(2)
        raw = estimate_prompt(messages, None, True)
        model = SimpleNamespace(respond=Mock(return_value=ModelResponse([], "ok", {"prompt_tokens": raw * 2})))
        context = RunContext()
        context.respond(model, messages)
        self.assertEqual(model.respond.call_args.args[0], messages)
        metrics = RequestMetrics()
        context.respond(model, messages, metrics=metrics)
        self.assertEqual(metrics.attempts[-1]["auto_compaction"]["estimated_before"], raw * 2)
        self.assertNotEqual(model.respond.call_args.args[0], messages)
        context.respond(model, messages, allow_tools=False)
        self.assertEqual(model.respond.call_args.args[0], messages)
        RunContext().respond(model, messages)
        self.assertEqual(model.respond.call_args.args[0], messages)

    def test_calibration_uses_raw_cost_and_ignores_unmatched_counts(self):
        from inquiry_loop.auto_compaction import observe_prompt
        messages = transcript(2)
        raw = estimate_prompt(messages, None, True)
        samples = {}
        for count in (raw * 8, raw * 2, None, -1, True):
            observe_prompt(samples, messages, None, True, {"prompt_tokens": count})
            self.assertEqual(samples[id(None), True], 2)
        observe_prompt(samples, messages, None, True, {"prompt_tokens": raw, "history_turns_omitted": 1})
        self.assertEqual(samples[id(None), True], 2)
        observe_prompt(samples, messages, None, True, {"prompt_tokens": raw // 2})
        self.assertEqual(samples[id(None), True], 1)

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
