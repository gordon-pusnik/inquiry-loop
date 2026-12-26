"""Strata adapter tests with SDK doubles; no network, API keys, or GPU needed."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.token_budget import TokenBudget
from inquiry_loop import agent, cli
from inquiry_loop.backends.strata_eng import StrataModel, _base_url
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import ModelTokenLimitError, RunContext, accepts_images


def completion(text="done", calls=None, finish=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=finish or ("tool_calls" if calls else "stop"),
        message=SimpleNamespace(content=text, tool_calls=calls))])


def tool_call(name, args, call_id="call_test"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name=name, arguments=json.dumps(args)))


class APIError(Exception):
    pass


class APIConnectionError(APIError):
    pass


class APITimeoutError(APIConnectionError):
    pass


class APIStatusError(APIError):
    def __init__(self, code):
        self.status_code = code
        self.body = {"error": {"message": "context overflow"}}


@patch.dict('os.environ', INQUIRY_DEV_IMAGE='')
class StrataTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="gyro-s")])
        self.client.chat.completions.create.return_value = completion()
        self.sdk = SimpleNamespace(
            OpenAI=Mock(return_value=self.client), APIError=APIError,
            APIConnectionError=APIConnectionError, APITimeoutError=APITimeoutError,
            APIStatusError=APIStatusError,
        )
        self.httpx = SimpleNamespace(Client=Mock())
        self.dotenv = SimpleNamespace(load_dotenv=Mock(), dotenv_values=Mock(return_value={}))
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        modules = patch.dict(sys.modules, {"openai": self.sdk, "httpx": self.httpx, "dotenv": self.dotenv})
        modules.start()
        self.addCleanup(modules.stop)

    def make_model(self, **options):
        model = StrataModel(tool_schemas=agent.TOOL_SCHEMAS, **options)
        self.addCleanup(model.close)
        return model

    def test_summary_cap_only_applies_to_one_call(self):
        model = self.make_model(max_tokens=4096, enable_thinking=True)
        messages = [{"role": "user", "content": "Test"}]
        model.respond(messages, allow_tools=False, output_limit=192)
        model.respond(messages)
        note, answer = self.client.chat.completions.create.call_args_list
        self.assertEqual(note.kwargs["max_tokens"], 192)
        self.assertFalse(note.kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("tools", note.kwargs)
        self.assertEqual(answer.kwargs["max_tokens"], 4096)
        self.assertTrue(answer.kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])

    def test_defaults_discover_model_and_isolate_cloud_settings(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "cloud-secret", "OPENAI_BASE_URL": "https://cloud.invalid/v1",
                                     "OPENAI_ORG_ID": "cloud-org", "OPENAI_PROJECT_ID": "cloud-project"}):
            model = self.make_model()
        self.assertEqual(model.model, "gyro-s")
        self.assertEqual(model.max_tokens, 2048)
        model.respond([])
        self.assertEqual(self.client.chat.completions.create.call_args.kwargs["max_tokens"], 2048)
        options = self.sdk.OpenAI.call_args.kwargs
        self.assertEqual(options["base_url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(options["api_key"], "strata-local")
        self.assertEqual(options["organization"], "")
        self.assertEqual(options["project"], "")
        self.assertEqual(options["max_retries"], 0)
        self.httpx.Client.assert_called_once_with(trust_env=False)
        self.client.models.list.assert_called_once()

    def test_environment_configuration_and_explicit_override(self):
        settings = {"STRATA_BASE_URL": "http://localhost:9000", "STRATA_MODEL": "configured",
                    "STRATA_API_KEY": "local-key", "STRATA_TIMEOUT": "90",
                    "STRATA_MAX_TOKENS": "256", "STRATA_THINKING": "true"}
        with patch.dict(os.environ, settings):
            model = self.make_model(base_url="http://127.0.0.1:9100/v1/", model="override")
        self.assertEqual(tuple(model.respond([])), ([], "done"))
        options = self.sdk.OpenAI.call_args.kwargs
        self.assertEqual(options["base_url"], "http://127.0.0.1:9100/v1")
        self.assertEqual(options["api_key"], "local-key")
        request = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "override")
        self.assertEqual(request["max_tokens"], 256)
        self.assertTrue(request["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(model.timeout, 90)
        self.client.models.list.assert_called_once_with(timeout=2)
        self.assertEqual(_base_url(settings["STRATA_BASE_URL"]), "http://localhost:9000/v1")

    def test_image_capability_belongs_to_selected_model(self):
        self.client.models.list.return_value = SimpleNamespace(data=[
            SimpleNamespace(id="vision", architecture={"input_modalities": ["text", "image"]}),
            SimpleNamespace(id="text", architecture={"input_modalities": ["text"]}),
        ])
        self.assertTrue(accepts_images(self.make_model(model="vision")))
        self.assertFalse(accepts_images(self.make_model(model="text")))

    def test_configured_image_model_works_without_discovery_metadata(self):
        self.client.models.list.side_effect = APIStatusError(404)
        with patch.dict(os.environ, {"STRATA_VISION_MODELS": "other, gyro-s"}):
            self.assertTrue(accepts_images(self.make_model(model="gyro-s")))
            self.client.models.list.assert_not_called()
            self.assertFalse(accepts_images(self.make_model(model="gyro-s-text")))

    def test_interactive_cli_lists_and_selects_models_at_the_startup_endpoint(self):
        self.client.models.list.return_value = SimpleNamespace(data=[
            SimpleNamespace(id="other"), SimpleNamespace(id="Gyro-S"), SimpleNamespace(id="Gyro-S"),
        ])
        settings = {"STRATA_BASE_URL": "http://strata.example:8080/v1",
                    "STRATA_MODEL": "configured", "STRATA_API_KEY": "strata-key"}
        output = io.StringIO()
        with patch.dict(os.environ, settings), contextlib.redirect_stdout(output), patch(
                "builtins.input", side_effect=["/chat", "/models strata gyro", "/model 1", "hello", "/quit"]):
            result = cli.main(["--no-trace", "--llm=strata", "-i", "--base-url=http://override.example:9000/v1"])
        self.assertEqual(result, 0)
        self.assertIn("1. Gyro-S", output.getvalue())
        self.assertNotIn("\n2. ", output.getvalue())
        self.assertIn("Model: Gyro-S @ http://override.example:9000/v1", output.getvalue())
        self.assertIn("done", output.getvalue())
        self.assertEqual(self.client.chat.completions.create.call_args.kwargs["model"], "Gyro-S")
        for call in self.sdk.OpenAI.call_args_list:
            self.assertEqual(call.kwargs["base_url"], "http://override.example:9000/v1")
            self.assertEqual(call.kwargs["api_key"], "strata-key")

    def test_reports_native_decode_timings_and_clears_old_stats(self):
        response = completion()
        response.timings = {"predicted_n": 23, "predicted_ms": 2000, "predicted_per_second": 12}
        self.client.chat.completions.create.return_value = response
        model = self.make_model(model="gyro-s")
        model.respond([])
        self.assertEqual(model.last_stats, {
            "completion_tokens": None, "generation_tokens": 23, "generation_seconds": 2, "generation_tps": 12})
        self.client.chat.completions.create.return_value = completion()
        model.respond([])
        self.assertEqual(model.last_stats, {})

    def test_model_discovery_empty_ambiguous_and_invalid(self):
        for data, message in (([], "no models"), ([SimpleNamespace(id="one"), SimpleNamespace(id="two")], "multiple models"),
                              (None, "invalid model list")):
            self.client.models.list.return_value = SimpleNamespace(data=data)
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, message):
                self.make_model()
            self.client.close.assert_called()

    def test_two_tool_turns_with_real_files_and_native_transcript(self):
        requests = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.txt"
            path.write_text("The test value is 42.")
            replies = iter([
                completion(None, [tool_call("list_dir", {"path": directory}, "c1")]),
                completion(None, [tool_call("read_file", {"path": str(path)}, "c2")]),
                completion("The test value is 42."),
            ])

            def respond(**kwargs):
                requests.append(copy.deepcopy(kwargs))
                return next(replies)

            self.client.chat.completions.create.side_effect = respond
            model = self.make_model(model="gyro-s")
            self.assertEqual(agent.run_agent("List then read", model, verbose=False), "The test value is 42.")
        self.assertEqual(json.loads(requests[1]["messages"][-1]["content"])["entries"], ["example.txt"])
        last = requests[2]["messages"][-1]
        self.assertEqual(last["tool_call_id"], "c2")
        self.assertEqual(json.loads(last["content"])["content"], "The test value is 42.")
        self.assertEqual(requests[0]["tools"], agent.TOOL_SCHEMAS)
        self.assertEqual(requests[0]["tool_choice"], "auto")
        self.assertFalse(requests[0]["parallel_tool_calls"])
        self.assertFalse(requests[0]["stream"])
        self.assertFalse(requests[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"])

    def test_http_failures_are_actionable_and_not_retried(self):
        model = self.make_model(model="gyro-s")
        for status, message in ((401, "authentication"), (403, "authentication"), (404, "not found"),
                                (400, "context overflow"), (500, "HTTP 500")):
            self.client.chat.completions.create.reset_mock()
            self.client.chat.completions.create.side_effect = APIStatusError(status)
            with self.subTest(status=status), self.assertRaisesRegex(ValueError if status == 400 else RuntimeError, message):
                model.respond([])
            self.client.chat.completions.create.assert_called_once()

    def test_http_error_logs_server_code_and_detail_without_request_content(self):
        model = self.make_model(model="gyro-s")
        error = APIStatusError(502)
        error.body = {"error": {"message": "Gemma returned an incomplete tool call.",
                                 "code": "invalid_tool_call", "type": "server_error"}}
        self.client.chat.completions.create.side_effect = error
        with self.assertLogs("inquiry_loop.backends.strata_eng", level="WARNING") as captured:
            with self.assertRaisesRegex(RuntimeError, "HTTP 502 \\(invalid_tool_call\\).*incomplete tool call"):
                model.respond([{"role": "user", "content": "private prompt text"}])
        self.assertIn("HTTP 502 (invalid_tool_call)", captured.output[0])
        self.assertIn("incomplete tool call", captured.output[0])
        self.assertNotIn("private prompt text", captured.output[0])

    def test_discovery_connection_and_timeout_failures(self):
        for error, message in ((APIConnectionError("offline"), "Cannot connect"),
                               (APITimeoutError("slow"), "timed out")):
            self.client.models.list.side_effect = error
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, message):
                self.make_model()

    def test_confirmed_overflow_compacts_once_and_keeps_active_image_and_tool_result(self):
        model = self.make_model(max_tokens=4096, timeout=15)
        create = self.client.chat.completions.create
        create.side_effect = [APIStatusError(400), completion("done")]
        system = {"role": "system", "content": "stay"}
        old = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "reply"}]
        active = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image"}}]},
                  {"role": "assistant", "tool_calls": [{"id": "t"}]},
                  {"role": "tool", "tool_call_id": "t", "content": "result"}]
        metrics = RequestMetrics()
        context = RunContext(budget=TokenBudget())
        messages = [system, *old, *active]
        result = context.respond(model, messages, metrics=metrics)
        first, retry = [call.kwargs for call in create.call_args_list]
        self.assertEqual(first["messages"], [system, *old, *active])
        self.assertEqual(retry["messages"], [system, *active])
        self.assertEqual(retry["max_tokens"], 4096)
        self.assertEqual(retry["tools"], first["tools"])
        self.assertTrue(0 < retry["timeout"] <= 15)
        self.assertEqual(result.text, "done")
        self.assertEqual(metrics.calls, 2)
        self.assertEqual(metrics.recoveries, 1)
        self.assertEqual(metrics.history_turns_omitted, 1)
        self.assertIsNone(metrics.attempts[-1]["context_size"])

    def test_cli_opt_in_merges_one_answer_and_reports_incomplete_exit_code(self):
        for finish, expected_code in (("stop", 0), ("length", 2)):
            self.client.chat.completions.create.side_effect = [
                completion("Visible prefix ", finish="length"), completion("ending.", finish=finish)]
            with (patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true"}),
                  contextlib.redirect_stdout(io.StringIO()) as output):
                self.assertEqual(cli.main(["--no-trace", "--llm=strata", "assess"]), expected_code)
            self.assertEqual(output.getvalue().count("Visible prefix ending."), 1)
            self.assertIn("recoveries 1", output.getvalue())
            self.assertEqual("Incomplete answer" in output.getvalue(), expected_code == 2)

    def test_length_with_explicit_refusal_never_retries(self):
        reply = completion(None, [tool_call("list_dir", {})], "length")
        reply.choices[0].message.refusal = "Declined"
        create = self.client.chat.completions.create
        create.return_value = reply
        with self.assertRaisesRegex(ValueError, "refused"):
            agent.run_agent("Inspect", self.make_model(), context=RunContext(budget=TokenBudget()), verbose=False)
        create.assert_called_once()

    def test_discard_complete_sibling_and_malformed_fragment_before_retry(self):
        model = self.make_model(max_tokens=4096)
        complete = tool_call("write_file", {"path": "discarded", "content": "private"}, "sibling")
        broken = tool_call("write_file", {}, "broken")
        broken.function.arguments = '{"path":"unfinished'
        small = tool_call("read_file", {"path": "draft", "limit": 120}, "small")
        create = self.client.chat.completions.create
        create.side_effect = [completion("Private fragment", [complete, broken], "length"),
                              completion(None, [small]), completion("Read the excerpt.")]
        events = []
        context = RunContext(budget=TokenBudget(), emit=lambda kind, data: events.append((kind, data)))
        write, read = Mock(), Mock(return_value={"content": "excerpt"})
        answer = agent.run_agent("Inspect", model, context=context, verbose=False,
                                 tools={"write_file": write, "read_file": read})
        self.assertEqual(answer, "Read the excerpt.")
        write.assert_not_called()
        read.assert_called_once_with(path="draft", limit=120)
        first, retry, final = [item.kwargs for item in create.call_args_list]
        self.assertEqual(first["tools"], retry["tools"])
        self.assertEqual(retry["max_tokens"], 4096)
        self.assertFalse(retry["parallel_tool_calls"])
        self.assertIn("one smaller operation", retry["messages"][0]["content"])
        for secret in ("private", "unfinished", "sibling", "Private fragment"):
            self.assertNotIn(secret, str([events, retry, final, context.messages]))

    def test_unknown_4096_stop_requests_brief_answer_and_hides_reasoning(self):
        model = self.make_model(max_tokens=4096)
        reply = completion(None, finish="length")
        reply.choices[0].message.reasoning_content = "private thought"
        reply.usage = SimpleNamespace(prompt_tokens=13951, completion_tokens=4096,
                                      completion_tokens_details=SimpleNamespace(reasoning_tokens=4096))
        create = self.client.chat.completions.create
        create.side_effect = [reply, completion("Brief result")]
        events = []
        context = RunContext(budget=TokenBudget(), emit=lambda name, data: events.append((name, data)))
        metrics = RequestMetrics()
        result = agent.run_agent("Assess", model, context=context, metrics=metrics, verbose=False)
        self.assertEqual(result, "Brief result")
        first, second = [call.kwargs for call in create.call_args_list]
        self.assertIn("tools", first)
        self.assertNotIn("tools", second)
        self.assertIn("brief final answer", second["messages"][0]["content"])
        self.assertEqual(second["max_tokens"], 4096)
        self.assertLessEqual(second["timeout"], model.timeout)
        self.assertNotIn("private thought", str([events, second, context.messages]))
        self.assertEqual(metrics.attempts[0]["reasoning_tokens"], 4096)
        self.assertEqual(metrics.attempts[0]["response_kind"], "unknown")
        self.assertEqual(metrics.recoveries, 1)

    def test_empty_continuation_preserves_labelled_prefix(self):
        model = self.make_model()
        self.client.chat.completions.create.side_effect = [completion("Visible prefix", finish="length"),
                                                          completion("")]
        context = RunContext(budget=TokenBudget())
        result = agent.run_agent("Assess", model, context=context, verbose=False)
        self.assertIn("Incomplete answer", result)
        self.assertIn("Visible prefix", result)
        self.assertEqual(context.messages, [])

    def test_reported_output_stop_does_not_trigger_context_retry(self):
        model = self.make_model(max_tokens=4096)
        reply = completion("fragment", finish="length")
        reply.usage = SimpleNamespace(prompt_tokens=14105, completion_tokens=4096)
        create = self.client.chat.completions.create
        create.return_value = reply
        context = RunContext(budget=TokenBudget())
        messages = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "latest"}]
        with self.assertRaises(ModelTokenLimitError) as failure:
            context.respond(model, messages)
        self.assertEqual(failure.exception.cause, "output")
        create.assert_called_once()

    @patch.dict("os.environ", INQUIRY_CONTEXT_LIMIT="5000", INQUIRY_COMPACT_THRESHOLD="0.8")
    def test_token_limits_report_counts_without_partial_content(self):
        model = self.make_model(max_tokens=4096)
        action = Mock()
        call = tool_call("write_file", {"path": "unused", "content": "secret argument"})
        for text, calls, kind in (("secret text", None, "text"), (None, [call], "tool_call"),
                                  ("secret text", [call], "mixed"), ("<think>secret", None, "unknown")):
            reply = completion(text, calls, "length")
            reply.usage = SimpleNamespace(prompt_tokens=350, completion_tokens=4096)
            self.client.chat.completions.create.return_value = reply
            metrics = RequestMetrics()
            events = []
            context = RunContext(emit=lambda name, data: events.append((name, data)))
            with (self.subTest(kind=kind), patch.dict(agent.TOOLS, {"write_file": action}),
                  self.assertRaises(ModelTokenLimitError) as caught):
                agent.run_agent("test", model, metrics=metrics, context=context, verbose=False)
            self.assertEqual(caught.exception.partial_text, text if kind == "text" else None)
            self.assertEqual(metrics.calls, 1)
            self.assertEqual(metrics.recoveries, 0)
            name, data = events[-1]
            self.assertEqual(name, "model_token_limit")
            self.assertEqual(data["response_kind"], kind)
            self.assertEqual(data["cause"], "output")
            self.assertIn("prompt 350 · generated 4096 · output cap 4096", data["summary"])
            self.assertIn("4,446 / 5,000 (88.9% of configured limit)", data["summary"])
            self.assertIn("High context usage", data["summary"])
            self.assertIsNone(data["context_size"])
            self.assertNotIn("secret", json.dumps([events, metrics.as_dict(), str(caught.exception)]))
            action.assert_not_called()

    def test_missing_usage_cli_does_not_assume_cap_was_generated(self):
        self.client.chat.completions.create.return_value = completion("private fragment", finish="length")
        with (patch.dict(os.environ, {"STRATA_MAX_TOKENS": "4096"}),
              contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO()) as errors,
              self.assertRaises(SystemExit)):
            cli.main(["--no-trace", "--llm=strata", "test"])
        self.assertIn("generated unknown · output cap 4096", output.getvalue())
        self.assertIn("limit type unknown", output.getvalue())
        self.assertNotIn("private fragment", output.getvalue() + errors.getvalue())
        self.client.chat.completions.create.assert_called_once()

    def test_reject_partial_empty_or_malformed_completions(self):
        model = self.make_model(model="gyro-s")
        self.client.chat.completions.create.return_value = completion("unfinished assessment", [tool_call("write_file", {"path": "unused", "content": "partial"})], finish="length")
        with self.assertRaisesRegex(ValueError, r"2048 tokens.*no tool calls.*shorter"):
            model.respond([])
        invalid_call = tool_call("read_file", {})
        invalid_call.function.arguments = "{"
        for reply in (completion(finish="length"), completion(finish="content_filter"),
                      completion(""), SimpleNamespace(choices=[]), completion(None, [invalid_call]),
                      completion(None, [tool_call("list_dir", [])]),
                      completion(None, [tool_call("list_dir", {}), tool_call("read_file", {})]),
                      completion("text", finish="tool_calls"),
                      SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)])):
            self.client.chat.completions.create.return_value = reply
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                model.respond([])

    def test_invalid_configuration(self):
        for url in ("ftp://localhost/v1", "http://name:secret@localhost/v1", "http://localhost/v1?key=secret",
                    "http://localhost/v1/models", "http://localhost:invalid/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _base_url(url)
        for options in ({"timeout": 0}, {"timeout": float("nan")}, {"max_tokens": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.make_model(model="gyro-s", **options)

    def test_cli_factory_and_strata_only_options(self):
        with patch("inquiry_loop.backends.strata_eng.StrataModel") as backend:
            self.assertIs(agent.create_model("strata", base_url="http://localhost:9000/v1", model="gyro-s"), backend.return_value)
            backend.assert_called_once_with(tool_schemas=agent.TOOL_SCHEMAS, base_url="http://localhost:9000/v1", model="gyro-s")
        with patch("inquiry_loop.cli.create_model") as factory, patch("inquiry_loop.cli.run_agent", return_value="done"), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.main(["--no-trace", "--llm=strata", "--base-url=http://localhost:9000/v1", "--model=gyro-s", "hello"])
            factory.assert_called_once_with("strata", stub=False, model_path=None,
                                            base_url="http://localhost:9000/v1", model="gyro-s")
            factory.return_value.close.assert_called_once()
        for argv in (["--llm=openai", "--base-url=http://localhost/v1"], ["--llm=airllm", "--model=gyro-s"],
                     ["--llm=strata", "--model-path=/model"], ["--llm=strata", "--stub", "--model=gyro-s"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(argv)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
