import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx

from inquiry_loop.token_budget import TokenBudget
from inquiry_loop import agent, cli, research
from inquiry_loop.backends.llama_eng import LlamaModel, resolve_server
from inquiry_loop.cancellation import Cancellation, RequestCancelled
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import RunContext, RunStatus
from inquiry_loop.session_store import SessionStore


def completion(content=None, *, calls=None, finish="stop", prompt_tokens=10):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": finish, "message": {"content": content, "tool_calls": calls}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4},
        "timings": {"predicted_n": 4, "predicted_ms": 200},
    })


def context_error():
    return httpx.Response(400, json={"error": {"type": "exceed_context_size_error",
                                             "n_prompt_tokens": 8300, "n_ctx": 8192}})


@patch.dict('os.environ', INQUIRY_DEV_IMAGE='')
class LlamaTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.model_path = Path(directory, "model file.gguf")
        self.model_path.touch()
        self.db_path = Path(directory, "session.sqlite3")
        self.monitoring = {}
        self.replies = []
        self.completions = []
        self.vision = False
        self.input_modalities = ["text"]
        self.process = Mock()
        self.process.poll.return_value = None
        self.start_server = self.enterContext(patch(
            "inquiry_loop.backends.llama_eng.subprocess.Popen", return_value=self.process))
        self.enterContext(patch("inquiry_loop.backends.llama_eng.shutil.which", return_value="/bin/llama-server"))
        socket = self.enterContext(patch("inquiry_loop.backends.llama_eng.socket.socket"))
        socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 43123)
        self.enterContext(patch.dict(os.environ, {"LLAMA_ARG_HOST": "0.0.0.0"}, clear=True))
        self.enterContext(patch("dotenv.load_dotenv"))
        client = httpx.Client
        self.http_client = self.enterContext(patch("httpx.Client", side_effect=lambda **kwargs: client(
            **kwargs, transport=httpx.MockTransport(self.handle_request))))

    def handle_request(self, request):
        self.assertEqual(request.url.host, "127.0.0.1")
        startup = self.start_server.call_args
        secret = startup.kwargs["env"]["LLAMA_API_KEY"]
        self.assertEqual(request.headers["Authorization"], f"Bearer {secret}")
        command = startup.args[0]
        alias = command[command.index("--alias") + 1]
        if request.url.path in ("/slots", "/metrics"):
            return self.monitoring.get(request.url.path, httpx.Response(404))
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/props":
            return (httpx.Response(200, json={"modalities": {"vision": True}})
                    if self.vision else httpx.Response(404))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": alias, "architecture": {"input_modalities": self.input_modalities}},
            ]})
        self.assertEqual(request.url.path, "/v1/chat/completions")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], alias)
        self.completions.append(payload)
        return self.replies.pop(0)

    def test_summary_cap_only_applies_to_one_call(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=agent.TOOL_SCHEMAS)
        self.addCleanup(model.close)
        self.replies = [completion("Note."), completion("Answer.")]
        messages = [{"role": "user", "content": "Test"}]
        model.respond(messages, allow_tools=False, output_limit=192)
        model.respond(messages)
        self.assertEqual(self.completions[0]["max_tokens"], 192)
        self.assertNotIn("tools", self.completions[0])
        self.assertEqual(self.completions[1]["max_tokens"], model.max_tokens)
        self.assertIn("tools", self.completions[1])

    def test_cli_image_with_configured_projector(self):
        from PIL import Image

        projector = self.model_path.with_name("mmproj-F16.gguf")
        projector.touch()
        screenshot = self.model_path.with_name("screenshot.png")
        Image.new("RGB", (16, 16), "red").save(screenshot)
        self.vision = True
        self.replies = [completion("Red.")]
        settings = {"LLAMA_MODEL_PATH": str(self.model_path), "LLAMA_MMPROJ_PATH": str(projector)}
        with patch.dict(os.environ, settings), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--llm=llama", "--no-trace", "--image", str(screenshot), "What color?"]), 0)
        command = self.start_server.call_args.args[0]
        self.assertEqual(command[command.index("--mmproj") + 1], str(projector))
        content = next(item["content"] for item in self.completions[0]["messages"] if item["role"] == "user")
        self.assertEqual(content[0], {"type": "text", "text": "What color?"})
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("Red.", output.getvalue())

    def test_dashboard_keeps_recent_request_metrics_without_prompt_content(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        self.assertEqual(model.dashboard_snapshot()["engine"]["context"], model.max_context_tokens)
        self.assertEqual(model.dashboard_snapshot()["requests"], [])
        for tokens in range(1, 14):
            self.replies.append(completion("answer", prompt_tokens=tokens))
            model.respond([{"role": "user", "content": "private prompt"}])
        rows = model.dashboard_snapshot()["requests"]
        self.assertEqual([r["prompt_tokens"] for r in rows], list(range(13, 1, -1)))
        self.assertEqual(rows[0]["decode_tok_s"], 20)
        self.assertNotIn("private prompt", json.dumps(rows))

    def test_dashboard_live_slot_and_metrics_are_numeric_only(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        self.assertIn("--metrics", self.start_server.call_args.args[0])
        self.monitoring["/slots"] = httpx.Response(200, json=[{
            "is_processing": True, "next_token": [{"n_decoded": 23}], "n_prompt_tokens": 125,
            "prompt": "private", "generated": "private", "params": {"secret": "private"}}])
        self.monitoring["/metrics"] = httpx.Response(200, text="""# TYPE ignored
llamacpp:requests_deferred 2
llamacpp:prompt_tokens_total 1.5e2
llamacpp:prompt_seconds_total 0.5
llamacpp:tokens_predicted_total 50
llamacpp:tokens_predicted_seconds_total 2
llamacpp:n_tokens_max 350
llamacpp:spec_decode_num_draft_tokens_total 10
llamacpp:spec_decode_num_accepted_tokens_total 8
llamacpp:unknown private
""")
        snapshot = model.dashboard_snapshot()
        self.assertEqual(snapshot["live"], {"active": 1, "queued": 2, "state": "busy", "phase": "Generating",
                                            "generated": 23, "context_used": 125})
        self.assertEqual(snapshot["totals"], {"prompt_tokens": 150, "output_tokens": 50, "peak_context": 350,
                                              "prompt_tok_s": 300, "decode_tok_s": 25, "drafted": 10, "accepted": 8})
        self.assertNotIn("private", json.dumps(snapshot))
        self.monitoring["/slots"] = httpx.Response(200, json=[{"is_processing": False, "next_token": {"n_decoded": 23}}])
        self.monitoring["/metrics"] = httpx.Response(200, text="llamacpp:requests_deferred NaN")
        self.assertEqual(model.dashboard_snapshot()["live"], {"active": 0, "state": "idle"})

    def test_dashboard_partial_monitoring_and_prefill(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        body = completion("ok").json()
        body["timings"].update(prompt_n=3, cache_n=7, prompt_ms=15)
        self.replies.append(httpx.Response(200, json=body))
        model.respond([{"role": "user", "content": "prompt"}])
        self.monitoring["/slots"] = httpx.Response(200, text="invalid")
        self.monitoring["/metrics"] = httpx.Response(200, text="llamacpp:requests_processing 1")
        snapshot = model.dashboard_snapshot()
        self.assertEqual(snapshot["live"]["state"], "busy")
        row = snapshot["requests"][0]
        self.assertEqual(row["cached_tokens"], 7)
        self.assertEqual(row["prompt_tokens"], 10)
        self.assertEqual(row["prompt_tok_s"], 200)
        self.assertEqual(row["prompt_ms"], 15)

    def test_detects_image_input_from_model_architecture(self):
        self.input_modalities = ["text", "image"]
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        self.assertTrue(model.supports_vision)

    def test_audio_only_model_does_not_enable_image_attachments(self):
        self.input_modalities = ["text", "audio"]
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        self.assertFalse(model.supports_vision)

    def test_cached_projector_is_paired_only_when_unambiguous(self):
        snapshot = self.model_path.parent / "models--owner--model" / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        weights, projector = snapshot / "weights.gguf", snapshot / "mmproj-F16.gguf"
        weights.touch()
        projector.touch()
        (snapshot / "mmproj-F32.gguf").touch()
        model = LlamaModel(model_path=weights, tool_schemas=[])
        self.addCleanup(model.close)
        self.assertEqual(model.projector_path, projector)
        (snapshot / "mmproj-audio-Q8.gguf").touch()
        another = LlamaModel(model_path=weights, tool_schemas=[])
        self.addCleanup(another.close)
        self.assertIsNone(another.projector_path)

    def test_runs_cli_tool_call_and_passes_observation_back(self):
        self.replies = [completion(calls=[{
            "id": "call_directory", "type": "function",
            "function": {"name": "list_dir", "arguments": '{"path":"."}'},
        }], finish="tool_calls"), completion("Found example.txt.")]
        directory = Mock(return_value={"entries": ["example.txt"]})
        with patch.dict(agent.TOOLS, {"list_dir": directory}), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--llm=llama", "--no-trace", "--model-path", str(self.model_path),
                                       "List files"]), 0)
        directory.assert_called_once_with(path=".")
        first, second = self.completions
        self.assertEqual(first["tools"], agent.TOOL_SCHEMAS)
        self.assertEqual(second["messages"][-1], {"role": "tool", "tool_call_id": "call_directory",
                                                  "content": '{"entries": ["example.txt"]}'})
        self.assertIn("Found example.txt.", output.getvalue())
        self.assertIn("tokens per second = 20.00", output.getvalue())
        startup = self.start_server.call_args
        self.assertIn("--jinja", startup.args[0])
        self.assertNotIn("--reasoning-budget", startup.args[0])
        self.assertNotIn("LLAMA_ARG_HOST", startup.kwargs["env"])
        self.assertFalse(self.http_client.call_args.kwargs["trust_env"])
        self.process.terminate.assert_called_once()

    def test_interactive_research_enforce_omits_tools(self):
        answer = "Phoenix has a population estimate [S1]."
        self.replies = [completion('{"gap":"estimate year","query":"Phoenix census estimate year"}'),
                        completion(answer)]
        observation = {"status": "ok", "results": [
            {"title": "Census", "url": "https://example.org/census", "snippet": "A population estimate."},
        ]}
        search = Mock(return_value=observation)
        judge = Mock(configured=True)
        judge.judge.return_value = {"status": "ok", "label": "partial", "model": "jev-example",
                                   "probabilities": {"supported": 0.2, "partial": 0.8, "insufficient": 0}}
        run = research.run_research
        with (patch("builtins.input", side_effect=["/research enforce", "Population of Phoenix?", "/quit"]),
              patch("inquiry_loop.providers.jev_eng.JevClient", return_value=judge),
              patch.object(research, "run_research", side_effect=lambda *a, **k: run(*a, **k, search_fn=search)),
              patch.dict(os.environ, {"LLAMA_MODEL_PATH": str(self.model_path)}),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(["--llm=llama", "--no-trace", "--interactive"]), 0)
        self.assertIn(answer, output.getvalue())
        self.assertEqual([call.args[0] for call in search.call_args_list],
                         ["Population of Phoenix?", "Phoenix census estimate year"])
        for payload in self.completions:
            self.assertNotIn("tools", payload)
            self.assertNotIn("tool_choice", payload)

    def test_bad_completions_are_rejected_before_tool_execution(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=agent.TOOL_SCHEMAS)
        self.addCleanup(model.close)
        calls = [{"type": "function", "id": "call_bad",
                  "function": {"name": "list_dir", "arguments": "not JSON"}}]
        self.replies = [completion("Incomplete", finish="length"), completion(calls=calls, finish="tool_calls")]
        emit = Mock()
        with self.assertRaisesRegex(ValueError, "output or context limit"):
            RunContext(emit=emit).respond(model, [])
        emit.assert_called_once_with("model_token_limit", {
            "cause": "unknown", "response_kind": "text",
            "prompt_tokens": 10, "completion_tokens": 4, "max_tokens": 2048, "context_size": 8192,
        })
        with self.assertRaisesRegex(ValueError, "No tool was executed"):
            model.respond([])

    def test_context_retry_keeps_current_tool_results_and_saved_history(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=agent.TOOL_SCHEMAS)
        self.addCleanup(model.close)
        older = [{"role": "user", "content": "old request"}, {"role": "assistant", "content": "old reply"}]
        recent = [{"role": "user", "content": "recent request"}, {"role": "assistant", "content": "recent reply"}]
        context = RunContext(previous_messages=[*older, *recent])
        calls = [
            completion(calls=[{"id": name, "type": "function",
                               "function": {"name": "list_dir", "arguments": '{"path":"."}'}}],
                       finish="tool_calls")
            for name in ("first", "second")
        ]
        self.replies = [calls[0], context_error(), calls[1], completion("Finished.")]
        directory = Mock(return_value={"entries": ["example.txt"]})
        metrics = RequestMetrics()
        with patch.dict(agent.TOOLS, {"list_dir": directory}):
            answer = agent.run_agent("current request", model, verbose=False, context=context, metrics=metrics)
        original, rejected, retried, final = [entry["messages"] for entry in self.completions]
        self.assertIn(older[0], original)
        self.assertIn(older[0], rejected)
        self.assertEqual(retried, rejected[:1] + rejected[3:])
        self.assertEqual(final[:-2], retried)
        self.assertEqual(retried[-1]["tool_call_id"], "first")
        self.assertEqual(final[-1]["tool_call_id"], "second")
        self.assertEqual(directory.call_count, 2)
        self.assertEqual(context.messages[:4], [*older, *recent])
        self.assertEqual(context.status, RunStatus.COMPLETED)
        self.assertEqual(answer, "Finished.")
        self.assertEqual(metrics.history_turns_omitted, 1)
        self.assertEqual(metrics.calls, 4)
        self.assertEqual(metrics.recoveries, 1)
        self.assertEqual(metrics.attempts[1]["cause"], "context")

    def test_truncated_tool_retries_once_with_tools_and_no_fragments(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=agent.TOOL_SCHEMAS)
        self.addCleanup(model.close)
        call = {"type": "function", "id": "dir", "function": {"name": "list_dir", "arguments": "{}"}}
        self.replies = [completion(calls=[{"id": "discarded-id"}], finish="length"),
                        completion(calls=[call], finish="tool_calls"), completion("Done.")]
        directory = Mock(return_value={"entries": []})
        result = agent.run_agent("List", model, tools={"list_dir": directory}, verbose=False,
                                 context=RunContext(budget=TokenBudget()))
        self.assertEqual(result, "Done.")
        directory.assert_called_once()
        self.assertIn("tools", self.completions[1])
        self.assertNotIn("discarded-id", str(self.completions))
        self.assertEqual(len(self.completions), 3)

    def test_llama_length_then_continuation_does_not_restart_server(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=agent.TOOL_SCHEMAS)
        self.addCleanup(model.close)
        self.replies = [completion("The answer is ", finish="length"), completion("four.")]
        result = agent.run_agent("Assess", model, verbose=False, context=RunContext(budget=TokenBudget()))
        self.assertEqual(result, "The answer is four.")
        first, retry = self.completions
        self.assertIn("tools", first)
        self.assertNotIn("tools", retry)
        self.start_server.assert_called_once()

    def test_shared_policy_replaces_legacy_retries_even_on_repeated_overflow(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        old = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "reply"}]
        current = [{"role": "user", "content": "latest"}]
        for allowance in (0, 1):
            self.completions.clear()
            self.replies = [context_error(), context_error(), completion("unexpected")]
            metrics = RequestMetrics()
            context = RunContext(budget=TokenBudget(retries=allowance))
            with self.assertRaisesRegex(ValueError, "smaller file range"):
                context.respond(model, old + old + current, metrics=metrics)
            self.assertEqual(len(self.completions), 1 + allowance)
            self.assertEqual(metrics.calls, 1 + allowance)
            self.assertEqual(metrics.recoveries, allowance)
            self.assertEqual(metrics.history_turns_omitted, 2 * allowance)
            if allowance:
                self.assertEqual(self.completions[1]["messages"], current)

    def test_context_retry_stops_when_the_current_request_does_not_fit(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        self.replies = [context_error(), context_error()]
        messages = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "old reply"},
                    {"role": "user", "content": "current"}]
        with self.assertRaisesRegex(ValueError, "current request and its tool results") as failure:
            model.respond(messages)
        self.assertEqual(failure.exception.token_usage, {
            "prompt_tokens": 8300, "completion_tokens": None, "max_tokens": 2048, "context_size": 8192,
        })
        self.assertEqual(self.completions[-1]["messages"], messages[-1:])

    def test_context_filled_generation_is_retried_but_unrelated_http_400_is_not(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        messages = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "old reply"},
                    {"role": "user", "content": "current"}]
        self.replies = [
            completion("Partial", finish="length", prompt_tokens=model.max_context_tokens - 4),
            completion("Complete."),
            httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "Invalid template."}}),
        ]
        self.assertEqual(model.respond(messages).text, "Complete.")
        self.assertEqual(self.completions[1]["messages"], messages[-1:])
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            model.respond(messages)
        self.assertEqual(len(self.completions), 3)
        self.assertEqual(self.completions[-1]["messages"], messages)

    def test_unified_cli_uses_serve_with_or_without_explicit_path(self):
        for configured in (None, "~/bin/llama"):
            with self.subTest(configured=configured):
                settings = {"LLAMA_SERVER": configured} if configured else {}
                executable = str(Path("~/bin/llama").expanduser())
                paths = {"llama": executable, executable: executable}
                with (patch.dict(os.environ, settings),
                      patch("inquiry_loop.backends.llama_eng.shutil.which", side_effect=paths.get) as which):
                    model = LlamaModel(model_path=self.model_path, tool_schemas=[])
                    model.close()
                self.assertEqual(self.start_server.call_args.args[0][:3], [executable, "serve", "--model"])
                if configured:
                    which.assert_called_once_with(executable)
                else:
                    self.assertEqual([call.args for call in which.call_args_list], [("llama-server",), ("llama",)])

    def test_unified_cli_symlink_prefers_sibling_standalone_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build = root / "build"
            build.mkdir()
            unified = build / "llama"
            standalone = build / "llama-server"
            unified.touch()
            standalone.touch()
            standalone.chmod(0o755)
            link = root / "bin" / "llama"
            link.parent.mkdir()
            link.symlink_to(unified)
            with (patch.dict(os.environ, {"LLAMA_SERVER": str(link)}),
                  patch("inquiry_loop.backends.llama_eng.shutil.which", return_value=str(link))):
                _, binary = resolve_server(self.model_path)
            self.assertEqual(binary, str(standalone.resolve()))

    def test_llama_args_are_split_and_forwarded_to_server(self):
        examples = (
            "--moe-cache-fit",
            "-cmoe",
            "-cmoe --moe-cache-fit",
            "-cmoe --moe-cache-mib 2048",
            "-cmoe --moe-cache-mib 4096",
        )
        for arguments in examples:
            with self.subTest(arguments=arguments), patch.dict(os.environ, {"LLAMA_ARGS": arguments}):
                model = LlamaModel(model_path=self.model_path, tool_schemas=[])
                model.close()
                command = self.start_server.call_args.args[0]
                self.assertEqual(command[1:1 + len(arguments.split())], arguments.split())

    def test_invalid_llama_args_quoting_fails_before_startup(self):
        with patch.dict(os.environ, {"LLAMA_ARGS": "--moe-cache-fit '"}):
            with self.assertRaisesRegex(ValueError, "LLAMA_ARGS contains invalid shell-style quoting"):
                LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.start_server.assert_not_called()

    def test_status_displays_gguf_path_and_resume_uses_resolved_identity(self):
        blob = self.model_path.with_name("cached-blob-hash")
        self.model_path.rename(blob)
        self.model_path.symlink_to(blob)
        self.replies = [completion("I will remember Juniper."), completion("Juniper.")]
        arguments = ["--llm=llama", "--db", str(self.db_path)]
        with (patch.dict(os.environ, {"LLAMA_MODEL_PATH": str(self.model_path), "LLAMA_REASONING_BUDGET": "1024"}),
              patch("builtins.input", side_effect=["/status", "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            self.assertEqual(cli.main(arguments + ["Remember Juniper"]), 0)
            with contextlib.closing(SessionStore(self.db_path)) as store:
                session, = store.list_sessions()
                run, = store.runs(session["id"])
                started = store.events(run["id"])[0]
                self.assertEqual(json.loads(started["payload_json"])["settings"]["reasoning_budget"], 1024)
            self.assertEqual(cli.main(arguments + ["--resume", session["id"], "--interactive", "What did I say?"]), 0)
        for startup in self.start_server.call_args_list:
            command = startup.args[0]
            self.assertEqual(command[command.index("--reasoning-budget") + 1], "1024")
        first, second = self.completions
        self.assertNotEqual(first["model"], second["model"])
        self.assertEqual(session["model"], str(blob.resolve()))
        self.assertIn(f"Engine: llama\nModel: {self.model_path}", output.getvalue())
        self.assertNotIn(f"Model: {blob.resolve()}", output.getvalue())
        self.assertEqual(second["messages"][1:], [
            {"role": "user", "content": "Remember Juniper"},
            {"role": "assistant", "content": "I will remember Juniper."},
            {"role": "user", "content": "What did I say?"},
        ])

    def test_reasoning_budget_supports_zero_and_unrestricted(self):
        for budget in ("0", "-1"):
            with self.subTest(budget=budget), patch.dict(os.environ, {"LLAMA_REASONING_BUDGET": budget}):
                LlamaModel(model_path=self.model_path, tool_schemas=[]).close()
                command = self.start_server.call_args.args[0]
                self.assertEqual(command[command.index("--reasoning-budget") + 1], budget)

    def test_invalid_reasoning_budget_fails_before_server_launch(self):
        for budget in ("-2", "invalid"):
            with self.subTest(budget=budget), patch.dict(os.environ, {"LLAMA_REASONING_BUDGET": budget}):
                with self.assertRaisesRegex(ValueError, "LLAMA_REASONING_BUDGET must be"):
                    LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.start_server.assert_not_called()

    def test_failed_start_terminates_process_and_closes_http_client(self):
        self.enterContext(patch.object(LlamaModel, "_wait_until_ready", side_effect=RuntimeError("startup failed")))
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.process.terminate.assert_called_once()
        self.process.wait.assert_called_once_with(timeout=5)

    def test_cancel_kills_private_server_and_next_prompt_reloads(self):
        model = LlamaModel(model_path=self.model_path, tool_schemas=[])
        self.addCleanup(model.close)
        cancellation = Cancellation()

        def interrupted(payload):
            self.assertTrue(cancellation.cancel())
            self.process.poll.return_value = -9
            raise RuntimeError("Connection closed.")

        with patch.object(model, "_complete", side_effect=interrupted):
            with self.assertRaises(RequestCancelled):
                model.respond([], cancellation=cancellation)
        self.process.kill.assert_called_once_with()
        self.assertIsNone(model._process)
        self.assertIsNone(model._client)

        self.process.poll.return_value = None
        self.replies = [completion("Next answer")]
        self.assertEqual(model.respond([]).text, "Next answer")
        self.assertEqual(self.start_server.call_count, 2)
