"""Offline MoE Engine discovery, generation, dashboard and session tests."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx

from inquiry_loop import actions, engine
from inquiry_loop.backends import moe_eng
from inquiry_loop.response_types import ModelTokenLimitError


class MoeTests(unittest.TestCase):
    @patch.dict(os.environ, MOE_GEMMA_THINKING="true", MOE_GEMMA_THINKING_BUDGET="",
                MOE_MAX_TOKENS="4096", MOE_GEMMA_MAX_TOKENS="8192")
    def test_gemma_continues_visible_review_without_thinking(self):
        from inquiry_loop.response_types import RunContext
        from inquiry_loop.token_budget import TokenBudget
        name = "gemma-4-26b-a4b-it-mlx-4bit-moe"
        calls = []

        def serve(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": name, "supports_thinking": True,
                                                           "max_output_tokens": 8192}]})
            calls.append(json.loads(request.content))
            first = len(calls) == 1
            return httpx.Response(200, json={"choices": [{"finish_reason": "length" if first else "stop",
                "message": {"role": "assistant", "content": "Review found" if first else " one issue."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 8192 if first else 3}})

        with patch.object(self, "respond", serve):
            model = moe_eng.MoeModel(tool_schemas=[], model=name)
            self.addCleanup(model.close)
            result = RunContext(budget=TokenBudget()).respond(
                model, [{"role": "user", "content": "Review core"}], answer_mode="code")
        self.assertEqual(result.text, "Review found one issue.")
        self.assertEqual([c["max_tokens"] for c in calls], [8192, 8192])
        self.assertEqual([c["chat_template_kwargs"] for c in calls],
                         [{"enable_thinking": True, "thinking_budget": 2048}, {"enable_thinking": False}])
        self.assertNotIn("tools", calls[1])

    @patch.dict(os.environ, MOE_GEMMA_THINKING="false")
    def test_gemma_unchanged_write_keeps_declarations_but_blocks_repeat(self):
        from inquiry_loop import agent
        from inquiry_loop.web.workspace import workspace_tools
        from unittest.mock import Mock

        name = "gemma-4-26b-a4b-it-mlx-4bit-moe"
        calls = []
        source = "fn main() {}"
        def serve(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": name}]})
            body = json.loads(request.content)
            calls.append(body)
            if len(calls) < 4:
                self.assertEqual(body["tools"], calls[0]["tools"])
                tool = "read_file" if len(calls) == 1 else "write_file"
                args = {"path": "demo.rs"}
                if tool == "write_file":
                    args["content"] = source if len(calls) == 2 else "unsafe replacement"
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": str(len(calls)), "type": "function",
                     "function": {"name": tool, "arguments": json.dumps(args)}}]}
            else:
                message = {"role": "assistant", "content": "Unresolved"}
            return httpx.Response(200, json={"choices": [{"message": message,
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}]})

        with patch.object(self, "respond", serve), TemporaryDirectory() as folder:
            path = Path(folder) / "demo.rs"
            path.write_text(source)
            tools = workspace_tools(Path(folder))
            writer = tools["write_file"] = Mock(wraps=tools["write_file"])
            model = moe_eng.MoeModel(tool_schemas=agent.TOOL_SCHEMAS, model=name)
            self.addCleanup(model.close)
            agent.run_agent("Fix Rust warnings", model, tools=tools, verbose=False)
            self.assertIn("Only these tools", calls[2]["messages"][0]["content"])
            writer.assert_called_once()
            self.assertEqual(path.read_text(), source)

    @patch.dict(os.environ, MOE_GEMMA_THINKING="true", MOE_MAX_TOKENS="4096")
    def test_gemma_thinking_requires_support_and_respects_worker_cap(self):
        name = "gemma-4-26b-a4b-it-mlx-4bit-moe"
        row = {"id":name}
        calls = []
        def serve(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data":[row]})
            body = json.loads(request.content)
            calls.append((body["chat_template_kwargs"]["enable_thinking"], body["max_tokens"]))
            return httpx.Response(200, json={"choices":[{"finish_reason":"stop",
                "message":{"role":"assistant","content":"ok"}}]})
        with patch.object(self, "respond", serve):
            with self.assertRaisesRegex(ValueError, "gateway"):
                moe_eng.MoeModel(tool_schemas=[], model=name)
            row.update(supports_thinking=True, max_output_tokens=2048)
            model = moe_eng.MoeModel(tool_schemas=[], model=name)
            self.addCleanup(model.close)
            messages = [{"role":"user","content":"hi"}]
            model.respond(messages)
            model.respond(messages, allow_tools=False, output_limit=128)
            self.assertEqual(calls, [(True, 2048), (False, 128)])
        other = moe_eng.MoeModel(tool_schemas=[], model="Qwen-m9")
        self.addCleanup(other.close)
        self.assertFalse(other.enable_thinking)
        self.assertEqual(other.max_tokens, 4096)

    @patch.dict(os.environ, MOE_GEMMA_THINKING="true", MOE_MAX_TOKENS="4096")
    def test_gemma_invalid_tool_retry_disables_thinking_only_for_retry(self):
        from inquiry_loop import agent
        from inquiry_loop.response_types import RunContext
        from inquiry_loop.token_budget import TokenBudget

        name = "gemma-4-26b-a4b-it-mlx-4bit-moe"
        calls = []

        def serve(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": name, "supports_thinking": True,
                                                          "max_output_tokens": 2048}]})
            body = json.loads(request.content)
            calls.append((body["chat_template_kwargs"]["enable_thinking"], body["max_tokens"]))
            if len(calls) == 1:
                return httpx.Response(502, json={"error": {"code": "invalid_tool_call",
                                                          "message": "Incomplete tool call"}})
            message = {"role": "assistant", "content": "Done"}
            if len(calls) == 2:
                self.assertEqual({t["function"]["name"] for t in body["tools"]}, {"list_dir", "read_file"})
                self.assertIn("one short list_dir", body["messages"][0]["content"])
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "inspect", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]}
            if len(calls) == 3:
                self.assertIn("write_file", [t["function"]["name"] for t in body["tools"]])
            return httpx.Response(200, json={"choices": [{"message": message,
                "finish_reason": "tool_calls" if len(calls) == 2 else "stop"}]})

        with patch.object(self, "respond", serve), self.assertNoLogs("inquiry_loop.backends.strata_eng", level="WARNING"):
            model = moe_eng.MoeModel(tool_schemas=agent.TOOL_SCHEMAS, model=name)
            self.addCleanup(model.close)
            agent.run_agent("Complete the Capstone", model, context=RunContext(budget=TokenBudget()),
                            tools={"list_dir": lambda: {"entries": []}}, verbose=False)
        self.assertEqual(calls, [(True, 2048), (False, 2048), (True, 2048)])

    @patch.dict(os.environ, MOE_MAX_TOKENS="4096")
    def test_qwen_length_stop_with_raw_tool_markup_after_successful_write(self):
        from inquiry_loop import agent
        from inquiry_loop.request_metrics import RequestMetrics
        from inquiry_loop.response_types import RunContext, RunStatus
        from inquiry_loop.token_budget import TokenBudget
        from inquiry_loop.web.workspace import workspace_tools

        original = self.respond
        requests = []
        fragment = '<tool_call>{"name":"write_file","arguments":{"path":"main.py","content":"discard me'
        def serve(request):
            if request.url.path == "/v1/models":
                return original(request)
            requests.append(json.loads(request.content))
            if len(requests) == 2:
                return httpx.Response(200, json={
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": fragment}}],
                    "usage": {"prompt_tokens": 5592, "completion_tokens": 4096}})
            if len(requests) == 4:
                return original(request)
            name, args = (("write_file", {"path": "main.py", "content": "saved"}) if len(requests) == 1
                          else ("read_file", {"path": "main.py", "numbered": True}))
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": str(len(requests)), "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]}
            return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": message}]})

        with TemporaryDirectory() as root, patch.object(self, "respond", serve):
            model = moe_eng.MoeModel(tool_schemas=agent.TOOL_SCHEMAS)
            self.addCleanup(model.close)
            context = RunContext(budget=TokenBudget(retries=2))
            metrics = RequestMetrics()
            agent.run_agent("Recreate the sample", model, tools=workspace_tools(Path(root)),
                            context=context, metrics=metrics, verbose=False)
            self.assertEqual((Path(root) / "main.py").read_text(), "saved")
            self.assertEqual(context.status, RunStatus.COMPLETED)
            self.assertEqual(metrics.attempts[1]["response_kind"], "tool_call")
            self.assertEqual(metrics.recoveries, 1)
            self.assertIn("one smaller operation", requests[2]["messages"][0]["content"])
            self.assertEqual({t["function"]["name"] for t in requests[2]["tools"]},
                             {"list_dir", "read_file", "search_file"})
            self.assertIn("write_file", [t["function"]["name"] for t in requests[3]["tools"]])
            self.assertNotIn("discard me", str([requests, context.messages, metrics.attempts]))

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true")
    def test_qwen_history_does_not_demonstrate_placeholder_writes(self):
        from inquiry_loop.prompt_usage import compact_observations

        messages = [{"role": "user", "content": "Create tests"}]
        marker = "[Previous write completed (1024 bytes); original content omitted from prompt.]"
        for i, content in enumerate((marker, "x" * 3047, marker, "real code")):
            path = f"test_{i}.py"
            args = json.dumps({"path": path, "content": content})
            result = {"error": "No change made"} if i == 2 else {"path": path, "bytes_written": len(content)}
            messages.extend([{"role": "assistant", "content": "", "tool_calls": [
                {"id": str(i), "type": "function", "function": {"name": "write_file", "arguments": args}}]},
                {"role": "tool", "tool_call_id": str(i), "content": json.dumps(result)}])
        model = engine.create_model("moe")
        self.addCleanup(model.close)
        compact = compact_observations(messages)
        original = json.dumps(compact)
        with patch.object(self, "respond", wraps=self.respond) as gateway:
            model.respond(compact)
        sent = json.loads(gateway.call_args.args[0].content)["messages"]
        self.assertEqual(json.dumps(compact), original)
        self.assertNotIn("Previous write completed", str(sent))
        self.assertIn("3047", str(sent))
        self.assertIn("No change made", str(sent))
        self.assertIn("test_0.py", str(sent))
        self.assertEqual(sent[-2:], messages[-2:])
        self.assertEqual([m["role"] for m in sent].count("tool"), 1)

    def test_qwen_placeholder_receipt_examples_removed_from_prompt(self):
        from inquiry_loop.backends.moe_eng import _qwen_write_history
        marker = "[Previous write completed (1024 bytes); original content omitted from prompt.]"
        action = {"role": "assistant", "tool_calls": [{
            "id": "blocked", "type": "function", "function": {
                "name": "write_file", "arguments": json.dumps({"path": "test_cli.py", "content": marker})}}]}
        result = {"role": "tool", "tool_call_id": "blocked",
                  "content": json.dumps({"error": "history placeholder was not file content"})}
        prompt = _qwen_write_history([{"role": "user", "content": "Create tests"}, action, result])
        self.assertNotIn(marker, str(prompt))
        self.assertNotIn("tool_calls", str(prompt))
        echoed = {"role": "tool", "content": json.dumps({"stderr": "Traceback\n    " + marker,
                                                          "content": "1: " + marker})}
        clean = _qwen_write_history([echoed])
        self.assertNotIn(marker, str(clean))
        self.assertIn("Traceback", str(clean))
        self.assertIn(marker, str(echoed))

    def test_qwen_malformed_call_after_reads_requests_short_json_operation(self):
        from inquiry_loop import agent
        from inquiry_loop.response_types import RunContext
        from inquiry_loop.token_budget import TokenBudget

        original = self.respond
        calls = []

        def serve(request):
            if request.url.path == "/v1/models":
                return original(request)
            calls.append(json.loads(request.content))
            if len(calls) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "inspect", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]}
                return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": message}]})
            if len(calls) == 2:
                return httpx.Response(502, json={"error": {"code": "invalid_tool_call",
                                                          "message": "Malformed tool call"}})
            return original(request)

        with patch.object(self, "respond", serve), self.assertNoLogs("inquiry_loop.backends.strata_eng", level="WARNING"):
            model = moe_eng.MoeModel(tool_schemas=agent.TOOL_SCHEMAS)
            self.addCleanup(model.close)
            agent.run_agent("Inspect tests", model, context=RunContext(budget=TokenBudget()),
                            tools={"list_dir": lambda: {"entries": []}}, verbose=False)
        self.assertEqual(len(calls), 3)
        self.assertIn("at most 25 lines", calls[2]["messages"][0]["content"])
        self.assertIn('"arguments":{', calls[2]["messages"][0]["content"])
        self.assertNotIn("at most 25 lines", calls[1]["messages"][0]["content"])

    def test_malformed_tool_rejection_is_distinct_from_other_gateway_errors(self):
        from inquiry_loop.response_types import InvalidToolCallError
        model = engine.create_model("moe")
        self.addCleanup(model.close)
        for code in ("invalid_tool_call", "other_error"):
            error = httpx.Response(502, json={"error":{"code":code, "message":"Rejected"}})
            logs = self.assertNoLogs if code == "invalid_tool_call" else self.assertLogs
            with patch.object(self, "respond", return_value=error), logs(level="WARNING"):
                with self.assertRaises(RuntimeError) as caught:
                    model.respond([{"role":"user","content":"fix"}])
                self.assertIn("HTTP 502", str(caught.exception))
                self.assertEqual(isinstance(caught.exception, InvalidToolCallError), code == "invalid_tool_call")

    @patch.dict(os.environ, MOE_MAX_TOKENS="4096")
    def test_inkling_inventory_retry_and_decode_metrics(self):
        from inquiry_loop.request_metrics import RequestMetrics
        from inquiry_loop.response_types import RunContext
        from inquiry_loop.token_budget import TokenBudget

        name = "inkling-2-mini-mlx-8bit-moe"
        tools = [{"type": "function", "function": {"name": "list_dir", "description": "List directory entries"}}]
        calls = []

        def serve(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": name, "max_output_tokens": 2048}]})
            calls.append(json.loads(request.content))
            limited = always_limit or len(calls) == 1
            count = calls[-1]["max_tokens"] if limited else 8
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "length" if limited else "stop",
                             "message": {"role": "assistant", "content": "" if limited else "list_dir"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": count},
                "timings": {"predicted_n": count, "predicted_ms": count * 1000 / 16 if limited else 1000}})

        with patch.object(self, "respond", serve):
            model = moe_eng.MoeModel(tool_schemas=tools, model=name)
            self.addCleanup(model.close)
            always_limit = False
            self.assertEqual(model.max_tokens, 2048)
            original = [{"role": "system", "content": "Call one tool at a time."},
                        {"role": "user", "content": "What tools do you have available?"}]
            metrics = RequestMetrics()
            result = RunContext(budget=TokenBudget()).respond(model, original, answer_mode="code", metrics=metrics)
            self.assertEqual(result.text, "list_dir")
            self.assertEqual(original[-1]["content"], "What tools do you have available?")
            self.assertEqual(len(calls[0]["messages"]), 1)
            self.assertEqual(len(calls), 2)
            for call in calls:
                self.assertNotIn("tools", call)
                self.assertEqual(call["max_tokens"], 128)
                self.assertIn("list_dir", call["messages"][-1]["content"])
            self.assertIn("List directory entries", calls[1]["messages"][-1]["content"])
            self.assertEqual(metrics.measured_calls, 2)
            self.assertEqual(metrics.attempts[0]["cause"], "output")
            self.assertAlmostEqual(metrics.as_dict()["tokens_per_second"], 136 / 9)
            for question in ("List tools", "List your tools and read README.md", "What tools are in this folder?"):
                model.respond([{"role": "user", "content": question}])
                self.assertEqual(calls[-1]["tools"], tools)
            model.respond(original, allow_tools=False)
            self.assertEqual(calls[-1]["messages"], original)
            self.assertNotIn("tools", calls[-1])

            always_limit = True
            metrics = RequestMetrics()
            context = RunContext(budget=TokenBudget())
            context.respond(model, [{"role": "user", "content": "Explain this code"}],
                            answer_mode="code", metrics=metrics)
            self.assertEqual([call["max_tokens"] for call in calls[-2:]], [2048, 2048])
            self.assertEqual(context.status.value, "incomplete")
            self.assertEqual(metrics.measured_calls, 2)
            self.assertEqual(metrics.as_dict()["tokens_per_second"], 16)
            self.assertIn("16.00", metrics.summary(273.45, "moe"))

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "STRATA_MODEL":"different", "STRATA_API_KEY":"not-for-moe",
            "STRATA_BASE_URL":"http://strata.invalid/v1","STRATA_THINKING":"true",
            "MOE_BASE_URL":"", "MOE_API_KEY":"", "MOE_MODEL":"", "MOE_TIMEOUT":"600",
            "MOE_CONTEXT_SIZE":"",
            "MOE_MAX_TOKENS":"2048", "PYTHON_DOTENV_DISABLED":"1"}))
        original = moe_eng._client
        def client(url, timeout, key, http_client=None):
            return original(url, timeout, key, httpx.Client(transport=httpx.MockTransport(lambda request: self.respond(request))))
        self.enterContext(patch.object(moe_eng,"_client",client))

    def respond(self, request):
        self.assertEqual(request.headers["authorization"],"Bearer moe-local")
        self.assertEqual(request.url.port, getattr(self, "expected_port", 8091))
        if request.url.path == "/v1/models":
            return httpx.Response(200,json={"data":[{"id":"Qwen-m9","context_length":32768}]})
        if request.url.path == "/metrics":
            self.assertEqual(request.url.params["json"],"1")
            return httpx.Response(200,json={"backend":"strata","conversation_cache":{"hits":4}})
        self.assertEqual(request.url.path,"/v1/chat/completions")
        body=json.loads(request.content)
        self.assertEqual(body["model"],"Qwen-m9")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        if body["messages"][0]["content"]=="overflow":
            return httpx.Response(400,json={"error":{"code":"context_length_exceeded",
                "n_prompt_tokens":32760,"n_ctx":32768,"message":"context overflow"}})
        return httpx.Response(200,json={"choices":[{"finish_reason":"stop",
            "message":{"role":"assistant","content":"yes"}}],
            "timings":{"cache_n":79,"prompt_ms":23,"predicted_per_second":42},
            "usage":{"prompt_tokens":100,"completion_tokens":3}})

    def test_discovery_and_chat(self):
        self.assertEqual(actions.model_entries(["moe","QW"])[0].selector,"Qwen-m9")
        model=engine.create_model("moe")
        self.addCleanup(model.close)
        self.assertEqual(model.max_context_tokens,32768)
        self.assertEqual(model.timeout,600)
        self.assertEqual(actions._model_identity(model,"moe"),"Qwen-m9 @ http://127.0.0.1:8091/v1")
        response=model.respond([{"role":"user","content":"hi"}])
        self.assertEqual(response.text,"yes")
        self.assertEqual(response.stats["cached_tokens"],79)
        with self.assertRaises(ModelTokenLimitError) as cm:
            model.respond([{"role":"user","content":"overflow"}])
        self.assertEqual(cm.exception.token_usage["context_size"],32768)

    def test_context_size_override_and_validation(self):
        with patch.dict(os.environ, {"MOE_CONTEXT_SIZE":"16384"}):
            model = moe_eng.MoeModel(tool_schemas=[])
            self.addCleanup(model.close)
            self.assertEqual(model.max_context_tokens, 16384)
        for value in ("0", "-1", "many"):
            with self.subTest(value=value), patch.dict(os.environ, {"MOE_CONTEXT_SIZE":value}):
                with self.assertRaisesRegex(ValueError, "MOE_CONTEXT_SIZE must be a positive integer"):
                    moe_eng.MoeModel(tool_schemas=[])

    @patch.dict(os.environ, MOE_BASE_URL="http://127.0.0.1:18091/v1")
    @patch("inquiry_loop.paths.WINDOWS", True)
    def test_windows_forwarded_chat_reconnect_and_dashboard(self):
        try:
            from fastapi.testclient import TestClient
            from inquiry_loop.web.app import create_app
        except ImportError:
            self.skipTest("Requires web dependencies")

        self.expected_port = 18091
        origin = "http://127.0.0.1:8765"
        with TestClient(create_app(backend="stub", db=None), base_url=origin) as client:
            client.get("/").raise_for_status()

            def command(text, *, failed=False):
                key = str(uuid4())
                client.post("/api/commands", headers={"Origin": origin},
                            json={"id": key, "text": text}).raise_for_status()
                events = client.get(f"/api/commands/{key}/events").raise_for_status().text
                self.assertEqual('"kind": "error"' in events, failed, events)
                return events

            self.assertIn("Offline stub reply.", command("offline"))
            command("/models moe")
            command("/model 1")
            self.assertIn("yes", command("first prompt"))
            self.assertEqual(client.get("/api/dashboard").json()["conversation_cache"]["hits"], 4)
            with patch.object(self, "respond", side_effect=httpx.ConnectError("tunnel down")):
                command("while disconnected", failed=True)
            self.assertIn("yes", command("after reconnect"))

    def test_web_selection_and_dashboard(self):
        try:
            from fastapi.testclient import TestClient
            from inquiry_loop.web.app import create_app
        except ImportError:
            self.skipTest("Requires web dependencies")
        origin="http://127.0.0.1:8765"
        with TemporaryDirectory() as d, TestClient(create_app(backend="stub",workspace=Path(d),
                db=Path(d)/"temp.sqlite3"),base_url=origin) as client:
            self.assertIn('value="moe"',client.get("/").text)
            def command(text):
                key=str(uuid4())
                r=client.post("/api/commands",headers={"Origin":origin},json={"id":key,"text":text})
                self.assertEqual(r.status_code,202)
                events=client.get(f"/api/commands/{key}/events").text
                self.assertNotIn('"kind": "error"',events)
                return client.get("/api/state").json()["state"]
            command("/models moe")
            self.assertEqual(command("/model 1")["backend"],"moe")
            data=client.get("/api/dashboard").json()
            self.assertEqual(data["backend"],"moe")
            self.assertEqual(data["conversation_cache"]["hits"],4)
            session=command("hi")["session"]
            self.assertTrue(session)
            command("/model stub")
            self.assertEqual(command("/resume "+session)["backend"],"moe")

    def test_catalog_active_default_and_numbered_selection(self):
        rows = [{"id":"qwen4", "active":True}, {"id":"qwen3", "active":False}]
        def catalog(request):
            return httpx.Response(200, json={"data":rows})
        with patch.object(self, "respond", catalog):
            entries = actions.model_entries(["moe"])
            self.assertEqual([r.selector for r in entries], ["qwen3", "qwen4"])
            for selector, expected in ((None,"qwen4"), (actions.numbered_model("1", entries).selector,"qwen3")):
                model = moe_eng.MoeModel(tool_schemas=[], model=selector)
                self.addCleanup(model.close)
                self.assertEqual(model.model, expected)
            rows[1]["active"] = True
            with self.assertRaises(ValueError):
                moe_eng.MoeModel(tool_schemas=[])

    def test_moe_reply_reservation(self):
        os.environ.pop("MOE_MAX_TOKENS")
        model = engine.create_model("moe")
        self.addCleanup(model.close)
        self.assertEqual(model.max_tokens, 8192)
        requests = []
        normal = self.respond

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if body["max_tokens"] > 7404:
                return httpx.Response(400, json={"error": {"code": "context_length_exceeded",
                    "message": "context overflow", "n_prompt_tokens": 25364, "n_ctx": 32768}})
            return normal(request)

        with patch.object(self, "respond", respond):
            result = model.respond([{"role":"user","content":"long"}])
            self.assertEqual([r["max_tokens"] for r in requests], [8192, 7404])
            self.assertEqual(requests[1], {**requests[0], "max_tokens":7404})
            self.assertEqual(result.stats["max_tokens"], 7404)
            self.assertEqual(model.max_tokens, 8192)
            model.respond([{"role":"user","content":"small"}], allow_tools=False, output_limit=96)
            self.assertEqual(requests[-1]["max_tokens"], 96)
            self.assertNotIn("tools", requests[-1])

    def test_moe_no_repeat_after_partial_tool_or_invalid_budget(self):
        model = engine.create_model("moe")
        self.addCleanup(model.close)
        for prompt in (None, 32768, 32769, 25364, "partial", 32760):
            requests = []

            def respond(request):
                requests.append(json.loads(request.content)["max_tokens"])
                if prompt == "partial":
                    return httpx.Response(200, json={"choices":[{"finish_reason":"length",
                        "message":{"role":"assistant","tool_calls":[{"id":"a","type":"function",
                            "function":{"name":"lookup","arguments":"{"}}]}}],
                        "usage":{"prompt_tokens":25364,"completion_tokens":2048}})
                return httpx.Response(400, json={"error":{"code":"context_length_exceeded",
                    "message":"context overflow","n_prompt_tokens":prompt,"n_ctx":32768}})

            with self.subTest(prompt=prompt), patch.object(self,"respond",respond):
                with self.assertRaises(ModelTokenLimitError):
                    model.respond([{"role":"user","content":"test"}])
                self.assertEqual(requests, [2048,8] if prompt == 32760 else [2048])
