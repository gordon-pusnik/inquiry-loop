"""Local browser API coverage with deterministic inference and temporary state."""

from contextlib import closing
from functools import partial
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

try:
    from fastapi.testclient import TestClient
except ImportError:
    raise unittest.SkipTest("Install requirements-web.txt to test the browser interface.") from None

from inquiry_loop import research
from inquiry_loop.response_types import ModelResponse, ModelTokenLimitError
from inquiry_loop.session_store import SessionStore
from inquiry_loop.web.app import create_app
from inquiry_loop.web.workspace import workspace_tools

ORIGIN = "http://127.0.0.1:8765"


def updates(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: {}"]


class WebTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = scratch / "workspace"
        self.workspace.mkdir()
        (self.workspace / "agent.py").write_text("fixture = True\n")
        self.db = scratch / "web.sqlite3"
        self.client = self.open_client(db=self.db)

    def open_client(self, **options):
        app = create_app(workspace=self.workspace, **options)
        client = self.enterContext(TestClient(app, base_url=ORIGIN))
        self.assertEqual(client.get("/").status_code, 200)
        return client

    def post(self, text, identifier=None, *, client=None, confirm=False):
        client = client if client is not None else self.client
        identifier = identifier or str(uuid4())
        response = client.post("/api/commands", json={"id": identifier, "text": text, "confirm_delete": confirm},
                               headers={"Origin": ORIGIN})
        return identifier, response

    def run_command(self, text, *, client=None, confirm=False):
        client = client if client is not None else self.client
        identifier, response = self.post(text, client=client, confirm=confirm)
        self.assertEqual(response.status_code, 202, response.text)
        stream = client.get(f"/api/commands/{identifier}/events")
        self.assertIn("event: done", stream.text)
        return updates(stream)

    def state(self, client=None):
        return (client if client is not None else self.client).get("/api/state").json()["state"]

    def test_assets_and_same_origin_protection(self):
        page = self.client.get("/").text
        self.assertIn("Model library", page)
        self.assertIn('rel="icon" type="image/png" sizes="64x64" href="/assets/favicon.png"', page)
        favicon = self.client.get("/assets/favicon.png")
        self.assertEqual(favicon.status_code, 200)
        self.assertEqual(favicon.headers["content-type"], "image/png")
        self.assertTrue(favicon.content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(self.client.get("/assets/app.js").status_code, 200)
        self.assertEqual(self.client.get("/api/state", headers={"Host": "example.test:8765"}).status_code, 403)
        self.assertEqual(self.client.post("/api/commands", headers={"Origin": "https://example.test"}).status_code, 403)
        with TestClient(create_app(db=None), base_url=ORIGIN) as stranger:
            self.assertEqual(stranger.get("/api/state").status_code, 403)

    def test_conversation_scroll_contains_activity_and_keeps_composer_outside(self):
        page = self.client.get("/").text
        inside, outside = page.split('id="conversation-scroll"', 1)[1].split("      </section>", 1)
        self.assertIn('tabindex="0"', inside)
        self.assertIn('id="thread"', inside)
        self.assertIn('id="thinking-status" class="thinking-status" role="status" hidden', inside)
        self.assertIn('id="results"', inside)
        self.assertNotIn('id="composer"', inside)
        self.assertIn('id="composer"', outside)

    def test_tool_call_toggle_is_present_and_targets_activity_entries(self):
        page = self.client.get("/").text
        self.assertIn('id="show-tool-calls" type="checkbox"', page)
        self.assertIn("Show tool calls", page)
        styles = self.client.get("/assets/style.css").text
        self.assertIn(".results.hide-tool-calls > .tool-call { display: none; }", styles)

    @unittest.skipUnless(shutil.which("node"), "Node is needed for the browser script test.")
    def test_tool_call_toggle_restores_and_saves_browser_preference(self):
        script = Path(__file__).with_name("web_tool_calls.mjs")
        result = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_web_code_mode_saves_an_edit_only_inside_the_workspace(self):
        path = self.workspace / "draft.txt"
        path.write_text("Keep this. Change this.\n")
        outside = self.workspace.parent / "outside.txt"
        outside.write_text("Change this.\n")
        calls = [
            {"id": str(index), "function": {"name": "write_file", "arguments": json.dumps({
                "path": name, "old_text": "Change this.", "content": "Edited.",
            })}}
            for index, name in enumerate(("draft.txt", "../outside.txt"), 1)
        ]
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([calls[0]], ""), ModelResponse([calls[1]], ""), ModelResponse([], "Saved the draft."),
        ]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=None, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Edit the draft", client=client)
        self.assertEqual(path.read_text(), "Keep this. Edited.\n")
        self.assertEqual(outside.read_text(), "Change this.\n")
        saved, blocked = [event["payload"]["observation"] for event in events if event["kind"] == "tool_result"]
        self.assertEqual(saved["bytes_written"], len(path.read_bytes()))
        self.assertIn("inside the workspace", blocked["error"])

    def test_private_lan_requires_authentication_and_same_origin(self):
        host = "192.168.250.142"
        lan_origin = f"http://{host}:8765"
        password = "a dedicated fixture password"
        credentials = ("inquiry", password)
        app = create_app(db=None, lan_host=host, lan_password=password)
        with TestClient(app, base_url=lan_origin, client=("192.168.250.20", 50000)) as client:
            challenge = client.get("/")
            self.assertEqual(challenge.status_code, 401)
            self.assertTrue(challenge.headers["www-authenticate"].startswith("Basic "))
            self.assertNotIn("set-cookie", challenge.headers)
            self.assertEqual(client.get("/api/state", auth=("inquiry", "wrong")).status_code, 401)
            self.assertEqual(client.get("/", auth=credentials).status_code, 200)
            self.assertEqual(client.get("/api/state").status_code, 401)
            payload = {"id": str(uuid4()), "text": "LAN chat"}
            self.assertEqual(client.post("/api/commands", json=payload, auth=credentials,
                                         headers={"Origin": ORIGIN}).status_code, 403)
            self.assertEqual(client.get("/", auth=credentials, headers={"Host": "elsewhere.test"}).status_code, 403)
            response = client.post("/api/commands", json=payload, auth=credentials, headers={"Origin": lan_origin})
            self.assertEqual(response.status_code, 202)
            stream = client.get(f"/api/commands/{payload['id']}/events", auth=credentials)
            self.assertIn("Offline stub reply.", stream.text)
        other_app = create_app(db=None, lan_host=host, lan_password=password)
        with TestClient(other_app, base_url=lan_origin, client=("8.8.8.8", 50000)) as client:
            self.assertEqual(client.get("/", auth=credentials).status_code, 403)

    def test_lan_requires_an_explicit_private_address_and_strong_password(self):
        for host in ("0.0.0.0", "127.0.0.1", "8.8.8.8", "localhost"):
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "private IPv4"):
                create_app(db=None, lan_host=host, lan_password="a dedicated fixture password")
        with self.assertRaisesRegex(ValueError, "password of at least 16"):
            create_app(db=None, lan_host="192.168.250.142")

    def test_refresh_resume_delete_and_trace_off(self):
        events = self.run_command("First question")
        self.assertIn("Offline stub reply.", [e["payload"]["answer"] for e in events if e["kind"] == "outcome"])
        self.assertNotIn("tool_started", [e["kind"] for e in events])
        sid = self.state()["session"]
        reopened = self.open_client(db=self.db)
        self.assertEqual(self.state(reopened)["sessions"][0]["id"], sid)
        events = self.run_command("/resume " + sid, client=reopened)
        self.assertFalse(events)
        self.assertEqual(self.state(reopened)["history"][0]["content"], "First question")
        self.assertEqual(self.post("/session delete all", client=reopened)[1].status_code, 422)
        self.run_command("/session delete " + sid[:12], client=reopened, confirm=True)
        self.assertEqual(self.state(reopened)["sessions"], [])
        self.assertEqual(self.state(reopened)["history"], [])
        untraced = self.open_client(db=None)
        self.run_command("Independent question", client=untraced)
        self.assertIsNone(self.state(untraced)["session"])
        self.assertFalse(self.state(untraced)["tracing"])

    def test_web_session_rename_updates_the_sidebar_and_persists_the_title(self):
        self.assertIn('id="rename-session"', self.client.get("/").text)
        self.run_command("Original question")
        origin = self.state()
        sid = origin["session"]
        command = shlex.join(["/session", sid, "rename", 'Alex\'s "research"'])
        notice, = self.run_command(command)
        self.assertEqual(notice["kind"], "notice")
        self.assertEqual(self.state()["sessions"][0]["title"], 'Alex\'s "research"')
        self.assertEqual(self.state()["history"], origin["history"])
        self.assertEqual(self.state(self.open_client(db=self.db))["sessions"][0]["title"], 'Alex\'s "research"')

    def test_new_conversation_clears_active_chat_and_research_but_keeps_saved_sessions(self):
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([], "Earlier chat answer."),
            ModelResponse([], "Earlier research answer [S1]."),
            ModelResponse([], "New chat answer."),
        ]))
        observation = {"status": "ok", "results": [{
            "title": "Fixture", "url": "https://example.test/source", "snippet": "Research evidence.",
        }]}
        workflow = partial(research.run_research, search_fn=Mock(return_value=observation))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model) as factory,
              patch("inquiry_loop.research.run_research", workflow)):
            client = self.open_client(db=self.db, backend="openai")
            self.run_command("Earlier chat question", client=client)
            chat_id = self.state(client)["session"]
            self.run_command("/research off", client=client)
            self.run_command("Earlier research question", client=client)
            research_id = self.state(client)["session"]
            saved_ids = {chat_id, research_id}
            self.run_command("/new", client=client)
            state = self.state(client)
            self.assertEqual(state["mode"], "code")
            self.assertEqual(state["history"], [])
            self.assertIsNone(state["session"])
            self.assertCountEqual([item["id"] for item in state["sessions"]], saved_ids)
            for command, mode in (("/chat", "chat"), ("/research", "research"), ("/code", "code")):
                self.run_command(command, client=client)
                state = self.state(client)
                self.assertEqual(state["mode"], mode)
                self.assertEqual(state["history"], [])
                self.assertIsNone(state["session"])
                self.assertCountEqual([item["id"] for item in state["sessions"]], saved_ids)
            self.run_command("/chat", client=client)
            self.run_command("New chat question", client=client)
            state = self.state(client)
            new_id = state["session"]
            self.assertIsNotNone(new_id)
            self.assertNotIn(new_id, saved_ids)
            self.assertCountEqual([item["id"] for item in state["sessions"]], saved_ids | {new_id})
            new_session = next(item for item in state["sessions"] if item["id"] == new_id)
            self.assertEqual(new_session["mode"], "chat")
            self.assertEqual(new_session["title"], "New chat question")
            self.assertEqual(model.respond.call_args.args[0], [{"role": "user", "content": "New chat question"}])
            for sid, question in ((chat_id, "Earlier chat question"), (research_id, "Earlier research question")):
                self.run_command("/resume " + sid, client=client)
                self.assertEqual(self.state(client)["history"][0]["content"], question)
            factory.assert_called_once()
            model.close.assert_not_called()

    def test_selecting_saved_session_switches_model_and_preserves_its_conversation(self):
        cache = self.workspace / "cache"
        snapshot = cache / "models--fixture--gguf" / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        path = snapshot / "Q4.gguf"
        path.write_text("gguf")
        local = SimpleNamespace(model_path=path, model_id=str(path.resolve()), close=Mock(),
                                respond=Mock(return_value=ModelResponse([], "Local answer.")))
        hosted = [SimpleNamespace(model="hosted-test", close=Mock(),
                                  respond=Mock(return_value=ModelResponse([], "Hosted answer."))) for _ in range(2)]
        next_hosted = iter(hosted)

        def load(backend, **options):
            return local if backend == "llama" else next(next_hosted)

        with (patch("inquiry_loop.web.controller.agent.create_model", side_effect=load) as factory,
              patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
              patch("inquiry_loop.backends.llama_eng.resolve_server")):
            client = self.open_client(db=self.db)
            self.run_command(f"/model llama '{path}'", client=client)
            self.run_command("Question for local", client=client)
            local_id = self.state(client)["session"]
            self.run_command("/model openai hosted-test", client=client)
            self.run_command("Question for hosted", client=client)
            hosted_id = self.state(client)["session"]
            self.run_command("/resume " + local_id[:12], client=client)
            self.assertEqual(self.state(client)["session"], local_id)
            self.assertEqual(self.state(client)["history"][0]["content"], "Question for local")
            self.assertEqual(self.state(client)["revision"], "revision")
            hosted[0].close.assert_called_once()
            self.run_command("/resume " + hosted_id, client=client)
            self.assertEqual(self.state(client)["session"], hosted_id)
            self.assertEqual(self.state(client)["history"][0]["content"], "Question for hosted")
            local.close.assert_called_once()
            self.assertEqual(factory.call_count, 3)
            self.assertEqual(factory.call_args.kwargs, {"model": "hosted-test"})

    def test_failed_resume_keeps_the_loaded_model_and_current_session(self):
        cache = self.workspace / "cache"
        snapshot = cache / "models--fixture--gguf" / "snapshots" / "old"
        snapshot.mkdir(parents=True)
        missing = snapshot / "Q4.gguf"
        store = SessionStore(self.db)
        self.addCleanup(store.close)
        missing_id = store.create_session("llama", str(missing), cwd=self.workspace, mode="research")
        other_workspace_id = store.create_session("openai", "other-test", cwd=cache)
        local = SimpleNamespace(model="hosted-test", close=Mock(),
                                respond=Mock(return_value=ModelResponse([], "Current answer.")))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=local) as factory,
              patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache))):
            client = self.open_client(db=self.db, backend="openai", model="hosted-test")
            self.run_command("Current question", client=client)
            sid = self.state(client)["session"]
            missing_error, = self.run_command("/resume " + missing_id, client=client)
            workspace_error, = self.run_command("/resume " + other_workspace_id, client=client)
            self.assertIn("GGUF file or required shards are missing", missing_error["payload"]["message"])
            self.assertIn("working directory differs", workspace_error["payload"]["message"])
            self.assertEqual(self.state(client)["session"], sid)
            self.assertEqual(self.state(client)["mode"], "chat")
            factory.assert_called_once()
            local.close.assert_not_called()

    def test_resume_resolves_a_legacy_gguf_blob_to_its_cached_snapshot(self):
        cache = self.workspace / "cache"
        repo = cache / "models--fixture--gguf"
        snapshot = repo / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        (repo / "blobs").mkdir()
        blob = repo / "blobs" / "sha"
        blob.write_text("gguf")
        path = snapshot / "Q4.gguf"
        path.symlink_to(blob)
        store = SessionStore(self.db)
        self.addCleanup(store.close)
        sid = store.create_session("llama", str(blob.resolve()), cwd=self.workspace, mode="chat")
        model = SimpleNamespace(model_path=path, model_id=str(blob.resolve()), close=Mock())
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model) as factory,
              patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
              patch("inquiry_loop.backends.llama_eng.resolve_server")):
            client = self.open_client(db=self.db)
            self.assertEqual(self.run_command("/resume " + sid, client=client), [])
        self.assertEqual(self.state(client)["session"], sid)
        factory.assert_called_once_with("llama", model_path=str(path))

    def test_failed_local_switch_restores_the_original_model_on_resume(self):
        cache = self.workspace / "cache"
        snapshots = cache / "models--fixture--gguf" / "snapshots"
        current, candidate = (snapshots / revision / "Q4.gguf" for revision in ("active", "target"))
        for path in (current, candidate):
            path.parent.mkdir(parents=True)
            path.write_text("gguf")
        store = SessionStore(self.db)
        self.addCleanup(store.close)
        target = store.create_session("llama", str(candidate), cwd=self.workspace, mode="research")
        original = SimpleNamespace(model_path=current, model_id=str(current.resolve()), close=Mock(),
                                   respond=Mock(return_value=ModelResponse([], "Current answer.")))
        restored = SimpleNamespace(model_path=current, model_id=str(current.resolve()), close=Mock())

        def load(backend, *, model_path):
            if model_path == str(candidate):
                original.close.assert_called_once()
                raise RuntimeError("Local model load failed")
            return restored if original.close.called else original

        with (patch("inquiry_loop.web.controller.agent.create_model", side_effect=load) as factory,
              patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
              patch("inquiry_loop.backends.llama_eng.resolve_server")):
            client = self.open_client(db=self.db)
            self.run_command(f"/model llama '{current}'", client=client)
            self.run_command("Current question", client=client)
            sid = self.state(client)["session"]
            error, = self.run_command("/resume " + target, client=client)
            self.assertIn("Restored llama", error["payload"]["message"])
            self.assertEqual(self.state(client)["session"], sid)
            self.assertEqual(self.state(client)["mode"], "chat")
            self.assertEqual(factory.call_count, 3)

    def test_repeated_command_and_stream_reconnect_do_not_replay_tools(self):
        self.run_command("/code")
        identifier, response = self.post("Inspect the workspace")
        self.assertEqual(response.status_code, 202)
        url = f"/api/commands/{identifier}/events"
        first = self.client.get(url)
        outcomes = [e for e in updates(first) if e["kind"] == "outcome"]
        self.assertEqual(len(outcomes), 1)
        self.assertEqual([e["payload"]["name"] for e in updates(first) if e["kind"] == "tool_result"],
                         ["list_dir", "read_file"])
        self.assertEqual(self.post("Inspect the workspace", identifier)[1].status_code, 202)
        self.assertEqual(self.post("Different request", identifier)[1].status_code, 409)
        resumed = self.client.get(url, headers={"Last-Event-ID": "1"})
        self.assertEqual(updates(resumed), updates(first)[1:])
        status, = self.run_command("/stats")
        self.assertIn("1 run(s)", status["payload"]["text"])

    def test_stop_cancels_prompt_without_saving_partial_history_or_executing_new_tools(self):
        started, release = Event(), Event()
        call = {"id": "late", "type": "function",
                "function": {"name": "list_dir", "arguments": '{"path":"."}'}}

        def reply(messages, **options):
            if messages[-1]["content"] == "Stop this":
                started.set()
                if not release.wait(5):
                    raise RuntimeError("Test did not release the model.")
                return ModelResponse([call], "Partial response")
            return ModelResponse([], "Finished.")

        model = Mock(model_id="fixture", reasoning_effort=None)
        model.respond.side_effect = reply
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db)
            self.run_command("/code", client=client)
            self.run_command("First request", client=client)
            previous = self.state(client)
            identifier, response = self.post("Stop this", client=client)
            self.assertEqual(response.status_code, 202)
            url = f"/api/commands/{identifier}/cancel"
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(client.post(url).status_code, 403)
                self.assertEqual(client.post(url, headers={"Origin": ORIGIN}).json(), {"accepted": True})
                self.assertEqual(self.post("Too soon", client=client)[1].status_code, 409)
            finally:
                release.set()
            events = updates(client.get(f"/api/commands/{identifier}/events"))
            self.assertNotIn("tool_started", [event["kind"] for event in events])
            outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
            self.assertEqual((outcome["status"], outcome["answer"], outcome["error"]), ("interrupted", "", None))
            self.assertEqual(self.state(client)["history"], previous["history"])
            self.assertEqual(client.post(url, headers={"Origin": ORIGIN}).json(), {"accepted": False})
            self.run_command("Try again", client=client)
        self.assertEqual([message["content"] for message in self.state(client)["history"]],
                         ["First request", "Finished.", "Try again", "Finished."])
        store = SessionStore(self.db)
        self.addCleanup(store.close)
        self.assertCountEqual([run["status"] for run in store.runs(previous["session"])],
                              ["completed", "interrupted", "completed"])

    def test_stop_during_untraced_research_search_skips_synthesis(self):
        started, release = Event(), Event()

        def search(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release the search.")
            return {"status": "ok", "results": [{"title": "Census", "url": "https://example.test",
                                                "snippet": "An estimate."}]}

        model = Mock(model_id="fixture", reasoning_effort=None)
        workflow = partial(research.run_research, search_fn=search)
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch("inquiry_loop.research.run_research", workflow)):
            client = self.open_client(db=None, backend="openai")
            self.run_command("/research off", client=client)
            identifier, response = self.post("What is the population of Phoenix?", client=client)
            self.assertEqual(response.status_code, 202)
            url = f"/api/commands/{identifier}"
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(client.post(url + "/cancel", headers={"Origin": ORIGIN}).json(), {"accepted": True})
            finally:
                release.set()
            events = updates(client.get(url + "/events"))
        outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
        self.assertEqual(outcome["status"], "interrupted")
        self.assertIn("tool_result", [event["kind"] for event in events])
        model.respond.assert_not_called()
        self.assertEqual(self.state(client)["history"], [])

    def test_research_modes_use_the_existing_evidence_workflow(self):
        def found(title):
            return {"status": "ok", "results": [{"title": title, "url": f"https://example.test/{title}",
                                                  "snippet": "A population estimate."}]}

        model = Mock(model_id="fixture", reasoning_effort=None)
        model.respond.side_effect = [
            ModelResponse([], "A population estimate exists [S1]."),
            ModelResponse([], "A population estimate exists [S1]."),
            ModelResponse([], '{"gap":"source for estimate year","query":"Phoenix census estimate year"}'),
            ModelResponse([], "Two population estimates exist [S1] [S2]."),
        ]
        search = Mock(side_effect=[found("first"), found("first"), found("first"), found("second")])
        judge = Mock(configured=True)
        judge.judge.side_effect = [
            {"status": "ok", "label": "partial", "probabilities": {"partial": 0.9}, "model": "jev-test"},
            {"status": "ok", "label": "partial", "probabilities": {"partial": 0.9}, "model": "jev-test"},
            {"status": "ok", "label": "supported", "probabilities": {"supported": 0.9}, "model": "jev-test"},
        ]
        shadow_summary = "Jev evidence check (shadow) — partial (90%, jev-test)"
        enforce_summaries = [
            "Jev evidence check (enforce) [search 1] — partial (90%, jev-test)",
            "Jev evidence check (enforce) [search 2] — supported (90%, jev-test)",
        ]
        workflow = partial(research.run_research, search_fn=search)
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch("inquiry_loop.research.run_research", workflow),
              patch("inquiry_loop.providers.jev_eng.JevClient", return_value=judge)):
            client = self.open_client(db=self.db, backend="openai")
            off = self.run_command("/research off", client=client)
            self.assertFalse(off)
            off = self.run_command("What is the population of Phoenix?", client=client)
            self.assertFalse(any(event["kind"] == "evidence_check" for event in off))
            self.run_command("/research shadow", client=client)
            shadow = self.run_command("What is the population of Phoenix?", client=client)
            self.assertEqual(len([event for event in shadow if event["kind"] == "evidence_check"]), 1)
            shadow_outcome, = [event["payload"] for event in shadow if event["kind"] == "outcome"]
            self.assertEqual(shadow_outcome["evidence_checks"], [shadow_summary])
            self.run_command("/research enforce 0.8", client=client)
            enforce = self.run_command("What is the population of Phoenix?", client=client)
            saved_id = self.state(client)["session"]
            reopened = self.open_client(db=self.db, backend="openai")
            self.run_command("/resume " + saved_id, client=reopened)
            saved_answers = [message for message in self.state(reopened)["history"]
                             if message["role"] == "assistant"]
            self.assertEqual([answer.get("evidence_checks", []) for answer in saved_answers],
                             [[], [shadow_summary], enforce_summaries])
        self.assertEqual(search.call_count, 4)
        self.assertEqual(judge.judge.call_count, 3)
        self.assertTrue(any(event["kind"] == "research_followup" for event in enforce))
        outcome, = [event["payload"] for event in enforce if event["kind"] == "outcome"]
        self.assertIn("[S2](<https://example.test/second>)", outcome["answer"])
        self.assertEqual(outcome["evidence_checks"], enforce_summaries)

    def test_model_token_limit_is_streamed_and_traced(self):
        counts = {"prompt_tokens": 1200, "completion_tokens": 4096, "max_tokens": 4096, "context_size": 8192}
        model = Mock(model_id="fixture.gguf", model_path=Path("fixture.gguf"),
                     respond=Mock(side_effect=ModelTokenLimitError("Limit reached.", **counts)))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch("inquiry_loop.backends.llama_eng.resolve_server")):
            for db in (self.db, None):
                with self.subTest(tracing=db is not None):
                    client = self.open_client(db=db, backend="llama")
                    self.run_command("/chat", client=client)
                    events = self.run_command("Question", client=client)
                    self.assertIn({"kind": "model_token_limit", "payload": counts}, events)
                    if db is not None:
                        outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
                        self.assertEqual(outcome["status"], "failed")
                        with closing(SessionStore(db)) as store:
                            diagnostics, = [event for event in store.events(outcome["run_id"])
                                            if event["kind"] == "model_token_limit"]
                        self.assertEqual(json.loads(diagnostics["payload_json"]), counts)

    def test_untraced_research_keeps_unavailable_verdict_in_the_answer_view(self):
        model = Mock(model_id="fixture", reasoning_effort=None,
                     respond=Mock(return_value=ModelResponse([], "An estimate exists [S1].")))
        found = {"status": "ok", "results": [{"title": "Estimate", "url": "https://example.test/estimate",
                                             "snippet": "An estimate exists."}]}
        workflow = partial(research.run_research, search_fn=Mock(return_value=found))
        judge = Mock(configured=False, judge=Mock(return_value={"status": "error", "error_code": "missing_credentials"}))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch("inquiry_loop.research.run_research", workflow),
              patch("inquiry_loop.providers.jev_eng.JevClient", return_value=judge)):
            client = self.open_client(db=None, backend="openai")
            self.run_command("/research shadow", client=client)
            events = self.run_command("What is the population of Phoenix?", client=client)
        outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
        self.assertEqual(outcome["evidence_checks"], ["Jev evidence check (shadow) — unavailable (missing credentials)"])
        self.assertEqual(self.state(client)["history"][-1]["evidence_checks"], outcome["evidence_checks"])

    def test_local_cache_selection_and_failed_outside_path_preserve_active_model(self):
        cache = self.workspace / "cache"
        snapshot = cache / "models--fixture--mlx" / "snapshots" / "test-revision"
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (snapshot / name).write_text("{}")
        model = SimpleNamespace(model_id=str(snapshot), close=Mock())
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch("inquiry_loop.providers.hub_models.constants.HF_HUB_CACHE", str(cache))):
            client = self.open_client(db=None)
            self.run_command("/models mlx", client=client)
            self.run_command("/model 1", client=client)
            self.assertEqual(self.state(client)["revision"], "test-revision")
            result = self.run_command("/model mlx /tmp/outside", client=client)
            self.assertEqual(result[0]["kind"], "error")
            self.assertEqual(self.state(client)["revision"], "test-revision")

    def test_hub_search_returns_only_five_unique_actionable_matches(self):
        api = Mock()
        api.list_models.side_effect = [
            [SimpleNamespace(id=f"fixture/{name}") for name in names]
            for names in (("shared", "mlx-1", "mlx-2", "mlx-3"), ("shared", "gguf-1", "gguf-2", "gguf-3"), ())
        ]
        api.model_info.return_value = SimpleNamespace(sha="revision", siblings=[])
        with patch("inquiry_loop.providers.hub_models.HfApi", return_value=api):
            matches = self.run_command("/search fixture")
            empty = self.run_command("/search --mlx missing")
        self.assertEqual([event["kind"] for event in matches], ["search_match"] * 5)
        self.assertEqual(
            [(event["payload"]["rank"], event["payload"]["repo"], event["payload"]["format"])
             for event in matches],
            [(1, "fixture/shared", "mlx"), (2, "fixture/mlx-1", "mlx"), (3, "fixture/gguf-1", "gguf"),
             (4, "fixture/mlx-2", "mlx"), (5, "fixture/gguf-2", "gguf")],
        )
        self.assertEqual(empty, [{"kind": "notice", "payload": {"message": "No matching Hugging Face models found."}}])

    def test_hub_search_variants_and_download_return_actionable_results(self):
        gib = 1024 ** 3
        info = SimpleNamespace(sha="revision", siblings=[
            SimpleNamespace(rfilename="model-Q4.gguf", size=4 * gib),
            SimpleNamespace(rfilename="model-Q8-00001-of-00002.gguf", size=5 * gib),
            SimpleNamespace(rfilename="model-Q8-00002-of-00002.gguf", size=3 * gib),
            SimpleNamespace(rfilename="model-unknown-00001-of-00002.gguf", size=gib),
            SimpleNamespace(rfilename="model-unknown-00002-of-00002.gguf"),
            SimpleNamespace(rfilename="model-incomplete-00001-of-00002.gguf", size=gib),
            SimpleNamespace(rfilename="mmproj-F16.gguf", size=gib),
        ])
        api = Mock()
        api.list_models.return_value = [SimpleNamespace(id="fixture/model")]
        api.model_info.return_value = info
        api.hf_hub_download.return_value = "/cache/model-Q4.gguf"
        with patch("inquiry_loop.providers.hub_models.HfApi", return_value=api):
            result = self.run_command("/search --gguf fixture")
            match, = [event["payload"] for event in result if event["kind"] == "search_match"]
            self.assertEqual(match["repo"], "fixture/model")
            result = self.run_command("/download fixture/model")
            api.model_info.assert_called_with("fixture/model", files_metadata=True)
            self.assertEqual(result, [{"kind": "variants", "payload": {
                "repo": "fixture/model",
                "variants": [
                    {"filename": "model-Q4.gguf", "size_gib": "4.0"},
                    {"filename": "model-Q8-00001-of-00002.gguf", "size_gib": "8.0"},
                    {"filename": "model-unknown-00001-of-00002.gguf", "size_gib": None},
                ],
            }}])
            api.hf_hub_download.assert_not_called()
            result = self.run_command("/download fixture/model model-Q4.gguf")
            download, = [event["payload"] for event in result if event["kind"] == "download"]
            self.assertEqual(download, {"backend": "llama", "path": "/cache/model-Q4.gguf"})

    def test_cached_model_delete_requires_the_current_confirmed_preview(self):
        cache = self.workspace / "cache"
        snapshot = cache / "models--fixture--gguf" / "snapshots" / "test-revision"
        snapshot.mkdir(parents=True)
        removed, kept = snapshot / "Q4.gguf", snapshot / "Q8.gguf"
        removed.write_text("q4")
        kept.write_text("q8")
        with patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)):
            models, = self.run_command("/models llama")
            row = models["payload"]["items"][0]["row"]
            preview, = self.run_command(f"/model delete {row}")
            token = preview["payload"]["token"]
            self.assertEqual(preview["payload"]["files"], ["Q4.gguf"])
            self.assertEqual(self.post(f"/model delete confirm {token}")[1].status_code, 422)
            self.run_command(f"/model delete cancel {token}")
            result, = self.run_command(f"/model delete confirm {token}", confirm=True)
            self.assertIn("expired", result["payload"]["message"])
            self.assertTrue(removed.exists())
            preview, = self.run_command("/model delete 1")
            token = preview["payload"]["token"]
            _, models = self.run_command(f"/model 'delete' 'confirm' '{token}'", confirm=True)
        self.assertFalse(removed.exists())
        self.assertTrue(kept.exists())
        self.assertIn("Q8.gguf", models["payload"]["items"][0]["label"])

    def test_workspace_tools_can_write_and_reject_escape_and_git_config_overrides(self):
        tools = workspace_tools(self.workspace)
        tools["write_file"]("new.txt", "needle\n")
        self.assertEqual(tools["search_file"]("new.txt", "needle")["matches"][0]["line"], 1)
        outside = self.workspace.parent / "outside.txt"
        outside.write_text("outside")
        (self.workspace / "link").symlink_to(outside)
        (self.workspace / ".env").write_text("KEY=private")
        for path in ("../outside.txt", "link", ".env"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                tools["read_file"](path)
        self.assertEqual(outside.read_text(), "outside")
        with self.assertRaises(ValueError):
            tools["run_shell"]("cat ../outside.txt")
        with self.assertRaises(ValueError):
            tools["run_shell"]("git -c core.fsmonitor=anything status")
        subprocess.run(["git", "init", "--quiet", str(self.workspace)], check=True, capture_output=True)
        self.assertIn("new.txt", tools["run_shell"]("git status --short")["stdout"])
