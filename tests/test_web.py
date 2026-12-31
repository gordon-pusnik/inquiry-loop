"""Local browser API coverage with deterministic inference and temporary state."""

from contextlib import closing
from functools import partial
import json
import os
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
    import httpx
    from fastapi.testclient import TestClient
except ImportError:
    raise unittest.SkipTest("Install requirements-web.txt to test the browser interface.") from None

from inquiry_loop import research
from inquiry_loop.backends import strata_eng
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
        self.enterContext(patch.dict(os.environ, INQUIRY_DEV_IMAGE='', INQUIRY_GMAIL_CLIENT_FILE=''))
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

    def test_web_gmail_stop_does_not_save_grant(self):
        from inquiry_loop.connectors import Registry
        from inquiry_loop.connectors.gmail import Gmail

        started, release = Event(), Event()
        oauth, storage = Mock(), Mock()
        storage.load.return_value = None

        def sign_in(cancellation):
            started.set()
            release.wait(5)
            cancellation.check()

        oauth.authorize.side_effect = sign_in
        registry = Registry()
        registry.register(Gmail(oauth=oauth, store=storage))
        with patch("inquiry_loop.web.controller.configured_registry", return_value=registry):
            client = self.open_client(db=None)
        identifier, result = self.post("/connectors gmail connect", client=client)
        self.assertEqual(result.status_code, 202)
        try:
            self.assertTrue(started.wait(5))
            response = client.post(f"/api/commands/{identifier}/cancel", headers={"Origin": ORIGIN})
            self.assertTrue(response.json()["accepted"])
        finally:
            release.set()
        events = updates(client.get(f"/api/commands/{identifier}/events"))
        self.assertIn("Gmail sign-in cancelled", str(events))
        self.assertEqual(self.state(client)["connectors"][0]["state"], "unconfigured")
        self.assertIsNone(self.state(client)["session"])
        storage.save.assert_not_called()

    def test_empty_connector_status(self):
        self.assertEqual(self.state()["connectors"], [])
        self.assertIn("No connectors registered.", str(self.run_command("/connectors")))
        self.assertIsNone(self.state()["session"])

    @unittest.skipUnless(os.name == "posix", "Native checks need a POSIX host")
    def test_native_approval_is_local_single_use_and_optional(self):
        app = create_app(workspace=self.workspace, db=None)
        client = self.enterContext(TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)))
        client.get("/")
        self.run_command("/code", client=client)
        self.assertTrue(self.state(client)["native_enabled"])
        fields = dict(name="trial", description="Test", instructions="See scripts/check.py", activate="demo",
                      files=["scripts/check.py\nprint('executed')"])
        change = client.post("/api/skill-builder", json=fields, headers={"Origin": ORIGIN}).json()
        command = f"/skill native {change['token']} scripts/check.py"
        def review():
            event, = self.run_command(command, client=client)
            self.assertEqual(event["kind"], "native_review")
            self.assertIn("print('executed')", event["payload"]["text"])
            return event["payload"]["token"]

        def approve(token):
            identifier = str(uuid4())
            result = client.post("/api/commands", headers={"Origin": ORIGIN},
                                 json={"id": identifier, "text": "/skill run-native", "native_token": token})
            self.assertEqual(result.status_code, 202)
            return updates(client.get(f"/api/commands/{identifier}/events"))

        with patch("inquiry_loop.skills.native._run", return_value=(0, "executed")) as run:
            token = review()
            self.run_command("/skill cancel-native", client=client)
            self.assertIn("expired", str(approve(token)))
            run.assert_not_called()
            token = review()
            self.assertIn("executed", str(approve(token)))
            self.assertIn("expired", str(approve(token)))
            run.assert_called_once()
        self.assertEqual(self.state(client)["skill_change"], change)

    @unittest.skipUnless(os.name == "posix", "Native checks need a POSIX host")
    def test_advisor_approval_resumes_same_request(self):
        from inquiry_loop.web.app import Jobs
        from tests.test_skill_management import Model
        import time

        model = Model()
        workers = []

        def jobs(controller):
            workers.append(Jobs(controller))
            return workers[-1]

        with patch("inquiry_loop.web.app.Jobs", side_effect=jobs), patch(
                "inquiry_loop.web.controller.agent.create_model", return_value=model):
            app = create_app(workspace=self.workspace, db=self.db, backend="mlx")
        client = self.enterContext(TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 50000)))
        client.get("/")
        self.run_command("/code", client=client)
        data = dict(os=dict(system="Darwin", release="26", machine="arm64"),
                    cpu=dict(cores=10, model="TestProcessor"), ram=dict(total_gb=32, available_gb=20),
                    disk=dict(free_gb=40), gpu=[dict(model="TestGPU", memory_type="unified")],
                    private="excluded-field")
        script = "print(" + repr(json.dumps(data)) + ")"
        fields = dict(name="llm-deployment-advisor", description="Recommend a model",
                      instructions="Check scripts/hardware_probe.py", activate="advise",
                      files=["scripts/hardware_probe.py\n" + script])
        change = client.post("/api/skill-builder", json=fields, headers={"Origin": ORIGIN}).json()
        self.run_command("/skill apply " + change["token"], client=client)

        for action in ("decline", "stop", "approve"):
            identifier, response = self.post("$llm-deployment-advisor Advise on this Mac", client=client)
            self.assertEqual(response.status_code, 202)
            url = "/api/commands/" + identifier
            for _ in range(200):
                batch, done = workers[0].read(identifier, 0)
                if done or any("probe_review" in event for event in batch):
                    break
                time.sleep(.01)
            self.assertFalse(done, str(batch)[-600:])
            review = next(json.loads(event)["payload"] for event in batch if "probe_review" in event)
            self.assertIn("share OS", review["text"])
            decision = dict(token=review["token"], approve=action == "approve")

            def submit(payload):
                return client.post(url + "/probe", json=payload, headers={"Origin": ORIGIN})

            self.assertEqual(submit(dict(decision, token="wrong")).status_code, 409)
            if action == "stop":
                client.post(url + "/cancel", headers={"Origin": ORIGIN})
            else:
                self.assertEqual(submit(decision).status_code, 200)
            events = updates(client.get(url + "/events"))
            self.assertNotIn(review["token"], str(workers[0].read(identifier, 0)))
            self.assertEqual(submit(decision).status_code, 409)
            outcome = next(e["payload"] for e in events if e["kind"] == "outcome")
            if action == "stop":
                self.assertEqual(outcome["status"], "interrupted")
            else:
                self.assertEqual(outcome["status"], "completed", outcome)
                self.assertEqual("TestProcessor" in model.prompts[-1], action == "approve")
                self.assertNotIn("excluded-field", model.prompts[-1])
                self.assertNotIn("run_skill_script", model.schemas[-1])

    def test_skill_builder(self):
        url = "/api/skill-builder"
        fields = dict(name="first", description="Review: staged changes", instructions="Read the diff.",
                      activate="Review my patch", skip="Explain git")
        def preview(**changes):
            return self.client.post(url, json={**fields, **changes}, headers={"Origin": ORIGIN})

        def apply():
            self.run_command("/skill apply " + self.state()["skill_change"]["token"])

        self.assertEqual(preview().status_code, 409)
        self.run_command("/code")
        self.assertEqual(preview(skip=fields["activate"]).status_code, 422)
        for key in ("name", "description", "instructions", "activate"):
            self.assertEqual(preview(**{key: " "}).status_code, 422)
        change = preview(skip="  ", files=["README.md\nExample", "tests/check.py\nassert True"]).json()
        self.assertIn("Added tests/check.py", change["preview"])
        self.assertEqual(change["sources"], ["tests/check.py"])
        self.assertTrue(change["can_validate"])
        result = self.run_command(f"/skill validate {change['token']}")
        self.assertIn("Validation · SHA-256", str(result))
        validation = self.state()["skill_validation"]
        self.assertIn("tests/check.py", validation["summary"])
        self.assertNotIn("tests/check.py", json.dumps(validation["report"]))
        self.assertNotIn("assert True", json.dumps(validation["report"]))
        self.assertIn("current draft", str(self.run_command("/skill verify stale tests/check.py")))
        with patch("inquiry_loop.skills.verification.DevelopmentRunner.check_image",
                   side_effect=RuntimeError("Unavailable for test")):
            result = self.run_command(f"/skill verify {change['token']} tests/check.py")
        self.assertIn("Python syntax · Passed", str(result))
        self.assertIn("Blocked", str(result))
        self.assertEqual(self.state()["skill_change"], change)
        self.assertNotIn("Should skip", change["preview"])
        self.assertIn("Should activate: Review my patch", change["preview"])
        self.assertTrue(change["examples"])
        self.assertTrue(change["can_export_draft"])
        self.run_command(f"/skill export-draft {change['token']} 'portable copy'")
        export = self.state()["skill_change"]
        self.assertFalse(export["can_export_draft"])
        self.run_command("/skill apply " + export["token"])
        self.assertTrue((self.workspace / "portable copy/SKILL.md").is_file())
        self.assertEqual(self.state()["skill_change"], change)
        first = self.workspace / ".skills/first/SKILL.md"
        self.assertFalse(first.exists())
        self.assertEqual(preview(name="second").status_code, 422)
        self.assertEqual(self.state()["skill_change"], change)
        apply()
        original = first.read_bytes()
        self.assertEqual(preview().status_code, 422)
        self.assertEqual(preview(name="second").status_code, 200)
        apply()
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual((first.parent / "README.md").read_text(), "Example")
        self.assertEqual(self.client.get(url, params={"name": "../first"}).status_code, 422)
        saved = self.client.get(url, params={"name": "first"}).json()
        self.assertEqual(saved["skip"], "")
        for key in ("name", "description", "instructions", "activate"):
            self.assertEqual(saved[key], fields[key])
        companion = first.parent / "references"
        companion.mkdir()
        (companion / "notes.md").write_text("keep")
        revision = saved["revision"]
        change = preview(revision=revision, instructions="New steps").json()
        self.assertIn("+New steps", change["preview"])
        self.assertIn("New steps", change["proposed_definition"])
        self.assertNotIn("Read the diff.", change["proposed_definition"])
        self.run_command("/skill discard")
        self.assertEqual(first.read_bytes(), original)
        preview(revision=revision, instructions="New steps")
        apply()
        self.assertEqual(first.read_text(), change["proposed_definition"])
        self.assertEqual(self.client.get(url, params={"name": "first"}).json()["instructions"], "New steps")
        self.assertEqual(self.client.get(url, params={"name": "first"}).json()["skip"], fields["skip"])
        self.assertEqual((companion / "notes.md").read_text(), "keep")
        self.assertEqual(preview(revision=revision).status_code, 422)
        self.run_command("/skill build " + shlex.quote(json.dumps(dict(fields, name="third"))))
        self.assertIn("Create third", self.state()["skill_change"]["preview"])

    def test_manage_workspace_skill_from_browser(self):
        source = self.workspace / "incoming skill"
        source.mkdir()
        definition = "---\nname: browser-review\ndescription: Review changes\n---\nCheck browser output."
        (source / "SKILL.md").write_text(definition)
        self.run_command("/code")
        self.run_command("/skill 'import' 'incoming skill'")
        change = self.state()["skill_change"]
        self.assertIn("+Check browser output.", change["preview"])
        target = self.workspace / ".skills/browser-review/SKILL.md"
        self.assertFalse(target.exists())
        self.run_command("/skill 'apply' '" + change["token"] + "'")
        self.assertEqual(target.read_text(), definition)
        self.run_command("/skill browser-review")
        self.run_command("/skill 'disable' 'browser-review'")
        self.run_command("/skill discard")
        self.assertIsNone(self.state()["skill_change"])
        self.assertEqual(self.state()["skill_pin"], "browser-review")
        self.run_command("/skill 'disable' 'browser-review'")
        self.run_command("/skill apply " + self.state()["skill_change"]["token"])
        self.assertIsNone(self.state()["skill_pin"])
        self.assertIn({"name": "browser-review", "disabled": True}, self.state()["managed_skills"])
        self.assertFalse(target.exists())
        self.assertEqual((source / "SKILL.md").read_text(), definition)

    def test_web_pin_survives_draft_new_mode_switch_and_restart(self):
        # These are the commands sent by the picker and the session sidebar.
        self.run_command("/code")
        self.run_command("/skill 'code-review'")
        self.assertIsNone(self.state()["session"])
        self.run_command("/new")
        self.assertEqual(self.state()["skill_status"], "Pinned skill: code-review")
        self.run_command("Review changes")
        sid = self.state()["session"]
        with closing(SessionStore(self.db)) as store:
            self.assertEqual(store.skill_pin(sid)[1], "code-review")
        self.run_command("/chat")
        self.run_command("Hello")
        self.assertIsNone(self.state()["skill_pin"])
        self.run_command(f"/resume '{sid}'")
        self.assertEqual(self.state()["skill_pin"], "code-review")
        self.run_command("/new")
        self.assertIsNone(self.state()["skill_pin"])
        reopened = self.open_client(db=self.db)
        self.run_command(f"/resume '{sid}'", client=reopened)
        self.assertEqual(self.state(reopened)["skill_status"], "Pinned skill: code-review")
        self.assertEqual(self.state(reopened)["skill_pin"], "code-review")
        self.run_command("/skill clear", client=reopened)
        self.run_command(f"/resume '{sid}'")
        self.assertIsNone(self.state()["skill_pin"])

    def test_recovery_before_model_load(self):
        settings = self.workspace / ".env"
        settings.write_text("INQUIRY_TOKEN_RECOVERY=true\nINQUIRY_TOKEN_MARGIN=8\nINQUIRY_RECOVERY_CALLS=1\n")
        with patch("inquiry_loop.paths.ENV_FILE", settings), patch.dict(os.environ, INQUIRY_TOKEN_MARGIN="16"):
            os.environ.pop("INQUIRY_TOKEN_RECOVERY", None)
            os.environ.pop("INQUIRY_RECOVERY_CALLS", None)
            os.environ.pop("INQUIRY_MALFORMED_TOOL_RETRIES", None)
            state = self.state(self.open_client(db=None, backend="strata"))
            self.assertIsNone(state["backend"])
            self.assertEqual(state["recovery"], {"label": "On", "detail": "Retries per request: 1 token, 1 malformed tool · 16-token local margin"})

    def state(self, client=None):
        return (client if client is not None else self.client).get("/api/state").json()["state"]

    def image_prompt(self, client, *, text='Describe this screenshot', image=None, status=202):
        if image is None:
            from base64 import b64encode
            from io import BytesIO
            from PIL import Image
            data = BytesIO()
            Image.new('RGB', (3000, 1800), 'red').save(data, 'PNG')
            image = 'data:image/png;base64,' + b64encode(data.getvalue()).decode()
        identifier = str(uuid4())
        response = client.post('/api/commands', headers={'Origin': ORIGIN},
                               json={'id': identifier, 'text': text, 'image': image})
        self.assertEqual(response.status_code, status, response.text[:300])
        if status == 202:
            return updates(client.get(f'/api/commands/{identifier}/events'))

    def test_chat_attachment_stream_checkpoint_and_resume(self):
        from base64 import b64decode
        from io import BytesIO
        from PIL import Image
        model = SimpleNamespace(model='fixture', supports_vision=True, close=Mock(),
                                respond=Mock(return_value=ModelResponse([], 'Red.')))
        with patch('inquiry_loop.web.controller.agent.create_model', return_value=model):
            client = self.open_client(db=self.db, backend='openai')
            events = self.image_prompt(client)
            self.assertEqual(events[-1]['kind'], 'outcome', str(events[-1])[:250])
            image = events[0]['payload']['image']
            with Image.open(BytesIO(b64decode(image.split(',')[1]))) as uploaded:
                self.assertEqual(uploaded.width, 2048)
                self.assertEqual(uploaded.getpixel((0, 0))[:3], (255, 0, 0))
            first = model.respond.call_args.args[0][0]['content']
            self.assertEqual(first[1]['image_url']['url'], image)
            self.assertFalse(model.respond.call_args.kwargs['allow_tools'])
            sid = self.state(client)['session']
            self.run_command('/new', client=client)
            self.run_command('/resume ' + sid, client=client)
            self.assertEqual(self.state(client)['history'][0]['image'], image)
            self.run_command('Which color?', client=client)
            messages = model.respond.call_args.args[0]
            self.assertEqual(messages[0]['content'], first)
            self.assertEqual(messages[-1]['content'], 'Which color?')
            self.assertEqual(list(self.workspace.iterdir()), [self.workspace / 'agent.py'])

    def test_code_attachment_responses_with_development_runner(self):
        api = Mock()
        api.responses.create.return_value = SimpleNamespace(status='completed', output=[],
                                                            output_text='Red.', usage=None)
        with patch('openai.OpenAI', return_value=api), patch('inquiry_loop.web.workspace.DevelopmentRunner') as runner:
            client = self.open_client(db=None, backend='openai', model='gpt-6.3-astra', dev_image='dev-image')
            self.run_command('/code', client=client)
            events = self.image_prompt(client)
            self.assertEqual(events[-1]['kind'], 'outcome', str(events[-1])[:250])
            self.assertEqual(runner.call_args.args[1], 'dev-image')
            content = api.responses.create.call_args.kwargs['input'][-1]['content']
            self.assertEqual(content[0]['type'], 'input_text')
            self.assertEqual(content[1]['type'], 'input_image')
            self.assertEqual(content[1]['image_url'], self.state(client)['history'][0]['image'])

    def test_strata_attachment_reaches_the_configured_api(self):
        requests = []
        endpoint = "http://strata.example:8080/v1"

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"content": "Red."},
            }]})

        make_client = strata_eng._client

        def mock_transport(url, timeout, api_key=None, http_client=None):
            return make_client(url, timeout, api_key, httpx.Client(transport=httpx.MockTransport(respond)))

        with (patch.dict(os.environ, {"STRATA_VISION_MODELS": "vision-model"}),
              patch("inquiry_loop.backends.strata_eng._client", side_effect=mock_transport)):
            client = self.open_client(db=None, backend="strata", model="vision-model", base_url=endpoint)
            self.run_command("/model strata", client=client)
            self.assertTrue(self.state(client)["accepts_images"])
            events = self.image_prompt(client)
        self.assertEqual(events[-1]["payload"]["answer"], "Red.")
        request, = requests
        self.assertEqual(request["model"], "vision-model")
        self.assertTrue(request["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_image_rejections(self):
        for value in ('https://example.com/image.png', 'data:image/png;base64,AAAA',
                      'data:image/svg+xml;base64,AAAA', 'data:image/jpeg;base64,!!!'):
            self.image_prompt(self.client, image=value, status=422)
        self.image_prompt(self.client, text='/new', image='invalid', status=422)
        with patch('inquiry_loop.web.app.MAX_IMAGE_BYTES', 100):
            self.image_prompt(self.client, status=413)
        events = self.image_prompt(self.client)
        self.assertIn('vision-capable', events[-1]['payload']['message'])
        self.assertFalse(self.state()['history'])
        self.run_command('/research')
        self.image_prompt(self.client, status=422)

    @unittest.skipUnless(shutil.which("node"), "Node is needed for the dashboard script test.")
    def test_dashboard_tiles_follow_the_active_backend(self):
        script = Path(__file__).with_name("web_dashboard.mjs")
        result = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dashboard_requires_a_supported_engine(self):
        self.assertEqual(self.client.get("/api/dashboard").status_code, 404)

    def test_dashboard_serves_strata_metrics_with_backend_label(self):
        metrics = {"engine": {"model": "fixture-model", "context": 131072}, "live": {"state": "idle"}}

        def respond(request):
            self.assertEqual(request.headers["authorization"], "Bearer test-strata-key")
            self.assertEqual(request.url.path, "/metrics")
            self.assertEqual(request.url.params.get("json"), "1")
            return httpx.Response(200, json=metrics)

        make_client = strata_eng._client

        def mock_transport(url, timeout, api_key=None, http_client=None):
            return make_client(url, timeout, api_key, httpx.Client(transport=httpx.MockTransport(respond)))

        with patch.dict(os.environ, {"STRATA_BASE_URL": "http://strata.example:8080/v1",
                                     "STRATA_API_KEY": "test-strata-key"}), \
                patch("inquiry_loop.backends.strata_eng._client", side_effect=mock_transport):
            client = self.open_client(db=None, backend="strata", model="fixture-model",
                                      base_url="http://strata.example:8080/v1")
            response = client.get("/api/dashboard")
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
        self.assertEqual(payload["backend"], "strata")
        self.assertEqual(payload["engine"]["model"], "fixture-model")

    def test_dashboard_serves_llama_engine_info_and_requests(self):
        cache = self.workspace / "cache"
        snapshot = cache / "models--fixture--gguf" / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        path = snapshot / "Q4.gguf"
        path.write_text("gguf")
        local = SimpleNamespace(model_path=path, model_id=str(path.resolve()), close=Mock(),
                                dashboard_snapshot=Mock(return_value={
                                    "engine": {"model": str(path), "context": 8192},
                                    "live": {"state": "busy", "generated": 3},
                                    "totals": {"output_tokens": 34},
                                    "requests": [{"time": 1797255820.0, "finish": "stop",
                                                  "prompt_tokens": 120, "output_tokens": 34, "duration_s": 2.5}]}),
                                respond=Mock(return_value=ModelResponse([], "Local answer.")))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=local),
              patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
              patch("inquiry_loop.backends.llama_eng.resolve_server")):
            client = self.open_client(db=None)
            self.run_command(f"/model llama '{path}'", client=client)
            response = client.get("/api/dashboard")
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
        self.assertEqual(payload["backend"], "llama")
        self.assertEqual(payload["engine"]["context"], 8192)
        self.assertEqual(payload["live"]["generated"], 3)
        self.assertEqual(payload["totals"]["output_tokens"], 34)
        self.assertEqual(payload["requests"][0]["finish"], "stop")

    def test_assets_and_same_origin_protection(self):
        response = self.client.get("/")
        page = response.text
        policy = response.headers["content-security-policy"]
        self.assertIn("default-src 'self'; img-src 'self' data:;", policy)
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

    def test_strata_model_library_chat_and_resume_from_default_web_launch(self):
        base_url = "http://strata.example:8080/v1"
        requests = []

        def respond(request):
            requests.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "gyro-s"}]})
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop", "message": {"content": "Strata reply"},
            }]})

        make_client = strata_eng._client

        def mock_transport(url, timeout, api_key=None, http_client=None):
            return make_client(url, timeout, api_key, httpx.Client(transport=httpx.MockTransport(respond)))

        self.assertIn('<option value="strata">Strata</option>', self.client.get("/").text)
        with patch.dict(os.environ, {"STRATA_BASE_URL": base_url, "STRATA_API_KEY": "test-strata-key"}), patch(
                "inquiry_loop.backends.strata_eng._client", side_effect=mock_transport):
            events = self.run_command("/models strata gyro")
            items = next(event["payload"]["items"] for event in events if event["kind"] == "models")
            self.assertEqual(items, [{"backend": "strata", "selector": "gyro-s", "label": "gyro-s", "row": None}])
            self.run_command("/model 1")
            self.run_command("hello")
            state = self.state()
            self.assertEqual(state["backend"], "strata")
            self.assertEqual(state["model"], f"gyro-s @ {base_url}")
            self.assertEqual(state["history"][-1]["content"], "Strata reply")
            self.assertIsNotNone(state["session"])
            fresh_client = self.open_client(db=self.db)
            self.run_command(f'/resume {state["session"]}', client=fresh_client)
            self.assertEqual(self.state(fresh_client)["history"], state["history"])
            self.assertEqual(self.state(fresh_client)["model"], state["model"])

        self.assertEqual([str(request.url) for request in requests], [
            f"{base_url}/models", f"{base_url}/models",
            f"{base_url}/chat/completions", f"{base_url}/models",
        ])
        self.assertTrue(all(request.headers["authorization"] == "Bearer test-strata-key" for request in requests))
        self.assertEqual(json.loads(requests[2].content)["model"], "gyro-s")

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

    def test_image_tool_streams_preview_data_for_a_text_only_model(self):
        favicon = self.client.get("/assets/favicon.png").content
        (self.workspace / "example.png").write_bytes(favicon)
        call = {"id": "image", "function": {"name": "read_file_image",
                                             "arguments": '{"path":"example.png"}'}}
        model = SimpleNamespace(model="fixture", close=Mock(), supports_vision=False,
                                respond=Mock(side_effect=[ModelResponse([call], ""), ModelResponse([], "Read it.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=None, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Read example.png", client=client)
        image_event, = [event["payload"] for event in events if event["kind"] == "tool_result"]
        self.assertEqual(image_event["name"], "read_file_image")
        self.assertEqual(image_event["observation"]["mime_type"], "image/png")
        self.assertTrue(image_event["observation"]["data_base64"].startswith("iVBORw0KGgo"))
        transcript = model.respond.call_args.args[0]
        self.assertNotIn("data_base64", next(message["content"] for message in transcript if message["role"] == "tool"))

    def test_code_honors_step_budget_from_dotenv(self):
        settings = self.workspace.parent / ".env"
        settings.write_text("INQUIRY_MAX_STEPS=2\n")
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([{"id": "list", "function": {"name": "list_dir", "arguments": "{}"}}], ""),
            ModelResponse([], "Done.")]))
        with (patch("inquiry_loop.paths.ENV_FILE", settings), patch.dict(os.environ),
              patch("inquiry_loop.web.controller.agent.create_model", return_value=model)):
            os.environ.pop("INQUIRY_MAX_STEPS", None)
            client = self.open_client(db=None, backend="openai")
            self.run_command("/code", client=client)
            self.run_command("List the workspace", client=client)
        self.assertEqual(model.respond.call_count, 2)
        self.assertIn("final response turn", model.respond.call_args.args[0][-1]["content"])

    def test_code_uses_selected_workspace_rules_with_and_without_docker(self):
        (self.workspace / "AGENTS.md").write_text("Run the workspace test suite.")
        for image in (None, "fixture:local"):
            with self.subTest(image=image):
                model = SimpleNamespace(model="fixture", close=Mock(),
                                        respond=Mock(return_value=ModelResponse([], "Done.")))
                with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
                      patch("inquiry_loop.web.workspace.DevelopmentRunner")):
                    client = self.open_client(db=None, backend="openai", dev_image=image)
                    self.run_command("/code", client=client)
                    self.run_command("Check the workspace", client=client)
                    status = self.run_command("/status", client=client)
                self.assertIn("Run the workspace test suite.", model.respond.call_args.args[0][0]["content"])
                self.assertIn("AGENTS.md ready for Code requests", str(status))
                self.assertEqual(self.state(client)["workspace_instructions"], "AGENTS.md ready for Code requests")

    def test_development_image_from_dotenv_requires_workspace_and_can_be_disabled(self):
        settings = self.workspace.parent / ".env"
        settings.write_text("INQUIRY_DEV_IMAGE=fixture:rust\n")
        with patch("inquiry_loop.paths.ENV_FILE", settings), patch.dict(os.environ):
            os.environ.pop("INQUIRY_DEV_IMAGE", None)
            client = self.open_client(db=None)
            self.assertEqual(self.state(client)["development"], "Enabled for Code (fixture:rust)")
            self.assertIn("fixture:rust", str(self.run_command("/status", client=client)))
            self.assertEqual(self.state(self.open_client(db=None, dev_image=""))["development"], "Disabled")
            self.assertIn("other", self.state(self.open_client(db=None, dev_image="other"))["development"])
            with TestClient(create_app(db=None), base_url=ORIGIN) as chat:
                chat.get("/")
                self.assertEqual(self.state(chat)["development"], "Disabled")
            with self.assertRaisesRegex(ValueError, "workspace"):
                create_app(db=None, dev_image="explicit")

    def test_code_runs_a_development_command_with_an_opt_in_image(self):
        call = {"id": "compile", "function": {
            "name": "run_workspace", "arguments": '{"program":"cargo","args":["test"]}',
        }}
        model = SimpleNamespace(model="fixture", close=Mock(),
                                respond=Mock(side_effect=[ModelResponse([call], ""), ModelResponse([], "Built.")]))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model) as create,
              patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory):
            factory.return_value.run.return_value = {"exit_code": 0, "stdout": "tests passed"}
            client = self.open_client(db=None, backend="openai", dev_image="dev-image")
            self.run_command("/code", client=client)
            events = self.run_command("Run Cargo tests", client=client)
        self.assertTrue(create.call_args.kwargs["development_tools"])
        factory.return_value.run.assert_called_once_with(program="cargo", args=["test"])
        factory.return_value.close.assert_called_once()
        tool, = [event["payload"]["observation"] for event in events if event["kind"] == "tool_result"]
        self.assertEqual(tool["stdout"], "tests passed")

    def test_gpt_6_3_astra_web_code_uses_responses_with_reasoning_and_tools(self):
        client_api = Mock()
        call = {"type": "function_call", "call_id": "make-test", "name": "run_workspace",
                "arguments": '{"program":"make","args":["test"]}'}
        client_api.responses.create.side_effect = [
            SimpleNamespace(status="completed", output=[Mock(to_dict=Mock(return_value=call))],
                            output_text="", usage=None),
            SimpleNamespace(status="completed", output=[], output_text="Tests passed.", usage=None),
        ]
        with (patch("openai.OpenAI", return_value=client_api),
              patch("inquiry_loop.web.workspace.DevelopmentRunner") as factory):
            factory.return_value.run.return_value = {"exit_code": 0, "stdout": "passed"}
            client = self.open_client(db=None, dev_image="dev-image")
            self.assertEqual(self.run_command("/model openai gpt-6.3-astra", client=client), [])
            self.run_command("/code", client=client)
            self.assertEqual(self.run_command("/effort high", client=client), [])
            events = self.run_command("Run the tests.", client=client)
        first, second = [request.kwargs for request in client_api.responses.create.call_args_list]
        self.assertEqual(first["model"], "gpt-6.3-astra")
        self.assertEqual(first["reasoning"], {"effort": "high"})
        self.assertIn("run_workspace", [tool["name"] for tool in first["tools"]])
        self.assertEqual(second["input"][-1]["type"], "function_call_output")
        self.assertEqual(second["input"][-1]["call_id"], "make-test")
        client_api.chat.completions.create.assert_not_called()
        factory.return_value.run.assert_called_once_with(program="make", args=["test"])
        outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
        self.assertEqual(outcome["answer"], "Tests passed.")

    def test_qwen4_effort_follows_saved_session_across_restart_and_same_model_resume(self):
        def load(*args, **kwargs):
            return SimpleNamespace(model="qwen4-35b-a3b-instruct-e3-t2-m18", base_url="http://localhost/v1",
                                   reasoning_efforts=("off", "low", "high", "xhigh"), reasoning_effort="off",
                                   respond=Mock(return_value=ModelResponse([], "Done.")), close=Mock())

        with patch("inquiry_loop.web.controller.agent.create_model", side_effect=load):
            first = self.open_client(db=self.db, backend="moe")
            self.run_command("First chat", client=first)
            sid = self.state(first)["session"]
            self.assertTrue(sid)
            self.run_command("/effort high", client=first)
            fresh = self.open_client(db=self.db, backend="moe")
            self.run_command("/resume " + sid, client=fresh)
            self.assertEqual(self.state(fresh)["effort"], "high")
            self.run_command("/new", client=fresh)
            self.run_command("/effort off", client=fresh)
            self.run_command("Second chat", client=fresh)
            other = self.state(fresh)["session"]
            self.assertNotEqual(other, sid)
            for session, effort in [(sid, "high"), (other, "off")]:
                self.run_command("/resume " + session, client=fresh)
                self.assertEqual(self.state(fresh)["effort"], effort)

    def test_web_code_deletes_one_workspace_file(self):
        path = self.workspace / "draft.txt"
        path.write_text("obsolete")
        call = {"id": "delete", "function": {"name": "delete_file", "arguments": '{"path":"draft.txt"}'}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([call], ""), ModelResponse([], "Deleted.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=None, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Delete draft.txt", client=client)
        self.assertFalse(path.exists())
        result, = [event["payload"] for event in events if event["kind"] == "tool_result"]
        self.assertEqual(result["name"], "delete_file")
        self.assertTrue(result["observation"]["deleted"])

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
            self.assertEqual(client.post("/api/commands", auth=credentials, headers={"Origin": lan_origin},
                                         json={"id": str(uuid4()), "text": "/skill run-native",
                                               "native_token": "forged"}).status_code, 403)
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

    def test_lan_dashboards_during_chat(self):
        host = "192.168.250.142"
        origin = f"http://{host}:8765"
        credentials = ("inquiry", "a dedicated fixture password")
        started, release = Event(), Event()

        def respond(*args, **kwargs):
            started.set()
            if not release.wait(10):
                raise TimeoutError("Dashboard checks did not finish.")
            return ModelResponse([], "LAN answer.")

        model = SimpleNamespace(model_id="fixture", respond=respond, close=Mock())
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            app = create_app(db=None, backend="strata", model="fixture", lan_host=host,
                             lan_password=credentials[1], base_url="http://strata.example:8080/v1")
        # Only the chat client runs the shared application's lifespan.
        with (patch.object(strata_eng, "dashboard_metrics", return_value={"live": {"state": "busy"}}),
              TestClient(app, base_url=origin, client=("192.168.250.20", 50000)) as chat):
            chat.auth = credentials
            self.assertEqual(chat.get("/").status_code, 200)
            command = {"id": str(uuid4()), "text": "Hello"}
            try:
                self.assertEqual(chat.post("/api/commands", json=command,
                                           headers={"Origin": origin}).status_code, 202)
                self.assertTrue(started.wait(3))
                for address in (host, "192.168.250.21"):
                    with closing(TestClient(app, base_url=origin, client=(address, 50001))) as monitor:
                        self.assertEqual(monitor.get("/dashboard").status_code, 401)
                        monitor.auth = credentials
                        self.assertEqual(monitor.get("/dashboard").status_code, 200)
                        self.assertEqual(monitor.get("/api/dashboard").json()["live"]["state"], "busy")
                        other = {"id": str(uuid4()), "text": "Another prompt"}
                        self.assertEqual(monitor.post("/api/commands", json=other,
                                                      headers={"Origin": origin}).status_code, 409)
            finally:
                release.set()
            self.assertIn("LAN answer.", chat.get(f"/api/commands/{command['id']}/events").text)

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

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_AUTO_COMPACT="true",
                INQUIRY_CONTEXT_LIMIT="32768", INQUIRY_COMPACT_KEEP_TURNS="0",
                INQUIRY_HISTORY_PREVIEW_CHARS="1024", INQUIRY_OBSERVATION_PREVIEW_CHARS="1024")
    def test_manual_compaction_below_threshold_preserves_code_history(self):
        contents = "sample " * 200
        (self.workspace / "agent.py").write_text(contents)
        call = {"id": "read", "function": {"name": "read_file", "arguments": '{"path":"agent.py"}'}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([call], ""), ModelResponse([], "Read."), ModelResponse([], "Done.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="openai")
            self.assertIn('data-command="/compact"', client.get("/").text)
            self.run_command("/code", client=client)
            self.run_command("Inspect", client=client)
            sid = self.state(client)["session"]
            with closing(SessionStore(self.db)) as store:
                original = store.get_session(sid)
                notice, = self.run_command("/compact", client=client)
                self.assertEqual(notice["kind"], "notice")
                self.assertIn("estimated history", notice["payload"]["message"])
                self.assertEqual(self.state(client)["compact_through"], 1)
                self.assertEqual(model.respond.call_count, 2)
                self.assertEqual(len(store.runs(sid)), 1)
                saved = store.get_session(sid)
                for key in ("history_json", "replay_items_json"):
                    self.assertEqual(original[key], saved[key])
            self.run_command("Continue", client=client)
            result, = [m for m in model.respond.call_args.args[0] if m["role"] == "tool"]
            self.assertEqual(result["tool_call_id"], "read")
            self.assertIn("partial_preview", json.loads(result["content"]))
            self.run_command("/compact off", client=client)
            self.assertEqual(self.state(client)["compact_through"], 0)
            self.assertEqual(model.respond.call_count, 3)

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

    @patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})
    def test_code_tool_recovery_streams_once_and_persists_only_the_fresh_edit(self):
        call = {"id": "edit", "function": {"name": "write_file", "arguments": json.dumps({
            "path": "agent.py", "old_text": "True", "content": "False"})}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelTokenLimitError("limit", cause="output", has_tools=True, text="private fragment"),
            ModelResponse([call], ""), ModelResponse([], "Edited.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Make it false", client=client)
            self.assertEqual(events[-1]["payload"]["status"], "completed")
            self.assertEqual([e["kind"] for e in events].count("tool_recovery"), 1)
            self.assertEqual([e["kind"] for e in events].count("tool_started"), 1)
            self.assertEqual((self.workspace / "agent.py").read_text(), "fixture = False\n")
            with closing(SessionStore(self.db)) as store:
                session, = [s for s in store.list_sessions() if s["mode"] == "code"]
                saved = store.get_session(session["id"])["history_json"]
                self.assertIn("edit", saved)
                self.assertNotIn("one smaller operation", saved)
                self.assertNotIn("private fragment", str([events, saved]))

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_OBSERVATION_PREVIEW_CHARS="1024")
    def test_older_read_preview_keeps_full_file_in_saved_history(self):
        text = "a" * 1500 + "middle" + "b" * 1500
        (self.workspace / "agent.py").write_text(text)
        call = {"id": "read", "function": {"name": "read_file", "arguments": '{"path":"agent.py"}'}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([call], ""), ModelResponse([], "Read."), ModelResponse([], "Done.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="openai")
            self.run_command("/code", client=client)
            self.run_command("Read the file", client=client)
            events = self.run_command("What was the file name?", client=client)
        self.assertEqual(model.respond.call_count, 3)
        self.assertIn(text, str(model.respond.call_args_list[1].args[0]))
        result, = [m for m in model.respond.call_args.args[0] if m["role"] == "tool"]
        self.assertEqual(json.loads(result["content"])["partial_preview"]["omitted_characters"], len(text) - 1024)
        self.assertIn("older observations compacted 1", events[-1]["payload"]["token_summary"])
        with closing(SessionStore(self.db)) as store:
            session, = [s for s in store.list_sessions() if s["mode"] == "code"]
            history = json.loads(store.get_session(session["id"])["history_json"])
            saved, = [m for m in history if m["role"] == "tool"]
            self.assertEqual(json.loads(saved["content"])["content"], text)

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_TOKEN_RECOVERY="false")
    def test_completed_write_compacts_only_in_the_model_prompt(self):
        content = "large file text\n" * 200
        args = json.dumps({"path": "draft.txt", "content": content})
        call = {"id": "save", "function": {"name": "write_file", "arguments": args}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([call], ""), ModelResponse([], "Saved.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Save draft", client=client)
        self.assertEqual(model.respond.call_count, 2)
        self.assertEqual((self.workspace / "draft.txt").read_text(), content)
        prompt = model.respond.call_args.args[0]
        self.assertEqual(prompt[-1]["tool_call_id"], "save")
        self.assertNotIn("large file text", str(prompt))
        summary = events[-1]["payload"]["token_summary"]
        self.assertIn("Estimated arguments by tool write_file", summary)
        self.assertIn("writes compacted 1", summary)
        with closing(SessionStore(self.db)) as store:
            session, = [s for s in store.list_sessions() if s["mode"] == "code"]
            history = json.loads(store.get_session(session["id"])["history_json"])
            saved, = [m for m in history if m.get("tool_calls")]
            self.assertEqual(saved["tool_calls"][0]["function"]["arguments"], args)

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_TOKEN_RECOVERY="false")
    def test_duplicate_reads_preserve_saved_observations_and_report_prompt_savings(self):
        def read(identifier):
            return ModelResponse([{"id": identifier, "function": {"name": "read_file",
                                   "arguments": json.dumps({"path": "agent.py"})}}], "")

        content = "fixture = True\n" * 100
        (self.workspace / "agent.py").write_text(content)
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            read("first"), read("second"), ModelResponse([], "Done")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="openai")
            self.run_command("/code", client=client)
            events = self.run_command("Read twice", client=client)
        self.assertEqual(model.respond.call_count, 3)
        self.assertEqual([e["kind"] for e in events].count("tool_result"), 2)
        results = [json.loads(m["content"]) for m in model.respond.call_args.args[0] if m["role"] == "tool"]
        self.assertIn("duplicate", results[0])
        self.assertEqual(results[1]["content"], content)
        summary = events[-1]["payload"]["token_summary"]
        self.assertIn("duplicate results compacted 1", summary)
        self.assertIn("history 0, current request 3, tool arguments 10", summary)
        with closing(SessionStore(self.db)) as store:
            session, = [s for s in store.list_sessions() if s["mode"] == "code"]
            history = json.loads(store.get_session(session["id"])["history_json"])
            self.assertEqual([json.loads(m["content"])["content"] for m in history if m["role"] == "tool"],
                             [content, content])

    def test_web_continuation_displays_once_and_keeps_incomplete_answer_out_of_history(self):
        model = SimpleNamespace(model="fixture", model_id="fixture", reasoning_effort=None, close=Mock(),
            respond=Mock(side_effect=[ModelTokenLimitError("stop", text="The answer is ", cause="output"),
                                      ModelResponse([], "four."),
                                      ModelTokenLimitError("stop", text="Private prefix", cause="output"),
                                      ModelTokenLimitError("stop", text=" more", cause="output")]))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})):
            client = self.open_client(db=self.db, backend="strata", model="fixture")
            self.run_command("/chat", client=client)
            first = self.run_command("First", client=client)
            self.assertEqual([e["kind"] for e in first].count("answer_recovery"), 1)
            self.assertEqual(first[-1]["payload"]["answer"], "The answer is four.")
            second = self.run_command("Second", client=client)
            self.assertEqual(second[-1]["payload"]["status"], "incomplete")
            self.assertIn("Private prefix more", second[-1]["payload"]["answer"])
            self.assertEqual([m["content"] for m in self.state(client)["history"]],
                             ["First", "The answer is four."])

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="0",
                INQUIRY_MODEL_SUMMARIES="true", INQUIRY_HISTORY_PREVIEW_CHARS="1024")
    def test_summary_indicator_and_original_history(self):
        older = "Old answer. " * 300
        model = SimpleNamespace(model="fixture", model_id="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([], older), ModelResponse([], "A short note."), ModelResponse([], "Done.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="strata", model="fixture")
            self.run_command("/chat", client=client)
            self.run_command("First", client=client)
            events = self.run_command("Next", client=client)
            self.assertIn("1 generated", events[-1]["payload"]["token_summary"])
            self.assertEqual(self.state(client)["history"][1]["content"], older)
            self.assertIn("A short note.", model.respond.call_args.args[0][1]["content"])

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_COMPACT_KEEP_TURNS="1",
                INQUIRY_HISTORY_PREVIEW_CHARS="512")
    @patch.dict(os.environ, INQUIRY_MODEL_SUMMARIES="false")
    def test_chat_excerpts_preserve_visible_history_without_extra_calls(self):
        older = "Old " * 600
        recent = "Recent " * 400
        model = SimpleNamespace(model="fixture", model_id="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([], older), ModelResponse([], recent), ModelResponse([], "Done.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="strata", model="fixture")
            self.run_command("/chat", client=client)
            self.run_command("First", client=client)
            self.run_command("Next", client=client)
            events = self.run_command("Last", client=client)
            self.assertEqual(model.respond.call_count, 3)
            prompt = model.respond.call_args.args[0]
            self.assertLessEqual(len(prompt[1]["content"]), 512)
            self.assertEqual(prompt[3]["content"], recent)
            self.assertIn("history turns compacted 1", events[-1]["payload"]["token_summary"])
            self.assertEqual(self.state(client)["history"][1]["content"], older)

    @patch.dict(os.environ, INQUIRY_CONTEXT_COMPACTION="true", INQUIRY_AUTO_COMPACT="true",
                INQUIRY_CONTEXT_LIMIT="500", INQUIRY_COMPACT_THRESHOLD="0.80", INQUIRY_COMPACT_TARGET="0.50",
                INQUIRY_HISTORY_PREVIEW_CHARS="1024", INQUIRY_COMPACT_KEEP_TURNS="0")
    def test_auto_compaction_notice_precedes_inference_and_saved_chat_is_intact(self):
        older = "Old answer. " * 120
        model = SimpleNamespace(model="fixture", model_id="fixture", close=Mock(),
                                respond=Mock(side_effect=[ModelResponse([], older), ModelResponse([], "Done.")]))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=self.db, backend="strata", model="fixture")
            self.run_command("First", client=client)
            events = self.run_command("Next", client=client)
            notices = [e["payload"]["message"] for e in events if e["kind"] == "notice"]
            self.assertEqual(len(notices), 1)
            self.assertTrue(next(e["payload"] for e in events if e["kind"] == "notice")["tool_activity"])
            self.assertIn("Auto-compaction · estimated prompt", notices[0])
            self.assertIn("target met (250)", notices[0])
            self.assertEqual(model.respond.call_count, 2)
            self.assertLessEqual(len(model.respond.call_args.args[0][1]["content"]), 512)
            self.assertIn("history turns compacted 1", events[-1]["payload"]["token_summary"])
            self.assertEqual(self.state(client)["history"][1]["content"], older)

    def test_chat_context_retry_preserves_history(self):
        model = SimpleNamespace(model="fixture", model_id="fixture", reasoning_effort=None, respond=Mock(side_effect=[
            ModelResponse([], "First answer"), ModelTokenLimitError("Overflow", cause="context"),
            ModelResponse([], "Second answer", {"prompt_tokens": 20, "generation_tokens": 5})]))
        with (patch("inquiry_loop.web.controller.agent.create_model", return_value=model),
              patch.dict(os.environ, {"INQUIRY_TOKEN_RECOVERY": "true", "INQUIRY_RECOVERY_CALLS": "1"})):
            client = self.open_client(db=self.db, backend="strata", model="fixture")
            self.run_command("/chat", client=client)
            self.run_command("First", client=client)
            events = self.run_command("Second", client=client)
            self.assertEqual([e["kind"] for e in events].count("context_retry"), 1)
            outcome, = [e["payload"] for e in events if e["kind"] == "outcome"]
            self.assertIn("recoveries 1", outcome["token_summary"])
            self.assertEqual(outcome["omitted_turns"], 1)
            self.assertEqual([m["content"] for m in self.state(client)["history"]],
                             ["First", "First answer", "Second", "Second answer"])
            self.assertEqual(model.respond.call_args.args[0], [{"role": "user", "content": "Second"}])

    @patch.dict("os.environ", INQUIRY_CONTEXT_LIMIT="1024", INQUIRY_COMPACT_THRESHOLD="0.2")
    def test_successful_chat_reports_last_attempt_usage(self):
        model = Mock(model_id="fixture", max_tokens=128, max_context_tokens=512,
                     respond=Mock(return_value=ModelResponse([], "Ready", {"prompt_tokens": 100,
                                                                          "generation_tokens": 5})))
        with patch("inquiry_loop.web.controller.agent.create_model", return_value=model):
            client = self.open_client(db=None, backend="strata")
            self.run_command("/chat", client=client)
            events = self.run_command("Question", client=client)
            outcome, = [e["payload"] for e in events if e["kind"] == "outcome"]
            self.assertIn("prompt 100 · generated 5 · output cap 128", outcome["token_summary"])
            self.assertIn("remaining 407", outcome["token_summary"])
            self.assertIn("105 / 512 (20.5% of context)", outcome["token_summary"])
            self.assertIn("High context usage", outcome["token_summary"])

    @patch.dict("os.environ", {"INQUIRY_TOKEN_RECOVERY": "false"})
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
                    diagnostic, = [e["payload"] for e in events if e["kind"] == "model_token_limit"]
                    self.assertEqual({k: diagnostic[k] for k in counts}, counts)
                    self.assertEqual(diagnostic["cause"], "output")
                    self.assertIn("remaining 2896", diagnostic["summary"])
                    self.assertIn("Warning", diagnostic["summary"])
                    if db is not None:
                        outcome, = [event["payload"] for event in events if event["kind"] == "outcome"]
                        self.assertEqual(outcome["status"], "failed")
                        with closing(SessionStore(db)) as store:
                            diagnostics, = [event for event in store.events(outcome["run_id"])
                                            if event["kind"] == "model_token_limit"]
                        self.assertEqual(json.loads(diagnostics["payload_json"]), diagnostic)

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
        api.hf_hub_download.side_effect = lambda repo, filename, **options: f"/cache/{filename}"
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
            self.assertEqual([request.args[1] for request in api.hf_hub_download.call_args_list],
                             ["model-Q4.gguf", "mmproj-F16.gguf"])
            self.assertTrue(all(request.kwargs["revision"] == "revision"
                                for request in api.hf_hub_download.call_args_list))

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

    @unittest.skipUnless(shutil.which("git"), "Git is needed for workspace diff tests.")
    def test_workspace_git_diff_accepts_literal_paths(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.workspace, check=True, capture_output=True)

        git("init", "--quiet")
        paths = ["agent.py", "notes with spaces.md", "removed.txt", "literal[1].txt", "literal1.txt", "-option.txt"]
        for path in paths:
            (self.workspace / path).write_text("original\n")
        git("add", "--", *paths)
        git("-c", "user.name=Test", "-c", "user.email=test@example.test", "-c", "commit.gpgsign=false",
            "commit", "--quiet", "-m", "Baseline")
        for index, path in enumerate(paths):
            (self.workspace / path).write_text(f"changed {index}\n")
        (self.workspace / "removed.txt").unlink()
        git("add", "--", "notes with spaces.md")
        run = workspace_tools(self.workspace, db=self.workspace / "trace.sqlite3")["run_shell"]
        for command, expected in (
            ("git diff agent.py", "+changed 0"),
            ("git diff -- agent.py", "+changed 0"),
            ('git diff HEAD -- "notes with spaces.md"', "+changed 1"),
            ('git diff --cached "notes with spaces.md"', "+changed 1"),
            ("git diff -- removed.txt", "deleted file mode"),
            ('git diff -- "literal[1].txt"', "+changed 3"),
            ("git diff -- -option.txt", "+changed 5"),
        ):
            with self.subTest(command=command):
                result = run(command)
                self.assertEqual(result["exit_code"], 0, result["stderr"])
                self.assertIn(expected, result["stdout"])
                self.assertNotIn("+changed 4", result["stdout"])

        (self.workspace / "outside-link").symlink_to(self.workspace.parent / "outside.txt")
        for command in ("git diff --no-index agent.py ../outside.txt", "git diff ../outside.txt",
                        "git diff -- outside-link", "git diff -- .env", "git diff -- trace.sqlite3"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                run(command)

    @unittest.skipUnless(shutil.which("git"), "Git is needed for workspace log tests.")
    def test_workspace_git_log_supports_pretty_and_custom_formats(self):
        def git(*args):
            return subprocess.run(["git", *args], cwd=self.workspace, check=True, capture_output=True, text=True)

        git("init", "--quiet")
        git("add", "--", "agent.py")
        git("-c", "user.name=Test", "-c", "user.email=test@example.test", "-c", "commit.gpgsign=false",
            "commit", "--quiet", "-m", "Fixture subject", "-m", "Fixture body")
        commit = git("rev-parse", "HEAD").stdout.strip()
        run = workspace_tools(self.workspace)["run_shell"]
        custom = run('git log -1 --format="%H %s%n%b" HEAD')
        self.assertEqual(custom["exit_code"], 0, custom["stderr"])
        self.assertEqual(custom["stdout"].splitlines()[:2], [f"{commit} Fixture subject", "Fixture body"])
        fuller = run("git log -1 --pretty=fuller HEAD")
        self.assertEqual(fuller["exit_code"], 0, fuller["stderr"])
        self.assertIn("CommitDate:", fuller["stdout"])
        for command in ("git log --pretty=configured-alias HEAD", 'git log --format="%G?" HEAD'):
            with self.subTest(command=command), self.assertRaises(ValueError):
                run(command)

    def test_workspace_head_accepts_different_line_counts_and_checks_paths(self):
        lines = [f"Line {i}" for i in range(150)]
        (self.workspace / "test lines.py").write_text("\n".join(lines) + "\n")
        run = workspace_tools(self.workspace)["run_shell"]
        for option, count in (("-1", 1), ("-3", 3), ("-10", 10), ("-n 27", 27), ("-n120", 120)):
            with self.subTest(option=option):
                result = run(f'head {option} "test lines.py"')
                self.assertEqual(result["exit_code"], 0, result["stderr"])
                self.assertEqual(result["stdout"].splitlines(), lines[:count])
        with self.assertRaises(ValueError):
            run("head -10 ../outside.txt")
        with self.assertRaises(ValueError):
            run("head -n invalid agent.py")


class WorkerPreviewTests(unittest.TestCase):
    @patch("inquiry_loop.worker_monitor.status_rows")
    def test_local_only(self, rows):
        rows.return_value = {"Worker": "Online", "Active requests": "3"}
        with TemporaryDirectory() as folder:
            db = Path(folder) / "worker.sqlite3"
            peer = ("127.0.0.1", 4567)
            with TestClient(create_app(db=db), base_url=ORIGIN, client=peer) as client:
                self.assertEqual(client.get("/").status_code, 200)
                rows.assert_not_called()
                page = client.get("/worker")
                self.assertIn("<dd>3</dd>", page.text)
                self.assertEqual(page.headers["Cache-Control"], "no-store")
                self.assertEqual(client.get("/assets/worker.css").status_code, 200)
            with TestClient(create_app(db=db), base_url=ORIGIN, client=("192.168.1.2", 4567)) as client:
                self.assertEqual(client.get("/worker").status_code, 404)
            password = "local-test-password"
            app = create_app(db=db, lan_host="192.168.1.1", lan_password=password)
            with TestClient(app, base_url="http://192.168.1.1:8765", client=("192.168.1.2", 4567)) as client:
                self.assertEqual(client.get("/worker", auth=("inquiry", password)).status_code, 404)
            rows.assert_called_once()
