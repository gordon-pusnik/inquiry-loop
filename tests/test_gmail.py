import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx

from inquiry_loop import cli
from inquiry_loop.cancellation import Cancellation
from inquiry_loop.connectors import Registry, configured_registry
from inquiry_loop.connectors.gmail import Gmail, Keychain
from inquiry_loop.connectors.google_oauth import (ExpiredGrant, GoogleOAuth, PROFILE, REVOKE, SCOPE,
                                                  TOKEN, desktop_client)
from inquiry_loop.web.controller import Controller


class Memory:
    value = None

    def load(self):
        return self.value

    def save(self, value):
        self.value = value

    def delete(self):
        self.value = None


class GmailTests(unittest.TestCase):
    def setUp(self):
        self.store = Memory()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.client = "fixture.apps.googleusercontent.com"
        self.secret = "private-client-secret"
        self.config = self.root / "desktop.json"
        self.config.write_text(json.dumps({"installed": {"client_id": self.client, "client_secret": self.secret,
                                                        "token_uri": "https://unexpected.invalid"}}))
        self.enterContext(patch.dict(os.environ, INQUIRY_GMAIL_CLIENT_FILE=str(self.config)))
        self.requests = []
        self.error = None
        self.oauth = GoogleOAuth(*desktop_client(self.config), transport=httpx.MockTransport(self.google))
        self.gmail = Gmail(oauth=self.oauth, store=self.store)
        self.registry = Registry()
        self.registry.register(self.gmail)

    def google(self, request):
        self.requests.append(request)
        if self.error:
            return httpx.Response(400, json={"error": self.error, "error_description": self.secret})
        if str(request.url) == PROFILE:
            self.assertEqual(request.headers["authorization"], "Bearer private-access")
            return httpx.Response(200, json={"emailAddress": "me@example.com"})
        fields = parse_qs(request.content.decode())
        if str(request.url) == REVOKE:
            self.assertEqual(fields, {"token": ["private-refresh"]})
            return httpx.Response(200)
        self.assertEqual(str(request.url), TOKEN)
        self.assertEqual(fields["client_secret"], [self.secret])
        reply = dict(access_token="private-access", token_type="Bearer", scope=SCOPE, expires_in=3600)
        if "code" in fields:
            self.assertEqual(fields["code"], ["private-code"])
            reply["refresh_token"] = "private-refresh"
        else:
            self.assertEqual(fields["refresh_token"], ["private-refresh"])
        return httpx.Response(200, json=reply)

    def connect(self):
        with patch("inquiry_loop.connectors.google_oauth.browser_code", return_value=("private-code", "local")):
            return self.registry.command(["gmail", "connect"])

    def test_loopback_state_pkce_and_redaction(self):
        urls, statuses, workers = [], [], []

        def callback(query):
            with httpx.Client(trust_env=False) as browser:
                for state in ["wrong", query["state"][0]]:
                    response = browser.get(query["redirect_uri"][0], params=dict(code="private-code", state=state))
                    statuses.append(response.status_code)

        def launch(url):
            urls.append(url)
            worker = Thread(target=callback, args=(parse_qs(urlsplit(url).query),))
            workers.append(worker)
            worker.start()
            return True

        with (patch("webbrowser.open", side_effect=launch), contextlib.redirect_stderr(io.StringIO()) as captured):
            message = self.registry.command(["gmail", "connect"])
        workers[0].join(4)
        query = parse_qs(urlsplit(urls[0]).query)
        self.assertEqual(query["scope"], [SCOPE])
        self.assertEqual(query["access_type"], ["offline"])
        self.assertEqual(query["code_challenge_method"], ["S256"])
        fields = parse_qs(self.requests[0].content.decode())
        self.assertEqual(query["redirect_uri"], fields["redirect_uri"])
        verifier = fields["code_verifier"][0]
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        self.assertEqual(query["code_challenge"], [challenge])
        self.assertNotIn("private-", str([message, captured.getvalue(), urls, self.registry.status()]))
        self.assertEqual(statuses, [400, 200])

    def test_restart_expiry_refresh_and_disconnect(self):
        self.connect()
        self.assertNotIn("private-access", self.store.value)
        self.assertNotIn(self.secret, self.store.value)
        account = self.gmail.account()
        self.assertTrue(account.enabled)
        self.gmail.access_token(account)
        self.assertEqual(len(self.requests), 2)
        other = Gmail(oauth=self.oauth, store=self.store)
        self.assertEqual(other.account(), account)
        self.assertEqual(other.access_token(account), "private-access")
        self.assertEqual(len(self.requests), 3)
        with patch("inquiry_loop.connectors.gmail.time.monotonic", return_value=10**12):
            other.access_token(account)
        self.assertEqual(len(self.requests), 4)
        self.registry.command(["gmail", "disconnect"])
        self.assertIsNone(self.store.value)
        with self.assertRaises(PermissionError):
            other.access_token(account)
        self.assertEqual(len(self.requests), 4)

    def test_revoked_and_transient_grants(self):
        self.connect()
        self.error = "temporarily_unavailable"
        with self.assertRaises(RuntimeError) as error:
            self.gmail.manage("refresh")
        self.assertNotIn("private-", str(error.exception))
        self.assertTrue(self.gmail.account().enabled)
        self.error = "invalid_grant"
        with self.assertRaises(ExpiredGrant):
            self.gmail.manage("refresh")
        self.assertIsNone(self.store.value)
        self.assertFalse(self.gmail.account().enabled)

    def test_revoke_success_and_failure_clear_local_access(self):
        self.connect()
        self.assertIn("revoked", self.gmail.manage("revoke"))
        self.assertIsNone(self.store.value)
        self.connect()
        self.error = "invalid_token"
        self.assertIn("not confirmed", self.gmail.manage("revoke"))
        self.assertIsNone(self.store.value)

    def test_cancel_and_denied_consent_leave_no_credentials(self):
        cancellation = Cancellation()
        cancellation.cancel()
        with patch("webbrowser.open") as open_browser:
            self.assertIn("cancelled", self.gmail.manage("connect", cancellation))
            open_browser.assert_not_called()
        with patch("inquiry_loop.connectors.google_oauth.browser_code", side_effect=RuntimeError("denied")):
            with self.assertRaisesRegex(RuntimeError, "denied"):
                self.gmail.manage("connect")
        self.assertFalse(self.requests)
        self.assertIsNone(self.store.value)

    def test_configuration_and_storage_failure(self):
        with patch.object(Keychain, "load", return_value=None):
            self.assertEqual(configured_registry().status()[0]["state"], "unconfigured")
        with patch.dict("sys.modules", {"keyring.backends.macOS": None}):
            registry = configured_registry()
            self.assertEqual(registry.status()[0]["state"], "unavailable")
            with self.assertRaisesRegex(RuntimeError, "macOS Keychain"):
                registry.command(["gmail", "connect"])
        self.config.write_text('{"web": {}}')
        with self.assertRaisesRegex(RuntimeError, "Desktop app"):
            configured_registry().command(["gmail", "connect"])

    def test_cli_to_web_account_actions(self):
        with (patch("builtins.input", side_effect=["/connectors gmail connect", "/connectors gmail", "/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output,
              patch("inquiry_loop.connectors.google_oauth.browser_code", return_value=("private-code", "local"))):
            cli.run_interactive(None, backend="stub", connectors=self.registry)
        self.assertIn("me@example.com", output.getvalue())
        controller = Controller(db=None, workspace=self.root, backend="stub", model=None, model_path=None,
                                base_url=None, max_steps=3, connectors=self.registry)
        self.addCleanup(controller.close)
        events = []
        for action in ["", " refresh", " disconnect"]:
            controller.dispatch("/connectors gmail" + action, lambda kind, data: events.append(data))
        self.assertIn("Refreshed Gmail", str(events))
        self.assertNotIn("private-", str([events, output.getvalue(), controller.state()]))
        self.assertIsNone(self.store.value)
