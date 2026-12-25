"""Google desktop OAuth. Only the browser callback uses an HTTP loopback address."""

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import time
from urllib.parse import parse_qs, urlencode, urlsplit
import webbrowser

import httpx

SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN = "https://oauth2.googleapis.com/token"
REVOKE = "https://oauth2.googleapis.com/revoke"
PROFILE = "https://gmail.googleapis.com/gmail/v1/users/me/profile"


class ExpiredGrant(RuntimeError):
    pass


def desktop_client(path):
    try:
        file = Path(path).expanduser()
        if not file.is_absolute():
            raise ValueError
        config = json.loads(file.read_text(encoding="utf-8"))["installed"]
        client, secret = config["client_id"], config["client_secret"]
        if not (isinstance(client, str) and client.endswith(".apps.googleusercontent.com")
                and isinstance(secret, str) and secret):
            raise ValueError
        return client, secret
    except (OSError, KeyError, ValueError, TypeError):
        raise RuntimeError("Set INQUIRY_GMAIL_CLIENT_FILE to the absolute path of a Google Desktop app JSON file.") from None


def browser_code(client, verifier, cancellation, *, timeout=180):
    state = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    result = []

    class Callback(BaseHTTPRequestHandler):
        timeout = 2

        def log_message(self, *args):
            pass  # The request line contains a single-use code.

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query, max_num_fields=32)
            except ValueError:
                self.send_error(400)
                return
            if (url.path != "/" or self.headers.get("Host") != host
                    or query.get("state") != [state]):
                self.send_error(400)
                return
            codes = query.get("code", [])
            result.append(codes[0] if len(codes) == 1 and "error" not in query else None)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(b"Return to Inquiry Loop to check sign-in. You can close this tab.")

    if cancellation:
        cancellation.check()
    try:
        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            server.timeout = 0.25
            host = f"127.0.0.1:{server.server_port}"
            redirect = f"http://{host}/"
            url = AUTHORIZE + "?" + urlencode(dict(client_id=client, redirect_uri=redirect,
                scope=SCOPE, response_type="code", access_type="offline", prompt="consent",
                state=state, code_challenge=challenge, code_challenge_method="S256"))
            if not webbrowser.open(url):
                raise RuntimeError("Could not open the system browser. Check your default browser.")
            deadline = time.monotonic() + timeout
            while not result:
                if cancellation:
                    cancellation.check()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Gmail sign-in timed out. Start a new connection.")
                server.handle_request()
    except (OSError, webbrowser.Error):
        raise RuntimeError("Gmail sign-in requires a local browser and an available loopback port.") from None
    if not result[0]:
        raise RuntimeError("Gmail sign-in cancelled or denied.")
    return result[0], redirect


class GoogleOAuth:
    def __init__(self, client, secret, *, transport=None):
        self.client = client
        self._secret = secret
        self._transport = transport

    def _request(self, endpoint, *, data=None, token=None):
        try:
            with httpx.Client(timeout=15, trust_env=False, transport=self._transport) as http:
                response = (http.get(endpoint, headers={"Authorization": "Bearer " + token})
                            if token else http.post(endpoint, data=data))
            if endpoint == REVOKE and response.status_code == 200:
                return {}
            payload = response.json()
            if isinstance(payload, dict):
                if response.status_code == 200:
                    return payload
                if endpoint == TOKEN and payload.get("error") == "invalid_grant":
                    raise ExpiredGrant("Google authorization expired or revoked. Connect Gmail again.")
        except (httpx.HTTPError, ValueError, OSError):
            pass
        raise RuntimeError("Google request failed. Check connectivity, Gmail API access and Desktop app settings.")

    def _exchange(self, **fields):
        reply = self._request(TOKEN, data=dict(client_id=self.client, client_secret=self._secret, **fields))
        if (not isinstance(reply.get("access_token"), str) or not reply["access_token"]
                or type(reply.get("expires_in")) is not int or reply["expires_in"] <= 0
                or not isinstance(reply.get("token_type"), str) or reply["token_type"].lower() != "bearer"
                or ("refresh_token" in reply and not isinstance(reply["refresh_token"], str))
                or reply.get("scope", SCOPE) != SCOPE):
            raise RuntimeError("Google did not return a valid read-only Gmail token.")
        return reply

    def authorize(self, cancellation):
        verifier = secrets.token_urlsafe(64)
        code, redirect = browser_code(self.client, verifier, cancellation)
        if cancellation:
            cancellation.check()
        reply = self._exchange(grant_type="authorization_code", code=code,
                               redirect_uri=redirect, code_verifier=verifier)
        if not isinstance(reply.get("refresh_token"), str) or not reply["refresh_token"]:
            raise RuntimeError("Google did not grant offline access. Reconnect Gmail and grant consent.")
        email = self._request(PROFILE, token=reply["access_token"]).get("emailAddress")
        if not isinstance(email, str) or "@" not in email or not email.isprintable():
            raise RuntimeError("Google did not identify the Gmail account.")
        return email, reply

    def refresh(self, token):
        return self._exchange(grant_type="refresh_token", refresh_token=token)

    def revoke(self, token):
        self._request(REVOKE, data={"token": token})
