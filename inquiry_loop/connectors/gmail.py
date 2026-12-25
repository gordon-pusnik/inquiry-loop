"""One read-only Gmail grant per Google Desktop client and macOS login."""

import json
import secrets
import time
from typing import Protocol

from inquiry_loop.cancellation import RequestCancelled
from . import Account
from .google_oauth import GoogleOAuth, ExpiredGrant, desktop_client


class CredentialStore(Protocol):
    def load(self) -> str | None: ...
    def save(self, value: str) -> None: ...
    def delete(self) -> None: ...


class Keychain:
    service = "Inquiry Loop Gmail"

    def __init__(self, client):
        self.client = client

    def _call(self, method, *args):
        try:
            from keyring.backends.macOS import Keyring
            return getattr(Keyring(), method)(self.service, self.client, *args)
        except Exception:
            raise RuntimeError("Gmail requires macOS Keychain. Install requirements.txt, unlock your login "
                               "keychain and allow Inquiry Loop access. No file fallback is used.") from None

    def load(self):
        return self._call("get_password")

    def save(self, value):
        self._call("set_password", value)

    def delete(self):
        self._call("delete_password")


class Gmail:
    name = "gmail"
    tools = ()  # Mailbox tools arrive in M3.
    actions = ("connect", "refresh", "disconnect", "revoke")

    def __init__(self, path=None, *, oauth=None, store=None):
        self._path = path
        self._oauth = oauth
        self._store = store
        self._access = None

    def _read(self):
        if self._oauth is None:
            self._oauth = GoogleOAuth(*desktop_client(self._path))
        if self._store is None:
            self._store = Keychain(self._oauth.client)
        value = self._store.load()
        if value is None:
            self._access = None
            return Account(), None
        try:
            record = json.loads(value)
            label, revision, token = record["email"], record["revision"], record["refresh"]
            if (not isinstance(label, str) or not label.isprintable() or "@" not in label
                    or type(revision) is not int or not isinstance(token, str) or not token):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("Invalid Gmail entry. Remove Inquiry Loop Gmail in Keychain Access and reconnect.") from None
        return Account(label, True, frozenset({"read"}), revision), token

    def account(self):
        return self._read()[0]

    def allows_model(self, account, model):
        return False

    def execute(self, account, tool, arguments):
        raise PermissionError("Gmail mailbox tools are unavailable.")

    def _save(self, account, refresh):
        self._store.save(json.dumps(dict(email=account.label, revision=account.revision, refresh=refresh)))

    def _cache(self, account, reply):
        self._access = (account, time.monotonic() + reply["expires_in"] - 60, reply["access_token"])

    def access_token(self, account, *, force=False):
        current, refresh = self._read()
        if not refresh or current != account:
            raise PermissionError("Gmail authorization changed. Check /connectors gmail.")
        if not force and self._access and self._access[0] == current and self._access[1] > time.monotonic():
            return self._access[2]
        try:
            reply = self._oauth.refresh(refresh)
        except ExpiredGrant:
            self._access = None
            if self._read() == (current, refresh):
                self._store.delete()
            raise
        if self._read() != (current, refresh):
            raise PermissionError("Gmail authorization changed during refresh.")
        rotated = reply.get("refresh_token")
        if rotated and rotated != refresh:
            self._save(current, rotated)
        self._cache(current, reply)
        return self._access[2]

    def manage(self, action, cancellation=None):
        account, refresh = self._read()
        if action == "connect":
            if refresh:
                return f"Gmail already connected as {account.label}. Disconnect before switching accounts."
            try:
                email, reply = self._oauth.authorize(cancellation)
            except (KeyboardInterrupt, RequestCancelled):
                return "Gmail sign-in cancelled."
            if cancellation and cancellation.seal():
                return "Gmail sign-in cancelled."
            if self._read()[1]:
                raise RuntimeError("Gmail was connected elsewhere. Check /connectors gmail.")
            account = Account(email, True, frozenset({"read"}), secrets.randbits(96))
            self._save(account, reply["refresh_token"])
            self._cache(account, reply)
            return f"Connected Gmail as {email} with read-only access."
        if not refresh:
            return "No local Gmail connection. Use /connectors gmail connect."
        if action == "refresh":
            self.access_token(account, force=True)
            return f"Refreshed Gmail access for {account.label}."
        if action not in ("disconnect", "revoke"):
            raise ValueError("Unknown Gmail action.")
        self._access = None
        self._store.delete()
        if action == "revoke":
            try:
                self._oauth.revoke(refresh)
            except RuntimeError:
                return ("Disconnected locally. Google revocation was not confirmed. "
                        "Remove the app at https://myaccount.google.com/connections.")
            return "Gmail disconnected locally and Google access revoked."
        return "Gmail disconnected locally. Google authorization remains until revoked in your Google Account."
