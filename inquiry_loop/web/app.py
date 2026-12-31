"""FastAPI service and resumable run streams for local or private LAN access."""

import asyncio
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from hashlib import sha256
import hmac
from html import escape
from ipaddress import ip_address, ip_network
import json
import os
from pathlib import Path
import secrets
import shlex
import sys
from threading import Event, Lock
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from inquiry_loop.token_budget import configured_max_steps
from inquiry_loop.dashboard import engine_metrics, snapshot
from inquiry_loop.development import configured_image
from inquiry_loop import monitor
from inquiry_loop.attachments import MAX_IMAGE_BYTES, ImageTooLarge, prepare_image
from inquiry_loop.cancellation import Cancellation
from inquiry_loop.connectors import Registry
from inquiry_loop.paths import STATE_DIR
from inquiry_loop.web.controller import Controller, is_prompt

STATIC = Path(__file__).with_name("static")
COOKIE = "inquiry_loop_local"
LAN_USERNAME = "inquiry"
_PRIVATE_LAN = tuple(ip_network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


def is_lan_address(value):
    try:
        address = ip_address(value)
    except ValueError:
        return False
    return any(address in network for network in _PRIVATE_LAN)


def _basic_auth_matches(header, expected_digest):
    scheme, _, encoded = header.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        credentials = b64decode(encoded, validate=True)
    except ValueError:
        return False
    return hmac.compare_digest(sha256(credentials).digest(), expected_digest)


def validated_image(value):
    """Accept only bounded inline raster images, never paths or remote URLs."""
    if len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 32:
        raise HTTPException(413, "Choose an image up to 10 MiB.")
    header, _, encoded = value.partition(',')
    formats = {'data:image/png;base64': 'PNG', 'data:image/jpeg;base64': 'JPEG',
               'data:image/webp;base64': 'WEBP', 'data:image/gif;base64': 'GIF'}
    if header not in formats:
        raise HTTPException(422, "Attach a PNG, JPEG, WebP or GIF image.")
    try:
        data = b64decode(encoded, validate=True)
        return prepare_image(data, 'Upload', expected=formats[header]).url
    except ImageTooLarge as exc:
        raise HTTPException(413, str(exc)) from None
    except ValueError:
        raise HTTPException(422, "Unable to read the attached image.") from None


class Command(BaseModel):
    image: str | None = None
    id: UUID
    text: str = Field(min_length=1, max_length=64_000)
    confirm_delete: bool = False
    native_token: str | None = Field(default=None, max_length=64)


class ProbeDecision(BaseModel):
    token: str = Field(min_length=1, max_length=64)
    approve: bool = Field(strict=True)


class Jobs:
    def __init__(self, controller):
        self.controller = controller
        self.controller.approve_probe = self.review_probe
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inquiry-loop")
        self.lock = Lock()
        self.items = {}
        self.requests = {}
        self.state = controller.state()
        self.active = None

    def review_probe(self, review):
        # The inference worker waits here. The decision endpoint must never queue
        # work on that same executor. Keep source and token out of session events.
        ready = Event()
        with self.lock:
            job = self.items[self.active]
            cancellation = job["cancellation"]
            index = len(job["events"])
            job["probe"] = (review.token, ready)
            job["events"].append(json.dumps({"kind": "probe_review", "payload": {
                "token": review.token, "text": review.text}}))
        try:
            while time.monotonic() < review.expires:
                cancellation.check()
                if ready.wait(.1):
                    cancellation.check()
                    return job["approved"] and time.monotonic() < review.expires
            return False
        finally:
            with self.lock:
                job.pop("probe", None)
                resolved = json.dumps({"kind": "probe_resolved", "payload": {}})
                job["events"][index] = resolved
                job["events"].append(resolved)

    def decide_probe(self, identifier, decision):
        with self.lock:
            job = self.items.get(identifier)
            if (self.active != identifier or not job or "probe" not in job
                    or decision.token != job["probe"][0] or job["probe"][1].is_set()):
                raise HTTPException(409, "This hardware review is no longer pending.")
            job["approved"] = decision.approve
            job["probe"][1].set()

    def submit(self, identifier, text, image=None, native_token=None):
        fingerprint = sha256(json.dumps([text, image, native_token]).encode()).digest()
        with self.lock:
            if identifier in self.requests:
                if self.requests[identifier] != fingerprint:
                    raise HTTPException(409, "This command ID already belongs to a different request.")
                return
            if self.active is not None:
                raise HTTPException(409, "Another command is running. Wait for it to finish.")
            if len(self.requests) >= 16384:
                raise HTTPException(507, "Restart the local web service to clear its command history.")
            if len(self.items) >= 32:
                del self.items[next(iter(self.items))]
            self.requests[identifier] = fingerprint
            words = text.split()
            cancellable = (native_token is not None or is_prompt(text) or words == ["/connectors", "gmail", "connect"]
                           or (len(words) > 1 and words[0] == "/skill" and words[1].strip("'\"") in ("verify", "validate", "repair")))
            cancellation = Cancellation() if cancellable else None
            self.items[identifier] = {"events": [], "done": False, "cancellation": cancellation}
            self.active = identifier
            self.executor.submit(self._execute, identifier, text, cancellation, image, native_token)

    def cancel(self, identifier):
        with self.lock:
            job = self.items.get(identifier)
            if job is None:
                raise HTTPException(404, "The command is no longer available.")
            cancellation = job["cancellation"]
            return identifier == self.active and cancellation is not None and cancellation.cancel()

    def _execute(self, identifier, text, cancellation, image, native_token):
        def emit(kind, payload):
            data = json.dumps({"kind": kind, "payload": payload}, ensure_ascii=False, default=str)
            with self.lock:
                self.items[identifier]["events"].append(data)

        try:
            self.controller.dispatch(text, emit, cancellation, image=image, native_token=native_token)
        except Exception as exc:
            if cancellation is not None and cancellation.seal():
                emit("stopped", {})
            else:
                emit("error", {"message": str(exc)})
        finally:
            try:
                state = self.controller.state()
            except Exception:
                state = self.state
                emit("error", {"message": "Could not refresh workspace state."})
            with self.lock:
                self.state = state
                self.items[identifier]["done"] = True
                self.active = None

    def snapshot(self):
        with self.lock:
            return {"state": self.state, "active": self.active}

    def read(self, identifier, offset):
        with self.lock:
            job = self.items.get(identifier)
            return (job["events"][offset:], job["done"]) if job is not None else None

    def close(self):
        with self.lock:
            if self.active and "probe" in self.items[self.active]:
                self.items[self.active]["cancellation"].cancel()
        self.executor.submit(self.controller.close)
        self.executor.shutdown(wait=True)

    def initialize(self):
        self.controller.initialize()
        self.state = self.controller.state()


def create_app(*, db=STATE_DIR / "web-sessions.sqlite3", workspace=None, backend="stub",
               model=None, model_path=None, base_url=None, max_steps=None, port=8765,
               lan_host=None, lan_password=None, dev_image=None):
    max_steps = configured_max_steps(max_steps)
    if lan_host is not None:
        if not is_lan_address(lan_host):
            raise ValueError("--lan-host requires a private IPv4 address assigned to this machine.")
        if lan_password is None or len(lan_password) < 16 or not lan_password.strip():
            raise ValueError("LAN access requires a password of at least 16 characters.")
        credential_digest = sha256(f"{LAN_USERNAME}:{lan_password}".encode()).digest()
        allowed_names = (lan_host,)
    else:
        credential_digest = None
        allowed_names = ("127.0.0.1", "localhost", "[::1]")
    port_suffix = f":{port}" if port != 80 else ""
    origins = {f"{name}:{port}": f"http://{name}{port_suffix}" for name in allowed_names}
    if port == 80:
        origins.update({name: f"http://{name}" for name in allowed_names})
    if workspace is not None:
        workspace = Path(workspace).expanduser()
        if os.name == "nt":
            from inquiry_loop.windows_workspace import pin
            with pin(workspace) as selected:
                workspace = selected
        else:
            workspace = workspace.resolve(strict=True)
    if workspace is not None and not workspace.is_dir():
        raise ValueError("Workspace must be a directory.")
    if dev_image and workspace is None:
        raise ValueError("The development runner requires --workspace.")
    dev_image = configured_image(dev_image) if workspace is not None else None
    controller = Controller(db=db, workspace=workspace, backend=backend, model=model,
                            model_path=model_path, base_url=base_url, max_steps=max_steps, dev_image=dev_image,
                            connectors=Registry() if lan_host is not None else None)
    controller.native_enabled = lan_host is None and sys.platform in ("linux", "darwin")
    jobs = Jobs(controller)
    token = secrets.token_urlsafe(32)

    def active_engine():
        backend = controller.models.backend or controller.backend
        options = controller.moe_options if backend == "moe" else controller.strata_options
        return backend, controller.models.model, options.get("base_url")

    def current():
        backend, model, url = active_engine()
        # Read only the cached state. SQLite belongs to the web executor thread.
        return snapshot(backend, model, controller.mode, jobs.active is not None,
                        jobs.state.get("session"), url)

    @asynccontextmanager
    async def lifespan(_):
        try:
            await asyncio.wrap_future(jobs.executor.submit(jobs.initialize))
            with monitor.publish("web", current):
                yield
        finally:
            await asyncio.to_thread(jobs.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        expected_origin = origins.get(request.headers.get("host", ""))
        origin = request.headers.get("origin")
        site = request.headers.get("sec-fetch-site")
        if (expected_origin is None or site not in {None, "none", "same-origin"}
                or (origin is not None and origin != expected_origin)
                or (request.method == "POST" and origin != expected_origin)):
            return JSONResponse({"detail": "Only same-origin requests to the configured address are accepted."},
                                status_code=403)
        if credential_digest is not None:
            if request.client is None or not is_lan_address(request.client.host):
                return JSONResponse({"detail": "LAN access requires a private IPv4 client."}, status_code=403)
            if not _basic_auth_matches(request.headers.get("authorization", ""), credential_digest):
                return JSONResponse({"detail": "Sign in to Inquiry Loop."}, status_code=401, headers={
                    "WWW-Authenticate": 'Basic realm="Inquiry Loop", charset="UTF-8"',
                    "Cache-Control": "no-store",
                })
        if request.url.path.startswith("/api/") and not hmac.compare_digest(
                request.cookies.get(COOKIE, "").encode(), token.encode()):
            return JSONResponse({"detail": "Open the local Inquiry Loop page first."}, status_code=403)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": (
                "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            ),
        })
        return response

    @app.get("/")
    async def page():
        response = FileResponse(STATIC / "index.html")
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
        return response

    @app.get("/assets/{name}")
    async def asset(name: str):
        if name not in {"app.js", "style.css", "favicon.png", "dashboard.js", "dashboard.css", "worker.css"}:
            raise HTTPException(404)
        return FileResponse(STATIC / name)

    @app.get("/worker")
    def worker_page(request: Request):
        from inquiry_loop.worker_monitor import status_rows

        try:
            local = request.client is not None and ip_address(request.client.host).is_loopback
        except ValueError:
            local = False
        if lan_host is not None or not local:
            raise HTTPException(404)
        cards = "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>"
                        for k, v in status_rows().items())
        return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Worker status · Inquiry Loop</title><link rel="stylesheet" href="/assets/worker.css">
</head><body><main><a href="/">Inquiry Loop</a>
<h1>Worker status</h1><p>Local snapshot · Refresh to probe the runtime again.</p>
<dl>{cards}</dl><a href="/worker">Refresh status</a></main></body></html>""")

    @app.get("/dashboard")
    async def dashboard_page():
        response = FileResponse(STATIC / "dashboard.html")
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
        return response

    @app.get("/api/dashboard")
    async def dashboard():
        """Backend-aware dashboard payload; tiles render only for data the engine provides."""
        backend, model, url = active_engine()
        label = {"strata": "Strata", "moe": "MoE Engine"}.get(backend, "llama.cpp")
        try:
            data = await asyncio.to_thread(engine_metrics, backend, model, url)
        except TimeoutError as exc:
            raise HTTPException(504, f"{label} server timed out.") from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(502, f"Cannot retrieve {label} metrics.") from exc
        if data is not None:
            return {**data, "backend": backend}
        raise HTTPException(404, "The dashboard is available for the Strata, MoE Engine and llama.cpp engines. "
                                 "Load a model with /model strata, /model moe or /model llama.")

    @app.get("/api/strata/dashboard")
    async def strata_dashboard():
        """Deprecated alias kept for bookmarks; use /api/dashboard."""
        return await dashboard()

    @app.get("/api/state")
    async def state():
        return jobs.snapshot()

    def builder_request(name=None, fields=None):
        # Serialize workspace access with commands on the controller thread.
        if controller.mode != "code" or not controller.workspace:
            raise HTTPException(409, "Choose a workspace and switch to Code first.")
        manager = controller.skills.manager
        try:
            if fields is None:
                return manager.builder_fields(name)
            manager.build(fields)
            change = manager.state()
            with jobs.lock:
                jobs.state = {**jobs.state, "skill_change": change}
            return change
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/skill-builder")
    async def builder_fields(name: str):
        return await asyncio.wrap_future(jobs.executor.submit(builder_request, name))

    @app.post("/api/skill-builder")
    async def preview_skill(fields: dict[str, str | list[str]]):
        return await asyncio.wrap_future(jobs.executor.submit(builder_request, fields=fields))

    @app.post("/api/commands", status_code=202)
    async def submit(command: Command, request: Request):
        text = command.text.strip()
        if command.native_token is not None:
            if (not controller.native_enabled or not request.client
                    or request.client.host not in ("127.0.0.1", "::1")):
                raise HTTPException(403, "Native approval requires a loopback connection.")
            if text != "/skill run-native" or command.image is not None:
                raise HTTPException(422, "Native approval accepts only the reviewed command.")
        if not text:
            raise HTTPException(422, "Enter a command or message.")
        if text.startswith(("/session", "/model", "'/session", '"/session')):
            try:
                parts = shlex.split(text)
            except ValueError:
                parts = []
            deletes = parts[:2] == ["/session", "delete"] or parts[:3] == ["/model", "delete", "confirm"]
            if deletes and not command.confirm_delete:
                raise HTTPException(422, "Confirm deletion before sending this command.")
        identifier = str(command.id)
        image = None
        if command.image is not None:
            if not is_prompt(text) or jobs.snapshot()['state']['mode'] == 'research':
                raise HTTPException(422, 'Attach images only to Chat or Code messages.')
            image = await asyncio.to_thread(validated_image, command.image)
        jobs.submit(identifier, text, image, command.native_token)
        return {"id": identifier}

    @app.post("/api/commands/{identifier}/probe")
    async def decide_probe(identifier: UUID, decision: ProbeDecision, request: Request):
        if (not controller.native_enabled or not request.client
                or request.client.host not in ("127.0.0.1", "::1")):
            raise HTTPException(403, "Native approval requires a loopback connection.")
        jobs.decide_probe(str(identifier), decision)
        return {"accepted": True}

    @app.get("/api/commands/{identifier}/events")
    async def events(identifier: UUID, request: Request):
        identifier = str(identifier)
        if jobs.read(identifier, 0) is None:
            raise HTTPException(404, "The command is no longer available.")
        try:
            offset = max(0, int(request.headers.get("last-event-id", "0")))
        except ValueError:
            offset = 0

        async def stream():
            cursor = offset
            while not await request.is_disconnected():
                updates = jobs.read(identifier, cursor)
                if updates is None:
                    yield 'event: update\ndata: {"kind":"error","payload":{"message":"The run buffer expired."}}\n\n'
                    yield "event: done\ndata: {}\n\n"
                    break
                batch, done = updates
                for event in batch:
                    cursor += 1
                    yield f"id: {cursor}\nevent: update\ndata: {event}\n\n"
                if done:
                    yield "event: done\ndata: {}\n\n"
                    break
                if not batch:
                    yield ": waiting\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.post("/api/commands/{identifier}/cancel")
    async def cancel(identifier: UUID):
        return {"accepted": jobs.cancel(str(identifier))}

    return app
