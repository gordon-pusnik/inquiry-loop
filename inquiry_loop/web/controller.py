"""State and actions for one local browser workspace."""

from functools import partial
import json
from pathlib import Path
import shlex
import socket
import time
from uuid import uuid4

from inquiry_loop.connectors import HELP as CONNECTOR_HELP, configured_registry
from inquiry_loop.skills.manual import HELP as SKILL_HELP, ManualSkills
from inquiry_loop import agent, paths
from inquiry_loop.actions import (
    _evidence_threshold, _hub_models, _legacy_model_identity, _model_identity,
    _research_settings, _research_workflow, _run_chat, _snapshot_root, _switch_model, model_entries,
    local_model_path, numbered_model, preview_model_deletion,
)
from inquiry_loop.backends.stub_eng import StubModel
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.research import format_evidence_check
from inquiry_loop.response_types import RunContext, RunStatus, accepts_images
from inquiry_loop.development import development_status
from inquiry_loop.token_budget import load_recovery_settings, recovery_status
from inquiry_loop.session_store import SessionRunner, SessionStore
from inquiry_loop.workspace_instructions import read_workspace_instructions
from inquiry_loop.web.workspace import run_development_agent, workspace_tools

HELP = [
    ("/skills", SKILL_HELP),
    ("/connectors", CONNECTOR_HELP),
    ("/chat", "Chat with optional connector reads"),
    ("/code", "Run the coding agent in the selected workspace"),
    ("/research [off|shadow|enforce [threshold]]", "Research a public question"),
    ("/models openai|strata|moe|mlx|llama [TERM]", "List available or cached models"),
    ("/model NUMBER", "Select from the latest list"),
    ("/model BACKEND [ID_OR_PATH]", "Load a model"),
    ("/model delete NUMBER", "Preview and delete a cached MLX or GGUF model"),
    ("/model delete retry", "Finish the previous partial deletion"),
    ("/model unload", "Close the resident local model"),
    ("/effort [level]", "OpenAI low|medium|high|max, Qwen4 off|low|high|xhigh"),
    ("/search [--mlx|--gguf] TERM", "Find Hugging Face models"),
    ("/download OWNER/REPO [FILENAME]", "Download to the local cache"),
    ("/status", "View model, mode and development tools"),
    ("/compact [off]", "Shorten older context for this session or undo manual compaction"),
    ("/new", "Start a fresh conversation"),
    ("/sessions", "List saved sessions"),
    ('/session ID rename "TITLE"', "Rename a saved session"),
    ("/session delete ID|all", "Delete saved sessions and traces"),
    ("/resume ID", "Load the saved model and open its checkpoint"),
    ("/stats [ID]", "View run statistics"),
    ("/help", "Show available commands"),
    ("/quit", "End the workspace session"),
]


def is_prompt(text):
    return not text.startswith("/") and text.lower() not in {"quit", "exit"}


class Controller:
    def __init__(self, *, db, workspace, backend, model, model_path, base_url, max_steps, dev_image=None, connectors=None):
        load_recovery_settings()
        self.db = db
        self.workspace = workspace
        self.connectors = connectors if connectors is not None else configured_registry()
        self.skills = ManualSkills(workspace)
        self.backend = backend
        self.options = {"model": model, "model_path": model_path, "base_url": base_url}
        endpoint_options = {key: value for key, value in self.options.items()
                               if key in ("model", "base_url") and value is not None}
        self.strata_options = endpoint_options if backend == "strata" else {}
        self.moe_options = endpoint_options if backend == "moe" else {}
        self.max_steps = max_steps
        self.store = None
        self.native_enabled = False
        self.approve_probe = None
        self.native_review = None
        self.dev_image = dev_image
        factory = partial(agent.create_model, development_tools=True) if dev_image else agent.create_model
        self.models = InteractiveModels(factory, None, None)
        self.runners = {}
        self.listed_models = []
        self.catalog_args = []
        self.model_rows = {}
        self.deletion = None
        self.partial_deletion = None
        self.mode = "chat"
        self.evidence = _research_settings("shadow")
        self.volatile = []
        self.host = socket.gethostname()

    def close(self):
        try:
            self.models.close()
        finally:
            if self.store is not None:
                self.store.close()
                self.store = None

    def initialize(self):
        if self.db is not None and self.store is None:
            self.store = SessionStore(self.db)

    def _load_default(self):
        if self.models.model is None:
            options = {key: value for key, value in self.options.items() if value is not None}
            if self.backend == "stub":
                options["stub"] = True
            self.models.switch(self.backend, **options)

    def _runner(self):
        if self.store is None or self.models.model is None:
            return None
        backend = self.models.backend
        identity = _model_identity(self.models.model, backend)
        key = (backend, identity, self.mode)
        if key not in self.runners:
            self.runners[key] = SessionRunner(self.store, backend, identity, mode=self.mode,
                                              cwd=str(self.workspace) if self.workspace else None)
        return self.runners[key]

    def state(self):
        model = self.models.model
        runner = self._runner()
        backend = self.models.backend
        label = _model_identity(model, backend) if model is not None else None
        if model is not None and backend == "llama":
            label = str(model.model_path)
        revision = _snapshot_root(Path(label)) if label and backend in {"mlx", "llama"} else None
        history = self.volatile
        through = 0
        if runner is not None and runner.sid:
            try:
                session = self.store.get_session(runner.sid)
                history = json.loads(session["history_json"])
                through = session["compact_through"]
            except ValueError:
                runner.sid = None
            else:
                if runner.mode == "research":
                    # Each completed research run appends one assistant answer to the checkpoint.
                    answers = (message for message in history if message["role"] == "assistant")
                    checks_by_answer = self.store.completed_run_events(runner.sid, "evidence_check")
                    for answer, checks in zip(answers, checks_by_answer):
                        if checks:
                            answer["evidence_checks"] = [format_evidence_check(check) for check in checks]
        return {"windows_preview": paths.WINDOWS, "mode": self.mode, "backend": backend,
                "default_backend": self.backend, "model": label,
                "connectors": self.connectors.status(),
                "skills": self.skills.choices(self.mode),
                "skills_enabled": self.skills.enabled,
                "skills_auto": self.skills.auto,
                "skill_status": self.skills.status(self.mode),
                "skill_pin": self.skills.pinned_name(self.mode),
                "exportable_skills": list(self.skills.entries) if self.mode == "code" else [],
                "managed_skills": self.skills.manager.inventory() if self.mode == "code" else [],
                "skill_validation": self.skills.manager.validation_state() if self.mode == "code" else None,
                "skill_change": self.skills.manager.state() if self.mode == "code" else None,
                "development": development_status(self.dev_image),
                "native_enabled": self.native_enabled and self.mode == "code" and bool(self.workspace),
                "workspace_instructions": read_workspace_instructions(self.workspace)[1],
                "recovery": recovery_status(), "compact_through": through,
                "revision": revision.name if revision else None, "host": self.host,
                "accepts_images": accepts_images(model) if model is not None else None,
                "workspace": str(self.workspace) if self.workspace else None,
                "effort_options": list(self.models.effort_options),
                "effort": getattr(model, "reasoning_effort", None), "evidence": self.evidence,
                "session": runner.sid if runner else None, "tracing": self.db is not None,
                "sessions": self.store.list_sessions() if self.store is not None else [],
                "history": [message for message in history if message.get("role") in {"user", "assistant"}
                            and isinstance(message.get("content"), str) and message["content"]]}

    def _check_model_path(self, path):
        from huggingface_hub import constants

        configured = self.options["model_path"]
        if configured and path == Path(configured).expanduser().absolute():
            return
        cache = Path(constants.HF_HUB_CACHE).expanduser().absolute()
        if not path.resolve().is_relative_to(cache.resolve()) or not path.is_relative_to(cache):
            raise ValueError("Choose a file or snapshot in the configured Hugging Face cache.")

    def _saved_model_options(self, backend, identity, workspace):
        if backend == "stub":
            return {"stub": True}, None
        if backend == "openai":
            if not identity or any(char.isspace() for char in identity):
                raise ValueError("The saved session has no valid OpenAI model ID.")
            return {"model": identity}, None
        if backend in {"strata", "moe"}:
            options = self.moe_options if backend == "moe" else self.strata_options
            model, separator, _ = identity.rpartition(" @ ")
            if model and separator:
                return {**options, "model": model}, None
            raise ValueError(f"The saved session has no valid {backend} model and endpoint.")
        if backend == "airllm" and self.backend == "airllm":
            return {"model_path": self.options["model_path"]}, None
        if backend not in {"llama", "mlx"}:
            raise ValueError(f"The saved session requires {backend}. Start the web app with that backend configured.")

        saved_path = Path(identity).expanduser()
        configured = self.options["model_path"] if self.backend == backend else None
        if configured:
            trusted_path = Path(configured).expanduser()
            if saved_path == trusted_path or saved_path == trusted_path.resolve():
                return {"model_path": configured}, None
        if backend == "mlx" and not saved_path.is_absolute():
            local = workspace / saved_path
            if local.is_dir():
                path = local_model_path(backend, local, check_path=self._check_model_path)
                return {"model_path": str(path)}, identity
            from huggingface_hub.utils import validate_repo_id

            validate_repo_id(identity)
            return {"model": identity}, None
        if backend == "llama" and saved_path.suffix.lower() != ".gguf":
            # Older sessions keyed GGUFs by the underlying blob instead of their snapshot path.
            matches = [entry.path for entry in _hub_models().cached_models("llama", "")
                       if entry.path.resolve() == saved_path]
            if len(matches) != 1:
                raise ValueError("Select or restore the original cached GGUF variant before resuming this session.")
            saved_path = matches[0]
        path = local_model_path(backend, saved_path, check_path=self._check_model_path)
        return {"model_path": str(path)}, None

    def _resume_session(self, prefix):
        session = self.store.get_session(prefix)
        workspace = Path(self.workspace or Path.cwd()).resolve()
        if session["cwd"] != str(workspace):
            raise ValueError(f"Session working directory differs: {session['cwd']}; restart there or use /new.")
        backend, identity = session["backend"], session["model"]
        active = self.models.model

        def open_checkpoint(model, legacy=None):
            loaded_identity = _model_identity(model, backend)
            legacy_identity = _legacy_model_identity(model, backend)
            if legacy is not None and Path(loaded_identity).resolve() == (workspace / legacy).resolve():
                legacy_identity = legacy
            return SessionRunner(self.store, backend, loaded_identity, session["id"],
                                 legacy_model=legacy_identity, cwd=str(workspace))

        if active is not None and backend == self.models.backend and identity in (
                _model_identity(active, backend), _legacy_model_identity(active, backend)):
            runner = open_checkpoint(active)
        else:
            options, legacy = self._saved_model_options(backend, identity, workspace)
            runner = self.models.switch(backend, replace_active=True,
                                        validate=lambda model: open_checkpoint(model, legacy), **options)
        self.mode = runner.mode
        self.runners[(runner.backend, runner.model, runner.mode)] = runner
        if self.mode == "research":
            self.evidence = _research_settings("shadow")

    def _sync_skills(self, emit):
        model = self.models.model
        key = (self.models.backend, _model_identity(model, self.models.backend)) if model is not None else None
        self.skills.connect(self._runner(), self.mode, key, lambda msg: emit("notice", {"message": msg}),
                            store=self.store)

    def _request(self, text, emit, cancellation, image=None):
        if image and self.mode not in ('chat', 'code'):
            raise ValueError('Attach images only in Chat or Code.')
        attachment = {'image': image} if image else {}
        text, guidance, notice = self.skills.select(text, self.mode)
        emit("request", {"text": text, **attachment})
        if notice:
            emit("notice", {"message": notice})

        if cancellation is not None:
            cancellation.check()
        self._load_default()
        self._sync_skills(emit)
        model = self.models.model
        evidence_checks = []
        if isinstance(model, StubModel):
            model.i = 0
        if self.mode == "code":
            if self.workspace is None:
                raise ValueError("Configure a workspace with --workspace to run Code.")
            if self.dev_image:
                workflow = partial(run_development_agent, root=self.workspace, image=self.dev_image,
                                   db=self.db, verbose=False)
            else:
                workflow = partial(agent.run_agent, verbose=False, workspace_root=self.workspace,
                                   tools=workspace_tools(self.workspace, db=self.db), workspace_db=self.db)
        elif self.mode == "research":
            if isinstance(model, StubModel):
                raise ValueError("Research requires a real synthesis model.")
            workflow = _research_workflow(evidence_checks.append, self.evidence["evidence_check"],
                                          self.evidence.get("supported_cutoff"), verbose=False,
                                          warn=lambda message: emit("notice", {"message": message}))
        else:
            workflow = partial(_run_chat, connectors=self.connectors)
        workflow = self.skills.bind(workflow, self.mode, guidance,
                                    lambda message: emit("notice", {"message": message}),
                                    approve_probe=self.approve_probe if self.native_enabled else None)
        if image:
            if not accepts_images(model):
                raise ValueError('This model cannot receive images. Select a vision-capable model and retry.')
            workflow = partial(workflow, user_image=image)
        metrics = RequestMetrics(
            warn=lambda message: emit("notice", {"message": message}),
            detail=lambda message: emit("notice", {"message": message, "tool_activity": True}),
        )
        started = time.perf_counter()
        runner = self._runner()
        settings = self.evidence if self.mode == "research" else None
        if runner:
            result = runner.run(text, model, workflow, metrics, self.max_steps, run_settings=settings,
                                on_event=emit, cancellation=cancellation)
            answer, error, status, run_id = result.answer, result.error, result.status.value, result.run_id
        else:
            context = RunContext(emit=emit, cancellation=cancellation)
            try:
                answer = workflow(text, model, metrics=metrics, max_steps=self.max_steps, context=context)
            except RequestCancelled:
                context.status, answer = RunStatus.INTERRUPTED, ""
            if cancellation is not None and cancellation.seal():
                context.status, answer = RunStatus.INTERRUPTED, ""
            error, status, run_id = None, context.status.value, uuid4().hex
        interrupted = status == RunStatus.INTERRUPTED.value
        summaries = [] if interrupted else [format_evidence_check(check) for check in evidence_checks]
        if runner is None and not interrupted and status != RunStatus.INCOMPLETE.value:
            self.volatile = [{"role": "user", "content": text, **attachment},
                             {"role": "assistant", "content": answer, "evidence_checks": summaries}]
        emit("outcome", {"answer": answer, "error": error, "status": status, "run_id": run_id,
                         "token_summary": metrics.token_summary(),
                         "timing": metrics.summary(time.perf_counter() - started, self.models.backend),
                         "evidence_checks": summaries,
                         "omitted_turns": metrics.history_turns_omitted})

    def _sessions(self, command, args, emit):
        if self.store is None:
            raise ValueError("Session commands require tracing.")
        runner = self._runner()
        if command == "/compact":
            if runner is None:
                raise ValueError("Start or resume a saved conversation before using /compact.")
            emit("notice", {"message": runner.compact(self.models.model, args)})
        elif command == "/sessions" and not args:
            emit("sessions", {"items": self.store.list_sessions()})
        elif command == "/session" and len(args) == 3 and args[1] == "rename":
            sid, title = self.store.rename_session(args[0], args[2])
            emit("notice", {"message": f"Renamed session {sid} to {title}."})
        elif command == "/session" and len(args) == 2 and args[0] == "delete":
            if args[1] == "all":
                count = self.store.delete_all_sessions()
                for cached in self.runners.values():
                    cached.sid = None
                emit("notice", {"message": f"Deleted {count} saved sessions."})
            else:
                sid = self.store.delete_session(args[1])
                for cached in self.runners.values():
                    if cached.sid == sid:
                        cached.sid = None
                emit("notice", {"message": f"Deleted session {sid}."})
        elif command == "/resume" and len(args) == 1:
            self._resume_session(args[0])
        elif command == "/stats" and len(args) <= 1:
            stats = runner or SessionRunner(self.store, self.models.backend, None)
            emit("stats", {"text": stats.stats_text(args[0] if args else None)})
        else:
            raise ValueError('Use /sessions, /session ID rename "TITLE", /session delete ID|all, /resume ID, or /stats [ID].')

    def _list_models(self, args, emit):
        self.listed_models = model_entries(
            args, strata_base_url=self.strata_options.get("base_url"), moe_base_url=self.moe_options.get("base_url"))
        self.catalog_args = args
        self.model_rows = {}
        items = []
        for entry in self.listed_models:
            row = uuid4().hex if entry.cache_key is not None else None
            if row:
                self.model_rows[row] = entry
            items.append({"backend": entry.backend, "selector": entry.selector, "label": entry.label, "row": row})
        emit("models", {"items": items})

    def _model_deletion(self, args, emit):
        from inquiry_loop.providers.cache_delete import PartialDeletion, delete_cached_model

        if len(args) == 2 and args[0] == "cancel":
            if self.deletion is not None and self.deletion[0] == args[1]:
                self.deletion = None
            emit("notice", {"message": "Model deletion cancelled."})
            return
        if len(args) == 2 and args[0] == "confirm":
            if self.deletion is None or self.deletion[0] != args[1]:
                raise ValueError("This deletion preview expired. Preview the model again.")
            _, preview, retry = self.deletion
            self.deletion = None
            try:
                delete_cached_model(preview, retry=retry)
            except PartialDeletion as exc:
                self.partial_deletion = exc
                emit("model_delete_partial", {"message": str(exc), "remaining": exc.remaining})
                return
            if retry:
                self.partial_deletion = None
            emit("notice", {"message": f"Deleted cached model {preview.key.repo_id} [{preview.key.revision}]."})
            catalog_args = self.catalog_args
            self.listed_models = []
            self.model_rows.clear()
            if catalog_args and catalog_args[0] in ("mlx", "llama"):
                self._list_models(catalog_args, emit)
            return
        if len(args) != 1:
            raise ValueError("Use /model delete NUMBER or /model delete retry.")
        retry = args[0] == "retry"
        if retry:
            if self.partial_deletion is None:
                raise ValueError("There is no partial model deletion to retry.")
            preview = self.partial_deletion.preview
        else:
            entry = self.model_rows.get(args[0]) or numbered_model(args[0], self.listed_models)
            preview = preview_model_deletion(entry)
        token = uuid4().hex
        self.deletion = (token, preview, retry)
        details = preview.details()
        if retry:
            details.update(files=self.partial_deletion.remaining, estimated_space=None)
        emit("model_delete_preview", {**details, "token": token})

    def dispatch(self, text, emit, cancellation=None, *, image=None, native_token=None):
        from inquiry_loop.skills import native

        review, self.native_review = self.native_review, None
        if native_token is not None:
            if (not self.native_enabled or self.mode != "code" or not review
                    or text != "/skill run-native" or native_token != review.token):
                raise ValueError("Native approval expired. Review the source again.")
            report = native.execute(self.skills.manager, review, cancellation.check)
            emit("notice", {"message": report})
            return
        self.initialize()
        self._sync_skills(emit)
        text = text.strip()
        if is_prompt(text):
            self._request(text, emit, cancellation, image)
            return
        command, *args = shlex.split(text)
        if command == "/connectors":
            if args == ["gmail", "connect"]:
                emit("notice", {"message": "Complete Gmail sign-in in the system browser on this Mac."})
            emit("notice", {"message": self.connectors.command(args, cancellation=cancellation)})
        elif command == "/skill" and args[:1] == ["native"]:
            if not self.native_enabled or self.mode != "code" or len(args) < 3:
                raise ValueError("Native verification requires local Code mode. Use /skill native TOKEN|@NAME PATH [ARGS...]")
            self.native_review = native.prepare(self.skills.manager, args[1], args[2], args[3:])
            emit("native_review", {"token": self.native_review.token, "text": self.native_review.text})
        elif command == "/skill" and args == ["cancel-native"]:
            emit("notice", {"message": native.decline(self.skills.manager, review)})
        elif command in ("/skills", "/skill"):
            if command == "/skill" and args[:1] == ["repair"] and self.mode == "code":
                self._load_default()
            emit("notice", {"message": self.skills.command(command, args, self.mode, model=self.models.model,
                                                           image=self.dev_image, cancellation=cancellation)})
        elif command in {"/quit", "/exit", "quit", "exit"} and not args:
            self.skills = ManualSkills(self.workspace)
            self.models.close()
            self.runners.clear()
            self.listed_models = []
            self.catalog_args = []
            self.model_rows.clear()
            self.deletion = self.partial_deletion = None
            self.volatile = []
            self.mode = "chat"
            self.evidence = _research_settings("shadow")
        elif command == "/status" and not args:
            emit("notice", {"message": self.skills.status(self.mode)})
            emit("notice", {"message": f"Development tools: {development_status(self.dev_image)}"})
            _, workspace_status = read_workspace_instructions(self.workspace)
            emit("notice", {"message": f"Workspace instructions: {workspace_status}"})
        elif command == "/help" and not args:
            emit("help", {"items": HELP})
        elif command in {"/chat", "/code", "/new"} and not args:
            if command == "/new":
                self.skills.new_conversation(self.mode)
                self.runners.clear()
                self.mode = "chat" if paths.WINDOWS and not self.workspace else "code"
            else:
                self.mode = command[1:]
            self.volatile = []
        elif command == "/research":
            mode, *threshold = args or ["shadow"]
            if mode not in {"off", "shadow", "enforce"} or (threshold and (mode != "enforce" or len(threshold) != 1)):
                raise ValueError("Usage: /research [off|shadow|enforce [threshold]]")
            self.evidence = _research_settings(mode, _evidence_threshold(threshold[0]) if threshold else None)
            self.mode = "research"
            self.volatile = []
        elif command == "/models":
            self._list_models(args, emit)
        elif command == "/model":
            if args[:1] == ["delete"]:
                self._model_deletion(args[1:], emit)
                return
            if args == ["unload"]:
                unloaded = self.models.unload_local()
                self._sync_skills(emit)
                emit("notice", {"message": "Local model unloaded." if unloaded else "No local model is loaded."})
                return
            if args == [self.backend] and self.backend in {"stub", "airllm"}:
                options = {key: value for key, value in self.options.items() if value is not None}
                self.models.switch(self.backend, **({"stub": True} if self.backend == "stub" else options))
            else:
                _switch_model(self.models, args, self.listed_models, check_path=self._check_model_path,
                              strata_options=self.strata_options, moe_options=self.moe_options)
            self.volatile = []
        elif command in ("/effort", "/reasoning"):
            if args:
                if len(args) != 1:
                    raise ValueError("Usage: /effort [level]")
                self.models.set_reasoning_effort(args[0], self._runner())
        elif command in {"/search", "/download"}:
            downloaded = _hub_models().run_model_command(
                command, args, output=lambda message, **_: emit("notice", {"message": message}), observe=emit)
            if downloaded:
                backend, path = downloaded
                emit("download", {"backend": backend, "path": str(path)})
        elif command in {"/sessions", "/session", "/resume", "/stats", "/compact"}:
            self._sessions(command, args, emit)
        else:
            raise ValueError("Unknown command or arguments. Use /help for available commands.")
        if command in {"/resume", "/model", "/chat", "/code", "/research"}:
            self.models.restore_effort(self._runner())
        self._sync_skills(emit)
