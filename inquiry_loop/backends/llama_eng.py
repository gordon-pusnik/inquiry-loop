"""Run a local GGUF with a private llama.cpp server for the model's lifetime."""

from collections import deque
import json
from contextlib import ExitStack
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
from uuid import uuid4

from inquiry_loop.backends.llama_dashboard import completion_metrics, server_snapshot
from inquiry_loop.paths import ENV_FILE
from inquiry_loop.providers.cache_locks import model_cache_lease
from inquiry_loop.providers.hub_models import matching_projector
from inquiry_loop.response_types import EmptyModelResponse, ModelResponse, ModelTokenLimitError, reasoning_usage


def resolve_server(model_path=None):
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE, override=False)
    selected = model_path or os.environ.get("LLAMA_MODEL_PATH")
    if not selected:
        raise ValueError("llama.cpp needs a local GGUF file. Set --model-path or LLAMA_MODEL_PATH.")
    path = Path(selected).expanduser()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError(f"llama.cpp needs an existing .gguf model file: {path}")
    configured_server = os.environ.get("LLAMA_SERVER")
    if configured_server:
        binary = shutil.which(os.path.expanduser(configured_server))
    else:
        binary = shutil.which("llama-server") or shutil.which("llama")
    if not binary:
        raise ValueError("Could not find llama-server or llama. Install llama.cpp or set LLAMA_SERVER to its executable.")
    # Recent llama.cpp unified CLIs delegate `llama serve` to a shared router
    # service. Inquiry Loop needs a private, directly managed API server so its
    # random model alias and process lifecycle stay isolated. When the unified
    # binary has a sibling standalone server, prefer that server automatically.
    resolved = Path(binary).resolve()
    if resolved.name == "llama":
        standalone = resolved.with_name("llama-server")
        if standalone.is_file() and os.access(standalone, os.X_OK):
            binary = str(standalone)
    return path, binary


def _projector_path(model_path):
    configured = os.environ.get("LLAMA_MMPROJ_PATH")
    default_model = os.environ.get("LLAMA_MODEL_PATH")
    if configured and default_model and model_path.resolve() == Path(default_model).expanduser().resolve():
        path = Path(configured).expanduser().absolute()
        if path.suffix.lower() != ".gguf" or not path.is_file() or path.resolve() == model_path.resolve():
            raise ValueError("LLAMA_MMPROJ_PATH must be a separate, existing projector GGUF.")
        return path
    # Only auto-pair files from the selected repository revision. Arbitrary
    # local folders may contain projectors for unrelated models.
    snapshot = next((path for path in model_path.parents
                     if path.parent.name == "snapshots" and path.parent.parent.name.startswith("models--")), None)
    if snapshot is None:
        return None
    cache = snapshot.parent.parent.parent.resolve()
    directories = {model_path.parent, snapshot}
    candidates = {path.relative_to(snapshot).as_posix() for directory in directories for path in directory.iterdir()
                  if path.suffix.lower() == ".gguf" and path.is_file()
                  and path.resolve().is_relative_to(cache) and path.resolve() != model_path.resolve()}
    selected, _ = matching_projector(model_path.relative_to(snapshot).as_posix(), candidates)
    return snapshot / selected if selected else None


class LlamaModel:
    supports_cancellation = True

    def __init__(self, *, tool_schemas, model_path=None):
        path, binary = resolve_server(model_path)
        server_command = [binary]
        if Path(binary).stem.lower() == "llama":
            server_command.append("serve")

        self.model_path = path.absolute()
        self.model_id = str(self.model_path.resolve())
        self.tool_schemas = tool_schemas
        self.max_tokens = int(os.environ.get("LLAMA_MAX_TOKENS", "2048"))
        self.max_context_tokens = int(os.environ.get("LLAMA_CONTEXT_SIZE", "8192"))
        budget = os.environ.get("LLAMA_REASONING_BUDGET")
        try:
            self.reasoning_budget = int(budget) if budget is not None else None
        except ValueError:
            raise ValueError("LLAMA_REASONING_BUDGET must be -1 or a nonnegative integer.") from None
        if self.reasoning_budget is not None and self.reasoning_budget < -1:
            raise ValueError("LLAMA_REASONING_BUDGET must be -1 or a nonnegative integer.")
        gpu_layers = int(os.environ.get("LLAMA_GPU_LAYERS", "999"))
        timeout = int(os.environ.get("LLAMA_TIMEOUT", "300"))
        if not 0 < self.max_tokens < self.max_context_tokens or gpu_layers < 0 or timeout <= 0:
            raise ValueError("Require 0 < LLAMA_MAX_TOKENS < LLAMA_CONTEXT_SIZE, "
                             "nonnegative LLAMA_GPU_LAYERS, and positive LLAMA_TIMEOUT.")

        self.last_stats = {}
        # Bounded log of completed model calls for the dashboard's recent-requests table.
        self.recent_requests = deque(maxlen=12)
        self._process = self._client = None
        self.recovery_timeout = timeout
        self._launch_args = (server_command, gpu_layers, timeout)
        self._restart_required = False
        self._cache_lease = ExitStack()
        try:
            self._cache_lease.enter_context(model_cache_lease(self.model_path))
            self.projector_path = _projector_path(self.model_path)
            if self.projector_path is not None:
                self._cache_lease.enter_context(model_cache_lease(self.projector_path))
            self._launch(*self._launch_args)
        except BaseException:
            self.close()
            raise

    def _launch(self, server_command, gpu_layers, timeout):
        import httpx

        self._alias = f"inquiry-loop-{uuid4().hex}"
        key = uuid4().hex
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_ARG_")}
        env["LLAMA_API_KEY"] = key
        try:
            extra_args = shlex.split(os.environ.get("LLAMA_ARGS", ""))
        except ValueError as exc:
            raise ValueError(f"LLAMA_ARGS contains invalid shell-style quoting: {exc}") from None
        command = [
            *server_command, *extra_args,
            "--model", str(self.model_path), "--alias", self._alias, "--jinja", "--no-webui", "--metrics",
            "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
            "--ctx-size", str(self.max_context_tokens), "--gpu-layers", str(gpu_layers), "--no-context-shift",
            "--log-verbosity", "2",
        ]
        if self.reasoning_budget is not None:
            command.extend(["--reasoning-budget", str(self.reasoning_budget)])
        if self.projector_path is not None:
            command.extend(["--mmproj", str(self.projector_path)])
        with tempfile.TemporaryFile() as log:
            try:
                self._process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=subprocess.STDOUT)
                self._client = httpx.Client(
                    base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {key}"},
                    timeout=timeout, trust_env=False,
                )
                self._wait_until_ready(timeout)
            except RuntimeError as exc:
                self._stop_server()
                log.seek(max(0, log.seek(0, os.SEEK_END) - 2048))
                detail = log.read().decode(errors="replace").strip()
                if detail:
                    raise RuntimeError(f"{exc}\nllama-server: {detail.replace(key, '[redacted]')}") from exc
                raise
            except BaseException:
                self._stop_server()
                raise

    def _wait_until_ready(self, timeout):
        import httpx

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._process.poll()
            if status is not None:
                raise RuntimeError(f"llama-server exited during startup (status {status}). "
                                   "Check that the binary and GGUF are compatible and fit in memory.")
            try:
                if self._client.get("/health", timeout=1).status_code == 200:
                    models = self._client.get("/v1/models", timeout=1)
                    if models.is_success and any(item.get("id") == self._alias
                                                 for item in models.json().get("data", [])):
                        # Detect vision capability from server metadata
                        self._detect_vision_capability()
                        return
                    raise RuntimeError("llama-server did not identify the requested model on its loopback port.")
            except httpx.TransportError:
                pass
            time.sleep(0.1)
        raise RuntimeError("Timed out loading the GGUF in llama-server. Check available memory or increase LLAMA_TIMEOUT.")

    def _detect_vision_capability(self):
        """Query the server to determine if vision/multimodal is supported."""
        import httpx
        self.supports_vision = False
        self._engine_info = {}

        try:
            # Try /props endpoint first (newer llama.cpp versions)
            props_response = self._client.get("/props", timeout=2)
            if props_response.is_success:
                props = props_response.json()
                props = props if isinstance(props, dict) else {}
                settings = props.get("default_generation_settings")
                context = settings.get("n_ctx") if isinstance(settings, dict) else None
                if type(context) is int and context > 0:
                    self._engine_info["context"] = context
                build = props.get("build_info")
                if isinstance(build, str) and build.strip():
                    self._engine_info["version"] = build.strip()[:120]
                modalities = props.get("modalities", {})
                if isinstance(modalities, dict) and type(modalities.get("vision")) is bool:
                    self.supports_vision = modalities["vision"]
                    return
        except (httpx.RequestError, ValueError):
            pass

        try:
            # Fallback to /v1/models capabilities field
            models_response = self._client.get("/v1/models", timeout=2)
            if models_response.is_success:
                data = models_response.json().get("data", [])
                for model in data:
                    if model.get("id") == self._alias:
                        architecture = model.get("architecture")
                        inputs = architecture.get("input_modalities") if isinstance(architecture, dict) else None
                        if isinstance(inputs, list):
                            self.supports_vision = "image" in inputs
                            return
                        capabilities = model.get("capabilities", {})
                        if isinstance(capabilities, dict) and capabilities.get("multimodal") is True:
                            self.supports_vision = True
                            return
                        # Also check for vision in a list format
                        caps_list = model.get("capabilities", [])
                        if isinstance(caps_list, list) and "vision" in caps_list:
                            self.supports_vision = True
                            return
        except (httpx.RequestError, ValueError, AttributeError, TypeError):
            # If detection fails, default to no vision support
            pass

    def _complete(self, payload, retry_timeout=None):
        import httpx

        try:
            options = {"timeout": retry_timeout} if retry_timeout is not None else {}
            reply = self._client.post("/v1/chat/completions", json=payload, **options)
        except httpx.TimeoutException as exc:
            raise RuntimeError("llama-server timed out. Increase LLAMA_TIMEOUT or request a shorter response.") from exc
        except httpx.RequestError as exc:
            raise RuntimeError("Could not reach the local llama-server.") from exc
        try:
            body = reply.json()
        except ValueError:
            body = None
        return reply, body

    def _context_exceeded(self, reply, body):
        if not isinstance(body, dict):
            return False
        error = body.get("error")
        if reply.status_code == 400 and isinstance(error, dict):
            if error.get("type") == "exceed_context_size_error":
                return True
            message = error.get("message")
            return (error.get("type") == "invalid_request_error" and isinstance(message, str)
                    and "exceeds the available context size" in message.lower())
        if reply.is_success:
            choices = body.get("choices")
            usage = body.get("usage")
            if (isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
                    and choices[0].get("finish_reason") == "length" and isinstance(usage, dict)):
                prompt = usage.get("prompt_tokens")
                generated = usage.get("completion_tokens")
                return (type(prompt) is int and type(generated) is int
                        and prompt + generated >= self.max_context_tokens - 1)
        return False

    def _token_limit_error(self, message, body, *, cause="unknown"):
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt = usage.get("prompt_tokens")
        generated = usage.get("completion_tokens")
        error = body.get("error")
        if type(prompt) is not int and isinstance(error, dict):
            prompt = error.get("n_prompt_tokens")
        choices = body.get("choices")
        partial = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        partial = partial if isinstance(partial, dict) else {}
        if partial.get("refusal"):
            raise ValueError("The model refused the request. No tool was executed.")
        return ModelTokenLimitError(
            message, cause=cause, text=partial.get("content"), length_stop=cause != "context",
            **reasoning_usage(usage),
            has_tools=partial.get("tool_calls") or partial.get("function_call"),
            prompt_tokens=prompt if type(prompt) is int and prompt >= 0 else None,
            completion_tokens=generated if type(generated) is int and generated >= 0 else None,
            max_tokens=self.max_tokens,
            context_size=self.max_context_tokens,
        )

    supports_token_budget = True

    def respond(self, messages, *, allow_tools=True, cancellation=None, token_budget=None, retry_timeout=None, output_limit=None):
        self.context_retries = []
        if cancellation is not None:
            cancellation.check()
        if self._restart_required:
            self._launch(*self._launch_args)
            self._restart_required = False
        if cancellation is None:
            return self._respond(messages, allow_tools, token_budget, retry_timeout, output_limit)
        try:
            with cancellation.interrupt_with(self._abort_completion):
                return self._respond(messages, allow_tools, token_budget, retry_timeout, output_limit)
        finally:
            if self._restart_required:
                self._stop_server()
            cancellation.check()

    def _abort_completion(self):
        # This process is private to the model. Terminating it also stops GPU work.
        if self._process is not None:
            self._restart_required = True
            self._process.kill()

    def _respond(self, messages, allow_tools, token_budget, retry_timeout, output_limit):
        self.last_stats = {}
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("llama-server is not running.")
        limit = min(self.max_tokens, output_limit) if output_limit is not None else self.max_tokens
        payload = {"model": self._alias, "messages": messages, "max_tokens": limit,
                   "temperature": 0, "stream": False}
        if allow_tools and self.tool_schemas:
            payload.update(tools=self.tool_schemas, tool_choice="auto", parallel_tool_calls=False)
        started = time.monotonic()
        reply, result = (self._complete(payload) if retry_timeout is None
                         else self._complete(payload, retry_timeout))
        omitted_messages = omitted_turns = 0
        if self._context_exceeded(reply, result):
            turns = [index for index, message in enumerate(messages) if message["role"] == "user"]
            if token_budget is None and len(turns) > 1:
                # Retry with fewer complete prior turns, keeping the current request and its tool results.
                for omitted_turns in sorted({len(turns) // 2, len(turns) - 1}):
                    rejected = self._token_limit_error("Context exhausted", result, cause="context")
                    self.context_retries.append(dict(rejected.diagnostic(), omitted_turns=omitted_turns))
                    omitted_messages = turns[omitted_turns] - turns[0]
                    payload["messages"] = messages[:turns[0]] + messages[turns[omitted_turns]:]
                    reply, result = self._complete(payload)
                    if not self._context_exceeded(reply, result):
                        break
            if self._context_exceeded(reply, result):
                raise self._token_limit_error(
                    "The current request and its tool results exceed the llama.cpp context window. "
                    "Narrow the task or read a smaller file range.", result, cause="context")
        if not reply.is_success:
            raise RuntimeError(f"llama-server rejected the completion (HTTP {reply.status_code}). "
                               "Check the model's chat template and context budget.")
        try:
            choice, = result["choices"]
            finish = choice["finish_reason"]
            message = choice["message"]
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("llama-server returned an invalid chat completion. No tool was executed.") from exc
        if finish == "length":
            raise self._token_limit_error(
                "llama-server reached its output or context limit. Partial text and tool calls were discarded. "
                "Adjust LLAMA_MAX_TOKENS or LLAMA_CONTEXT_SIZE.", result)
        try:
            text = message.get("content")
            calls = message.get("tool_calls")
            valid_calls = _validate_calls([] if calls is None else calls)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("llama-server returned an invalid chat completion. No tool was executed.") from exc
        if finish not in ("stop", "tool_calls") or (finish == "tool_calls" and not valid_calls):
            raise ValueError(f"llama-server did not complete normally (finish_reason={finish!r}).")
        if message.get("function_call") is not None or (valid_calls and "tools" not in payload):
            raise ValueError("llama-server returned an unexpected tool call. No tool was executed.")
        if (text is not None and not isinstance(text, str)) or (not valid_calls and not (text or "").strip()):
            raise EmptyModelResponse("llama-server returned neither usable text nor tool calls.")

        usage = result.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        timings = result.get("timings")
        timings = timings if isinstance(timings, dict) else {}
        self.last_stats = {"prompt_tokens": usage.get("prompt_tokens"),
                           "completion_tokens": usage.get("completion_tokens"),
                           "generation_tokens": usage.get("completion_tokens"),
                           "generation_seconds": time.monotonic() - started, "speed_kind": "request"}
        self.last_stats.update(reasoning_usage(usage))
        if omitted_turns:
            self.last_stats.update(history_turns_omitted=omitted_turns, history_messages_omitted=omitted_messages)
        decoded = timings.get("predicted_n")
        milliseconds = timings.get("predicted_ms")
        if type(decoded) is int and decoded > 0 and type(milliseconds) in (int, float) and milliseconds > 0:
            self.last_stats.update(generation_tokens=decoded, generation_seconds=milliseconds / 1000,
                                   speed_kind="generation")
        self.recent_requests.appendleft({
            "time": time.time(), "finish": finish,
            **completion_metrics(usage, timings),
            "duration_s": time.monotonic() - started,
        })
        return ModelResponse.from_parts(valid_calls, text or "", self.last_stats, finish)

    def dashboard_snapshot(self):
        client = self._client
        snapshot = server_snapshot(client) if client is not None else {}
        engine = {"model": str(self.model_path), "context": self.max_context_tokens,
                  "images": self.supports_vision, "max_tokens": self.max_tokens,
                  "reasoning_budget": self.reasoning_budget, **self._engine_info}
        return {"engine": engine, "requests": list(self.recent_requests), **snapshot}

    def _stop_server(self):
        client, self._client = self._client, None
        process, self._process = self._process, None
        try:
            if client is not None:
                client.close()
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def close(self):
        self._restart_required = False
        try:
            self._stop_server()
        finally:
            self._cache_lease.close()


def _validate_calls(calls):
    if not isinstance(calls, list):
        raise ValueError("Expected a list of tool calls.")
    seen = set()
    for call in calls:
        call_id = call["id"]
        function = call["function"]
        name = function["name"]
        if (call["type"] != "function" or not isinstance(call_id, str) or not call_id
                or call_id in seen or not isinstance(name, str) or not name
                or not isinstance(json.loads(function["arguments"]), dict)):
            raise ValueError("Invalid or duplicate tool call.")
        seen.add(call_id)
    return calls
