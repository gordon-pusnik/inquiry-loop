"""Client for Strata's local OpenAI-compatible API; no model weights are loaded."""

from __future__ import annotations

from contextlib import closing
import json
import logging
import math
import os
from urllib.parse import urlsplit, urlunsplit

from inquiry_loop.paths import ENV_FILE
from inquiry_loop.response_types import EmptyModelResponse, InvalidToolCallError, ModelResponse, ModelTokenLimitError, reasoning_usage


DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
_INSTALL_HELP = "Install the Strata client dependencies with python3 -m pip install -r requirements.txt."
_LOGGER = logging.getLogger(__name__)


def _base_url(value, label="Strata"):
    parts = urlsplit(value.strip())
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment):
        raise ValueError(f"{label} base URL must be an http(s) API address without credentials, query, or fragment.")
    # Validate the port as well; a bare server address is convenient to copy.
    _ = parts.port
    path = parts.path.rstrip("/") or "/v1"
    if not path.endswith("/v1"):
        raise ValueError(f"{label} base URL must end in /v1, not /models or /chat/completions.")
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _endpoint_settings(base_url, timeout=None):
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ValueError(_INSTALL_HELP) from exc

    load_dotenv(ENV_FILE, override=False)
    url = _base_url(base_url or os.environ.get("STRATA_BASE_URL") or DEFAULT_BASE_URL)
    timeout = float(timeout if timeout is not None else os.environ.get("STRATA_TIMEOUT", "300"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Strata timeout must be a positive finite value.")
    return url, timeout


def _client(base_url, timeout, api_key=None, http_client=None):
    try:
        import httpx
        import openai
    except ImportError as exc:
        raise ValueError(_INSTALL_HELP) from exc

    # Keep Strata credentials and requests independent of OpenAI and ambient proxies.
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key or os.environ.get("STRATA_API_KEY") or "strata-local",
        organization="", project="", max_retries=0, timeout=timeout,
        http_client=http_client if http_client is not None else httpx.Client(trust_env=False),
    )


def _request(operation, *, max_tokens=None, label="Strata", prefix="STRATA"):
    import openai

    try:
        return operation()
    except openai.APITimeoutError as exc:
        raise RuntimeError(f"{label} request timed out. Check the loaded model or increase {prefix}_TIMEOUT; no automatic retry was made.") from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError(f"Cannot connect to {label}. Start its API and check --base-url or {prefix}_BASE_URL.") from exc
    except openai.APIStatusError as exc:
        if exc.status_code in (401, 403):
            message = f"{label} rejected authentication. Set {prefix}_API_KEY to the server key."
        elif exc.status_code == 404:
            message = f"{label} endpoint or model was not found. Check the API base URL and model ID on the server."
        else:
            # Include a compact server diagnostic, but never log the request,
            # response body, headers, or SDK exception repr.
            body = exc.body if isinstance(exc.body, dict) else {}
            if isinstance(exc.body, str):
                try:
                    body = json.loads(exc.body)
                except (ValueError, TypeError):
                    body = {}
            error = body.get("error", body)
            detail = error.get("message", "") if isinstance(error, dict) else ""
            code = error.get("code") if isinstance(error, dict) else None
            error_type = error.get("type") if isinstance(error, dict) else None
            if (exc.status_code == 400 and max_tokens is not None and isinstance(error, dict)
                    and (error.get("code") == "context_length_exceeded"
                         or error.get("type") == "exceed_context_size_error" or detail == "context overflow")):
                raise ModelTokenLimitError(
                    f"{label} context overflow. Shorten the prompt or read a smaller file range.",
                    cause="context", prompt_tokens=error.get("n_prompt_tokens"),
                    context_size=error.get("n_ctx"), max_tokens=max_tokens) from None
            safe_code = code if isinstance(code, str) and len(code) <= 80 else None
            safe_type = error_type if isinstance(error_type, str) and len(error_type) <= 80 else None
            diagnostic = safe_code or safe_type
            safe_detail = ("".join(char for char in detail if char.isprintable())[:300]
                           if isinstance(detail, str) else "")
            message = f"{label} returned HTTP {exc.status_code}"
            if diagnostic:
                message += f" ({diagnostic})"
            if safe_detail:
                message += f". {safe_detail}"
            invalid_call = exc.status_code == 502 and code == "invalid_tool_call" and max_tokens is not None
            # MoE recovery reports its own progress. Terminal errors retain the HTTP details.
            log = _LOGGER.debug if prefix == "MOE" and invalid_call else _LOGGER.warning
            log("%s request failed: HTTP %s%s%s", label, exc.status_code,
                            f" ({diagnostic})" if diagnostic else "",
                            f": {safe_detail}" if safe_detail else "")
            if invalid_call:
                raise InvalidToolCallError(message) from exc
        raise RuntimeError(message) from exc
    except openai.APIError as exc:
        raise RuntimeError(f"{label} returned an invalid API response.") from exc


def _model_rows(response, label="Strata"):
    data = getattr(response, "data", None)
    if not isinstance(data, list):
        raise ValueError(f"{label} returned an invalid model list.")
    return data


def _model_ids(rows):
    return list(dict.fromkeys(
        item.id for item in rows
        if isinstance(getattr(item, "id", None), str) and item.id.strip()
    ))


def _advertises_images(row):
    architecture = getattr(row, "architecture", None)
    modalities = (architecture.get("input_modalities") if isinstance(architecture, dict)
                  else getattr(row, "input_modalities", None))
    return isinstance(modalities, list) and "image" in modalities


def dashboard_metrics(base_url=None):
    """Read server metrics without loading a chat model or starting a session."""
    import openai

    url, timeout = _endpoint_settings(base_url)
    endpoint = url.removesuffix("/v1") + "/metrics?json=1"
    with closing(_client(url, min(timeout, 5))) as client:
        try:
            data = client.get(endpoint, cast_to=object)
        except openai.APITimeoutError as exc:
            raise TimeoutError("Strata server timed out.") from exc
        except openai.APIError as exc:
            raise RuntimeError("Cannot retrieve Strata metrics.") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid Strata metrics.")
    return data


def available_models(term, *, base_url=None):
    url, timeout = _endpoint_settings(base_url)
    term = term.casefold()
    with closing(_client(url, timeout)) as client:
        return sorted(model for model in _model_ids(_model_rows(_request(client.models.list)))
                      if term in model.casefold())


def _decode_stats(timings):
    if not isinstance(timings, dict):
        return {}
    milliseconds = timings.get("predicted_ms")
    return {
        "generation_tokens": timings.get("predicted_n"),
        "generation_tps": timings.get("predicted_per_second"),
        "generation_seconds": milliseconds / 1000 if type(milliseconds) in (int, float) else None,
    }


class LocalChatModel:
    """Shared validation, tool handling and timing for local chat completions."""

    def respond(self, messages, *, allow_tools=True, retry_timeout=None, output_limit=None):
        limit = min(self.max_tokens, output_limit) if output_limit is not None else self.max_tokens
        self.last_stats = {}
        tools = ({"tools": self.tool_schemas, "tool_choice": "auto", "parallel_tool_calls": False}
                 if allow_tools else {})
        options = {"timeout": retry_timeout} if retry_timeout is not None else {}
        template = {"enable_thinking": self.enable_thinking and output_limit is None}
        if self.prefix == "MOE" and getattr(self, "reasoning_efforts", None):
            effort = self.reasoning_effort if output_limit is None else "off"
            template = {"reasoning_effort": effort, "enable_thinking": effort != "off"}
        if template["enable_thinking"] and getattr(self, "thinking_budget", None):
            template["thinking_budget"] = self.thinking_budget
        response = _request(lambda: self.client.chat.completions.create(
            model=self.model, messages=messages, stream=False, **tools, **options,
            max_tokens=limit,
            extra_body={"chat_template_kwargs": template},
        ), max_tokens=limit, label=self.label, prefix=self.prefix)
        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{self.label} returned no completion choices.")
        choice = choices[0]
        finish = getattr(choice, "finish_reason", None)
        if finish == "length":
            usage = getattr(response, "usage", None)
            message = getattr(choice, "message", None)
            if getattr(message, "refusal", None):
                raise ValueError("The model refused the request. No tool was executed.")
            text = getattr(message, "content", None)
            # Qwen's gateway skips tool parsing on length stops. Detect the
            # envelope only. Never parse or replay its incomplete arguments.
            raw_tool = allow_tools and bool(self.tool_schemas) and isinstance(text, str) and (
                "<tool_call>" in text or "</tool_call>" in text)
            raise ModelTokenLimitError(
                f"{self.label} stopped at a token limit (configured output cap {limit} tokens). "
                "The partial response was discarded and no tool calls from it were executed. "
                "Request a shorter answer or split the task into smaller steps.",
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None), max_tokens=limit,
                text=text, length_stop=True, **reasoning_usage(usage),
                decode_stats=_decode_stats(getattr(response, "timings", None)),
                has_tools=raw_tool or getattr(message, "tool_calls", None) or getattr(message, "function_call", None))
        if finish not in ("stop", "tool_calls"):
            raise ValueError(f"{self.label} did not complete normally (finish_reason={finish!r}).")
        message = getattr(choice, "message", None)
        raw_calls = getattr(message, "tool_calls", None)
        if raw_calls is not None and not isinstance(raw_calls, list):
            raise ValueError(f"{self.label} returned an invalid tool-call list.")
        calls = raw_calls or []
        seen = set()
        for call in calls:
            function = getattr(call, "function", None)
            call_id = getattr(call, "id", None)
            if (getattr(call, "type", None) != "function"
                    or not isinstance(call_id, str) or not call_id or call_id in seen
                    or not isinstance(getattr(function, "name", None), str) or not function.name):
                raise ValueError(f"{self.label} returned an invalid or duplicate tool call; no calls from this response were executed.")
            seen.add(call.id)
            try:
                args = json.loads(getattr(function, "arguments", None))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{self.label} returned invalid tool-argument JSON; no calls from this response were executed.") from exc
            if not isinstance(args, dict):
                raise ValueError(f"{self.label} tool arguments must be a JSON object.")
        text = getattr(message, "content", None) or ""
        if not isinstance(text, str) or (not calls and not text.strip()):
            raise EmptyModelResponse(f"{self.label} returned neither usable tool calls nor an answer. Check reasoning settings and the output-token budget.")
        if finish == "tool_calls" and not calls:
            raise ValueError(f"{self.label} reported tool calls without providing any.")
        timings = getattr(response, "timings", None)
        if isinstance(timings, dict):
            # Native decode counts can differ from API-visible output.
            self.last_stats = {"completion_tokens": None, **_decode_stats(timings)}
        usage = getattr(response, 'usage', None)
        self.last_stats.update(reasoning_usage(usage))
        for field, key in (('prompt_tokens', 'prompt_tokens'), ('completion_tokens', 'completion_tokens')):
            count = getattr(usage, field, None)
            if type(count) is int and count >= 0:
                self.last_stats[key] = count
        if self.prefix == "MOE" and isinstance(timings, dict):
            self.last_stats.update(cached_tokens=timings.get("cache_n"), prompt_ms=timings.get("prompt_ms"))
        return ModelResponse.from_parts(calls, text, self.last_stats, finish)

    def close(self):
        self.client.close()


class StrataModel(LocalChatModel):
    label = "Strata"
    prefix = "STRATA"

    def __init__(self, *, tool_schemas, base_url=None, model=None, api_key=None,
                 timeout=None, max_tokens=None, enable_thinking=None, http_client=None):
        self.base_url, self.timeout = _endpoint_settings(base_url, timeout)
        self.recovery_timeout = self.timeout
        self.max_tokens = int(max_tokens if max_tokens is not None else os.environ.get("STRATA_MAX_TOKENS", "2048"))
        if self.max_tokens <= 0:
            raise ValueError("Strata max_tokens must be positive.")
        if enable_thinking is None:
            setting = os.environ.get("STRATA_THINKING", "false").lower()
            if setting not in ("true", "false"):
                raise ValueError("STRATA_THINKING must be true or false.")
            enable_thinking = setting == "true"
        self.enable_thinking = enable_thinking
        self.tool_schemas = tool_schemas
        self.client = _client(self.base_url, self.timeout, api_key, http_client)
        try:
            self.model = model or os.environ.get("STRATA_MODEL")
            rows = None
            if not self.model:
                rows = _model_rows(_request(self.client.models.list))
                self.model = self._discover_model(rows)
            allowed = {item.strip() for item in os.environ.get("STRATA_VISION_MODELS", "").split(",")}
            self.supports_user_images = self.model in allowed or self._reports_image_input(rows)
        except Exception:
            self.client.close()
            raise

    def _reports_image_input(self, rows):
        if rows is None:
            try:
                rows = _model_rows(_request(lambda: self.client.models.list(timeout=min(self.timeout, 2))))
            except (RuntimeError, ValueError):
                # An explicit text model can still work without a model-list endpoint.
                return False
        return any(getattr(row, "id", None) == self.model and _advertises_images(row) for row in rows)

    @staticmethod
    def _discover_model(rows):
        ids = _model_ids(rows)
        if not ids:
            raise ValueError("Strata reports no models. Load a model in Strata first.")
        if len(ids) != 1:
            raise ValueError("Strata reports multiple models. Select the Serving screen's model ID with --model or STRATA_MODEL.")
        return ids[0]
