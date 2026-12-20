"""MoE Engine client. Only the external Metal server loads the model."""
from contextlib import closing
import math
import os
import time

from inquiry_loop.backends.strata_eng import LocalChatModel, _advertises_images, _base_url, _client, _model_ids, _model_rows, _request
from inquiry_loop.paths import ENV_FILE
from inquiry_loop.response_types import ModelTokenLimitError

DEFAULT_BASE_URL = "http://127.0.0.1:8091/v1"
LABEL = "MoE Engine"


def _settings(base_url, timeout=None):
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE, override=False)
    url = _base_url(base_url or os.getenv("MOE_BASE_URL") or DEFAULT_BASE_URL, LABEL)
    seconds = float(timeout if timeout is not None else os.getenv("MOE_TIMEOUT", "600"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("MOE_TIMEOUT must be a positive finite number.")
    return url, seconds


def _key():
    return os.getenv("MOE_API_KEY") or "moe-local"


def _models(client):
    response = _request(client.models.list, label=LABEL, prefix="MOE")
    return _model_rows(response, LABEL)


def available_models(term, *, base_url=None):
    url, timeout = _settings(base_url)
    with closing(_client(url, timeout, _key())) as client:
        return sorted(name for name in _model_ids(_models(client)) if term.casefold() in name.casefold())


def dashboard_metrics(base_url=None):
    import openai

    url, timeout = _settings(base_url)
    with closing(_client(url, min(timeout, 5), _key())) as client:
        try:
            data = client.get(url.removesuffix("/v1") + "/metrics?json=1", cast_to=object)
        except openai.APITimeoutError as exc:
            raise TimeoutError("MoE Engine timed out.") from exc
        except openai.APIError as exc:
            raise RuntimeError("Cannot retrieve MoE Engine metrics.") from exc
    if not isinstance(data, dict):
        raise ValueError("Invalid MoE Engine metrics.")
    return data


class MoeModel(LocalChatModel):
    label = LABEL
    prefix = "MOE"
    supports_user_images = False
    enable_thinking = False

    def __init__(self, *, tool_schemas, base_url=None, model=None, timeout=None, http_client=None):
        self.base_url, self.timeout = _settings(base_url, timeout)
        self.recovery_timeout = self.timeout
        self.max_tokens = int(os.getenv("MOE_MAX_TOKENS", "8192"))
        if self.max_tokens < 1:
            raise ValueError("MOE_MAX_TOKENS must be positive.")
        self.tool_schemas = tool_schemas
        self.client = _client(self.base_url, self.timeout, _key(), http_client)
        try:
            rows = _models(self.client)
            names = _model_ids(rows)
            active = [row.id for row in rows if getattr(row, "active", False) is True
                      and getattr(row, "id", None) in names]
            default = names[0] if len(names) == 1 else (active[0] if len(active) == 1 else None)
            self.model = model or os.getenv("MOE_MODEL") or default
            if self.model not in names:
                raise ValueError("Select a served MoE Engine model with /models moe.")
            selected = next(row for row in rows if getattr(row, "id", None) == self.model)
            self.supports_user_images = _advertises_images(selected)
            context = getattr(selected, "context_length", None)
            advertised_context = context if type(context) is int and context > 0 else None
            configured_context = os.getenv("MOE_CONTEXT_SIZE")
            if configured_context is not None and configured_context.strip():
                try:
                    configured_context = int(configured_context)
                except ValueError as exc:
                    raise ValueError("MOE_CONTEXT_SIZE must be a positive integer.") from exc
                if configured_context < 1:
                    raise ValueError("MOE_CONTEXT_SIZE must be a positive integer.")
                self.max_context_tokens = configured_context
            else:
                self.max_context_tokens = advertised_context
        except Exception:
            self.close()
            raise

    def respond(self, messages, *, allow_tools=True, retry_timeout=None, output_limit=None):
        limit = self.max_tokens if output_limit is None else min(self.max_tokens, output_limit)
        deadline = time.monotonic() + (self.timeout if retry_timeout is None else retry_timeout)
        try:
            result = super().respond(messages, allow_tools=allow_tools, retry_timeout=retry_timeout,
                                     output_limit=output_limit)
        except ModelTokenLimitError as exc:
            # The MoE server rejects an oversized reservation before generating.
            # Resize once using its exact templated prompt count, never a partial reply.
            counts = exc.token_usage
            context, prompt = counts["context_size"], counts["prompt_tokens"]
            if (exc.cause != "context" or exc.length_stop or counts["completion_tokens"]
                    or not context or not prompt or not 0 < context - prompt < limit):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            limit = context - prompt
            result = super().respond(messages, allow_tools=allow_tools, retry_timeout=remaining,
                                     output_limit=limit)
        self.last_stats["max_tokens"] = result.stats["max_tokens"] = limit
        return result
