"""MoE Engine client. Only the external Metal server loads the model."""
from contextlib import closing
import json
import math
import re
import os
import time

from inquiry_loop.backends.strata_eng import LocalChatModel, _advertises_images, _base_url, _client, _model_ids, _model_rows, _request
from inquiry_loop.answer_recovery import asks_for_tools
from inquiry_loop.line_edits import contains_receipt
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


def _qwen_write_history(messages):
    """Remove placeholder source and replace compacted writes with history notes."""
    prompt = []
    for message in messages:
        # Tracebacks and numbered reads can echo old receipts from disk.
        if message.get("role") == "tool" and isinstance(message.get("content"), str):
            try:
                data = json.loads(message["content"])
            except ValueError:
                data = None
            if isinstance(data, dict):
                for field in ("stderr", "stdout", "content", "error"):
                    value = data.get(field)
                    if not isinstance(value, str) or "omitted" not in value.lower():
                        continue
                    lines = value.split("\n")
                    for i, line in enumerate(lines):
                        prefix = re.match(r"^\d+: ", line)
                        offset = prefix.end() if prefix else 0
                        if contains_receipt(line[offset:]):
                            lines[i] = line[:offset] + "Invalid placeholder source omitted"
                    data[field] = "\n".join(lines)
                    if data[field] != value:
                        message = {**message, "content": json.dumps(data)}
        action = prompt[-1] if prompt else {}
        calls = action.get("tool_calls") or []
        if (message.get("role") == "tool" and action.get("role") == "assistant"
                and len(calls) == 1 and not action.get("_replay_items") and not message.get("_replay_items")):
            call = calls[0]
            fn = call.get("function", {})
            if (fn.get("name") in ("write_file", "edit_lines") and call.get("id")
                    and call["id"] == message.get("tool_call_id")):
                try:
                    args = json.loads(fn["arguments"])
                    result = json.loads(message["content"])
                except (KeyError, ValueError, TypeError):
                    pass
                else:
                    if (isinstance(args, dict) and isinstance(result, dict)
                            and (contains_receipt(args.get("content")) or contains_receipt(args.get("old_text")))):
                        # The result may be a rejection or a legacy write of a literal placeholder.
                        # Keep its actual status without asserting that the file is correct.
                        note = json.dumps({"tool": fn["name"], "path": args.get("path"), "result": result})
                        prompt[-1] = {"role": "assistant", "content": (
                            (action.get("content") or "") + "\nPrior file operation (verify by reading): " + note)}
                        continue
        prompt.append(message)
    return prompt


class MoeModel(LocalChatModel):
    label = LABEL
    prefix = "MOE"
    supports_user_images = False
    enable_thinking = False
    first_tool_retry_names = ()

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
            # The Gemma gateway rejects undeclared calls before local dispatch.
            self.stable_edit_schemas = "gemma" in self.model.lower()
            self.inspect_after_write = "qwen" in self.model.lower() or self.model == "gemma-4-26b-a4b-it-mlx-4bit-moe"
            self.supports_user_images = _advertises_images(selected)
            if self.model == "qwen4-35b-a3b-instruct-e3-t2-m18":
                advertised = getattr(selected, "reasoning_efforts", None)
                level = os.getenv("MOE_QWEN4_REASONING", "off").strip().lower()
                if isinstance(advertised, list) and "off" in advertised:
                    self.reasoning_efforts = tuple(x for x in ("off", "low", "high", "xhigh") if x in advertised)
                    if level not in self.reasoning_efforts:
                        raise ValueError("MOE_QWEN4_REASONING must be one of " + ", ".join(self.reasoning_efforts))
                    self.reasoning_effort = level
                elif level != "off":
                    raise ValueError("Update the MoE gateway to enable Qwen4 reasoning.")
            self.retry_answer_without_thinking = self.model == "gemma-4-26b-a4b-it-mlx-4bit-moe"
            if self.retry_answer_without_thinking:
                self.max_tokens = int(os.getenv("MOE_GEMMA_MAX_TOKENS", self.max_tokens))
                if self.max_tokens < 1:
                    raise ValueError("MOE_GEMMA_MAX_TOKENS must be positive.")
            ceiling = getattr(selected, "max_output_tokens", None)
            if type(ceiling) is int and ceiling > 0:
                self.max_tokens = min(self.max_tokens, ceiling)
            if self.retry_answer_without_thinking:
                self.first_tool_retry_names = ("list_dir", "read_file")
                thinking = os.getenv("MOE_GEMMA_THINKING", "false").strip().lower()
                if thinking not in ("true", "false"):
                    raise ValueError("MOE_GEMMA_THINKING must be true or false.")
                self.enable_thinking = thinking == "true"
                budget = os.getenv("MOE_GEMMA_THINKING_BUDGET", "").strip()
                if self.enable_thinking and budget:
                    if not budget.isdecimal() or not 0 < int(budget) < self.max_tokens:
                        raise ValueError("MOE_GEMMA_THINKING_BUDGET must be positive and below the output limit.")
                    self.thinking_budget = int(budget)
                elif self.enable_thinking and self.max_tokens > 1:
                    self.thinking_budget = min(2048, self.max_tokens // 2)
                if self.enable_thinking and getattr(selected, "supports_thinking", None) is not True:
                    raise ValueError("Restart the updated MoE gateway to enable Gemma thinking, "
                                     "or set MOE_GEMMA_THINKING=false.")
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

    @property
    def retry_tool_without_thinking(self):
        return self.enable_thinking or getattr(self, "reasoning_effort", "off") != "off"

    def respond(self, messages, *, allow_tools=True, retry_timeout=None, output_limit=None):
        if allow_tools and self.tool_schemas and asks_for_tools(messages):
            names = [schema["function"]["name"] for schema in self.tool_schemas]
            if self.model == "inkling-2-mini-mlx-8bit-moe":
                # Isolate the fixed formatting request from Code's instruction to call a tool.
                # No user history, workspace data or callable schemas go to this turn.
                instruction = ("Available tools: " + ", ".join(names) + "\n"
                               "List the names of your available tools, comma-separated. Do not call any tools.")
                messages = [{"role": "user", "content": instruction}]
                output_limit = min(output_limit if output_limit is not None else self.max_tokens,
                                   max(128, 8 * len(names)))
            else:
                instruction = ("List only the following available tool names, comma-separated. "
                               "Do not call any tools. " + ", ".join(names))
                messages = [*messages[:-1], dict(messages[-1], content=instruction)]
            allow_tools = False
        if "qwen" in self.model.lower():
            messages = _qwen_write_history(messages)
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
