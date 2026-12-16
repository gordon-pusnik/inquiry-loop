"""In-process MLX-LM backend with native model templates and tool parsers."""

from __future__ import annotations

from inquiry_loop.response_types import EmptyModelResponse, ModelResponse, ModelTokenLimitError

import copy
from collections import deque
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4

from inquiry_loop.paths import ENV_FILE
from inquiry_loop.token_budget import fit_prompt
from inquiry_loop.providers.cache_locks import cache_mutation, model_cache_lease


DEFAULT_MODEL = "mlx-community/Qwen3-4B-4bit"
_PLAIN_TURN_START = re.compile(r"\n(?:Assistant|Question|System|User):")


class _ThinkingSampler:
    """Force the end of a marked reasoning block once the token budget is spent."""

    def __init__(self, mx, sampler, start, end, budget, inside):
        self.mx = mx
        self.sample = sampler
        self.start = tuple(start)
        self.end = tuple(end)
        self.remaining = budget
        self.inside = inside
        self.recent = deque(maxlen=max(len(start), len(end)))
        self.closing = deque()

    def __call__(self, logprobs):
        if self.inside and self.remaining <= 0:
            if not self.closing:
                recent = tuple(self.recent)
                # Continue a closing marker the model has already started.
                prefix = next((n for n in range(len(self.end) - 1, 0, -1)
                               if recent[-n:] == self.end[:n]), 0)
                self.closing.extend(self.end[prefix:])
            token = self.closing.popleft()
            if not self.closing:
                self.inside = False
                self.recent.clear()
            return self.mx.full(logprobs.shape[:-1], token, dtype=self.mx.uint32)

        sampled = self.sample(logprobs)
        self.recent.append(sampled.item())
        recent = tuple(self.recent)
        if self.inside:
            self.remaining -= 1
            if recent[-len(self.end):] == self.end:
                self.remaining += len(self.end)
                self.inside = False
                self.recent.clear()
        elif recent[-len(self.start):] == self.start:
            self.inside = True
            self.recent.clear()
        return sampled


class _VisibleText:
    """Recognize answer text across streamed chunks without parsing tool arguments."""

    def __init__(self, tokenizer, tool_markers):
        self.markers = [tool_markers] if tool_markers else []
        think_start = getattr(tokenizer, "think_start", None)
        think_end = getattr(tokenizer, "think_end", None)
        if isinstance(think_start, str) and isinstance(think_end, str) and think_start and think_end:
            self.markers.append((think_start, think_end))
        self.end = None
        self.pending = ""
        self.pending_at = None

    def feed(self, chunk, *, final=False):
        text = self.pending + chunk
        pending_at = self.pending_at
        self.pending = ""
        self.pending_at = None
        while text:
            if self.end:
                stop = text.find(self.end)
                if stop < 0:
                    # Keep just enough to catch a closing marker split across chunks.
                    self.pending = text[max(0, len(text) - len(self.end) + 1):]
                    return None
                text = text[stop + len(self.end):]
                self.end = None
            else:
                text = text.lstrip()
                if not text:
                    return None
                for start, end in self.markers:
                    if text.startswith(start):
                        text = text[len(start):]
                        self.end = end
                        pending_at = None
                        break
                else:
                    first_at = perf_counter() if pending_at is None else pending_at
                    if not final and any(start.startswith(text) for start, _ in self.markers):
                        # If this turns out to be literal text, use its arrival time.
                        self.pending = text
                        self.pending_at = first_at
                        return None
                    return first_at
        return None


class MLXModel:
    def __init__(self, *, tool_schemas, model=None, model_path=None,
                 max_tokens=None, max_context_tokens=None, prefill_step_size=None,
                 cache_limit_mb=None):
        if sys.platform != "darwin":
            raise RuntimeError("This MLX-LM backend requires an Apple Silicon Mac with Metal access.")
        if model and model_path:
            raise ValueError("Select an MLX model with --model or --model-path, not both.")
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE, override=False)
        self.max_tokens = int(max_tokens if max_tokens is not None else os.environ.get("MLX_MAX_TOKENS", "2048"))
        self.max_context_tokens = int(max_context_tokens if max_context_tokens is not None else os.environ.get("MLX_MAX_CONTEXT_TOKENS", "16384"))
        self.prefill_step_size = int(prefill_step_size if prefill_step_size is not None else os.environ.get("MLX_PREFILL_STEP_SIZE", "512"))
        cache_mb = int(cache_limit_mb if cache_limit_mb is not None else os.environ.get("MLX_CACHE_LIMIT_MB", "512"))
        budget = os.environ.get("MLX_REASONING_BUDGET")
        budget_error = "MLX_REASONING_BUDGET must be -1 or a nonnegative integer below MLX_MAX_TOKENS."
        try:
            self.reasoning_budget = int(budget) if budget is not None else None
        except ValueError:
            raise ValueError(budget_error) from None
        if self.reasoning_budget is not None and not -1 <= self.reasoning_budget < self.max_tokens:
            raise ValueError(budget_error)
        self.enable_thinking = self.reasoning_budget not in (None, 0)
        timeout_error = "MLX_TIMEOUT must be a nonnegative integer number of seconds."
        try:
            self.timeout_seconds = int(os.environ.get("MLX_TIMEOUT", "0"))
        except ValueError:
            raise ValueError(timeout_error) from None
        self.recovery_timeout = self.timeout_seconds or None
        if self.timeout_seconds < 0:
            raise ValueError(timeout_error)
        if not 0 < self.max_tokens < self.max_context_tokens or self.prefill_step_size <= 0 or cache_mb < 0:
            raise ValueError("Require 0 < MLX_MAX_TOKENS < MLX_MAX_CONTEXT_TOKENS, positive prefill size, and nonnegative cache limit.")
        self.model_id = model or os.environ.get("MLX_MODEL") or DEFAULT_MODEL
        if model_path:
            path = Path(model_path).expanduser()
            if not (path / "config.json").is_file():
                raise ValueError("MLX --model-path must be a model directory containing config.json and MLX weights, not a GGUF file.")
            self.model_id = str(path)
        try:
            import mlx.core as mx
            from mlx_lm import load, stream_generate
            from mlx_lm.sample_utils import make_sampler
            from mlx_lm.utils import _download
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(f"Cannot initialize MLX-LM: {exc}. Install mlx-lm in this Python environment and run with Metal GPU access.") from exc
        self.mx = mx
        self._stream_generate = stream_generate
        self._sampler = make_sampler(temp=0.0)
        self.tool_schemas = tool_schemas
        self.model = self.tokenizer = None
        self.last_stats = {}
        self._cache_lease = ExitStack()
        self._previous_cache_limit = mx.set_cache_limit(cache_mb * 1024 * 1024)
        try:
            path = Path(self.model_id)
            if path.exists():
                self._cache_lease.enter_context(model_cache_lease(path, directory=True))
            else:
                # Resolve the same snapshot MLX-LM would load, then pin it until close.
                with cache_mutation():
                    path = Path(_download(self.model_id))
                    self._cache_lease.enter_context(model_cache_lease(path, directory=True))
            self.model, self.tokenizer, config = load(str(path), return_config=True)
            context = config.get("max_position_embeddings")
            if isinstance(context, int) and context > 0:
                self.max_context_tokens = min(self.max_context_tokens, context)
            if self.max_tokens >= self.max_context_tokens:
                raise ValueError("MLX output budget must be smaller than this model's context limit.")
            tool_markers = (getattr(self.tokenizer, "tool_call_start", None),
                            getattr(self.tokenizer, "tool_call_end", None))
            self._tool_markers = (tool_markers if getattr(self.tokenizer, "has_tool_calling", False)
                                  and callable(getattr(self.tokenizer, "tool_parser", None))
                                  and all(isinstance(marker, str) and marker for marker in tool_markers) else None)
            start = getattr(self.tokenizer, "think_start_tokens", None)
            end = getattr(self.tokenizer, "think_end_tokens", None)
            has_markers = all(isinstance(marker, (list, tuple)) and marker for marker in (start, end))
            self._thinking_markers = (start, end) if has_markers else None
            self.enable_thinking = self.enable_thinking and has_markers
        except BaseException:
            self.close()
            raise

    def _messages(self, messages):
        # HF templates expect argument objects in assistant history, whereas
        # the agent/OpenAI transcript stores JSON argument strings.
        history = copy.deepcopy(messages)
        for message in history:
            # OpenAI permits content to be absent/null on tool-call messages.
            # Native chat templates (including Qwen3) concatenate it as text.
            if message.get("content") is None:
                message["content"] = ""
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        return history

    def _parse_response(self, text, *, continuation=False):
        start, end = self._tool_markers or (None, None)
        think_start = getattr(self.tokenizer, "think_start", None)
        think_end = getattr(self.tokenizer, "think_end", None)
        calls, answer = [], []
        position = 0
        while position < len(text):
            if start and text.startswith(start, position):
                stop = text.find(end, position + len(start))
                if stop < 0:
                    raise ValueError("MLX-LM returned an incomplete tool call; no calls from this response were executed.")
                payload = text[position + len(start):stop]
                try:
                    parsed = self.tokenizer.tool_parser(payload, [s["function"] for s in self.tool_schemas])
                    if isinstance(parsed, list) and not parsed:
                        raise ValueError("Empty tool-call list")
                    for call in parsed if isinstance(parsed, list) else [parsed]:
                        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
                            raise ValueError("Missing tool name")
                        arguments = call.get("arguments")
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be an object")
                        calls.append({"id": "call_" + uuid4().hex, "type": "function", "function": {
                            "name": call["name"], "arguments": json.dumps(arguments)}})
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError("MLX-LM returned invalid tool arguments; no calls from this response were executed.") from exc
                position = stop + len(end)
            elif think_start and think_end and text.startswith(think_start, position):
                stop = text.find(think_end, position + len(think_start))
                if stop < 0:
                    raise ValueError("MLX-LM returned an unfinished reasoning block.")
                position = stop + len(think_end)
            else:
                markers = [text.find(start, position)] if start else []
                if think_start and think_end:
                    markers.append(text.find(think_start, position))
                stop = min((n for n in markers if n >= 0), default=len(text))
                answer.append(text[position:stop])
                position = stop
        result = "".join(answer)
        if not continuation:
            result = result.strip()
        if not calls and not result.strip():
            raise EmptyModelResponse("MLX-LM returned neither a tool call nor an answer.")
        return calls, result

    supports_cancellation = True
    # mlx-lm does not support vision/multimodal input. Vision requires mlx-vlm (separate package).
    # Setting this to False ensures image tool results fall back to metadata-only mode.
    supports_vision = False

    supports_token_budget = True

    def respond(self, messages, *, allow_tools=True, cancellation=None, token_budget=None, retry_timeout=None, output_limit=None):
        if cancellation is not None:
            cancellation.check()
        started = perf_counter()
        if self.model is None:
            raise RuntimeError("The MLX model is closed.")
        if allow_tools and self.tool_schemas and self._tool_markers is None:
            raise ValueError("This MLX model has no supported native tool calling. Use Chat or Research, "
                             "or select a tool-capable model for Code.")
        timeout = self.timeout_seconds if retry_timeout is None else retry_timeout
        deadline = started + timeout if timeout else None

        def check_progress(*_):
            if cancellation is not None:
                cancellation.check()
            if deadline is not None and perf_counter() >= deadline:
                raise RuntimeError("MLX-LM timed out. Increase MLX_TIMEOUT or request a shorter response.")

        self.last_stats = {"ttft_seconds": None, "peak_memory_bytes": None}
        reset_peak = getattr(self.mx, "reset_peak_memory", None)
        if callable(reset_peak):
            reset_peak()
        plain_prompt = getattr(self.tokenizer, "has_chat_template", True) is False

        def encode(candidate):
            check_progress()
            history = self._messages(candidate)
            if plain_prompt:
                turns = [f"{message['role'].capitalize()}: {message['content']}" for message in history]
                prompt = "\n\n".join([*turns, "Assistant:"])
            else:
                prompt = self.tokenizer.apply_chat_template(
                    history, tools=self.tool_schemas if allow_tools else None, tokenize=False,
                    add_generation_prompt=True, enable_thinking=self.enable_thinking and output_limit is None,
                )
            return self.tokenizer.encode(prompt, add_special_tokens=plain_prompt), prompt

        reasoning_budget = self.reasoning_budget if output_limit is None else 0
        minimum = max(1, (reasoning_budget or 0) + 1)
        cap = min(self.max_tokens, output_limit) if output_limit is not None else self.max_tokens
        tokens, prompt, limit, budget_stats = fit_prompt(
            messages, encode, self.max_context_tokens, cap, token_budget, minimum)
        check_progress()
        if not limit:
            raise ModelTokenLimitError(
                "MLX context budget exceeded. Shorten the task or read a smaller file range.", cause="context",
                prompt_tokens=len(tokens), completion_tokens=0, max_tokens=cap,
                context_size=self.max_context_tokens, budget_stats=budget_stats)
        visible = _VisibleText(self.tokenizer, self._tool_markers)
        think_start = getattr(self.tokenizer, "think_start", None)
        inside = bool(isinstance(think_start, str) and think_start and prompt.rstrip().endswith(think_start))
        sampler = self._sampler
        if self._thinking_markers and reasoning_budget is not None and reasoning_budget >= 0:
            sampler = _ThinkingSampler(self.mx, sampler, *self._thinking_markers, reasoning_budget, inside)
        options = {}
        if deadline is not None or cancellation is not None:
            options["prompt_progress_callback"] = check_progress
        parts, finish = [], None
        plain_tail, plain_trim = "", 0
        if inside:
            parts.append(think_start)
            visible.feed(think_start)
        stream = self._stream_generate(
            self.model, self.tokenizer, prompt=tokens, max_tokens=limit,
            sampler=sampler, prefill_step_size=self.prefill_step_size, **options,
        )
        try:
            for response in stream:
                check_progress()
                parts.append(response.text)
                finish = response.finish_reason
                if plain_prompt:
                    window = plain_tail + response.text
                    if next_turn := _PLAIN_TURN_START.search(window):
                        plain_trim = len(window) - next_turn.start()
                        finish = "stop"
                    plain_tail = window[-len("\nAssistant:"):]
                if self.last_stats["ttft_seconds"] is None:
                    first_at = visible.feed(response.text, final=finish is not None)
                    if first_at is not None:
                        self.last_stats["ttft_seconds"] = first_at - started
                if finish is not None:
                    # MLX-LM reports peak_memory in GB, not bytes.
                    self.last_stats.update({name: getattr(response, name, None) for name in (
                        "prompt_tokens", "generation_tokens", "prompt_tps", "generation_tps", "peak_memory")})
                if plain_trim:
                    break
        finally:
            stream.close()
            # Each response uses a fresh prompt cache. Return unused buffers to
            # the allocator between agent turns without unloading model weights.
            self.mx.synchronize()
            try:
                get_peak = getattr(self.mx, "get_peak_memory", None)
                if callable(get_peak):
                    peak = get_peak()
                    if type(peak) is int:
                        self.last_stats["peak_memory_bytes"] = peak
            except RuntimeError:
                # Memory telemetry can be unavailable on some MLX versions/devices.
                pass
            finally:
                self.mx.clear_cache()
        self.last_stats.update(budget_stats)
        if finish != "stop":
            if finish != "length":
                raise ValueError("MLX-LM stopped unexpectedly. Partial output was discarded.")
            # Never treat unfinished reasoning or tool markup as an answer.
            fragment = "".join(parts)
            if inside or fragment.startswith("<think>"):
                fragment = fragment.partition("</think>")[2]
            has_tools = self._tool_markers and self._tool_markers[0] in fragment
            if has_tools:
                fragment = fragment.partition(self._tool_markers[0])[0]
            raise ModelTokenLimitError(
                f"MLX-LM did not finish within its output budget ({limit} tokens); "
                "partial output was discarded and no partial tool calls were executed.",
                cause="output", prompt_tokens=len(tokens), completion_tokens=self.last_stats["generation_tokens"],
                max_tokens=limit, context_size=self.max_context_tokens, has_tools=has_tools, budget_stats=budget_stats,
                text=fragment if self.last_stats["ttft_seconds"] is not None else None)
        generated = "".join(parts)
        if plain_trim:
            generated = generated[:-plain_trim]
        calls, text = self._parse_response(generated, continuation=bool(token_budget and token_budget.continuation))
        return ModelResponse.from_parts(calls, text, self.last_stats, finish)

    def close(self):
        self.model = self.tokenizer = None
        gc.collect()
        self.mx.synchronize()
        self.mx.clear_cache()
        if self._previous_cache_limit is not None:
            self.mx.set_cache_limit(self._previous_cache_limit)
            self._previous_cache_limit = None
        self._cache_lease.close()
