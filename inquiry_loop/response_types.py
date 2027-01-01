"""Backend-independent model and run results; no inference dependencies."""
from dataclasses import dataclass, field, replace
from enum import Enum
import copy
import time
from typing import Callable

from inquiry_loop.answer_recovery import AnswerRecovery
from inquiry_loop.auto_compaction import estimate_prompt, observe_prompt, prepare_prompt
from inquiry_loop.cancellation import Cancellation
from inquiry_loop.token_budget import TokenBudget, configured_budget, prior_turns, omit_turns


REPLAY_ITEMS_KEY = "_replay_items"


class RunStatus(str, Enum):
    RUNNING = 'running'
    COMPLETED = 'completed'
    STEP_LIMIT = 'step_limit'
    TOOL_ERROR_LIMIT = 'tool_error_limit'
    FAILED = 'failed'
    INTERRUPTED = 'interrupted'
    INCOMPLETE = 'incomplete'


def reasoning_usage(usage):
    """Read only the numeric counter, never the model's reasoning."""
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

    for source in (field(usage, "completion_tokens_details"), field(usage, "output_tokens_details"), usage):
        count = field(source, "reasoning_tokens")
        if type(count) is int and count >= 0:
            return {"reasoning_tokens": count}
    return {}


class EmptyModelResponse(ValueError):
    """The backend completed without returning usable answer text."""


class InvalidToolCallError(RuntimeError):
    """The provider rejected the generated tool batch before dispatch."""


class ModelTokenLimitError(ValueError):
    """Only counts and classifications cross the trace boundary."""

    def __init__(self, message, *, prompt_tokens=None, completion_tokens=None, max_tokens=None,
                 context_size=None, cause="unknown", text=None, has_tools=False, budget_stats=None,
                 length_stop=False, structured=False, reasoning_tokens=None, decode_stats=None):
        super().__init__(message)
        self.token_usage = token_counts(prompt_tokens, completion_tokens, max_tokens, context_size)
        count = self.token_usage["completion_tokens"]
        if cause == "unknown" and count and count == self.token_usage["max_tokens"]:
            cause = "output"
        self.budget_stats = {key: value for key, value in (budget_stats or {}).items()
                             if key in ("history_turns_omitted", "configured_max_tokens", "max_tokens")
                             and type(value) is int}
        self.decode_stats = decode_stats or {}
        self.cause = cause
        self.length_stop = length_stop or cause == "output"
        if type(reasoning_tokens) is int and reasoning_tokens >= 0:
            self.token_usage["reasoning_tokens"] = reasoning_tokens
        empty = text is None or isinstance(text, str) and not text.strip()
        thinking = (isinstance(text, str) and text.lstrip().startswith("<think>")
                    and "<tool" not in text and "<function" not in text)
        self.regenerable = not structured and not has_tools and (empty or thinking)
        visible = isinstance(text, str) and bool(text.strip())
        if visible and any(marker in text for marker in ("<think>", "</think>", "<tool_call>", "</tool_call>")):
            visible = False
        self.response_kind = ("mixed" if visible else "tool_call") if has_tools else (
            "text" if visible else "unknown")
        self.partial_text = text if self.response_kind == "text" else None

    def diagnostic(self):
        return dict(self.token_usage, **self.budget_stats, cause=self.cause, response_kind=self.response_kind)


def token_counts(prompt_tokens, completion_tokens, max_tokens, context_size):
    values = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
              "max_tokens": max_tokens, "context_size": context_size}
    return {key: value if type(value) is int and value >= 0 else None for key, value in values.items()}


@dataclass
class ModelResponse:
    tool_calls: list[dict]
    text: str
    stats: dict = field(default_factory=dict)
    finish_reason: str | None = None
    replay_items: list[dict] = field(default_factory=list, repr=False)

    @classmethod
    def from_parts(cls, calls, text, stats=None, finish_reason=None):
        normalized = []
        for call in calls:
            if isinstance(call, dict):
                normalized.append(copy.deepcopy(call))
            else:
                normalized.append({'id': call.id, 'type': 'function', 'function': {
                    'name': call.function.name, 'arguments': call.function.arguments}})
        return cls(normalized, text, copy.deepcopy(stats or {}), finish_reason)

    def __iter__(self):
        # Preserve two-value unpacking for existing adapter callers.
        yield self.tool_calls
        yield self.text

    @classmethod
    def coerce(cls, response, stats=None):
        if isinstance(response, cls):
            return response
        calls, text = response  # compatibility with external/scripted adapters
        return cls.from_parts(calls, text, stats)


@dataclass
class RunResult:
    run_id: str
    session_id: str
    status: RunStatus
    answer: str
    elapsed: float
    stats: dict
    error: str | None = None


def accepts_images(model):
    return (getattr(model, 'supports_vision', False) is True or
            getattr(model, 'supports_user_images', False) is True)


def user_message(text, image=None):
    message = {'role': 'user', 'content': text}
    if image:
        message['image'] = image
    return message


def _with_image(model, message):
    if message.get('role') != 'user' or not message.get('image'):
        return message
    if not accepts_images(model):
        raise ValueError('This conversation includes images. Select a vision-capable model.')
    return {'role': 'user', 'content': [
        {'type': 'text', 'text': message['content']},
        {'type': 'image_url', 'image_url': {'url': message['image']}},
    ]}


@dataclass
class RunContext:
    previous_messages: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    status: RunStatus = RunStatus.RUNNING
    emit: Callable[[str, dict], None] = lambda *_: None
    replay_items: dict[str, list[dict]] = field(default_factory=dict, repr=False)
    cancellation: Cancellation | None = field(default=None, repr=False)

    budget: TokenBudget | None = field(default_factory=configured_budget)
    recovery_calls: int = field(default=0, init=False)
    malformed_calls: int = field(default=0, init=False)

    manual_keep: int | None = None
    summaries: dict[int, str] = field(default_factory=dict, repr=False)
    _prompt_summaries: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _prompt_samples: dict = field(default_factory=dict, init=False, repr=False)

    working_notes: dict[int, str | None] = field(default_factory=dict, init=False, repr=False)
    working_note_failures: int = field(default=0, init=False)

    _read_cap: int | None = field(default=None, init=False, repr=False)

    def prepare_prompt(self, model, messages, allow_tools, continuation, selection, *, read_cap=None):
        return prepare_prompt(messages, model, allow_tools=allow_tools, samples=self._prompt_samples,
                              continuation=continuation, selection=selection, manual_keep=self.manual_keep,
                              summaries=self._prompt_summaries, working_notes=self.working_notes,
                              read_cap=read_cap or self._read_cap)

    def _overflow_cap(self, model, messages, prompt, allow_tools, counts):
        """Plan increasingly short previews locally before spending one retry."""
        baseline = estimate_prompt(prompt, model, allow_tools)
        actual = counts.get("prompt_tokens")
        window = counts.get("context_size") or getattr(model, "max_context_tokens", None)
        reserve = counts.get("max_tokens") or 0
        chosen = None
        best = baseline
        for cap in (512, 256, 128):
            selection = {}
            trial, report = self.prepare_prompt(model, messages, allow_tools, False, selection, read_cap=cap)
            if not report or "skipped" in report:
                break
            if not any(original["role"] == "tool" for original, _ in selection.values()):
                continue
            size = estimate_prompt(trial, model, allow_tools)
            if size >= best:
                continue
            best, chosen = size, report["retry_preview_chars"]
            if actual and type(window) is int and baseline:
                predicted = max(report["estimated_after"], actual * size / baseline)
                if predicted + reserve + self.budget.margin <= window:
                    break
        return chosen

    @property
    def token_retries_used(self):
        return self.recovery_calls - self.malformed_calls

    def check_cancelled(self):
        if self.cancellation is not None:
            self.cancellation.check()

    def respond(self, model, messages, *, metrics=None, retry_allowed=True, final_instruction=None,
                answer_mode=None, tool_recovery=None, **options):
        selection = {}
        before = self.recovery_calls
        timeout = getattr(model, "recovery_timeout", None)
        deadline = time.monotonic() + timeout if self.budget and type(timeout) in (int, float) else None
        try:
            return self._respond(model, messages, metrics, retry_allowed, final_instruction, deadline,
                                 selection=selection, tool_recovery=tool_recovery, **options)
        except ModelTokenLimitError as exc:
            if tool_recovery and tool_recovery.skill_authoring and exc.cause == "output":
                return self._incomplete("Skill Builder reached the output limit. The interrupted response was "
                                        "discarded. Try a shorter definition or change one companion at a time.")
            if tool_recovery and exc.response_kind in ("tool_call", "mixed"):
                return self._incomplete("The interrupted tool batch was discarded. No calls from it were executed. "
                                        "Try a smaller operation.")
            recovery = AnswerRecovery.plan(exc, answer_mode) if self.budget else None
            if recovery is None:
                if (tool_recovery and self.budget and exc.length_stop and exc.response_kind == "text"
                        and answer_mode == "code"):
                    return self._incomplete("The Code response reached its output limit before it completed. "
                                            "No tool calls from that response were executed. "
                                            "Completed edits remain in the workspace; continue from the last verified step.")
                raise
            if (not retry_allowed or self.recovery_calls != before or self.token_retries_used >= self.budget.retries
                    or deadline is not None and time.monotonic() >= deadline):
                return self._incomplete(recovery.prefix)
            inventory_limit = None
            if answer_mode == "code" and options.get("allow_tools", True):
                informed = recovery.with_tool_inventory(messages, getattr(model, "tool_schemas", None))
                if informed is not messages and getattr(model, "prefix", None) == "MOE":
                    inventory_limit = exc.token_usage["max_tokens"]
                messages = informed
            prompt = recovery.prompt(messages, exc)
            self.check_cancelled()
            self.emit("answer_recovery", {"action": "continue" if recovery.prefix else "regenerate"})
            self.check_cancelled()
            retry = {"allow_tools": False}
            if getattr(model, "retry_answer_without_thinking", False) is True:
                retry["output_limit"] = exc.token_usage.get("max_tokens") or model.max_tokens
            elif inventory_limit:
                retry["output_limit"] = inventory_limit
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._incomplete(recovery.prefix)
                retry["retry_timeout"] = remaining
            self.recovery_calls += 1
            if metrics is not None:
                metrics.recoveries += 1
            try:
                raw = self._respond(model, prompt, metrics, False, None, deadline,
                                    selection=selection, recovering=recovery, **retry)
            except ModelTokenLimitError as second:
                ending = second.partial_text if second.length_stop else None
                return self._incomplete(recovery.assemble(ending) or recovery.prefix)
            except EmptyModelResponse:
                return self._incomplete(recovery.prefix)
            result = ModelResponse.coerce(raw, getattr(model, "last_stats", None))
            if result.tool_calls or result.finish_reason not in (None, "stop"):
                raise ValueError("Unexpected response to a tool-free continuation. No tool was executed.")
            answer = recovery.assemble(result.text)
            if not answer:
                return self._incomplete(recovery.prefix)
            # An ending-only replay item would replace the assembled answer on the next turn.
            return replace(result, text=answer, replay_items=[] if recovery.prefix else result.replay_items)

    def _incomplete(self, text):
        self.check_cancelled()
        self.status = RunStatus.INCOMPLETE
        if not text:
            text = "No usable answer was returned. Try asking for a shorter answer or a smaller part of the task."
        return ModelResponse([], "Incomplete answer (token limit reached)\n\n" + text, finish_reason="incomplete")

    def _respond(self, model, messages, metrics, retry_allowed, final_instruction, deadline,
                 *, selection, recovering=None, tool_recovery=None, **options):
        self.check_cancelled()
        if self.cancellation is not None and getattr(model, "supports_cancellation", False) is True:
            options["cancellation"] = self.cancellation
        continuation = bool(recovering and recovering.prefix)
        if self.budget and getattr(model, "supports_token_budget", False) is True:
            options["token_budget"] = (replace(self.budget, preserve_history=True, continuation=continuation)
                                       if recovering else self.budget)
        omitted = {}
        previously_trimmed = 0
        while True:
            self.check_cancelled()
            allow_tools = options.get("allow_tools", True)
            prompt, preflight = self.prepare_prompt(model, messages, allow_tools, continuation, selection)
            if preflight and metrics is not None:
                metrics.notify_preflight(preflight)
            self.check_cancelled()
            try:
                response = model.respond(prompt, **options)
            except ModelTokenLimitError as exc:
                observe_prompt(self._prompt_samples, prompt, model, allow_tools, exc.diagnostic())
                diagnostic = {**exc.diagnostic(), **omitted}
                if metrics is not None:
                    metrics.record_attempt(model, {**exc.decode_stats, **diagnostic}, messages, prompt,
                                           already_omitted=bool(omitted), continuation=continuation, preflight=preflight)
                    diagnostic["summary"] = metrics.token_summary()
                self.check_cancelled()
                long_code_response = (tool_recovery and exc.length_stop and exc.response_kind == "text"
                                      and AnswerRecovery.plan(exc, "code") is None)
                # Some gateways discard the entire response on length stops.
                # After a successful edit, keep tools available to finish the task.
                if (tool_recovery and exc.cause == "output"
                        and exc.response_kind == "unknown" and exc.regenerable
                        and any(key[0] in ("write_file", "edit_lines") for key in tool_recovery.completed)):
                    long_code_response = True
                if tool_recovery and tool_recovery.skill_authoring and allow_tools and exc.cause == "output":
                    long_code_response = True
                interrupted = tool_recovery and exc.response_kind in ("tool_call", "mixed")
                can_retry = (self.budget and retry_allowed and self.token_retries_used < self.budget.retries
                             and (interrupted or long_code_response or exc.cause == "context")
                             and (deadline is None or time.monotonic() < deadline))
                # Local tokenizers have already tried the shortest safe prompt.
                turns = prior_turns(messages) if can_retry and exc.cause == "context" and not exc.budget_stats else 0
                read_cap = None
                if (can_retry and exc.cause == "context" and not exc.length_stop
                        and exc.response_kind == "unknown" and not exc.token_usage["completion_tokens"]):
                    # Compare against the same history prefix even if the backend trimmed it internally.
                    removed = turns or exc.budget_stats.get("history_turns_omitted", 0)
                    read_cap = self._overflow_cap(model, omit_turns(messages, removed),
                                                  omit_turns(prompt, removed), allow_tools, exc.token_usage)
                    if read_cap:
                        turns = removed
                # A replacement operation needs one more step afterwards for the final answer.
                if (interrupted or long_code_response) and can_retry and final_instruction is None and (exc.length_stop or turns):
                    # Retry from the last valid transcript. Never copy any part of the failed batch.
                    previously_trimmed = exc.budget_stats.get("history_turns_omitted", 0)
                    compact = tool_recovery.prompt(omit_turns(messages, turns or previously_trimmed),
                                                   long_response=bool(long_code_response))
                    if "token_budget" in options:
                        options["token_budget"] = replace(self.budget, preserve_history=True)
                    event = "tool_recovery"
                elif (turns or read_cap) and not interrupted:
                    if tool_recovery:
                        tool_recovery.guard_context_retry()
                    compact = list(omit_turns(messages, turns))
                    if read_cap:
                        self._read_cap = read_cap
                        diagnostic["read_preview_chars"] = read_cap
                        if metrics is not None and metrics.warn:
                            metrics.warn(f"Context limit reached. Retrying with shorter file or search previews ({read_cap} characters of excerpt text).")
                    event = "context_retry"
                else:
                    self.emit("model_token_limit", diagnostic)
                    raise
                if turns:
                    omitted = dict(history_turns_omitted=turns, history_messages_omitted=len(messages) - len(compact))
                if final_instruction:
                    compact.append(final_instruction)
                rejection = exc
            except InvalidToolCallError as exc:
                if metrics is not None:
                    metrics.record_attempt(model, omitted, messages, prompt, preflight=preflight)
                    metrics.attempts[-1]["invalid_tool_call"] = True
                self.check_cancelled()
                if (not tool_recovery or not allow_tools or not retry_allowed or final_instruction is not None
                        or not self.budget or self.malformed_calls >= self.budget.malformed_limit
                        or (deadline is not None and time.monotonic() >= deadline)):
                    raise
                compact = tool_recovery.prompt(messages, malformed=True)
                event = "tool_recovery"
                diagnostic = {"cause": "invalid_tool_call"}
                rejection = exc
            except Exception:
                if metrics is not None:
                    metrics.record_attempt(model, omitted, preflight=preflight)
                raise
            else:
                break
            if event == "tool_recovery":
                if (not tool_recovery.skill_authoring and isinstance(rejection, InvalidToolCallError)
                        and getattr(model, "inspect_after_write", False) is True):
                    compact[0] = {**compact[0], "content": compact[0]["content"] + (
                        " Your previous operation could not be parsed. Start smaller. "
                        "Use exactly one tool call with this JSON shape: "
                        '{"name":"read_file","arguments":{"path":"example.py"}}. '
                        "Choose the actual tool and path from the task. Use an object for arguments. "
                        "For a write, handle one file and one short runnable test or function, "
                        "at most 25 lines. Escape newlines and quotes in JSON strings. "
                        "Continue other files on later turns. Do not repeat a large response.")}
                    diagnostic["short_operation"] = True
                names = getattr(model, "first_tool_retry_names", ())
                after_write = (isinstance(rejection, ModelTokenLimitError)
                               and getattr(model, "inspect_after_write", False) is True
                               and any(key[0] in ("write_file", "edit_lines") for key in tool_recovery.completed))
                if tool_recovery.skill_authoring:
                    names = ()
                elif after_write:
                    names = ("list_dir", "read_file", "search_file")
                elif not isinstance(rejection, InvalidToolCallError) or tool_recovery.call_ids:
                    names = ()
                if isinstance(names, tuple) and names:
                    subset = [s for s in model.tool_schemas if s["function"]["name"] in names]
                    if subset:
                        # Share the connection, never change a concurrent session's tool list.
                        model = copy.copy(model)
                        model.tool_schemas = subset
                        tool_recovery.retry_names = {s["function"]["name"] for s in subset}
                        diagnostic["inspection_only"] = True
                        if after_write:
                            compact[0] = {**compact[0], "content": compact[0]["content"] +
                                " For this retry use one smaller operation: inspect the next unfinished file "
                                "or list its directory. Do not generate code. After inspection, make one "
                                "short edit at a time and verify the result."}
                # Explicit limits disable thinking on opted-in adapters for this attempt only.
                if getattr(model, "retry_tool_without_thinking", False) is True:
                    if options.get("output_limit") is None:
                        options["output_limit"] = model.max_tokens
                    diagnostic["thinking_disabled"] = True
                if metrics is not None and metrics.warn:
                    mode = " with thinking disabled" if diagnostic.get("thinking_disabled") else ""
                    if isinstance(rejection, InvalidToolCallError):
                        action = "a read-only inspection" if diagnostic.get("inspection_only") else "one corrected operation"
                        if diagnostic.get("short_operation"):
                            action = "one short corrected operation"
                    else:
                        reason = "Output limit reached."
                        action = "a read-only inspection" if diagnostic.get("inspection_only") else "one smaller operation"
                    if isinstance(rejection, InvalidToolCallError):
                        metrics.warn(f"Retrying with {action}{mode}.")
                    else:
                        metrics.warn(f"{reason} Requesting {action}{mode}.")
                    diagnostic["notice_sent"] = True
            self.emit(event, {**diagnostic, **omitted})
            self.check_cancelled()
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if isinstance(rejection, ModelTokenLimitError):
                        self.emit("model_token_limit", diagnostic)
                    raise rejection
                options["retry_timeout"] = remaining
            self.recovery_calls += 1
            if metrics is not None:
                metrics.recoveries += 1
            if isinstance(rejection, InvalidToolCallError):
                self.malformed_calls += 1
            # Never chain retries on a single failed step, even with larger allowances.
            retry_allowed = False
            messages = compact
        stats = response.stats if isinstance(response, ModelResponse) else getattr(model, "last_stats", None)
        observe_prompt(self._prompt_samples, prompt, model, allow_tools, stats)
        if omitted:
            response = ModelResponse.coerce(response, getattr(model, "last_stats", None))
            response = replace(response, stats={**response.stats, **omitted})
        if metrics is not None:
            stats = response.stats if isinstance(response, ModelResponse) else getattr(model, "last_stats", None)
            metrics.record_attempt(model, stats, messages, prompt,
                                   already_omitted=bool(omitted), continuation=continuation, preflight=preflight)
            if isinstance(response, ModelResponse) and response.tool_calls and metrics.warn:
                if warning := metrics.context_warning():
                    metrics.warn(warning)
        if previously_trimmed:
            # Carry local preflight omissions into the next Code step without counting them twice.
            response = ModelResponse.coerce(response, getattr(model, "last_stats", None))
            response = replace(response, stats=dict(response.stats, history_turns_omitted=previously_trimmed))
        self.check_cancelled()
        return response

    def check_skill_budget(self, model, messages, *, allow_tools):
        """Check only the irreducible request. Older turns can still compact or drop."""
        window = getattr(model, "max_context_tokens", None)
        if type(window) is not int or window <= 0:
            return
        required = omit_turns(messages, prior_turns(messages))
        estimate = estimate_prompt(required, model, allow_tools)
        margin = self.budget.margin if self.budget else 0
        if estimate + margin >= window:
            raise ValueError(
                f"The current request with skill instructions needs about {estimate} input tokens "
                f"in a {window}-token window. Shorten the request or skill, or use /skill clear.")

    def model_messages(self, model, messages):
        if any(message.get('image') for message in messages):
            messages = [_with_image(model, message) for message in messages]
        replay = self.replay_items if getattr(model, "preserves_replay_items", False) is True else {}
        if not replay and not self.summaries:
            return messages
        # Match by object identity after retries remove complete turns.
        self._prompt_summaries.clear()
        prompt = []
        index = 0
        for message in messages:
            if message["role"] != "system":
                items = replay.get(str(index))
                if items:
                    message = {**message, REPLAY_ITEMS_KEY: items}
                elif index in self.summaries and message["role"] == "assistant" and not message.get("tool_calls"):
                    self._prompt_summaries[id(message)] = self.summaries[index]
                index += 1
            prompt.append(message)
        return prompt

    def record_replay_items(self, messages, response):
        if response.replay_items:
            # Index the next assistant message in the saved transcript, which excludes system messages.
            index = sum(message["role"] != "system" for message in messages)
            self.replay_items[str(index)] = response.replay_items

    def finish(self, status, answer, messages):
        self.status = status
        self.messages = copy.deepcopy([m for m in messages if m['role'] != 'system'])
        self.messages.append({'role': 'assistant', 'content': answer})
        return answer
