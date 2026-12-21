"""Request-local context budgeting. Only a backend's own tokenizer measures input."""
from dataclasses import dataclass
import os


MAX_STEPS = 16  # Model responses per request, including the final assessment.


def configured_max_steps(override=None):
    """Resolve the per-request model-response budget at startup."""
    if override is not None:
        if type(override) is not int or override < 1:
            raise ValueError("--max-steps must be a positive integer.")
        return override

    value = os.environ.get("INQUIRY_MAX_STEPS")
    if value is None:
        from inquiry_loop.paths import ENV_FILE

        if ENV_FILE.is_file():
            from dotenv import dotenv_values

            value = dotenv_values(ENV_FILE).get("INQUIRY_MAX_STEPS")
    if value is None or not value.strip():
        return MAX_STEPS
    try:
        steps = int(value)
    except ValueError:
        steps = 0
    if steps < 1:
        raise ValueError("INQUIRY_MAX_STEPS must be a positive integer.")
    return steps


@dataclass(frozen=True)
class TokenBudget:
    retries: int = 1
    margin: int = 8
    preserve_history: bool = False
    continuation: bool = False
    malformed_retries: int = 1

    @property
    def malformed_limit(self):
        # Preserve zero as the existing all-retries-off setting.
        return self.malformed_retries if self.retries else 0

    def __post_init__(self):
        for name, value in (("INQUIRY_RECOVERY_CALLS", self.retries),
                            ("INQUIRY_MALFORMED_TOOL_RETRIES", self.malformed_retries)):
            if type(value) is not int or not 0 <= value <= 3:
                raise ValueError(f"{name} must be an integer from 0 to 3.")
        if self.margin < 0:
            raise ValueError("INQUIRY_TOKEN_MARGIN must be nonnegative.")


def load_recovery_settings():
    """Make the policy available before lazy model initialization."""
    from inquiry_loop.paths import ENV_FILE

    if not ENV_FILE.is_file():
        return
    from dotenv import dotenv_values

    settings = dotenv_values(ENV_FILE)
    for key in ("INQUIRY_MALFORMED_TOOL_RETRIES", "INQUIRY_TOKEN_RECOVERY", "INQUIRY_RECOVERY_CALLS", "INQUIRY_TOKEN_MARGIN",
                "INQUIRY_CONTEXT_LIMIT", "INQUIRY_COMPACT_THRESHOLD", "INQUIRY_CONTEXT_COMPACTION",
                "INQUIRY_OBSERVATION_PREVIEW_CHARS", "INQUIRY_COMPACT_KEEP_TURNS",
                "INQUIRY_HISTORY_PREVIEW_CHARS", "INQUIRY_AUTO_COMPACT", "INQUIRY_COMPACT_TARGET",
                "INQUIRY_ACTIVE_COMPACT_THRESHOLD", "INQUIRY_ACTIVE_COMPACT_TARGET",
                "INQUIRY_ACTIVE_PREVIEW_CHARS", "INQUIRY_ACTIVE_KEEP_READS",
                "INQUIRY_MODEL_SUMMARIES", "INQUIRY_SUMMARY_MAX_TOKENS"):
        if settings.get(key) is not None:
            os.environ.setdefault(key, settings[key])


def recovery_status():
    """Describe the shared policy without preventing startup on a configuration error."""
    try:
        budget = configured_budget()
    except ValueError as error:
        return {"label": "Invalid settings", "detail": str(error)}
    if budget is None:
        return {"label": "Off", "detail": "Set INQUIRY_TOKEN_RECOVERY=true and restart."}
    allowance = (f"Retries per request: {budget.retries} token, {budget.malformed_limit} malformed tool"
                 if budget.retries else "No retries")
    return {"label": "On" if budget.retries else "Budget only",
            "detail": f"{allowance} · {budget.margin}-token local margin"}


def configured_budget():
    enabled = os.environ.get("INQUIRY_TOKEN_RECOVERY", "false").lower()
    if enabled == "false":
        return None
    if enabled != "true":
        raise ValueError("INQUIRY_TOKEN_RECOVERY must be true or false.")
    try:
        retries = int(os.environ.get("INQUIRY_RECOVERY_CALLS", "1"))
        margin = int(os.environ.get("INQUIRY_TOKEN_MARGIN", "8"))
    except ValueError:
        raise ValueError("INQUIRY_RECOVERY_CALLS and INQUIRY_TOKEN_MARGIN must be integers.") from None
    try:
        limit = int(os.getenv("INQUIRY_MALFORMED_TOOL_RETRIES", "1"))
    except ValueError:
        raise ValueError("INQUIRY_MALFORMED_TOOL_RETRIES must be an integer.") from None
    return TokenBudget(retries, margin, malformed_retries=limit)

def monitoring_settings(size):
    """Use the same effective window and threshold before and after inference."""
    size = size if type(size) is int and size > 0 else None
    limit = size
    notes = []
    if "INQUIRY_CONTEXT_LIMIT" in os.environ:
        try:
            configured = int(os.environ["INQUIRY_CONTEXT_LIMIT"])
            if configured <= 0:
                raise ValueError
            limit = min(size, configured) if size else configured
        except ValueError:
            notes.append("Ignoring invalid INQUIRY_CONTEXT_LIMIT")
    try:
        threshold = float(os.environ.get("INQUIRY_COMPACT_THRESHOLD", "0.8"))
        if not 0 < threshold <= 1:
            raise ValueError
    except ValueError:
        notes.append("Invalid INQUIRY_COMPACT_THRESHOLD, using 80%")
        threshold = 0.8

    return limit, threshold, notes


def output_budget(context_size, prompt_tokens, cap, margin, minimum=1):
    """Zero means even the minimum usable generation cannot fit."""
    available = min(cap, context_size - prompt_tokens - margin)
    return available if available >= minimum else 0


def prior_turns(messages):
    """Find removable turns, stopping at an unfinished or malformed exchange."""
    starts = [i for i, message in enumerate(messages) if message["role"] == "user"]
    count = 0
    for start, stop in zip(starts, starts[1:]):
        turn = [m for m in messages[start + 1:stop] if m["role"] != "system"]
        if not turn or turn[-1]["role"] != "assistant" or turn[-1].get("tool_calls"):
            break
        pending = set()
        for message in turn:
            if message["role"] == "assistant" and not pending:
                for call in message.get("tool_calls") or []:
                    identifier = call.get("id") if isinstance(call, dict) else None
                    if not isinstance(identifier, str) or not identifier or identifier in pending:
                        return count
                    pending.add(identifier)
            elif message["role"] == "tool" and message.get("tool_call_id") in pending:
                pending.remove(message["tool_call_id"])
            else:
                return count
        count += 1
    return count


def omit_turns(messages, count):
    """Keep system instructions wherever they occur and retain attached replay items."""
    if not count:
        return messages
    kept = []
    turn = 0
    for message in messages:
        if message["role"] == "user":
            turn += 1
        if message["role"] == "system" or not 1 <= turn <= count:
            kept.append(message)
    return kept


def fit_prompt(messages, encode, context_size, cap, policy, minimum=1):
    """Encode once on the fast path. Search for a fitting suffix only if necessary.

    encode returns the exact token sequence plus any backend-specific prompt data.
    Reuse the winning encoding directly for generation.
    """
    tokens, data = encode(messages)
    if policy is None:
        return tokens, data, cap if len(tokens) + cap <= context_size else 0, {}

    def budget(tokens):
        return output_budget(context_size, len(tokens), cap, policy.margin, minimum)

    limit = budget(tokens)
    stats = {}
    if policy.preserve_history:
        # Never let the synthetic continuation turn displace the original request.
        if (policy.continuation and not limit and len(messages) >= 2 and messages[-2]["role"] == "assistant"
                and messages[-1]["role"] == "user"):
            tail = messages[-2].get("content")
            while not limit and isinstance(tail, str) and len(tail) > 128:
                tail = tail[-max(128, len(tail) // 2):]
                tokens, data = encode([*messages[:-2], {**messages[-2], "content": tail}, messages[-1]])
                limit = budget(tokens)
    elif not limit:
        low, high = 1, prior_turns(messages)
        while low <= high:
            count = (low + high) // 2
            candidate = omit_turns(messages, count)
            trial, extra = encode(candidate)
            allowed = budget(trial)
            if allowed or not limit:
                tokens, data, limit = trial, extra, allowed
                stats.update(history_turns_omitted=count, history_messages_omitted=len(messages) - len(candidate))
            if allowed:
                high = count - 1
            else:
                low = count + 1
    stats.update(max_tokens=limit, configured_max_tokens=cap, prompt_tokens=len(tokens))
    return tokens, data, limit, stats
