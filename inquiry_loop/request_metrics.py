"""Track per-attempt token usage separately from aggregate request speed."""

import math

from inquiry_loop.response_types import token_counts


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


class RequestMetrics:
    def __init__(self, warn=None):
        self.warn = warn
        self.tokens = 0.0
        self.seconds = 0.0
        self.kind = None
        self.complete = True
        self.calls = 0
        self.history_turns_omitted = 0
        self.recoveries = 0
        self.attempts = []

    def record_attempt(self, model, stats):
        # llama.cpp may have retried context overflows within one respond() call.
        stats = dict(stats) if isinstance(stats, dict) else {}
        retries = getattr(model, "context_retries", None)
        if isinstance(retries, list):
            self.recoveries += len(retries)
            for attempt in retries:
                self.record(attempt)
            if retries:
                stats.setdefault("history_turns_omitted", retries[-1]["omitted_turns"])
        stats.setdefault("max_tokens", getattr(model, "max_tokens", getattr(model, "max_new_tokens", None)))
        stats.setdefault("context_size", getattr(model, "max_context_tokens", None))
        self.record(stats)

    def context_warning(self):
        if self.attempts:
            last = self.attempts[-1]
            cap = last.get("configured_max_tokens", last["max_tokens"])
            if last["remaining"] is not None and cap and last["remaining"] < cap:
                return (f"Warning: {last['remaining']} context tokens remain. "
                        f"A full {cap}-token response would not fit.")
        return ""

    def token_summary(self):
        if not self.attempts:
            return ""
        last = self.attempts[-1]
        if not self.recoveries and not any(v is not None for v in last.values()):
            return ""

        def show(value):
            return "unknown" if value is None else str(value)

        cap = show(last["max_tokens"])
        if "configured_max_tokens" in last and last["configured_max_tokens"] != last["max_tokens"]:
            cap += f" (configured {last['configured_max_tokens']})"
        parts = [f"Tokens (attempt {self.calls})", f"prompt {show(last['prompt_tokens'])}",
                 f"generated {show(last['completion_tokens'])}", f"output cap {cap}",
                 f"context {show(last['context_size'])}", f"remaining {show(last['remaining'])}",
                 f"recoveries {self.recoveries}", f"older turns omitted {self.history_turns_omitted}"]
        if "reasoning_tokens" in last:
            parts.append(f"reasoning {last['reasoning_tokens']}")
        if len(self.attempts) > 1 and "reasoning_tokens" in self.attempts[-2]:
            parts.append(f"previous attempt reasoning {self.attempts[-2]['reasoning_tokens']}")
        if last.get("cause"):
            cause = {"context": "context budget exceeded", "output": "output cap reached",
                     "unknown": "limit type unknown"}[last["cause"]]
            parts.extend([cause, f"response {last['response_kind'].replace('_', ' ')}"])
        if warning := self.context_warning():
            parts.append(warning)
        return " · ".join(parts)

    def record(self, stats):
        self.calls += 1
        stats = stats if isinstance(stats, dict) else {}
        # Engine decode counts can differ from API usage (e.g. speculative decoding).
        generated = stats.get("completion_tokens", stats.get("generation_tokens"))
        counts = token_counts(stats.get("prompt_tokens"), generated, stats.get("max_tokens"),
                              stats.get("context_size"))
        prompt, output, size = counts["prompt_tokens"], counts["completion_tokens"], counts["context_size"]
        if type(stats.get("reasoning_tokens")) is int and stats["reasoning_tokens"] >= 0:
            counts["reasoning_tokens"] = stats["reasoning_tokens"]
        if type(stats.get("configured_max_tokens")) is int:
            counts["configured_max_tokens"] = stats["configured_max_tokens"]
        counts["remaining"] = None
        if size is not None and prompt is not None:
            if prompt >= size:
                counts["remaining"] = 0
            elif output is not None:
                counts["remaining"] = max(0, size - prompt - output)
        if stats.get("cause") in ("context", "output", "unknown") and "response_kind" in stats:
            counts.update(cause=stats["cause"], response_kind=stats["response_kind"])
        self.attempts.append(counts)
        omitted = stats.get("history_turns_omitted")
        if type(omitted) is int and omitted > 0:
            self.history_turns_omitted += omitted
        tokens = _number(stats.get("generation_tokens"))
        seconds = _number(stats.get("generation_seconds"))
        rate = _number(stats.get("generation_tps"))
        kind = stats.get("speed_kind", "generation")
        # Strata's engine clock/rate measures native decode work, which can
        # differ from API-visible tokens after parsing or speculative decoding.
        if seconds is not None and seconds > 0 and rate is not None and rate > 0:
            tokens = rate * seconds
        elif tokens is not None and tokens > 0 and rate is not None and rate > 0:
            seconds = tokens / rate
        if (tokens is None or tokens <= 0 or seconds is None or seconds <= 0
                or kind not in ("generation", "request")
                or self.kind is not None and kind != self.kind):
            self.complete = False
            return
        self.kind = kind
        self.tokens += tokens
        self.seconds += seconds

    def as_dict(self):
        return {"calls": self.calls, "attempts": list(self.attempts), "recoveries": self.recoveries,
                "history_turns_omitted": self.history_turns_omitted, "complete": self.complete, "speed_kind": self.kind,
                "measured_tokens": self.tokens, "measurement_seconds": self.seconds,
                "tokens_per_second": self.tokens / self.seconds if self.complete and self.calls and self.seconds else None}

    def summary(self, elapsed, backend):
        rate = f"{self.tokens / self.seconds:.2f}" if self.complete and self.calls and self.seconds else "N/A"
        suffix = " (includes prompt processing and request overhead)" if rate != "N/A" and self.kind == "request" else ""
        return f"{backend} processed request in {elapsed:.2f} seconds, tokens per second = {rate}{suffix}"
