"""Track per-attempt token usage separately from aggregate request speed."""

import math

from inquiry_loop.auto_compaction import describe_preflight
from inquiry_loop.prompt_usage import prompt_estimates
from inquiry_loop.response_types import token_counts
from inquiry_loop.token_budget import monitoring_settings


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _context_pressure(counts):
    """Measure one attempt without changing the backend's limits or retry policy."""
    prompt, output = counts["prompt_tokens"], counts["completion_tokens"]
    if prompt is None:
        return {}
    used = prompt + (output or 0)
    size = counts["context_size"] or None
    limit, threshold, notes = monitoring_settings(size)

    usage = "prompt only" if output is None else "total"
    label = f"{usage} {used:,}"
    fraction = None
    if limit:
        fraction = used / limit
        source = "configured limit" if limit != size else "context"
        label += f" / {limit:,} ({fraction:.1%} of {source})"
        if fraction >= threshold:
            notes.append(f"High context usage (threshold {threshold * 100:g}%)")
    else:
        label += " tokens (utilization unknown)"
    return {"context_usage": label, "pressure_notice": " · ".join(notes),
            "monitoring_limit": limit, "context_fraction": fraction,
            "high_context_usage": fraction >= threshold if fraction is not None else None}


class RequestMetrics:
    def __init__(self, warn=None, *, detail=None):
        self.warn = warn
        self.detail = warn if detail is None else detail
        self.tokens = 0.0
        self.seconds = 0.0
        self.kind = None
        self.complete = True
        self.calls = 0
        self.measured_calls = 0
        self.file_reads = 0
        self.overlapping_reads = 0
        self.redundant_reads = 0
        self.overview_guidance = False
        self.history_turns_omitted = 0
        self.recoveries = 0
        self.attempts = []
        self._pressure_level = 0
        self._short_on_space = False
        self._preflight_notified = None
        self.summary_status = None

    def notify_preflight(self, report):
        if self._preflight_notified is None:
            notify = self.warn if "skipped" in report else self.detail
            if notify:
                notify(describe_preflight(report))
                self._preflight_notified = report

    def record_attempt(self, model, stats, original=None, prompt=None, *, already_omitted=False,
                       continuation=False, preflight=None):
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
        if stats.get("context_size") is None:
            stats["context_size"] = getattr(model, "max_context_tokens", None)
        self.record(stats)
        if preflight:
            self.attempts[-1]["auto_compaction"] = preflight
        if prompt:
            omitted = stats.get("history_turns_omitted", 0)
            removed = omitted if type(omitted) is int and omitted > 0 and not already_omitted else 0
            self.attempts[-1].update(prompt_estimates(original, prompt, removed, continuation=continuation))

    def context_warning(self):
        if not self.attempts:
            return ""
        last = self.attempts[-1]
        notices = [last.get("pressure_notice", "")]
        cap = last.get("configured_max_tokens", last["max_tokens"])
        if last.get("headroom_warning"):
            notices.append(f"Warning: {last['remaining']} context tokens remain. "
                           f"A full {cap}-token response would not fit.")
        return " · ".join(filter(None, notices))

    def token_summary(self):
        if not self.attempts:
            return ""
        last = self.attempts[-1]
        has_counts = any(last.get(key) is not None for key in
                         ("prompt_tokens", "completion_tokens", "max_tokens", "context_size", "reasoning_tokens"))
        if not (self.file_reads or self.summary_status or self.recoveries or has_counts or last.get("auto_compaction") or last.get("cause") or last.get("history_turns_compacted")
                or last.get("estimated_tokens", {}).get("observations")):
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
        if self.file_reads:
            label = "Overview" if self.overview_guidance else "Code"
            parts.append(f"{label} · {self.file_reads} file reads, {self.overlapping_reads} overlapping, "
                         f"{self.redundant_reads} fully repeated, {self.calls} model calls")
        if self.summary_status:
            parts.append(f"History summaries · {self.summary_status}")
        notes = [a for a in self.attempts if a.get("working_note")]
        if notes:
            generated = sum(bool(a.get("working_note_generated")) for a in notes)
            parts.append(f"Working notes · {generated} generated, {len(notes) - generated} fallback")
            shortened = sum("working_note_kept_chars" in a for a in notes)
            if shortened:
                parts[-1] += f", {shortened} shortened"
            if notes[-1].get("working_notes_suspended"):
                parts[-1] += ", suspended"
        if "context_usage" in last:
            parts.append(last["context_usage"])
        preflight = last.get("auto_compaction")
        if preflight and preflight != self._preflight_notified:
            parts.append(describe_preflight(preflight))
        if estimates := last.get("estimated_tokens"):
            parts.append("Estimated text tokens " + ", ".join(
                f"{name.replace('_', ' ')} {amount:,}" for name, amount in estimates.items()))
            if by_tool := last["estimated_arguments_by_tool"]:
                ranked = sorted(by_tool.items(), key=lambda item: -item[1])
                parts.append("Estimated arguments by tool " + ", ".join(
                    f"{name} {amount:,}" for name, amount in ranked))
            if last["compaction_enabled"] and estimates["observations"]:
                parts.append(f"duplicate results compacted {last['duplicate_results']} · "
                             f"writes compacted {last['writes_compacted']} · "
                             f"older observations compacted {last['older_observations_compacted']} "
                             f"(~{last['estimated_observation_tokens_saved']:,} tokens saved)")
            if last.get("active_reads_compacted"):
                parts.append(f"active reads compacted {last['active_reads_compacted']} "
                             f"(~{last['estimated_active_tokens_saved']:,} tokens saved, "
                             f"{last['working_notes_used']} working notes used)")
            if preflight and preflight.get("retry_preview_chars"):
                parts.append(f"overflow preview cap {preflight['retry_preview_chars']} characters")
            if last["history_turns_compacted"]:
                parts.append(f"history turns compacted {last['history_turns_compacted']} "
                             f"(~{last['estimated_history_tokens_saved']:,} tokens saved)")
            if last["compaction_enabled"] and (estimates["observations"] or last["history_turns_compacted"]):
                parts.append(f"estimated tokens saved {last['estimated_tokens_saved']:,}")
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
        counts.update(_context_pressure(counts))
        # Announce entry into high usage and crossing the monitoring limit once
        # per request. Keep showing current utilization on every attempt.
        if counts.get("high_context_usage") is not None:
            level = int(counts["high_context_usage"]) + int(counts["context_fraction"] >= 1)
            if level == 2 and self._pressure_level == 1:
                counts["pressure_notice"] = "High context usage (at or above 100% of the monitoring limit)"
            elif level and level <= self._pressure_level:
                counts["pressure_notice"] = ""
            self._pressure_level = level
        cap = counts.get("configured_max_tokens", counts["max_tokens"])
        if counts["remaining"] is not None and cap:
            short = counts["remaining"] < cap
            counts["headroom_warning"] = short and not self._short_on_space
            self._short_on_space = short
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
        self.measured_calls += 1
        self.kind = kind
        self.tokens += tokens
        self.seconds += seconds

    def as_dict(self):
        return {**({"summary_status": self.summary_status} if self.summary_status else {}),
                "file_reads": self.file_reads, "overlapping_reads": self.overlapping_reads,
                "redundant_reads": self.redundant_reads, "overview_guidance": self.overview_guidance,
                "calls": self.calls, "attempts": list(self.attempts), "recoveries": self.recoveries,
                "history_turns_omitted": self.history_turns_omitted, "complete": self.complete, "speed_kind": self.kind,
                "measured_calls": self.measured_calls, "measured_tokens": self.tokens, "measurement_seconds": self.seconds,
                "tokens_per_second": self.tokens / self.seconds if self.measured_calls and self.seconds else None}

    def summary(self, elapsed, backend):
        rate = f"{self.tokens / self.seconds:.2f}" if self.measured_calls and self.seconds else "N/A"
        suffix = " (includes prompt processing and request overhead)" if rate != "N/A" and self.kind == "request" else ""
        if self.measured_calls and not self.complete:
            suffix += f" ({self.measured_calls}/{self.calls} calls measured)"
        return f"{backend} processed request in {elapsed:.2f} seconds, tokens per second = {rate}{suffix}"
