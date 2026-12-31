"""Manual and threshold-based prompt compaction without inference or backend limit changes."""
import json
import math
import os

from inquiry_loop.prompt_usage import _completed_turns, _text_length, compact_observations, compaction_enabled
from inquiry_loop.token_budget import monitoring_settings


def _message_cost(message):
    # A planning estimate, not backend usage. Exclude image bytes and opaque replay data.
    chars = _text_length(message)
    for call in message.get("tool_calls") or []:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            chars += sum(len(v) for v in function.values() if isinstance(v, str))
    return 6 + (chars + 2) // 3


def estimate_prompt(prompt, model, allow_tools):
    size = sum(map(_message_cost, prompt))
    if allow_tools:
        tools = getattr(model, "tool_schemas", None)
        if tools is None:
            tools = getattr(model, "tools", None)
        if isinstance(tools, (list, tuple)) and tools:
            size += (len(json.dumps(tools, ensure_ascii=False)) + 2) // 3
    return size


def observe_prompt(samples, prompt, model, allow_tools, stats):
    """Compare the submitted prompt with its own count, never a previous correction."""
    if os.getenv("INQUIRY_AUTO_COMPACT", "").lower() != "true" or not compaction_enabled():
        return
    if not isinstance(stats, dict) or stats.get("history_turns_omitted"):
        return
    actual = stats.get("prompt_tokens")
    if type(actual) is not int or actual <= 0:
        return
    raw = estimate_prompt(prompt, model, allow_tools)
    # Avoid extrapolating an unusually dense prompt (e.g. an image) without bound.
    if raw:
        samples[id(model), allow_tools] = min(2 * raw, max(raw, actual)) / raw


def _read_note(note, candidate):
    """Keep the working note and whichever excerpt is shorter."""
    if not note or len(note) <= _text_length(candidate):
        return note
    data = json.loads(candidate["content"])
    data["working_note_at_read_time_unverified"] = json.loads(note)["working_note_at_read_time_unverified"]
    shorter = json.dumps(data)
    return shorter if len(shorter) < len(note) else note


def _tighten(messages, prompt, keep, excess, selection, working_notes, read_cap, keep_reads):
    turns = _completed_turns(messages, False)
    # Exhaust older history first. Only then excerpt earlier reads from this task.
    passes = []
    if len(turns) > keep:
        history = range(turns[0][0], turns[len(turns) - keep - 1][1])
        passes.extend([(512, history), (256, history)])
    current = next((i for i in range(len(messages) - 1, -1, -1)
                    if messages[i]["role"] == "user"), len(messages))
    if read_cap:
        passes.append((None, range(current + 1, len(messages))))
    for cap, indices in passes:
        trial = compact_observations(messages, tighter=cap, active_start=indices.start if cap is None else None,
                                     keep_reads=keep_reads, active_chars=read_cap)
        for index in indices:
            if cap is None and (messages[index]["role"] != "tool" or prompt[index] is not messages[index]):
                continue
            if trial[index] is prompt[index] or (cap is None and trial[index] is messages[index]):
                continue
            if cap is None and working_notes and (note := working_notes.get(id(messages[index]))):
                trial[index] = {**trial[index], "content": _read_note(note, trial[index])}
            saved = _message_cost(prompt[index]) - _message_cost(trial[index])
            if saved > 0:
                prompt[index] = trial[index]
                # Index from the end so removal of prior turns cannot shift the selection.
                selection[index - len(messages)] = (messages[index], trial[index])
                excess -= saved
                if excess <= 0:
                    return


def manual_prompt(messages, protected, *, continuation=False):
    """Apply a saved manual boundary only to the older completed prefix."""
    baseline = compact_observations(messages, continuation=continuation)
    if protected is None:
        return baseline
    turns = _completed_turns(messages, continuation)
    if len(turns) <= protected:
        return baseline
    prompt = list(baseline)
    trial = compact_observations(messages, continuation=continuation, tighter=256, manual=True)
    stop = turns[len(turns) - protected - 1][1]
    for index in range(turns[0][0], stop):
        if trial[index] is not prompt[index] and _message_cost(trial[index]) < _message_cost(prompt[index]):
            prompt[index] = trial[index]
    return prompt


def manual_plan(history, through):
    """Compare history alone, without inventing a future request or including tool schemas."""
    try:
        keep = int(os.environ.get("INQUIRY_COMPACT_KEEP_TURNS", "4"))
        if keep < 0:
            raise ValueError
    except ValueError:
        raise ValueError("INQUIRY_COMPACT_KEEP_TURNS must be a nonnegative integer.") from None
    # The empty delimiter lets the shared validator check the final saved turn.
    messages = [*history, {"role": "user", "content": ""}]
    total = len(_completed_turns(messages, False))
    if total != sum(m["role"] == "user" for m in history):
        raise ValueError("Cannot compact an incomplete conversation.")
    if total <= keep:
        return through, f"Nothing to compact. Keeping the latest {keep} completed turns."
    if through >= total - keep:
        return through, "Already compacted through the eligible turns. No changes."
    before = manual_prompt(messages, total - through if through else None)
    after = manual_prompt(messages, keep)
    old = estimate_prompt(before[:-1], None, False)
    new = estimate_prompt(after[:-1], None, False)
    if new >= old:
        return through, f"No further reduction available. Estimated history {old:,} tokens."
    return total - keep, (f"Compacted context · estimated history {old:,} → {new:,} tokens "
                          f"(~{old - new:,} saved) · latest {keep} turns protected. "
                          "Full history retained. Use /compact off to undo manual compaction.")


def prepare_prompt(messages, model, *, allow_tools, continuation, selection, manual_keep=None, summaries=None,
                   samples=None, working_notes=None, read_cap=None):
    """Tighten older excerpts in stages. Reuse the same selection for an answer continuation."""
    prompt = manual_prompt(messages, manual_keep, continuation=continuation)
    if summaries:
        # Start from the full transcript so savings include summaries and tighter excerpts can still win.
        for index, message in enumerate(messages):
            note = summaries.get(id(message))
            if note and prompt[index] is not message and len(note) < _text_length(prompt[index]):
                prompt[index] = {**message, "content": note}
    if os.environ.get("INQUIRY_AUTO_COMPACT", "false").lower() != "true":
        return prompt, None
    if not compaction_enabled():
        return prompt, {"skipped": "enable INQUIRY_CONTEXT_COMPACTION"}
    limit, threshold, errors = monitoring_settings(getattr(model, "max_context_tokens", None))
    if errors:
        return prompt, {"skipped": "check INQUIRY_CONTEXT_LIMIT and INQUIRY_COMPACT_THRESHOLD"}
    if not limit:
        return prompt, {"skipped": "unknown context size, set INQUIRY_CONTEXT_LIMIT"}
    try:
        target = float(os.environ.get("INQUIRY_COMPACT_TARGET", "0.50"))
        keep = int(os.environ.get("INQUIRY_COMPACT_KEEP_TURNS", "4"))
        if not 0 < target < threshold or keep < 0:
            raise ValueError
    except ValueError:
        return prompt, {"skipped": "require 0 < target < threshold and nonnegative recent turns"}

    end = len(messages) - 2 if continuation else len(messages)
    current = next((i for i in range(end - 1, -1, -1) if messages[i]["role"] == "user"), end)
    # Protect recent results independently so a web search cannot displace a file read.
    counts = {"read_file": 0, "search_web": 0}
    for message in messages[current:end]:
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("function"), dict):
                name = call["function"].get("name")
                if isinstance(name, str) and name in counts:
                    counts[name] += 1
    reads = max(counts.values())
    keep_reads, preview = 1, 0
    if reads > 1:
        try:
            keep_reads = int(os.getenv("INQUIRY_ACTIVE_KEEP_READS", "1"))
            base = int(os.getenv("INQUIRY_OBSERVATION_PREVIEW_CHARS", "1024"))
            preview = int(os.getenv("INQUIRY_ACTIVE_PREVIEW_CHARS", str(base)))
            if keep_reads < 1 or preview < 0 or preview == 1:
                raise ValueError
            if reads > keep_reads and base >= 2 and preview:
                threshold = float(os.getenv("INQUIRY_ACTIVE_COMPACT_THRESHOLD", str(threshold)))
                target = float(os.getenv("INQUIRY_ACTIVE_COMPACT_TARGET", str(target)))
                if not 0 < target < threshold <= 1:
                    raise ValueError
            else:
                preview = 0
        except ValueError:
            return prompt, {"skipped": "check INQUIRY_ACTIVE_* settings and observation preview size"}
    scale = (samples or {}).get((id(model), allow_tools), 1)
    before = math.ceil(estimate_prompt(prompt, model, allow_tools) * scale)
    goal = int(limit * target)
    if continuation:
        # Exclude the two synthetic continuation messages from the original offsets.
        if not selection:
            return prompt, None
        for offset, (original, excerpt) in selection.items():
            index = len(prompt) - 2 + offset
            if index >= 0 and messages[index] is original:
                prompt[index] = excerpt
    else:
        selection.clear()
        if not read_cap and before / limit < threshold:
            return prompt, None
        excess = math.inf if read_cap else (before - goal) / scale
        _tighten(messages, prompt, keep, excess, selection, working_notes,
                 min(preview, read_cap) if read_cap else preview, keep_reads)
    after = math.ceil(estimate_prompt(prompt, model, allow_tools) * scale)
    return prompt, {"estimated_before": before, "estimated_after": after, "target": goal,
                    "estimate_scale": scale, "threshold": threshold,
                    "retry_preview_chars": min(preview, read_cap) if read_cap else None,
                    "limit": limit, "target_met": after <= goal}


def describe_preflight(report):
    if "skipped" in report:
        return "Auto-compaction skipped (" + report["skipped"] + ")"
    status = "target met" if report["target_met"] else "above target"
    scale = report.get("estimate_scale", 1)
    note = f" · calibrated ×{scale:.2f}" if scale > 1 else ""
    return (f"Auto-compaction · estimated prompt {report['estimated_before']:,} → "
            f"{report['estimated_after']:,} tokens · {status} ({report['target']:,}){note}")
