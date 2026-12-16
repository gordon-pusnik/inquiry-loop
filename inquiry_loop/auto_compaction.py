"""Optional preflight for already compacted prompts. Never call a model or change a backend limit."""
import json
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


def _tighten(messages, prompt, keep, excess, selection):
    turns = _completed_turns(messages, False)
    if len(turns) <= keep:
        return
    # Both passes start from the unmodified transcript. Never excerpt an excerpt.
    stop = turns[len(turns) - keep - 1][1]
    for cap in (512, 256):
        trial = compact_observations(messages, tighter=cap)
        for index in range(turns[0][0], stop):
            if trial[index] is prompt[index]:
                continue
            saved = _message_cost(prompt[index]) - _message_cost(trial[index])
            if saved > 0:
                prompt[index] = trial[index]
                # Index from the end so removal of prior turns cannot shift the selection.
                selection[index - len(messages)] = (messages[index], trial[index])
                excess -= saved
                if excess <= 0:
                    return


def prepare_prompt(messages, model, *, allow_tools, continuation, selection):
    """Tighten older excerpts in stages. Reuse the same selection for an answer continuation."""
    prompt = compact_observations(messages, continuation=continuation)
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

    before = estimate_prompt(prompt, model, allow_tools)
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
        if before / limit < threshold:
            return prompt, None
        _tighten(messages, prompt, keep, before - goal, selection)
    after = estimate_prompt(prompt, model, allow_tools)
    return prompt, {"estimated_before": before, "estimated_after": after, "target": goal,
                    "limit": limit, "target_met": after <= goal}


def describe_preflight(report):
    if "skipped" in report:
        return "Auto-compaction skipped (" + report["skipped"] + ")"
    status = "target met" if report["target_met"] else "above target"
    return (f"Auto-compaction · estimated prompt {report['estimated_before']:,} → "
            f"{report['estimated_after']:,} tokens · {status} ({report['target']:,})")
