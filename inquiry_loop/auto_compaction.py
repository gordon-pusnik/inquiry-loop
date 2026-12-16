"""Manual and threshold-based prompt compaction without inference or backend limit changes."""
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


def prepare_prompt(messages, model, *, allow_tools, continuation, selection, manual_keep=None, summaries=None):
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
