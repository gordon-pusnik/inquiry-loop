"""Extract earlier answer excerpts without rewriting user instructions or tool exchanges."""
import os
import re


_IMPORTANT = re.compile(
    r"\b(?:decided|decisions?|chose|agreed|require(?:d|ments?)?|constraints?|must|never|"
    r"do not|don't|changed|created|updated|edited|removed|renamed|fixed|implemented|"
    r"pending|remaining|unresolved|blocked|failed|todo|next steps?|still need|not yet)\b"
    r"|\[ \]|\b[\w-]+\.[a-z0-9]{1,8}\b", re.IGNORECASE)
_HEADER = "[Excerpts from an earlier answer. Some text omitted.]\n"
_GAP = "\n[…]\n"


def _excerpt(text, limit):
    """Retain the ends and selected complete passages, in their original order."""
    edge = limit // 4
    start, end = edge, len(text) - edge
    remaining = limit - 2 * edge - len(_HEADER) - len(_GAP)
    parts = [text[:start]]
    for match in re.finditer(r"[^\n]+?(?:[.!?](?=\s)|(?=\n|$))", text):
        if match.start() < start or match.end() > end:
            continue
        cost = len(_GAP) + match.end() - match.start()
        if cost <= remaining and _IMPORTANT.search(match[0]):
            parts.append(match[0])
            remaining -= cost
    parts.append(text[end:])
    return _HEADER + _GAP.join(parts)


def compact_history(prompt, turns, *, limit_cap=None):
    """Replace only final assistant prose in a prompt copy. Keep one message per role."""
    try:
        keep = int(os.environ.get("INQUIRY_COMPACT_KEEP_TURNS", "4"))
        limit = int(os.environ.get("INQUIRY_HISTORY_PREVIEW_CHARS", "1024"))
    except ValueError:
        return
    if keep < 0 or limit < 256:
        return
    if limit_cap is not None:
        limit = min(limit, limit_cap)
    for start, stop in turns[:max(0, len(turns) - keep)]:
        index = stop - 1
        while index > start and prompt[index]["role"] == "system":
            index -= 1
        answer = prompt[index]
        text = answer.get("content")
        if (answer["role"] != "assistant" or answer.get("tool_calls") or answer.get("_replay_items")
                or not isinstance(text, str) or len(text) <= 2 * limit):
            continue
        prompt[index] = {**answer, "content": _excerpt(text, limit)}
