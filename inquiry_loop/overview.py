"""Optional Code-mode guidance for high-level project questions."""
import os
import re


_OVERVIEW = re.compile(
    r"\b(?:overview|summari[sz]e|summary|purpose|high[- ]level|what does .+ do|"
    r"what(?: is|['’]s) .+ (?:about|for))\b"
)
_PROJECT = re.compile(r"\b(?:projects?|repo|repository|codebase|application|app|workspace)\b")
_DEEP_OR_ACTION = re.compile(
    r"\b(?:audit|review|comprehensive|complete|detailed|exhaustive|thorough|in[- ]depth|deep|"
    r"all|every|each|entire|full|line[- ]by[- ]line|verify|inspect|assess|compare|"
    r"fix|change|edit|update|modify|write|create|implement|add|remove|delete|refactor|"
    r"run|test|debug|build|install|deploy|patch|trace|migrate|check)\b"
)


def project_overview(request):
    if not isinstance(request, str) or os.getenv("INQUIRY_OVERVIEW_GUIDANCE", "true").lower() != "true":
        return False
    text = " ".join(request.lower().split())
    return bool(_PROJECT.search(text) and _OVERVIEW.search(text) and not _DEEP_OR_ACTION.search(text))


OVERVIEW_GUIDANCE = (
    "For this project overview, start with the README introduction or equivalent project documentation. "
    "Identify the purpose, intended users and main capabilities. A truncated page is fine for an overview. "
    "Only read further to resolve a specific gap or conflict. Prefer search_file for a missing detail. "
    "When continuing a page use next_offset, without restarting at zero or rereading covered ranges. "
)


def read_progress(start, end, ranges):
    """Measure overlap against the union of previous ranges for this revision."""
    cursor = start
    overlap = 0
    for left, right in sorted(ranges):
        if left > max(end, cursor):
            break
        overlap += max(0, min(end, right) - max(cursor, left))
        cursor = max(cursor, right)
    return overlap, max(cursor, end)
