"""A read-only authoring workflow and isolated activation checks."""

import json

from inquiry_loop.response_types import ModelResponse
from . import BUNDLED
from .automatic import HEADER, SCHEMA, with_schema
from .management import LIMIT, _validate, companion_files
from .validation import evidence


CREATOR = BUNDLED / "skill-creator" / "SKILL.md"
FILE = {"type": "object", "properties": {
    "path": {"type": "string", "description": "Relative companion path, e.g. scripts/probe.py"},
    "content": {"type": "string", "description": "Complete UTF-8 file contents."}},
    "required": ["path", "content"], "additionalProperties": False}
STAGE = {"type": "function", "function": {
    "name": "stage_skill_file",
    "description": "Stage one new or changed companion in memory before draft_skill. Repeat to replace it.",
    "parameters": FILE}}
DRAFT = {"type": "function", "function": {
    "name": "draft_skill",
    "description": "Validate and preview a workspace skill. Only the user can apply the proposal.",
    "parameters": {"type": "object", "properties": {
        "definition": {"type": "string", "description": "Full SKILL.md with YAML name and description, then instructions."},
        "activate": {"type": "string", "description": "Example request that should activate this skill."},
        "skip": {"type": "string", "description": "Similar request that should not activate it."},
        "files": {"type": "array", "items": FILE,
                  "description": "Optional new or changed companions only. Omit unchanged and staged files."},
    }, "required": ["definition", "activate"], "additionalProperties": False},
}}


def scoped_model(model, schema, allowed, *extra):
    scoped = with_schema(model, schema, *extra)
    if scoped is None:
        raise ValueError("Choose a tool-capable Code model for skill creation and testing.")
    for attr in ("tool_schemas", "tools"):
        current = getattr(scoped, attr, None)
        if isinstance(current, (list, tuple)):
            setattr(scoped, attr, [s for s in current if s.get("function", s)["name"] in allowed])
    return scoped


def authoring(model, tools, manager, notify):
    staged = {}

    def stage_skill_file(path, content):
        updated = {**staged, **companion_files([dict(path=path, content=content)])}
        if len(updated) >= 128 or sum(map(len, updated.values())) > LIMIT:
            raise ValueError("Staged companions exceed the package limit.")
        staged.update(updated)
        return {"staged": list(staged), "saved": False, "next": "Call draft_skill when ready."}

    def draft_skill(files=None, **args):
        merged = {**staged, **companion_files(files)}
        preview = manager.draft(files=[dict(path=k, content=v.decode()) for k, v in merged.items()], **args)
        staged.clear()
        notify(preview)
        return {"draft": manager.pending.name, "saved": False,
                "message": "Preview ready. The user can test, apply or discard it."}

    readers = {name: tools[name] for name in ("list_dir", "read_file", "search_file") if name in tools}
    readers["draft_skill"] = draft_skill
    readers["stage_skill_file"] = stage_skill_file
    return scoped_model(model, DRAFT, readers, STAGE), readers


def test_examples(manager, model):
    """Ask the current model to choose a skill. Never dispatch a returned call."""
    draft = manager.pending
    if not draft or not draft.examples:
        raise ValueError("Create a draft with activation examples first.")
    skill = _validate(draft.after)
    report = evidence(draft)
    for key in ("activate", "skip")[:len(draft.examples)]:
        report.record(key, "model", "Blocked", reason="Model check incomplete")
    scoped = scoped_model(model, SCHEMA, {"load_skill"})
    system = HEADER + json.dumps([draft.name, skill.description])
    results = []
    for expected, request in zip((True, False), draft.examples):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        response = ModelResponse.coerce(scoped.respond(messages), getattr(scoped, "last_stats", None))
        calls = response.tool_calls
        passed = not calls and bool((response.text or "").strip()) and not expected
        if expected and len(calls) == 1:
            try:
                function = calls[0]["function"]
                passed = function["name"] == "load_skill" and json.loads(function["arguments"]) == {"name": draft.name}
            except (KeyError, ValueError, TypeError):
                passed = False
        label = "activate" if expected else "skip"
        report.record(label, "model", "Passed" if passed else "Failed")
        results.append(f"{'PASS' if passed else 'FAIL'} · {label} · {request}")
    return "\n".join(results)
