"""Request-local observation compaction and text-only prompt estimates."""

import json
import os
from pathlib import Path

from inquiry_loop.history_compaction import compact_history
from inquiry_loop.token_budget import omit_turns, prior_turns
from inquiry_loop.tool_recovery import _unique_object


_READ_ONLY = {"list_dir", "list_tree", "read_file", "search_file", "search_web"}
_KNOWN_TOOLS = _READ_ONLY | {"move_file", "delete_file", "remove_dir", "write_file", "edit_lines", "read_file_image", "run_shell", "run_workspace"}
_MIN_WRITE_CHARS = 1024
_RECEIPT = json.dumps({"duplicate": "Identical result retained at the latest matching call."})


def compaction_enabled():
    return os.environ.get("INQUIRY_CONTEXT_COMPACTION", "false").lower() == "true"


def _write_receipt(arguments, result, *, line_edit=False):
    """Accept only the built-in write_file success shape. Never supply executable content."""
    if len(arguments) < _MIN_WRITE_CHARS or not isinstance(result, str):
        return None
    try:
        args = json.loads(arguments, object_pairs_hook=_unique_object)
        saved = json.loads(result, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if line_edit:
        if (not isinstance(args, dict) or set(args) - {"path", "content", "operation", "start_line", "end_line"}
                or not isinstance(saved, dict) or set(saved) != {"path","bytes_written","start_line","lines_removed","lines_added"}
                or not isinstance(args.get("content"), str) or len(args["content"]) < _MIN_WRITE_CHARS
                or type(saved["bytes_written"]) is not int):
            return None
        return json.dumps({**args, "content": "[Completed line edit. Content omitted. Read file before editing.]"})
    if not isinstance(args, dict) or set(args) - {"path", "content", "old_text"}:
        return None
    if not isinstance(saved, dict) or set(saved) != {"path", "bytes_written"}:
        return None
    path, content, old = args.get("path"), args.get("content"), args.get("old_text")
    target, size = saved["path"], saved["bytes_written"]
    if not (isinstance(path, str) and path and isinstance(target, str) and target
            and isinstance(content, str) and type(size) is int and size >= 0):
        return None
    if old is not None and (not isinstance(old, str) or not old):
        return None
    if len(content) + len(old or "") < _MIN_WRITE_CHARS:
        return None
    # Browser tools resolve relative paths against the selected workspace.
    if path != target:
        relative, absolute = Path(path), Path(target)
        if (not relative.parts or relative.is_absolute() or not absolute.is_absolute()
                or absolute.parts[-len(relative.parts):] != relative.parts):
            return None
    try:
        if old is None and len(content.encode("utf-8")) != size:
            return None
    except UnicodeEncodeError:
        return None
    # Keep the compacted historical call within write_file's declared schema.
    # Extra synthetic keys can be copied by the model into a new call and are
    # then passed as unexpected keyword arguments to workspace wrappers.
    receipt_args = {
        "path": path,
        "content": f"[Previous write completed ({size} bytes); original content omitted from prompt.]",
    }
    if old is not None:
        receipt_args["old_text"] = "[Previous matched text omitted from prompt.]"
    receipt = json.dumps(receipt_args)
    return receipt if len(receipt) < len(arguments) else None


def _older_observation(name, text, keep, *, active=False):
    """Keep structured metadata and both ends of a large, successful result."""
    if not isinstance(text, str) or len(text) <= 2 * keep:
        return None
    try:
        data = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or "error" in data or "partial_preview" in data:
        return None
    if name == "search_web":
        rows = data.get("results")
        if (data.get("status") != "ok" or not isinstance(rows, list) or not rows
                or not all(isinstance(row, dict) and all(isinstance(row.get(k), str)
                           for k in ("title", "url", "snippet")) for row in rows)):
            return None
        # Preserve exact citation URLs and mark excerpts so they cannot be mistaken for full evidence.
        per_source = keep // len(rows)
        for row in rows:
            title = row["title"][:per_source // 3]
            row["title"] = title
            row["snippet"] = row["snippet"][:per_source - len(title)]
        data["partial_preview"] = {"field": "results", "note": "Earlier titles and snippets shortened. URLs unchanged."}
        preview = json.dumps(data)
        return preview if len(preview) < len(text) else None
    if "status" in data:
        return None
    if name in ("run_shell", "run_workspace"):
        if (type(data.get("exit_code")) is not int or data["exit_code"] != 0
                or data.get("timed_out") is not False or data.get("output_limit_exceeded") is not False
                or not isinstance(data.get("stderr"), str)):
            return None
        field = "stdout"
    elif name in ("read_file", "list_dir", "list_tree", "search_file") and isinstance(data.get("path"), str):
        field = {"read_file": "content", "list_dir": "entries", "list_tree": "entries", "search_file": "matches"}[name]
    else:
        return None

    value = data.get(field)
    if field in ("stdout", "content"):
        if not isinstance(value, str) or len(value) <= 2 * keep:
            return None
        first, last = (keep + 1) // 2, keep // 2
        unit = "characters"
    else:
        if not isinstance(value, list) or len(value) <= 4:
            return None
        first = last = 2
        unit = "items"
    del data[field]
    data["partial_preview"] = {"field": field, "first": value[:first], "last": value[-last:],
                               "omitted_" + unit: len(value) - first - last}
    if active:
        data["partial_preview"]["note"] = "Earlier read shortened. Use read_file for omitted details if needed."
    preview = json.dumps(data)
    return preview if len(preview) < len(text) else None


def _completed_turns(messages, continuation):
    # The synthetic user directive on a continuation does not complete the active task.
    turns = messages[:-2] if continuation else messages
    count = prior_turns(turns)
    if not count:
        return []
    starts = [i for i, message in enumerate(turns) if message["role"] == "user"]
    return list(zip(starts[:count], starts[1:count + 1]))


def prior_skill_receipts(messages):
    """Keep replay IDs and original checkpoints, but expire previous skill tool data."""
    result = messages
    for index in range(1, len(messages)):
        message = messages[index]
        if message.get("role") != "tool":
            continue
        calls = messages[index - 1].get("tool_calls") or []
        if len(calls) != 1 or not isinstance(calls[0], dict):
            continue
        call = calls[0]
        function = call.get("function")
        if (call.get("id") != message.get("tool_call_id") or not isinstance(function, dict)
                or function.get("name") not in ("load_skill", "read_skill_file", "run_skill_script")):
            continue
        if result is messages:
            result = list(messages)
        result[index] = {**message, "content": '{"expired":true,"scope":"previous request"}'}
    return result


def compact_observations(messages, *, continuation=False, tighter=None, manual=False,
                         active_start=None, keep_reads=1, active_chars=None):
    """Shorten completed answers and tool exchanges in a prompt-only copy."""
    if not manual and not compaction_enabled():
        return messages
    # One Responses replay item list can cover several assistant/tool pairs.
    replay_ids = {item.get("call_id") for message in messages for item in message.get("_replay_items") or []
                  if isinstance(item, dict) and item.get("type") == "function_call" and isinstance(item.get("call_id"), str)}
    try:
        keep = int(os.environ.get("INQUIRY_OBSERVATION_PREVIEW_CHARS", "1024"))
    except ValueError:
        keep = 0
    turns = _completed_turns(messages, continuation)
    historical = range(turns[0][0], turns[-1][1]) if turns and keep >= 2 else range(0)
    recent_reads = {"read_file": 0, "search_web": 0}
    candidates = {}
    latest = {}
    prompt = list(messages)
    compact_history(prompt, turns, limit_cap=tighter)
    for index in range(len(messages) - 1, 0, -1):
        result = messages[index]
        if result.get("role") != "tool" or result.get("_replay_items"):
            continue
        text = result.get("content")
        action = messages[index - 1]
        calls = action.get("tool_calls") or []
        if action.get("role") != "assistant" or len(calls) != 1 or not isinstance(calls[0], dict):
            continue
        call = calls[0]
        if not isinstance(call.get("id"), str) or not call["id"] or call["id"] != result.get("tool_call_id"):
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        name, args = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not isinstance(args, str):
            continue
        if name in ("write_file", "edit_lines"):
            if action.get("_replay_items") or call["id"] in replay_ids or call.get("type", "function") != "function":
                continue
            if receipt := _write_receipt(args, text, line_edit=name == "edit_lines"):
                compact_call = {**call, "function": {**function, "arguments": receipt}}
                prompt[index - 1] = {**action, "tool_calls": [compact_call]}
            continue
        eligible = index in historical and name in ("read_file", "list_dir", "list_tree", "search_file", "run_shell", "run_workspace")
        if active_start is not None and index >= active_start and name in recent_reads and keep >= 2:
            recent_reads[name] += 1
            eligible = recent_reads[name] > keep_reads
        if (eligible
                and not action.get("_replay_items") and call["id"] not in replay_ids
                and call.get("type", "function") == "function"):
            candidates[index] = name
        if name not in _READ_ONLY:
            continue
        key = (name, args)
        if key not in latest:
            latest[key] = index
            continue
        if not isinstance(text, str) or len(text) <= len(_RECEIPT) or messages[latest[key]].get("content") != text:
            continue
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and "error" not in data and data.get("status") != "error":
            prompt[index] = {**result, "content": _RECEIPT}
            # A duplicate receipt must always point to a complete result.
            candidates.pop(index, None)
            candidates.pop(latest[key], None)
    for index, name in candidates.items():
        result = messages[index]
        active = active_start is not None and index >= active_start
        chars = min(keep, tighter // 2) if tighter else keep
        if active and active_chars is not None:
            chars = active_chars
        if preview := _older_observation(name, result.get("content"), chars, active=active):
            prompt[index] = {**result, "content": preview}
    return prompt


def _text_length(message):
    content = message.get("content")
    if isinstance(content, list):
        return sum(len(part["text"]) for part in content
                   if isinstance(part, dict) and isinstance(part.get("text"), str))
    return len(content) if isinstance(content, str) else 0


def prompt_estimates(original, prompt, omitted=0, *, continuation=False):
    """Approximate visible text at four characters per token. Never store payloads."""
    if omitted:
        original = omit_turns(original, omitted)
        prompt = omit_turns(prompt, omitted)
    # AnswerRecovery appends an assistant prefix and a synthetic user directive.
    # Neither belongs to saved history or to the original user request.
    end = len(prompt) - 2 if continuation else len(prompt)
    current = next((i for i in range(end - 1, -1, -1) if prompt[i].get("role") == "user"), end)
    lengths = dict(instructions=0, history=0, current_request=0, tool_arguments=0, observations=0)
    saved = duplicates = writes = previews = preview_saved = 0
    active = active_saved = notes = 0
    answers = history_saved = 0
    by_tool = {}
    for index, (before, message) in enumerate(zip(original, prompt)):
        role = message.get("role")
        if role in ("system", "developer") or (index >= end and role == "user"):
            group = "instructions"
        elif role == "tool":
            group = "observations"
        elif index < current:
            group = "history"
        elif role == "user":
            group = "current_request"
        else:
            group = "current_assistant"
        size = _text_length(message)
        if size:
            lengths[group] = lengths.get(group, 0) + size
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                name = function.get("name")
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    lengths["tool_arguments"] += len(arguments)
                    label = name if isinstance(name, str) and name in _KNOWN_TOOLS else "other"
                    by_tool[label] = by_tool.get(label, 0) + len(arguments)
                if isinstance(name, str):
                    lengths["tool_names"] = lengths.get("tool_names", 0) + len(name)
        if before is not message and role == "assistant" and not message.get("tool_calls"):
            history_saved += _text_length(before) - size
            answers += 1
        elif before is not message and role == "assistant":
            saved += (len(before["tool_calls"][0]["function"]["arguments"])
                      - len(message["tool_calls"][0]["function"]["arguments"]))
            writes += 1
        elif before is not message and role == "tool":
            reduction = _text_length(before) - _text_length(message)
            saved += reduction
            if message["content"] == _RECEIPT:
                duplicates += 1
            elif index > current:
                active += 1
                active_saved += reduction
                notes += int("working_note_at_read_time_unverified" in json.loads(message["content"]))
            else:
                previews += 1
                preview_saved += reduction
    return {"compaction_enabled": compaction_enabled() or bool(saved or history_saved),
            "estimated_tokens": {key: (value + 3) // 4 for key, value in lengths.items()},
            "estimated_arguments_by_tool": {key: (value + 3) // 4 for key, value in by_tool.items()},
            "active_reads_compacted": active, "estimated_active_tokens_saved": active_saved // 4,
            "working_notes_used": notes,
            "writes_compacted": writes, "older_observations_compacted": previews,
            "estimated_observation_tokens_saved": preview_saved // 4,
            "history_turns_compacted": answers, "estimated_history_tokens_saved": history_saved // 4,
            "duplicate_results": duplicates, "estimated_tokens_saved": (saved + history_saved) // 4}
