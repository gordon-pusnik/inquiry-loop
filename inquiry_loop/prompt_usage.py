"""Request-local observation compaction and text-only prompt estimates."""

import json
import os
from pathlib import Path

from inquiry_loop.token_budget import omit_turns
from inquiry_loop.tool_recovery import _unique_object


_READ_ONLY = {"list_dir", "read_file", "search_file", "search_web"}
_KNOWN_TOOLS = _READ_ONLY | {"write_file", "read_file_image", "run_shell", "run_workspace"}
_MIN_WRITE_CHARS = 1024
_RECEIPT = json.dumps({"duplicate": "Identical result retained at the latest matching call."})


def compaction_enabled():
    return os.environ.get("INQUIRY_CONTEXT_COMPACTION", "false").lower() == "true"


def _write_receipt(arguments, result):
    """Accept only the built-in write_file success shape. Never supply executable content."""
    if len(arguments) < _MIN_WRITE_CHARS or not isinstance(result, str):
        return None
    try:
        args = json.loads(arguments, object_pairs_hook=_unique_object)
        saved = json.loads(result, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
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
    receipt = json.dumps({"path": path, "operation": "edit" if old is not None else "write",
                          "status": "completed", "bytes_written": size, "content_omitted": True})
    return receipt if len(receipt) < len(arguments) else None


def compact_observations(messages):
    """Shorten completed writes and earlier duplicate reads in a prompt-only copy."""
    if not compaction_enabled():
        return messages
    # One Responses replay item list can cover several assistant/tool pairs.
    replay_ids = {item.get("call_id") for message in messages for item in message.get("_replay_items") or []
                  if isinstance(item, dict) and item.get("type") == "function_call" and isinstance(item.get("call_id"), str)}
    latest = {}
    prompt = list(messages)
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
        if name == "write_file":
            if action.get("_replay_items") or call["id"] in replay_ids or call.get("type", "function") != "function":
                continue
            if receipt := _write_receipt(args, text):
                compact_call = {**call, "function": {**function, "arguments": receipt}}
                prompt[index - 1] = {**action, "tool_calls": [compact_call]}
            continue
        if name not in _READ_ONLY:
            continue
        key = (name, args)
        if key not in latest:
            latest[key] = text
            continue
        if not isinstance(text, str) or len(text) <= len(_RECEIPT) or latest[key] != text:
            continue
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and "error" not in data and data.get("status") != "error":
            prompt[index] = {**result, "content": _RECEIPT}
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
    saved = duplicates = writes = 0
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
        if before is not message and role == "assistant":
            saved += (len(before["tool_calls"][0]["function"]["arguments"])
                      - len(message["tool_calls"][0]["function"]["arguments"]))
            writes += 1
        elif before is not message and role == "tool":
            saved += _text_length(before) - _text_length(message)
            duplicates += 1
    return {"compaction_enabled": compaction_enabled(),
            "estimated_tokens": {key: (value + 3) // 4 for key, value in lengths.items()},
            "estimated_arguments_by_tool": {key: (value + 3) // 4 for key, value in by_tool.items()},
            "writes_compacted": writes,
            "duplicate_results": duplicates, "estimated_tokens_saved": saved // 4}
