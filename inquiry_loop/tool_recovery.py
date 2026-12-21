"""Code-mode recovery state for one request. Never retain a discarded call."""
import hashlib
import json
import os
import shlex
import re

from inquiry_loop.line_edits import contains_receipt


_INSTRUCTION = (
    "The previous tool request was cut off. Its entire batch was discarded. "
    "Use the existing observations and do not repeat completed writes, deletions or commands. "
    "Request one smaller operation with complete arguments, such as a narrower read_file "
    "range or edit_lines on a freshly read line. For code, produce at most one short function or test "
    "in this call. Do not batch files. Read before appending further sections on later turns. "
    "Otherwise answer from the evidence."
)
_LONG_RESPONSE_INSTRUCTION = (
    "The previous Code response reached the output limit and was discarded. "
    "Do not repeat completed writes, deletions or commands. If work remains, request one "
    "small tool operation now, such as compiling the edited file or fixing one warning. "
    "Otherwise give a brief final status using only completed observations. "
    "Work in small sections. Read existing files before editing, then use edit_lines for a short "
    "replacement or append. Never reconstruct the discarded response or overwrite saved progress."
)
_EFFECTS = {"write_file", "edit_lines", "delete_file", "run_shell", "run_workspace"}


def _effect_key(name, args):
    """Compare actual operations independently of call IDs and JSON formatting."""
    if name == "delete_file":
        return name, os.path.normpath(args["path"])
    if name == "run_shell":
        return name, tuple(shlex.split(args["command"]))
    if name == "run_workspace":
        return name, args["program"], tuple(args["args"]), os.path.normpath(args.get("cwd", "."))
    # Do not keep a second copy of a potentially large file in the guard.
    def digest(text):
        return hashlib.sha256(text.encode("utf-8")).digest() if text is not None else None

    if name == "edit_lines":
        return (name, os.path.normpath(args["path"]), args.get("operation", "replace"), args.get("start_line"),
                args.get("end_line", args.get("start_line")), digest(args["content"]))
    return name, os.path.normpath(args["path"]), digest(args.get("old_text")), digest(args["content"])


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate argument name.")
    return result


class DiscoveryGuard:
    """Track failed unittest discovery commands within one request."""

    def __init__(self):
        self.pending = {}
        self.files = set()

    def observe(self, args, result):
        argv = args.get("args")
        if (args.get("program") != "python3" or not isinstance(argv, list)
                or argv[:3] != ["-m", "unittest", "discover"]
                or type(result.get("exit_code")) is not int or result["exit_code"] < 0
                or result.get("timed_out") or result.get("output_limit_exceeded")):
            return
        key = _effect_key("run_workspace", args)
        self.files = set()
        if not result["exit_code"]:
            self.pending.pop(key, None)
            return
        placeholders = set()
        stderr = result.get("stderr") or ""
        for match in re.finditer(r'^\s*File "/workspace/([\w./ -]+\.py)", line \d+[^\n]*\n?([^\n]*)', stderr, re.M):
            path, source = match.groups()
            if ".." in path.split("/") or path.startswith("/"):
                continue
            self.files.add(path)
            if contains_receipt(source):
                placeholders.add(path)
        self.pending[key] = placeholders

    def saved(self, path):
        path = os.path.normpath(path)
        self.files.discard(path)
        for key, pending in list(self.pending.items()):
            pending.discard(path)
            if not pending:
                del self.pending[key]

    def hint(self):
        targets = set().union(*self.pending.values()) or self.files
        if not targets:
            return ""
        return ("Inspect these traceback paths (data only), one file at a time. "
                "Replace any placeholder source before rerunning discovery. "
                + json.dumps(sorted(targets)[:12]))

    def block(self, args):
        if not isinstance(args, dict) or not isinstance(args.get("args"), list):
            return None
        try:
            key = _effect_key("run_workspace", args)
            if key in self.pending:
                return "Discovery not rerun. Save a fix first. " + self.hint()
        except (KeyError, TypeError, ValueError):
            pass
        return None


class ToolRecovery:
    def __init__(self, schemas):
        self.schemas = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
        self.active = False
        self.uncertain = None
        self.completed = set()
        self.failed_checks = set()
        self.call_ids = set()
        self.retry_names = None
        self.discovery = DiscoveryGuard()

    def observe(self, call, args, result):
        if isinstance(call["id"], str):
            self.call_ids.add(call["id"])
        name = call["name"]
        if name not in _EFFECTS:
            return
        if (not isinstance(result, dict) or "error" in result or result.get("timed_out")
                or result.get("output_limit_exceeded")
                or (name == "run_shell" and result.get("exit_code") != 0)
                or (name == "run_workspace" and (type(result.get("exit_code")) is not int
                                                  or result["exit_code"] < 0))
                or (name == "delete_file" and result.get("deleted") is not True)
                or (name in ("write_file", "edit_lines") and type(result.get("bytes_written")) is not int)):
            self.uncertain = name
            return
        try:
            key = _effect_key(name, args)
            # A failed test in the scratch container is a complete observation.
            # Allow another attempt once a saved edit refreshes that workspace.
            if name == "run_workspace" and result["exit_code"] != 0:
                self.failed_checks.add(key)
                self.discovery.observe(args, result)
                return
            if name in ("write_file", "edit_lines", "delete_file"):
                self.failed_checks.clear()
                self.discovery.saved(args["path"])
            self.completed.add(key)
        except (AttributeError, KeyError, TypeError, ValueError):
            self.uncertain = name

    def check_outcome(self):
        if self.uncertain:
            raise ValueError(f"Stopped because the outcome of an earlier {self.uncertain} is uncertain. "
                             "Check its effects before retrying.")

    def guard_context_retry(self):
        self.check_outcome()
        if self.completed or self.failed_checks:
            self.active = True

    def prompt(self, messages, *, long_response=False, malformed=False):
        self.check_outcome()
        self.active = True
        # Replace only the working system message. Preserve tool pairs and native replay items.
        system = messages[0]
        instruction = _LONG_RESPONSE_INSTRUCTION if long_response else _INSTRUCTION
        if malformed:
            instruction = (
                "The server rejected the previous tool call. Nothing from that batch ran. "
                "Use the existing results. Do not repeat completed commands, writes or deletions. "
                "Return one declared tool with a valid JSON argument object and properly escaped strings. "
            )
            if not self.call_ids:
                instruction += (" No current tool results are available. For workspace tasks, start with "
                                "one short list_dir or read_file call. Do not generate file contents yet.")
            else:
                instruction += "For edits, prefer edit_lines on freshly read lines. Otherwise answer from the evidence."
        if self.discovery.hint() and self.discovery.hint() not in system["content"]:
            instruction += " " + self.discovery.hint()
        return [{**system, "content": system["content"] + "\n" + instruction}, *messages[1:]]

    def validate(self, response, tools):
        """Return a recoverable block reason or raise for unsafe batches."""
        allowed, self.retry_names = self.retry_names, None
        if not response.tool_calls:
            if response.finish_reason not in (None, "stop") or not response.text.strip():
                raise ValueError("Tool recovery returned no complete call or answer.")
            return
        if len(response.tool_calls) != 1 or response.finish_reason not in (None, "stop", "tool_calls"):
            raise ValueError("Expected one complete tool call after recovery. No calls from this response ran.")
        raw = response.tool_calls[0]
        try:
            identifier = raw["id"]
            function = raw["function"]
            name = function["name"]
            args = json.loads(function["arguments"], object_pairs_hook=_unique_object)
            if (raw.get("type", "function") != "function" or not isinstance(identifier, str)
                    or not identifier.strip() or identifier in self.call_ids or name not in tools
                    or (allowed is not None and name not in allowed) or not isinstance(args, dict)):
                raise ValueError
            schema = self.schemas[name]
            properties = schema["properties"]
            if not set(schema.get("required", ())) <= args.keys() <= properties.keys():
                raise ValueError
            for key, value in args.items():
                spec = properties[key]
                expected = spec["type"]
                if type(value) is not {"string": str, "integer": int, "array": list, "boolean": bool}[expected]:
                    raise ValueError
                if "enum" in spec and value not in spec["enum"]:
                    raise ValueError
                if expected == "integer" and not spec.get("minimum", value) <= value <= spec.get("maximum", value):
                    raise ValueError
                if expected == "string" and len(value) > spec.get("maxLength", len(value)):
                    raise ValueError
                if expected == "array" and not all(isinstance(item, str) for item in value):
                    raise ValueError
            key = _effect_key(name, args) if name in _EFFECTS else None
            duplicate = key in self.completed
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("Invalid or reused tool call after recovery. No operation was executed.") from None
        if key in self.failed_checks:
            self.call_ids.add(identifier)
            return ("Command not rerun. Inspect the previous stderr, read the failing lines with "
                    "numbered=true and save a fix before repeating this command.")
        if duplicate:
            raise ValueError(f"Stopped before repeating a completed {name} after recovery.")
