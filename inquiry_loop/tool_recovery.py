"""Code-mode recovery state for one request. Never retain a discarded call."""
import hashlib
import json
import os
import shlex


_INSTRUCTION = (
    "The previous tool request was cut off. Its entire batch was discarded. "
    "Use the existing observations and do not repeat completed writes, deletions or commands. "
    "Request one smaller operation with complete arguments, such as a narrower read_file "
    "range or a unique old_text replacement with write_file. Otherwise answer from the evidence."
)
_LONG_RESPONSE_INSTRUCTION = (
    "The previous Code response reached the output limit and was discarded. "
    "Do not repeat completed writes, deletions or commands. If work remains, request one "
    "small tool operation now, such as compiling the edited file or fixing one warning. "
    "Otherwise give a brief final status using only completed observations. "
    "Do not reproduce the discarded response."
)
_EFFECTS = {"write_file", "delete_file", "run_shell", "run_workspace"}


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

    return name, os.path.normpath(args["path"]), digest(args.get("old_text")), digest(args["content"])


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate argument name.")
    return result


class ToolRecovery:
    def __init__(self, schemas):
        self.schemas = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
        self.active = False
        self.uncertain = None
        self.completed = set()
        self.call_ids = set()

    def observe(self, call, args, result):
        if isinstance(call["id"], str):
            self.call_ids.add(call["id"])
        name = call["name"]
        if name not in _EFFECTS:
            return
        if (not isinstance(result, dict) or "error" in result or result.get("timed_out")
                or result.get("output_limit_exceeded")
                or (name in {"run_shell", "run_workspace"} and result.get("exit_code") != 0)
                or (name == "delete_file" and result.get("deleted") is not True)
                or (name == "write_file" and type(result.get("bytes_written")) is not int)):
            self.uncertain = name
            return
        try:
            self.completed.add(_effect_key(name, args))
        except (AttributeError, KeyError, TypeError, ValueError):
            self.uncertain = name

    def check_outcome(self):
        if self.uncertain:
            raise ValueError(f"Stopped because the outcome of an earlier {self.uncertain} is uncertain. "
                             "Check its effects before retrying.")

    def guard_context_retry(self):
        self.check_outcome()
        if self.completed:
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
                "Prefer a short targeted write_file edit with old_text. Otherwise answer from the evidence."
            )
        return [{**system, "content": system["content"] + "\n" + instruction}, *messages[1:]]

    def validate(self, response, tools):
        """Preflight before any call is traced, checkpointed or dispatched."""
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
                    or not isinstance(args, dict)):
                raise ValueError
            schema = self.schemas[name]
            properties = schema["properties"]
            if not set(schema.get("required", ())) <= args.keys() <= properties.keys():
                raise ValueError
            for key, value in args.items():
                spec = properties[key]
                expected = spec["type"]
                if type(value) is not {"string": str, "integer": int, "array": list}[expected]:
                    raise ValueError
                if expected == "integer" and not spec.get("minimum", value) <= value <= spec.get("maximum", value):
                    raise ValueError
                if expected == "string" and len(value) > spec.get("maxLength", len(value)):
                    raise ValueError
                if expected == "array" and not all(isinstance(item, str) for item in value):
                    raise ValueError
            duplicate = name in _EFFECTS and _effect_key(name, args) in self.completed
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("Invalid or reused tool call after recovery. No operation was executed.") from None
        if duplicate:
            raise ValueError(f"Stopped before repeating a completed {name} after recovery.")
