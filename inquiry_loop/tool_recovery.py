"""Code-mode recovery state for one request. Never retain a discarded call."""
from pathlib import Path
from uuid import uuid4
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
_EFFECTS = {"write_file", "edit_lines", "delete_file", "remove_dir", "move_file", "run_shell", "run_workspace", "run_skill_script"}


def _effect_key(name, args):
    """Compare actual operations independently of call IDs and JSON formatting."""
    if name == "move_file":
        return name, os.path.normpath(args["src"]), os.path.normpath(args["dst"])
    if name in ("delete_file", "remove_dir"):
        return name, os.path.normpath(args["path"])
    if name == "run_shell":
        return name, tuple(shlex.split(args["command"]))
    if name == "run_skill_script":
        return name, args["name"], os.path.normpath(args["path"]), tuple(args.get("args", ()))
    if name == "run_workspace":
        return name, args["program"], tuple(args.get("args", ())), os.path.normpath(args.get("cwd", "."))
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
        self.skill_authoring = False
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
        # The runner confirmed removal. Dispatch blocks all subsequent commands.
        if (name == "run_workspace" and isinstance(result, dict) and result.get("server_stopped") is True
                and result.get("timed_out") and not result.get("output_limit_exceeded") and "error" not in result):
            return
        if (not isinstance(result, dict) or "error" in result or result.get("timed_out")
                or result.get("output_limit_exceeded")
                or (name == "run_shell" and result.get("exit_code") != 0)
                or (name in ("run_workspace", "run_skill_script")
                    and (type(result.get("exit_code")) is not int or result["exit_code"] < 0))
                or (name == "move_file" and result.get("moved") is not True)
                or (name in ("delete_file", "remove_dir") and result.get("deleted") is not True)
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
            if name in ("write_file", "edit_lines", "delete_file", "remove_dir", "move_file"):
                self.failed_checks.clear()
                for field in (("src", "dst") if name == "move_file" else ("path",)):
                    self.discovery.saved(args[field])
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
        if self.skill_authoring:
            instruction = (
                "The previous response failed. No part of it ran. Use one short valid tool call. "
                "For a changed companion call stage_skill_file once per file. Omit unchanged files. "
                "Otherwise call draft_skill with concise complete SKILL.md and examples, omitting files. "
                "Correct the last validation error. If a preview already succeeded, summarize it briefly."
            )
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
                if expected == "array" and name != "draft_skill" and not all(isinstance(item, str) for item in value):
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


def rust_warning_request(request):
    return (isinstance(request, str) and re.search(r"\bwarnings?\b", request, re.I)
            and re.search(r"\b(fix|resolve|remove|correct|eliminate)\b", request, re.I))


class RustWarningChecks:
    """Keep compiler evidence separate from later commands such as running a binary."""

    def __init__(self, request):
        self.enabled = bool(rust_warning_request(request))
        self.pending = {}
        self.checked = set()

    def observe(self, args, result):
        if not self.enabled or args.get("program") != "rustc":
            return
        argv = args.get("args")
        cwd = args.get("cwd", ".")
        if not isinstance(argv, list) or not isinstance(cwd, str) or not all(isinstance(a, str) for a in argv):
            return
        sources = [a for a in argv if a.endswith(".rs") and not a.startswith("-")]
        if len(sources) != 1:
            return
        path = os.path.normpath(os.path.join(cwd, sources[0]))
        self.checked.add(path)
        raw = result.get("stderr")
        stderr = re.sub(r"\x1b\[[0-9;]*m", "", raw).strip() if isinstance(raw, str) else ""
        if (result.get("exit_code") != 0 or result.get("error") or result.get("timed_out")
                or result.get("output_limit_exceeded") or not isinstance(raw, str)):
            issue = "Compilation failed or diagnostics were incomplete."
        elif any(a.startswith(("-A", "--allow", "--cap-lints", "--print", "--version", "--help"))
                 for a in argv):
            issue = "Recompile without suppressing lints or using informational flags."
        elif stderr:
            issue = "rustc still reported diagnostics despite exit 0."
        else:
            self.pending.pop(path, None)
            return
        self.pending[path] = issue + ("\n" + stderr[:1200] if stderr else "")

    def saved(self, path):
        path = os.path.normpath(path)
        if path in self.checked:
            self.pending[path] = "Source changed after compilation. Recompile this version."

    def report(self):
        return "\n".join(f"`{path}` — {issue}" for path, issue in self.pending.items())


class UnchangedWriteRecovery:
    """Per-request guard after a byte-identical full-file replacement."""

    def __init__(self, path, tools, original=None):
        self.path = path
        self.original = original
        self.diagnostics = ""
        self.block_reason = ""
        self.inspect = {"read_file", "search_file", "list_dir", "run_workspace"} & tools.keys()
        self.edit = "edit_lines" if "edit_lines" in tools else "write_file"
        self.inspected = not self.inspect
        self.last_check = ""

    def rust_diagnostic(self, request, root):
        """One compile-only check for an explicit standalone Rust warning repair."""
        if ("run_workspace" not in self.inspect or not self.path.endswith(".rs")
                or not rust_warning_request(request)
                or re.search(r"\b(no|not|never|without|avoid|skip|only|cargo)\b|n['’]t", request, re.I)):
            return None
        source = Path(self.path)
        if source.is_absolute() or ".." in source.parts:
            return None
        # Do not treat a crate module as a standalone program or run build scripts.
        if any((Path(root) / parent / "Cargo.toml").exists() for parent in source.parents):
            return None
        args = ["--emit=metadata", "--out-dir", "/tmp", "./" + source.as_posix()]
        return {"id": "diagnostic_" + uuid4().hex, "name": "run_workspace",
                "arguments": json.dumps({"program": "rustc", "args": args})}

    def hint(self):
        target = json.dumps(self.path)
        text = f"Initial write_file proposed identical content for {target}. "
        if self.block_reason:
            text += self.block_reason + " "
        if self.last_check:
            text += self.last_check + " Inspect stderr even on exit 0. Fix the reported lines and recheck. "
        elif "run_workspace" in self.inspect:
            text += ("For compiler warnings, get diagnostics with run_workspace before editing. "
                     "Inspect stderr even on exit 0. Recompile after the fix. ")
            if self.path.endswith(".rs"):
                text += ('For standalone Rust use program rustc with args ' +
                         json.dumps(["--emit=metadata", self.path]) + ". Use cargo check for Cargo projects. ")
        if not self.inspected:
            return text + "Inspect first. Only these tools may run now: " + ", ".join(sorted(self.inspect)) + "."
        if self.edit == "edit_lines":
            text += "Read the affected lines with read_file(numbered=true), then use edit_lines or write_file with a unique old_text and a different replacement."
        else:
            text += "Inspect the source and replace only a unique old_text excerpt."
        return text

    def allowed(self):
        return self.inspect | ({self.edit, "write_file"} if self.inspected else set())

    def permits(self, name, args):
        self.block_reason = ""
        if name not in self.allowed():
            self.block_reason = "Inspect before editing."
        elif name == "write_file":
            if not isinstance(args, dict) or args.get("path") != self.path:
                self.block_reason = "Use the original target path."
            elif args.get("old_text") is None:
                content = args.get("content")
                if not isinstance(content, str) or not content.strip() or not self.original:
                    self.block_reason = "Use a targeted edit."
                elif content.strip() == self.original.strip():
                    self.block_reason = "The new proposal is still unchanged. Change the affected expression."
        return not self.block_reason

    def observe(self, name, args, result):
        if name == "run_workspace" and type(result.get("exit_code")) is int:
            self.last_check = f"Last workspace check: {args.get('program')} exited {result['exit_code']}."
            if args.get("program") == "rustc":
                stderr = result.get("stderr")
                self.diagnostics = (stderr.strip()[:1200] if isinstance(stderr, str) else "")
            self.inspected = True
        elif name == "read_file" and os.path.normpath(args.get("path", "")) == os.path.normpath(self.path):
            self.inspected = True

    def summary(self, saved, *, invalid_call=False):
        reason = ("The engine rejected the next tool call. Nothing from that response ran."
                  if invalid_call else "Stopped after repeated tool errors.")
        parts = [reason, "No fix was verified."]
        if saved:
            parts.append("Earlier saves: " + ", ".join(f"`{name}`" for name in saved) + ".")
        parts.append(self.hint())
        if self.diagnostics:
            parts.append("\nrustc stderr (excerpt)\n" + self.diagnostics)
        if not self.inspected and self.edit == "edit_lines":
            parts.append("After inspection, use edit_lines on the affected lines.")
        return " ".join(parts)


def restricted_model(model, names):
    """Limit only this turn's advertised tools, including flat Responses schemas."""
    import copy

    if getattr(model, "stable_edit_schemas", False) is True:
        return model  # The dispatch guard still enforces the same permissions.
    for attr in ("tool_schemas", "tools"):
        schemas = getattr(model, attr, None)
        if isinstance(schemas, (list, tuple)):
            limited = copy.copy(model)
            setattr(limited, attr, [s for s in schemas if s.get("function", s).get("name") in names])
            return limited
    return model
