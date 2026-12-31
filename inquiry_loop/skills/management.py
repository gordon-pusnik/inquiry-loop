"""Reviewable workspace skill changes shared by the CLI and browser."""

from dataclasses import dataclass
from difflib import unified_diff
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import unicodedata
from tempfile import TemporaryDirectory

import yaml

from inquiry_loop.workspace_files import database_path, protected, session_file
from .loader import MAX_BYTES, directory_handle, read_skill, _read
from .resources import FILE_LIMIT, _relative
from .validation import Evidence, evidence, validate
from .verification import readiness, sources, verify


MARKER = ".inquiry-loop-managed"
STAMP = "inquiry-loop-v1\n"
LIMIT = 512 * 1024
PACKAGE_FILES = {"README.md", "LICENSE", "CHANGELOG.md", "requirements.txt", "pyproject.toml",
                 "Cargo.toml", "Cargo.lock", "go.mod", "go.sum", "CMakeLists.txt"}
RESOURCE_DIRS = {"references", "assets", "scripts"}
HELP = ("/skill manage | validate TOKEN | repair TOKEN | report TOKEN | native TOKEN|@NAME PATH [ARGS...] | runner | verify TOKEN PATH | fields NAME | build JSON | import FOLDER|@KEY | update NAME FOLDER | export KEY FOLDER | export-draft TOKEN FOLDER | "
        "disable|enable|remove NAME | preview | test | apply TOKEN | discard")
ACTIONS = {"repair", "validate", "report", "native", "verify", "runner", "export-draft", "fields", "build", "manage", "import", "update", "export", "disable", "enable", "remove",
           "preview", "apply", "discard", "test"}


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Use a skill name up to 64 letters, digits, underscores or hyphens.")
    if os.name == "nt":
        from inquiry_loop.windows_workspace import check_name
        check_name(value)
    return value


def _saved_examples(folder):
    marker = _read(folder, MARKER, LIMIT)
    if marker == STAMP:
        return ()
    if not marker.startswith(STAMP):
        raise ValueError("Invalid workspace skill marker.")
    values = json.loads(marker[len(STAMP):])
    if not isinstance(values, list) or len(values) not in (1, 2) or not all(
            isinstance(value, str) and value.strip() for value in values):
        raise ValueError("Invalid saved skill examples.")
    return tuple(values)


def _marker(examples):
    data = (STAMP + (json.dumps(examples, ensure_ascii=False) if examples else "")).encode()
    if len(data) > LIMIT:
        raise ValueError("Skill examples exceed the workspace metadata limit.")
    return data


def _builder_revision(skill, examples):
    return skill.digest + sha256(_marker(examples)).hexdigest() if examples else skill.digest


def _managed(folder):
    try:
        _saved_examples(folder)
        return True
    except (OSError, ValueError, RecursionError):
        return False


def _snapshot(folder, db=None, *, managed=False):
    """Bound the entire copy, including folder depth. Never follow source links."""
    files = {}
    remaining = LIMIT
    entries = 0

    def visit(directory):
        nonlocal remaining, entries
        with directory_handle(directory) as fd:
            with os.scandir(fd) as children:
                for item in children:
                    target = directory / item.name
                    relative = target.relative_to(folder)
                    if managed and relative.as_posix() == MARKER:
                        continue
                    # Finder creates these when a user opens a skill directory.
                    if item.name == ".DS_Store" and item.is_file(follow_symlinks=False):
                        continue
                    entries += 1
                    if entries > 128 or len(relative.parts) > 10:
                        raise ValueError("Skill has too many entries or nested folders.")
                    _relative(relative.as_posix())
                    if db and session_file(Path(str(target).casefold()), Path(str(db).casefold())):
                        raise ValueError("Session storage cannot be copied.")
                    if item.is_dir(follow_symlinks=False):
                        visit(target)
                        continue
                    if not item.is_file(follow_symlinks=False):
                        raise ValueError("Only regular skill files without links are supported.")
                    maximum = MAX_BYTES if relative.as_posix() == "SKILL.md" else FILE_LIMIT
                    data = _read(directory, item.name, maximum, raw=True)
                    remaining -= len(data)
                    if remaining < 0:
                        raise ValueError("Skill exceeds the 512 KiB package limit.")
                    files[relative.as_posix()] = data

    visit(folder)
    return files


def _create(target, data):
    if os.name == "nt":
        from inquiry_loop.windows_workspace import pin, regular
        with pin(target.parent, mkdir=True), regular(target, writable=True, new=True) as stream:
            stream.write(data)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def _write(folder, files):
    for path, data in files.items():
        target = folder / _relative(path)
        _create(target, data)


def _check_portable_paths(paths):
    # Check directories as well as files before writing on a case-insensitive volume.
    seen = {}
    for path in paths:
        for part in path.parts:
            stem = part.split(".", 1)[0].rstrip().casefold()
            if (part.endswith((" ", ".")) or any(c in '<>:"|?*' for c in part)
                    or re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[1-9¹²³]", stem)):
                raise ValueError(f"Nonportable skill path: {path}")
        key = unicodedata.normalize("NFC", path.as_posix()).casefold()
        if key in seen:
            raise ValueError(f"Conflicting skill paths: {seen[key]} and {path}")
        seen[key] = path


def companion_files(files):
    """Normalize structured files, legacy path-newline-content and split pairs."""
    if files is None:
        return {}
    if not isinstance(files, list):
        raise ValueError("Provide a list of companion files with path and content.")
    result = {}
    items = iter(files)
    for item in items:
        if isinstance(item, dict) and set(item) == {"path", "content"}:
            path, content = item["path"], item["content"]
        elif isinstance(item, str):
            path, separator, content = item.partition("\n")
            if not separator:
                content = next(items, None)
        else:
            raise ValueError("Each companion needs a path and content.")
        relative = _relative(path)
        path = relative.as_posix()
        if path in result:
            raise ValueError(f"Duplicate companion path: {path}")
        if path not in PACKAGE_FILES and not (
                2 <= len(relative.parts) <= 10 and relative.parts[0] in RESOURCE_DIRS | {"tests"}):
            raise ValueError(f"Unsupported companion path: {path}")
        if not isinstance(content, str) or not content or "\0" in content:
            raise ValueError(f"Provide nonempty UTF-8 text for {path}.")
        result[path] = content.encode()
        if len(result[path]) > FILE_LIMIT:
            raise ValueError(f"{path} exceeds the skill file size limit.")
    return result


def _validate(files, *, links=True):
    if "SKILL.md" not in files:
        raise ValueError("The folder must contain SKILL.md.")
    entries = {parent.as_posix() for path in files for parent in _relative(path).parents if parent.parts}
    if len(entries) + len(files) > 128 or sum(map(len, files.values())) > LIMIT:
        raise ValueError("Skill package exceeds the file count or size limit.")
    _check_portable_paths(map(_relative, [*entries, *files]))
    for path, data in files.items():
        if len(data) > (MAX_BYTES if path == "SKILL.md" else FILE_LIMIT):
            raise ValueError(f"{path} exceeds the skill file size limit.")
        if b"\0" in data:
            raise ValueError(f"{path} must be UTF-8 text.")
        data.decode("utf-8")
    with TemporaryDirectory() as scratch:
        root = Path(scratch).resolve()
        _write(root, files)
        skill, body = read_skill(root)
        _check_portable_paths([Path(_name(skill.name))])
        for link in re.findall(r"\]\(([^)\n]+)\)", body):
            path = link.split("#", 1)[0].removeprefix("./")
            if links and path and not re.match(r"^[a-zA-Z]+:", path) and path not in files:
                raise ValueError(f"Missing linked resource: {path}")
        return skill


def _diff(before, after):
    lines = []
    for path in sorted(before.keys() | after.keys()):
        if before.get(path) == after.get(path):
            continue
        status = "Added" if path not in before else "Deleted" if path not in after else "Modified"
        lines.append(f"{status} {path}")
        lines.extend(unified_diff(before.get(path, b"").decode().splitlines(),
                                  after.get(path, b"").decode().splitlines(),
                                  "old/" + path, "new/" + path, lineterm=""))
        if before.get(path, b"").splitlines() == after.get(path, b"").splitlines():
            lines.append(f"{path} · {len(before.get(path, b''))} → {len(after.get(path, b''))} bytes")
    return "\n".join(lines)


@dataclass
class Proposal:
    action: str
    name: str
    target: Path
    before: dict
    after: dict
    token: str
    preview: str
    examples: tuple = ()
    source_draft: "Proposal | None" = None
    validation: Evidence | None = None
    prior_examples: tuple = ()

    @property
    def proposed_definition(self):
        return self.after["SKILL.md"].decode() if self.examples else ""


class SkillManager:
    def __init__(self, registry):
        self.registry = registry
        self.workspace = Path(registry.workspace).absolute() if registry.workspace else None
        self.root = self.workspace / ".skills" if self.workspace else None
        self.pending = None

    def validation_state(self):
        if self.pending and self.pending.validation:
            report = evidence(self.pending)
            return {"summary": report.summary(), "report": report.shareable()}

    def state(self):
        if self.pending:
            return {"token": self.pending.token, "preview": self.pending.preview,
                    "examples": bool(self.pending.examples),
                    "proposed_definition": self.pending.proposed_definition,
                    "can_validate": self.pending.action in ("create", "update", "import"),
                    "sources": sources(self.pending.after) if self.pending.action in ("create", "update", "import") else [],
                    "can_export_draft": bool(self.pending.examples) and self.pending.action in ("create", "update")}

    @property
    def database(self):
        return database_path(self.registry.store.path) if self.registry.store else None

    def inventory(self):
        if not self.root:
            return []
        try:
            with directory_handle(self.root) as fd:
                entries = sorted(os.listdir(fd))
        except (OSError, ValueError):
            return []
        result = []
        for entry in entries:
            name = entry.removeprefix(".disabled-")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
                continue
            if _managed(self.root / entry):
                result.append({"name": name, "disabled": entry != name})
        return result

    def _folder(self, value):
        path = Path(value)
        if path.is_absolute():
            path = path.relative_to(self.workspace)
        if os.name == "nt":
            from inquiry_loop.windows_workspace import relative_path
            path = relative_path(self.workspace, path)
        if ".." in path.parts or protected(path.parts) or not path.parts:
            raise ValueError("Use a skill folder within the workspace.")
        target = self.workspace / path
        if self.database and session_file(target, self.database):
            raise ValueError("Session storage is private.")
        return target

    def _source(self, value):
        if value.startswith("@"):
            skill = self.registry._lookup(value[1:])
            skill.load()
            folder = skill.path.parent
        else:
            folder = self._folder(value)
        return _snapshot(folder, self.database, managed=_managed(folder))

    def _existing(self, name):
        normal = self.root / _name(name)
        disabled = self.root / (".disabled-" + name)
        if os.path.lexists(disabled) and os.path.lexists(normal):
            raise ValueError("Conflicting enabled and disabled skill folders.")
        target = disabled if os.path.lexists(disabled) else normal
        if not _managed(target):
            raise ValueError("Only managed workspace copies can be changed.")
        return target, _snapshot(target, self.database, managed=True)

    def _propose(self, action, name, target, before, after, examples=()):
        if action in ("import", "create", "export") and os.path.lexists(target):
            raise ValueError("Destination already exists. Use update for a managed copy.")
        if action in ("import", "create") and os.path.lexists(self.root / (".disabled-" + name)):
            raise ValueError("A disabled copy exists. Enable or update it first.")
        if os.path.lexists(target.parent):
            with directory_handle(target.parent):
                pass
        token = secrets.token_hex(6)
        lines = [f"{action.capitalize()} {name} → {target}"]
        if action in ("create", "update", "import", "export"):
            skill = _validate(after)
            if skill.name != name:
                raise ValueError("An update must keep the original skill name.")
            lines.extend(skill.warnings)
        if action in ("enable", "disable"):
            lines.append(f"Move to {self.root / (name if action == 'enable' else '.disabled-' + name)}")
        elif action == "remove":
            lines.append("Move this managed copy to a hidden archive in .skills.")
        if action in ("create", "update", "import"):
            lines.append(f"/skill validate {token} for offline checks · /skill report {token} for redacted JSON")
        if action in ("create", "update", "import") and sources(after):
            lines.append(f"/skill verify {token} PATH to check a script or test in offline Docker")
        if examples:
            _marker(examples)
            lines.append(f"Should activate: {examples[0]}")
            if len(examples) > 1:
                lines.append(f"Should skip: {examples[1]}")
            lines.append("/skill test to check the supplied examples")
            lines.append(f"/skill export-draft {token} FOLDER to preview a copy without installing")
        lines.extend([_diff(before, after), f"/skill apply {token}   or   /skill discard"])
        self.pending = Proposal(action, name, target, before, after, token, "\n".join(lines), examples)
        if action == "update":
            self.pending.prior_examples = _saved_examples(target)
        return self.pending.preview

    def command(self, args, *, image=None, cancellation=None):
        action, *params = args
        if not self.workspace:
            raise ValueError("Configure a workspace for skill management.")
        if action == "runner" and not params:
            return readiness(image)
        if action in ("validate", "report"):
            draft = self.pending
            if not draft or draft.action not in ("create", "update", "import") or params != [draft.token]:
                raise ValueError(f"Use /skill {action} TOKEN with a current draft or import preview.")
            if action == "report":
                return json.dumps(evidence(draft).shareable(), indent=2)
            return validate(draft, image, cancellation.check if cancellation else lambda: None)
        if action == "verify":
            draft = self.pending
            if (len(params) != 2 or not draft or draft.action not in ("create", "update", "import")
                    or params[0] != draft.token):
                raise ValueError("Use /skill verify TOKEN PATH with the current draft or import preview.")
            return verify(draft.after, params[1], image, cancellation.check if cancellation else lambda: None,
                          report=evidence(draft))
        if action == "fields" and len(params) == 1:
            return json.dumps(self.builder_fields(params[0]), ensure_ascii=False)
        if action == "build" and len(params) == 1:
            return self.build(json.loads(params[0]))
        if action == "manage" and not params:
            rows = [item["name"] + (" (disabled)" if item["disabled"] else "") for item in self.inventory()]
            return "\n".join([HELP, *rows])
        if action == "export-draft":
            draft = self.pending
            if (len(params) != 2 or not draft or not draft.examples or params[0] != draft.token
                    or draft.action not in ("create", "update")):
                raise ValueError("Review a current creation or revision draft before exporting.")
            target = self._folder(params[1])
            if target.relative_to(self.workspace).parts[0].casefold() in {".skills", ".agents", ".claude", ".codex"}:
                raise ValueError("Export outside workspace skill directories.")
            with directory_handle(target.parent):
                pass
            preview = self._propose("export", draft.name, target, {}, draft.after)
            self.pending.source_draft = draft
            return preview
        if action == "discard" and not params:
            if self.pending and self.pending.source_draft:
                self.pending = self.pending.source_draft
                return "Export cancelled. Original draft retained."
            self.pending = None
            return "Pending skill change discarded."
        if action == "preview" and not params:
            if not self.pending:
                return "No pending skill change."
            if self.pending.proposed_definition:
                return ("Proposed SKILL.md (unsaved)\n" + self.pending.proposed_definition +
                        "\nChange details (- removed, + added)\n" + self.pending.preview)
            return self.pending.preview
        if action == "apply" and len(params) == 1:
            return self.apply(params[0])
        self.pending = None
        if action == "import" and len(params) == 1:
            files = self._source(params[0])
            name = _validate(files).name
            return self._propose(action, name, self.root / name, {}, files)
        if action == "export" and len(params) == 2:
            files = self._source("@" + params[0])
            target = self._folder(params[1])
            with directory_handle(target.parent):
                pass
            return self._propose(action, _validate(files).name, target, {}, files)
        if ((action in ("remove", "disable", "enable") and len(params) == 1)
                or (action == "update" and len(params) == 2)):
            name = params[0]
            target, before = self._existing(name)
            if action in ("enable", "disable") and (target.name == name) == (action == "enable"):
                raise ValueError("Skill is already in that state.")
            after = self._source(params[1]) if action == "update" else {} if action == "remove" else before
            return self._propose(action, name, target, before, after)
        raise ValueError(HELP)

    def apply(self, token):
        proposal = self.pending
        if not proposal or token != proposal.token:
            raise ValueError("No matching preview. Review the current change before applying it.")
        action, name, target = proposal.action, proposal.name, proposal.target
        if action != "export" and not os.path.lexists(self.root):
            with directory_handle(self.workspace):
                self.root.mkdir(mode=0o700)
        with directory_handle(target.parent, rename_parent=True) as fd:
            def move(source, destination):
                if os.name == "nt":
                    os.rename(fd / source, fd / destination)
                else:
                    os.rename(source, destination, src_dir_fd=fd, dst_dir_fd=fd)

            if proposal.before:
                current, files = self._existing(name)
                if (current != target or files != proposal.before or
                        (action == "update" and _saved_examples(target) != proposal.prior_examples)):
                    raise ValueError("Skill changed since preview. Prepare a new preview.")
            elif os.path.lexists(target) or (action != "export" and os.path.lexists(self.root / (".disabled-" + name))):
                raise ValueError("Destination already exists. Nothing was replaced.")

            if action in ("enable", "disable", "remove"):
                new_name = {"enable": name, "disable": ".disabled-" + name,
                            "remove": f".removed-{name}-{token}"}[action]
                if os.path.lexists(self.root / new_name):
                    raise ValueError("Destination already exists.")
                move(target.name, new_name)
            else:
                # Stage on the same filesystem. Keep the old folder until the replacement is ready.
                with TemporaryDirectory(dir=target.parent, prefix=".stage-") as scratch:
                    staged = Path(scratch) / "new"
                    staged.mkdir()
                    _write(staged, proposal.after)
                    if action != "export":
                        _create(staged / MARKER, _marker(proposal.examples or proposal.prior_examples))
                    read_skill(staged)
                    backup = f".backup-{token}"
                    if action == "update":
                        if os.path.lexists(target.parent / backup):
                            raise ValueError("Backup destination already exists.")
                        move(target.name, backup)
                    try:
                        move(staged, target.name)
                    except BaseException:
                        if action == "update":
                            move(backup, target.name)
                        raise
                    if action == "update":
                        move(backup, Path(scratch) / "old")
        self.pending = proposal.source_draft
        if self.pending:
            return f"Exported {target}. Original draft retained."
        if action in ("update", "disable", "remove"):
            for skill in list(self.registry.entries.values()):
                if skill.path.parent == target:
                    self.registry._revoke(skill)
                    self.registry.trusted.discard((skill.path, skill.digest))
        self.registry.refresh()
        self.registry._current = None
        if action in ("create", "update", "import"):
            return f"Saved {target / 'SKILL.md'}. Registry refreshed."
        return f"Applied {action} for {name}. Registry refreshed."

    def builder_fields(self, name):
        target, _ = self._existing(name)
        if target.name != name:
            raise ValueError("Enable this skill before editing it.")
        skill, body = read_skill(target)
        if skill.name != name or "code" not in skill.metadata.get("modes", ["code"]):
            raise ValueError("Choose a managed Code skill with a matching folder name.")
        examples = _saved_examples(target)
        return dict(name=name, description=skill.description, instructions=body,
                    activate=examples[0] if examples else "", skip=examples[1] if len(examples) > 1 else "",
                    revision=_builder_revision(skill, examples))

    def build(self, fields):
        """Preview structured input using the same checks as draft_skill."""
        if self.pending:
            raise ValueError("Apply or discard the pending skill change first.")
        keys = ("name", "description", "instructions", "activate")
        if not isinstance(fields, dict) or not all(
                isinstance(fields.get(k), str) and fields[k].strip() for k in keys):
            raise ValueError("Provide a name, description, instructions and a matching example.")
        name, description, instructions, activate = (fields[k].strip() for k in keys)
        skip = fields.get("skip", "")
        if not isinstance(skip, str):
            raise ValueError("The optional skip example must be text.")
        skip = skip.strip()
        target = self.root / _name(name)
        before = {}
        metadata = {"name": name, "modes": ["code"]}
        if not isinstance(fields.get("revision", ""), str):
            raise ValueError("Invalid skill revision.")
        if fields.get("revision"):
            target, before = self._existing(name)
            skill = _validate(before)
            if (target.name != name or skill.name != name or
                    _builder_revision(skill, _saved_examples(target)) != fields["revision"]):
                raise ValueError("The skill changed. Reopen Skill Builder to reload it.")
            metadata = skill.metadata
        elif os.path.lexists(target):
            raise ValueError("That name already exists. Choose Edit existing or another name.")
        metadata["description"] = description
        header = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
        definition = f"---\n{header}---\n{instructions}\n"
        examples = (activate, skip) if skip else (activate,)
        return self._draft(definition, examples, fields.get("files"), (target, before))

    def draft(self, *, definition, activate, skip="", files=None):
        """Model-facing operation. It cannot commit or select the destination path."""
        if not isinstance(skip, str):
            raise ValueError("The optional skip example must be text.")
        examples = (activate, skip.strip()) if skip.strip() else (activate,)
        return self._draft(definition, examples, files)

    def _draft(self, definition, examples, files, destination=None):
        self.pending = None
        if not self.workspace:
            raise ValueError("Configure a workspace first.")
        if not all(isinstance(item, str) and item.strip() for item in (definition, *examples)):
            raise ValueError("Provide SKILL.md and a matching activation example.")
        if len(examples) == 2 and examples[0].strip().casefold() == examples[1].strip().casefold():
            raise ValueError("Use different matching and nonmatching examples.")
        additions = {"SKILL.md": definition.encode()}
        for path, data in companion_files(files).items():
            if path.split("/")[0] in RESOURCE_DIRS and path not in definition:
                raise ValueError(f"Reference {path} in SKILL.md or omit it.")
            additions[path] = data
        skill = _validate(additions, links=False)
        name = skill.name
        if len(skill.description) > 512 or "code" not in skill.metadata.get("modes", ["code"]):
            raise ValueError("Use a concise description (512 characters or less) and allow Code mode.")
        target = self.root / name
        action, before = "create", {}
        if destination:
            target, before = destination
            action = "update" if before else "create"
        elif os.path.lexists(target):
            target, before = self._existing(name)
            action = "update"
        return self._propose(action, name, target, before, {**before, **additions}, examples)
