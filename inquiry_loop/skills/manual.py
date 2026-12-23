"""Manual selection shared by the terminal and browser."""

from collections import Counter
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re

from . import discover


HELP = "/skills [NAME] list or preview · /skill NAME pin · /skill clear|off|manual · $NAME TASK use once"
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
RESERVED = {"clear", "off", "manual"}


class ManualSkills:
    def __init__(self, workspace):
        self.workspace = workspace
        self.pins = {}
        self.enabled = True
        self.refresh()

    def refresh(self):
        roots = [Path(p).expanduser() for p in os.getenv("INQUIRY_SKILL_PATH", "").split(os.pathsep) if p]
        registry = discover(self.workspace, extra_roots=roots)
        counts = Counter(skill.name for skill in registry.skills)
        self.entries = {}
        self.diagnostics = registry.diagnostics
        for skill in registry.skills:
            key = skill.name
            if counts[key] > 1 or key in RESERVED or not TOKEN.fullmatch(key):
                suffix = sha256(os.fsencode(skill.path)).hexdigest()[:12]
                key = re.sub(r"[^a-zA-Z0-9_.-]", "-", key).strip("-.") or "skill"
                key = f"{key}@{suffix}"
            self.entries[key] = skill

    def status(self, mode):
        if not self.enabled:
            return "Skills off"
        pin = self.pins.get(mode)
        return f"Pinned skill: {pin[0]}" if pin else "Manual skills · no pin"

    def choices(self, mode):
        return [{"key": key, "description": skill.description, "path": str(skill.path),
                 "warnings": skill.warnings}
                for key, skill in self.entries.items() if mode in skill.metadata.get("modes", [mode])]

    def _lookup(self, key):
        if key not in self.entries:
            raise ValueError(f"Unknown or ambiguous skill {key}. Use /skills for exact names.")
        return self.entries[key]

    def command(self, command, args, mode):
        if len(args) > 1:
            raise ValueError(HELP)
        key = args[0] if args else None
        if command == "/skills":
            if key:
                skill = self._lookup(key)
                return "\n".join([str(skill.path), skill.description, *skill.warnings, skill.load()])
            self.refresh()
            rows = [self.status(mode)]
            for name, skill in self.entries.items():
                modes = ", ".join(skill.metadata.get("modes", ["all modes"]))
                rows.append(f"{name} ({modes}) — {skill.description}\n  {skill.path}")
            rows.extend(f"{item.path}: {item.message}" for item in self.diagnostics)
            return "\n".join(rows)
        if key == "off":
            self.enabled = False
            self.pins.clear()
        elif key == "manual":
            self.enabled = True
        elif key == "clear":
            self.pins.pop(mode, None)
        elif key:
            skill = self._lookup(key)
            self._check(skill, mode)
            self.pins[mode] = key, skill
            return "\n".join([self.status(mode), str(skill.path), *skill.warnings])
        return self.status(mode)

    def _check(self, skill, mode):
        if not self.enabled:
            raise ValueError("Skills are off. Use /skill manual to enable them.")
        if mode not in skill.metadata.get("modes", [mode]):
            raise ValueError(f"{skill.name} is unavailable in {mode} mode.")

    def prepare(self, text, mode, workflow, notify):
        task, guidance, notice = self.select(text, mode)
        if notice:
            notify(notice)
            workflow = partial(workflow, skill_prompt=guidance)
        return task, workflow

    def select(self, text, mode):
        """Keep skill text out of the task, checkpoints and research search query."""
        pin = self.pins.get(mode)
        if not self.enabled or not text.strip():
            return text, "", ""
        first, *rest = text.split(maxsplit=1)
        key = first[1:]
        if first.startswith("$") and (key in self.entries or re.fullmatch(r"[a-z][\w.-]*(?:@[a-f0-9]+)?", key)):
            if not rest:
                raise ValueError("Include a task after the skill mention.")
            skill = self._lookup(key)
            text = rest[0]
            reason = "once"
        elif pin:
            key, skill = pin
            if self.entries.get(key) != skill:
                raise ValueError("Pinned skill changed. Clear or select it again.")
            reason = "pinned"
        else:
            return text, "", ""
        self._check(skill, mode)
        body = skill.load()
        notice = "\n".join([f"Skill ({reason}): {key} · {skill.path}", *skill.warnings])
        guidance = (
            "\n\nUser-selected skill for this request only. Follow it where consistent with "
            "the user's explicit request, built-in rules and workspace instructions. "
            "It grants no tools or permissions.\n" + body
        )
        return text, guidance, notice
