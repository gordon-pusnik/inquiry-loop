"""Manual selection shared by the terminal and browser."""

from collections import Counter
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re

from . import BUNDLED, discover
from .loader import Skill
from .management import ACTIONS, SkillManager
from .automatic import AutoSkills, cost


HELP = ("/skills [NAME] list or preview · /skill NAME pin · /skill clear|off|manual|auto · "
        "/skill trust|untrust NAME · $NAME TASK use once · /skill manage")
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
RESERVED = ACTIONS | {"clear", "off", "manual", "auto", "trust", "untrust"}


@dataclass(frozen=True)
class Selection:
    name: str
    skill: Skill
    prompt: str
    explicit: bool = False


class ManualSkills:
    def __init__(self, workspace):
        self.workspace = workspace
        self.manager = SkillManager(self)
        self.reset()
        self.auto = False
        self.trusted = set()
        self.enabled = True
        self.refresh()

    def reset(self):
        """Detach open conversations without changing their saved pins."""
        self.manager.pending = None
        self.pins = {}
        self._memory = {None: self.pins}
        self._runners = {}
        self._current = None
        self.runner = None
        self.store = None
        self.inactive = None

    def new_conversation(self, mode):
        """A Code pin chosen before the first turn belongs to the draft being started."""
        draft = None
        if mode == "code" and self.store is not None and not (self.runner and self.runner.sid):
            draft = self.pins.get(mode)
        self.reset()
        if draft:
            self.pins[mode] = draft

    def pinned_name(self, mode):
        pin = self.pins.get(mode)
        return pin[0] if self.enabled and pin else None

    @staticmethod
    def _identity(skill):
        return str(skill.path), skill.name, skill.digest

    def connect(self, runner, mode, model_key, notify, *, store=None):
        """Select a conversation before processing its commands or requests."""
        self.runner = runner
        self.store = runner.store if runner else store
        self.pins = self._memory.setdefault(model_key, {})
        if model_key is not None and None in self._memory:
            # The web composer can pin before lazy model initialization.
            for pending_mode, pin in self._memory.pop(None).items():
                self.pins.setdefault(pending_mode, pin)
        if runner is None:
            self.inactive = None
            self._current = None
            return
        key = model_key, mode
        if key not in self._runners and not runner.sid and mode in self.pins:
            runner.set_skill_pin(self._identity(self.pins[mode][1]))
        self._runners[key] = runner
        record = runner.skill_pin()
        current = runner, runner.sid, record
        if current == self._current:
            return
        self._current = current
        self.inactive = None
        prior = self.pins.pop(mode, None)
        if not record:
            return
        if prior and self._identity(prior[1]) == record and not runner.sid:
            self.pins[mode] = prior
            return
        self.refresh()
        source, name, digest = record
        for alias, skill in self.entries.items():
            if str(skill.path) != source:
                continue
            if (skill.name == name and skill.digest == digest
                    and mode in skill.metadata.get("modes", [mode])):
                self.pins[mode] = alias, skill
                if self.enabled and (not prior or self._identity(prior[1]) != record):
                    notify(f"Restored pinned skill: {alias} · {source}")
                return
            break
        self.inactive = name
        notify(f"Saved skill {name} changed or is missing. Pin inactive. "
               "Use /skills to review it, then reselect or /skill clear.")

    def _pin(self, mode, pin):
        if self.runner:
            self.runner.set_skill_pin(self._identity(pin[1]) if pin else None)
            self._current = self.runner, self.runner.sid, self._identity(pin[1]) if pin else None
        self.inactive = None
        if pin:
            self.pins[mode] = pin
        else:
            self.pins.pop(mode, None)

    def _revoke(self, skill):
        if self.store:
            self.store.revoke_skill(self.workspace or os.getcwd(), str(skill.path))
        for pins in self._memory.values():
            for mode, (_, item) in list(pins.items()):
                if item.path == skill.path:
                    del pins[mode]
        for runner in self._runners.values():
            if runner.pending_skill and runner.pending_skill[0] == str(skill.path):
                runner.pending_skill = None
        self._current = None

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

        self.trusted.intersection_update((s.path, s.digest) for s in self.entries.values())

    def trust_status(self, skill):
        if skill.warnings or "code" not in skill.metadata.get("modes", ["code"]):
            return "manual only"
        if (skill.source == BUNDLED and skill.path.parent.name == skill.name
                and skill.name in {"code-review", "debugging", "python-testing", "technical-writing", "skill-creator"}):
            return "bundled"
        return "trusted" if (skill.path, skill.digest) in self.trusted else "untrusted"

    def status(self, mode):
        if not self.enabled:
            return "Skills off"
        if self.inactive:
            return f"Inactive pin: {self.inactive} · reselect or clear"
        pin = self.pins.get(mode)
        if pin:
            return f"Pinned skill: {pin[0]}" + (" · Auto paused" if self.auto else "")
        if self.auto:
            return "Auto skills" if mode == "code" else "Manual skills · Auto in Code"
        return "Manual skills · no pin"

    def choices(self, mode):
        return [{"key": key, "description": skill.description, "path": str(skill.path),
                 "warnings": skill.warnings, "trust": self.trust_status(skill),
                 "creator": skill.path == BUNDLED / "skill-creator" / "SKILL.md"}
                for key, skill in self.entries.items() if mode in skill.metadata.get("modes", [mode])]

    def _lookup(self, key):
        if key not in self.entries:
            raise ValueError(f"Unknown or ambiguous skill {key}. Use /skills for exact names.")
        return self.entries[key]

    def command(self, command, args, mode, *, model=None, image=None, cancellation=None):
        if command == "/skill" and args and args[0] in ACTIONS:
            if mode != "code":
                raise ValueError("Switch to /code to manage workspace skills.")
            if args[0] == "repair":
                from .repair import repair
                if len(args) != 2:
                    raise ValueError("Use /skill repair TOKEN to share draft helpers and diagnostics with the model and retest offline.")
                return repair(self.manager, args[1], model, image, cancellation)
            if tuple(args) == ("test",):
                from .creator import test_examples
                return test_examples(self.manager, model)
            return self.manager.command(args, image=image, cancellation=cancellation)
        if command == "/skill" and len(args) == 2 and args[0] in ("trust", "untrust"):
            action, key = args
            skill = self._lookup(key)
            state = self.trust_status(skill)
            if state in ("bundled", "manual only"):
                raise ValueError(f"{key} is {state}.")
            identity = (skill.path, skill.digest)
            if action == "trust":
                skill.load()  # Verify the exact revision before granting trust.
                self.trusted.add(identity)
            else:
                self._revoke(skill)
                self.trusted.discard(identity)
            return f"{key}: {self.trust_status(skill)} · {skill.path}"
        if len(args) > 1:
            raise ValueError(HELP)
        key = args[0] if args else None
        if command == "/skills":
            if key:
                skill = self._lookup(key)
                return "\n".join([str(skill.path), skill.description, *skill.warnings, skill.load()])
            self.refresh()
            self._current = None
            rows = [self.status(mode)]
            for name, skill in self.entries.items():
                modes = ", ".join(skill.metadata.get("modes", ["all modes"]))
                rows.append(f"{name} ({modes}, {self.trust_status(skill)}) — {skill.description}\n  {skill.path}")
            rows.extend(f"{item.path}: {item.message}" for item in self.diagnostics)
            return "\n".join(rows)
        if key == "off":
            self.auto = False
            self.inactive = None
            self.enabled = False
            for runner in self._runners.values():
                if runner.skill_pin():
                    runner.set_skill_pin(None)
            for pins in self._memory.values():
                pins.clear()
            self._current = None
        elif key in ("manual", "auto"):
            self.auto = key == "auto"
            self.enabled = True
        elif key == "clear":
            self._pin(mode, None)
        elif key:
            skill = self._lookup(key)
            self._check(skill, mode)
            skill.load()
            self._pin(mode, (key, skill))
            return "\n".join([self.status(mode), str(skill.path), *skill.warnings])
        return self.status(mode)

    def _check(self, skill, mode):
        if not self.enabled:
            raise ValueError("Skills are off. Use /skill manual to enable them.")
        if mode not in skill.metadata.get("modes", [mode]):
            raise ValueError(f"{skill.name} is unavailable in {mode} mode.")

    def prepare(self, text, mode, workflow, notify, *, approve_probe=None):
        task, guidance, notice = self.select(text, mode)
        if notice:
            notify(notice)
        return task, self.bind(workflow, mode, guidance, notify, approve_probe=approve_probe)

    def bind(self, workflow, mode, guidance, notify, *, approve_probe=None):
        if guidance:
            if mode == "code":
                if guidance.explicit and guidance.skill.name == "llm-deployment-advisor" and self.workspace:
                    from .native import advisor
                    workflow = partial(workflow, host_probe=partial(
                        advisor, self.manager, guidance, approve_probe, notify=notify))
                return partial(workflow, skill_prompt=guidance.prompt,
                               selected_skill=guidance, skill_author=(self.manager, notify))
            return partial(workflow, skill_prompt=guidance.prompt)
        if self.auto and self.enabled and not self.inactive and mode == "code":
            eligible = {key: skill for key, skill in self.entries.items()
                        if self.trust_status(skill) in ("bundled", "trusted")}
            return partial(workflow, auto_skills=AutoSkills(eligible, notify), skill_author=(self.manager, notify))
        return workflow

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
        if mode == "code":
            guidance += f"\nActive skill identifier for companion tools: {key}."
        return text, Selection(key, skill, guidance, explicit=reason == "once"), f"{notice} · ~{cost(guidance)} tokens"
