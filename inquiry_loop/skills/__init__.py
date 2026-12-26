"""Shared read-only discovery for Inquiry Loop skill sources."""

from dataclasses import dataclass
import os
from pathlib import Path

from inquiry_loop import paths

from .loader import Skill, open_directory, read_skill

BUNDLED = Path(__file__).parent / "bundled"


@dataclass(frozen=True)
class Diagnostic:
    path: Path
    message: str


@dataclass(frozen=True)
class Registry:
    skills: tuple[Skill, ...]
    diagnostics: tuple[Diagnostic, ...]

    def resolve(self, name, *, source=None, path=None):
        matches = [skill for skill in self.skills if skill.name == name]
        if source is not None:
            matches = [skill for skill in matches if skill.source == Path(source).absolute()]
        if path is not None:
            matches = [skill for skill in matches if skill.path == Path(path).absolute()]
        if not matches:
            raise LookupError(f"Unknown skill: {name}")
        if len(matches) > 1:
            paths = ", ".join(str(s.path) for s in matches)
            raise LookupError(f"Ambiguous skill {name}: {paths}")
        return matches[0]


def discover(workspace=None, *, extra_roots=(), home=None):
    """Scan immediate skill folders. A missing default location is normal."""
    if paths.WINDOWS:
        return Registry((), ())
    roots = [BUNDLED,
             (Path.home() if home is None else Path(home)) / ".inquiry-loop/skills"]
    if workspace is not None:
        roots.extend(Path(workspace) / suffix for suffix in
                     (".skills", ".agents/skills", ".claude/skills"))
    extras = [Path(root).absolute() for root in extra_roots]
    skills, diagnostics = [], []
    for root in dict.fromkeys([p.absolute() for p in roots] + extras):
        try:
            fd = open_directory(root)
            try:
                with os.scandir(fd) as entries:
                    names = sorted(e.name for e in entries if not e.name.startswith(".")
                                   and (e.is_symlink() or e.is_dir(follow_symlinks=False)))
            finally:
                os.close(fd)
        except (OSError, ValueError) as exc:
            if root in extras or not isinstance(exc, FileNotFoundError):
                diagnostics.append(Diagnostic(root, str(exc)))
            continue
        for name in names:
            directory = root / name
            try:
                skill, _ = read_skill(directory)
            except (OSError, ValueError) as exc:
                diagnostics.append(Diagnostic(directory, str(exc)))
                continue
            skills.append(skill)
            diagnostics.extend(Diagnostic(skill.path, w) for w in skill.warnings)
    return Registry(tuple(skills), tuple(diagnostics))
