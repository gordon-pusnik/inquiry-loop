"""Read a bounded skill definition without following links or running helpers."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat

import yaml


MAX_BYTES = 128 * 1024
MAX_HEADER = 16 * 1024


def open_directory(path):
    """Caller owns the returned descriptor. Check every path component."""
    path = Path(path).absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            if part == "..":
                raise ValueError("Parent traversal is not allowed")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def directory_handle(path, *, rename_parent=False):
    if os.name == "nt":
        from inquiry_loop.windows_workspace import pin
        with pin(path, rename_parent=rename_parent) as folder:
            yield folder
        return
    fd = open_directory(path)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def read_stream(directory, name):
    if os.name == "nt":
        from inquiry_loop.windows_workspace import regular
        with regular(Path(directory).absolute() / name) as stream:
            yield stream
        return
    with directory_handle(directory) as fd:
        file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(file_fd, "rb") as stream:
        yield stream


def _read(directory, name, limit, *, raw=False):
    with read_stream(directory, name) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"{name} must be a regular file without links")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{name} exceeds {limit} bytes")
    return data if raw else data.decode("utf-8-sig")


class _Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases are unsupported")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep)
        if len(values) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return values


def _mapping(text):
    try:
        values = yaml.load(text, Loader=_Loader)
    except (yaml.YAMLError, RecursionError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid YAML: {str(exc)[:160]}") from exc
    if not isinstance(values, dict) or not all(isinstance(k, str) for k in values):
        raise ValueError("Expected a YAML mapping with string keys")
    return values


@dataclass(frozen=True)
class Skill:
    path: Path
    name: str
    description: str
    metadata: dict
    warnings: tuple[str, ...]
    digest: str

    @property
    def source(self):
        return self.path.parent.parent

    def load(self):
        """Return instructions only for the exact definition discovered."""
        current, body = read_skill(self.path.parent)
        if current.digest != self.digest:
            raise ValueError("Skill changed since discovery, refresh the registry")
        return body


def read_skill(directory):
    text = _read(directory, "SKILL.md", MAX_BYTES)
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("Missing YAML frontmatter")
    for end in range(1, len(lines)):
        if lines[end].rstrip() == "---":
            break
    else:
        raise ValueError("Unclosed YAML frontmatter")
    header = "".join(lines[1:end])
    if len(header.encode()) > MAX_HEADER:
        raise ValueError("Frontmatter exceeds 16 KiB")
    body = "".join(lines[end + 1:]).strip()
    if not body:
        raise ValueError("Missing instructions")
    metadata = _mapping(header)
    for key in ("name", "description"):
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or invalid {key}")
    name = metadata["name"].strip()
    if not name.isprintable() or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("Invalid skill name")
    modes = metadata.get("modes", ["chat", "code", "research"])
    if not isinstance(modes, list) or not modes or any(
        mode not in ("chat", "code", "research") for mode in modes
    ):
        raise ValueError("Expected modes to list chat, code or research")

    known = {"name", "description", "modes", "license", "metadata"}
    warnings = [f"Unsupported field: {key}" for key in sorted(metadata.keys() - known)]
    try:
        sidecar = _read(directory / "agents", "openai.yaml", MAX_HEADER)
    except FileNotFoundError:
        sidecar = ""
    if sidecar:
        config = _mapping(sidecar)
        warnings.extend(f"Unsupported agents/openai.yaml field: {key}"
                        for key in sorted(config.keys() - {"interface"}))
    digest = sha256(text.encode()).hexdigest() + sha256(sidecar.encode()).hexdigest()
    return Skill(directory / "SKILL.md", name, metadata["description"].strip(),
                 metadata, tuple(warnings), digest), body
