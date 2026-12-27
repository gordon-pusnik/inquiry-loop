"""Load the current workspace's root AGENTS.md for Code requests."""

import os
from pathlib import Path
import stat

MAX_BYTES = 16 * 1024


def read_workspace_instructions(root):
    """Return instructions and a short status suitable for the CLI and web."""
    if root is None:
        return "", "No workspace configured"
    path = Path(root) / "AGENTS.md"
    try:
        # Open directly so a symlink cannot point the loader outside the workspace.
        if os.name == "nt":
            from inquiry_loop.windows_workspace import regular
            reader = regular(path.absolute())
        else:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            reader = os.fdopen(fd, "rb")
        with reader as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return "", "AGENTS.md must be a regular file without links"
            data = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        return "", "No root AGENTS.md"
    except (OSError, ValueError):
        return "", "Could not read root AGENTS.md as a regular file without links"
    if len(data) > MAX_BYTES:
        return "", "Root AGENTS.md exceeds the 16 KiB limit"
    try:
        instructions = data.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return "", "Root AGENTS.md must be UTF-8"
    if not instructions:
        return "", "Root AGENTS.md is empty"
    return instructions, "AGENTS.md ready for Code requests"
