"""Shared workspace file protections for CLI, web and development tools."""
import os
from pathlib import Path
import stat


def protected(parts):
    parts = (part.casefold() for part in parts)
    return any(part in {".git", ".agent"} or part == ".env" or part.startswith(".env.")
               for part in parts)


def database_path(db):
    return Path(db).expanduser().resolve() if db not in (None, ":memory:") else None


def session_file(path, database):
    return database is not None and (
        path == database or path.is_relative_to(database.with_name(database.name + ".locks"))
        or (path.parent == database.parent and path.name.startswith(database.name + "-"))
    )


def deletion_tool(root, db=None):
    """Bind the root and session storage outside the model-controlled arguments."""
    root = Path(root).resolve()
    database = database_path(db)

    def delete_file(path):
        if not isinstance(path, str) or not path.strip() or path.endswith(("/", "/.")):
            raise ValueError("Specify a single workspace-relative file path.")
        relative = Path(path)
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Specify a workspace-relative file path without parent traversal.")
        target = root / relative
        if protected(relative.parts):
            raise ValueError("Path is reserved for service configuration or metadata.")
        # Also protect case aliases on case-insensitive filesystems.
        if database and session_file(Path(str(target).casefold()), Path(str(database).casefold())):
            raise ValueError("Path is reserved for session storage.")

        # Pin each parent directory. Never resolve a symlink to its target for deletion.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        parent = os.open(root, flags)
        try:
            for part in relative.parts[:-1]:
                child = os.open(part, flags, dir_fd=parent)
                os.close(parent)
                parent = child
            info = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Deletion requires a regular workspace file without links.")
            os.unlink(relative.name, dir_fd=parent)
        finally:
            os.close(parent)
        return {"path": str(target), "deleted": True}

    return delete_file
