"""Shared workspace file protections for CLI, web and development tools."""
from contextlib import contextmanager
import os
import sys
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
        or (path.parent == database.parent and path.name.casefold().startswith(database.name.casefold() + "-"))
    )


def _rename_exclusive(parent, src, destination, dst):
    """Use the OS no-replace primitive so a concurrent create cannot lose data."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = libc.renameatx_np, 4  # RENAME_EXCL
    elif hasattr(libc, "renameat2"):
        rename, flag = libc.renameat2, 1  # RENAME_NOREPLACE
    else:
        raise OSError("This platform lacks exclusive rename support.")
    if rename(parent, os.fsencode(src), destination, os.fsencode(dst), flag):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), dst)


@contextmanager
def _parent(root, relative):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    finally:
        os.close(parent)


def mutation_tools(root, db=None, *, revisions=None):
    """Bind the root and session storage outside the model-controlled arguments."""
    root = Path(root).absolute() if os.name == "nt" else Path(root).resolve()
    database = database_path(db)

    def validate(path):
        if not isinstance(path, str) or "\0" in path or not path.strip() or path.endswith(("/", "/.")):
            raise ValueError("Specify a single workspace-relative path.")
        relative = Path(path)
        if not relative.parts or relative.anchor or ".." in relative.parts:
            raise ValueError("Specify a workspace-relative path without parent traversal.")
        target = root / relative
        if protected(relative.parts):
            raise ValueError("Path is reserved for service configuration or metadata.")
        # Also protect case aliases on case-insensitive filesystems.
        if database and session_file(Path(str(target).casefold()), Path(str(database).casefold())):
            raise ValueError("Path is reserved for session storage.")

        if os.name == "nt":
            from inquiry_loop.windows_workspace import relative_path
            relative_path(root, path)
        return relative

    def mutate(path, *, dst=None, directory=False):
        relative = validate(path)
        target = root / relative
        destination = validate(dst) if dst is not None else None
        if os.name == "nt":
            from inquiry_loop.windows_workspace import unlink, move, remove_dir
            expected = revisions.get(target) if revisions is not None else None
            if directory:
                remove_dir(target)
            elif destination:
                move(target, root / destination, expected)
            else:
                unlink(target, expected)
        else:
            with _parent(root, relative) as parent:
                if directory:
                    os.rmdir(relative.name, dir_fd=parent)
                else:
                    info = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError("Expected a regular workspace file without links.")
                    if destination:
                        with _parent(root, destination) as dest_parent:
                            _rename_exclusive(parent, relative.name, dest_parent, destination.name)
                    else:
                        os.unlink(relative.name, dir_fd=parent)
        if revisions is not None:
            revisions.pop(target, None)
            if destination:
                revisions.pop(root / destination, None)
        if destination:
            return {"src": str(target), "dst": str(root / destination), "moved": True}
        return {"path": str(target), "deleted": True}

    def move_file(src, dst):
        if dst is None:
            raise ValueError("Specify a destination file path.")
        return mutate(src, dst=dst)

    return {"move_file": move_file, "delete_file": lambda path: mutate(path),
            "remove_dir": lambda path: mutate(path, directory=True)}


def inventory(root, path=".", db=None):
    """Bounded, read-only listing. Never descend through symlinks."""
    root = Path(root).absolute() if os.name == "nt" else Path(root).resolve()
    database = database_path(db)
    if not isinstance(path, str) or not path.strip() or '..' in Path(path).parts:
        raise ValueError("Choose a directory inside the workspace.")
    if os.name == "nt":
        from inquiry_loop.windows_workspace import pin, relative_path
        relative = relative_path(root, path)
    else:
        relative = (root / path).relative_to(root)
    if protected(relative.parts) or session_file(root / relative, database):
        raise ValueError("Reserved workspace path.")
    if os.name != "nt":
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    entries = []
    used = scanned = skipped = 0
    truncated = False

    def visit(fd, prefix, depth):
        nonlocal used, scanned, skipped, truncated
        with os.scandir(fd) as stream:
            names = []
            for entry in stream:
                scanned += 1
                if scanned > 4096:
                    truncated = True
                    break
                names.append(entry.name)
        for name in sorted(names):
            child = prefix / name
            if protected((name,)) or session_file(root / relative / child, database):
                continue
            if name in {'.venv', 'node_modules', '__pycache__', '.DS_Store'}:
                skipped += 1
                continue
            try:
                if os.name == "nt":
                    info = (fd / name).lstat()
                    if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or info.st_nlink > 1:
                        skipped += 1
                        continue
                    mode = info.st_mode
                else:
                    mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
                directory = stat.S_ISDIR(mode)
                if not directory and not stat.S_ISREG(mode):
                    skipped += 1
                    continue
                label = child.as_posix() + ('/' if directory else '')
                if len(entries) >= 400 or used + len(label) > 12000:
                    truncated = True
                    return
                entries.append(label)
                used += len(label)
                if directory:
                    if depth >= 8:
                        truncated = True
                        continue
                    if os.name == "nt":
                        with pin(fd / name) as sub:
                            visit(sub, child, depth+1)
                    else:
                        sub = os.open(name, flags, dir_fd=fd)
                        try:
                            visit(sub, child, depth+1)
                        finally:
                            os.close(sub)
                    if len(entries) >= 400 or scanned > 4096:
                        truncated = True
                        return
            except OSError:
                skipped += 1
                truncated = True

    if os.name == "nt":
        with pin(root / relative) as folder:
            visit(folder, Path(), 1)
    else:
        fd = os.open(root, flags)
        try:
            for part in relative.parts:
                nxt = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = nxt
            visit(fd, Path(), 1)
        finally:
            os.close(fd)
    return dict(path=str(relative), entries=entries, truncated=truncated, skipped=skipped)
