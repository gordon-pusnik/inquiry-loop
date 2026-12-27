"""Request-scoped, revision-checked line edits for Code mode."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import stat

from inquiry_loop.workspace_files import database_path, protected, session_file


class EditRejected(ValueError):
    """An explicit validation failure before any file mutation."""


class CompactionPlaceholder(EditRejected):
    """The model supplied a history receipt instead of source text."""


_RECEIPT_LINE = re.compile(
    r"^[ \t]*\[(?:Previous write completed \([\d,]+ bytes?\); original content omitted from prompt\."
    r"|Previous matched text omitted from prompt\."
    r"|Completed line edit\. Content omitted\. Read file before editing\.)\][ \t]*\r?$",
    re.MULTILINE | re.IGNORECASE,
)


def contains_receipt(content):
    return isinstance(content, str) and _RECEIPT_LINE.search(content) is not None


def check_write_content(content):
    # Check only new content. A literal old_text may be needed to repair a file.
    if contains_receipt(content):
        raise CompactionPlaceholder(
            "No change made. A history placeholder is not file content. Read the relevant "
            "source to verify its API, then supply real content for this file. Never copy a receipt."
        )


def revision(info):
    stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return hashlib.sha256(str(stamp).encode()).hexdigest()[:24]


def numbered_page(text, first):
    # Only LF is a line separator after Python's universal newline translation.
    return "\n".join(f"{first + i}: {line}" for i, line in enumerate(text.removesuffix("\n").split("\n"))) if text else ""


def _covered(ranges, start, end):
    for left, right in sorted(ranges):
        if left > start:
            break
        start = max(start, right)
        if start >= end:
            return True
    return False


@contextmanager
def edit_stream(root, relative):
    if os.name == "nt":
        from inquiry_loop.windows_workspace import regular
        with regular(root / relative, writable=True) as stream:
            yield stream, lambda: os.fstat(stream.fileno())
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(relative.name, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "r+b") as file:
            yield file, lambda: os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
    finally:
        os.close(parent)


class LineEditor:
    def __init__(self, root, db=None, *, reader=None, development=None, revisions=None):
        self.root = Path(root).absolute() if os.name == "nt" else Path(root).resolve()
        self.database = database_path(db)
        self.revisions = revisions
        self.pages = {}
        self.last_edit = {}
        self.reader = reader
        self.development = development

    def bind(self, tools):
        editor = LineEditor(self.root, self.database, reader=self.reader or tools["read_file"],
                            development=self.development, revisions=self.revisions)

        def read(path, *args, **options):
            result = editor.reader(path, *args, **options)
            if result.get("revision"):
                editor.observe(result)
            return result

        return {**tools, "read_file": read, "edit_lines": editor}

    def observe(self, result):
        path = Path(result["path"]).absolute() if os.name == "nt" else Path(result["path"]).resolve()
        stamp = result["revision"]
        if path not in self.pages or self.pages[path][0] != stamp:
            self.pages[path] = (stamp, [])
        start = result["offset"]
        self.pages[path][1].append((start, start + result["characters_read"]))

    def __call__(self, path, content, start_line=None, end_line=None, operation="replace"):
        check_write_content(content)
        relative = Path(path)
        if not relative.parts or relative.anchor or ".." in relative.parts or protected(relative.parts):
            raise EditRejected("Use a non-reserved workspace-relative file path.")
        target = self.root / relative
        if self.database and session_file(Path(str(target).casefold()), Path(str(self.database).casefold())):
            raise EditRejected("Path is reserved for session storage.")
        if target not in self.pages:
            raise EditRejected("Read the file with read_file in this request before editing lines.")
        stamp, ranges = self.pages[target]
        with edit_stream(self.root, relative) as (file, current):
            fd = file.fileno()
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise EditRejected("Line edits require a regular file without links.")
            if revision(info) != stamp:
                raise EditRejected("File changed since read_file. Read it again before editing.")
            key = (operation, start_line, end_line, hashlib.sha256(content.encode()).digest()) if isinstance(content, str) else None
            if self.last_edit.get(target) == (stamp, key):
                raise EditRejected("This line edit already succeeded. Do not repeat it.")
            original = file.read().decode("utf-8")
            updated, first, removed, added = _edit(
                original, ranges, operation, start_line, end_line, content,
                markdown=target.suffix.lower() in {".md", ".markdown"},
            )
            if updated == original:
                raise EditRejected("No edit made. Replacement is identical to the current lines.")
            data = updated.encode("utf-8")
            if (revision(os.fstat(fd)) != stamp or
                    revision(current()) != stamp):
                raise EditRejected("File changed during the edit. Read it again.")
            file.seek(0)
            file.write(data)
            file.truncate()
            file.flush()
            self.last_edit[target] = (revision(os.fstat(fd)), key)
        del self.pages[target]
        if self.revisions is not None:
            self.revisions.pop(target, None)
        if self.development is not None:
            self.development.dirty = True
        return {"path": str(target), "start_line": first, "lines_removed": removed,
                "lines_added": added, "bytes_written": len(data)}


def _check_table_row(lines, first, last, replacement):
    """A single pipe-delimited Markdown row must target its existing label."""
    row = replacement.removesuffix("\n").strip(" \t")
    if "\n" in row or not row.startswith("|") or row.count("|") < 2:
        return
    label = row.split("|", 2)[1].strip()
    original = lines[first - 1].strip()
    if (first != last or not original.startswith("|") or original.count("|") < 2
            or original.split("|", 2)[1].strip() != label):
        raise EditRejected(
            "No edit made. A single Markdown row must replace exactly one row with the same first cell. "
            "Use read_file(numbered=true), find the matching row and set start_line to its number. "
            "Omit end_line. To rename a row use write_file with a unique old_text."
        )


def _edit(text, ranges, operation, first, last, content, *, markdown=False):
    if operation not in ("replace", "insert", "append") or not isinstance(content, str):
        raise EditRejected("Use replace, insert or append and supply text content.")
    # Preserve mixed line endings in the untouched prefix and suffix. Offsets in
    # read_file use normalized characters, so maintain both coordinate systems.
    lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$", text)
    count = len(lines)
    if operation == "append":
        if first is not None or last is not None:
            raise EditRejected("Omit line numbers for append.")
        first = count + 1
    elif type(first) is not int or not 1 <= first <= count:
        raise EditRejected(f"start_line must identify an existing line (1–{count}).")
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if operation == "replace":
        if last is None and "\n" in normalized.removesuffix("\n"):
            raise EditRejected("No edit made. Multiline replacements require end_line. "
                               "Read with numbered=true and select the full original range. "
                               "To expand just one line, set end_line equal to start_line.")
        last = first if last is None else last
        if type(last) is not int or not first <= last <= count:
            raise EditRejected("end_line must be between start_line and the final line.")
    elif last is not None or not content:
        raise EditRejected("Insert and append require nonempty content and no end_line.")
    else:
        last = first - 1

    anchor = max(0, min(first - 1, count - 1))
    start = sum(len(line) - int(line.endswith("\r\n")) for line in lines[:anchor])
    end = start + sum(len(line) - int(line.endswith("\r\n")) for line in lines[anchor:max(anchor + 1, last)])
    if not _covered(ranges, start, end):
        raise EditRejected("Read the complete affected lines, including the insertion anchor or last line for append.")

    if markdown and operation == "replace":
        _check_table_row(lines, first, last, normalized)

    def ending(line):
        return line[len(line.rstrip("\r\n")):]

    newline = (ending(lines[anchor]) or (ending(lines[anchor - 1]) if anchor else "")) if lines else ""
    newline = newline or "\n"
    prefix, suffix = "".join(lines[:first - 1]), "".join(lines[last:])
    added = 0
    if content:
        body = normalized.removesuffix("\n")
        added = body.count("\n") + 1
        if operation == "append" and prefix and not ending(prefix):
            prefix += newline
        if operation == "replace" and body and not body[0].isspace():
            indent = re.match(r"[ \t]*", lines[anchor]).group()
            body = "\n".join(indent + line if line else "" for line in body.split("\n"))
        content = body.replace("\n", newline)
        if suffix or normalized.endswith("\n") or ending(text) or not body:
            content += newline
    return prefix + content + suffix, first, last - first + 1, added
