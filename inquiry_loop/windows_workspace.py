"""Windows local-drive handles for workspace and skill operations."""
from contextlib import contextmanager, ExitStack
import ctypes as ct
from ctypes import wintypes as wt
import msvcrt
import os
from pathlib import Path
import stat

kernel = ct.WinDLL("kernel32", use_last_error=True)
create = kernel.CreateFileW
create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ct.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
create.restype = wt.HANDLE
final_name = kernel.GetFinalPathNameByHandleW
final_name.argtypes = [wt.HANDLE, wt.LPWSTR, wt.DWORD, wt.DWORD]
final_name.restype = wt.DWORD
kernel.CloseHandle.argtypes = [wt.HANDLE]
kernel.GetFileInformationByHandleEx.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
kernel.SetFileInformationByHandle.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]

OPEN_REPARSE_POINT = 0x00200000
BACKUP_SEMANTICS = 0x02000000
LIST_DIRECTORY = 0x01
READ, WRITE, DELETE = 0x80000000, 0x40000000, 0x10000
SHARE_READ, SHARE_WRITE = 1, 2
CREATE_NEW, OPEN_EXISTING = 1, 3


class WorkspaceLinkError(OSError):
    """The selected path crosses a Windows reparse point."""


def check_name(name):
    reserved = getattr(os.path, "isreserved", None)
    if (not name or name.endswith((" ", ".")) or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or (reserved(name) if reserved else Path(name).is_reserved())):
        raise ValueError("Use a regular Windows file name without streams or device aliases.")


def relative_path(root, value):
    path = Path(value)
    if path.is_absolute():
        if not path.is_relative_to(root):
            raise ValueError("Path must stay inside the workspace.")
        path = path.relative_to(root)
    if path.anchor or ".." in path.parts:
        raise ValueError("Path must stay inside the workspace.")
    for part in path.parts:
        check_name(part)
    return path


def _open(path, access, *, directory=False, new=False, rename_parent=False):
    check_name(path.name)
    # Never share delete access. Only a folder receiving a directory rename
    # needs write sharing, for the destination handle opened by MoveFile.
    sharing = SHARE_READ | (SHARE_WRITE if rename_parent else 0)
    handle = create(str(path), access, sharing, None, CREATE_NEW if new else OPEN_EXISTING,
                    OPEN_REPARSE_POINT | BACKUP_SEMANTICS, None)
    if handle == wt.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        tag = (wt.DWORD * 2)()
        if not kernel.GetFileInformationByHandleEx(handle, 9, tag, ct.sizeof(tag)):  # FileAttributeTagInfo
            raise ct.WinError(ct.get_last_error())
        if tag[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise WorkspaceLinkError("Workspace links and junctions are not allowed.")
        if bool(tag[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
            raise ValueError("Expected a directory." if directory else "Expected a regular workspace file.")
        buf = ct.create_unicode_buffer(32768)
        length = final_name(handle, buf, len(buf), 0)
        if not 0 < length < len(buf) or buf.value.removeprefix("\\\\?\\").lower() != str(path).lower():
            raise ValueError("Workspace aliases and redirected paths are not allowed.")
        return handle
    except BaseException:
        kernel.CloseHandle(handle)
        raise


@contextmanager
def pin(path, *, mkdir=False, rename_parent=False):
    """Keep every directory open from the local drive down to path."""
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed.")
    if not path.drive or len(path.drive) != 2 or not path.root:
        raise ValueError("Select a local drive workspace.")
    current = Path(path.anchor)
    with ExitStack() as stack:
        for part in path.parts[1:]:
            current /= part
            destination = rename_parent and current == path
            try:
                handle = _open(current, LIST_DIRECTORY, directory=True, rename_parent=destination)
            except FileNotFoundError:
                if not mkdir:
                    raise
                current.mkdir()
                handle = _open(current, LIST_DIRECTORY, directory=True, rename_parent=destination)
            stack.callback(kernel.CloseHandle, handle)
        yield path


@contextmanager
def regular(path, *, writable=False, new=False, delete=False):
    with pin(path.parent):
        access = READ | (WRITE if writable else 0) | (DELETE if delete else 0)
        handle = _open(path, access, new=new)
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_RDWR if writable else os.O_RDONLY))
        except BaseException:
            kernel.CloseHandle(handle)
            raise
        with os.fdopen(fd, "r+b" if writable else "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected a regular workspace file without links.")
            yield stream


def unlink(path, expected=None):
    from inquiry_loop.line_edits import revision
    with regular(path, delete=True) as stream:
        if expected and revision(os.fstat(stream.fileno())) != expected:
            raise ValueError("File changed since read_file. Read it again before deleting.")
        handle = msvcrt.get_osfhandle(stream.fileno())
        disposition = wt.BOOL(True)
        if not kernel.SetFileInformationByHandle(handle, 4, ct.byref(disposition), ct.sizeof(disposition)):
            raise ct.WinError(ct.get_last_error())


def write_file(path, content, old_text=None, expected=None):
    from inquiry_loop.agent import UnchangedFileError, replace_text
    from inquiry_loop.line_edits import EditRejected, check_write_content, revision

    check_write_content(content)
    data = content.encode("utf-8")
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(regular(path, writable=True))
        except FileNotFoundError:
            if expected or old_text is not None:
                raise EditRejected("File changed since read_file. Read it again.")
            stream = stack.enter_context(regular(path, writable=True, new=True))
        else:
            info = os.fstat(stream.fileno())
            if expected and revision(info) != expected:
                raise EditRejected("File changed since read_file. Read it again.")
            if old_text is not None:
                data = replace_text(stream.read().decode("utf-8"), content, old_text)
            elif info.st_size == len(data) and stream.read() == data:
                raise UnchangedFileError("File already contains exactly this content. No write needed.")
        stream.seek(0)
        stream.write(data)
        stream.truncate()
    return {"path": str(path), "bytes_written": len(data)}


def shell(root, argv, list_dir):
    """Run the small allowlist without cmd.exe or user-installed Unix utilities."""
    import time

    command, *args = argv
    output = []
    if command == "pwd":
        output.append(str(root))
    elif command == "date":
        output.append(time.ctime())
    elif command == "echo":
        output.append(" ".join(args))
    elif command == "ls":
        folders = [arg for arg in args if not arg.startswith("-")]
        for folder in folders or ["."]:
            output.extend(list_dir(folder)["entries"])
    elif command == "mkdir":
        parents = args[:1] == ["-p"]
        if parents:
            args.pop(0)
        if not args:
            raise ValueError("Specify a workspace folder.")
        for arg in args:
            path = Path(arg)
            with pin(path.parent, mkdir=parents):
                path.mkdir(exist_ok=parents)
                with pin(path):
                    pass
    elif command in {"head", "tail", "cat", "wc"}:
        count = 10
        if args[:1] == ["-n"]:
            count = int(args[1])
            args = args[2:]
        if not args:
            raise ValueError("Specify a workspace file.")
        for arg in args:
            with regular(Path(arg)) as stream:
                data = stream.read(4_000_001)
            if len(data) > 4_000_000:
                raise ValueError("Use read_file to page through large files.")
            text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
            if command == "wc":
                output.append(f"{text.count(chr(10))} {len(text.split())} {len(data)} {arg}")
            elif command == "cat":
                output.append(text)
            else:
                lines = text.splitlines(keepends=True)
                output.append("".join(lines[:count] if command == "head" else lines[-count:]))
    else:
        raise ValueError("Unsupported workspace command.")
    text = "".join(output) if command in {"cat", "head", "tail"} else "".join(s + "\n" for s in output)
    return dict(stdout=text[:4000], stderr="", exit_code=0, output_limit_exceeded=len(text) > 4000,
                timed_out=False)


def move(path, destination, expected):
    from inquiry_loop.line_edits import revision

    class RenameInfo(ct.Structure):
        _fields_ = [("replace", wt.BOOL), ("root", wt.HANDLE), ("length", wt.DWORD),
                    ("name", wt.WCHAR * (len(str(destination).encode("utf-16-le")) // 2 + 1))]

    with pin(destination.parent, rename_parent=True), regular(path, delete=True) as stream:
        if expected and revision(os.fstat(stream.fileno())) != expected:
            raise ValueError("File changed since read_file. Read it again before moving.")
        info = RenameInfo(False, None, len(str(destination).encode("utf-16-le")), str(destination))
        handle = msvcrt.get_osfhandle(stream.fileno())
        if not kernel.SetFileInformationByHandle(handle, 3, ct.byref(info), ct.sizeof(info)):
            raise ct.WinError(ct.get_last_error())


def remove_dir(path):
    with pin(path.parent):
        handle = _open(path, DELETE, directory=True)
        try:
            disposition = wt.BOOL(True)
            if not kernel.SetFileInformationByHandle(handle, 4, ct.byref(disposition), ct.sizeof(disposition)):
                raise ct.WinError(ct.get_last_error())
        finally:
            kernel.CloseHandle(handle)
