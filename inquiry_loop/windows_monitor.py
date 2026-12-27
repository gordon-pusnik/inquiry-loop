"""Local Windows dashboard pipes. The per-user marker disappears on process exit."""
import _winapi as win
from contextlib import contextmanager
from multiprocessing.connection import PipeConnection
import os
from pathlib import Path
import secrets
from threading import Event, Thread

PIPE_REJECT_REMOTE_CLIENTS = 0x8
SECURITY_SQOS_PRESENT = 0x100000  # SECURITY_ANONYMOUS (zero) prevents impersonation.


def directory():
    root = os.environ.get("LOCALAPPDATA")
    if not root:
        raise OSError("Missing LOCALAPPDATA")
    path = Path(root) / "Inquiry Loop" / "monitor"
    path.mkdir(parents=True, exist_ok=True)
    return path


def address(path):
    return "\\\\.\\pipe\\inquiry-loop-" + path.stem


def listener(path, *, first=False):
    flags = win.PIPE_ACCESS_DUPLEX | win.FILE_FLAG_OVERLAPPED
    if first:
        flags |= win.FILE_FLAG_FIRST_PIPE_INSTANCE
    handle = win.CreateNamedPipe(
        address(path), flags,
        win.PIPE_TYPE_MESSAGE | win.PIPE_READMODE_MESSAGE | PIPE_REJECT_REMOTE_CLIENTS,
        win.PIPE_UNLIMITED_INSTANCES, 65536, 64, 0, win.NULL)
    return PipeConnection(handle)


def serve(pipe, path, token, payload, stop):
    while True:
        with pipe as client:
            if stop.is_set():
                return
            try:
                pending = win.ConnectNamedPipe(client.fileno(), overlapped=True)
                while win.WaitForSingleObject(pending.event, 200) == win.WAIT_TIMEOUT:
                    if stop.is_set():
                        pending.cancel()
                        pending.GetOverlappedResult(True)
                        return
                _, error = pending.GetOverlappedResult(True)
            except OSError:
                error = True
            # Queue the next handle before replying. A reader may still own
            # the previous one when a second dashboard connects.
            try:
                pipe = listener(path)
            except OSError:
                return
            try:
                if not error and client.poll(1) and secrets.compare_digest(client.recv_bytes(32), token):
                    client.send_bytes(payload())
            except (OSError, EOFError):
                pass


@contextmanager
def publish(folder, source, payload):
    stop = Event()
    token = secrets.token_bytes(32)
    path = folder / f"{os.getpid()}-{source}-{secrets.token_hex(16)}.pipe"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_BINARY | os.O_TEMPORARY
    # Delete-on-close removes discovery records even after a crash.
    with os.fdopen(os.open(path, flags, 0o600), "wb") as marker:
        marker.write(token)
        marker.flush()
        pipe = listener(path, first=True)
        worker = Thread(target=serve, args=(pipe, path, token, payload, stop),
                        daemon=True, name="dashboard")
        try:
            worker.start()
        except RuntimeError:
            pipe.close()
            raise
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=0.5)


def read_token(path):
    # Share delete access with the publisher's temporary file.
    share_read_write_delete = 1 | 2 | 4
    file_handle = win.CreateFile(str(path), win.GENERIC_READ, share_read_write_delete,
                                 win.NULL, win.OPEN_EXISTING, 0, win.NULL)
    try:
        token, _ = win.ReadFile(file_handle, 33)
    finally:
        win.CloseHandle(file_handle)
    if len(token) != 32:
        raise ValueError("Invalid monitor marker")
    return token


def read(path):
    token = read_token(path)
    handle = win.CreateFile(address(path), win.GENERIC_READ | win.GENERIC_WRITE,
                            0, win.NULL, win.OPEN_EXISTING,
                            win.FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT, win.NULL)
    with PipeConnection(handle) as pipe:
        win.SetNamedPipeHandleState(handle, win.PIPE_READMODE_MESSAGE, None, None)
        pipe.send_bytes(token)
        if not pipe.poll(6):
            raise TimeoutError
        return pipe.recv_bytes(65536)
