"""Coordinate cache mutations and native model loads across Inquiry Loop processes."""

from contextlib import contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import tempfile


def cache_root():
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE).expanduser().resolve()


@contextmanager
def _lock(key, *, exclusive, busy):
    import fcntl

    directory = Path(tempfile.gettempdir()) / f"inquiry-loop-hub-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("The Inquiry Loop cache lock directory must be private.")
    digest = hashlib.sha256(os.fsencode(key)).hexdigest()
    fd = os.open(directory / digest, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(busy) from exc
        yield
    finally:
        os.close(fd)


def cache_mutation(root=None):
    return _lock(root if root is not None else cache_root(), exclusive=True,
                 busy="The cache is busy with a model download or deletion. Retry when it finishes.")


def snapshot_lock(snapshot, *, exclusive=False):
    return _lock(snapshot, exclusive=exclusive,
                 busy=("This cache revision is loaded in Inquiry Loop. Use /model unload in the process "
                       "holding it and retry." if exclusive else "This cache revision is being deleted. Retry loading it."))


def model_cache_lease(path, *, directory=False):
    root = cache_root()
    path = Path(path).expanduser().absolute()
    entry = path.resolve() if directory else path.parent.resolve() / path.name
    if entry.is_relative_to(root):
        parts = entry.relative_to(root).parts
        if len(parts) >= 3 and parts[0].startswith("models--") and parts[1] == "snapshots":
            return snapshot_lock(root.joinpath(*parts[:3]))
    if path.resolve().is_relative_to(root):
        # An alternate path to a cached blob cannot be tied to a single revision.
        return _lock(root, exclusive=False, busy="The cache is busy. Retry loading the model.")
    return nullcontext()
