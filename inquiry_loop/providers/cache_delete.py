"""Preview and remove one Hugging Face model cache entry."""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound

from inquiry_loop.providers.cache_locks import cache_mutation, cache_root, snapshot_lock
from inquiry_loop.providers.hub_models import CacheKey, _gguf_files, _is_model_gguf, cached_models, format_gib


def _stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _checked_path(path, root):
    if (not path.is_relative_to(root) or path.parent.resolve() != path.parent
            or not path.resolve().is_relative_to(root)):
        raise ValueError("The cache entry points outside the configured Hub cache.")


def _scan(root):
    try:
        cache = scan_cache_dir(root)
    except CacheNotFound as exc:
        raise ValueError("The Hugging Face cache no longer exists.") from exc
    if cache.warnings:
        raise ValueError("The Hub cache scan could not verify all file references. Repair the cache before deleting.")
    return cache


def _files_for(cache, key):
    for repo in cache.repos:
        if repo.repo_type == "model" and repo.repo_id == key.repo_id:
            for revision in repo.revisions:
                if revision.commit_hash == key.revision:
                    return revision.snapshot_path, {file.file_path.relative_to(revision.snapshot_path).as_posix(): file
                                                    for file in revision.files}
    return None, {}


def _revision_strategy(cache, key, snapshot, files):
    # Duplicate hashes can appear in different repositories. Also keep repo-level
    # cleanup from expanding the target to files absent from the preview.
    if sum(revision.commit_hash == key.revision
           for repo in cache.repos for revision in repo.revisions) != 1:
        return None
    strategy = cache.delete_revisions(key.revision)
    if strategy.snapshots == {snapshot} and not (strategy.repos or strategy.refs) and (
            {path for path in snapshot.rglob("*") if path.is_symlink() or not path.is_dir()}
            == {file.file_path for file in files}):
        return strategy
    return None


@dataclass(frozen=True)
class DeletionPreview:
    key: CacheKey
    root: Path
    snapshot: Path
    files: dict
    blobs: dict
    estimate: int
    whole_snapshot: bool

    def details(self):
        return {"backend": self.key.backend, "repo": self.key.repo_id, "revision": self.key.revision,
                "filename": self.key.filename, "files": list(self.files), "estimated_bytes": self.estimate,
                "estimated_space": f"{format_gib(self.estimate)} GiB" if self.estimate else "0 bytes"}


class PartialDeletion(ValueError):
    def __init__(self, preview, remaining):
        super().__init__("Some cache files could not be removed. Retry to finish deleting the previewed files.")
        self.preview = preview
        self.remaining = remaining


def _strategy(cache, key, snapshot, files, whole_snapshot):
    strategy = _revision_strategy(cache, key, snapshot, files) if whole_snapshot else None
    return strategy if strategy is not None else cache.delete_files(*files)


def _check_strategy(strategy, root):
    for path in strategy.files | strategy.blobs | strategy.snapshots | strategy.refs | strategy.repos:
        _checked_path(path, root)


def _check_cache_file(file, snapshot, root):
    _checked_path(file.file_path, root)
    _checked_path(file.blob_path, root)
    if file.blob_path != file.file_path and file.blob_path.parent != snapshot.parents[1] / "blobs":
        raise ValueError("The snapshot link does not point to this repository's blob directory.")


def preview_delete(key):
    root = cache_root()
    with cache_mutation(root):
        match = next((entry for entry in cached_models(key.backend, key.repo_id)
                      if (entry.repo_id, entry.revision, entry.filename) ==
                      (key.repo_id, key.revision, key.filename)), None)
        if match is None:
            raise ValueError("This cached model is unavailable. Refresh the model list.")
        cache = _scan(root)
        snapshot, files = _files_for(cache, key)
        if snapshot is None:
            raise ValueError("This cached model is unavailable. Refresh the model list.")
        _checked_path(snapshot, root)
        mixed = any(_is_model_gguf(name) for name in files)
        whole_snapshot = key.backend == "mlx" and not mixed
        if key.backend == "llama":
            names = _gguf_files(key.filename, files)
        elif mixed:
            names = [name for name in files if "/" not in name and name.startswith("model")
                     and name.endswith((".safetensors", ".safetensors.index.json"))]
        else:
            names = files
        if not names:
            raise ValueError("The selected model has no complete file set.")
        selected = [files[name] for name in sorted(names)]
        for file in selected:
            _check_cache_file(file, snapshot, root)
        strategy = _strategy(cache, key, snapshot, selected, whole_snapshot)
        _check_strategy(strategy, root)
        return DeletionPreview(key, root, snapshot,
                               {name: (_stamp(files[name].file_path), files[name].blob_path,
                                       _stamp(files[name].blob_path.resolve())) for name in sorted(names)},
                               {path: _stamp(path) for path in strategy.blobs}, strategy.expected_freed_size,
                               whole_snapshot)


def delete_cached_model(preview, *, retry=False):
    root = cache_root()
    if root != preview.root:
        raise ValueError("The cache location changed. Preview the deletion again.")
    with cache_mutation(root), snapshot_lock(preview.snapshot, exclusive=True):
        cache = _scan(root)
        _, files = _files_for(cache, preview.key)
        selected = []
        for name, expected in preview.files.items():
            path = preview.snapshot / name
            _checked_path(path, root)
            if retry and name not in files and _stamp(path) is None:
                continue
            file = files.get(name)
            if file is None or (_stamp(path), file.blob_path,
                                _stamp(file.blob_path.resolve())) != expected:
                raise ValueError("The cached files changed. Preview the deletion again.")
            _check_cache_file(file, preview.snapshot, root)
            selected.append(file)
        if preview.whole_snapshot and set(files) - preview.files.keys():
            raise ValueError("The cached files changed. Preview the deletion again.")
        # A retry of a partially removed snapshot may have only a subset left.
        whole_snapshot = preview.whole_snapshot and set(files) == set(preview.files)
        strategy = _strategy(cache, preview.key, preview.snapshot, selected, whole_snapshot)
        _check_strategy(strategy, root)
        if not strategy.blobs.issubset(preview.blobs):
            raise ValueError("Cache references changed. Preview the deletion again.")
        try:
            strategy.execute()
        except OSError:
            # Reconcile actual remaining entries below. SDK removal can fail partway.
            pass
        remaining = [name for name in preview.files if _stamp(preview.snapshot / name) is not None]
        referenced = set()
        if not remaining:
            # A previous attempt may already have removed the only snapshot link.
            # Reclaim its original repo blob only after proving it is now unreferenced.
            if retry:
                cache = _scan(root)
                referenced = {file.blob_path for repo in cache.repos for rev in repo.revisions for file in rev.files}
                for path, expected in preview.blobs.items():
                    if path in referenced or _stamp(path) != expected or expected is None:
                        continue
                    _checked_path(path, root)
                    try:
                        path.unlink()
                    except OSError:
                        pass
            remaining.extend(str(path.relative_to(root)) for path in preview.blobs
                             if _stamp(path) is not None and (path in strategy.blobs or retry and path not in referenced))
        if remaining:
            raise PartialDeletion(preview, remaining)
