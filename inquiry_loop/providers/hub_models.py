"""Interactive model discovery and downloads through the Hugging Face Hub."""

from dataclasses import dataclass
from itertools import zip_longest
import json
import os
from pathlib import Path, PurePosixPath
import re

import httpx
from dotenv import dotenv_values
from huggingface_hub import HfApi, constants
from huggingface_hub.errors import (
    GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled,
)
from inquiry_loop.paths import ENV_FILE
from inquiry_loop.providers.cache_locks import cache_mutation


SEARCH_LIMIT = 5
_GGUF_SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", re.IGNORECASE)
_PROJECTOR_TAG = re.compile(r"(?:^|[-_.])mmproj(?=$|[-_.])")
_GGUF_QUANT = re.compile(r"(?:^|[-_.])(?:ud-)?(?:i?q\d[\w-]*|mxfp\w*|bf16|f16|f32)$")
_PROJECTOR_PRECISION = ("f16", "bf16", "f32")
_MLX_SHARD = re.compile(r"(.+)-(\d+)-of-(\d+)(\.safetensors)")
_SEARCH_FORMATS = {"--mlx": "mlx", "--gguf": "gguf"}


@dataclass(frozen=True)
class CacheKey:
    backend: str
    repo_id: str
    revision: str
    filename: str


@dataclass(frozen=True)
class CachedModel:
    repo_id: str
    revision: str
    filename: str
    path: Path
    size: int


def _gguf_files(filename, files):
    shard = _GGUF_SHARD.fullmatch(filename)
    if shard is None:
        return [filename]
    stem, index, count, extension = shard.groups()
    if not 1 <= int(index) <= int(count) <= len(files):
        return []
    names = [f"{stem}-{part:05d}-of-{count}{extension}" for part in range(1, int(count) + 1)]
    return names if all(name in files for name in names) else []


def _is_model_gguf(filename):
    basename = filename.rsplit("/", 1)[-1].lower()
    stem = basename.removesuffix(".gguf")
    return (basename.endswith(".gguf") and not _PROJECTOR_TAG.search(stem)
            and not re.search(r"(?:^|[-_.])imatrix$", stem))


def _projector_candidates(model_filename, files):
    """Rank projector files within the selected model's Hub revision."""
    model = PurePosixPath(model_filename)
    model_stem = _GGUF_SHARD.sub(r"\1\4", model.name).lower().removesuffix(".gguf")
    family = _GGUF_QUANT.sub("", model_stem)
    scopes = dict.fromkeys((model.parent, PurePosixPath(".")))
    for parent in scopes:
        matches = []
        for filename in files:
            path = PurePosixPath(filename)
            stem = path.stem.lower()
            if (path.parent != parent or path.suffix.lower() != ".gguf" or _GGUF_SHARD.fullmatch(path.name)
                    or not _PROJECTOR_TAG.search(stem)):
                continue
            label = _PROJECTOR_TAG.sub("-", stem).strip("-_.")
            identity = _GGUF_QUANT.sub("", label).strip("-_.")
            # Media labels describe different projector variants and must
            # stay distinct when a repository publishes more than one.
            target = re.sub(r"(?:^|[-_.])(?:audio|vision|image|video)(?=$|[-_.])", "", identity).strip("-_.")
            explicit = bool(family and target and (family == target or target.endswith("-" + family)))
            if explicit or not target or not family:
                matches.append((filename, identity, label, explicit))
        if matches:
            if any(item[3] for item in matches):
                matches = [item for item in matches if item[3]]
            return sorted(matches)
    return []


def matching_projector(model_filename, files):
    """Return a selected projector and any plausible filenames for manual selection."""
    matches = _projector_candidates(model_filename, files)
    candidates = [item[0] for item in matches]
    if len(matches) <= 1:
        return (candidates[0] if candidates else None), candidates
    if len({item[1] for item in matches}) == 1:
        for precision in _PROJECTOR_PRECISION:
            preferred = [name for name, _, label, _ in matches
                         if label == precision or re.search(rf"[-_.]{precision}$", label)]
            if len(preferred) == 1:
                return preferred[0], candidates
            if preferred:
                break
    return None, candidates


def _metadata_size(item):
    size = getattr(item, "size", None)
    return size if type(size) is int and size > 0 else None


def _weight_set_sizes(files, shard_pattern):
    """Yield one size per standalone file or shard set; None means unknown."""
    shards = {}
    for item in files:
        size = _metadata_size(item)
        match = shard_pattern.fullmatch(item.rfilename)
        if match is None:
            yield size
            continue
        stem, index, count, extension = match.groups()
        shards.setdefault((stem, int(count), extension), {})[int(index)] = size

    for (_, count, _), parts in shards.items():
        if (count > 0 and len(parts) == count and min(parts) == 1
                and max(parts) == count and None not in parts.values()):
            yield sum(parts.values())
        else:
            yield None


def format_gib(size):
    gib = size / (1024 ** 3)
    return "<0.1" if gib < 0.1 else f"{gib:.1f}"


def _local_size(path):
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _mlx_weight_size(path):
    if not _local_size(path / "config.json"):
        return 0
    if not (any(_local_size(path / name) for name in ("tokenizer.json", "tokenizer.model", "vocab.txt"))
            or all(_local_size(path / name) for name in ("vocab.json", "merges.txt"))):
        return 0
    weights = list(path.glob("model*.safetensors"))
    sizes = [(_MLX_SHARD.fullmatch(file.name), _local_size(file)) for file in weights]
    if not sizes or any(not size for _, size in sizes):
        return 0
    groups = {}
    for shard, _ in sizes:
        if shard:
            part, count = int(shard[2]), int(shard[3])
            if not 1 <= part <= count <= len(weights):
                return 0
            groups.setdefault((shard[1], count), set()).add(part)
    if any(len(parts) != count for (_, count), parts in groups.items()):
        return 0
    index = path / "model.safetensors.index.json"
    if index.exists() or index.is_symlink():
        try:
            mapping = json.loads(index.read_text())["weight_map"]
            if not isinstance(mapping, dict) or not mapping or set(mapping.values()) != {file.name for file in weights}:
                return 0
        except (OSError, ValueError, TypeError, KeyError):
            return 0
    return sum(size for _, size in sizes)


def validate_local_model(backend, path):
    if backend == "mlx":
        if not _mlx_weight_size(path):
            raise ValueError(f"Expected a complete local MLX snapshot with config, tokenizer, and weights: {path}")
        return path
    if not _is_model_gguf(path.name):
        raise ValueError(f"Expected an existing GGUF model file: {path}")
    names = {file.name for file in path.parent.glob("*") if _local_size(file)}
    files = _gguf_files(path.name, names)
    if path.name not in names or not files:
        raise ValueError(f"GGUF file or required shards are missing: {path}")
    return path.with_name(files[0])


def cached_models(backend, term):
    cache = Path(constants.HF_HUB_CACHE).expanduser()
    term = term.casefold()
    # The Hub scanner drops a whole repo for a broken link. Check each
    # snapshot independently so its other revisions and variants stay visible.
    results = []
    for snapshot in sorted(cache.glob("models--*/snapshots/*")):
        if not snapshot.is_dir():
            continue
        repo_id = snapshot.parents[1].name.removeprefix("models--").replace("--", "/")
        revision = snapshot.name
        label = f"{repo_id} {revision}".casefold()
        if backend == "mlx":
            if term in label and (size := _mlx_weight_size(snapshot)):
                results.append(CachedModel(repo_id, revision, "", snapshot, size))
            continue
        weights = {}
        for file in snapshot.rglob("*"):
            filename = file.relative_to(snapshot).as_posix()
            if _is_model_gguf(filename) and (size := _local_size(file)):
                weights[filename] = size
        for filename in sorted(weights):
            if term not in f"{label} {filename.casefold()}":
                continue
            files = _gguf_files(filename, weights)
            if files and files[0] == filename:
                results.append(CachedModel(repo_id, revision, filename, snapshot / filename,
                                           sum(weights[name] for name in files)))
    return results


def _vram_estimate(api, repo_id, model_format):
    unknown = "est. VRAM: unknown"
    try:
        files = api.model_info(repo_id, files_metadata=True).siblings or []
    except (HfHubHTTPError, httpx.RequestError, LocalEntryNotFoundError,
            OfflineModeIsEnabled, OSError, RuntimeError):
        # A missing or inaccessible repo must not hide the rest of the shortlist.
        return unknown

    if model_format == "mlx":
        weights = (item for item in files if "/" not in item.rfilename
                   and item.rfilename.endswith(".safetensors")
                   and not item.rfilename.startswith("adapter"))
        sizes = list(_weight_set_sizes(weights, _MLX_SHARD))
        if not sizes or None in sizes:
            return unknown
        low = high = sum(sizes)
        qualifier = "weights only"
    else:
        weights = (item for item in files if _is_model_gguf(item.rfilename))
        sizes = list(_weight_set_sizes(weights, _GGUF_SHARD))
        known = [size for size in sizes if size is not None]
        if not known:
            return unknown
        low, high = min(known), max(known)
        qualifier = "weights only; some variants unknown" if None in sizes else "weights only"

    bounds = format_gib(low), format_gib(high)
    estimate = bounds[0] if bounds[0] == bounds[1] else "–".join(bounds)
    return f"est. VRAM: {estimate} GiB ({qualifier})"


def _search(api, arguments, output, observe):
    formats = ("mlx", "gguf")
    if arguments and arguments[0] in _SEARCH_FORMATS:
        formats = (_SEARCH_FORMATS[arguments[0]],)
        arguments = arguments[1:]
    if not arguments or arguments[0].startswith("--"):
        raise ValueError("Usage: /search [--mlx|--gguf] TERM")

    query = " ".join(arguments)
    matches = [
        [(model.id, model_format) for model in api.list_models(
            search=query, filter=model_format, limit=SEARCH_LIMIT, sort="downloads")]
        for model_format in formats
    ]
    # Alternate formats so popularity in either format cannot fill the shortlist.
    shown = set()
    for row in zip_longest(*matches):
        for match in row:
            if match is None or match[0] in shown:
                continue
            repo_id, model_format = match
            shown.add(repo_id)
            estimate = _vram_estimate(api, repo_id, model_format)
            rank = len(shown)
            if observe is None:
                output(f"{rank}. {repo_id} ({model_format}) — {estimate}")
            else:
                observe("search_match", {"rank": rank, "repo": repo_id, "format": model_format,
                                         "estimate": estimate})
            if len(shown) == SEARCH_LIMIT:
                return
    if not shown:
        output("No matching Hugging Face models found.")


def _choose_gguf(files, repo_id, output, observe):
    candidates = {}
    for filename in files:
        if not _is_model_gguf(filename):
            continue
        variant = _gguf_files(filename, files)
        if variant and filename == variant[0]:
            candidates[filename] = variant
    if len(candidates) > 1:
        variants = []
        for filename, shards in sorted(candidates.items()):
            sizes = [_metadata_size(files[shard]) for shard in shards]
            variants.append({"filename": filename, "size_gib": format_gib(sum(sizes)) if None not in sizes else None})
        if observe is None:
            output(f"{repo_id} contains multiple GGUF variants. Choose one with /download {repo_id} FILENAME:")
            for variant in variants:
                size = variant["size_gib"]
                size_label = f"{size} GiB" if size is not None else "size unknown"
                output(f"  {variant['filename']} — {size_label}")
        else:
            observe("variants", {"repo": repo_id, "variants": variants})
        return None
    if candidates:
        return next(iter(candidates))
    if any(name.lower().endswith(".gguf") for name in files):
        raise ValueError("No complete GGUF entry file found. Select a file explicitly with /download OWNER/REPO FILENAME.")
    return ""


def _download(api, repo_id, filename, output, observe):
    metadata = {"files_metadata": True} if filename is None else {}
    model = api.model_info(repo_id, **metadata)
    files = {item.rfilename: item for item in model.siblings or []}
    if filename is None:
        filename = _choose_gguf(files, repo_id, output, observe)
        if filename is None:
            return
    elif filename not in files:
        raise ValueError(f"File {filename!r} was not found in {repo_id}.")

    if not filename:
        output(f"Downloading {repo_id} to the Hugging Face cache...", flush=True)
        path = api.snapshot_download(repo_id, revision=model.sha)
        output(f"Cached model: {path}")
        if _mlx_weight_size(Path(path)):
            return "mlx", path
        return

    filenames = _gguf_files(filename, files)
    if not filenames:
        raise ValueError(f"{repo_id} is missing one or more shards for {filename}.")
    output(f"Downloading {repo_id}/{filenames[0]} to the Hugging Face cache...", flush=True)
    path = api.hf_hub_download(repo_id, filenames[0], revision=model.sha)
    for other in filenames[1:]:
        api.hf_hub_download(repo_id, other, revision=model.sha)
    output(f"Cached file: {path}")
    if _is_model_gguf(filename):
        projector, candidates = matching_projector(filenames[0], files)
        if projector:
            output(f"Downloading matching projector {repo_id}/{projector}...", flush=True)
            projector_path = api.hf_hub_download(repo_id, projector, revision=model.sha)
            output(f"Cached projector: {projector_path}")
        elif candidates:
            output("Several matching projectors are available. Choose one with "
                   f"/download {repo_id} FILENAME: {', '.join(candidates)}")
        return "llama", path


def run_model_command(command, arguments, *, output=print, observe=None):
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        token = (dotenv_values(ENV_FILE, interpolate=False).get("HF_TOKEN") or "").strip()
    api = HfApi(token=token or None)
    try:
        if command == "/search":
            _search(api, arguments, output, observe)
        elif not arguments or arguments[0].count("/") != 1:
            raise ValueError("Usage: /download OWNER/REPO [FILENAME]")
        else:
            filename = " ".join(arguments[1:]) or None
            with cache_mutation():
                return _download(api, arguments[0], filename, output, observe)
    except GatedRepoError:
        raise ValueError("Access is gated. Request access on Hugging Face, then set HF_TOKEN in .env or run hf auth login.") from None
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise ValueError(f"Hugging Face rejected the request (HTTP {status}). Check the model ID and your access.") from None
    except (httpx.RequestError, LocalEntryNotFoundError, OfflineModeIsEnabled):
        raise ValueError("Could not reach Hugging Face. Check connectivity or offline mode.") from None
    except (OSError, RuntimeError):
        raise ValueError("Hugging Face model operation failed. Check disk space, cache permissions, and connectivity.") from None
