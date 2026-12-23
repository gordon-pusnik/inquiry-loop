"""Offline validation of one worker status snapshot. No capacity is published here."""

import json
import math
from functools import cache

from jsonschema import Draft202012Validator, FormatChecker
from rfc3339_validator import validate_rfc3339

from inquiry_loop.paths import PROJECT_ROOT


class WorkerStatusError(ValueError):
    """Invalid worker input, with no payload values in the message."""


@cache
def _validator():
    path = PROJECT_ROOT / "contracts" / "worker-status" / "v1.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    formats = FormatChecker(formats=[])

    @formats.checks("date-time")
    def utc_timestamp(value):
        return not isinstance(value, str) or (
            value.endswith("Z") and validate_rfc3339(value.upper())
        )

    return Draft202012Validator(schema, format_checker=formats)


def validate_worker_status(snapshot: object) -> None:
    """Check a decoded JSON snapshot without modifying or publishing it."""
    if not isinstance(snapshot, dict) or "version" not in snapshot:
        raise WorkerStatusError("Missing worker status version.")
    if snapshot["version"] != "v1":
        raise WorkerStatusError("Unsupported worker status version.")

    error = next(_validator().iter_errors(snapshot), None)
    if error is not None:
        path = "/".join(map(str, error.absolute_path))
        raise WorkerStatusError(f"Invalid worker status at /{path} ({error.validator}).")
    for value in snapshot.get("metrics", {}).values():
        if isinstance(value, float) and not math.isfinite(value):
            raise WorkerStatusError("Non-finite worker metric.")

    seen = set()
    for index, runtime in enumerate(snapshot["runtimes"]):
        if runtime["runtime_id"] in seen:
            raise WorkerStatusError(f"Duplicate runtime ID at /runtimes/{index}.")
        seen.add(runtime["runtime_id"])
        slots = runtime["slots"]
        total, occupied = slots["total"], slots["occupied"]
        if total is not None and occupied is not None and occupied > total:
            raise WorkerStatusError(f"Occupied slots exceed total at /runtimes/{index}/slots.")


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise WorkerStatusError("Duplicate worker status field.")
    return result


def parse_worker_status(payload: str | bytes) -> dict:
    """Decode one UTF-8 JSON document and return it only after full validation."""
    try:
        # json.loads otherwise detects UTF-16/32 automatically, unlike the Go reader.
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        snapshot = json.loads(payload, object_pairs_hook=_unique_fields)
    except WorkerStatusError:
        raise
    except (ValueError, RecursionError):
        raise WorkerStatusError("Malformed worker status JSON.") from None
    validate_worker_status(snapshot)
    return snapshot
