"""Revision-scoped skill evidence. Export only structured, non-content fields."""
from datetime import datetime, timezone
import json
import math
from pathlib import PurePosixPath

from .verification import _digest, sources, TOOLS


def hardware_output(text):
    """Check the Advisor contract, independently of the process exit status."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return "Failed", "Expected one JSON document"
    if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in ("os", "cpu", "ram", "disk")):
        return "Failed", "Missing hardware sections"

    def number(x):
        return type(x) in (float, int) and 0 <= x < 2**53 and math.isfinite(x)

    def label(x):
        return isinstance(x, str) and x.strip().casefold() not in ("", "unknown", "unavailable")

    ram = data["ram"]
    total, available = ram.get("total_gb"), ram.get("available_gb")
    if not number(total) or not total:
        return "Failed", "Total RAM must be positive in GiB"
    if not number(available) or available > total or not number(data["disk"].get("free_gb")):
        return "Failed", "Missing or inconsistent available RAM or free disk in GiB"
    if data.get("units", "GiB") != "GiB":
        return "Failed", "Expected GiB units"
    if not all(label(data["os"].get(k)) for k in ("system", "release", "machine")):
        return "Failed", "Missing OS or architecture"
    cores = data["cpu"].get("cores")
    if type(cores) is not int or cores <= 0:
        return "Failed", "Expected a positive logical CPU count"
    gpu = data.get("gpu")
    if gpu is not None and (not isinstance(gpu, list) or any(not isinstance(g, dict) for g in gpu)):
        return "Failed", "Invalid GPU list"
    incomplete = not gpu or not label(data["cpu"].get("model"))
    for device in gpu or []:
        kind, capacity = device.get("memory_type"), device.get("vram_gb")
        if kind == "unified" and capacity is not None:
            return "Failed", "Unified memory cannot be counted again as VRAM"
        if capacity is not None and (not number(capacity) or capacity == 0):
            return "Failed", "Invalid GPU capacity"
        if kind not in ("dedicated", "unified") or not label(device.get("model")) or (kind == "dedicated" and not capacity):
            incomplete = True
    if incomplete:
        return "Blocked", "Incomplete CPU or GPU information. Confirm missing values manually"
    return "Passed", "Hardware fields and memory relationships checked"


def is_probe(path):
    return PurePosixPath(path).name == "hardware_probe.py"


class Evidence:
    def __init__(self, files, examples):
        self.digest = _digest(files)
        self.rows = {}
        self.local_details = {}
        self.paths = sources(files)
        self.record("package", "local", "Passed")
        for i, key in enumerate(("activate", "skip")):
            self.record(key, "model", "Untested" if len(examples) > i else "Not applicable")
        for path in self.paths:
            self.record("syntax", "local", "Untested" if path.endswith(".py") else "Not applicable", path)
            for env in ("docker", "native"):
                self.reset(path, env)

    def reset(self, path, env):
        self.local_details[env, path] = []
        for stage in ("compile", "runtime", "output"):
            applicable = not ((stage == "output" and path.startswith("tests/") and not is_probe(path)) or
                              (stage == "compile" and env == "native" and path.endswith(".py")))
            self.record(stage, env, "Untested" if applicable else "Not applicable", path)

    def record(self, stage, env, status, path="", reason=""):
        row = dict(check=stage, environment=env, status=status)
        if path:
            row["source"] = self.paths.index(path) + 1
            row["language"] = TOOLS[PurePosixPath(path).suffix][0]
            row["role"] = "test" if path.startswith("tests/") else "helper"
        if status not in ("Untested", "Not applicable"):
            row["time_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if reason:
            row["reason"] = reason  # Only fixed diagnostics, never model or process output.
        self.rows[stage, env, path] = row

    def output(self, path, env, text):
        status, reason = hardware_output(text)
        self.record("output", env, status, path, reason)
        return f"Output · {status} · {reason}"

    def details(self, env, path, text):
        self.local_details[env, path].append(text)

    def shareable(self):
        return dict(schema=1, package_sha256=self.digest, checks=list(self.rows.values()))

    def summary(self):
        lines = [f"Validation · SHA-256 {self.digest}"]
        for (stage, env, path), row in self.rows.items():
            if row["status"] == "Not applicable":
                continue
            name = f"#{row['source']} {path} · " if path else ""
            lines.append(f"{name}{env} · {stage} · {row['status']}" +
                         (" · " + row["reason"] if row.get("reason") else ""))
        for (env, path), details in self.local_details.items():
            if details:
                lines.extend([f"{env} · {path}", *details])
        return "\n".join(lines)


def evidence(draft):
    if draft.validation is None or draft.validation.digest != _digest(draft.after):
        draft.validation = Evidence(draft.after, draft.examples)
    return draft.validation


def validate(draft, image, check):
    from .management import _validate
    from .verification import verify

    _validate(draft.after)
    report = evidence(draft)
    details = []
    for path in report.paths:
        report.reset(path, "docker")
    for path in report.paths:
        check()
        detail = verify(draft.after, path, image, check, report=report)
        details.append(detail[:4000])
    return report.summary() + ("\n\nLocal diagnostics\n" + "\n\n".join(details)[:32000] if details else "")
