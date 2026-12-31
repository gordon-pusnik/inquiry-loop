"""One reviewed native check. This is intentionally not an agent tool or a sandbox."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import platform
import secrets
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .management import _validate, _write
from .validation import Evidence, evidence, is_probe
from .verification import _commands, _digest, sources


TIMEOUT = 60
OUTPUT_LIMIT = 16_000
SEARCH = "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin:/usr/local/go/bin"
MANUAL = "For hardware advice, enter OS, CPU, total and available RAM, GPU and memory type, and free disk space manually."


def _tool(name):
    if name == "python3":
        return sys.executable
    tool = shutil.which(name, path=SEARCH)
    if not tool and name == "rustc":
        # Resolve an installed compiler directly. Do not invoke a toolchain installer.
        tool = next((str(p) for p in sorted((Path.home() / ".rustup/toolchains").glob("stable-*/bin/rustc"))
                     if os.access(p, os.X_OK)), None)
    if not tool:
        raise ValueError(f"Native tool unavailable: {name}. Install it separately.")
    return tool


def _files(manager, key):
    if key.startswith("@"):
        name = key[1:]
        folder, files = manager._existing(name)
        if folder.name != name:
            raise ValueError("Enable the managed skill before reviewing it.")
        return files
    draft = manager.pending
    if not draft or draft.token != key or draft.action not in ("create", "update", "import"):
        raise ValueError("Review the current draft first.")
    if draft.before and manager._existing(draft.name) != (draft.target, draft.before):
        raise ValueError("Installed files changed. Prepare a fresh draft.")
    return draft.after


def _plan(path, args):
    commands = []
    for phase, cmd in _commands(path):
        if phase == "Toolchain" or (phase == "Compile" and path.endswith(".py")):
            continue
        if not cmd[0].startswith("./"):
            cmd[0] = _tool(cmd[0])
        if phase == "Execute":
            cmd.extend(args)
        commands.append((phase, tuple(cmd)))
    return tuple(commands)


@dataclass(frozen=True)
class Review:
    key: str
    path: str
    args: tuple
    digest: str
    commands: tuple
    root: Path
    expires: float
    token: str
    text: str


def prepare(manager, key, path, args=()):
    if sys.platform not in ("darwin", "linux") or not manager.workspace:
        raise ValueError("Native checks require a local macOS or Linux workspace.")
    if len(args) > 32 or any(not isinstance(a, str) or not a.isprintable() or len(a) > 1024 for a in args):
        raise ValueError("Use up to 32 printable arguments of at most 1,024 characters.")
    files = _files(manager, key)
    if path not in sources(files):
        raise ValueError("Select a supported source under scripts/ or tests/.")
    skill = _validate(files)
    commands = _plan(path, args)
    digest = _digest(files)
    root = Path(tempfile.gettempdir()).resolve() / ("inquiry-check-" + secrets.token_hex(16))
    lines = [f"Execution host: local Inquiry Loop process · {platform.system()} {platform.release()} · {platform.machine()}",
             "Execution runs on the CLI or web server machine, independently of the browser and inference endpoint.",
             f"Skill: {skill.name} · {path}", f"Package SHA-256: {digest}", f"Working directory: {root}",
             "This grants your account permissions to the reviewed commands and their child processes.",
             "They can read private files, modify or delete data and access the network. No sandbox.",
             "Review every source and its intended reads. A temporary copy and minimal environment do not restrict host access.",
             "Do not approve untrusted code. Output is visible in the local interface. Approval expires in five minutes."]
    if path.endswith("/hardware_probe.py"):
        lines.append("Expected reads: OS, CPU, memory, GPU and disk information via system utilities. Verify the source below.")
    for phase, cmd in commands:
        lines.append(f"{phase}: {shlex.join(cmd)}")
    for name in [path, *sorted(set(files) - {path})]:
        # Escape controls and bidirectional overrides before terminal or browser display.
        text = files[name].decode()
        lines.extend([f"--- {name} ---", "".join(c if c.isprintable() or c in "\n\t" else ascii(c) for c in text)])
    return Review(key, path, tuple(args), digest, commands, root, time.monotonic() + 300,
                  secrets.token_urlsafe(32), "\n".join(lines))


def _run(cmd, root, check):
    env = dict(PATH=SEARCH, HOME=str(root), TMPDIR=str(root), LANG="C", LC_ALL="C",
               PYTHONUTF8="1", GOPROXY="off", GOTOOLCHAIN="local", GOENV="off", GOCACHE=str(root / ".gocache"))
    check()
    process = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + TIMEOUT
    data = bytearray()
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                check()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Native check timed out.")
                if not selector.get_map():
                    if process.poll() is not None:
                        break
                    time.sleep(.05)
                elif selector.select(.1):
                    chunk = os.read(process.stdout.fileno(), 8192)
                    if not chunk:
                        selector.unregister(process.stdout)
                    data.extend(chunk)
                    if len(data) > OUTPUT_LIMIT:
                        raise RuntimeError("Native check exceeded the output limit.")
        return process.returncode, data.decode("utf-8", "replace")
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.stdout.close()
        process.wait()


def decline(manager, review):
    draft = manager.pending
    if review and draft and review.key == draft.token:
        report = evidence(draft)
        report.reset(review.path, "native")
        report.record("runtime", "native", "Blocked", review.path, "Approval declined")
    return "Native execution declined. " + MANUAL


def execute(manager, review, check=lambda: None, *, measurements=False):
    check()
    files = dict(_files(manager, review.key))
    if (time.monotonic() > review.expires or _digest(files) != review.digest
            or _plan(review.path, review.args) != review.commands):
        raise ValueError("Native review expired or changed. Review the files and command again.")
    draft = manager.pending
    report = evidence(draft) if draft and draft.token == review.key else Evidence(files, ())
    report.reset(review.path, "native")
    report.details("native", review.path, f"{platform.system()} {platform.release()} {platform.machine()}")
    if review.path.endswith(".py"):
        report.details("native", review.path, "Python " + platform.python_version())
    review.root.mkdir(mode=0o700)
    try:
        _write(review.root, files)
        lines = [f"Native · {platform.system()} {platform.machine()} · {review.path}", review.digest]
        for phase, cmd in review.commands:
            report.details("native", review.path, shlex.join(cmd))
            stage = "runtime" if phase == "Execute" else "compile"
            report.record(stage, "native", "Blocked", review.path, "Interrupted or unavailable")
            try:
                code, output = _run(cmd, review.root, check)
            except RuntimeError:
                report.record(stage, "native", "Failed", review.path, "Execution limit exceeded")
                raise
            report.record(stage, "native", "Failed" if code else "Passed", review.path)
            lines.extend([f"{phase} · exit {code}", output.rstrip()])
            if measurements:
                if code:
                    return {"status": "Failed", "reason": f"Probe exited with code {code}"}
                return _measurements(output)
            if code:
                return "\n".join([*lines, "Native check failed.", MANUAL])
        if is_probe(review.path):
            lines.append(report.output(review.path, "native", output))
            if report.rows["output", "native", review.path]["status"] != "Passed":
                return "\n".join([*lines, "Incomplete hardware report. Treat missing measurements as unknown.", MANUAL])
        return "\n".join([*lines, "Native execution completed."])
    finally:
        shutil.rmtree(review.root)


PROBE = "scripts/hardware_probe.py"


def _measurements(output):
    """Only pass known hardware fields to inference, never raw process output."""
    from .validation import hardware_output

    status, reason = hardware_output(output)
    if status == "Failed":
        return {"status": status, "reason": reason}
    data = json.loads(output)

    def fields(row, keys):
        result = {}
        for key in keys:
            value = row.get(key)
            if isinstance(value, str) and len(value) <= 160 and value.isprintable():
                result[key] = value
            elif type(value) in (int, float) and 0 <= value < 2**53:
                result[key] = value
        return result

    return {"status": status, "reason": reason, "units": "GiB",
            "os": fields(data["os"], ("system", "release", "machine")),
            "cpu": fields(data["cpu"], ("model", "cores")),
            "ram": fields(data["ram"], ("total_gb", "available_gb")),
            "disk": fields(data["disk"], ("free_gb",)),
            "gpu": [fields(gpu, ("vendor", "model", "memory_type", "vram_gb"))
                    for gpu in (data.get("gpu") or [])[:16]]}


def advisor(manager, selection, approve, check, notify):
    """One explicit Advisor invocation. The model supplies neither code nor consent."""
    unavailable = {"status": "Unavailable"}
    if not approve or selection.skill.path != manager.root / "llm-deployment-advisor" / "SKILL.md":
        return unavailable
    try:
        check()
        from .resources import _listed

        if not _listed(Path(PROBE), selection.skill.load()):
            return unavailable
        review = prepare(manager, "@llm-deployment-advisor", PROBE)
        disclosure = ("Approve one native probe and share OS, CPU, RAM, GPU and free disk measurements "
                      "with the active model for this request. The model may be remote and may quote "
                      "measurements in saved answers. Decline to use manual specifications.\n\n")
        if not approve(replace(review, text=disclosure + review.text)):
            notify("Native probe declined or expired. Continuing without automatic measurements.")
            return {"status": "Declined"}
        check()
        notify("Running the reviewed hardware probe on the Inquiry Loop host.")
        result = execute(manager, review, check, measurements=True)
        label = "Partial measurements" if result["status"] == "Blocked" else result["status"]
        notify("Native hardware probe · " + label + " · " + result["reason"])
        return result
    except (ValueError, OSError, RuntimeError) as exc:
        notify(f"Native probe unavailable. {exc}")
        return unavailable
