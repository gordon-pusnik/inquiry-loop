"""Run development commands in a short-lived, offline Docker container."""

import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile
from threading import Event, Thread
import time
from uuid import uuid4


_MISSING_ARGS = object()
PROGRAMS = frozenset({"python3", "cc", "gcc", "c++", "g++", "rustc", "cargo", "go", "make"})
DEVELOPMENT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_workspace",
        "description": "Run Python scripts and tests with python3, or use cc, c++, gcc, g++, rustc, cargo, go, make, or a built executable such as ./hello "
                       "inside an offline workspace copy. Pass arguments individually. Omit args for commands without arguments. Build outputs remain "
                       "available inside this request. Use write_file to save source edits.",
        "parameters": {
            "type": "object",
            "properties": {
                "program": {"type": "string"},
                "args": {"type": "array", "items": {"type": "string"}},
                "cwd": {"type": "string", "description": "Workspace-relative directory. Defaults to ."},
            },
            "required": ["program"],
            "additionalProperties": False,
        },
    },
}
SKIP_DIRECTORIES = {".venv", "__pycache__", "node_modules", "target", ".pytest_cache"}
SNAPSHOT_LIMIT = 128 * 1024 ** 2
FILE_LIMIT = 20_000
COMMAND_TIMEOUT = 60


def add_development_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--dev-image", help="Local Docker image for Code tools (default: INQUIRY_DEV_IMAGE)")
    options.add_argument("--no-dev-image", dest="dev_image", action="store_const", const="",
                         help="Disable development tools for this launch")


def configured_image(override=None):
    """Resolve before creating the first model or selecting its tool schemas."""
    from inquiry_loop.paths import ENV_FILE

    value = override
    if value is None:
        value = os.environ.get("INQUIRY_DEV_IMAGE")
    if value is None and ENV_FILE.is_file():
        from dotenv import dotenv_values
        value = dotenv_values(ENV_FILE).get("INQUIRY_DEV_IMAGE")
    return (value or "").strip() or None


def development_status(image):
    return f"Enabled for Code ({image})" if image else "Disabled"


def unittest_scope(request, args, result):
    """Return evidence and a review hint for standard unittest discovery."""
    argv = args.get("args")
    if (args.get("program") != "python3" or not isinstance(argv, list)
            or argv[:3] != ["-m", "unittest", "discover"] or "error" in result
            or result.get("timed_out") or result.get("output_limit_exceeded")):
        return None
    output = str(result.get("stderr", "")) + "\n" + str(result.get("stdout", ""))
    counts = re.findall(r"^Ran (\d+) tests? in ", output, re.MULTILINE)
    if not counts:
        return None
    command = shlex.join(argv)
    cwd = args.get("cwd", ".")
    summary = f"Test discovery in `{cwd}` ran {counts[-1]} tests with `python3 {command}` (exit {result.get('exit_code')})."
    # unittest counts synthetic _FailedTest instances in its "Ran N tests" line.
    loader_errors = len(re.findall(r"^ERROR: .*\(unittest\.loader\._FailedTest\.", output, re.MULTILINE))
    if loader_errors:
        summary = (f"Test discovery in `{cwd}` reported {loader_errors} loader errors among "
                   f"{counts[-1]} results with `python3 {command}` (exit {result.get('exit_code')}).")
        if str(loader_errors) == counts[-1]:
            summary += " No actual test cases ran."
        return summary, ("Inspect the failing test files and implementation before correcting imports or syntax. "
                         "Rerun discovery after fixing the errors. Loader errors are not executed test cases.")
    if counts[-1] == "0":
        return summary, "No tests ran. Check the discovery path and pattern before claiming success."
    # A named suite may live in a shared test folder. Ask for evidence instead
    # of guessing its location or rewriting the user's command.
    match = re.search(r"\b([\w.-]+)\s+test\s+suite\b", request, re.I)
    if match:
        name = match[1].casefold()
        generic = {"a", "the", "this", "my", "our", "unit", "integration", "existing", "new", "full", "entire"}
        if name not in generic and name not in f"{cwd} {command} {output}".casefold():
            return summary, ("The discovery command and output do not identify the requested suite. "
                             "Inspect the test files and run the requested suite with -v before claiming it passed.")
    return summary, ""


def _validate_args(args):
    if (not isinstance(args, list) or len(args) > 128
            or any(not isinstance(arg, str) or len(arg) > 8192 or "\x00" in arg for arg in args)):
        raise ValueError("Pass arguments as a list of at most 128 strings.")


def _relative(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Use a workspace-relative path.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Use a workspace-relative path.")
    return path


def _windows_walk(folder, check_cancelled):
    """Keep parents pinned during traversal. The caller prunes dirs before recursion."""
    from inquiry_loop.windows_workspace import pin

    with pin(folder) as current:
        dirs, files = [], []
        with os.scandir(current) as entries:
            for entry in entries:
                check_cancelled()
                info = entry.stat(follow_symlinks=False)
                if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    dirs.append(entry.name)
                elif stat.S_ISREG(info.st_mode):
                    files.append(entry.name)
        yield current, dirs, files, None
        for name in dirs:
            yield from _windows_walk(current / name, check_cancelled)


def _snapshot_file(directory, dir_fd, name):
    if os.name == "nt":
        from inquiry_loop.windows_workspace import regular
        return regular(directory / name)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    return os.fdopen(fd, "rb")


def _workspace_archive(root, output, excluded, check_cancelled):
    total, count = 0, 0
    with tarfile.open(fileobj=output, mode="w") as archive:
        folders = (_windows_walk(root, check_cancelled) if os.name == "nt"
                   else os.fwalk(root, follow_symlinks=False))
        for directory, dirs, files, dir_fd in folders:
            relative = Path(directory).relative_to(root)
            dirs[:] = [name for name in dirs if (name.casefold() if os.name == "nt" else name) not in SKIP_DIRECTORIES
                       and not excluded(relative / name)]
            check_cancelled()
            if relative.parts:
                member = tarfile.TarInfo(relative.as_posix())
                member.type, member.mode = tarfile.DIRTYPE, 0o755
                archive.addfile(member)
            count += 1
            for name in files:
                check_cancelled()
                path = relative / name
                if excluded(path):
                    continue
                info = ((directory / name).lstat() if os.name == "nt"
                        else os.stat(name, dir_fd=dir_fd, follow_symlinks=False))
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    continue
                with _snapshot_file(directory, dir_fd, name) as file:
                    info = os.fstat(file.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        continue
                    total += info.st_size
                    count += 1
                    if total > SNAPSHOT_LIMIT or count > FILE_LIMIT:
                        raise ValueError("The workspace copy exceeds the development runner's size limit.")
                    member = tarfile.TarInfo(path.as_posix())
                    member.size, member.mode = info.st_size, 0o644 | (info.st_mode & 0o111)
                    archive.addfile(member, file)
            if count > FILE_LIMIT:
                raise ValueError("The workspace copy contains too many entries.")
    output.seek(0)


class DevelopmentRunner:
    def __init__(self, root, image, *, excluded, check_cancelled):
        self.root = root
        self.image = image
        self.excluded = excluded
        self.check_cancelled = check_cancelled
        self.container = None
        self.docker = None
        self.dirty = True

    def _command(self, arguments, *, stdin=None, timeout=COMMAND_TIMEOUT, check=True):
        if check:
            self.check_cancelled()
        deadline = time.monotonic() + timeout
        output = {"stdout": bytearray(), "stderr": bytearray()}
        exceeded = Event()
        timed_out = False
        env = {"PATH": os.defpath}
        options = {}
        if os.name == "nt":
            env = {key: os.environ[key] for key in ("SystemRoot", "USERPROFILE", "TEMP", "TMP")
                   if key in os.environ}
            options["creationflags"] = subprocess.CREATE_NO_WINDOW

        # Windows selectors cannot wait on subprocess pipes. Drain both streams
        # independently so either can fill without blocking Stop or the deadline.
        def drain(stream, buffer):
            while chunk := stream.read1(8192):
                room = 8000 - len(buffer)
                buffer.extend(chunk[:room])
                if len(chunk) > room:
                    exceeded.set()
                    return

        with subprocess.Popen(
            [*self.docker, *arguments], stdin=stdin if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, **options,
        ) as process:
            readers = [Thread(target=drain, args=(getattr(process, name), buffer), daemon=True)
                       for name, buffer in output.items()]
            try:
                for reader in readers:
                    reader.start()
                while process.poll() is None and not exceeded.is_set():
                    if check:
                        self.check_cancelled()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    try:
                        process.wait(timeout=min(remaining, 0.1))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
                for reader in readers:
                    if reader.ident is not None:
                        reader.join()
        return {**{name: value.decode("utf-8", "replace") for name, value in output.items()},
                "exit_code": process.returncode, "timed_out": timed_out, "output_limit_exceeded": exceeded.is_set()}

    def _setup(self, arguments, *, stdin=None):
        result = self._command(arguments, stdin=stdin)
        if result["exit_code"] or result["timed_out"] or result["output_limit_exceeded"]:
            detail = result["stderr"].strip()
            raise RuntimeError(f"Could not initialize the development runner. {detail}".strip())

    def _connect(self):
        if os.name == "nt":
            # Do not search the current project or honor remote Docker contexts.
            candidates = (Path(part) / "docker.exe" for part in os.get_exec_path() if os.path.isabs(part))
            binary = next((str(path) for path in candidates if path.is_file()
                           and not path.resolve().is_relative_to(self.root)), None)
            endpoint = "npipe:////./pipe/dockerDesktopLinuxEngine"
        else:
            binary = shutil.which("docker")
            socket = Path("/var/run/docker.sock")
            desktop_socket = Path.home() / ".docker/run/docker.sock"
            if not socket.is_socket() and desktop_socket.is_socket():
                socket = desktop_socket
            endpoint = f"unix://{socket}"
        if binary is None:
            raise RuntimeError("The development runner requires the Docker CLI and a running local Docker engine.")
        self.docker = [binary, "--host", endpoint]

    def check_image(self):
        """Resolve a local image without pulling or running its entrypoint."""
        self._connect()
        result = self._command(["image", "inspect", "--format", "{{.Id}}", "--", self.image], timeout=10)
        if result["timed_out"]:
            raise RuntimeError("Docker readiness check timed out.")
        if result["exit_code"] or result["output_limit_exceeded"]:
            reason = result["stderr"].strip()
            if "no such" in reason.lower():
                raise RuntimeError(f"Missing local Docker image {self.image}. Build it first.")
            raise RuntimeError(f"Docker engine unavailable. {reason}")
        identity = result["stdout"].strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", identity):
            raise RuntimeError("Could not identify the local Docker image.")
        self.image = identity
        return identity

    def _start(self):
        self._connect()
        self.container = f"inquiry-loop-dev-{uuid4().hex}"
        self._setup([
            "create", "--name", self.container, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--no-healthcheck",
            "--user", "65534:65534", "--init", "--pids-limit", "128",
            "--cpus", "2", "--memory", "1g", "--memory-swap", "1g", "--log-driver", "none",
            "--tmpfs", "/workspace:rw,exec,nosuid,nodev,size=512m,mode=1777",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,mode=1777",
            "--env", "CARGO_HOME=/tmp/cargo", "--env", "CARGO_NET_OFFLINE=true",
            # Go runs temporary test binaries on the executable workspace mount.
            "--env", "GOTMPDIR=/workspace", "--env", "GOTOOLCHAIN=local",
            "--workdir", "/workspace", "--entrypoint", "/bin/sleep", "--", self.image, "infinity",
        ])
        self._setup(["start", self.container])

    def run(self, program, args=_MISSING_ARGS, cwd="."):
        if args is _MISSING_ARGS:
            args = []
        directory = _relative(cwd)
        if not isinstance(program, str) or program not in PROGRAMS:
            if not isinstance(program, str) or not program.startswith("./") or _relative(program) == PurePosixPath("."):
                raise ValueError("Choose an approved development tool or a relative executable such as ./hello.")
        _validate_args(args)
        return self._execute(directory, program, args)

    def run_skill(self, source, args):
        """Feed the validated helper to container Python without mounting a skill directory."""
        _validate_args(args)
        with tempfile.TemporaryFile() as script:
            script.write(source.encode("utf-8"))
            script.seek(0)
            return self._execute(PurePosixPath("."), "python3", ["-I", "-", *args], stdin=script)

    def _execute(self, directory, program, args, *, stdin=None):
        try:
            if self.dirty:
                with tempfile.TemporaryFile() as archive:
                    _workspace_archive(self.root, archive, self.excluded, self.check_cancelled)
                    if self.container is None:
                        self._start()
                    self._setup(["exec", "-i", self.container, "tar", "-xf", "-", "-C", "/workspace"], stdin=archive)
                self.dirty = False
            command = ["exec", "--workdir", str(PurePosixPath("/workspace") / directory),
                       self.container, program, *args]
            if stdin is not None:
                command.insert(1, "-i")
                result = self._command(command, stdin=stdin)
            else:
                result = self._command(command)
            if result["timed_out"] or result["output_limit_exceeded"]:
                removed = self.close()
                # A startup banner alone cannot prove the command was stopped.
                if (removed and result["timed_out"] and not result["output_limit_exceeded"]
                        and program == "go" and args[:1] == ["run"]
                        and re.search(r"(?i)\bservers? (?:are running|started|listening)\b",
                                      result["stdout"])
                        and re.search(r"(?i)press ctrl\s*\+\s*c to (?:stop|quit|exit)", result["stdout"])):
                    result = {**result, "server_stopped": True,
                              "guidance": "Server timed out and its temporary container was removed. "
                              "Use the captured diagnostics to inspect files and make requested fixes. "
                              "Commands are disabled for the rest of this request. Report any unverified changes."}
            return result
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.container is not None:
            name, self.container = self.container, None
            self.dirty = True
            cleanup = self._command(["rm", "-fv", name], check=False, timeout=10)
            return (cleanup.get("exit_code") == 0 and cleanup.get("timed_out") is False
                    and cleanup.get("output_limit_exceeded") is False)
        return False
