"""Check an explicitly selected source in a disposable copy of a reviewed skill."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import platform
import shlex
from tempfile import TemporaryDirectory

from inquiry_loop.development import DevelopmentRunner, SKIP_DIRECTORIES


# Output paths start with a dot, which the package validator forbids in inputs.
OUTPUT = "./.skill-check"
TOOLS = {".py": ("Python", "python3"), ".rs": ("Rust", "rustc"),
         ".c": ("C", "gcc"), ".cc": ("C++", "g++"), ".cpp": ("C++", "g++"),
         ".cxx": ("C++", "g++"), ".go": ("Go", "go")}


def sources(files):
    return sorted(path for path in files
                  if path.startswith(("scripts/", "tests/")) and PurePosixPath(path).suffix in TOOLS)


# Run only the selected test module, including modules without unittest.main().
_UNITTEST = """import importlib.util, sys, unittest
spec = importlib.util.spec_from_file_location("skill_tests", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
result = unittest.TextTestRunner().run(suite)
if not result.testsRun or result.testsRun == len(result.skipped):
    sys.exit("No tests executed")
sys.exit(0 if result.wasSuccessful() else 1)
"""


def _commands(path):
    language, tool = TOOLS[PurePosixPath(path).suffix]
    yield "Toolchain", [tool, "version" if tool == "go" else "--version"]
    if language == "Python":
        yield "Compile", [tool, "-I", "-m", "py_compile", path]
        if path.startswith("tests/") and PurePosixPath(path).name.startswith("test"):
            yield "Execute", [tool, "-I", "-B", "-c", _UNITTEST, path]
        else:
            yield "Execute", [tool, "-I", "-B", path]
        return
    if language == "Rust":
        args = ["--edition=2021", "--crate-name", "skill_check", path]
    elif language == "Go":
        args = ["build", "-buildvcs=false", "-o", OUTPUT, path]
    else:
        args = ["-std=c17" if language == "C" else "-std=c++17", path]
    if language != "Go":
        args.extend(["-o", OUTPUT])
    yield "Compile", [tool, *args]
    yield "Execute", [OUTPUT]


def _digest(files):
    return sha256(json.dumps([(name, sha256(data).hexdigest()) for name, data in sorted(files.items())],
                             separators=(",", ":")).encode()).hexdigest()


def verify(files, path, image, check_cancelled=lambda: None, *, report=None):
    from .validation import Evidence, is_probe
    from .management import _validate, _write

    if path not in sources(files):
        raise ValueError("Choose a listed source under scripts/ or tests/.")
    check_cancelled()
    _validate(files)
    report = report or Evidence(files, ())
    report.reset(path, "docker")
    language, _ = TOOLS[PurePosixPath(path).suffix]
    lines = [f"{language} · {path}", f"Package SHA-256 · {_digest(files)}", "Package validation · Passed"]
    if language == "Python":
        try:
            # Compile UTF-8 text only. Do not execute the draft or load its imports here.
            compile(files[path].decode("utf-8-sig"), path, "exec", dont_inherit=True)
        except (SyntaxError, RecursionError, ValueError) as exc:
            report.record("syntax", "local", "Failed", path, "Invalid Python source")
            return "\n".join([*lines, f"Python syntax · Failed · {exc}", "Execution · Untested"])
        report.record("syntax", "local", "Passed", path)
        lines.append(f"Python syntax · Passed · local Python {platform.python_version()}")
    lines.append("Execution environment · Offline Linux container (not host hardware)")
    if not image:
        report.record("compile", "docker", "Blocked", path, "No development image configured")
        return "\n".join([*lines, "Blocked · Configure --dev-image or INQUIRY_DEV_IMAGE."])
    if any(SKIP_DIRECTORIES.intersection(PurePosixPath(p).parts[:-1]) for p in files):
        report.record("compile", "docker", "Blocked", path, "Excluded directory in package")
        return "\n".join([*lines, "Blocked · Remove build and cache directories from the package."])
    try:
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            _write(root, files)
            with closing(DevelopmentRunner(root, image, excluded=lambda _: False,
                                           check_cancelled=check_cancelled)) as runner:
                lines.append(f"Image · {image} · {runner.check_image()}")
                report.details("docker", path, lines[-1])
                for phase, command in _commands(path):
                    check_cancelled()
                    result = runner.run(command[0], command[1:])
                    display = ["python3", "-I", "-B", "<unittest loader>", path] if _UNITTEST in command else command
                    lines.append(f"{phase} · {shlex.join(display)}")
                    report.details("docker", path, lines[-1])
                    if phase == "Toolchain" and not result["exit_code"]:
                        version = (result["stdout"] or result["stderr"]).partition("\n")[0]
                        report.details("docker", path, version[:160])
                    if result["timed_out"]:
                        status = "Failed · Timeout"
                    elif result["output_limit_exceeded"]:
                        status = "Failed · Output limit exceeded"
                    elif result["exit_code"]:
                        status = ("Blocked · Toolchain unavailable" if phase == "Toolchain"
                                  else f"Failed · Exit {result['exit_code']}")
                    else:
                        status = "Passed"
                    lines.append(f"{phase} · {status}")
                    if phase != "Toolchain" or status != "Passed":
                        outcome, _, reason = status.partition(" · ")
                        report.record("runtime" if phase == "Execute" else "compile",
                                      "docker", outcome, path, reason)
                    if phase == "Execute" and status == "Passed" and is_probe(path):
                        lines.append(report.output(path, "docker", result["stdout"]))
                        status = report.rows["output", "docker", path]["status"]
                    for stream in ("stdout", "stderr"):
                        if result[stream]:
                            output = result[stream].rstrip().replace("\n", "\n  | ")
                            lines.append(f"{stream} · {output}")
                    if status != "Passed":
                        if phase != "Execute":
                            lines.append("Execution · Untested")
                        break
                lines.append(f"Result · {status}")
    except (RuntimeError, OSError) as exc:
        report.record("runtime", "docker", "Blocked", path, "Runner unavailable")
        lines.append(f"Blocked · {exc}")
    return "\n".join(lines)


def readiness(image):
    if not image:
        return "Blocked · Configure --dev-image or INQUIRY_DEV_IMAGE."
    try:
        with TemporaryDirectory() as temp:
            runner = DevelopmentRunner(Path(temp), image, excluded=lambda _: False, check_cancelled=lambda: None)
            return f"Docker ready · {image} · {runner.check_image()}\nToolchain checked before compilation."
    except (RuntimeError, OSError) as exc:
        return f"Blocked · {exc}"
