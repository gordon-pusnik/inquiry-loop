"""Filesystem and command tools for a browser-selected local workspace."""

from contextlib import ExitStack
import os
from pathlib import Path
import re
import shlex
import stat

from inquiry_loop import agent
from inquiry_loop.line_edits import LineEditor
from inquiry_loop.development import PROGRAMS, DevelopmentRunner
from inquiry_loop.response_types import RunContext
from inquiry_loop.workspace_files import database_path, mutation_tools, protected, session_file, inventory


_GIT_LOG_PRETTY = {"oneline", "short", "medium", "full", "fuller", "reference", "email", "raw"}
_GIT_LOG_FORMAT = re.compile(r"(?:[^%]|%(?:[%HhTtPpsbBnf]|[ac][nNeEdDrRtTiIs]))*")


def run_development_agent(request, model, *, root, image, db=None, context=None, **options):
    context = context if context is not None else RunContext()
    root = root.absolute() if os.name == "nt" else root.resolve()
    database = database_path(db)
    development = DevelopmentRunner(
        root, image, check_cancelled=context.check_cancelled,
        excluded=lambda path: protected(path.parts) or session_file(root / path, database),
    )
    tools = workspace_tools(root, db=db)
    tools["edit_lines"].development = development

    def mutating(tool):
        def run(*args, **kwargs):
            result = tool(*args, **kwargs)
            development.dirty = True
            return result
        return run

    tools["run_workspace"] = development.run
    for name in ("write_file", "delete_file", "move_file", "remove_dir"):
        tools[name] = mutating(tools[name])
    try:
        return agent.run_agent(request, model, context=context, tools=tools, workspace_root=root,
                               workspace_db=db, skill_runner=development, **options)
    finally:
        development.close()


def workspace_tools(root, *, db=None):
    root = root.absolute() if os.name == "nt" else root.resolve()
    database = database_path(db)

    revisions = {}

    def path_in_workspace(value):
        if os.name == "nt":
            from inquiry_loop.windows_workspace import relative_path
            relative = relative_path(root, value)
            if protected(relative.parts):
                raise ValueError("Path is reserved for service configuration or metadata.")
            target = root / relative
            if session_file(target, database):
                raise ValueError("Path is reserved for session storage.")
            return target
        path = root / value
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Path must stay inside the workspace.")
        if protected(path.relative_to(root).parts) or protected(resolved.relative_to(root).parts):
            raise ValueError("Path is reserved for service configuration or metadata.")
        if session_file(resolved, database):
            raise ValueError("Path is reserved for session storage.")
        return resolved

    def invoke(tool, path=".", **kwargs):
        target = path_in_workspace(path)
        if os.name == "nt":
            from inquiry_loop.windows_workspace import WorkspaceLinkError, pin, regular, write_file
            if tool == "list_dir":
                with pin(target):
                    listing = agent.TOOLS["list_dir"](str(target))
                    return {"path": str(target), "entries": [
                        name for name in listing["entries"]
                        if not protected((name,)) and not session_file(target / name, database)]}
            if target == root:
                raise ValueError("Expected a regular workspace file.")
            if tool == "write_file":
                result = write_file(target, expected=revisions.get(target), **kwargs)
                revisions.pop(target, None)
                return result
            try:
                with regular(target):
                    result = agent.TOOLS[tool](str(target), **kwargs)
                    if tool == "read_file":
                        revisions[target] = result["revision"]
                    return result
            except WorkspaceLinkError as exc:
                raise ValueError(str(exc)) from exc
        if tool == "list_dir":
            return {"path": str(target), "entries": sorted(
                name for name in os.listdir(target) if not protected((name,)))}
        try:
            info = target.stat()
        except FileNotFoundError:
            if tool != "write_file":
                raise
        else:
            if not stat.S_ISREG(info.st_mode) or (tool == "write_file" and info.st_nlink != 1):
                raise ValueError("This action requires a regular workspace file.")
        return agent.TOOLS[tool](str(target), **kwargs)

    def prepare_shell(command, stack):
        if os.name == "nt":
            from inquiry_loop.windows_workspace import pin, regular
            lexer = shlex.shlex(command, posix=True)
            lexer.whitespace_split = True
            lexer.escape = lexer.commenters = ""
            argv = list(lexer)
        else:
            argv = shlex.split(command)
        if not argv:
            raise ValueError("Enter a supported command.")
        name, *args = argv
        if name in PROGRAMS or name == "python" or name.startswith("./"):
            if "run_workspace" in tools:
                raise ValueError(
                    "run_shell cannot execute workspace code. Use run_workspace with program and separate args. "
                    'For Python use {"program":"python3","args":["path/script.py"]}.')
            raise ValueError("run_shell cannot execute workspace code. Development tools are disabled.")
        environment = {"PATH": os.defpath, "LANG": "en_US.UTF-8"}
        if name == "git":
            git_dir = root / ".git"
            if os.name == "nt":
                environment["SystemRoot"] = os.environ["SystemRoot"]
                environment["PATH"] = os.path.join(environment["SystemRoot"], "System32")
                try:
                    stack.enter_context(pin(git_dir))
                    stack.enter_context(regular(git_dir / "config"))
                except OSError as exc:
                    raise ValueError("Select the root of a standalone Git repository.") from exc
            if not git_dir.is_dir() or git_dir.is_symlink() or (git_dir / "config").is_symlink():
                raise ValueError("Select the root of a local Git repository.")
            if not args or args[0] not in {"status", "log", "diff", "show"}:
                raise ValueError("Browser Git tools support status, log, diff, and show.")
            operation, *flags = args
            allowed = {"status": {"--short", "--branch", "--porcelain", "-s", "-b"},
                       "log": {"--oneline", "--all", "--stat", "--name-only"},
                       "diff": {"--stat", "--cached", "--staged", "--name-only"},
                       "show": {"--stat", "--name-only", "--oneline"}}[operation]

            def valid_flag(value):
                if operation == "log":
                    if value.startswith("--pretty="):
                        return value.partition("=")[2] in _GIT_LOG_PRETTY
                    if value.startswith("--format="):
                        return _GIT_LOG_FORMAT.fullmatch(value.partition("=")[2])
                return value in allowed or re.fullmatch(r"-[1-9][0-9]?|[0-9a-f]{4,40}|HEAD[~^]?[0-9]*", value)

            paths = []
            directory_diff = False
            if operation == "diff":
                if "--" in flags:
                    split = flags.index("--")
                    flags, paths = flags[:split], flags[split + 1:]
                else:
                    split = next((i for i, flag in enumerate(flags) if not valid_flag(flag)), len(flags))
                    flags, paths = flags[:split], flags[split:]
                    if any(path.startswith("-") for path in paths):
                        raise ValueError("Use supported Git options and put paths beginning with '-' after '--'.")
                relative_paths = []
                for path in paths:
                    if not path or ".." in Path(path).parts:
                        raise ValueError("Use literal paths inside the workspace.")
                    target = path_in_workspace(path)
                    if os.name == "nt":
                        try:
                            stack.enter_context(pin(target.parent))
                            if stat.S_ISDIR(target.lstat().st_mode):
                                stack.enter_context(pin(target))
                                directory_diff = True
                            else:
                                stack.enter_context(regular(target))
                        except FileNotFoundError:
                            pass  # A deleted tracked file is a valid diff target.
                        except OSError as exc:
                            raise ValueError("Use literal paths inside the workspace.") from exc
                    # Preserve the file's Git name, even when it is a symlink.
                    relative_paths.append("./" + (root / path).relative_to(root).as_posix())
                paths = relative_paths
                environment["GIT_LITERAL_PATHSPECS"] = "1"
            if any(not valid_flag(flag) for flag in flags):
                raise ValueError("Use supported Git options and commit IDs.")
            if operation == "log":
                # Force literal formatting instead of resolving a repo-configured pretty alias.
                flags = ["--format=tformat:" + flag.partition("=")[2] if flag.startswith("--format=") else flag
                         for flag in flags]
            environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                               GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
            git = ["--git-dir", str(git_dir), "--work-tree", str(root)]
            config = agent.run_shell(shlex.join(["git", *git, "config", "--local", "--no-includes",
                                                 "--name-only", "--list"]), cwd=root, env=environment)
            if config["exit_code"] or config["output_limit_exceeded"] or any(
                key.casefold().startswith(("filter.", "include.", "includeif.", "extensions.worktreeconfig"))
                for key in config["stdout"].splitlines()
            ):
                raise ValueError("Browser Git requires a standalone repository without config includes or filters.")
            args = [*git, "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                    "-c", "core.pager=cat", operation, *flags]
            if operation in {"diff", "show", "log"}:
                args.extend(["--no-ext-diff", "--no-textconv"])
            if operation == "diff":
                if os.name == "nt" and (not paths or directory_diff):
                    # Freeze the list of changed files before requesting a patch.
                    # A directory pathspec must not bypass per-file protections.
                    probe = [flag for flag in args if flag not in ("--stat", "--name-only")]
                    probe.extend(["--name-only", "--no-renames", "-z", "--", *paths])
                    result = agent.run_shell(shlex.join(["git", *probe]), cwd=root, env=environment)
                    if result["exit_code"] or result["output_limit_exceeded"] or result["timed_out"]:
                        raise ValueError("Cannot check this diff safely. Specify a file with git diff -- FILE.")
                    paths = []
                    for changed in result["stdout"].split("\0"):
                        if not changed:
                            continue
                        target = path_in_workspace(changed)
                        try:
                            stack.enter_context(regular(target))
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            raise ValueError("Git diff requires regular files inside the workspace.") from exc
                        paths.append("./" + changed)
                    if not paths:
                        return None, result
                args.extend(["--", *paths])
            elif os.name == "nt" and operation in {"status", "show", "log"}:
                args.extend(["--", ":(exclude,icase,glob)**/.env", ":(exclude,icase,glob)**/.env.*",
                             ":(exclude,icase,glob)**/.agent/**"])
                if database and database.is_relative_to(root):
                    db_name = database.relative_to(root).as_posix()
                    args.extend([":(exclude,icase,literal)" + db_name + suffix
                                 for suffix in ("", "-wal", "-shm", "-journal", ".locks")])
        elif name == "ls":
            args = [arg if arg in {"-l", "-a", "-la", "-al", "-1"}
                    else str(path_in_workspace(arg)) for arg in args]
        elif name in {"cat", "wc", "head", "tail", "mkdir"}:
            options = []
            if name == "mkdir" and args[:1] == ["-p"]:
                options, args = ["-p"], args[1:]
            if name in {"head", "tail"} and args:
                if args[0] == "-n":
                    if len(args) < 2 or not re.fullmatch(r"[0-9]+", args[1]):
                        raise ValueError("Use a positive line count with -n.")
                    options, args = args[:2], args[2:]
                elif count := re.fullmatch(r"-(?:n)?([0-9]+)", args[0]):
                    options, args = ["-n", count[1]], args[1:]
                if options and not options[1].strip("0"):
                    raise ValueError("Use a positive line count.")
                if args and args[0] == "--":
                    args = args[1:]
            paths = [path_in_workspace(arg) for arg in args]
            if os.name != "nt" and name != "mkdir" and any(not path.is_file() for path in paths):
                raise ValueError("Use regular workspace files for this command.")
            args = [*options, *(str(path) for path in paths)]
        elif name not in {"pwd", "echo", "date"} or (args and name != "echo"):
            raise ValueError("Use the supported workspace commands or file tools.")
        return shlex.join([name, *args]), environment

    def run_shell(command):
        with ExitStack() as stack:
            try:
                prepared, environment = prepare_shell(command, stack)
                if prepared is None:
                    return environment
                if os.name == "nt":
                    from inquiry_loop.windows_workspace import shell
                    argv = shlex.split(prepared)
                    if argv[0] != "git":
                        return shell(root, argv, tools["list_dir"])
            except ValueError as exc:
                raise agent.ShellRejected(str(exc)) from exc
            return agent.run_shell(prepared, cwd=root, env=environment)

    tools = {
        "list_tree": lambda path=".": inventory(root, path, db),
        "list_dir": lambda path=".": invoke("list_dir", path),
        "read_file": lambda path, offset=0, limit=agent.FILE_PREVIEW_LIMIT, numbered=False:
            invoke("read_file", path, offset=offset, limit=limit, numbered=numbered),
        "read_file_image": lambda path, max_dimension=1024:
            invoke("read_file_image", path, max_dimension=max_dimension),
        "search_file": lambda path, query, max_results=10:
            invoke("search_file", path, query=query, max_results=max_results),
        "write_file": lambda path, content, old_text=None:
            invoke("write_file", path, content=content, old_text=old_text),
        **mutation_tools(root, db, revisions=revisions),
        "run_shell": run_shell,
        "search_web": agent.search_web,
    }
    tools.update(LineEditor(root, db, revisions=revisions).bind(tools))
    return tools
