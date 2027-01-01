"""Command-line entry point and interactive session commands."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import sys
from functools import partial
from pathlib import Path
import shlex
import sqlite3
import time

from inquiry_loop.cli_stop import RequestStop
from inquiry_loop.cancellation import RequestCancelled
from inquiry_loop.connectors import HELP as CONNECTOR_HELP, configured_registry
from inquiry_loop.skills.manual import HELP as SKILL_HELP, ManualSkills
from inquiry_loop.actions import (
    _evidence_threshold, _hub_models, _legacy_model_identity, _model_identity,
    _research_settings, _research_workflow, _run_chat, _snapshot_root, _switch_model, model_entries,
    numbered_model, preview_model_deletion,
)
from inquiry_loop.startup import add_backend_option, startup_backend
from inquiry_loop.agent import MAX_STEPS, create_model, run_agent
from inquiry_loop.workspace_instructions import read_workspace_instructions
from inquiry_loop.dashboard import snapshot
from inquiry_loop.development import add_development_options, configured_image, development_status
from inquiry_loop import monitor
from inquiry_loop.backends.stub_eng import StubModel
from inquiry_loop.interactive_models import InteractiveModels, close_model, effort_options
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.attachments import clipboard_image, file_image
from inquiry_loop.response_types import RunContext, RunStatus, accepts_images
from inquiry_loop.token_budget import configured_max_steps, load_recovery_settings, recovery_status
from inquiry_loop.session_store import DEFAULT_DB, SessionRunner, SessionStore


def _approve_probe(review):
    _print_skill(review.text)
    confirmation = "RUN " + review.token[:8]
    try:
        return input(f"Type {confirmation} to run once and share measurements, or Enter to decline: ") == confirmation
    except EOFError:
        return False


def _native_check(skills, args, mode):
    from inquiry_loop.skills import native

    if mode != "code" or len(args) < 2:
        raise ValueError("In Code use /skill native TOKEN|@NAME PATH [ARGS...]")
    review = native.prepare(skills.manager, args[0], args[1], args[2:])
    _print_skill(review.text)
    confirmation = "RUN " + review.token[:8]
    if input(f"Type {confirmation} to approve this one native run, or Enter to cancel: ") != confirmation:
        return native.decline(skills.manager, review)
    return native.execute(skills.manager, review)


def _print_skill(text):
    # External previews may contain terminal control sequences.
    print("".join(c if c.isprintable() or c in "\n\t" else "?" for c in text))


def _print_token_usage(metrics):
    if summary := metrics.token_summary():
        print(summary)


def _print_run_output(answer, evidence_checks, metrics, elapsed, backend):
    print(answer)
    if metrics.history_turns_omitted:
        count = metrics.history_turns_omitted
        turns = 'turn' if count == 1 else 'turns'
        print(f'\nContext: omitted {count} older conversation {turns} from the model prompt. '
              'Saved history was retained.')
    if evidence_checks:
        from inquiry_loop.research import format_evidence_check

        for judgment in evidence_checks:
            print(f"\n{format_evidence_check(judgment)}")
    _print_token_usage(metrics)
    print(metrics.summary(elapsed, backend))


def _research_evidence_label(settings):
    cutoff = settings.get('supported_cutoff', 'n/a')
    return f"{settings['evidence_check']}, threshold: {cutoff}"


def _print_recovery_status():
    status = recovery_status()
    print(f"Token recovery: {status['label']} · {status['detail']}")


def _print_model_status(models, mode, research_settings, runner=None, dev_image=None):
    print(f"Development tools: {development_status(dev_image)}")
    _, workspace_status = read_workspace_instructions(Path.cwd())
    print(f"Workspace instructions: {workspace_status}")
    _print_recovery_status()
    if models.model is None:
        print('No active model. Choose an engine with /model.')
        return
    model_path = getattr(models.model, 'model_path', None) if models.backend == 'llama' else None
    label = model_path or _model_identity(models.model, models.backend)
    print(f'Engine: {models.backend}\nModel: {label}')
    if models.backend in ('llama', 'mlx'):
        if snapshot := _snapshot_root(Path(label)):
            print(f'Revision: {snapshot.name}')
    mode_label = f"research ({_research_evidence_label(research_settings)})" if mode == 'research' else mode
    print(f'Mode: {mode_label}')
    _print_reasoning_effort(models)
    if runner and runner.sid and (through := runner.store.get_session(runner.sid)["compact_through"]):
        print(f"Manual compaction through turn {through}. Use /compact off to undo.")


def _print_reasoning_effort(models):
    effort = getattr(models.model, 'reasoning_effort', None) if models.effort_options else None
    print(f"Reasoning effort: {effort if effort in models.effort_options else 'unavailable'}")


def _list_models(arguments, *, strata_base_url=None, moe_base_url=None):
    entries = model_entries(arguments, strata_base_url=strata_base_url, moe_base_url=moe_base_url)
    for index, entry in enumerate(entries, 1):
        print(f'{index}. {entry.label}')
    if entries:
        print('Select a model with /model NUMBER.')
    else:
        print(f'No matching {arguments[0]} models found.')
    return entries


def _confirm_model_deletion(preview, retry=None):
    from inquiry_loop.providers.cache_delete import PartialDeletion, delete_cached_model

    details = preview.details()
    print(f"Delete {details['repo']} [{details['revision']}]")
    if retry is None:
        print(f"Estimated space reclaimed: {details['estimated_space']}")
    for name in retry.remaining if retry is not None else details['files']:
        print(f'  {name}')
    if input('Delete these cached files? [y/N] ').strip().lower() not in ('y', 'yes'):
        print('Model deletion cancelled.')
        return False, retry
    try:
        delete_cached_model(preview, retry=retry is not None)
    except PartialDeletion as exc:
        print(f'Error: {exc} Use /model delete retry.')
        return False, exc
    print(f"Deleted cached model {details['repo']} [{details['revision']}].")
    return True, None


def _require_image_support(model, mode):
    if mode == 'research':
        raise ValueError('Images are only available in Chat and Code, not Research.')
    if not accepts_images(model):
        raise ValueError('Select a vision-capable model before attaching an image.')


def run_interactive(model, initial_request: str = "", max_steps: int = MAX_STEPS,
                    runner: SessionRunner | None = None, *, backend: str, model_options=None, dev_image=None,
                    attachment=None, auto_skills=False, connectors=None) -> None:
    """Own the interactive models and keep traced sessions tied to their model."""
    factory = partial(create_model, development_tools=True) if dev_image else create_model
    models = InteractiveModels(factory, backend, model, model_options)
    endpoint_options = {key: value for key, value in (model_options or {}).items()
                      if backend in ('strata', 'moe') and key in ('model', 'base_url') and value is not None}
    try:
        models.restore_effort(runner)
        with ExitStack() as stack:
            _interactive_loop(models, initial_request, max_steps, runner, endpoint_options, dev_image,
                              attachment, stack=stack, auto_skills=auto_skills, connectors=connectors)
    finally:
        models.close()


def _interactive_loop(models, initial_request, max_steps, runner, endpoint_options, dev_image,
                      attachment=None, *, stack, auto_skills=False, connectors=None):
    connectors = connectors if connectors is not None else configured_registry()
    moe_options = endpoint_options if models.backend == 'moe' else {}
    strata_options = endpoint_options if models.backend == 'strata' else {}
    skills = ManualSkills(Path.cwd())
    skills.auto = auto_skills
    read_request = input
    if sys.stdin.isatty() and sys.stdout.isatty():
        from prompt_toolkit import PromptSession

        from prompt_toolkit.completion import Completer, Completion

        class SkillCompleter(Completer):
            def get_completions(self, document, complete_event):
                prefix = document.text_before_cursor
                if not skills.enabled or not prefix.startswith("$") or " " in prefix:
                    return
                for item in skills.choices(mode):
                    mention = "$" + item["key"]
                    if mention.startswith(prefix):
                        yield Completion(mention + " ", start_position=-len(prefix),
                                         display_meta=item["description"])

        # Bracketed paste inserts the entire clipboard before Enter submits it.
        read_request = PromptSession(completer=SkillCompleter()).prompt

    if sys.stdin.isatty():
        print("Press Esc during a request to stop it.")
    if runner is None:
        print("Interactive mode: /models, /model, /effort, /tool_calls, /chat, /code, /research, /search, /download, /new, /status, /help, /quit. Each task starts fresh (tracing disabled).")
    else:
        print("Interactive mode: /models, /model, /effort, /tool_calls, /chat, /code, /research, /search, /download, /new, /status, /compact, /sessions, /session delete ID|all, /resume ID, /stats [ID], /help, /quit.")
        if runner.sid:
            print(f"Resumed session {runner.sid}; enter a new request to continue. No tools were replayed.")
    if models.backend == "stub":  # Inference backends already loaded .env at initialization.
        load_recovery_settings()
    _print_recovery_status()
    print(SKILL_HELP)
    print('Images: /attach [PATH], /paste (macOS), /detach.')
    if attachment is not None:
        print(f'Attached for the next prompt: {attachment}')

    def discard_attachment():
        nonlocal attachment
        if attachment is not None:
            attachment = None
            print('Pending image removed.')

    pending = initial_request.strip()
    mode = runner.mode if runner is not None else 'code'
    research_settings = _research_settings('shadow')
    research_workflow = None
    show_tool_calls = True
    evidence_checks = []
    store = runner.store if runner is not None else None
    code_workflow = _code_workflow(dev_image, store.path if store is not None else None)
    runners = {(runner.backend, runner.model, mode): runner} if runner is not None else {}
    listed_models = []
    catalog_args = []
    partial_deletion = None

    def select_runner():
        if store is None or models.model is None:
            return None
        backend = models.backend
        identity = _model_identity(models.model, backend)
        key = (backend, identity, mode)
        if key not in runners:
            runners[key] = SessionRunner(store, backend, identity, mode=mode)
        models.restore_effort(runners[key])
        return runners[key]

    busy = False

    def current():
        return snapshot(models.backend, models.model, mode, busy, runner.sid if runner else None)

    stack.enter_context(monitor.publish("cli", current))
    try:
        while True:
            model_key = (models.backend, _model_identity(models.model, models.backend)) if models.model is not None else None
            skills.connect(runner, mode, model_key, _print_skill, store=store)
            request = pending
            pending = ""
            if not request:
                print()
                label = skills.status(mode)
                prompt = f"[{label}] You> " if mode in skills.pins or skills.auto or not skills.enabled else "You> "
                request = read_request(prompt).strip()
            if request.lower() in ("/quit", "/exit", "quit", "exit"):
                break
            if not request:
                continue
            if request.startswith('/'):
                command, *arguments = request.split()
                try:
                    if command == '/connectors':
                        if arguments == ["gmail", "connect"]:
                            print("Complete Gmail sign-in in the system browser. Ctrl+C cancels.", flush=True)
                        _print_skill(connectors.command(arguments))
                        continue
                    if command in ('/skills', '/skill'):
                        args = shlex.split(request)[1:]
                        if command == "/skill" and args[:1] == ["native"]:
                            result = _native_check(skills, args[1:], mode)
                        else:
                            result = skills.command(command, args, mode, model=models.model, image=dev_image)
                        _print_skill(result)
                        continue
                    if command == '/help' and not arguments:
                        print(SKILL_HELP)
                        print(CONNECTOR_HELP)
                        print('/models openai|strata|moe|mlx|llama [TERM]: list available or cached models')
                        print('/model NUMBER: select from the latest /models list')
                        print('/model openai|strata|moe [MODEL_ID], /model mlx|llama [PATH]: load a model or use the configured default')
                        print('/model delete NUMBER: preview and delete a cached MLX or GGUF model')
                        print('/model delete retry: finish the previous partial deletion')
                        print('/model unload: close the resident local model')
                        print('/effort [level]: OpenAI low|medium|high|max, Qwen4 off|low|high|xhigh')
                        print('/tool_calls on|off: show or hide tool activity in the terminal')
                        print('/search [--mlx|--gguf] TERM: find local models on Hugging Face')
                        print('/download OWNER/REPO [FILENAME]: cache a Hugging Face model or file')
                        print('/status: show the active engine, model, mode and development tools')
                        print('/attach [PATH]: attach an image for the next prompt or show the pending image')
                        print('/paste: attach an image from the macOS clipboard')
                        print('/detach: remove the pending image')
                        print('/chat: chat with optional connector reads')
                        print('/code: general agent with tools')
                        print('/research [off|shadow [threshold]|enforce [threshold]]: switch to research')
                        print('/new: start a fresh conversation in Code mode and save it on the first request')
                        print('/compact [off]: shorten older context for this session or undo manual compaction')
                        print('/sessions: list saved sessions')
                        print('/session ID rename "TITLE": rename a saved session')
                        print('/session delete ID|all: delete a saved session or all saved sessions')
                        print('/resume ID: restore a completed checkpoint')
                        print('/stats [ID]: run outcomes and timings')
                        print('/quit: exit')
                        continue
                    if command in ('/attach', '/paste', '/detach'):
                        if command == '/attach' and not arguments:
                            print(f'Pending image: {attachment}' if attachment else 'No pending image.')
                            continue
                        if command == '/detach':
                            if arguments:
                                raise ValueError('Usage: /detach')
                            if not attachment:
                                print('No pending image.')
                            discard_attachment()
                            continue
                        # Never send a previous image after a failed replacement.
                        discard_attachment()
                        paths = shlex.split(request)[1:]
                        if command == '/attach' and len(paths) != 1:
                            raise ValueError('Usage: /attach "PATH" (quote paths with spaces)')
                        if command == '/paste' and paths:
                            raise ValueError('Usage: /paste')
                        _require_image_support(models.model, mode)
                        attachment = clipboard_image() if command == '/paste' else file_image(paths[0])
                        print(f'Attached for the next prompt: {attachment}')
                        continue
                    if command == '/status':
                        if arguments:
                            raise ValueError('Usage: /status')
                        _print_model_status(models, mode, research_settings, runner, dev_image)
                        print(skills.status(mode))
                        continue
                    if command in ('/effort', '/reasoning'):
                        if arguments:
                            if len(arguments) != 1:
                                raise ValueError('Usage: /effort [level]')
                            models.set_reasoning_effort(arguments[0], runner)
                        _print_reasoning_effort(models)
                        continue
                    if command == '/tool_calls':
                        if arguments not in (['on'], ['off']):
                            raise ValueError('Usage: /tool_calls on|off')
                        show_tool_calls = arguments[0] == 'on'
                        print(f'Tool calls: {arguments[0]}')
                        continue
                    if command == '/models':
                        listed_models = _list_models(
                            arguments, strata_base_url=strata_options.get('base_url'),
                            moe_base_url=moe_options.get('base_url'))
                        catalog_args = arguments
                        continue
                    if command == '/model':
                        args = shlex.split(request)[1:]
                        if args[:1] == ['delete']:
                            if len(args) != 2:
                                raise ValueError('Usage: /model delete NUMBER or /model delete retry')
                            if args[1] == 'retry':
                                if partial_deletion is None:
                                    raise ValueError('There is no partial model deletion to retry.')
                                preview, retry = partial_deletion.preview, partial_deletion
                            else:
                                preview, retry = preview_model_deletion(numbered_model(args[1], listed_models)), None
                            deleted, pending_delete = _confirm_model_deletion(preview, retry)
                            if retry is not None or pending_delete is not None:
                                partial_deletion = pending_delete
                            if deleted:
                                listed_models = []
                                if catalog_args and catalog_args[0] in ('mlx', 'llama'):
                                    listed_models = _list_models(catalog_args)
                            continue
                        discard_attachment()
                        try:
                            if args == ['unload']:
                                unloaded = models.unload_local()
                                print('Local model unloaded.' if unloaded else 'No local model is loaded.')
                            else:
                                _switch_model(models, args, listed_models, strata_options=strata_options, moe_options=moe_options)
                        finally:
                            runner = select_runner()
                        _print_model_status(models, mode, research_settings, runner, dev_image)
                        continue
                    if command in ('/chat', '/code'):
                        if arguments:
                            raise ValueError(f'Usage: {command}')
                        mode = command[1:]
                        runner = select_runner()
                        print(f'{mode.capitalize()} mode.')
                        continue
                    if command in ('/search', '/download'):
                        downloaded = _hub_models().run_model_command(command, arguments)
                        if downloaded:
                            backend, path = downloaded
                            print(f'Load it with /model {backend} {shlex.quote(str(path))}')
                        continue
                    if command == '/research':
                        if isinstance(models.model, StubModel):
                            raise ValueError('/research requires a real synthesis backend.')
                        evidence_mode, *threshold = arguments or ['shadow']
                        if evidence_mode not in ('off', 'shadow', 'enforce') or (threshold and
                                (evidence_mode == 'off' or len(threshold) != 1)):
                            raise ValueError('Usage: /research [off|shadow [threshold]|enforce [threshold]]')
                        cutoff = _evidence_threshold(threshold[0]) if threshold else None
                        research_workflow = _research_workflow(evidence_checks.append, evidence_mode, cutoff)
                        research_settings = _research_settings(evidence_mode, cutoff)
                        discard_attachment()
                        mode = 'research'
                        runner = select_runner()
                        print(f'Research mode (evidence check: {_research_evidence_label(research_settings)}). '
                              'Enter a standalone public question.')
                        continue
                    if command == '/new' and not arguments:
                        if models.model is None:
                            raise ValueError('No active model. Choose an engine with /model.')
                        discard_attachment()
                        skills.new_conversation(mode)
                        mode = 'code'
                        runners.clear()
                        runner = select_runner()
                        print('New conversation (Code mode).')
                        continue
                    if store is None:
                        raise ValueError('Session commands require tracing; restart without --no-trace.')
                    if command == '/compact':
                        if runner is None:
                            raise ValueError("Start or resume a saved conversation before using /compact.")
                        print(runner.compact(models.model, arguments))
                    elif command == '/sessions':
                        if arguments:
                            raise ValueError('Use /sessions to list or /session delete ID|all to delete.')
                        sessions = store.list_sessions()
                        print('Saved sessions:' if sessions else 'No saved sessions.')
                        for session in sessions:
                            title = ' '.join(session['title'].split())
                            print(f"{session['id']}  {session['backend']} / {session['model']}  [{session['mode']}] {title}")
                    elif command == '/session':
                        arguments = shlex.split(request)[1:]
                        if len(arguments) == 3 and arguments[1] == 'rename':
                            sid, title = store.rename_session(arguments[0], arguments[2])
                            print(f'Renamed session {sid} to {title}.')
                            continue
                        if len(arguments) != 2 or arguments[0] != 'delete':
                            raise ValueError('Usage: /session delete ID|all or /session ID rename "TITLE"')
                        if arguments[1] == 'all':
                            count = store.delete_all_sessions()
                            for cached in runners.values():
                                cached.sid = None
                            noun = 'session' if count == 1 else 'sessions'
                            print(f'Deleted {count} saved {noun}.')
                        else:
                            sid = store.delete_session(arguments[1])
                            for cached in runners.values():
                                if cached.sid == sid:
                                    cached.sid = None
                            print(f'Deleted session {sid}.')
                    elif command == '/resume' and len(arguments) == 1:
                        if models.model is None:
                            raise ValueError('No active model. Choose an engine with /model.')
                        identity = _model_identity(models.model, models.backend)
                        runner = SessionRunner(store, models.backend, identity, arguments[0],
                                               legacy_model=_legacy_model_identity(models.model, models.backend))
                        discard_attachment()
                        models.restore_effort(runner)
                        mode = runner.mode
                        runners[(models.backend, identity, mode)] = runner
                        print(f'Resumed session {runner.sid}; enter a new request. No tools were replayed.')
                    elif command == '/stats' and len(arguments) <= 1:
                        stats_runner = runner or SessionRunner(store, models.backend, None)
                        print(stats_runner.stats_text(arguments[0] if arguments else None))
                    else:
                        raise ValueError('Unknown command or arguments. Use /help for session commands.')
                except KeyboardInterrupt:
                    if command != "/skill" or arguments[:1] != ["repair"]:
                        raise
                    print("Repair stopped. Use /skill preview to review the retained draft.")
                except (ImportError, ValueError, RuntimeError, sqlite3.Error, OSError) as exc:
                    print(f'Error: {exc}')
                continue
            # The stub's script represents a whole task, unlike real backends
            # whose loaded weights/client are reusable across fresh tasks.
            if models.model is None:
                _print_model_status(models, mode, research_settings, dev_image=dev_image)
                continue
            if isinstance(models.model, StubModel):
                models.model.i = 0
            metrics = RequestMetrics(warn=print, detail=print if show_tool_calls else lambda _: None)
            busy = True
            evidence_checks.clear()
            started = time.perf_counter()
            try:
                run_fn = code_workflow if show_tool_calls else partial(code_workflow, verbose=False)
                if mode == 'chat':
                    run_fn = partial(_run_chat, connectors=connectors)
                elif mode == 'research':
                    if research_workflow is None:
                        research_workflow = _research_workflow(evidence_checks.append, 'shadow')
                    run_fn = research_workflow if show_tool_calls else partial(research_workflow, show_tool_calls=False)
                # A second client may have changed the saved selection while input was pending.
                skills.connect(runner, mode, model_key, _print_skill, store=store)
                stop = RequestStop()
                request, run_fn = skills.prepare(request, mode, run_fn, _print_skill,
                                                 approve_probe=stop.approval(_approve_probe))
                if attachment is not None:
                    _require_image_support(models.model, mode)
                    run_fn = partial(run_fn, user_image=attachment.url)
                    attachment = None
                with stop.watching():
                    if runner is None:
                        context = RunContext(cancellation=stop.token)
                        answer = run_fn(request, models.model, max_steps=max_steps, metrics=metrics, context=context)
                        if stop.token.seal():
                            raise RequestCancelled
                    else:
                        previous_sid = runner.sid
                        settings = research_settings if mode == 'research' else None
                        result = runner.run(request, models.model, run_fn, metrics, max_steps, run_settings=settings, cancellation=stop.token)
                        if runner.sid != previous_sid:
                            print(f'Session {runner.sid}')
                        print(f'Run {result.run_id} [{result.status.value}]')
                        if result.status == RunStatus.INTERRUPTED:
                            raise RequestCancelled
                        if result.error:
                            _print_token_usage(metrics)
                            print(f'Error: {result.error}')
                            continue
                        answer = result.answer
                elapsed = time.perf_counter() - started
            except RequestCancelled:
                print("Request stopped. Tool actions may already have taken effect.")
                continue
            except Exception as exc:
                _print_token_usage(metrics)
                print(f"Error: {exc}")
                continue
            finally:
                busy = False
            _print_run_output(answer, evidence_checks, metrics, elapsed, models.backend)
    except (EOFError, KeyboardInterrupt):
        print()
    print("Interactive session ended.")


def _code_workflow(dev_image, db):
    if not dev_image:
        if db is None:
            return run_agent
        return partial(run_agent, workspace_db=db)
    from inquiry_loop.web.workspace import run_development_agent

    return partial(run_development_agent, root=Path.cwd(), image=dev_image, db=db)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--worker-status":
        from inquiry_loop import worker_monitor
        return worker_monitor.main(argv[1:])
    if argv and argv[0] == "--dashboard":
        return monitor.main(argv[1:])
    parser = argparse.ArgumentParser(description="Run the tool-using agent.",
                                     epilog="Monitor running instances: python3 agent.py --dashboard [--help] or python3 agent.py --worker-status")
    add_backend_option(parser)
    parser.add_argument("--model-path", help="Local model directory for AirLLM/MLX, or GGUF file for --llm=llama")
    parser.add_argument("--base-url", help="Strata or MoE Engine API base URL")
    parser.add_argument("--model", help="OpenAI, Strata or MoE Engine API model ID, or MLX-LM model repository")
    parser.add_argument("--auto-skills", action="store_true",
                        help="Allow tool-capable Code models to select eligible skills")
    parser.add_argument("--stub", action="store_true", help="Use the scripted offline backend")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Keep the backend loaded; retain conversation in a traced session")
    parser.add_argument("--max-steps", type=int, help=f"Model responses per request (default: INQUIRY_MAX_STEPS or {MAX_STEPS})")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite trace database path")
    parser.add_argument("--no-trace", action="store_true", help="Disable persistence and keep tasks independent")
    parser.add_argument("--image", metavar="PATH", action="append",
                        help="Attach one local image to the next Chat or Code prompt")
    add_development_options(parser)
    parser.add_argument("--resume", help="Resume a saved session ID or unique prefix without replaying tools")
    parser.add_argument("--research", action="store_true", help="Run one public research question using Tavily and Jev")
    parser.add_argument("--evidence-check", choices=("off", "shadow", "enforce"), default=None,
                        help="Research only. Shadow (default) sends public evidence to TypeSafe; enforce can search again")
    parser.add_argument("--evidence-threshold", metavar="PROBABILITY",
                        help="Enforce only. Follow up below this supported probability (default: 0.60)")
    parser.add_argument("request", nargs="*", help="Task for the agent")
    args = parser.parse_args(argv)
    args.llm = "stub" if args.stub else startup_backend(parser, args.llm)
    args.stub = args.llm == "stub"
    if args.image:
        if len(args.image) != 1:
            parser.error('Use --image only once per prompt')
        if args.research or args.stub:
            parser.error('--image requires a vision-capable Chat or Code model, not --research or --stub')
        if not args.interactive and not ' '.join(args.request).strip():
            parser.error('--image requires a question or --interactive')
    if args.resume and args.no_trace:
        parser.error("--resume cannot be combined with --no-trace")
    if args.resume and not args.interactive and not args.request:
        parser.error("--resume requires a follow-up request or --interactive")
    try:
        args.max_steps = configured_max_steps(args.max_steps)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model_path and (args.llm not in ("airllm", "mlx", "llama") or args.stub):
        parser.error("--model-path requires --llm=airllm, --llm=mlx, or --llm=llama without --stub")
    if args.base_url is not None and (args.llm not in ("strata", "moe") or args.stub):
        parser.error("--base-url requires --llm=strata or --llm=moe without --stub")
    if args.model is not None and (args.llm not in ("openai", "strata", "moe", "mlx") or args.stub):
        parser.error("--model requires --llm=openai, --llm=strata, --llm=moe, or --llm=mlx without --stub")
    if args.llm == "mlx" and args.model and args.model_path:
        parser.error("Use --model or --model-path for MLX, not both")
    if args.evidence_check is not None and not args.research:
        parser.error("--evidence-check requires --research")
    cutoff = None
    if args.evidence_threshold is not None:
        if not args.research or args.evidence_check != 'enforce':
            parser.error('--evidence-threshold requires --research --evidence-check enforce')
        try:
            cutoff = _evidence_threshold(args.evidence_threshold)
        except ValueError as exc:
            parser.error(str(exc))
    if args.research and (not args.request or args.interactive or args.resume or args.stub):
        parser.error("--research requires a standalone question and a real synthesis backend")
    publishing = ExitStack()
    model = None
    store = None
    started = time.perf_counter()
    metrics = RequestMetrics(warn=print)
    evidence_checks = []
    try:
        args.dev_image = configured_image(args.dev_image)
        run_fn = _code_workflow(args.dev_image, None if args.no_trace else args.db)
        run_settings = None
        if args.research:
            from inquiry_loop.research import research_question

            research_question(" ".join(args.request))
            evidence_mode = args.evidence_check or 'shadow'
            run_fn = _research_workflow(evidence_checks.append, evidence_mode, cutoff)
            run_settings = _research_settings(evidence_mode, cutoff)
        options = {"stub": args.stub, "model_path": args.model_path}
        if args.llm in ("strata", "moe"):
            options.update(base_url=args.base_url, model=args.model)
        elif args.llm == "mlx" or (args.llm == "openai" and args.model is not None):
            options.update(model=args.model)
        factory = partial(create_model, development_tools=True) if args.dev_image else create_model
        model = factory(args.llm, **options)
        backend = args.llm
        runner = None
        if not args.no_trace:
            store = SessionStore(args.db)
            runner = SessionRunner(store, backend, _model_identity(model, backend), args.resume,
                                   mode='research' if args.research else 'code',
                                   legacy_model=_legacy_model_identity(model, backend))
        attachment = None
        if args.image:
            _require_image_support(model, runner.mode if runner else 'code')
            attachment = file_image(args.image[0])
        if args.interactive:
            print(f"Initialized backend in {time.perf_counter() - started:.2f} seconds.")
            try:
                run_interactive(model, " ".join(args.request), max_steps=args.max_steps, runner=runner,
                                backend=backend, model_options=options, dev_image=args.dev_image, attachment=attachment,
                                auto_skills=args.auto_skills)
            finally:
                model = None  # The interactive loop owns backend cleanup.
        else:
            mode = runner.mode if runner else "research" if args.research else "code"
            publishing.enter_context(monitor.publish("cli", lambda: snapshot(
                backend, model, mode, True, runner.sid if runner else None)))
            request = " ".join(args.request) or "What is in this directory?"
            if args.resume and (effort := runner.saved_effort()) in effort_options(backend, model):
                model.reasoning_effort = effort
            if args.resume and runner.mode == 'chat':
                run_fn = _run_chat
            elif args.resume and runner.mode == 'research':
                run_fn = _research_workflow(evidence_checks.append, 'shadow')
                run_settings = _research_settings('shadow')
            stop = RequestStop()
            if request.startswith("$") or args.auto_skills or args.resume:
                skills = ManualSkills(Path.cwd())
                skills.auto = args.auto_skills
                if runner:
                    skills.connect(runner, mode, (runner.backend, runner.model), _print_skill)
                request, run_fn = skills.prepare(request, mode, run_fn, _print_skill,
                                                 approve_probe=stop.approval(_approve_probe))
            if attachment is not None:
                run_fn = partial(run_fn, user_image=attachment.url)
            with stop.watching():
                if runner is None:
                    context = RunContext(cancellation=stop.token)
                    answer = run_fn(request, model, max_steps=args.max_steps, metrics=metrics, context=context)
                    if stop.token.seal():
                        raise RequestCancelled
                else:
                    result = runner.run(request, model, run_fn, metrics, args.max_steps, run_settings=run_settings, cancellation=stop.token)
                    print(f'Session {result.session_id}; run {result.run_id} [{result.status.value}]')
                    if result.status == RunStatus.INTERRUPTED:
                        raise RequestCancelled
                    if result.error:
                        _print_token_usage(metrics)
                        print(f'Error: {result.error}')
                        return 1
                    answer = result.answer
            elapsed = time.perf_counter() - started
            _print_run_output(answer, evidence_checks, metrics, elapsed, backend)
            if runner is None and context.status == RunStatus.INCOMPLETE:
                return 2
            if runner is not None and result.status != RunStatus.COMPLETED:
                return 2
    except RequestCancelled:
        print("Request stopped. Tool actions may already have taken effect.")
        return 130
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except (ImportError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        _print_token_usage(metrics)
        parser.exit(1, f"Error: {exc}\n")
    finally:
        try:
            publishing.close()
            close_model(model)
        finally:
            if store is not None:
                store.close()
    return 0
