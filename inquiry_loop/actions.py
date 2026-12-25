"""Shared workflow setup and model actions for terminal and web callers."""

from functools import partial
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

from inquiry_loop.engine import chat
from inquiry_loop.interactive_models import SWITCHABLE
from inquiry_loop.response_types import RunContext, RunStatus, user_message

if TYPE_CHECKING:
    from inquiry_loop.providers.hub_models import CacheKey


@dataclass(frozen=True)
class ModelEntry:
    backend: str
    selector: str
    label: str
    cache_key: 'CacheKey | None' = None


def _evidence_threshold(value):
    try:
        cutoff = float(value)
    except ValueError:
        raise ValueError('Evidence threshold must be greater than 0 and at most 1.') from None
    if not 0 < cutoff <= 1:
        raise ValueError('Evidence threshold must be greater than 0 and at most 1.')
    return cutoff


def _research_workflow(on_evidence, mode, cutoff=None, *, verbose=True, warn=None):
    from inquiry_loop.research import run_research

    if mode == 'off':
        return partial(run_research, verbose=verbose)

    from inquiry_loop.providers.jev_eng import JevClient

    judge = JevClient()
    if not judge.configured:
        message = f"Jev {mode} check needs TYPESAFE_API_KEY. Evidence coverage cannot be assessed."
        if warn is not None:
            warn(message)
        elif verbose:
            print(message, file=sys.stderr)
    options = {} if cutoff is None else {'supported_cutoff': cutoff}
    return partial(run_research, judge=judge.judge, on_evidence=on_evidence, verbose=verbose,
                   enforce=mode == 'enforce', **options)


def _research_settings(mode, cutoff=None):
    settings = {'evidence_check': mode}
    if mode in ('shadow', 'enforce') and cutoff is not None:
        settings['supported_cutoff'] = cutoff
    elif mode == 'enforce':
        from inquiry_loop.research import DEFAULT_SUPPORTED_CUTOFF

        settings['supported_cutoff'] = DEFAULT_SUPPORTED_CUTOFF
    return settings


def _run_chat(request, model, *, max_steps, metrics, context=None, user_image=None, skill_prompt="", connectors=None):
    context = context if context is not None else RunContext()
    messages = [*context.previous_messages, user_message(request, user_image)]
    tools = connectors.bind("chat", model) if connectors and max_steps > 1 else None
    if skill_prompt:
        messages.insert(0, {"role": "system", "content": skill_prompt.strip()})
        context.check_skill_budget(tools.model if tools else model, messages, allow_tools=bool(tools))
    if tools:
        from inquiry_loop.connectors.chat import run
        return run(messages, tools, context, metrics, max_steps)
    context.emit('model_started', {'step': 1, 'message_count': len(messages)})
    started = time.monotonic()
    response = chat(messages, model, context=context, metrics=metrics, retry_allowed=max_steps > 1)
    if context.status == RunStatus.INCOMPLETE:
        return response.text
    context.emit('model_response', {'step': 1, 'elapsed': time.monotonic() - started,
                                    'tool_calls': response.tool_calls, 'text': response.text,
                                    'stats': response.stats, 'finish_reason': response.finish_reason})
    return context.finish(RunStatus.COMPLETED, response.text, messages)


def _snapshot_root(path):
    return next((part for part in (path, *path.parents)
                 if part.parent.name == 'snapshots' and part.parent.parent.name.startswith('models--')), None)


def _cached_gguf_path(model):
    path = getattr(model, 'model_path', None)
    if isinstance(path, (str, os.PathLike)) and _snapshot_root(Path(path)):
        return os.path.abspath(path)
    return None


def _model_identity(model, backend):
    if backend == 'llama' and (path := _cached_gguf_path(model)):
        return path
    identity = next((str(value) for value in (getattr(model, 'model_id', None),
                    getattr(model, 'model', None), getattr(model, 'model_path', None))
                     if isinstance(value, (str, os.PathLike))), type(model).__name__)
    if backend in ('strata', 'moe') and isinstance(getattr(model, 'base_url', None), str):
        identity += f' @ {model.base_url}'
    return identity


def _legacy_model_identity(model, backend):
    if backend == 'llama' and _cached_gguf_path(model):
        return str(model.model_id)
    return None


def _hub_models():
    try:
        from inquiry_loop.providers import hub_models
    except ImportError as exc:
        raise ValueError("Install Hugging Face Hub with python3 -m pip install -r requirements.txt.") from exc
    return hub_models


def model_entries(arguments, *, strata_base_url=None, moe_base_url=None):
    if not arguments or arguments[0] not in SWITCHABLE:
        raise ValueError('Usage: /models openai|strata|moe|mlx|llama [TERM]')
    backend, *query = arguments
    term = ' '.join(query)
    if backend == 'openai':
        from inquiry_loop.backends.openai_eng import available_models

        try:
            entries = [ModelEntry(backend, model, model) for model in available_models(term)]
        except ImportError as exc:
            raise ValueError('Install the OpenAI SDK with python3 -m pip install -r requirements.txt.') from exc
    elif backend in ('strata', 'moe'):
        if backend == 'moe':
            from inquiry_loop.backends.moe_eng import available_models
            url = moe_base_url
        else:
            from inquiry_loop.backends.strata_eng import available_models
            url = strata_base_url
        entries = [ModelEntry(backend, model, model) for model in available_models(term, base_url=url)]
    else:
        entries = []
        hub = _hub_models()
        for model in hub.cached_models(backend, term):
            name = f'{model.repo_id}/{model.filename}' if model.filename else model.repo_id
            gib = hub.format_gib(model.size)
            key = hub.CacheKey(backend, model.repo_id, model.revision, model.filename)
            entries.append(ModelEntry(backend, str(model.path), f'{name}  [{model.revision}]  {gib} GiB', key))
    return entries


def numbered_model(number, entries):
    if number.isascii() and number.isdigit():
        index = int(number)
        if 1 <= index <= len(entries):
            return entries[index - 1]
    raise ValueError('Choose a number from the latest /models list.')


def preview_model_deletion(entry):
    from inquiry_loop.providers.cache_delete import preview_delete

    if entry.cache_key is None:
        raise ValueError('Choose an MLX or GGUF model from the local cache list.')
    return preview_delete(entry.cache_key)


def local_model_path(backend, selection, *, check_path=None):
    try:
        path = Path(selection).expanduser().absolute()
        if check_path is not None:
            check_path(path)
        return _hub_models().validate_local_model(backend, path)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f'Could not inspect the local model: {selection}') from exc


def _switch_model(models, arguments, listed_models, *, check_path=None, strata_options=None, moe_options=None):
    if len(arguments) == 1 and arguments[0].isascii() and arguments[0].isdigit():
        entry = numbered_model(arguments[0], listed_models)
        arguments = (entry.backend, entry.selector)
    if len(arguments) not in (1, 2) or arguments[0] not in SWITCHABLE:
        raise ValueError('Usage: /model NUMBER or /model openai|strata|moe|mlx|llama [MODEL_ID_OR_PATH]')
    backend, *selection = arguments
    if backend in ('strata', 'moe'):
        options = dict((moe_options if backend == 'moe' else strata_options) or {})
        if selection:
            if not selection[0].strip():
                raise ValueError('Enter a model ID.')
            options['model'] = selection[0]
        models.switch(backend, **options)
    elif not selection:
        models.switch(backend)
    elif backend == 'openai':
        if not selection[0] or any(char.isspace() for char in selection[0]):
            raise ValueError('Enter an exact OpenAI model ID.')
        models.switch(backend, model=selection[0])
    else:
        path = local_model_path(backend, selection[0], check_path=check_path)
        models.switch(backend, model_path=str(path))
