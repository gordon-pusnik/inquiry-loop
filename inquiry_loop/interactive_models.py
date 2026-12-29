"""Own the backends loaded by one interactive CLI process."""

from contextlib import ExitStack

from inquiry_loop.backends.openai_responses_eng import REASONING_EFFORTS


SWITCHABLE = ("openai", "strata", "moe", "mlx", "llama")
_LOCAL = ("mlx", "llama", "airllm")


def close_model(model):
    close = getattr(model, "close", None)
    if callable(close):
        close()


def effort_options(backend, model):
    if backend == "openai":
        return REASONING_EFFORTS if getattr(model, "reasoning_effort", None) in REASONING_EFFORTS else ()
    choices = getattr(model, "reasoning_efforts", ()) if backend == "moe" else ()
    return choices if isinstance(choices, (tuple, list)) else ()


class InteractiveModels:
    def __init__(self, create_model, backend, model, options=None):
        self._create_model = create_model
        overrides = tuple(sorted((name, value) for name, value in (options or {}).items()
                                 if name != "stub" and value is not None))
        self._active = (backend, overrides)
        self._loaded = {self._active: model}
        self._retiring = None
        self._reasoning_efforts = {}

    @property
    def backend(self):
        return self._active[0] if self._active else None

    @property
    def model(self):
        return self._loaded.get(self._active)

    def _load(self, key):
        backend, overrides = key
        self._loaded[key] = self._create_model(backend, **dict(overrides))

    @property
    def effort_options(self):
        return effort_options(self.backend, self.model)

    def restore_effort(self, runner):
        if runner and self.effort_options:
            effort = runner.saved_effort()
            if effort in self.effort_options:
                self.set_reasoning_effort(effort)

    def set_reasoning_effort(self, effort, runner=None):
        model = self.model
        if not self.effort_options:
            raise ValueError("Reasoning effort is unavailable for the active model.")
        if effort not in self.effort_options:
            raise ValueError("Usage: /effort [" + "|".join(self.effort_options) + "]")
        if runner:
            runner.save_effort(effort)
        model.reasoning_effort = effort
        self._reasoning_efforts[self.backend, model.model] = effort

    def _activate(self, key):
        model = self._loaded[key]
        self._active = key
        saved = self._reasoning_efforts.get((key[0], getattr(model, "model", None)))
        if saved in self.effort_options:
            model.reasoning_effort = saved

    def _unload(self, key):
        if self._active == key:
            self._active = None
        self._retiring = key
        close_model(self._loaded[key])
        del self._loaded[key]
        self._retiring = None

    def unload_local(self):
        local = next((entry for entry in self._loaded if entry[0] in _LOCAL), None)
        if local is None:
            return False
        self._unload(local)
        return True

    def switch(self, backend, *, replace_active=False, validate=None, **options):
        """Select a model and optionally validate a checkpoint before replacing the active one."""
        key = (backend, tuple(sorted(options.items())))
        previous = self._active
        if key in self._loaded and key != self._retiring:
            result = validate(self._loaded[key]) if validate is not None else None
            if replace_active and previous != key and previous in self._loaded:
                self._unload(previous)
            self._activate(key)
            return result

        local = next((entry for entry in self._loaded if entry[0] in _LOCAL), None)
        released_local = False
        loaded = False
        try:
            if backend == "llama":
                from inquiry_loop.backends.llama_eng import resolve_server

                resolve_server(**options)
            if backend in _LOCAL and local is not None:
                released_local = self.unload_local()
            self._load(key)
            loaded = True
            result = validate(self._loaded[key]) if validate is not None else None
            if replace_active and previous != key and previous in self._loaded:
                self._unload(previous)
        except Exception as exc:
            if loaded:
                self._unload(key)
            if released_local and previous == local:
                try:
                    self._load(previous)
                    self._active = previous
                except Exception as restore_error:
                    raise ValueError(
                        f"Could not load {backend}: {exc}. Could not restore {previous[0]}: "
                        f"{restore_error}. Choose an engine with /model."
                    ) from exc
                raise ValueError(f"Could not load {backend}: {exc}. Restored {previous[0]}.") from exc
            raise ValueError(f"Could not load {backend}: {exc}") from exc
        self._activate(key)
        return result

    def close(self):
        with ExitStack() as stack:
            for model in self._loaded.values():
                stack.callback(close_model, model)
            self._loaded.clear()
            self._active = None
            self._retiring = None
