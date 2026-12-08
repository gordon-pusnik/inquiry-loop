"""Cooperative cancellation for a single inference request."""

from contextlib import contextmanager
from threading import Event, Lock


class RequestCancelled(Exception):
    pass


class Cancellation:
    def __init__(self):
        self._event = Event()
        self._lock = Lock()
        self._interrupt = None
        self._sealed = False

    def cancel(self):
        with self._lock:
            if self._sealed:
                return False
            if not self._event.is_set():
                self._event.set()
                if self._interrupt is not None:
                    self._interrupt()
            return True

    def check(self):
        if self._event.is_set():
            raise RequestCancelled

    def seal(self):
        """Stop accepting cancellation before committing the result."""
        with self._lock:
            self._sealed = True
            return self._event.is_set()

    @contextmanager
    def interrupt_with(self, callback):
        with self._lock:
            self.check()
            self._interrupt = callback
        try:
            yield
        finally:
            with self._lock:
                self._interrupt = None
