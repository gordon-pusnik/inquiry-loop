"""Listen for a standalone Esc while the CLI owns the terminal."""

import os
import select
import sys
from contextlib import contextmanager
from threading import Event, Thread

from inquiry_loop.cancellation import Cancellation


def _escape(fd, stopped):
    if os.name == "nt":
        import msvcrt
        while not stopped.wait(0.03):
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    msvcrt.getwch()
                elif key == "\x1b":
                    return True
    else:
        while not stopped.is_set():
            if select.select([fd], [], [], 0.03)[0]:
                data = os.read(fd, 1024)
                if not data:
                    break
                # Arrow and function keys also start with ESC.
                if data.endswith(b"\x1b") and not select.select([fd], [], [], 0.06)[0]:
                    return True
    return False


class RequestStop:
    def __init__(self):
        self.token = Cancellation()
        self._stop = None

    def _start(self):
        if not sys.stdin.isatty():
            return
        try:
            fd = sys.stdin.fileno()
            if not os.isatty(fd):
                return
            if os.name != "nt":
                import termios
                import tty
                original = termios.tcgetattr(fd)
                tty.setcbreak(fd, termios.TCSANOW)
        except (OSError, ValueError):
            return

        stopped = Event()

        def listen():
            try:
                pressed = _escape(fd, stopped)
            except (OSError, ValueError):
                return
            if pressed and self.token.cancel():
                print("Stopping request…", flush=True)

        thread = Thread(target=listen, daemon=True)

        def restore():
            stopped.set()
            try:
                if thread.ident is not None:
                    thread.join()
            finally:
                if os.name != "nt":
                    termios.tcsetattr(fd, termios.TCSANOW, original)

        self._stop = restore
        thread.start()

    def _pause(self):
        if self._stop:
            restore, self._stop = self._stop, None
            restore()

    def approval(self, callback):
        if not sys.stdin.isatty():
            return None

        def prompt(review):
            self._pause()
            try:
                self.token.check()
                return callback(review)
            finally:
                self._start()

        return prompt

    @contextmanager
    def watching(self):
        try:
            self._start()
            yield
        finally:
            self._pause()
