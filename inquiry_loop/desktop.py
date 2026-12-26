"""Run the shared web application for the lifetime of a Tauri window."""

import asyncio
import os
import socket
import subprocess

import uvicorn

from inquiry_loop import paths
from inquiry_loop.paths import PROJECT_ROOT


class DesktopServer(uvicorn.Server):
    window_error = None

    def __init__(self, config, executable):
        super().__init__(config)
        self.executable = executable

    async def main_loop(self):
        # Uvicorn enters this loop only after app startup and listen succeed.
        try:
            window = subprocess.Popen([self.executable, str(self.config.port)])
        except OSError as exc:
            self.window_error = str(exc)
            return
        try:
            while window.poll() is None and not self.should_exit:
                await asyncio.sleep(0.1)
            if window.returncode and not self.should_exit:
                self.window_error = f"Desktop window exited with status {window.returncode}"
        finally:
            if window.poll() is None:
                window.terminate()
                try:
                    window.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    window.kill()
                    window.wait()


def run_window(build_app, parser):
    executable = PROJECT_ROOT / "desktop/target/release/inquiry-loop-window"
    if paths.WINDOWS:
        executable = executable.with_suffix(".exe")
    if not os.access(executable, os.X_OK):
        installer = "install.ps1" if paths.WINDOWS else "install.sh"
        parser.error(f"Build the desktop window with desktop/{installer} first.")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        config = uvicorn.Config(build_app(port), host=host, port=port, proxy_headers=False)
        server = DesktopServer(config, executable)
        server.run(sockets=[listener])
        if server.window_error:
            parser.exit(1, server.window_error + "\n")
        if not server.started:
            parser.exit(1, "Desktop backend failed to start.\n")


if __name__ == "__main__":
    from inquiry_loop.web.__main__ import main

    main(desktop=True)
