"""Exercise the Windows preview against a real loopback server, without a GUI."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import fastapi
    import uvicorn
except ImportError:
    raise unittest.SkipTest("Install requirements-web.txt for desktop tests") from None

from inquiry_loop import paths
from inquiry_loop.web.__main__ import main


class WindowsDesktopTests(unittest.TestCase):
    def test_offline_chat_and_window_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "project with spaces"
            folder.mkdir()
            (folder / "AGENTS.md").write_text("Do not load workspace instructions.")
            executable = root / "desktop/target/release/inquiry-loop-window.exe"
            executable.parent.mkdir(parents=True)
            executable.touch(mode=0o755)
            client = root / "client.py"
            client.write_text("""
import httpx, sys, uuid
origin = "http://127.0.0.1:" + sys.argv[1]
with httpx.Client(base_url=origin, trust_env=False) as c:
    c.get("/").raise_for_status()
    state = c.get("/api/state").raise_for_status().json()["state"]
    assert state["windows_preview"] and state["workspace"] == sys.argv[2]
    assert not state["tracing"] and state["default_backend"] == "stub"
    assert state["skills"] == []
    for text, expected in [("Hello", "Offline stub reply."), ("/code", "unavailable"),
                           ("/new", "event: done"), ("Again", "Offline stub reply.")]:
        key = str(uuid.uuid4())
        c.post("/api/commands", headers={"Origin": origin},
               json={"id": key, "text": text}).raise_for_status()
        events = c.get(f"/api/commands/{key}/events").raise_for_status().text
        assert expected in events, events
    assert c.get("/api/state").json()["state"]["mode"] == "chat"
""")
            spawn = subprocess.Popen

            def stand_in(command):
                self.assertEqual(command[0], executable)
                return spawn([sys.executable, "-I", str(client), command[1], str(folder)])

            with (patch.object(paths, "WINDOWS", True),
                  patch("inquiry_loop.desktop.PROJECT_ROOT", root),
                  patch("inquiry_loop.desktop.subprocess.Popen", side_effect=stand_in) as window,
                  patch.dict(os.environ, DEFAULT_LLM="moe", INQUIRY_DEV_IMAGE="unused"),
                  patch.object(sys, "argv", ["desktop", "--workspace", str(folder), "--llm", "stub"])):
                main(desktop=True)
            window.assert_called_once()
