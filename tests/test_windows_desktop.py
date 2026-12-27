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
            (folder / "AGENTS.md").write_text("Use the workspace test command.")
            (folder / "agent.py").write_text("print(42)")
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
    stage = sys.argv[3]
    assert state["tracing"] == (stage != "temporary") and state["default_backend"] == "stub"
    assert state["development"] == ("Disabled" if stage == "temporary" else "Enabled for Code (fixture:local)")
    assert "AGENTS.md ready" in state["workspace_instructions"]
    if stage == "resume":
        saved = next(s for s in state["sessions"] if s["mode"] == "chat")
        code = next(s for s in state["sessions"] if s["mode"] == "code")
        commands = [("/resume " + code["id"], "event: done"),
                    ("/resume " + saved["id"], "event: done"), ("Again", "Offline stub reply.")]
    else:
        commands = [("Hello", "Offline stub reply."), ("/code", "event: done"),
                    ("/skills", "event: done"), ("Inspect agent.py", "the loop worked"),
                    ("/new", "event: done")]
    for text, expected in commands:
        key = str(uuid.uuid4())
        c.post("/api/commands", headers={"Origin": origin},
               json={"id": key, "text": text}).raise_for_status()
        events = c.get(f"/api/commands/{key}/events").raise_for_status().text
        assert expected in events and '"kind": "error"' not in events, events
        if text == "/code" or (stage == "resume" and text.endswith(code["id"])):
            current = c.get("/api/state").json()["state"]
            assert current["mode"] == "code" and current["skills"], current
    state = c.get("/api/state").json()["state"]
    assert state["mode"] == ("chat" if stage == "resume" else "code")
    if stage == "resume":
        assert state["session"] == saved["id"] and "Hello" in str(state["history"]), state
    if stage == "temporary":
        assert not state["sessions"]
""")
            spawn = subprocess.Popen

            def stand_in(command):
                self.assertEqual(command[0], executable)
                return spawn([sys.executable, "-I", str(client), command[1], str(folder), stage])

            with (patch.object(paths, "WINDOWS", True),
                  patch("inquiry_loop.desktop.PROJECT_ROOT", root),
                  patch("inquiry_loop.desktop.subprocess.Popen", side_effect=stand_in) as window,
                  patch.dict(os.environ, DEFAULT_LLM="moe", INQUIRY_DEV_IMAGE="fixture:local")):
                db = root / "sessions.sqlite3"
                args = ["desktop", "--workspace", str(folder), "--llm", "stub", "--db", str(db)]
                for stage in ("temporary", "save", "resume"):
                    flags = ["--no-trace", "--no-dev-image"] if stage == "temporary" else []
                    with patch.object(sys, "argv", args + flags):
                        main(desktop=True)
                    if stage == "temporary":
                        self.assertFalse(db.exists())
            self.assertEqual(window.call_count, 3)
