"""Exercise the actual loopback server with a headless stand-in for Tauri."""

import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import uvicorn
    import fastapi
except ImportError:
    raise unittest.SkipTest("Desktop requires requirements-web.txt") from None

from inquiry_loop.response_types import ModelResponse
from inquiry_loop.web.__main__ import main


class DesktopTests(unittest.TestCase):
    def test_remote_model_edits_local_workspace_and_window_close_stops_server(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        executable = root / "desktop/target/release/inquiry-loop-window"
        executable.parent.mkdir(parents=True)
        script = root / "client.py"
        script.write_text("""
import httpx, sys, uuid
origin = "http://127.0.0.1:" + sys.argv[1]
with httpx.Client(base_url=origin, trust_env=False) as client:
    client.get("/").raise_for_status()
    for text in ["/code", "Save it"]:
        identifier = str(uuid.uuid4())
        client.post("/api/commands", headers={"Origin": origin},
                    json={"id": identifier, "text": text}).raise_for_status()
        events = client.get(f"/api/commands/{identifier}/events").raise_for_status()
        assert "event: done" in events.text
""")
        executable.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, str(script)])} "$@"\n')
        executable.chmod(0o700)
        call = {"id": "save", "function": {"name": "write_file", "arguments": json.dumps({
            "path": "local.txt", "content": "saved"})}}
        model = SimpleNamespace(model="fixture", close=Mock(), respond=Mock(side_effect=[
            ModelResponse([call], ""), ModelResponse([], "Saved.")]))
        endpoint = "http://127.0.0.1:18091/v1"
        with patch("inquiry_loop.desktop.PROJECT_ROOT", root), patch.object(sys, "argv", [
                "desktop", "--workspace", str(root), "--no-trace", "--no-dev-image",
                "--llm", "moe", "--base-url", endpoint, "--model", "fixture"]), patch(
                "inquiry_loop.web.controller.agent.create_model", return_value=model) as create:
            main(desktop=True)
        self.assertIn(endpoint, str(create.call_args))
        self.assertEqual((root / "local.txt").read_text(), "saved")
        model.close.assert_called()
