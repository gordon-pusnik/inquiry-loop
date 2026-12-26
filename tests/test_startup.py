"""Startup selection without contacting a model or opening a window."""

import argparse
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop import cli, startup
from inquiry_loop.web import __main__ as web


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.env = Path(self.enterContext(tempfile.TemporaryDirectory())) / ".env"
        self.enterContext(patch.object(startup, "ENV_FILE", self.env))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("DEFAULT_LLM", None)

    def test_precedence(self):
        parser = argparse.ArgumentParser()
        self.assertEqual(startup.startup_backend(parser, None), "moe")
        self.env.write_text("DEFAULT_LLM=strata\n")
        self.assertEqual(startup.startup_backend(parser, None), "strata")
        os.environ["DEFAULT_LLM"] = " MLX "
        self.assertEqual(startup.startup_backend(parser, None), "mlx")
        os.environ["DEFAULT_LLM"] = "invalid"
        self.assertEqual(startup.startup_backend(parser, "openai"), "openai")
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            startup.startup_backend(parser, None)
        self.assertIn("DEFAULT_LLM", error.getvalue())

    def test_tunnel_without_explicit_backend(self):
        from inquiry_loop.backends import moe_eng

        endpoint = "http://127.0.0.1:18091/v1"
        self.env.write_text(f"MOE_BASE_URL={endpoint}\n")
        os.environ.pop("MOE_BASE_URL", None)
        with (patch.object(moe_eng, "ENV_FILE", self.env), patch.object(sys, "argv", ["desktop"]),
              patch("inquiry_loop.desktop.run_window", side_effect=lambda build, parser: build(9001)),
              patch("inquiry_loop.web.app.create_app") as create):
            web.main(desktop=True)
            self.assertEqual(create.call_args.kwargs["backend"], "moe")
            self.assertEqual(moe_eng._settings(create.call_args.kwargs["base_url"])[0], endpoint)

    def test_cli(self):
        self.env.write_text("DEFAULT_LLM=stub\n")
        for args, expected in [([], "stub"), (["--llm", "moe"], "moe"), (["--stub"], "stub")]:
            with patch.object(cli, "create_model", side_effect=KeyboardInterrupt) as create, patch("builtins.print"):
                cli.main([*args, "--no-trace", "hello"])
            self.assertEqual(create.call_args.args[0], expected)
            self.assertEqual(create.call_args.kwargs["stub"], expected == "stub")

    def test_web_and_desktop(self):
        self.env.write_text("DEFAULT_LLM=strata\n")
        for desktop in (True, False):
            for args, expected in [([], "strata"), (["--llm", "stub"], "stub")]:
                with (patch.object(sys, "argv", ["app", *args]), patch("uvicorn.run"),
                      patch("inquiry_loop.desktop.run_window", side_effect=lambda build, parser: build(9001)),
                      patch("inquiry_loop.web.app.create_app") as create):
                    web.main(desktop=desktop)
                self.assertEqual(create.call_args.kwargs["backend"], expected)
