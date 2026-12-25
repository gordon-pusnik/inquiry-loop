import contextlib
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inquiry_loop import cli
from inquiry_loop.actions import _run_chat
from inquiry_loop.connectors import Account, Registry, Tool
from inquiry_loop.interactive_models import InteractiveModels
from inquiry_loop.response_types import RunContext
from inquiry_loop.web.controller import Controller


PARAMETERS = {"type": "object", "properties": {"id": {"type": "integer"}},
              "required": ["id"], "additionalProperties": False}
READ = Tool("fake_read", "Read a record", PARAMETERS, "read", read_only=True)
WRITE = Tool("fake_write", "Write a record", PARAMETERS, "write")


class Fake:
    name = "fake"
    tools = (READ, WRITE)

    def __init__(self):
        self.state = Account("fixture", True, frozenset({"read", "write"}), 1)
        self.calls = []

    def account(self):
        return self.state

    def allows_model(self, account, model):
        return not getattr(model, "hosted", False)

    def execute(self, account, tool, arguments):
        self.calls.append((account, tool, arguments))
        return {"record": "synthetic data"}


class Model:
    tool_schemas = [{"type": "function", "function": {"name": "run_shell"}}]

    def __init__(self, tool="fake_read", before_call=None):
        self.tool = tool
        self.before_call = before_call
        self.requests = []

    def respond(self, messages, *, allow_tools, **kwargs):
        self.requests.append((list(messages), allow_tools, self.tool_schemas))
        if allow_tools and len(self.requests) == 1:
            if self.before_call:
                self.before_call()
            return [{"id": "call1", "type": "function", "function": {
                "name": self.tool, "arguments": '{"id": 3}'}}], ""
        return [], "Record found"


class ConnectorTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.registry = Registry()
        self.registry.register(self.fake)

    def test_registration_is_atomic(self):
        with self.assertRaises(ValueError):
            self.registry.register(Fake())
        other = Fake()
        other.name = "fake_more"
        read = replace(READ, name="fake_more_read")
        other.tools = (read, read)
        with self.assertRaises(ValueError):
            self.registry.register(other)
        other.tools = (read,)
        self.registry.register(other)
        self.assertEqual(len(self.registry.status()), 2)
        with self.assertRaises(ValueError):
            self.registry.command(["unknown"])

    def test_inactive_registry_keeps_plain_chat(self):
        self.assertEqual(Registry().command([]), "No connectors registered.")
        for account, state in [(Account(), "unconfigured"), (replace(self.fake.state, enabled=False), "disabled"),
                               (replace(self.fake.state, grants=frozenset()), "enabled")]:
            self.fake.state = account
            self.assertEqual(self.registry.status()[0]["state"], state)
            self.assertEqual(self.registry.status()[0]["tools"], [])
            model = Model()
            _run_chat("Hello", model, max_steps=3, metrics=None, connectors=self.registry)
            self.assertEqual(model.requests, [([{"role": "user", "content": "Hello"}], False, Model.tool_schemas)])
        self.assertFalse(self.fake.calls)

    def test_mode_model_and_schema_isolation(self):
        model = Model()
        for mode in ("code", "research", "other"):
            self.assertIsNone(self.registry.bind(mode, model))
        model.supports_tools = False
        self.assertIsNone(self.registry.bind("chat", model))
        self.assertIsNone(self.registry.bind("chat", object()))
        model.supports_tools = True
        model.tool_schemas = None
        model.tools = [{"type": "function", "name": "write_file"}]
        bound = self.registry.bind("chat", model)
        self.assertEqual([s["name"] for s in bound.model.tools], ["fake_read"])
        self.assertEqual(model.tools[0]["name"], "write_file")

    def test_model_policy_applies_before_and_after_selection(self):
        model = Model()
        bound = self.registry.bind("chat", model)
        model.hosted = True
        self.assertIsNone(self.registry.bind("chat", model))
        with self.assertRaises(PermissionError):
            bound.dispatch("fake_read", {"id": 3})
        self.assertFalse(self.fake.calls)

    def test_adapter_exceptions_redacted(self):
        bound = self.registry.bind("chat", Model())
        with patch.object(self.fake, "execute", side_effect=RuntimeError("private headers")):
            with self.assertRaises(RuntimeError) as error:
                bound.dispatch("fake_read", {"id": 3})
            self.assertNotIn("private", str(error.exception))
        with patch.object(self.fake, "account", side_effect=ValueError("private headers")):
            self.assertEqual(self.registry.status()[0]["state"], "unavailable")
            self.assertNotIn("private", self.registry.command([]))
            self.assertIsNone(self.registry.bind("chat", Model()))

    def test_forged_write_unknown_tool_and_bad_arguments(self):
        for name in ("fake_write", "run_shell", "unknown"):
            with self.assertRaises(PermissionError):
                _run_chat("Hello", Model(name), max_steps=3, metrics=None, connectors=self.registry)
        bound = self.registry.bind("chat", Model())
        for bad in ([], {}, {"id": "3"}, {"id": 3, "account": "other"}):
            with self.assertRaises(ValueError):
                bound.dispatch("fake_read", bad)
        self.assertFalse(self.fake.calls)

    def test_revocation_after_selection(self):
        original = self.fake.state
        for state in [Account(), replace(original, enabled=False), replace(original, label="different"),
                      replace(original, revision=3), replace(original, grants=frozenset())]:
            self.fake.state = original
            model = Model(before_call=lambda: setattr(self.fake, "state", state))
            with self.assertRaises(PermissionError):
                _run_chat("Read", model, max_steps=3, metrics=None, connectors=self.registry)
        self.assertFalse(self.fake.calls)

    def test_read_history_and_final_step(self):
        context = RunContext()
        model = Model()
        _run_chat("Read", model, max_steps=2, metrics=None, connectors=self.registry, context=context)
        self.assertIn("synthetic data", model.requests[1][0][-1]["content"])
        self.assertFalse(model.requests[1][1])
        self.assertEqual(context.messages, [{"role": "user", "content": "Read"},
                                            {"role": "assistant", "content": "Record found"}])
        self.assertEqual(self.fake.calls, [(self.fake.state, "fake_read", {"id": 3})])

    def test_cli_and_web_match(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        commands = ["/connectors", "/connectors fake", "/chat", "Read"]
        terminal, browser = Model(), Model()
        with (patch("builtins.input", side_effect=commands + ["/quit"]),
              contextlib.redirect_stdout(io.StringIO()) as output,
              patch("inquiry_loop.cli.Path.cwd", return_value=root)):
            cli.run_interactive(terminal, backend="stub", connectors=self.registry)
        web = Controller(db=None, workspace=root, backend="stub", model=None, model_path=None,
                         base_url=None, max_steps=4, connectors=self.registry)
        web.models = InteractiveModels(None, "stub", browser)
        self.addCleanup(web.close)
        notices = []
        for command in commands:
            web.dispatch(command, lambda kind, data: notices.append(data.get("message")))
        status = "fake · enabled · fixture · Chat tools: fake_read"
        self.assertEqual(output.getvalue().count(status), 2)
        self.assertEqual(notices.count(status), 2)
        self.assertEqual(web.state()["connectors"], self.registry.status())
        self.assertEqual(len(self.fake.calls), 2)
        self.assertEqual(terminal.requests, browser.requests)
        self.assertEqual([s["function"]["name"] for s in browser.requests[0][2]], ["fake_read"])
        self.assertEqual(browser.tool_schemas[0]["function"]["name"], "run_shell")
