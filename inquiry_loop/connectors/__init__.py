"""Explicit, process-local connector registration and read permissions."""

from copy import copy, deepcopy
from dataclasses import dataclass
import os
import re
from typing import Protocol

from inquiry_loop.cancellation import RequestCancelled

HELP = "/connectors [NAME] list or inspect · /connectors gmail connect|refresh|disconnect|revoke"


def configured_registry():
    registry = Registry()
    path = os.environ.get("INQUIRY_GMAIL_CLIENT_FILE", "").strip()
    if path:
        from .gmail import Gmail
        registry.register(Gmail(path))
    return registry


@dataclass(frozen=True)
class Account:
    """Public state only. Change revision on every authorization transition."""

    label: str = ""
    enabled: bool = False
    grants: frozenset[str] = frozenset()
    revision: int = 0


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    capability: str
    read_only: bool = False


class Connector(Protocol):
    name: str
    tools: tuple[Tool, ...]

    def account(self) -> Account: ...

    def allows_model(self, account: Account, model) -> bool:
        """Decide whether this account may share results with this model."""
        ...

    def execute(self, account: Account, tool: str, arguments: dict):
        """Use the supplied account revision or fail closed if it has changed."""
        ...


def _adapter_call(method, *args):
    # Service exceptions may contain request URLs, headers or response bodies.
    try:
        return method(*args)
    except RequestCancelled:
        raise
    except Exception:
        raise RuntimeError("Connector unavailable. Check the account and retry.") from None


def _allowed(account, tool):
    # Write grants alone will never authorize a send. M4 adds explicit approvals.
    return bool(account.label and account.enabled is True and tool.read_only is True
                and tool.capability in account.grants)


@dataclass(frozen=True)
class _Binding:
    connector: Connector
    account: Account
    tool: Tool
    validator: object


class RequestTools:
    """The only dispatch table available to a single Chat request."""

    def __init__(self, model, source, bindings):
        self.model = model
        self._source = source
        self._bindings = bindings

    def dispatch(self, name, arguments):
        binding = self._bindings.get(name) if isinstance(name, str) else None
        if binding is None:
            raise PermissionError("Connector tool unavailable.")
        current = _adapter_call(binding.connector.account)
        if (current != binding.account or not _allowed(current, binding.tool)
                or _adapter_call(binding.connector.allows_model, current, self._source) is not True):
            raise PermissionError("Connector access changed. Start a new request.")
        if not isinstance(arguments, dict) or not binding.validator.is_valid(arguments):
            raise ValueError("Invalid connector arguments.")
        return _adapter_call(binding.connector.execute, current, name, arguments)


class Registry:
    def __init__(self):
        self._connectors = {}
        self._tools = {}

    def register(self, connector: Connector):
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError

        name = connector.name
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name) or name in self._connectors:
            raise ValueError("Invalid or duplicate connector name.")
        pending = {}
        for tool in deepcopy(connector.tools):
            if (not tool.name.startswith(name + "_") or not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", tool.name)
                    or tool.name in self._tools or tool.name in pending):
                raise ValueError("Invalid or duplicate connector tool name.")
            if (not tool.capability or tool.parameters.get("type") != "object"
                    or tool.parameters.get("additionalProperties") is not False):
                raise ValueError("Declare a capability and a closed object parameter schema.")
            try:
                Draft202012Validator.check_schema(tool.parameters)
            except SchemaError:
                raise ValueError("Invalid connector parameter schema.") from None
            pending[tool.name] = (connector, tool, Draft202012Validator(tool.parameters))
        self._connectors[name] = connector
        self._tools.update(pending)

    def status(self):
        rows = []
        for name, connector in sorted(self._connectors.items()):
            try:
                account = _adapter_call(connector.account)
            except RuntimeError:
                rows.append(dict(name=name, account="", state="unavailable", tools=[]))
                continue
            state = "unconfigured" if not account.label else "enabled" if account.enabled else "disabled"
            tools = sorted(tool.name for owner, tool, _ in self._tools.values()
                           if owner is connector and _allowed(account, tool))
            rows.append(dict(name=name, account=account.label, state=state, tools=tools))
        return rows

    def command(self, args, *, cancellation=None):
        if args and args[0] == "gmail" and "gmail" not in self._connectors:
            raise ValueError("Gmail requires a local session. Set INQUIRY_GMAIL_CLIENT_FILE to the "
                             "absolute path of your Google Desktop app JSON and restart Inquiry Loop.")
        if len(args) == 2:
            connector = self._connectors.get(args[0])
            if args[1] in getattr(connector, "actions", ()):
                return connector.manage(args[1], cancellation)
        if len(args) > 1 or (args and args[0] not in self._connectors):
            raise ValueError("Unknown connector or arguments. Use " + HELP)
        lines = []
        for row in self.status():
            if not args or row["name"] == args[0]:
                tools = ", ".join(row["tools"]) or "none"
                lines.append(f"{row['name']} · {row['state']} · {row['account'] or 'no account'} · Chat tools: {tools}")
        return "\n".join(lines) or "No connectors registered."

    def bind(self, mode, model):
        if (not self._tools or mode != "chat" or getattr(model, "supports_tools", True) is False
                or getattr(model, "_tool_markers", True) is None):
            return None
        attrs = [attr for attr in ("tool_schemas", "tools")
                 if isinstance(getattr(model, attr, None), (list, tuple))]
        if not attrs or not any(getattr(model, attr) for attr in attrs):
            return None
        accounts = {}
        for name, connector in self._connectors.items():
            try:
                account = _adapter_call(connector.account)
                if account.label and account.enabled and _adapter_call(connector.allows_model, account, model) is True:
                    accounts[name] = account
            except RuntimeError:
                # A failed adapter must not disable other connectors or ordinary Chat.
                continue
        bindings = {}
        functions = []
        for name, (connector, tool, validator) in self._tools.items():
            account = accounts.get(connector.name)
            if account and _allowed(account, tool):
                bindings[name] = _Binding(connector, account, tool, validator)
                functions.append(dict(name=name, description=tool.description, parameters=deepcopy(tool.parameters)))
        if not bindings:
            return None
        scoped = copy(model)
        for attr in attrs:
            schemas = ([{"type": "function", "function": fn} for fn in functions] if attr == "tool_schemas"
                       else [{"type": "function", **fn, "strict": False} for fn in functions])
            setattr(scoped, attr, schemas)
        return RequestTools(scoped, model, bindings)
