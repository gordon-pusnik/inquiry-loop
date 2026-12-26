"""Small synthetic Code comparison. Never execute generated code or expose a real project."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from inquiry_loop import agent
from inquiry_loop.engine import create_model
from inquiry_loop.request_metrics import RequestMetrics
from inquiry_loop.response_types import RunContext
from inquiry_loop.web.workspace import workspace_tools

MODELS = {"qwen4": "qwen4-35b-a3b-instruct-e3-t2-m18", "qwen3": "qwen3-30b-a3b-instruct-2507-m9",
          "gemma": "gemma-4-26b-a4b-it-mlx-4bit-moe", "openai": None}
CASES = {
    "attribute": ("import math\n\ndef location():\n    return math.__file__\n",
                  "Replace only math.__file__ with getattr(math, '__file__', None) so built-ins work.",
                  "math.__file__", "getattr(math, '__file__', None)"),
    "unicode": ('def total(a, b):\n    # Total → sum\n    return a - b\n',
                "Fix total so it adds the two numbers. Keep the Unicode comment and all other text.",
                "a - b", "a + b"),
}
TOOLS = {"list_dir", "read_file", "search_file", "write_file"}


def run_case(model, name):
    source, task, old, new = CASES[name]
    metrics = RequestMetrics()
    calls = []
    errors = 0

    def emit(kind, payload):
        nonlocal errors
        if kind == "tool_started":
            call = payload["call"]
            calls.append((call["name"], call["arguments"]))
        if kind == "tool_result" and "error" in payload["observation"]:
            errors += 1

    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "demo.py"
        path.write_text(source, encoding="utf-8")
        tools = {k:v for k,v in workspace_tools(root).items() if k in TOOLS}
        context = RunContext(emit=emit)
        start = time.monotonic()
        try:
            agent.run_agent("Read and edit demo.py. " + task + " Save the fix and report it briefly.",
                            model, tools=tools, workspace_root=root, context=context, metrics=metrics,
                            verbose=False, max_steps=8)
            status = context.status.value
        except Exception as exc:
            status = type(exc).__name__
        correct = path.read_bytes() == source.replace(old, new).encode()
        totals = {}
        for key in ("prompt_tokens", "completion_tokens"):
            counts = [a.get(key) for a in metrics.attempts]
            totals[key] = sum(counts) if counts and None not in counts else None
        return dict(case=name, status=status, effort=getattr(model, "reasoning_effort", None),
                    reasoning_tokens=sum(a.get("reasoning_tokens") or 0 for a in metrics.attempts), exact_edit=correct, calls=metrics.calls,
                    tool_errors=errors, repeats=len(calls)-len(set(calls)),
                    seconds=round(time.monotonic()-start, 2), **totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=MODELS)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--effort", choices=("off", "low", "high", "xhigh"))
    args = parser.parse_args()
    if args.effort:
        if args.backend != "qwen4":
            parser.error("--effort only applies to Qwen4")
        os.environ["MOE_QWEN4_REASONING"] = args.effort
    if args.extended:
        CASES.update({
            "pagination": (
                "def page(rows, number, size):\n    start = number * size\n    return rows[start:size]\n\ndef count(rows):\n    return len(rows)\n",
                "Make page numbers one-based. Use start = (number - 1) * size and return rows[start:start + size]. Preserve everything else exactly.",
                "start = number * size\n    return rows[start:size]",
                "start = (number - 1) * size\n    return rows[start:start + size]"),
            "defaults": (
                "def collect(value, items=[]):\n    items.append(value)\n    return items\n\ndef reset(items):\n    items.clear()\n",
                "Fix the mutable default in collect. Use items=None and an if items is None: guard assigning items = [] before append. Preserve caller lists, spacing and all other lines.",
                "items=[]):\n    items.append(value)",
                "items=None):\n    if items is None:\n        items = []\n    items.append(value)"),
        })
    if args.thinking and args.backend != "gemma":
        parser.error("--thinking only applies to Gemma")
    os.environ["MOE_GEMMA_THINKING"] = str(args.thinking).lower()
    schemas = [s for s in agent.TOOL_SCHEMAS if s["function"]["name"] in TOOLS]
    model = create_model("openai" if args.backend == "openai" else "moe",
                         model=MODELS[args.backend], tool_schemas=schemas)
    try:
        for name in CASES:
            print(json.dumps(dict(model=model.model, thinking=args.thinking if args.backend == "gemma" else None,
                                  **run_case(model, name))), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
