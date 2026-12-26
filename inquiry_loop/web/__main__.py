"""Launch the local browser interface with one native inference process."""

import argparse
from getpass import getpass
import os
import sys

from inquiry_loop import paths
from inquiry_loop.startup import add_backend_option, startup_backend
from inquiry_loop.agent import MAX_STEPS
from inquiry_loop.development import add_development_options
from inquiry_loop.paths import STATE_DIR


def main(*, desktop=False):
    parser = argparse.ArgumentParser(description=(
        "Open Inquiry Loop on this desktop." if desktop else
        "Serve Inquiry Loop locally or on a private LAN address."
    ))
    if not desktop:
        parser.add_argument("--port", type=int, default=8765)
        parser.add_argument("--lan-host", help="Private IPv4 address on this machine. Requires password authentication.")
    parser.add_argument("--workspace", help="Directory for Code mode")
    add_development_options(parser)
    add_backend_option(parser)
    parser.add_argument("--model")
    parser.add_argument("--model-path")
    parser.add_argument("--base-url")
    parser.add_argument("--db", default=str(STATE_DIR / "web-sessions.sqlite3"))
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--max-steps", type=int,
                        help=f"Model responses per request (default: INQUIRY_MAX_STEPS or {MAX_STEPS})")
    args = parser.parse_args()
    args.llm = startup_backend(parser, args.llm)
    if paths.WINDOWS:
        # Windows file locking and workspace tools are not available in M1.
        args.no_trace = True
        args.dev_image = ""
    if desktop:
        args.lan_host = None
    elif not 1 <= args.port <= 65535:
        parser.error("Use a valid port.")
    if args.model and (args.llm not in {"strata", "moe", "mlx", "openai"} or args.model_path):
        parser.error("--model selects an OpenAI, Strata, MoE Engine, or MLX ID.")
    if args.model_path and args.llm not in {"airllm", "mlx", "llama"}:
        parser.error("--model-path requires a local backend.")
    if args.base_url and args.llm not in {"strata", "moe"}:
        parser.error("--base-url requires Strata or MoE Engine.")
    try:
        import uvicorn
        from inquiry_loop.web.app import is_lan_address
    except ImportError:
        parser.exit(1, "Install the web dependencies with python3 -m pip install -r requirements-web.txt.\n")
    lan_password = None
    if args.lan_host:
        if not is_lan_address(args.lan_host):
            parser.error("--lan-host requires a private IPv4 address assigned to this machine.")
        lan_password = os.environ.pop("INQUIRY_LOOP_WEB_PASSWORD", None)
        if lan_password is None:
            if not sys.stdin.isatty():
                parser.error("Set INQUIRY_LOOP_WEB_PASSWORD when starting LAN mode without a terminal.")
            lan_password = getpass("Choose a LAN password (at least 16 characters): ")
    if desktop:
        from inquiry_loop.desktop import run_window
        run_window(lambda port: build_app(parser, args, port), parser)
        return
    app = build_app(parser, args, args.port, lan_password)
    uvicorn.run(app, host=args.lan_host or "127.0.0.1", port=args.port, proxy_headers=False)


def build_app(parser, args, port, lan_password=None):
    from inquiry_loop.web.app import create_app

    try:
        return create_app(db=None if args.no_trace else args.db, workspace=args.workspace,
                         backend=args.llm, model=args.model, model_path=args.model_path,
                         base_url=args.base_url, max_steps=args.max_steps, port=port,
                         lan_host=args.lan_host, lan_password=lan_password, dev_image=args.dev_image)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
