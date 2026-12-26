"""Backend selection shared by CLI, browser and desktop launchers."""

import os

from inquiry_loop.paths import ENV_FILE

BACKENDS = ("moe", "strata", "llama", "mlx", "openai", "airllm", "stub")


def add_backend_option(parser):
    parser.add_argument("--llm", choices=BACKENDS, help="Override DEFAULT_LLM (default: moe)")


def startup_backend(parser, explicit):
    if explicit:
        return explicit
    value = os.getenv("DEFAULT_LLM")
    if value is None and ENV_FILE.is_file():
        from dotenv import dotenv_values

        value = dotenv_values(ENV_FILE).get("DEFAULT_LLM")
    backend = (value or "").strip().lower() or "moe"
    if backend not in BACKENDS:
        parser.error(f"DEFAULT_LLM must be one of {', '.join(BACKENDS)}")
    return backend
