# Inquiry Loop

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![MLX](https://img.shields.io/badge/Local%20Inference-MLX-orange)
![llama.cpp](https://img.shields.io/badge/Local%20Inference-llama.cpp-orange)
![Tavily](https://img.shields.io/badge/Web%20Search-Tavily-green)
![TypeSafe Jev](https://img.shields.io/badge/Evidence%20Checks-Jev-purple)
![SQLite](https://img.shields.io/badge/Run%20Tracing-SQLite-blue)

Inquiry Loop is a Python CLI, local FastAPI web app, and [Tauri desktop client for macOS and Linux](docs/desktop.md) for chat, coding, and cited web research. Use `/chat` for a conversation, `/code` for an agent that can read and edit files, inspect Git history and changes, and use tool results to decide what to do next, or `/research` for answers grounded in Tavily search results. Switch between local MLX models, GGUFs running in llama.cpp, models served by Strata, and hosted OpenAI models from the same prompt. SQLite checkpoints let you resume each model and mode’s conversation. For research, TypeSafe Jev’s shadow mode reports how well the retrieved evidence covers the question. Enforce mode can trigger one focused follow-up search when coverage falls short.

## Getting Started

Run commands from the repository root with Python 3.11 or newer. Create a virtual environment and install the CLI dependencies. The offline stub needs no model or API credentials.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 agent.py --stub --no-trace "List the files here"
```

To try the browser interface with the offline stub:

```bash
python3 -m pip install -r requirements-web.txt
python3 -m inquiry_loop.web --llm stub --workspace .
```

Open `http://127.0.0.1:8765`. Use the controls or enter `/help` in the composer to see the [browser commands](docs/web.md#workflows).

In a second terminal, run `python3 agent.py --dashboard` to [monitor running CLI and web instances](docs/cli.md#standalone-terminal-dashboard) on this machine. The monitor follows engine changes and uses no additional model. On an inference host serving remote clients, use `python3 agent.py --dashboard --engine moe` or `--engine strata` to read server metrics directly.

With MoE Engine, Strata or llama.cpp selected, open the [engine dashboard](docs/web.md#engine-dashboard) in a second tab to follow inference activity, token speeds, and recent requests. The tiles change with the active backend. MoE and Strata can also report hardware usage.

Create `.env` to configure a real model backend:

```bash
[ -f .env ] || cp .env.example .env
```

The CLI, web app and desktop default to MoE. Start the MoE server or [configure your SSH tunnel](docs/desktop.md#remote-inference-with-local-edits). To use OpenAI instead, set `DEFAULT_LLM=openai` and `OPENAI_API_KEY` in `.env`. Use `--llm` to override the setting for one launch.

```bash
python3 agent.py "List the files here and summarize requirements.txt"
python3 agent.py --interactive
```

At the interactive prompt, use `/chat` for text chat, `/code` for the general agent with tools, or `/research` for cited web research. Type `/status` to see the engine, model, mode, and reasoning effort. Use `/model openai`, `/model strata`, `/model moe`, `/model mlx`, or `/model llama` to switch engines and stay in the same mode. With tracing enabled, returning to a model restores its conversation for that mode. [Interactive commands](docs/cli.md#interactive-sessions)

Use `/models openai gpt-6.2` to see matching models available to your API project, then `/model openai MODEL_ID` to switch. For startup, pass `--llm openai --model MODEL_ID` or set the automatic default with `AGENT_MODEL` in `.env`. Use `/effort high` to set reasoning effort for the current supported model. [OpenAI configuration](docs/cli.md#openai-models-and-reasoning-effort)

For **MoE Engine**, start the separate moe-profiler server, then run `python3 agent.py --llm moe -i` or select **MoE Engine** in the web model library. [Setup](docs/cli.md#moe-engine) · [Dashboard](docs/web.md#moe-engine)

For Strata, set `STRATA_BASE_URL` in `.env` to the endpoint on this machine or another reachable host. In the web Model library, select **Strata** and click **List models**. In the CLI, use `/models strata` and `/model NUMBER`, or start with `python3 agent.py --llm=strata -i`. [Strata configuration](docs/cli.md#strata)

### Create a reusable skill

In the browser or the macOS or Linux desktop app, select a workspace, switch to **Code** and open [Skill Builder](docs/web.md#skill-builder). Enter instructions and a matching example, choose **Build with model** to expand your brief or **Preview as written** to use it directly, then review and choose **Apply change**. You can also [build skills in the CLI](docs/cli.md#creating-and-managing-skills) or ask `$skill-creator` to draft a workflow with a tool-capable model.

Before installing, [validate the full draft and copy a redacted JSON report](docs/web.md#validate-skill-and-share-results) or [verify a draft in Docker](docs/web.md#verify-in-docker) from the review dialog. Run standalone Python, Rust, C++, C or Go checks against the staged package.

The installed [Deployment Advisor](docs/web.md#use-the-advisor-directly) can request one approved host probe and return measurements directly to the active model. Use [Repair and retest](docs/web.md#repair-a-failed-helper) for failed draft helpers.

For host-specific scripts, [review a native run](docs/web.md#verify-on-the-local-machine) on local macOS or Linux. Only approve trusted code. It runs with your account permissions.

### Run a local GGUF with llama.cpp

Install the unified `llama` CLI or `llama-server` and download an instruct GGUF with a tool-aware chat template. Inquiry Loop starts a private server when it loads the GGUF and stops it when the model is unloaded or the process exits. [Installation, Hugging Face downloads, and configuration](docs/cli.md#local-gguf-models-with-llamacpp)

```bash
python3 agent.py --llm=llama --model-path /path/to/model.gguf --interactive
```

Set `LLAMA_MODEL_PATH` in `.env` to omit `--model-path`. If the unified binary is at `~/.local/bin/llama`, set `LLAMA_SERVER=~/.local/bin/llama` to select it explicitly.

### Find and download models

After installing the Python dependencies, run `python3 agent.py --stub --no-trace --interactive` to open the prompt before you have a model.

```text
You> /search Qwen3-30B-A3B-Instruct-2507
You> /download mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
You> /models mlx Qwen3
You> /model 1
```

Search returns up to five MLX and GGUF matches with estimated VRAM for model weights when size metadata is available. Inference also needs memory for context and runtime buffers. Use `/search --mlx TERM` or `/search --gguf TERM` to filter. Downloads go to `~/.cache/huggingface/hub` by default and print the command to load the model. If a GGUF repository offers multiple variants, use `/download OWNER/REPO FILENAME` to choose one. Use `/models mlx` or `/models llama` to list cached models offline and `/model NUMBER` to load one. [Model discovery and downloads](docs/cli.md#find-and-download-models)

### Run cited web research

Set `TAVILY_API_KEY` for web search. Set `TYPESAFE_API_KEY` for the default Jev evidence check, or skip Jev as shown here. With `LLAMA_MODEL_PATH` configured, add `--llm=llama` to synthesize the answer locally.

```bash
python3 agent.py --research --evidence-check off \
  'Which gpt-oss models did OpenAI announce in August 2025, and under what license?'
```

The general agent runs tools with your user permissions. Hosted models may receive tool output; web research can contact Tavily and TypeSafe even with a local model. Use `--no-trace` to skip local SQLite persistence. See [data handling](docs/cli.md#scope-and-data-handling) before using sensitive inputs.

### Run code and tests in Docker

With Docker running, build the image from the repository root, then start either interface:

```bash
docker build -f docker/development.Dockerfile -t inquiry-loop-dev:local .
# CLI
python3 agent.py --interactive --dev-image inquiry-loop-dev:local
# Or web
python3 -m inquiry_loop.web --workspace . --dev-image inquiry-loop-dev:local
```

To reuse the image on future launches, set `INQUIRY_DEV_IMAGE=inquiry-loop-dev:local` in Inquiry Loop’s `.env` and restart. You can then omit `--dev-image`. Web Code mode still needs `--workspace`. Check `/status` for the configured image.

Select a tool-capable model and enter `/code`. Ask it to run `python3 -m unittest discover` or build a program with GCC, G++, Rust, Cargo, Go, or Make. Commands run in an offline copy. Build outputs last for the request; ask the agent to use `write_file` for edits you want to keep. [Runner setup and limits](docs/cli.md#compile-and-run-workspace-code) · [Run tests from the browser](docs/web.md#run-inquiry-loop-tests-from-the-browser)

### Attach a screenshot

With a vision-capable model in Chat or Code, use `/attach PATH` in the CLI or **+ Attach image** in the browser, then ask your question. For a one-shot request, run `python3 agent.py --image screenshot.png "Explain this dashboard."` On macOS, `/paste` attaches a clipboard image in the CLI. [CLI instructions](docs/cli.md#attach-an-image) · [Browser instructions](docs/web.md#workflows)

### Preview workspace images

In `/code`, ask the agent to read a PNG, JPEG, GIF, or WebP file. In the browser, enable **Show tool calls** and expand `read_file_image` to see the preview. A preview does not mean the model received the image. [Check backend support](docs/limitations.md#image-input-by-backend).

## Documentation

- [Known limitations and image support](docs/limitations.md)
- [macOS and Linux desktop client and SSH inference](docs/desktop.md)
- [Windows 11 x64 desktop preview (M1)](docs/desktop.md#windows-11-x64-preview)
- [Local web interface](docs/web.md)
- [CLI and configuration](docs/cli.md): backends, research modes, interactive sessions, and data handling
- [Architecture](docs/architecture.md): workflows and repository layout
- [Optional Go worker](docs/worker.md) for local llama.cpp or fixture monitoring via `--worker-status` and `/worker`
- [Skills and automatic selection](docs/web.md#skills) and [Gmail sign-in on macOS](docs/web.md#gmail-sign-in-on-macos)
- [Skills plan v2](docs/skill-plan-v2.md) for portable skill creation, verification and distribution
- [Tests and benchmarks](docs/benchmarks.md): commands, findings, and recorded results

## License

Copyright 2026 Gordon Pusnik and contributors. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
