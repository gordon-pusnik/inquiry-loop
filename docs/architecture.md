# Architecture

The CLI and local FastAPI web app share the chat, general agent, and research workflows. The Tauri desktop client displays the web app. The [Windows preview](desktop.md#windows-11-x64-preview) has a smaller feature set. The **general agent** follows a propose → execute → observe loop for tasks such as reading files, searching source code, and looking up web sources. **Research mode** searches Tavily and asks the selected LLM for a cited answer. TypeSafe Jev assesses evidence coverage in shadow mode by default; opt-in enforcement can use that judgment to run one focused follow-up search. All three workflows share the model adapters and session store.

```mermaid
flowchart TD
    Clients["Python CLI and FastAPI web app"]
    Clients --> Agent["General agent loop"]
    Clients --> Research["Research workflow"]
    Clients -->|"/search and /download"| Hub["Hugging Face Hub"]
    Hub -->|Weights and model files| Cache[("Local Hugging Face cache")]

    Agent -->|Request tool| Tools["Host file and image tools, restricted shell, web search"]
    Agent -->|"run_workspace with --dev-image"| Runner["Development runner"]
    Runner -->|Copy filtered workspace| Container["Offline Docker container"]
    Container -->|Output and exit status| Agent
    Tools -->|Return observation| Agent
    Tools -->|Default web search| Web["Tavily Search API"]
    Agent <--> Models["MoE Engine, OpenAI, MLX-LM, llama.cpp, Strata, AirLLM, and offline stub"]
    Agent -->|Final answer| Output["Answer, evidence judgment when available, and run metrics"]

    Research -->|Initial search| Tavily["Tavily Search API"]
    Tavily -->|Up to five usable excerpts| Evidence["Question and source excerpts"]
    Evidence --> Synthesis["Cited answer synthesis"]
    Synthesis <--> Models
    Synthesis -->|Validated citation IDs| Output
    Evidence -.->|Coverage check| Jev["TypeSafe Jev"]
    Jev -.->|Evidence judgment| Output
    Jev -.->|Enforce mode: low coverage| Followup["Plan one focused follow-up"]
    Followup -->|If valid and distinct| Tavily

    Clients -.->|Run events and completed history| SQLite[("Local SQLite session store")]
```

The Python application controls tool execution and request budgets. Research uses one Tavily search in `off` and `shadow` modes; in `enforce` mode Python can authorize one additional search, never a loop. Only the general agent executes model tool calls. Research drops confirmed dead links before evidence selection and validates citation IDs against the retained links. Jev assesses evidence coverage for the question. Tavily and TypeSafe are called through HTTP APIs, not MCP.

The llama.cpp adapter starts a loopback server for the selected GGUF, sends chat completions to it, and stops the process when the session closes. The shared agent loop executes any tools the model requests. [llama.cpp setup](cli.md#local-gguf-models-with-llamacpp)

The interactive `/search` and `/download` commands call Hugging Face through its SDK. They operate independently of the loaded model and write downloads to the shared Hugging Face cache. [Model discovery and downloads](cli.md#find-and-download-models)

## Workspace skills

The CLI and web controller share the [skill registry](../inquiry_loop/skills/) and [change manager](../inquiry_loop/skills/management.py). In Code mode, [Skill Builder](web.md#skill-builder) loads an enabled managed skill through `GET /api/skill-builder?name=NAME`. A `POST /api/skill-builder` validates a new definition or revision and returns a preview. The CLI equivalents are `/skill fields NAME` and `/skill build JSON`. Both use the same validation and approval flow as model-generated drafts. Only `/skill apply TOKEN` writes the reviewed change. Pending previews are held in memory.

## Engine dashboard

FastAPI serves the [dashboard](web.md#engine-dashboard) at `GET /dashboard`. While visible, [dashboard.js](../inquiry_loop/web/static/dashboard.js) polls `GET /api/dashboard` every three seconds, skips overlapping polls, and rebuilds the tiles from each response. The deprecated `/api/strata/dashboard` alias follows the active backend too.

The [API handler](../inquiry_loop/web/app.py) runs monitoring calls in a worker thread so the dashboard can update during inference. Opening the dashboard creates no conversation or model request.

- **MoE Engine** reads `/metrics?json=1` from the MoE server root. The dashboard shows available expert, memory, cache and request metrics.
- **Strata** uses the configured Strata client to fetch `/metrics?json=1` at the server root above `/v1`. The API passes through the JSON object with a `backend` label. This works before model selection when Strata is the startup backend.
- **llama.cpp** combines model properties read at startup, live activity from `/slots`, counters from `/metrics`, and timings from successful completions. The adapter retains up to 12 calls in memory. The dashboard receives selected counters and timings without the slot’s prompt or generated text.

The API returns HTTP 404 for an unsupported backend or an unloaded llama.cpp model. MoE and Strata metrics timeouts return 504. Other retrieval failures return 502. Missing llama.cpp monitoring data leaves the other fields available.

## Development runner

With [`--dev-image`](cli.md#compile-and-run-workspace-code), the CLI and web app use the same workspace tools. `run_shell` still runs restricted commands on the host. Only `run_workspace` starts a container.

1. The first command copies a filtered snapshot into a non-root, offline Linux container. There are no host mounts. The snapshot excludes `.git`, `.env` and `.env.*`, `.agent`, session storage, links, and directories such as `.venv`, `node_modules`, and `target`. Dependencies must be in the image or the copied project.
2. Commands in the same request reuse the container and its build outputs. `write_file` saves to the host workspace and triggers a fresh copy over the scratch files before the next command. Container edits never sync back automatically.
3. A command stops after 60 seconds or if stdout or stderr exceeds 8,000 bytes. On timeout, excessive output, cancellation, or request completion, the runner removes the container and its temporary files. **Stop** does not undo host edits.

## Repository layout

| Path | Role |
| --- | --- |
| [`agent.py`](../agent.py) | Root launcher; use `python3 agent.py`. |
| [`inquiry_loop/cli.py`](../inquiry_loop/cli.py), [`inquiry_loop/agent.py`](../inquiry_loop/agent.py) | Argument parsing, backend selection, interactive sessions, and the general agent loop and tools. |
| [`inquiry_loop/engine.py`](../inquiry_loop/engine.py) | Shared backend construction and tool-free text chat for product callers. |
| [`inquiry_loop/actions.py`](../inquiry_loop/actions.py), [`inquiry_loop/web/`](../inquiry_loop/web/) | Shared workflow setup and model actions, plus the local FastAPI service and browser UI. |
| [`inquiry_loop/web/workspace.py`](../inquiry_loop/web/workspace.py) | Workspace access rules and development tool wiring for both clients. |
| [`inquiry_loop/development.py`](../inquiry_loop/development.py), [`docker/`](../docker/) | Workspace snapshots, Docker command execution and cleanup, and the development image build files. |
| [`inquiry_loop/research.py`](../inquiry_loop/research.py) | Bounded search and cited synthesis, with optional Jev evidence checks. |
| [`inquiry_loop/request_metrics.py`](../inquiry_loop/request_metrics.py), [`inquiry_loop/response_types.py`](../inquiry_loop/response_types.py) | Token-throughput reporting and shared model response types. |
| [`inquiry_loop/session_store.py`](../inquiry_loop/session_store.py), [`inquiry_loop/paths.py`](../inquiry_loop/paths.py) | SQLite sessions, execution events, checkpoints and process locks; shared repository paths. `.env` and `.agent/` stay at the root. |
| [`inquiry_loop/backends/llama_dashboard.py`](../inquiry_loop/backends/llama_dashboard.py) | Extracts llama.cpp slot activity, server counters, cache reuse, and per-call timing data. |
| [`inquiry_loop/backends/`](../inquiry_loop/backends/) | Model adapters for MoE Engine, OpenAI, MLX-LM, llama.cpp, Strata, AirLLM, and the offline stub. |
| [`inquiry_loop/providers/web_search.py`](../inquiry_loop/providers/web_search.py), [`inquiry_loop/providers/jev_eng.py`](../inquiry_loop/providers/jev_eng.py) | Ranked and keyless search providers, and the TypeSafe Jev client. |
| [`inquiry_loop/providers/hub_models.py`](../inquiry_loop/providers/hub_models.py) | Hugging Face model search and downloads for the interactive CLI. |
| [`inquiry_loop/incidents/`](../inquiry_loop/incidents/) | Offline `incident_retrieval.py`, cited explanations and bounded lookups in `incident_diagnosis.py`, separate grades in `incident_grading.py`, and the optional verifier in `incident_grounding.py`. |
| [`benchmarks/`](../benchmarks/) | Benchmark modules and `requirements.txt` for optional retrieval dependencies. Frozen incident JSON and `research_cases.py` are in [`fixtures/`](../benchmarks/fixtures/); recorded `*_report.json` and `*_reviews.json` are in [`results/`](../benchmarks/results/). |
| [`tests/`](../tests/) | Regression tests for tools, research, sessions, model adapters, and benchmarks. |

The incident workflows are benchmark-only: they replay frozen evidence, not live incidents. See the [benchmark guide](benchmarks.md) for module entry points and results.

The browser service runs the shared Python workflows in one native inference thread and streams run events over a same-origin connection. It uses a separate SQLite database by default and checks that Code tools operate within the configured workspace. See the [web guide](web.md).
