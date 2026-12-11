# CLI guide

Run these commands from the repository root. See the [Getting Started](../README.md#getting-started) for installation, or run `python3 agent.py --help` for all options.

## Configuration

| Setting | Used by |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI model requests. `AGENT_MODEL` overrides the default `gpt-4o-mini`. |
| `OPENAI_REASONING_EFFORT` | Initial reasoning effort for GPT-6.2 Sol and Astra. Values are `low`, `medium`, `high`, and `max`. Defaults to `medium`. |
| `LLAMA_MODEL_PATH` | Default local GGUF file for `--llm=llama`. `--model-path` overrides it for one run. |
| `LLAMA_SERVER` | Optional path to the unified `llama` or standalone `llama-server` executable. |
| `TAVILY_API_KEY` | Ranked search with Tavily, the general-agent default and the research-mode provider. |
| `SEARCH_PROVIDER` | General-agent search only. Set `instant-answer` for limited, keyless lookup instead of Tavily. |
| `TYPESAFE_API_KEY` | Jev evidence checks. `JEV_MODEL` selects a model version and defaults to `jev-latest`. |

Set credentials in `.env` or in the environment. Existing environment variables take precedence. `.env` and the default `.agent/` trace directory are ignored by Git. Keep [`.env.example`](../.env.example) limited to placeholders.

## General agent

```bash
python3 agent.py "List the files here and summarize requirements.txt"
python3 agent.py --llm=mlx --interactive
```

The general agent can use `list_dir`, `read_file`, `search_file`, `write_file`, `run_shell`, and `search_web`. File reads return a continuation offset for large files. The CLI reports partial inspection when the recorded reads leave gaps. `run_shell` launches allowlisted executables, including `git`, with output and time limits. In `/code` mode, you can ask the agent to run commands such as `git status --short`, `git diff`, or `git log -5 --oneline`. The default run budget is 16 model responses, including the final answer. Use `--max-steps` to change it.

In `/code` mode, ask the agent to edit a file and save it. The `write_file` tool can replace one exact excerpt by supplying `old_text` and the replacement `content`. An absent or repeated excerpt leaves the file untouched. With only `path` and `content`, the tool saves a complete UTF-8 file.

To check search by itself or ask the general agent for sources, run:

```bash
python3 -c 'from inquiry_loop.providers.web_search import search_web; print(search_web("Python asyncio Queue shutdown documentation", max_results=3))'
python3 agent.py "Find the official Python asyncio Queue.shutdown documentation and cite its URL."
```

## Research mode

```bash
python3 agent.py --research 'Which gpt-oss models did OpenAI announce in August 2025, and under what license?'
```

One-shot `--research` requires a standalone question and a real synthesis backend; it cannot be combined with `--interactive`, `--resume`, or `--stub`. In an interactive session, type `/research` and then enter a standalone public question. Each question can be up to 400 characters and 50 words. The CLI saves research turns in a separate research conversation and presents each question to the model on its own. Enter `/new` to start a fresh session in the general agent mode.

```text
You> /research
Research mode (evidence check: shadow, threshold: n/a). Enter a standalone public question.
You> What is the capital of Canada?
```

Jev shadow checking runs by default. A line such as `Jev evidence check (shadow) — supported (72%, jev-1.14.0)` appears below the answer. The percentage is Jev’s probability for the evidence-coverage label, not the probability that the answer is correct. Use `--research --evidence-check off` or interactive `/research off` to skip Jev.

Use `/research shadow 0.5` to compare Jev’s probability for `supported` with a 50% threshold. The CLI reports the comparison alongside Jev’s original verdict. Shadow mode still uses one search and the baseline synthesis.

To opt into one focused follow-up search:

```bash
python3 agent.py --research --evidence-check enforce --evidence-threshold 0.60 \
  'Which gpt-oss models were announced, and when did they become available?'
```

In an interactive session, use `/research enforce` or `/research enforce 0.65`. The provisional cutoff is `0.60` unless overridden. Enforcement considers a follow-up when Jev returns `partial`, `insufficient`, `supported` below the cutoff, or when Tavily returns no usable excerpts. The model proposes one query targeting the evidence gap. Python rejects invalid or repeated queries, merges up to five new usable excerpts without duplicating URLs, and rechecks if the usable evidence changes. The CLI shows why it searched again and any available before-and-after judgments. The synthesis prompt asks the model to separate supported findings from what remains unresolved.

Research checks candidate source URLs before sending excerpts to Jev or the model. It drops links that return HTTP 404 or 410, including after a redirect. A short timeout or other inconclusive response keeps the source eligible. Links can still change after the check.

Research expands comma-separated citations such as `[S1, S2]` to `[S1] [S2]` and allows punctuation after inline citations. Each ID must refer to a retrieved source. Inquiry Loop builds the source links from the retrieved URLs. Enforce accepts the follow-up plan as raw JSON or as one fenced JSON block with no surrounding prose. The same query validation applies to both forms.

A Jev error alone never triggers a search; coverage is reported as unassessed. An unsuccessful follow-up leaves the initial excerpts available. Enforcement is capped at two searches, two Jev checks, and two LLM calls. With `--max-steps 1`, it reserves the single model call for the answer. Enforcement is not yet validated to improve citation support on held-out questions; see the [benchmark guide](benchmarks.md#search-and-research).

## Interactive sessions

Use the Left and Right arrow keys to move within a question before submitting it. This works in a terminal when Python has `readline` support.

| Command | Behavior |
| --- | --- |
| `/models openai\|mlx\|llama [TERM]` | List OpenAI project model IDs or cached local models. Optionally filter the results. |
| `/model NUMBER` | Select an entry from the latest successful `/models` list. |
| `/model delete NUMBER` | Preview and confirm deletion of one MLX or GGUF entry from the latest local model list. |
| `/model delete retry` | Review and retry a deletion that removed only part of the previewed file set. |
| `/model unload` | Close the resident local model, including one retained while OpenAI is active. |
| `/model openai MODEL_ID` | Select a specific model ID on the configured OpenAI API project. |
| `/model mlx SNAPSHOT_PATH` or `/model llama GGUF_PATH` | Load a local snapshot or GGUF. Quote paths containing spaces. |
| `/model openai\|mlx\|llama` | Switch to that engine's configured model and keep the active research settings. |
| `/effort [low\|medium\|high\|max]` | Show or set reasoning effort for a supported OpenAI model. |
| `/tool_calls on\|off` | Show or hide tool activity and skipped-source notices in the current CLI process. Defaults to on. |
| `/chat` | Enter text chat and restore its conversation for the current model. Chat makes a single model call per turn and uses no tools. |
| `/code` | Enter the general agent and restore its tool-using conversation. This is the default at launch. |
| `/search [--mlx\|--gguf] TERM` | Find up to five local models on Hugging Face. |
| `/download OWNER/REPO [FILENAME]` | Cache a model snapshot or selected file and print its load command when available. |
| `/status` | Show the active engine, model, cached revision where available, mode, and reasoning effort. In research mode, include the evidence setting and threshold, for example `Mode: research (enforce, threshold: 0.65)`. The threshold is `n/a` in off mode and in shadow mode without an explicit threshold. Works with `--no-trace`. |
| `/research [off\|shadow [threshold]\|enforce [threshold]]` | Switch to research in the current session. With no argument, use `shadow`. |
| `/new` | Start a fresh conversation in Code mode while keeping the model loaded. The first request creates a saved session in the selected mode when tracing is enabled. |
| `/sessions` | List saved sessions and backend identities. |
| `/session ID rename "TITLE"` | Rename a saved session by full ID or unique prefix. |
| `/session delete ID` | Delete one saved session by full ID or unique prefix, including its runs and trace events. |
| `/session delete all` | Delete every saved session and its traces from the current database. |
| `/resume ID` | Restore a completed conversation checkpoint using a full session ID or unique prefix. |
| `/stats [ID]` | Inspect run statuses, durations, model calls, and token throughput. |
| `/help` | List interactive commands, one entry per line. |
| `/quit` | Exit the interactive session. |

For example, with a local GGUF loaded:

```text
You> /status
Engine: llama
Model: /path/to/model.gguf
Mode: chat
Reasoning effort: unavailable
```

For llama.cpp, `/status` shows the path selected by `--model-path` or `LLAMA_MODEL_PATH`, including the GGUF filename when it comes from a Hugging Face snapshot. For MLX, it shows the model repository ID or local model directory.

Use `/model` to switch without exiting. It keeps the current mode. An engine name alone selects its configured default from `.env`. An explicit ID or path applies to the running process. The CLI keeps a local model resident during a switch to OpenAI and unloads it before loading a different local model. Traced conversations stay with the backend, model, cached revision, and mode that created them. Returning to that combination restores its active conversation.

Use `/new` followed by `/chat` or `/research` to start fresh in that mode. The reset clears the active conversation for every model and mode. Use `/sessions` and `/resume ID` to return to an earlier saved conversation.

The default database is `.agent/sessions.sqlite3`. Use `--db PATH` to choose another location or `--no-trace` to work without persistence. With tracing disabled, mode switches still work and each request starts with fresh history. Resume requires the original backend, model identity, and working directory. It restores the mode and last completed checkpoint without replaying tool calls. Research resumes in shadow mode in a new CLI process. From the command line, use `python3 agent.py --resume ID --interactive`, or give `--resume ID` a follow-up request. Select the original backend and model if they differ from the defaults.

Deletion takes effect immediately. If a session targeted for deletion is running in another process, the command fails and keeps all saved sessions. After you delete the active session, your next request starts a fresh conversation in the current mode.

With `/tool_calls off`, tools continue to run and their events are saved when tracing is enabled. Answers, run outcomes, and Jev verdicts stay visible.

Each run’s timing summary starts with the selected backend (for example, `mlx processed request in …`) and reports elapsed time and tokens per second when available. Interactive mode reports model initialization separately. Local decode speed and API request throughput use different timing bases.

### Compare a local model with OpenAI

Start with `python3 agent.py --stub --interactive` to pick models from the prompt. Use the numbers shown by your cache listing. The OpenAI listing uses your project's configured endpoint and credentials. It shows the IDs available to that project. Individual models may support different modes or tools.

```text
You> /chat
You> /models mlx Qwen
You> /model 1
You> Explain SQLite transactions in two sentences.
You> /models openai gpt-6.2
You> /model openai gpt-6.2-sol
You> /effort low
You> Explain SQLite transactions in two sentences.
You> /model openai gpt-6.2-astra
You> Explain SQLite transactions in two sentences.
You> /models mlx Qwen
You> /model 1
You> /status
```

After the final switch you are back in your MLX chat. OpenAI reasoning effort is remembered per model during the process. To start directly with an OpenAI model, pass `--llm=openai --model MODEL_ID`. Use a fresh `/research` question for a cited comparison. Each research request uses only that question and its retrieved evidence.

## Find and download models

In an interactive session, `/search TERM` lists up to five Hugging Face model IDs, alternating MLX and GGUF matches ranked by downloads within each format. Results show estimated VRAM for weights when size metadata is available. The context cache and runtime buffers require additional memory. Use `/search --mlx TERM` or `/search --gguf TERM` to select one format. Use `/download OWNER/REPO` to cache a model by ID. Both commands contact Hugging Face directly. After installing the Python dependencies, run `python3 agent.py --stub --no-trace --interactive` to use them before you have a model.

```text
You> /search Qwen3-30B-A3B-Instruct-2507
You> /download mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
You> /search --gguf Qwen3-30B-A3B-Instruct-2507
You> /download bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF
You> /download bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
You> /models llama Qwen3
You> /model 1
```

A repo with multiple GGUF variants lists filenames and download sizes in GiB so you can select a quantization in the next command. The size includes all shards for a split variant. If Hugging Face lacks complete size metadata, the CLI prints `size unknown`. The selected variant's shards download together and the load command uses the first shard. Other model repos download as snapshots unless you specify a file. Downloads go to the Hugging Face cache, normally `~/.cache/huggingface/hub`. The local `/models` commands read this cache offline and show complete candidates with their revision and weight size. To use a different cache for downloads and listings, export `HF_HUB_CACHE` before launching the CLI. For a gated repo, request access on Hugging Face and authenticate with `hf auth login`.

Both the CLI and web app accept `HF_TOKEN` in the project’s `.env` for Hub search and downloads. A nonempty shell environment value takes precedence. Without either, Hugging Face can use the login saved by `hf auth login`. A read token must have access to the repository, and gated models require access approval on Hugging Face.

After downloading, run the printed `/model` command or pick the model from the cache list. To start a future session with the same snapshot, pass its path with `--llm=llama --model-path PATH` or `--llm=mlx --model-path PATH`. Keep using the original `--llm=mlx --model OWNER/REPO` selection when resuming a legacy session saved with the repository ID.

### Delete a cached model

List local models with `/models mlx` or `/models llama`, then run `/model delete NUMBER`. Check the revision, filenames, and estimated disk space before confirming. For split GGUFs this removes all shards of the selected variant. An MLX snapshot that also contains GGUFs keeps the GGUFs and shared metadata. Cache files referenced by other revisions are preserved. If another Inquiry Loop process has the revision loaded, use `/model unload` there first. Run `/model delete retry` if a deletion reports remaining files.

Deletion applies to the configured Hugging Face cache. Conversations and run traces stay in SQLite. You can resume them after restoring the same model revision. Selecting a configured MLX repository again may download the deleted files.

Outside Inquiry Loop, use `hf models ls --search TERM --filter mlx --limit 5` (or `--filter gguf`) and `hf download OWNER/REPO [FILENAME]`. [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli)

## Model backends

| Backend | Run command | Setup |
| --- | --- | --- |
| **OpenAI** | `python3 agent.py --llm=openai -i` | Set `OPENAI_API_KEY`. This is the default backend. |
| **MLX-LM** | `python3 agent.py --llm=mlx -i` | Apple Silicon with compatible weights. Code mode requires a tokenizer with native tool calling. Use `--model` for a model repository or `--model-path` for a local directory. |
| **llama.cpp** | `python3 agent.py --llm=llama --model-path /path/to/model.gguf -i` | Install the unified `llama` CLI or `llama-server` and use a local instruct GGUF with a tool-aware chat template. |
| **Strata** | `python3 agent.py --llm=strata -i` | Start Strata and load a model. Copy the serving URL and model ID from its Serving screen. |
| **AirLLM** | `python3 agent.py --llm=airllm --model-path /path/to/Qwen3-snapshot -i` | Experimental Apple Silicon backend. Install compatible AirLLM and MLX packages separately and supply a local dense Qwen3 snapshot. |
| **Offline stub** | `python3 agent.py --stub --no-trace` | Runs a fixed file-tool demonstration with Python’s standard library. |

For MLX, set `MLX_MODEL` in `.env` or select a model on the command line. The built-in fallback is `mlx-community/Qwen3-4B-4bit`. The example config selects `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`. First use may download the selected weights, which are kept in the Hugging Face cache. `MLX_MAX_TOKENS` and `MLX_MAX_CONTEXT_TOKENS` control output and total context. The prompt must fit within the context after reserving the output budget.

MLX models without native tool calling can run in `/chat` and synthesize answers in `/research`. If the tokenizer has no chat template, Inquiry Loop supplies a plain-text conversation prompt. Prefer an instruct checkpoint for following chat or citation instructions. Choose a tool-capable model such as the default Qwen3 for `/code` or a one-shot task that uses tools.

By default, Inquiry Loop asks the MLX chat template to disable thinking. Set `MLX_REASONING_BUDGET=1024` to request thinking and cap it at 1,024 tokens per model call on models with recognized reasoning delimiters. Models without those delimiters run with thinking disabled. Set `0` to request no thinking or `-1` to request thinking without a separate cap. Thinking tokens and delimiters share the overall `MLX_MAX_TOKENS` budget.

Set `MLX_TIMEOUT=300` for a five-minute limit on each MLX model call. Inquiry Loop checks the deadline between prompt prefill chunks and generated tokens. An in-flight GPU operation can finish before the timeout takes effect. Model loading and external searches have their own timing. The timeout is disabled by default or with `0`. Restart Inquiry Loop after changing these settings.

For Strata, set `STRATA_BASE_URL` and `STRATA_MODEL` in `.env`, or pass `--base-url` and `--model`. The default endpoint is `http://127.0.0.1:8080/v1`, and the client automatically selects the model when the server lists exactly one. Set `STRATA_API_KEY` if the server requires it. `STRATA_MAX_TOKENS` sets the output budget.

### OpenAI models and reasoning effort

Choose `gpt-6.2-sol` or `gpt-6.2-astra` with `--model` at startup or with `/model openai MODEL_ID` during a session. Both use the OpenAI Responses API for chat, coding tools, and research synthesis. The default `gpt-4o-mini` uses Chat Completions. Set `AGENT_MODEL` in `.env` to change the startup default. [OpenAI model guide](https://developers.openai.com/api/docs/guides/latest-model)

```bash
OPENAI_REASONING_EFFORT=medium python3 agent.py --llm=openai --model gpt-6.2-sol --interactive
```

Use `/effort` to see the current effort and `/effort low`, `/effort medium`, `/effort high`, or `/effort max` to change it. The setting applies to subsequent requests and persists when you switch away from the model and back in the same process. Local models and legacy OpenAI models report effort as unavailable.

The Responses adapter sends requests with `store=false`. Tracing stores replayable Responses items, including encrypted reasoning, in the local SQLite checkpoint so chat and code can resume. Research still sends each question and its evidence independently. [OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning#preserve-reasoning-without-stored-responses)

### Local GGUF models with llama.cpp

Install the [unified llama CLI](https://llama.app/docs/installation) or use a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) for your platform. Inquiry Loop looks for `llama-server` and then `llama` on your PATH. You can set `LLAMA_SERVER` to an explicit executable path, such as `LLAMA_SERVER=~/.local/bin/llama` in `.env`. Inquiry Loop invokes `llama serve` for the unified CLI, binds to loopback, and stops the server when the session exits. For general agent tasks, choose a GGUF with a [tool-aware Jinja chat template](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md).

```bash
python3 agent.py --llm=llama --model-path /path/to/model.gguf "List the files here"
python3 agent.py --llm=llama --model-path /path/to/model.gguf --interactive
python3 agent.py --llm=llama --model-path /path/to/model.gguf --research --evidence-check enforce "What is the population of Phoenix?"
```

Set `LLAMA_MODEL_PATH` in `.env` to omit `--model-path`. Saved sessions use the Hugging Face snapshot path for cached GGUFs and the resolved file path for other GGUFs. Older sessions keyed by the resolved file path can still be resumed with the corresponding model. Set `LLAMA_CONTEXT_SIZE` (default `8192`), `LLAMA_MAX_TOKENS` (default `2048`), `LLAMA_GPU_LAYERS` (default `999`, use `0` for CPU), or `LLAMA_TIMEOUT` (default `300` seconds) to suit the model and hardware.

When a llama.cpp request runs out of context, Inquiry Loop retries with fewer complete prior conversation turns. It keeps the current request and its tool results together and reports how many turns it omitted. The full history stays in the saved session. If the current task alone exceeds the window, narrow the task or increase `LLAMA_CONTEXT_SIZE`.

Set `LLAMA_REASONING_BUDGET=1024` in `.env` to cap thinking per completion on compatible models such as Gemma 4. Thinking uses part of `LLAMA_MAX_TOKENS`, so leave room for the answer. Set `0` to end thinking immediately or `-1` for unrestricted thinking within the overall output limit. Leaving the setting unset uses the server default. This requires a llama.cpp build with `--reasoning-budget`. Restart Inquiry Loop after changing `.env`. The run trace records the configured budget.

When a llama.cpp model call ends at a token limit, the `model_token_limit` trace event records the final attempt's reported prompt and completion token counts and the configured output limit and context size. Counts the server did not report are stored as `null`.

The llama.cpp equivalents of `MLX_MODEL`, `MLX_MAX_TOKENS`, and `MLX_MAX_CONTEXT_TOKENS` are `LLAMA_MODEL_PATH`, `LLAMA_MAX_TOKENS`, and `LLAMA_CONTEXT_SIZE`. For the Qwen3 30B Instruct-2507 model above, download the [Q4_K_M GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF/blob/main/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf) to the same Hugging Face cache as the MLX weights.

```bash
hf download bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF \
  Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --cache-dir "$HOME/.cache/huggingface/hub"
```

Use the `.gguf` snapshot path printed by `hf download` for `LLAMA_MODEL_PATH`.

## Scope and data handling

The general agent’s file tools operate with the running user’s permissions. They can access paths outside the project and overwrite existing files. Use a dedicated working directory or an OS sandbox if you need to limit that access.

With hosted inference, tool observations can be sent to the configured provider. MLX, llama.cpp, AirLLM, and a local Strata endpoint keep model execution on your machine. Tavily receives web queries, and TypeSafe receives the public research question and excerpts when Jev is enabled. Hosted incident benchmarks send only public runbook excerpts and synthetic case evidence. SQLite traces can retain requests, excerpts, tool output, and answers.
