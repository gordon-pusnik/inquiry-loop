# Local web interface

Open [/worker](http://127.0.0.1:8765/worker) for the [optional Go worker preview](worker.md) in loopback mode. Refresh for a new reading.

Run from the repository root with Python 3.11 or newer.

```bash
python3 -m pip install -r requirements-web.txt
python3 -m inquiry_loop.web --workspace .
```

Open `http://127.0.0.1:8765`. To use a different port, run `python3 -m inquiry_loop.web --workspace . --port 9000` and open `http://127.0.0.1:9000`. MoE is the default. Set `DEFAULT_LLM` in `.env` and restart to change it. Use `--llm stub` for an offline launch. Select a real model in the model library, or start the service with a backend and optional model override.

```bash
python3 -m inquiry_loop.web --llm mlx --workspace /path/to/project
python3 -m inquiry_loop.web --llm llama --model-path /path/to/model.gguf
python3 -m inquiry_loop.web --llm openai --model gpt-6.2-sol
```

The native process uses Metal for MLX on Apple silicon and can run llama.cpp on macOS or Linux when the corresponding executable is installed. To see all startup options, run `python3 -m inquiry_loop.web --help`.

To use Strata, set `STRATA_BASE_URL` in the web server's `.env`, then choose **Strata** in **Model library**. Click **List models** and pick a model, or click **Load default** to use `STRATA_MODEL` or the only model served. You can also start with `python3 -m inquiry_loop.web --llm strata` and optionally pass `--base-url URL` or `--model ID`. The web server connects to the endpoint, so for Strata on another machine use an address reachable from the web server. Restart the web process after editing `.env`. [Strata configuration](cli.md#strata)

## Workflows

For MoE image attachments, select a model that advertises image input. For image attachments with Strata or llama.cpp, configure the vision model on the server running Inquiry Loop. Set `STRATA_VISION_MODELS` if Strata omits image capability metadata, or configure a [matching llama.cpp projector](cli.md#vision-ggufs). Restart the web process after changing `.env`.

When you download a GGUF from the Model library, Inquiry Loop also caches a matching multimodal projector from the same Hugging Face revision when it can select one unambiguously.

In Chat or Code, select a [vision-capable model](limitations.md#image-input-by-backend), then click **+ Attach image** or paste a screenshot into the composer. Check the thumbnail, type a question and click **Send**. Use **Remove image** to cancel before sending. The file can be outside the workspace; the browser sends only the selected image. Attachments are unavailable in Research.

Attach one PNG, JPEG, GIF or WebP up to 10 MiB and 25 megapixels. The server sends the first frame as a PNG with a maximum side of 2,048 pixels to the selected model. With tracing enabled, saved conversations retain the processed image and can resend it on subsequent turns.

Separately, in Code mode, enable **Show tool calls** and expand a successful `read_file_image` result to preview a workspace image and see its dimensions and size. The preview works with text-only models, too.

On Windows, choose a local folder in the desktop picker or pass `--workspace` to the web server. Use [Code and skills](windows.md#m3--local-coding-workspace) to inspect a project, edit files and review Git changes. Windows rejects junctions and other redirected paths. Enable [Docker Desktop with WSL2](windows.md#m5--docker-development-tools) to build and test code in an offline Linux container.

Build the [development image](cli.md#compile-and-run-workspace-code), set `INQUIRY_DEV_IMAGE=inquiry-loop-dev:local` in Inquiry Loop’s `.env`, and restart with `--workspace /path/to/project` to enable Python, C/C++, Rust, Cargo, Go, and Make in Code mode. Without a workspace the default stays disabled. Use `--dev-image NAME` to override the default or `--no-dev-image` to disable it for one launch. Check **Development tools** in the status panel or enter `/status` to see the configured image. Commands run in an offline scratch copy. **Stop** cancels the active command and cleans up its container. [Run Inquiry Loop tests from the browser](#run-inquiry-loop-tests-from-the-browser).

- **Chat** is tool-free by default. **Code** uses the existing agent loop and displays tool calls and results. Start with `--workspace PATH` to enable Code. Ask the agent to edit a file and save the change. For existing lines and table rows, the agent can use numbered reads and [`edit_lines`](cli.md#general-agent). It must reread the affected lines after a change. It can use `write_file` for a targeted replacement or to create a complete UTF-8 file. Targeted edits require one exact match and different replacement text. Code mode blocks repeated unchanged edits within the request. If an edit matches only after decoding JSON escapes, Code mode rejects it and recommends a literal excerpt. When MoE rejects a malformed Qwen call, the correction prompt illustrates the expected JSON structure and asks for one short operation. The suggested 25-line write size is guidance, not an enforced limit. With Qwen on MoE, read a file again before replacing it in full a second time in the same request. After a saved edit, an interrupted tool call or code response that reaches the output limit gets an inspection-only retry when recovery is available. The full tool list returns on the next normal turn.

Code rejects `write_file` and `edit_lines` content containing a standalone write or line-edit placeholder from compacted history. The agent can still match a previously saved placeholder with `old_text` to repair it.

For a compiled executable with no arguments, `run_workspace` accepts `{"program":"./validation_tests"}` or an explicit `"args":[]`. Compile and execute it in the same request so the Docker copy retains the binary.

For English project overview questions in Code mode, Inquiry Loop suggests starting with introductory documentation and answering once the evidence covers the request. If a read overlaps earlier pages, the model gets a continuation hint. These suggestions impose no read limit. Detailed reviews, audits and implementation requests keep the usual paging instructions. Set `INQUIRY_OVERVIEW_GUIDANCE=false` in `.env` and restart to disable the suggestions.

The token summary and saved run statistics count successful file pages, pages overlapping earlier reads of the same revision, fully repeated pages (a subset of overlaps), and model calls including working notes and retries. Compare the same prompt in fresh sessions using the same model and workspace. Check elapsed time and answer quality alongside the counts.

For explicit warning fixes using `rustc`, Code mode tracks compiler stderr by source file. A successful executable run cannot clear a compiler diagnostic. After editing a checked file, compile it again. If diagnostics remain or the check is stale, the run reports **incomplete** with the outstanding evidence. This check covers direct `rustc` calls inside the development runner. Cargo and host compiler results can differ.

For a request to fix Rust warnings, an unchanged full write to a standalone `.rs` file can trigger one automatic `run_workspace` check in the same step. It runs `rustc --emit=metadata` in Docker and returns diagnostics before the next model turn. It does not run the program. This check requires development tools and skips Cargo projects and requests where Rust compilation was already attempted.

If a full-file `write_file` matches the existing bytes, Code mode temporarily blocks further full writes. It asks the model to check compiler diagnostics through `run_workspace` when available, including warnings on stderr even when the exit code is zero. Rereading the target or completing a workspace check enables a targeted edit with `edit_lines` or `write_file` with unique `old_text`. A revised full-file proposal requires a full read and is applied as an exact replacement of the original text. Use `read_file(numbered=true)` and `edit_lines` for the affected lines. A successful edit restores the normal tools. For Gemma on MoE, the gateway keeps the same tool declarations while Inquiry Loop enforces these restrictions locally. If the gateway still rejects a call after available retries, the run reports the unfinished edit. After three consecutive errors following a workspace check during this recovery, the agent returns a summary with available Rust diagnostics without another model request. Otherwise the final turn disables tools. If the model cannot explain an unresolved identical write, the agent reports the path and suggests a next step.

For `python3 -m unittest discover`, Code shows the latest discovery command, working directory, test count and exit code. If no tests run or a named test suite is missing from the command and output, the agent is prompted to check the scope. Discovery alone then leaves the request incomplete. This is a heuristic. A matching name cannot prove coverage. After failed unittest discovery, Code identifies workspace traceback paths. It blocks an identical rerun until a file changes. If tracebacks show placeholder source, each affected file needs a saved change before that rerun. Qwen on MoE also filters placeholder lines from tool output. Code reports standard unittest loader errors separately because failed imports can count toward the discovery total without running a test case.

If shell validation rejects a command before execution, Code can continue with a corrected call. For development commands in a subdirectory, pass a workspace-relative `cwd` to `run_workspace` instead of chaining `cd` with `&&`.

Create directories with `run_shell` using `mkdir -p python/capstone/testing`, then use `write_file` with a filename inside the directory. If `list_dir` reports a missing directory, Code blocks writing a placeholder file at that path for the rest of the request. When repeated tool errors end with a file path conflict, Code reports the failed write directly. For a single pipe-prefixed Markdown table row, `edit_lines` checks that exactly one line is selected and the first cell matches. Identical full-file replacements leave the file untouched. After two consecutive identical successful results from the same directory listing, file search, shell or workspace command, Code blocks further consecutive repeats. A different operation resets that check. Rejected writes and blocked repeats count toward the three-error limit. Consecutive identical file pages are checked again. If unchanged, the agent receives the next offset or an end-of-file reminder. Three consecutive tool errors, including repeated pages, trigger a final answer. **File inspection was partial** means the agent did not read a complete version during this request. **Modified after inspection** means it read an earlier version in full and then edited the file. Reading the entire latest version clears the notice. Browser Git supports inspection through `status`, `log`, `diff`, and `show`, with a limited set of options. To inspect specific files, use `git diff -- FILE` or `git diff HEAD -- FILE` and quote paths containing spaces. Code file access stays in the configured workspace and excludes application configuration, session storage, and Git metadata.

  Code uses the same per-request step budget as the CLI. Set `INQUIRY_MAX_STEPS=24` in Inquiry Loop’s `.env` and restart the web server, or pass `--max-steps 24` for that launch. The final response counts toward this budget.

  Code loads [workspace instructions](cli.md#workspace-instructions) from the root `AGENTS.md` under `--workspace` for each request. Check **Workspace instructions** in the status panel or enter `/status`.

  Ask Code mode to “Move old/main.py to src/main.py and remove the empty old folder.” `move_file(src, dst)` requires a complete new filename in an existing directory on the same filesystem. Create missing folders with `mkdir -p` first. Moves reject links and existing destinations. To reorganize a folder, move individual files and explicitly request `remove_dir(path)` for each empty folder. Both tools change the host workspace without separate confirmation.

  To delete a file, ask `Delete tmp/old draft.txt` in Code mode. [`delete_file`](cli.md#general-agent) takes one literal path relative to `--workspace`. It rejects directories, links, paths outside the workspace and reserved files. **It permanently deletes the host file without a separate confirmation**, including when using the development container. Enable **Show tool calls** to inspect the result.

  Use `git log -1 --pretty=fuller HEAD` for commit details or `git log -1 --format="%H %s%n%b" HEAD` for the hash, subject, and body. For line previews, `head -25 FILE` and `head -n 25 FILE` accept any positive line count within the command's output and time limits.
- **Public research** uses Tavily and a selected synthesis model. Switch among off, shadow, and enforce in the interface or enter `/research enforce 0.65`. Sources show their citation IDs and clickable URLs. The app expands grouped citations such as `[S1, S2]` and accepts a follow-up plan returned in a single JSON code block. Research skips confirmed 404 and 410 responses before synthesis. The Jev verdict appears below the sources, including when you reopen a saved session. Enforce shows both checks when it reassesses evidence from a focused follow-up.
- **Model library** lists the local Hugging Face cache or models available through the configured MoE, OpenAI or Strata API. Hub search shows up to five unique repositories, each with a format, a VRAM estimate, and a **Download** button. When a GGUF repository offers several variants, each appears in one row with a **Download** button and its download size in GiB. The size includes all shards for a split variant and shows **Size unknown** if Hugging Face lacks complete size metadata. Runtime memory also includes the context cache and inference buffers. Completed model downloads offer a load action. Use `/model 1` after a list or select the model directly. Explicit browser paths must be in the cache or match the startup model path.
- **Delete a cached model** from its row in the local Model library, or enter `/model delete NUMBER`. The preview lists the exact files and estimated disk space. If the model is loaded, use **Unload local model** in the web app or `/model unload` in the CLI that holds it, then retry. A partial deletion offers **Review remaining files**. Shared cache files and saved conversations are preserved. [Cache deletion details](cli.md#delete-a-cached-model)
- **Sessions** provides resume, rename, run statistics, and deletion. Choose **Rename** beside a saved session, or enter `/session ID rename "TITLE"` in the composer. Selecting a saved session loads its original model if needed, then restores its conversation and mode in the matching workspace. Sessions created from the cache picker load the saved revision. External model files and endpoints require the corresponding startup configuration. In the browser and desktop app, **Delete** opens an in-app confirmation for one session. **Delete all sessions** removes every saved session and its run traces in the current database across workspaces. Choose **Cancel** or press Escape to keep them. Use **End workspace session** to release model resources and reset the active conversation.
- **New conversation** opens a blank thread with Code selected. You can switch to Chat or Research before sending your first prompt. The session appears in Saved sessions once the first prompt starts a run in the selected mode. Earlier threads are still available in Saved sessions.

The conversation and run activity scroll independently of the composer. New replies follow the latest message while you are at the bottom, so you can scroll back to read earlier replies. After you send a prompt, **Thinking…** stays visible until the run returns an answer or reports an error. Use **Show tool calls** next to **Refresh status** to show or hide tool activity, working note preparation and shortening, auto-compaction estimates, research follow-up activity, skipped-source notices, and expandable Jev evidence details. The browser remembers the setting. Answers and their Jev verdict summaries stay visible, and tools continue to run and record traces. Use **Commands** or enter `/help` to see the commands available in the browser. Shared commands such as `/model` and `/research` use the [CLI syntax](cli.md#interactive-sessions). For images, use **+ Attach image** or paste into the composer instead of typing the CLI commands `/attach` or `/paste`. In the browser, `/quit` ends the workspace session and leaves the web server running. A reload reconnects to the current run when its event buffer is available. It does not resubmit a prompt.

Use the **Copy response** icon at the top of an assistant message to copy its original text, including any source links.

[Context budgeting](cli.md#context-budgeting) is optional. Enable it in `.env` and restart the web server. When a context retry begins, the activity area reports that older turns were omitted from the model prompt. They remain in the saved conversation.

The **Token recovery** badge beside the mode shows the [configured policy](cli.md#context-budgeting) before your first prompt. The active model panel shows details. Restart the server after editing `.env`.

With [answer recovery](cli.md#interrupted-answers) enabled, the activity area tells you when Inquiry Loop is continuing an answer or asking for a shorter one. Both actions disable tools and share the context retry allowance. A completed answer appears once in the conversation. Copy any useful text from an **Incomplete answer** before reloading, since it is excluded from saved history.

In Code mode, a [tool recovery notice](cli.md#interrupted-tool-calls) appears when a truncated tool batch or code-heavy response is discarded and the model is asked for one smaller operation. It stays visible with **Show tool calls** unchecked. Malformed tool corrections have a separate allowance from token retries. An incomplete Code response lists successful writes so you can inspect the files before continuing. Earlier commands may also have taken effect.

The activity area shows the latest attempt’s token counts, output cap, context size, utilization and remaining space when available. [Context monitoring](cli.md#context-monitoring) flags high usage at 80% by default, including before tool follow-ups. Set `INQUIRY_CONTEXT_LIMIT` to monitor a specific budget when the backend window is unknown. This setting does not change the server window or compact history. It also reports retries and omitted turns. A warning appears when a full response would exceed the remaining space. Token-limit notices identify an output or context limit when the backend provides enough evidence. Missing values appear as **unknown**. Notices remain visible with **Show tool calls** unchecked. Tracing saves the counts and classifications in a `model_token_limit` event without partial content.

To compact [duplicate tool results](cli.md#duplicate-tool-results), [large completed writes](cli.md#completed-file-writes) and [older tool observations](cli.md#older-tool-observations), set `INQUIRY_CONTEXT_COMPACTION=true` and restart the server. Activity shows a [prompt breakdown](cli.md#prompt-breakdown) with separate estimates for prior history, the current request, tool arguments, observations and instructions. The summary ranks argument usage by tool even with compaction off. With compaction enabled, Activity reports the number of duplicates, writes and older observations compacted. The savings from older observations are included in the overall estimate. With automatic compaction enabled, earlier file reads and successful web searches in the active request can become previews under pressure. The newest read and newest search stay intact. Older search previews retain citation URLs. With model summaries enabled, Activity announces when Code mode prepares a [working note](cli.md#automatic-context-compaction) for an earlier page. Each note uses one model step with tools disabled. The [active file read settings](cli.md#active-file-read-settings) control the trigger, target, protected reads and preview size. Activity reports active reads compacted, estimated savings and working note counts. On a [context overflow retry](cli.md#context-overflow-retry), Activity shows the tighter file preview limit when one is selected. Set `INQUIRY_OBSERVATION_PREVIEW_CHARS=0` and restart to turn off just those previews. Original results remain visible with **Show tool calls** enabled and stay in saved history. Repeated high-usage warnings are grouped within a request, and an identical final token-limit summary appears once.

Set `INQUIRY_WORKING_NOTE_MAX_CHARS` in `.env` and restart to change the maximum length of file working notes. The default is 500 characters. The model aims for 80% of the limit to leave room for variation. For example, use `INQUIRY_WORKING_NOTE_MAX_CHARS=768` with `INQUIRY_SUMMARY_MAX_TOKENS=256`. The character limit applies only to working notes. An invalid or nonpositive character limit skips note generation and keeps previews.

When a working note is unavailable, Code mode keeps the file preview and displays the reason. The per-attempt statistics record the same reason. A complete plain-text note that exceeds the character limit or the available preview space is shortened locally at the last sentence boundary that fits, or at a word boundary if necessary. This uses no extra model calls. The interface reports the original and retained lengths. Shortened notes count as generated. If no usable prefix fits, the preview stays unchanged. Incomplete generations, tool calls and invalid text still fall back to the preview.

After two consecutive failed working notes, Code mode displays one suspension notice and uses file previews for the rest of the request. A successful note, including a shortened one, resets the count. Each new request starts fresh. Set `INQUIRY_WORKING_NOTE_MAX_FAILURES` to a positive integer in `.env` and restart to change the threshold. Invalid or nonpositive values use the default of 2. Automatic compaction and saved-answer summaries continue independently. The diagnostic excludes note contents and raw backend errors.

With the same compaction setting, [earlier conversation history](cli.md#earlier-conversation-history) can use labeled excerpts of long assistant replies in Chat and Code. The latest four completed turns of dialogue and all user messages are protected from excerpting by default. Activity shows **history turns compacted** and estimated savings when this happens. The full replies remain visible in the conversation. Set `INQUIRY_HISTORY_PREVIEW_CHARS=0` and restart to disable just answer excerpts.

Optional [model-generated history summaries](cli.md#model-generated-history-summaries) use the same settings as the CLI. Enable both `INQUIRY_CONTEXT_COMPACTION=true` and `INQUIRY_MODEL_SUMMARIES=true` and restart the server. In saved Chat and Code conversations, Activity reports when the model summarizes one older answer with tools disabled. **History summaries** reports cache hits, generation or fallback. The visible conversation retains full answers and SQLite caches successful notes for later requests.

In a saved Chat or Code conversation, choose **Compact context** or type `/compact`. Activity reports the estimated history size before and after [manual compaction](cli.md#manual-context-compaction). The active model panel shows the last turn covered. The selection survives reloads and resumes, and the full conversation stays visible. Choose **Undo manual compaction** or type `/compact off` to clear it. Manual controls are hidden in Research, before a session starts and with tracing disabled.

For [automatic context compaction](cli.md#automatic-context-compaction), enable both `INQUIRY_CONTEXT_COMPACTION=true` and `INQUIRY_AUTO_COMPACT=true`, then restart the server. Activity reports the estimated prompt size before and after the extra pass and whether it met the target. The default trigger is 80% and the target is 50% of the monitoring limit. If only protected content remains, the request can proceed above target. The full saved conversation stays visible.

To limit how many generated tokens a compatible GGUF model spends thinking, set `LLAMA_REASONING_BUDGET` in `.env` and restart the web process. The budget applies to each model call, including follow-up planning and final synthesis in Research. [llama.cpp settings](cli.md#local-gguf-models-with-llamacpp)

MLX models without native tool calling can run in Chat and Research. Choose a tool-capable model for Code. For MLX models, use `MLX_REASONING_BUDGET` to opt in to capped thinking on compatible models and `MLX_TIMEOUT` to set a timeout in seconds. Both apply per model call. Restart the web process after editing `.env`. [MLX settings](cli.md#model-backends)

Click **Stop** next to **Send** while a Chat, Code, or Research prompt is running. The composer becomes available again when the run has stopped. MLX stops at the next generation checkpoint. For active llama.cpp inference, stopping shuts down its private server and the next prompt reloads the selected GGUF automatically. Model loading and calls already in progress to tools or other providers may need to return first. Stopping keeps the last completed conversation checkpoint and any trace events already recorded. Changes already made by a tool stay in the workspace.

## Engine dashboard

For a separate terminal view on the server machine, run [`python3 agent.py --dashboard`](cli.md#standalone-terminal-dashboard) under the same OS account. It discovers running CLI and web instances, including sessions with tracing disabled. Browser tabs connected to the same web process share one entry. The terminal monitor uses a local socket or a Windows named pipe and does not require a browser login or open another network port.

Open **Dashboard** in a second tab or visit `/dashboard` on the same host and port. The page refreshes every three seconds while visible and follows model changes in the shared workspace. A short request can finish between refreshes. Check **Recent Requests** for completed calls.

- **[MoE Engine](#moe-engine)** shows available server metrics including prompt progress, token speeds, memory, expert residency and cache reuse.
- **Strata** reads the server’s metrics, including live state, hardware readings and request history when available. You can open it before the first prompt if you started the app with Strata.
- **llama.cpp** shows slot activity, queued requests, generated tokens and context usage while the model runs. Server totals and peak context reset when the private server restarts. The last 12 successful calls provide prompt reuse, prefill and decode timings, and speed trends. This history stays in memory for the model’s lifetime and excludes prompt and response text. Draft acceptance appears when speculative decoding reports drafts.

For llama.cpp, load a GGUF in **Model library** or send the first prompt if you started with `--llm llama`. **Live Context** shows the slot’s current token count. After a successful call, **Last Context** shows the prompt plus output tokens while idle. **Last Prompt Reuse** shows the fraction of prompt tokens served from cache. Prefill measures prompt processing and decode measures output generation.

Restart the web app after upgrading so the private llama.cpp server starts with `--metrics`. Available fields depend on the server build. See [dashboard limitations](limitations.md#engine-dashboard) for missing tiles and differences between backends.

Other backends show a message explaining which engines support the dashboard.

## Run Inquiry Loop tests from the browser

From the Inquiry Loop repository root, rebuild even if you already have the old image, then restart the web server:

```bash
docker build -f docker/development.Dockerfile -t inquiry-loop-dev:local .
python3 -m inquiry_loop.web --workspace . --dev-image inquiry-loop-dev:local
```

The final `.` gives Docker access to both requirements files. The build needs network access to install the web and base dependencies, Git and Node.js. Rebuild after changing requirements. The offline runner does not use the web server's Python environment.

Code mode directs Python scripts, tests and builds to `run_workspace`. The host `run_shell` tool rejects these commands and indicates whether development tools are available.

Select a tool-capable model (not the scripted stub), switch to **Code**, enable **Show tool calls**, and send: “Use run_workspace to run `python3 -m unittest discover` from the workspace root and report the exit code and test summary.” Expand the tool result to see the summary on stderr. Avoid `-v` for the full suite: the runner stops commands that exceed 8,000 bytes on either output stream. If needed, run a single module such as `python3 -m unittest tests.test_web`.

## State and access

The web app binds to loopback by default and shares one workspace between its browser tabs. Hosted inference can receive prompts and tool observations. Public research sends queries to Tavily and can send evidence to Jev, even when the selected synthesis model is local.

Web sessions default to `.agent/web-sessions.sqlite3`. To choose another store, use `--db PATH`. Use `--no-trace` to keep requests independent and avoid writing run events to SQLite. The web UI and API run together in a native process.

### Access from another device on your LAN

On the host, start the web app with its private IPv4 address. Keep any model or workspace flags you already use.

```bash
python3 -m inquiry_loop.web --lan-host 192.168.250.142 --workspace .
```

Choose a password of at least 16 characters when prompted. From the other device, open `http://192.168.250.142:8765` and sign in as `inquiry` using that password. For unattended startup, set `INQUIRY_LOOP_WEB_PASSWORD` in the process environment.

LAN mode listens on the specified interface and shares the configured workspace and saved sessions with anyone who has the password. It uses plain HTTP, so use it on a trusted LAN and leave the port closed to the public internet. If a device on the LAN cannot connect, check Wi-Fi client isolation and the host firewall’s inbound rules for port 8765.

#### Check chat and monitoring from different machines

Run one web process on the inference Mac. Use its LAN address on every device, including the Mac itself. Substitute your actual address for the example above.

1. Open `/` on a client and load a llama.cpp model or connect to Strata with metrics enabled.
2. Open `/dashboard` directly on the Mac or another client and sign in with the same credentials. Keep the dashboard visible.
3. Ask for a long response in chat. Watch for activity during generation or a new entry in **Recent Requests** after completion.

All browsers share the model and workspace. Dashboard polling can continue during generation. A second command receives HTTP 409 until the first finishes. The dashboard has no separate admin or read-only login. Anyone with the password can also open chat and issue commands.

When automatic compaction is enabled, Activity shows a calibration multiplier when earlier backend counts in the same request raise the prompt estimate. See [automatic context compaction](cli.md#automatic-context-compaction).

## MoE Engine

The web service uses the same [Gemma thinking setting](cli.md#moe-engine) as the CLI. Set `MOE_GEMMA_THINKING=true` and restart the web service to opt in on a compatible gateway.

If MoE rejects malformed tool arguments, Code mode can [request a corrected call](cli.md#context-overflow-retry). Activity announces the retry when recovery and step budgets permit it.

For the M20.8 or M20.9 gateway, start `sh start_m209.sh` for M20.9 or `sh start_m208.sh` for M20.8 in moe-profiler
with the other engine stopped. Use **List models** or `/models moe`.
Choose the number beside the desired model in the latest list. The first prompt may take a few minutes while the gateway loads the selection. Switching models can affect other clients and clear the server’s prompt cache. Saved chats remain on disk. Keep any drive containing required weights attached. Without an explicit choice or `MOE_MODEL`, Inquiry Loop uses the only listed model or the single active model advertised by a multi-model server.

For the single-model server, use the following setup.

Start the standalone server in moe-profiler with `python3 server_m10.py --mac-sensors`.
Select **MoE Engine** in the model library and use **Load default** or
**List models**. You can also start with `python3 -m inquiry_loop.web --llm moe`.
[Separate configuration and CLI commands](cli.md#moe-engine) use MOE_BASE_URL,
MOE_MODEL and the optional MOE_CONTEXT_SIZE client-side context budget. The
override does not resize the separately running MoE server. No Strata
configuration changes are needed.

Open **Dashboard** to see live prompt progress, speed, context, resident
experts by precision, GPU readings, RAM, disk activity, process and MLX
memory, and recent requests. Conversation cache totals count the server's
shared in-memory prefix cache. A hit reuses only the identical token prefix.
First-token time includes processing the remaining prompt. System GPU
memory and process memory overlap. Temperature and power are optional.
Starting a new chat clears the message history for that chat. It does not
flush the engine cache. Launch the engine with --cache-mib 0 to disable it.

## Connectors

Type `/connectors` in the composer to list connectors registered on the server. Use `/connectors NAME` for the public account label, state and permitted reads. Results appear in activity and do not start a conversation. The default server reports `No connectors registered.` Configure Gmail below to enable sign-in.

Only Chat can use connector reads, and only when both the account and model allow them. The server checks permission again before each call. Code and Research retain their existing tools. See [connector permissions and history](cli.md#connectors).

### Gmail sign-in on macOS

Follow the [Google client and Keychain setup](cli.md#gmail-sign-in-on-macos) and use the same Desktop client as the CLI. Launch the local server from the shell where you exported the path.

```sh
python3 -m pip install -r requirements-web.txt
export INQUIRY_GMAIL_CLIENT_FILE="$HOME/.config/inquiry-loop/gmail-desktop.json"
python3 -m inquiry_loop.web --workspace .
```

Expand **Gmail** in the sidebar and choose **Connect**. Complete consent in the Mac’s system browser. **Stop** cancels a pending sign-in. Check the email address shown in the sidebar. **Refresh** renews access, **Disconnect** removes the local grant, and **Revoke** also requests removal at Google. Revocation may affect other installations. The same [account commands](cli.md#gmail-sign-in-on-macos) work from the composer.

Gmail is disabled in LAN mode. Local tabs and the CLI share one Keychain grant per client ID. After changing accounts in another interface, use **Refresh status**. Sign-in verifies the account with read-only permission. Searching, reading and replying to messages are separate milestones.

## Skills

Expand the skills panel above the message box (initially **Manual skills · no pin**) to choose a skill for the current mode. Check the source and warnings, then use **Preview** to read the instructions in the activity area. Choose **Pin** to apply the selection. The heading confirms the active pin. When you reopen a conversation, the picker selects its saved skill or shows **Choose a skill…** if no skill is pinned. **Clear pin** removes it. For one request, type `$` at the beginning of a message and choose a suggestion, or press Tab when only one match remains.

The running web controller shares its selections across connected browser tabs. Use **Refresh list** after editing or adding skills on the server.

| Command | Effect |
|---|---|
| `/skills` | Refresh the list and show modes, paths and diagnostics. |
| `/skills debugging` | Preview the source and instructions without invoking the model. |
| `/skill debugging` | Pin one skill in Code. Use `/skill` to check the current selection. |
| `$python-testing Test the parser` | Override a pin for one request. The next request uses the pin again. |
| `/skill clear` | Clear the current mode’s pin. |
| `/skill off` | Clear pins in open conversations and treat mentions as ordinary text. |
| `/skill manual` | Re-enable manual selection. |

Manual selection is the default. Pins follow individual conversations. From a saved conversation, `/new` leaves the previous pin intact and starts unpinned. With tracing on, if you pin a Code skill before sending the first message, `/new` keeps that draft selection. Code includes `code-review`, `debugging` and `python-testing`. Research includes `deep-research`, which guides synthesis without changing the search query. All modes support `technical-writing`.

### Resuming pinned skills

Choose a saved session in the sidebar or enter `/resume ID`. The skills panel shows the restored pin. Opening the session database upgrades it to schema version 7. Older builds limited to version 6 or earlier cannot reopen it. With tracing enabled, a pin selected before the first request is saved when the conversation starts. Changing or clearing a pin in an existing session takes effect immediately. The CLI and web app can resume the same pin when they share the database, workspace, backend, model and mode. With tracing disabled, pins stay in memory per model and mode.

The pin stores the exact file path, skill name and fingerprint. On resume, Inquiry Loop checks the original source against the current registry. If the definition or policy changed, went missing or became unreadable, the pin stays inactive and Auto pauses for that conversation. Use `/skills` to refresh, then preview and reselect the skill or use `/skill clear`. A same-named copy at another path cannot replace it.

A one-shot mention overrides a pin for one request. Auto selections and trust grants expire independently of the pin. Revoking trust with `/skill untrust NAME` also clears pins for that source across saved conversations in the current workspace and database.

Active instructions appear once in the request’s system prompt. Compaction preserves them. When a known context window appears too small even after removing prior turns, shorten the request or skill, or clear the pin. Previous skill tool results are represented by receipts in later prompts. The checkpoint and traces retain original observations.

### Using your own skills

Place a UTF-8 `SKILL.md` in a named folder under `~/.inquiry-loop/skills/` or the workspace’s `.skills/`, `.agents/skills/` or `.claude/skills/`. Use YAML frontmatter with a name and description followed by Markdown instructions.

```markdown
---
name: release-notes
description: Summarize changes for users.
---
Group changes by user impact. Include migration steps only when supported by the changes.
```

To use existing directories in place, set `INQUIRY_SKILL_PATH` before launching Inquiry Loop. For example, use `export INQUIRY_SKILL_PATH="$HOME/.codex/skills:$HOME/.claude/skills"` on macOS or Linux. Use the exact identifier from `/skills` for duplicate names. Refresh and reselect a changed skill.

Preview unfamiliar skills before use. Selected instructions go to the active model, including hosted backends. Discovery and activation never run scripts or hooks. See [supporting files and helpers](#supporting-files-and-helpers) for on-demand access in Code.

### Automatic skill selection

Open the skills panel and choose **Enable Auto in Code**. Use **Preview** to inspect a local skill, then **Trust for Auto** to allow the model to select that version. **Revoke trust** removes it from future catalogs. **Use manual** returns to explicit selection. These settings apply to all tabs sharing this web controller.

Auto is opt-in. In Code, a tool-capable model receives a limited list of eligible names and descriptions. It can call `load_skill` for a matching workflow or answer without one. A pin or a leading `$NAME` overrides Auto. Use `/skill clear` to resume Auto after pinning. Chat, Research and models without a supported tool interface retain manual selection.

Only the bundled Code skills are eligible by default. To allow another skill, review the path, instructions and warnings first. For example, with a local skill named `release-notes`, run these commands.

```text
/skills
/skills release-notes
/skill trust release-notes
/skill auto
```

Use `/skill untrust release-notes` to revoke access. Trust lives in memory and covers one path and revision. After editing, refresh with `/skills`, preview and trust the new version. Skills with unsupported metadata or invocation rules stay manual. Trust allows sharing the description, selected instructions and requested companion data with the active model, including hosted models. Trust covers the definition and its policy sidecar. Companion files are read at use time, so review their source and any changes before use.

The catalog uses up to 512 estimated tokens. The schema, catalog and loaded instructions together use up to 2,048 estimated tokens or one eighth of a known context window, whichever is smaller. Costs use roughly three UTF-8 bytes per token. Oversized entries can be omitted. Repeated loads add no duplicate instructions. Activity shows the source, activation method and estimated cost. Automatic instructions expire after the request. Tool history records a receipt.

### Supporting files and helpers

In Code, try `$code-review Check this migration against the compatibility checklist`. The bundled reviewer can read its [checklist](../inquiry_loop/skills/bundled/code-review/references/compatibility.md) on demand. Manual and Auto selections use the same tools. Chat and Research cannot call them.

- `read_skill_file` reads UTF-8 text in pages of 3,000 characters. Use `next_offset` for another page. In Auto, the tool definitions and returned pages count toward the skill budget.
- `run_skill_script` runs a standalone Python helper from `scripts/` only when Code has the offline development runner enabled. Use `--dev-image inquiry-loop-dev:local` with an installed image. Use `--no-dev-image` to disable execution.
- Both tools require the active skill identifier and a relative path named in its `SKILL.md`. Files must be regular, at most 64 KiB and free of links. Hidden paths, parent traversal and session storage are blocked. Tool results can appear in conversation history and traces.

Enable **Show tool calls** to inspect requested paths and helper output. Helpers run in the server’s offline workspace copy and can read that copy. Output files stay inside the request container. See the [authoring example and runner details](cli.md#supporting-files-and-helpers).

### Creating and managing skills

#### Skill Builder

In **Code** with a workspace, choose **Skill Builder** beside **Skills** in the browser or Tauri. Your unsent message stays in the composer.

1. Keep **Create new** or choose **Edit existing** and select an enabled, managed Code skill. Editing loads the saved description and instructions and keeps the name fixed.
2. Enter a name, a short description of when to use the skill, Markdown instructions, and a **Should activate** request. **Should skip** is optional. Leave it blank to test only the matching request.
3. Choose **Build with model** to send the fields to the active tool-capable model through `$skill-creator`. It can read workspace files and expand a brief into detailed instructions. When the draft is ready, open **Review pending skill change**. Choose **Preview as written** instead to package your exact instructions locally.
4. Read **Proposed SKILL.md (unsaved)** to see the complete file that will be saved. **Change details** marks removed lines with `-` and additions with `+`. **Apply change** saves the proposal. **Close** keeps it pending. **Discard** drops the edits. If a change is pending, **Skill Builder** opens that review first. Apply or discard it before starting another draft.

When editing, describe just the changes you need. The model can stage new or changed files one at a time in memory. Unchanged files carry forward. Review the combined diff before applying. If the model hits its output limit, an available recovery attempt keeps the authoring tools enabled. If drafting still fails, check the last validation error in the answer. Unsubmitted files expire when the run ends.

New skills created with **Preview as written** are Code-only and live under `.skills/NAME/SKILL.md`. Editing preserves companion files and metadata values but may reformat YAML and remove comments. **Apply change** saves **Should activate** and optional **Should skip** with the workspace copy. Editing reloads both. Clear **Should skip** and apply to remove it. Exports omit these examples. Older or imported skills without saved examples need a matching request the first time you edit them. After saving, invoke the skill in Code with `$NAME your request`. **Test examples** requires a tool-capable model.

#### Validate skill and share results

1. Open **Review pending skill change** on a creation, edit or import. Inspect all scripts and tests. **Validate skill** checks the package and runs every supported source under `scripts/` and `tests/` in a separate offline Docker container without arguments. For a single file use **Verify in Docker**. Without Docker, local Python syntax checks still run.
2. Read the summary in activity. Reopen the review for **Validation report** and **Check details**. Counts refer to individual checks. **Failed** means a check found a problem, **Blocked** means a prerequisite or measurement was missing, and **Untested** means no result is available. **Not applicable** covers checks such as an omitted skip example.
3. Use **Test examples** separately to send activation examples to the model. For a host check choose **Review native run** and review the permissions. Neither runs automatically. Fixture, Docker and native results remain distinct.
4. Expand **Shareable JSON** and choose **Select JSON**, then copy it before applying or discarding the draft. The report omits paths, prompts, arguments, source, raw logs and hardware readings. The numbered sources match the local summary. Keep local diagnostics private.

Reports belong to the current in-memory preview. A replacement draft starts fresh. Passing runtime checks confirm successful exits. Check output separately using assertions or the [Advisor output checks](cli.md#validation-reports).

#### Repair a failed helper

After **Validate skill** reports a failed local syntax or Docker check on a Skill Builder draft, reopen the review and choose **Repair and retest**. This sends bounded source, instructions and diagnostics to the active model. Inspect the package for private data first. The model can patch existing `scripts/` helpers only. Each accepted patch gets a fresh preview and a full offline validation run, including supported tests. Review the per-attempt diffs in activity and reopen the current preview before applying. A blocked check needs its missing prerequisite. Native checks require fresh approval. See [repair limits](cli.md#repair-and-retest).

#### Verify in Docker

In **Review pending skill change**, inspect the proposed files. A creation, revision or import containing [supported sources](cli.md#verify-a-draft-in-docker) shows a **Standalone source** selector.

1. Choose **Check runner** to check Docker and the configured local image without running draft code. Review the result in activity.
2. Reopen the review, choose one script or test file, then select **Verify in Docker**. Use **Stop** to interrupt an active check.
3. Inspect compiler output, execution status and any failed assertions in activity. Reopen the same draft to check another source, apply, export or discard it.

This check runs the staged package in a disposable Linux environment. For the Advisor, use it to test probe behavior and JSON structure. Container readings do not represent the host. Without Docker, package checks and local Python syntax checks remain available. **Test examples** checks model selection only.

#### Use the Advisor directly

In local macOS or Linux **Code** mode with the managed Advisor installed, send `$llm-deployment-advisor Recommend settings for Qwen4 on this machine`. Review the source and choose **Run once and share measurements**. The request resumes automatically with the host OS, CPU, RAM, GPU and free disk readings. No Docker or manual copying is needed. The model may be remote and its saved answer can include measurements. Only approve trusted source because the script runs with your account permissions.

**Continue without probe** uses manual inputs. Approval expires after five minutes. Each explicit invocation requires a new decision. Pinning, automatic selection and LAN access never authorize a host run. Use the standalone workflow below for local inspection without sharing with the model.

#### Verify on the local machine

Use **Review native run** in the draft review dialog to check the selected source on macOS or Linux. For an installed managed skill, type `/skill native @llm-deployment-advisor scripts/hardware_probe.py` in Code. A draft can also be selected with `/skill native TOKEN PATH`. Append optional arguments to the command. The LAN server disables native execution, and approval requires a loopback connection.

Model-invoked `run_skill_script` results are labelled as Docker measurements. An approved native run executes on the **Inquiry Loop server machine**. In Tauri this is the computer running the desktop app. A browser accessing a forwarded port may be on a different computer. An inference model hosted elsewhere does not run the probe.

Read the source, working directory, commands and [native execution risks and limits](cli.md#review-a-native-run). Choose **Cancel** to run nothing or **Approve and run once** to allow the reviewed commands and their children to use your account permissions, including network and filesystem access. Approval expires after five minutes. **Stop** interrupts a running check. Reopen the review for another run. Results appear in local activity, separately from chat history. Share only the measurements you want the active model to see.

#### Export a draft without installing

Use **Build with model** to request a portable package with supporting files, tests and a README. See the [portable draft format and limits](cli.md#portable-drafts). For an existing package, the preview identifies added, modified and deleted files.

1. Open **Review pending skill change**. Under **Export without installing**, enter a new workspace folder such as `portable copy` and click **Preview export**.
2. Reopen **Review pending skill change**. Check the destination and every file, including any private data. **Apply change** writes this copy. **Discard** cancels the export.
3. The original draft remains available for separate approval or discard. Exporting does not execute scripts, certify compatibility or publish the folder.

#### Conversational creation and management

In **Code** with a workspace, expand the skills panel and choose **Manage skills**. Select **Create or improve with skill-creator**, then **Start in composer**. The dialog closes and places `$skill-creator` in the main message box before any unsent text. No skill selection or source folder is required. To improve an existing skill, include its name in the message. Describe the workflow, or ask the model to turn the preceding successful task into a skill. Use a tool-capable model.

Open **Review pending skill change** to inspect the destination and diff. **Test examples** checks the matching request and any supplied near miss with the selected model. It sends the examples and description to that model and runs no returned tools. Check the results in activity, reopen the preview and choose **Apply change** or **Discard**. A new preview replaces the pending one across connected tabs.

The same menu supports import, export, update, disable, enable and removal. Folder paths refer to the server workspace. To import a registered external skill, enter `@KEY` using its exact key from `/skills`. Export to a new folder under an existing directory. Only managed copies can be changed. Removal archives the copy and leaves the original alone. See [CLI commands, package limits and approval behavior](cli.md#creating-and-managing-skills).

### Qwen4 effort

Choose the MoE Qwen4 model, select off, low, high or xhigh in Reasoning effort and click Set effort. The same control appears in the desktop app. Qwen4 and supported OpenAI models save effort per conversation. The first request records the current setting. **Set effort** updates an existing saved session immediately. Opening a session restores its level, even after restarting. Older sessions use the last recorded run setting when available. Missing or unsupported levels leave the current model setting unchanged. Use /effort to view the setting. A remote desktop needs both an updated client checkout and an updated gateway.
