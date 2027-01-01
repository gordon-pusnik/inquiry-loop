# CLI guide

Run `python3 agent.py --worker-status` to check the [optional local Go worker](worker.md) without loading a model.

Run these commands from the repository root. See the [Getting Started](../README.md#getting-started) for installation, or run `python3 agent.py --help` for all options.

## Configuration

| Setting | Used by |
| --- | --- |
| `DEFAULT_LLM` | Startup backend for CLI, web and desktop. Choose `moe` (default), `strata`, `llama`, `mlx`, `openai`, `airllm` or `stub`. An unset or blank value selects MoE. Explicit `--llm` or CLI `--stub` overrides the setting. |
| `MOE_BASE_URL`, `MOE_MODEL`, `MOE_API_KEY` | [MoE Engine](#moe-engine) endpoint, model override and API key. The default endpoint is `http://127.0.0.1:8091/v1`. |
| `MOE_TIMEOUT`, `MOE_MAX_TOKENS`, `MOE_CONTEXT_SIZE` | Request timeout in seconds, reply limit and optional client context budget. |
| `INQUIRY_SKILL_PATH` | Additional [skill directories](#using-your-own-skills) to search. |
| `INQUIRY_TOKEN_RECOVERY`, `INQUIRY_RECOVERY_CALLS`, `INQUIRY_MALFORMED_TOOL_RETRIES`, `INQUIRY_TOKEN_MARGIN` | [Optional context budgeting](#context-budgeting) for CLI and web. Off by default. |
| `INQUIRY_CONTEXT_COMPACTION`, `INQUIRY_AUTO_COMPACT`, `INQUIRY_COMPACT_TARGET` | [Automatic context compaction](#automatic-context-compaction) for CLI and web. Off by default. |
| `INQUIRY_GMAIL_CLIENT_FILE` | Absolute path to a Google Desktop app JSON file. Export before starting the [local Gmail connector](#gmail-sign-in-on-macos). |
| `OPENAI_API_KEY` | OpenAI model requests. `AGENT_MODEL` overrides the default `gpt-4o-mini`. |
| `OPENAI_REASONING_EFFORT` | Initial reasoning effort for supported OpenAI Responses models, including GPT-6 Luna. Values are `low`, `medium`, `high`, and `max`. Defaults to `medium`. |
| `LLAMA_MODEL_PATH` | Default local GGUF file for `--llm=llama`. `--model-path` overrides it for one run. |
| `LLAMA_SERVER` | Optional path to the unified `llama` or standalone `llama-server` executable. |
| `LLAMA_CONTEXT_SIZE`, `LLAMA_MAX_TOKENS`, `LLAMA_GPU_LAYERS`, `LLAMA_TIMEOUT`, `LLAMA_REASONING_BUDGET`, `LLAMA_ARGS` | [llama.cpp context, generation, GPU, timeout, thinking limits and extra server flags](#local-gguf-models-with-llamacpp). |
| `MLX_MODEL`, `MLX_MAX_TOKENS`, `MLX_MAX_CONTEXT_TOKENS`, `MLX_REASONING_BUDGET`, `MLX_TIMEOUT` | [MLX model and per-call limits](#model-backends). |
| `STRATA_BASE_URL` | [Strata endpoint](#strata), default `http://127.0.0.1:8080/v1`. |
| `STRATA_API_KEY` | Credential for a Strata server that requires authentication. |
| `STRATA_MODEL` | Default served model ID. Optional if the endpoint lists exactly one model. |
| `STRATA_MAX_TOKENS` | Output token budget per completion. Defaults to `2048`. |
| `STRATA_TIMEOUT` | Positive timeout in seconds for Strata requests. Defaults to `300`. Dashboard requests use the smaller of this value and five seconds. |
| `STRATA_THINKING` | Set to `true` to request thinking from a compatible chat template. Defaults to `false`. |
| `STRATA_VISION_MODELS` | Comma-separated model IDs for [image attachments](#attach-an-image) when the server omits image capabilities. |
| `HF_TOKEN`, `HF_HUB_CACHE` | [Hugging Face access and cache location](#find-and-download-models). Export `HF_HUB_CACHE` before startup. |
| `TAVILY_API_KEY` | Ranked search with Tavily, the general-agent default and the research-mode provider. |
| `SEARCH_PROVIDER` | General-agent search only. Set `instant-answer` for limited, keyless lookup instead of Tavily. |
| `TYPESAFE_API_KEY` | Jev evidence checks. `JEV_MODEL` selects a model version and defaults to `jev-latest`. |

Set credentials in `.env` or in the environment. Existing environment variables take precedence. `.env` and the default `.agent/` trace directory are ignored by Git. Keep [`.env.example`](../.env.example) limited to placeholders.

## Remote MoE inference over SSH

The Fedora CLI runs the agent and workspace tools locally. Prompts, source excerpts and tool results travel to the inference Mac. Keep the MoE API on the Mac’s loopback interface at port 8091 and enable SSH access for your account.

From the Inquiry Loop checkout on Fedora, install the CLI with Python 3.11 or newer and open the tunnel. Replace `macuser@mac-host` with your SSH destination. Leave this terminal open.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:8091:127.0.0.1:8091 macuser@mac-host
```

In a second Fedora terminal, start in the same checkout. Verify model discovery, then launch the CLI from the project you want to edit.

```bash
export MOE_BASE_URL=http://127.0.0.1:8091/v1
curl -fsS "$MOE_BASE_URL/models"
APP="$PWD"
cd /path/to/project
"$APP/.venv/bin/python" "$APP/agent.py" --llm moe -i
```

If Fedora port 8091 is busy, change the first port in the forwarding rule and the port in `MOE_BASE_URL`. The destination port stays 8091. For compilation and tests, [configure Docker on Fedora](#compile-and-run-workspace-code) and confirm `docker ps` works in the CLI terminal before launch.

Run `.venv/bin/python agent.py --dashboard` from the Fedora checkout in another terminal. The dashboard discovers local clients and displays shared engine metrics. To check concurrency, send distinct prompts from Fedora and the Mac web app using the same model. Confirm each session receives its own answer and accepts a follow-up. One active request and one queued request can appear while both clients are busy.

## Context monitoring

The token summary shows prompt plus generated tokens for the latest model attempt. For example, `total 26,814 / 32,768 (81.8% of context)` triggers **High context usage** at the default 80% threshold. Tool calls can trigger this notice before the next model call. Each attempt is measured independently. Reasoning tokens already included in generated tokens count once.

- Set `INQUIRY_COMPACT_THRESHOLD` to a fraction greater than 0 and at most 1 (default `0.80`).
- Optionally set `INQUIRY_CONTEXT_LIMIT` to a positive token count, such as `32768`. Monitoring uses the smaller of that limit and the known backend window. A **configured limit** is a monitoring target. The reported context size and remaining space still refer to the backend window.
- With no known window or configured limit, Strata and other backends show the total with **utilization unknown**. Missing generation counts produce a **prompt only** reading. Missing prompt counts prevent a percentage. A rejected prompt can exceed 100%.
- Restart after changing settings. Invalid values produce a notice and fall back to the defaults. Monitoring works with recovery off and does not change limits, compact history or make extra calls. An output cap can still be reached at low context usage.

The high-usage warning appears when a request first reaches the threshold. A separate notice flags crossing 100%. Usage below the threshold allows a fresh warning if pressure rises again. Each attempt still records its own utilization.

### Duplicate tool results

To enable tool and history compaction, set `INQUIRY_CONTEXT_COMPACTION=true` in the project’s `.env` and restart. It defaults to off and works independently of token recovery. When enabled, every model prompt is checked, even below the monitoring threshold.

For `read_file`, `list_dir`, `search_file` and `search_web`, an earlier successful result that matches the latest call’s tool name, argument string and result text exactly can be replaced with a shorter JSON note. The latest result remains in full. Tool calls still execute normally. The model receives all call IDs and matching result messages. Saved sessions and tool events keep the original results. This duplicate check skips errors, changed results, images and shell commands. This step does not summarize conversation turns or make extra model calls.

### Completed file writes

With `INQUIRY_CONTEXT_COMPACTION=true`, subsequent model prompts replace large successful `write_file` arguments with a short placeholder using only the tool's declared `path`, `content` and optional `old_text` fields. The placeholder retains the path and byte count while making clear that the original text is omitted. This applies when `content` and `old_text` together contain at least 1,024 characters and the placeholder is shorter. The latest successful write is eligible immediately. For Qwen on MoE, Inquiry Loop presents matching write receipts as history notes with the original result, so the model does not see placeholder text as an example tool argument. This also covers older sessions containing literal receipt writes. The stored transcript remains intact. To inspect the exact text again, the model can read the file.

The call identifier and original tool result remain paired. Failed, ambiguous, small and backend-native replay calls retain their arguments. Tool execution, retry checks, saved history and traces still use the full arguments. This feature does not redact stored file contents or increase the output allowance for generating a write.

### Older tool observations

With `INQUIRY_CONTEXT_COMPACTION=true`, Code mode can shorten large results from **completed earlier requests** in a saved session. Ordinary compaction keeps unique observations from the current request. Automatic compaction can also shorten earlier file reads within that request.

- File reads and successful shell or workspace commands retain the first and last 512 characters of file text or standard output by default when the field exceeds 2,048 characters. Paths, paging information, exit status and standard error stay available.
- Directory listings and file searches larger than 2,048 serialized characters with more than four items keep the first two and last two items. A preview is used only when shorter than the original.
- Each `partial_preview` identifies the field and how many characters or items were removed. Errors, timeouts, commands that exceeded their output limit, web evidence, images, native replay calls and the full result referenced by a duplicate note are excluded from previews. Original results remain in SQLite. If a follow-up needs the missing middle, inspect the original tool output or request a fresh read of the relevant range.

Set `INQUIRY_OBSERVATION_PREVIEW_CHARS` to change the combined text preview length (default `1024`). The size threshold is twice that value. Larger values retain more context. Zero, values below two and invalid integers disable historical previews while keeping duplicate and write compaction enabled. Restart after changing settings.

With compaction enabled and observations present, the summary reports duplicate results, writes and older observations compacted. The estimated savings for older observations are included in the combined estimate for that attempt.

### Earlier conversation history

With `INQUIRY_CONTEXT_COMPACTION=true`, Chat and Code keep the latest **four completed turns** of dialogue in full by default. The current request is separate. All user messages, including the original objective and later corrections, stay verbatim during this step. Earlier tool exchanges follow the independent rules above. An actual context overflow can still trigger [omission of entire turns](#context-budgeting).

For older assistant answers longer than 2,048 characters, the model receives a labeled excerpt of up to 1,024 characters. It includes the beginning and end and selects sentences and lines with cues such as decisions, constraints, changed files and pending work. Selection uses English keywords and file patterns and can miss details. It makes no extra model calls. The app skips unfinished turns and answers with native replay items. Your visible conversation and saved SQLite history retain the complete answers.

| Optional setting | Default | Effect |
| --- | ---: | --- |
| `INQUIRY_COMPACT_KEEP_TURNS` | `4` | Number of recent completed turns protected from answer shortening. Zero makes all completed turns eligible. |
| `INQUIRY_HISTORY_PREVIEW_CHARS` | `1024` | Maximum characters per excerpt. Only answers longer than twice this value qualify. Increase it to retain more detail, or set it to zero to disable just answer excerpts. |

A negative turn count, a preview length below 256 or a non-integer value disables answer excerpts. Restart after changing settings. The token summary reports **history turns compacted** and their estimated savings when answers are shortened. The combined estimate includes these savings once. The separate **older turns omitted** count tracks whole turns dropped from the prompt.

### Model-generated history summaries

To try summaries in saved Chat and Code sessions, set these values in `.env` and restart the CLI or web server.

```dotenv
INQUIRY_CONTEXT_COMPACTION=true
INQUIRY_MODEL_SUMMARIES=true
INQUIRY_SUMMARY_MAX_TOKENS=192
```

Summaries are off by default. Once an older assistant answer qualifies for an ordinary or manual excerpt, the app can ask the active model to condense it. The latest `INQUIRY_COMPACT_KEEP_TURNS` completed turns remain protected. User messages stay verbatim during this pass. Tool exchanges, image turns and answers with native replay data are excluded. The model sees up to 8,192 characters of one answer, split between its beginning and end for longer answers. It is asked to retain objectives, constraints, decisions and pending work. Summaries can miss details or introduce mistakes.

Each request can spend **one step** from `--max-steps` on a tool-free summary, leaving at least one step for the task. This can add latency and provider charges. A remote backend receives the selected answer text. The default summary cap is 192 output tokens. Set a positive integer to tune it for your hardware. Local backend caps still apply. A failed, truncated, structured or oversized result leaves the ordinary excerpt in place and can be retried on a future request. Automatic compaction can still choose a shorter excerpt. The `/compact` command itself makes no model calls.

**History summaries · 0 cached, 1 generated** means the app added a summary. Later requests reuse matching summaries without inference, even after restart. The token report counts prompt savings separately from the cost of generating the summary. Use `/stats` to review model calls. Setting `INQUIRY_MODEL_SUMMARIES=false` and restarting ignores cached notes. SQLite keeps them alongside the intact conversation until the session is deleted.

### Automatic context compaction

During a request, Inquiry Loop compares the backend's latest usable prompt count with the original text estimate for that same prompt. If the estimate was low, later steps use the observed ratio, capped at twice the text estimate. The CLI and web show this adjustment as `calibrated ×1.38`, for example. Each model and tool mode is tracked separately. Calibration resets with each new request. Calibration affects compaction planning only.

To tighten older excerpts when a prompt approaches the monitoring limit, add these settings to `.env` and restart. The following example uses a 32,768-token monitoring budget for a smaller machine.

```dotenv
INQUIRY_CONTEXT_COMPACTION=true
INQUIRY_AUTO_COMPACT=true
INQUIRY_CONTEXT_LIMIT=32768
INQUIRY_COMPACT_THRESHOLD=0.80
INQUIRY_COMPACT_TARGET=0.50
INQUIRY_COMPACT_KEEP_TURNS=4
```

Before inference, the optional pass checks the prompt **after** ordinary compaction. In this example it starts at 26,215 estimated prompt tokens and aims for 16,384. It uses the smaller of a configured limit and a known backend window. You can raise the configured value on larger machines, or omit it for a backend that reports its window before inference. For Strata, set a monitoring limit when the window is unknown. This feature does not change the server window, output allowance or recovery settings.

The pass works oldest first, stopping when the target is met. It tightens eligible answer excerpts to at most 512 and then 256 characters, and older text observations to 256 and then 128 characters. Smaller configured previews stay small. It respects disabled preview types. The newest four completed turns are protected from this extra pass by default. If the estimate still exceeds the target, the pass shortens large, successful `read_file` results from the current request, oldest first. It keeps the newest read intact. Previews retain the path, page offsets, beginning and end, and tell the model how to reread omitted details. Set `INQUIRY_OBSERVATION_PREVIEW_CHARS=0` to disable observation previews. All user messages, native replay items and call/result pairs remain intact. Answer continuations reuse the selected excerpts. The original session stays in SQLite. The preview pass itself runs locally.

With `INQUIRY_MODEL_SUMMARIES=true`, Code mode can also prepare a short working note for an earlier file page selected for compaction. It sends the task excerpt and one page to the active model with tools disabled. Each note uses one model step, at most one per Code iteration, leaving room for the ordinary response and a final answer. The output cap is `INQUIRY_SUMMARY_MAX_TOKENS` (default 192). Notes reuse space in the preview, stay in memory for this request only and describe the file at read time. They may miss details or become stale after edits. Failed notes fall back to ordinary previews. Disable model summaries to use previews alone.

Set `INQUIRY_WORKING_NOTE_MAX_CHARS` in `.env` and restart to change the maximum length of file working notes. The default is 500 characters. The model aims for 80% of the limit to leave room for variation. For example, use `INQUIRY_WORKING_NOTE_MAX_CHARS=768` with `INQUIRY_SUMMARY_MAX_TOKENS=256`. The character limit applies only to working notes. An invalid or nonpositive character limit skips note generation and keeps previews.

When a working note is unavailable, Code mode keeps the file preview and displays the reason. The per-attempt statistics record the same reason. A complete plain-text note that exceeds the character limit or the available preview space is shortened locally at the last sentence boundary that fits, or at a word boundary if necessary. This uses no extra model calls. The interface reports the original and retained lengths. Shortened notes count as generated. If no usable prefix fits, the preview stays unchanged. Incomplete generations, tool calls and invalid text still fall back to the preview.

After two consecutive failed working notes, Code mode displays one suspension notice and uses file previews for the rest of the request. A successful note, including a shortened one, resets the count. Each new request starts fresh. Set `INQUIRY_WORKING_NOTE_MAX_FAILURES` to a positive integer in `.env` and restart to change the threshold. Invalid or nonpositive values use the default of 2. Automatic compaction and saved-answer summaries continue independently. The diagnostic excludes note contents and raw backend errors.

The CLI and web Activity show estimated prompt size before and after this pass. Planning uses roughly three characters per token plus six tokens per message and available tool schemas. This allows more room for code than the four-character text breakdown below. It excludes image bytes, opaque replay data and future output. The backend’s reported counts can differ. The combined text savings already include the shortened excerpts.

**Above target** means the pass ran out of eligible reductions. The request proceeds with the existing backend limits and recovery policy. If the window is unknown or settings are invalid, the app reports why the extra pass was skipped. Use `0 < INQUIRY_COMPACT_TARGET < INQUIRY_COMPACT_THRESHOLD <= 1` and a nonnegative integer for recent turns. Set `INQUIRY_AUTO_COMPACT=false` to keep ordinary compaction alone.

### Active file read settings

These optional overrides apply to automatic compaction once a request has more file reads than the protected count. Restart after editing `.env`. The planner still tries older history first. The general high usage warning keeps its own threshold.

| Setting | Default | Effect |
|---|---|---|
| `INQUIRY_ACTIVE_COMPACT_THRESHOLD` | General threshold (0.80) | Fraction of the monitoring limit that triggers compaction for these requests |
| `INQUIRY_ACTIVE_COMPACT_TARGET` | General target (0.50) | Fraction to aim for after compaction |
| `INQUIRY_ACTIVE_KEEP_READS` | 1 | Number of newest reads protected from previews, at least one |
| `INQUIRY_ACTIVE_PREVIEW_CHARS` | Observation preview length (1024) | Characters retained across both ends of each older page, at least two or zero to disable active previews only |

Use a positive target below the threshold and a threshold no higher than 1. Invalid overrides skip the extra pass for affected requests. The global observation preview setting of zero disables all file previews. Short previews leave less room for working notes.

The token summary separates active reads from historical observations. Savings are estimates for the latest prompt and are included once in the combined total. Working notes generated and fallbacks count attempts across the request. Notes used counts only those included in the latest prompt. After a tighter retry, the summary shows the preview cap. Saved session statistics retain these counts per attempt without copying file contents into metrics.

### Context overflow retry

Code mode uses a separate malformed-tool allowance when MoE or Strata rejects a generated tool call with HTTP 502 and code `invalid_tool_call`. With recovery enabled and room for a final answer, the agent requests one corrected operation using the existing observations. The rejected batch never runs. Other gateway errors do not trigger this retry.

In Code mode, after three consecutive web searches, the model is reminded to use existing evidence, flag unverified details and avoid repeated reformulations. Under context pressure, automatic compaction shortens earlier successful search results in the active request. `INQUIRY_ACTIVE_KEEP_READS` protects recent searches separately from recent file reads. The trace keeps full results.

With automatic compaction and token recovery enabled, a confirmed context rejection before generation can trigger a tighter retry even with no previous turns to remove. Inquiry Loop first applies eligible history omissions. It then compares earlier file and web search previews capped at 512, 256 and 128 characters locally, keeping the newest read and search separately, working notes and tool pairings. For searches, the character limit covers title and snippet excerpts. Citation URLs stay intact. It picks the first reduction estimated to fit the prompt and reply, or the smallest available if none is predicted to fit. Counts are approximate, so a retry can still fail.

The selected cap stays in effect for the rest of that request. The retry uses the existing shared recovery allowance and step budget. The app skips a file retry if the prompt cannot shrink. Set `INQUIRY_RECOVERY_CALLS=0` to disable shared retries or `INQUIRY_OBSERVATION_PREVIEW_CHARS=0` to disable file previews.

### Manual context compaction

Enter `/compact` in a saved Chat or Code session to shorten older context immediately. It works without enabling either automatic setting and does not require a known context window. The command makes no model calls, runs no tools and creates no conversation turn. Research questions and requests with `--no-trace` have no reusable context to compact.

The command protects all user messages and the latest `INQUIRY_COMPACT_KEEP_TURNS` completed turns (four by default). It applies the strongest available excerpt settings to eligible older turns, including answer previews of up to 256 characters and text observation previews of up to 128 characters. It respects disabled preview types and preserves native replay items. The same checks for successful writes and duplicate observations still apply.

The result shows estimated history tokens before and after the manual change. These estimates exclude the next request, system prompt and tool definitions. They include ordinary compaction when configured and precede any threshold-based pass. If no eligible reduction remains, the command leaves the session unchanged.

- `/status` shows the last turn covered by manual compaction. The setting follows the session through restarts and `/resume`. Newer turns stay outside the manual selection until you run `/compact` again.
- `/compact off` clears the manual selection. Configured ordinary and automatic compaction continue to apply. `/new` starts a separate conversation.
- The session database stores only the last selected turn number alongside the full checkpoint. Opening a session database upgrades it to schema version 7 for saved reasoning effort. Builds that only support version 6 or earlier cannot open the upgraded database.

### Prompt breakdown

The CLI and web token summaries split estimated text tokens by source, even with compaction off. Each estimate covers the latest attempt after history omissions and prompt compaction.

| Label | What it counts |
| --- | --- |
| Instructions | System and developer messages, plus any continuation instruction. |
| History | Earlier user and assistant text still included in the prompt. |
| Current request | The latest real user message. In Research this includes the source excerpts packaged with the question. |
| Tool arguments | Argument strings from all included calls, including earlier turns. |
| Observations | Tool result text from all included turns. |
| Tool names | Function names, when present. |
| Current assistant | Assistant text following the current request, including a partial answer sent for continuation, when present. |

**Estimated arguments by tool** ranks the remaining argument tokens from largest to smallest. Counts combine calls to the same tool across included turns. Unrecognized names appear under `other`. These figures break down the tool arguments total. Each category rounds up at roughly four characters per token. Image data, backend formatting, hidden replay items and tool definitions are excluded. Estimates can differ substantially from backend counts, especially for code and non-English text. A high **history** estimate indicates how much prior dialogue is present. Large **tool arguments** can come from file contents sent to a write operation.

## Context budgeting

To enable context budgeting, add these settings to the project’s `.env` and restart Inquiry Loop.

```dotenv
INQUIRY_TOKEN_RECOVERY=true
INQUIRY_RECOVERY_CALLS=1
INQUIRY_MALFORMED_TOOL_RETRIES=1
INQUIRY_TOKEN_MARGIN=8
```

- **MLX and AirLLM** count the formatted prompt with the loaded tokenizer. They reserve the margin in tokens and lower the output cap only for that call. When even the minimum generation cannot fit, they remove the oldest complete turns until the prompt fits. MLX reserves space for an explicit reasoning budget and at least one answer token. If the current task still cannot fit, generation stops before inference. The summary shows both caps when they differ.
- **Strata, llama.cpp and OpenAI** keep their normal output settings. After a confirmed context overflow, Inquiry Loop can retry once without complete prior turns. It keeps system instructions, the current request, attachments, tool calls and results. The retry uses the remaining step budget. Saved history stays intact, but the model cannot use omitted details on that request.
- **Check the setting** at interactive startup or with `/status`. **On** shows the two per-request allowances. **Budget only** keeps local budgeting without retries. **Off** disables the shared policy. Restart after editing `.env`.
- **Token retries** share `INQUIRY_RECOVERY_CALLS` across context overflow, interrupted answers and output-limited tool operations. **Malformed tool retries** use `INQUIRY_MALFORMED_TOOL_RETRIES` separately. Both accept integers from 0 to 3 and default to 1. Setting only the malformed allowance to 0 leaves token retries enabled.
- **Limits** apply across the whole request. A failed step gets at most one retry. Higher allowances cover separate failures on later steps. Set `INQUIRY_RECOVERY_CALLS=0` to keep local budgeting and disable retries, including llama.cpp’s internal retries. Set `INQUIRY_TOKEN_RECOVERY=false` to restore the previous behavior, including llama.cpp’s own context retries. The margin accepts nonnegative integers and applies only to locally counted prompts.

An output cap or an ambiguous length stop does not trigger a context retry. If there are no complete prior turns to remove, shorten the current input or request a smaller file range. Partial tool calls are never executed.

### Interrupted answers

The same opt-in setting enables answer recovery for Chat, Research synthesis and Code answers. A malformed tool correction leaves the token allowance available for later steps. Normal responses use no extra calls. Existing time and step limits still apply.

- When a length stop leaves visible prose, Inquiry Loop keeps the original prompt and asks for just the ending with tools disabled. It sends up to the last 2,048 characters for continuity. MLX can shorten that excerpt further to fit. The output cap stays within the configured limit.
- When the response has no usable text, a tool-free retry can request a concise answer from the original prompt. This can help if the model used its entire output budget for reasoning. The token report includes reasoning counts only when the backend supplies them.
- Mixed tool responses, unfinished tool calls, AirLLM’s structured decisions and research planning do not use prose continuation. Research answers must still pass citation checks.
- A successful continuation becomes one saved answer. An **Incomplete answer** is displayed temporarily if recovery cannot finish. Incomplete text and temporary instructions stay out of saved conversation history and traces. The one-shot CLI returns exit code 2 for an incomplete answer. Copy any useful partial text before leaving the session.

Continuation can repeat or omit wording at the join. Inquiry Loop removes only clear overlaps. A smaller question can help when the server has too little room for the continuation prompt.

### Interrupted tool calls

In Code mode, `INQUIRY_TOKEN_RECOVERY=true` allows a retry when a backend identifies a tool call cut off by a token limit, or when a code-heavy response is truncated before a tool call. Inquiry Loop discards the whole response, including any accompanying text and complete-looking calls. It requests one smaller operation using the original instructions and completed tool observations. For example, the model can request a narrower read, compile the edited file, or make one exact replacement. It can also give a brief final answer. A truncated response never executes tools. For Qwen on MoE, a length stop can leave raw `<tool_call>` markup in the text field. With tools enabled, Inquiry Loop treats this as an interrupted tool call and requests a smaller operation when the token retry budget permits.

The retry needs an unused recovery call and room for a final answer within `--max-steps`. The replacement goes through validation and the same workspace restrictions. After recovery, Code accepts one tool call at a time. It rejects reused call IDs and matching writes or commands already completed in this request. The check compares normalized arguments and cannot detect every equivalent command. If a previous operation may have partially succeeded, inspect its effects before retrying manually.

A nonzero exit from `run_workspace` returns the test or build error to the agent. During recovery, repeating the failed command before saving a workspace change returns guidance without executing it. The agent can inspect the error, save a fix and rerun the command. Blocked repeats count toward the existing consecutive tool error limit. Timeouts, truncated output, missing exit codes and signal termination still stop automatic recovery. Host shell commands retain their existing safeguards.

If the backend reports an output stop with no usable text after a successful write, Code requests a small follow-up operation with tools available. On Gemma 4 MoE, thinking is disabled for that retry. If the retry also stops, the incomplete response lists files successfully written during the request. Verify the saved files before continuing. A retry cannot trigger another retry on the same step. A timeout, cancellation, refusal or unrelated malformed response does not trigger tool recovery. Strata, llama.cpp, MLX and both OpenAI APIs can identify interrupted calls. AirLLM discards incomplete JSON decisions because it cannot reliably distinguish tool fragments from partial answers.

## General agent

```bash
python3 agent.py "List the files here and summarize requirements.txt"
python3 agent.py --llm=mlx --interactive
```

These tools are available in Code mode, not Chat or Research:

| Tool | Purpose |
| --- | --- |
| `list_dir` | List directory entries. |
| `read_file` | Read a page of UTF-8 text. |
| `search_file` | Find literal text and its location in a file. |
| `read_file_image` | Read a PNG, JPEG, GIF, or WebP file up to 10 MiB. |
| `edit_lines` | Replace, delete, insert or append lines in an existing workspace file. |
| `write_file` | Save a complete UTF-8 file or replace one exact match. |
| `move_file` | Move or rename a regular file using workspace-relative `src` and `dst`. |
| `remove_dir` | Permanently remove one explicitly requested empty directory. |
| `delete_file` | Permanently remove one regular file by workspace-relative path. |
| `run_shell` | Run an allowlisted host command, including Git. |
| `search_web` | Look up sources with the configured search provider. |
| `run_workspace` | Compile or run code in an offline Docker copy. Requires a [development image](#compile-and-run-workspace-code). |

For images, `max_dimension` defaults to 1,024 pixels (range 64–4,096). With Pillow installed, larger images are resized proportionally. The tool returns metadata and base64 data; [backend support](limitations.md#image-input-by-backend) determines whether the agent forwards the image or just metadata to the model.

Text file reads return a continuation offset for large files. If an edit matches only after decoding JSON escapes, Code mode rejects it and recommends a literal excerpt. When MoE rejects a malformed Qwen call, the correction prompt illustrates the expected JSON structure and asks for one short operation. The suggested 25-line write size is guidance, not an enforced limit. With Qwen on MoE, read a file again before replacing it in full a second time in the same request. After a saved edit, an interrupted tool call or code response that reaches the output limit gets an inspection-only retry when recovery is available. The full tool list returns on the next normal turn.

Code rejects `write_file` and `edit_lines` content containing a standalone write or line-edit placeholder from compacted history. The agent can still match a previously saved placeholder with `old_text` to repair it.

For `python3 -m unittest discover`, Code shows the latest discovery command, working directory, test count and exit code. If no tests run or a named test suite is missing from the command and output, the agent is prompted to check the scope. Discovery alone then leaves the request incomplete. This is a heuristic. A matching name cannot prove coverage. After failed unittest discovery, Code identifies workspace traceback paths. It blocks an identical rerun until a file changes. If tracebacks show placeholder source, each affected file needs a saved change before that rerun. Qwen on MoE also filters placeholder lines from tool output. Code reports standard unittest loader errors separately because failed imports can count toward the discovery total without running a test case.

If shell validation rejects a command before execution, Code can continue with a corrected call. For development commands in a subdirectory, pass a workspace-relative `cwd` to `run_workspace` instead of chaining `cd` with `&&`.

Create directories with `run_shell` using `mkdir -p python/capstone/testing`, then use `write_file` with a filename inside the directory. If `list_dir` reports a missing directory, Code blocks writing a placeholder file at that path for the rest of the request. When repeated tool errors end with a file path conflict, Code reports the failed write directly. For a single pipe-prefixed table row in a Markdown file, `edit_lines` checks that exactly one line is selected and the first cell matches. Read with `numbered=true` to locate the row and verify it after saving. To rename a row, use `write_file` with a unique `old_text`. Identical full-file replacements leave the file untouched. After two consecutive identical successful results from the same directory listing, file search, shell or workspace command, Code blocks further consecutive repeats. A different operation resets that check. Rejected writes and blocked repeats count toward the three-error limit. Consecutive identical file pages are checked again. If unchanged, the agent receives the next offset or an end-of-file reminder. Three consecutive tool errors, including repeated pages, trigger a final answer. **File inspection was partial** means the agent did not read a complete version during this request. **Modified after inspection** means it read an earlier version in full and then edited the file. Reading the entire latest version clears the notice. `run_shell` launches allowlisted executables, including `git`, with output and time limits. In `/code` mode, you can ask the agent to run commands such as `git status --short`, `git diff`, or `git log -5 --oneline`. The default Code budget is 16 model responses per request. The last response is reserved for the answer, which leaves up to 15 tool-enabled turns. Set `INQUIRY_MAX_STEPS=24` in Inquiry Loop’s `.env` and restart to allow up to 23 tool-enabled turns. Summary generation and recovery can use part of that budget. Use `--max-steps 24` for a one-launch override. The flag takes precedence over the exported environment variable, and the exported variable takes precedence over `.env`.

For a compiled executable with no arguments, `run_workspace` accepts `{"program":"./validation_tests"}` or an explicit `"args":[]`. Compile and execute it in the same request so the Docker copy retains the binary.

For English project overview questions in Code mode, Inquiry Loop suggests starting with introductory documentation and answering once the evidence covers the request. If a read overlaps earlier pages, the model gets a continuation hint. These suggestions impose no read limit. Detailed reviews, audits and implementation requests keep the usual paging instructions. Set `INQUIRY_OVERVIEW_GUIDANCE=false` in `.env` and restart to disable the suggestions.

The token summary and saved run statistics count successful file pages, pages overlapping earlier reads of the same revision, fully repeated pages (a subset of overlaps), and model calls including working notes and retries. Compare the same prompt in fresh sessions using the same model and workspace. Check elapsed time and answer quality alongside the counts.

For explicit warning fixes using `rustc`, Code mode tracks compiler stderr by source file. A successful executable run cannot clear a compiler diagnostic. After editing a checked file, compile it again. If diagnostics remain or the check is stale, the run reports **incomplete** with the outstanding evidence. This check covers direct `rustc` calls inside the development runner. Cargo and host compiler results can differ.

For a request to fix Rust warnings, an unchanged full write to a standalone `.rs` file can trigger one automatic `run_workspace` check in the same step. It runs `rustc --emit=metadata` in Docker and returns diagnostics before the next model turn. It does not run the program. This check requires development tools and skips Cargo projects and requests where Rust compilation was already attempted.

If a full-file `write_file` matches the existing bytes, Code mode temporarily blocks further full writes. It asks the model to check compiler diagnostics through `run_workspace` when available, including warnings on stderr even when the exit code is zero. Rereading the target or completing a workspace check enables a targeted edit with `edit_lines` or `write_file` with unique `old_text`. A revised full-file proposal requires a full read and is applied as an exact replacement of the original text. Use `read_file(numbered=true)` and `edit_lines` for the affected lines. A successful edit restores the normal tools. For Gemma on MoE, the gateway keeps the same tool declarations while Inquiry Loop enforces these restrictions locally. If the gateway still rejects a call after available retries, the run reports the unfinished edit. After three consecutive errors following a workspace check during this recovery, the agent returns a summary with available Rust diagnostics without another model request. Otherwise the final turn disables tools. If the model cannot explain an unresolved identical write, the agent reports the path and suggests a next step.

In `/code` mode, ask the agent to edit a file and save it. The `write_file` tool can replace one exact excerpt by supplying `old_text` and the replacement `content`. Missing or ambiguous excerpts and unchanged replacements leave the file untouched. The error identifies which condition occurred. Code mode blocks a repeated unchanged edit to the same path during the request. Follow-up prompts replace unchanged edits and edits with missing source text with correction guidance, except when a provider requires native replay. The original attempts remain in the trace. After three consecutive tool errors, the final explanation is retained and the run shows the tool error limit status. Prefer a short unique expression and use literal file text after JSON decoding. With only `path` and `content`, the tool saves a complete UTF-8 file.

If a targeted write fails validation before saving, the agent can still recover from a subsequent malformed tool call. An uncertain write outcome, such as an interrupted disk write, still blocks automatic recovery.

**Line editing in Code mode** works in the CLI and web app. For example, to mark a README checklist item complete, the agent can call `read_file(path="README.md", numbered=true)` and then `edit_lines(path="README.md", start_line=12, content="- [x] Concurrency")`. Number prefixes are for display only. Pagination still uses character offsets.

- Line numbers start at 1. Replacement includes both endpoints. Multiline replacement text requires an explicit `end_line` identifying the last original line. To expand one line into several, set `end_line` equal to `start_line`. Single-line replacements can omit it. Empty replacement text deletes the selected lines.
- Use `operation="insert"` to insert before `start_line`, or `operation="append"` without line numbers to add at the end. Supply indentation for new lines. Unindented replacement blocks inherit the first replaced line’s indentation.
- Read the complete target lines in the current request, including the anchor for insertion or the final line for append. Reread after changes. The tool rejects stale reads, unchanged replacements and exact repeats of the last successful edit on an unchanged file.
- Use a workspace-relative path to an existing regular UTF-8 file. Links and reserved paths are excluded. Changes persist on the host, including in development mode. Use `write_file` to create files or replace a unique substring.

Ask Code mode to “Move old/main.py to src/main.py and remove the empty old folder.” `move_file(src, dst)` requires a complete new filename in an existing directory on the same filesystem. Create missing folders with `mkdir -p` first. Moves reject links and existing destinations. To reorganize a folder, move individual files and explicitly request `remove_dir(path)` for each empty folder. Both tools change the host workspace without separate confirmation.

To remove a file in Code mode, ask `Delete tmp/old draft.txt`. The agent is instructed to use `delete_file` only on explicit requests. **Deletion is permanent and runs without a separate confirmation.** Each call takes one literal path relative to the CLI working directory or the web workspace. Even with `--dev-image`, deletion affects the host file and the next development command refreshes its copy.

The tool rejects absolute paths, parent traversal, directories, symbolic links, multiply linked files, Git metadata, `.agent`, `.env`, `.env.*` and active session storage. It never expands wildcards or removes directories recursively. A missing file returns a tool error.

To check search by itself or ask the general agent for sources, run:

```bash
python3 -c 'from inquiry_loop.providers.web_search import search_web; print(search_web("Python asyncio Queue shutdown documentation", max_results=3))'
python3 agent.py "Find the official Python asyncio Queue.shutdown documentation and cite its URL."
```

### Workspace instructions

Put project rules such as test commands or editing conventions in a UTF-8 `AGENTS.md` at the workspace root. In the CLI, the root is the working directory from which you launch Inquiry Loop. The web server uses its configured workspace. Code mode reads the file at the start of each request, including after resuming a session and when using a development image. Edits apply on the next request.

Inquiry Loop includes the file in the model's instructions. Its built-in rules, tool permissions, and explicit user requests still apply. Keep secrets out of the file, since the configured model provider receives it. Chat and Research do not load these rules. Nested instruction files are outside this scope.

Use `/status` to check whether the current root file is ready. An absent or empty file adds no rules. Unreadable files, links, non-regular files, invalid UTF-8, and files over 16 KiB are skipped with a notice in Code mode.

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

## Attach an image

Select a [vision-capable model](limitations.md#image-input-by-backend). To send a screenshot directly with a one-shot Code request, run:

```bash
python3 agent.py --image "$HOME/Desktop/My screenshot.png" "Explain this dashboard."
```

For Strata, use a served model with image input. If the server's model list does not advertise that capability, set `STRATA_VISION_MODELS=MODEL_ID` in `.env`. Use comma-separated exact IDs for multiple models. For llama.cpp, see [vision GGUF setup](#vision-ggufs). Restart Inquiry Loop after editing `.env`.

For Chat, start `python3 agent.py -i`, then enter:

```text
You> /chat
You> /attach "~/Desktop/My screenshot.png"
You> /attach
You> What does the memory chart show?
```

You can also type `/attach ` and drag a file from Finder into Terminal. Quoted paths and backslash-escaped spaces work. On macOS, press Control–Shift–Command–4, select a region, then enter `/paste` to attach the clipboard image. This does not submit a prompt.

`--image PATH -i` starts with one pending image. `/attach` shows its name, original format and processed dimensions. `/detach` removes it. Switching between Chat and Code keeps it. Replacing it (even unsuccessfully), changing models, entering Research, `/new` or `/resume` clears it. Reattach after a failed submission. Images cannot be used with Research or the stub.

The CLI reads the selected file directly, even outside a `--dev-image` workspace. This does not grant tools access to its directory. PNG, JPEG, GIF and WebP inputs are limited to 10 MiB and 25 megapixels. The first frame is converted to PNG with a longest side of at most 2,048 pixels. Hosted models receive that image. It is attached to one prompt, but traced conversations save it in SQLite and can resend it as history. Use `--no-trace` for independent requests without local persistence.

## Standalone terminal dashboard

When a Fedora desktop client uses an inference server on a Mac over SSH, run the dashboard **on the Mac** with the engine selected. No local chat session is needed.

```bash
python3 agent.py --dashboard --engine moe
python3 agent.py --dashboard --engine strata
```

Choose the matching command. The dashboard reads the engine's metrics using the settings on the machine running the monitor, including `MOE_BASE_URL` or `STRATA_BASE_URL`. Use `--base-url http://127.0.0.1:8091/v1` with `--engine moe` to override the address for this run. Use the server's listening port on the Mac, even if the tunnel uses another port on Fedora.

The **SERVER** view includes requests from all clients of that engine. It cannot identify which requests came from Fedora or show a remote session's mode or PID. Live monitoring retries after an outage. Use `--once` or `--json` for one reading. The `--pid` filter applies only to local discovery.

For local session details, run the following command on the machine running the CLI, web app or desktop client. You can start the monitor before or after the client. The desktop client appears as WEB because its local Python process publishes the snapshot.

```bash
python3 agent.py --dashboard
```

The live overview refreshes every three seconds and follows model switches. For MoE, the header follows the model reported by the shared gateway, even when another session switches it. If the gateway supplies no model name, the header falls back to the session selection. The monitor keeps one instance in focus. Press **Tab** or **n** for the next instance, **p** for the previous one, **Space** to pause or resume, and **r** for an immediate refresh. **q** or **Ctrl+C** closes only the monitor. Set `NO_COLOR=1` for a monochrome display.

The graphs show recent trends for the displayed model. Each graph scales to its own recent range. The monitor uses up to 48 engine samples or builds a rolling history from successive polls. GPU temperature and power use current hardware readings or the latest history sample, as in the browser. A dash means no reading is available. Wider terminals show context and memory bars alongside recent requests. Use `--once` for the detailed text report.

The monitor makes no inference calls, starts no model server and opens no session database. It works with `--no-trace` sessions. For a single snapshot or a specific process, use the PID shown next to CLI or WEB.

```bash
python3 agent.py --dashboard --once
python3 agent.py --dashboard --pid 12345
python3 agent.py --dashboard --json
```

`--once` prints all available rows. Redirected output also defaults to one snapshot. `--json` prints an array of current snapshots and exits. Combine either flag with `--pid` to select one process.

- Each running CLI or web process publishes its active engine, mode, busy state and saved session prefix when available. Browser tabs sharing one server share one entry. One-shot CLI runs are discoverable while handling the request. Short requests can finish between refreshes.
- Strata, MoE Engine and llama.cpp use the same [engine metrics](web.md#engine-dashboard) as the browser. Available readings include context, throughput, hardware, queue depth, cache usage and up to 12 recent calls. Server measurements can cover other clients of the same engine. Avoid summing them across instances. **BUSY** describes the app instance, while **Server** describes the engine.
- MLX, AirLLM and OpenAI show available local settings and call statistics. Request rates include prompt processing and overhead. Generation rates measure decoding. Missing counters stay hidden. An unloaded web backend can still show Strata or MoE server metrics.
- Discovery works under the same OS account. macOS and Linux use Unix sockets in `/tmp/inquiry-loop-<uid>`. Windows uses local named pipes and temporary access tokens in `%LOCALAPPDATA%\Inquiry Loop\monitor`. Run `.\desktop\.venv\Scripts\python.exe agent.py --dashboard` in PowerShell. Desktop sessions appear as WEB. Each connection reads one snapshot. There is no command channel or additional TCP listener. The feed excludes conversations, tool arguments, attachments, API keys and endpoint URLs. Any process under the same account can read these metrics. If local monitoring is blocked, inference still works and the instance will not appear. A server timeout can delay a refresh.

## Interactive sessions

Press **Esc** once while a request is running in a terminal to stop it. Interactive mode returns to the prompt and keeps the last completed conversation checkpoint. A one-shot command exits with code 130. Saved runs are marked `interrupted`. Like Stop in the web interface, cancellation can take time if a model or tool must finish its current call. It cannot undo actions already taken.

**Ctrl+C** still ends the interactive session. Esc is inactive during approval prompts and when standard input is redirected.

At `You>`, paste a multiline prompt, review it with the arrow keys, then press Enter to send it as one request. Terminals that support bracketed paste preserve line breaks and blank lines. Piped input still treats each line as a separate request.

| Command | Behavior |
| --- | --- |
| `/models openai\|strata\|mlx\|llama [TERM]` | List models from the selected API or local cache. Optionally filter the results. |
| `/model NUMBER` | Select an entry from the latest successful `/models` list. |
| `/model delete NUMBER` | Preview and confirm deletion of one MLX or GGUF entry from the latest local model list. |
| `/model delete retry` | Review and retry a deletion that removed only part of the previewed file set. |
| `/model unload` | Close the resident local model, including one retained while OpenAI is active. |
| `/model openai MODEL_ID` | Select a specific model ID on the configured OpenAI API project. |
| `/model strata MODEL_ID` | Select a specific model ID at the configured Strata endpoint. |
| `/model mlx SNAPSHOT_PATH` or `/model llama GGUF_PATH` | Load a local snapshot or GGUF. Quote paths containing spaces. |
| `/model openai\|strata\|mlx\|llama` | Switch to that engine's configured model and keep the active research settings. |
| `/effort [low\|medium\|high\|max]` | Show or set reasoning effort for a supported OpenAI model. |
| `/tool_calls on\|off` | Show or hide tool activity, working note preparation and shortening, auto-compaction estimates and skipped-source notices in the current CLI process. Defaults to on. |
| `/chat` | Restore Chat for the current model. Chat is tool-free by default. |
| `/connectors [NAME]` | List registered connectors or inspect one account and its permitted reads. |
| `/attach [PATH]` | [Attach an image](#attach-an-image) for the next Chat or Code prompt, or inspect the pending image. |
| `/paste` | Attach an image from the macOS clipboard. |
| `/detach` | Remove the pending image. |
| `/code` | Enter the general agent and restore its tool-using conversation. This is the default at launch. |
| `/search [--mlx\|--gguf] TERM` | Find up to five local models on Hugging Face. |
| `/download OWNER/REPO [FILENAME]` | Cache a model snapshot or selected file and print its load command when available. |
| `/status` | Show token recovery settings, the active engine, model, cached revision where available, mode, and reasoning effort. In research mode, include the evidence setting and threshold, for example `Mode: research (enforce, threshold: 0.65)`. The threshold is `n/a` in off mode and in shadow mode without an explicit threshold. Works with `--no-trace`. |
| `/research [off\|shadow [threshold]\|enforce [threshold]]` | Switch to research in the current session. With no argument, use `shadow`. |
| `/new` | Start a fresh conversation in Code mode while keeping the model loaded. The first request creates a saved session in the selected mode when tracing is enabled. |
| `/sessions` | List saved sessions and backend identities. |
| `/session ID rename "TITLE"` | Rename a saved session by full ID or unique prefix. |
| `/session delete ID` | Delete one saved session by full ID or unique prefix, including its runs and trace events. |
| `/session delete all` | Delete every saved session and its traces from the current database. |
| `/resume ID` | Restore a completed conversation checkpoint using a full session ID or unique prefix. |
| `/compact [off]` | [Shorten older context](#manual-context-compaction) for the active saved Chat or Code session, or clear the manual selection. |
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

Each run’s timing summary starts with the selected backend (for example, `mlx processed request in …`) and reports elapsed time and tokens per second when available. Interactive mode reports model initialization separately. Local decode speed and API request throughput use different timing bases. If timing is missing for some calls, the CLI, web summary and /stats label the rate with the measured fraction. The rate uses total measured tokens divided by total compatible measurement time. Elapsed time includes retries. N/A means no usable rate. Gemma Code completeness checks ask for evidence from files and explicit limits on verification.

The token summary shows the latest attempt’s prompt and generated tokens, output cap, context size and remaining space when available. Recovery attempts and omitted turns are counted across the request. A warning appears when the remaining space is smaller than the output cap. Future messages and tool results can use more space. Use `/stats` to inspect individual attempts in saved runs.

A token stop can mean the output cap was reached or the context budget was exceeded. If the backend reports only a length stop, the cause can be unknown. Missing counts appear as `unknown`. The configured cap alone cannot tell you how many tokens were generated. Traces record counts and classifications in `model_token_limit` events and omit partial responses and tool arguments from those events.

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

After the final switch you are back in your MLX chat. Resuming a saved conversation restores its reasoning effort when supported. To start directly with an OpenAI model, pass `--llm=openai --model MODEL_ID`. Use a fresh `/research` question for a cited comparison. Each research request uses only that question and its retrieved evidence.

## Compile and run workspace code

With a local Docker engine running, build the development image once and launch the CLI from the project you want the agent to work on.

```bash
# From the Inquiry Loop checkout
docker build -f docker/development.Dockerfile -t inquiry-loop-dev:local .

# From your coding workspace
python3 /path/to/inquiry-loop/agent.py --interactive --dev-image inquiry-loop-dev:local
```

To enable the image automatically, put this line in the Inquiry Loop checkout’s `.env` and restart. This works even when you launch the CLI from another project.

```dotenv
INQUIRY_DEV_IMAGE=inquiry-loop-dev:local
```

The CLI and web server check command-line options first, then the exported environment variable, then the checkout’s `.env`. A blank value disables the default. Use `--dev-image NAME` to select another image or `--no-dev-image` to disable development tools for one launch. The web server only applies the default with `--workspace`. The `/status` command reports the configuration. Docker starts the container on the first development command.

For Python scripts and tests, use `run_workspace` with `program="python3"` and separate arguments such as `args=["python/core/core.py"]`. If the agent tries `run_shell`, the command is rejected and the error identifies the available execution tool.

For Rust, try asking “Use run_workspace to run rustc --version and cargo --version.” The host `run_shell` tool does not accept either program.

In `/code`, the agent can use `run_workspace` for `python3`, `gcc`, `g++`, `rustc`, `cargo`, `go`, `make`, and workspace-relative executables such as `./hello`. Builds target Linux, including when Docker runs on macOS or [Windows with WSL2](windows.md#m5--docker-development-tools). The runner uses an offline scratch copy and retains build outputs for the current request. Use `edit_lines` or `write_file` for persistent source edits. The container has a 60-second limit per command, bounded output, and no host mounts. Go and Cargo dependencies must already be available to the project or supplied by an approved image. The image must be available locally before starting work.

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
| **MoE Engine** (default) | `python3 agent.py --llm moe -i` | Start the [MoE server](#moe-engine) or configure a tunnel to it. |
| **OpenAI** | `python3 agent.py --llm=openai -i` | Set `OPENAI_API_KEY`. |
| **MLX-LM** | `python3 agent.py --llm=mlx -i` | Apple Silicon with compatible weights. Code mode requires a tokenizer with native tool calling. Use `--model` for a model repository or `--model-path` for a local directory. |
| **llama.cpp** | `python3 agent.py --llm=llama --model-path /path/to/model.gguf -i` | Install the unified `llama` CLI or `llama-server` and use a local instruct GGUF with a tool-aware chat template. |
| **Strata** | `python3 agent.py --llm=strata -i` | Start Strata and load a model. Copy the serving URL and model ID from its Serving screen. |
| **AirLLM** | `python3 agent.py --llm=airllm --model-path /path/to/Qwen3-snapshot -i` | Experimental Apple Silicon backend. Install compatible AirLLM and MLX packages separately and supply a local dense Qwen3 snapshot. |
| **Offline stub** | `python3 agent.py --stub --no-trace` | Uses the installed CLI dependencies to run a scripted demonstration without inference. |

For MLX, set `MLX_MODEL` in `.env` or select a model on the command line. The built-in fallback is `mlx-community/Qwen3-4B-4bit`. The example config selects `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`. First use may download the selected weights, which are kept in the Hugging Face cache. `MLX_MAX_TOKENS` and `MLX_MAX_CONTEXT_TOKENS` control output and total context. The prompt must fit within the context after reserving the output budget.

MLX models without native tool calling can run in `/chat` and synthesize answers in `/research`. If the tokenizer has no chat template, Inquiry Loop supplies a plain-text conversation prompt. Prefer an instruct checkpoint for following chat or citation instructions. Choose a tool-capable model such as the default Qwen3 for `/code` or a one-shot task that uses tools.

By default, Inquiry Loop asks the MLX chat template to disable thinking. Set `MLX_REASONING_BUDGET=1024` to request thinking and cap it at 1,024 tokens per model call on models with recognized reasoning delimiters. Models without those delimiters run with thinking disabled. Set `0` to request no thinking or `-1` to request thinking without a separate cap. Thinking tokens and delimiters share the overall `MLX_MAX_TOKENS` budget.

Set `MLX_TIMEOUT=300` for a five-minute limit on each MLX model call. Inquiry Loop checks the deadline between prompt prefill chunks and generated tokens. An in-flight GPU operation can finish before the timeout takes effect. Model loading and external searches have their own timing. The timeout is disabled by default or with `0`. Restart Inquiry Loop after changing these settings.

### Strata

For Strata, set `STRATA_BASE_URL` in `.env`. The default is `http://127.0.0.1:8080/v1`. For a separate machine, use its reachable IP address or hostname, such as `http://192.168.1.50:8080/v1`, and configure Strata to listen on an interface reachable from Inquiry Loop. Set `STRATA_API_KEY` if the server requires it. Use `STRATA_MODEL` to set the default model ID, or let Inquiry Loop select it when the server lists exactly one. `STRATA_MAX_TOKENS` sets the output budget.

Inquiry Loop passes `STRATA_THINKING` to the model’s chat template as `enable_thinking`. Support depends on the served model and template. If a request times out, Inquiry Loop reports the failure without retrying. Check the server or increase `STRATA_TIMEOUT` before trying again.

Start with `python3 agent.py --llm=strata -i` or switch from another backend with `/model strata`. Use `/models strata [TERM]` to list served model IDs, then `/model NUMBER` or `/model strata MODEL_ID` to select one. With `--llm=strata` at startup, `--base-url` and `--model` override the defaults for that process. Restart Inquiry Loop after changing the endpoint in `.env`.

### OpenAI models and reasoning effort

Choose `gpt-6-luna`, `gpt-6.2-sol`, `gpt-6.2-astra`, or `gpt-6.3-astra` with `--model` at startup or with `/model openai MODEL_ID` during a session. The CLI and web app use the OpenAI Responses API for these models in Chat, Code, and Research. GPT-6 Luna supports medium reasoning effort on Responses; the default `gpt-4o-mini` uses Chat Completions. Set `AGENT_MODEL` in `.env` to change the startup default. [OpenAI model guide](https://developers.openai.com/api/docs/guides/latest-model)

```bash
OPENAI_REASONING_EFFORT=medium python3 agent.py --llm=openai --model gpt-6.2-sol --interactive
```

Use `/effort` to see the current effort and `/effort low`, `/effort medium`, `/effort high`, or `/effort max` to change it. The setting applies to subsequent requests and persists when you switch away from the model and back in the same process. Saved conversations restore their own level on resume. Legacy OpenAI models report effort as unavailable.

The Responses adapter sends requests with `store=false`. Tracing stores replayable Responses items, including encrypted reasoning, in the local SQLite checkpoint so chat and code can resume. Research still sends each question and its evidence independently. [OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning#preserve-reasoning-without-stored-responses)

### Local GGUF models with llama.cpp

Install the [unified llama CLI](https://llama.app/docs/installation) or use a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) for your platform. Inquiry Loop looks for `llama-server` and then `llama` on your PATH. You can set `LLAMA_SERVER` to an explicit executable path, such as `LLAMA_SERVER=~/.local/bin/llama` in `.env`. When that unified executable resolves to a build containing a sibling `llama-server`, Inquiry Loop uses the standalone server; this avoids sending private model loads to the unified CLI's shared router service. If there is no sibling server, it invokes `llama serve`. The server binds to loopback and Inquiry Loop stops its private process when the session exits. For general agent tasks, choose a GGUF with a [tool-aware Jinja chat template](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md).

```bash
python3 agent.py --llm=llama --model-path /path/to/model.gguf "List the files here"
python3 agent.py --llm=llama --model-path /path/to/model.gguf --interactive
python3 agent.py --llm=llama --model-path /path/to/model.gguf --research --evidence-check enforce "What is the population of Phoenix?"
```

Both the CLI and web app pass `--metrics` to the private llama.cpp server automatically. Use a build that accepts this flag. To view live activity and counters, load the GGUF in the web app and open the [engine dashboard](web.md#engine-dashboard). A separate CLI process has its own server and counters.

Set `LLAMA_MODEL_PATH` in `.env` to omit `--model-path`. Saved sessions use the Hugging Face snapshot path for cached GGUFs and the resolved file path for other GGUFs. Older sessions keyed by the resolved file path can still be resumed with the corresponding model. Set `LLAMA_CONTEXT_SIZE` (default `8192`), `LLAMA_MAX_TOKENS` (default `2048`), `LLAMA_GPU_LAYERS` (default `999`, use `0` for CPU), or `LLAMA_TIMEOUT` (default `300` seconds) to suit the model and hardware.

With the default policy, when a llama.cpp request runs out of context, Inquiry Loop retries with fewer complete prior conversation turns. It keeps the current request and its tool results together and reports how many turns it omitted. The full history stays in the saved session. If the current task alone exceeds the window, narrow the task or increase `LLAMA_CONTEXT_SIZE`.

Set `LLAMA_REASONING_BUDGET=1024` in `.env` to cap thinking per completion on compatible models such as Gemma 4. Thinking uses part of `LLAMA_MAX_TOKENS`, so leave room for the answer. Set `0` to end thinking immediately or `-1` for unrestricted thinking within the overall output limit. Leaving the setting unset uses the server default. This requires a llama.cpp build with `--reasoning-budget`. Restart Inquiry Loop after changing `.env`. The run trace records the configured budget.

For llama.cpp options Inquiry Loop does not expose separately, set `LLAMA_ARGS` in `.env`. Arguments are split using shell-style quoting and passed directly to the private server, without a shell. For example:

```dotenv
LLAMA_ARGS="-cmoe --moe-cache-fit --moe-cache-mib 2048"
```

This supports flags such as `--moe-cache-fit`, `-cmoe`, and valued options such as `--moe-cache-mib 4096`. Clear the value to remove extra flags, and restart Inquiry Loop after changes. The selected llama.cpp executable must support each option. Inquiry Loop appends its managed model, alias, host, port, context and other server settings after `LLAMA_ARGS`.

The llama.cpp equivalents of `MLX_MODEL`, `MLX_MAX_TOKENS`, and `MLX_MAX_CONTEXT_TOKENS` are `LLAMA_MODEL_PATH`, `LLAMA_MAX_TOKENS`, and `LLAMA_CONTEXT_SIZE`. For the Qwen3 30B Instruct-2507 model above, download the [Q4_K_M GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF/blob/main/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf) to the same Hugging Face cache as the MLX weights.

```bash
hf download bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF \
  Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --cache-dir "$HOME/.cache/huggingface/hub"
```

Use the `.gguf` snapshot path printed by `hf download` for `LLAMA_MODEL_PATH`.

#### Vision GGUFs

`/download` caches a matching multimodal projector alongside the selected model GGUF when it finds one in the same Hugging Face revision. If a projector is offered in multiple precisions, the picker prefers F16. If there are several distinct matches, it lists their filenames so you can choose one with `/download OWNER/REPO MMPROJ_FILENAME`. For a local file or an explicit pairing, set both `LLAMA_MODEL_PATH` and `LLAMA_MMPROJ_PATH` in `.env`. The explicit projector applies only to that model. The same pairing logic can cache an audio-capable projector. Inquiry Loop currently accepts image attachments when llama.cpp reports image input.

## Scope and data handling

With development tools disabled, CLI file tools other than `move_file`, `remove_dir`, `delete_file` and `edit_lines` operate with the running user’s permissions and can access paths outside the project. With a development image configured, the CLI uses the same workspace restrictions as the web app, rooted at the current working directory. Only `run_workspace` runs in Docker. `write_file` changes real files and `run_shell` runs allowed commands on the host. Use an OS sandbox if you need stronger isolation.

With API inference, prompts and tool observations can be sent to the configured provider, including a Strata endpoint on another machine. MLX, llama.cpp, and AirLLM run on your machine. Tavily receives web queries, and TypeSafe receives the public research question and excerpts when Jev is enabled. Hosted incident benchmarks send only public runbook excerpts and synthetic case evidence. SQLite traces can retain requests, excerpts, tool output, and answers.

## MoE Engine

For a standalone Code question such as “Describe the purpose of the go folder”, Inkling uses the workspace's bounded tree listing and reads up to 1,200 characters of the root README.md if available. It summarizes the evidence in one tool-free call with a 128-token ceiling. Without a README the answer is an inference from entry names. The original conversation stays in the session. Requests with additional tasks, reviews, edits or active skills follow the ordinary Code workflow.

In Code mode, ask “What tools do you have available?” to list the current tools. For MoE models, Inquiry Loop supplies their names as text and disables calls for that question. Inkling uses a separate, bounded formatting prompt for this list (128 tokens for the standard tool set). A tool-free answer retry can also use their descriptions. Normal coding requests still use callable schemas. The updated gateway advertises Inkling's 2,048-token ceiling. Native decode timings contribute to TPS even for responses that reach the output limit.

For the M20.8 or M20.9 gateway, start `sh start_m209.sh` for M20.9 or `sh start_m208.sh` for M20.8 in moe-profiler
with the other engine stopped. Use **List models** or `/models moe`.
Choose the number beside the desired model in the latest list. The first prompt may take a few minutes while the gateway loads the selection. Switching models can affect other clients and clear the server’s prompt cache. Saved chats remain on disk. Keep any drive containing required weights attached. Without an explicit choice or `MOE_MODEL`, Inquiry Loop uses the only listed model or the single active model advertised by a multi-model server.

For the single-model server, use the following setup.

Start the standalone moe-profiler server with `python3 server_m10.py --mac-sensors`
in its own checkout. Wait for http://127.0.0.1:8091/health to return 200.
From Inquiry Loop, use `python3 agent.py --llm moe -i`. The interactive
commands are `/models moe [TERM]`, `/model moe [MODEL_ID]` and `/model NUMBER`.
Use `/chat` for text, `/code` for tools or `/research` for research.

For the Gemma 4 26B worker, set `MOE_GEMMA_THINKING=true` in Inquiry Loop’s `.env` to enable reasoning. The default is false. Restart Inquiry Loop after changing it. The updated moe-profiler gateway must advertise thinking support. Short calls with explicit output limits (including working notes) keep thinking off. Gemma Code mode requests inspection after writes. Set `MOE_GEMMA_MAX_TOKENS=8192` to override the shared `MOE_MAX_TOKENS` for Gemma only. The gateway ceiling still applies. Thinking uses up to 2,048 tokens by default (half the cap for smaller requests). Set `MOE_GEMMA_THINKING_BUDGET` to override it with a positive integer below the output limit. On a length stop, Inquiry Loop continues safe partial prose or regenerates an answer with tools and thinking disabled when recovery is available. If the gateway rejects a malformed tool call, Code mode disables thinking for the correction attempt only. If Gemma fails before any tool runs, that retry offers only `list_dir` and `read_file`. The next normal turn restores the full tool list and configured thinking setting. Other MoE models ignore the Gemma switch.

MoE Engine has separate settings. MOE_BASE_URL defaults to
http://127.0.0.1:8091/v1. Set MOE_MODEL to override single-model discovery.
MOE_TIMEOUT defaults to 600 seconds and MOE_MAX_TOKENS to 8192. The CLI
and web app share this per-reply ceiling. To change it, set MOE_MAX_TOKENS
in .env and restart Inquiry Loop. By default, context size comes from the
selected model's `context_length` in the MoE server's model listing. Set
MOE_CONTEXT_SIZE to a positive integer to override the context budget Inquiry
Loop uses for monitoring and request planning. This client setting does not
resize the separately running MoE server; keep it at or below the server's
actual context size. The prompt and reply share the model's context window.
If the engine rejects the requested reservation before
generation and reports exact token counts, the client tries once more
with the remaining space. For a 32,768-token window and a 25,364-token
prompt, that allows up to 7,404 reply tokens. This adjustment keeps the
prompt intact and never resends a partial response or executes partial
tool calls. Explicit
--base-url and --model take priority. The local server uses a placeholder
key. MOE_API_KEY is only needed behind a proxy that requires authentication.
The Strata key and OpenAI key are never forwarded. Traced sessions include
the backend, model ID and endpoint. Model switching does not stop the server.
HTTP errors from Strata and MoE include the server's error code and message
when provided, and emit a warning to the Inquiry Loop process log. The warning
omits request content, headers and the full response body.

## Connectors

Enter `/connectors` in any interactive mode. The default installation reports `No connectors registered.` Set up Gmail below to enable account management. Installing a skill cannot register a connector or grant account access.

For an explicitly registered adapter, `/connectors NAME` shows the public account label, connection state and reads permitted by the account. These commands work without a loaded model. A tool-capable model must also be allowed by the connector before it can use those reads in Chat. Code and Research receive no connector tools.

Chat with enabled reads allows one read per model turn and reserves the final step for an answer. With `--max-steps 1` it stays tool-free. A changed account or revoked permission blocks pending calls. Raw tool exchanges are temporary. The selected model receives results and the saved answer may include information from them. Write operations are disabled.

### Gmail sign-in on macOS

This release connects one account per Desktop client and macOS login. It fetches the account email address to verify sign-in. No mailbox tools are available to models yet, so `Chat tools: none` is expected even after successful sign-in.

1. In a dedicated Google Cloud project, enable the Gmail API. Configure Google Auth Platform branding, audience and the [read-only Gmail scope](https://developers.google.com/workspace/gmail/api/auth/scopes). If your external app is in testing, add your address as a test user.
2. Under **Clients**, create a **Desktop app** client. Follow [Google’s setup guide](https://developers.google.com/workspace/gmail/api/quickstart/python) through client creation. Save its JSON outside the repository, for example at `~/.config/inquiry-loop/gmail-desktop.json`. Keep the file private. Inquiry Loop handles sign-in itself.
3. In the Python environment you use for Inquiry Loop, install the updated dependencies. Export the path in the shell that launches each interface.

```sh
python3 -m pip install -r requirements.txt
export INQUIRY_GMAIL_CLIENT_FILE="$HOME/.config/inquiry-loop/gmail-desktop.json"
python3 agent.py -i
```

Enter `/connectors gmail connect`. Complete consent in the Mac's browser, then check the terminal for the confirmed email address. Press Ctrl+C while waiting to cancel. The callback listens on a temporary loopback port for up to three minutes. The [desktop OAuth flow](https://developers.google.com/identity/protocols/oauth2/native-app) uses PKCE and checks the returned state.

| Command | Effect |
|---|---|
| `/connectors gmail` | Show local account status without contacting Google. |
| `/connectors gmail refresh` | Ask Google for a fresh access token. This also checks whether the grant is still valid. |
| `/connectors gmail disconnect` | Delete the local grant. Google authorization remains in place. Use this before switching accounts. |
| `/connectors gmail revoke` | Delete the local grant and ask Google to revoke authorization. This can affect other clients in the same Google project. |

The CLI and local web app share the **Inquiry Loop Gmail** Keychain entry for that client ID. It contains the email, authorization revision and refresh token. Access tokens stay in memory and refresh on demand. Restart with the same client file to reuse the grant. Unsetting the variable hides the connector and leaves the grant intact. Use disconnect or revoke first to remove it.

If Keychain is unavailable, check that the login keychain is unlocked, the current interpreter has `keyring` installed and access is allowed. There is no plaintext fallback. Check [Keychain access controls](https://keyring.readthedocs.io/en/latest/#security-considerations) when sharing a Python interpreter with other programs. If Google reports an expired or revoked grant, reconnect. If revocation fails or you already disconnected locally, remove the app under [Google Account connections](https://myaccount.google.com/connections).

## Skills

Start an interactive session and type `$` at the beginning of the prompt to complete a skill name. Use Tab to complete a match. For a single shell request, quote the mention to prevent shell expansion.

```sh
python3 agent.py '$code-review Review the latest changes'
```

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

Use `/resume ID` or `python3 agent.py --resume ID "Continue"` with the matching workspace and model. With tracing enabled, a pin selected before the first request is saved when the conversation starts. Changing or clearing a pin in an existing session takes effect immediately. The CLI and web app can resume the same pin when they share the database, workspace, backend, model and mode. With tracing disabled, pins stay in memory per model and mode.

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

Enter `/skill auto` in an interactive session or pass `--auto-skills` at launch. For example, run `python3 agent.py --auto-skills 'Review the latest changes'` to offer the bundled Code skills for one request.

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

To add supporting files, place them beside `SKILL.md` under `references/`, `assets/` or `scripts/`. Name paths exactly in the instructions. For files outside those subfolders use a relative Markdown link or a backtick-delimited path. For example, a release notes skill could include this paragraph.

```markdown
Read [the checklist](references/checklist.md) and fill in `assets/release.md`.
When the user asks to validate the changelog, run `scripts/check.py` with
`CHANGELOG.md` as its argument using run_skill_script.
```

The helper runs with `python3 -I -` in the offline workspace copy. The runner streams the source over standard input and passes arguments separately. It adds no skill directory mount. External siblings and interactive input are unavailable. A helper can inspect the workspace copy and return output to the model. Container edits expire with the request.

### Creating and managing skills

Use interactive Code mode with a tool-capable model. After a successful workflow, try the following request.

```text
$skill-creator Turn our Python review into a python-review skill. Include a short checklist for regressions.
/skill preview
/skill test
```

The creator can read workspace files and prepare a draft. Review the destination, diff, warnings and supplied examples. Ask the creator to omit the optional skip example if it does not apply. `/skill test` sends the description and each example separately to the active model, which may be hosted. It reports whether the model selected the draft for the match and skipped the near miss. These checks are advisory and never run a returned tool call. They test routing in isolation. Actual Auto selection also depends on trust, competing skills and context limits.

Copy the exact `/skill apply TOKEN` command from the preview to save, or use `/skill discard`. A new proposal replaces the previous one. Pending changes live in memory and expire on reset or exit. After applying, try `$python-review Review my latest changes`. To revise it, ask `$skill-creator Improve python-review by checking exception handling`. Existing companion files carry forward in creator drafts.

For the [Skill Builder](web.md#skill-builder) workflow without inference, enter Code mode and pass one quoted JSON object. For example, run

```text
/skill build '{"name":"commit-summary","description":"Summarize staged changes","instructions":"Read the staged diff and write a concise subject line.","activate":"Write a commit subject","skip":"Explain git add"}'
```

For an edit, run `/skill fields commit-summary`, keep the returned name and revision, and edit the returned fields. Applied drafts retain `activate` and optional `skip` in the local management marker. Exports omit them. For older or imported skills, enter a matching example once and apply the change. For both creation and editing, `skip` is optional. Omit it or leave it blank to test only the matching example. Pass that object to `/skill build`. Use `/skill preview` to read the complete proposed SKILL.md followed by the diff (`-` removed, `+` added), optionally run `/skill test`, then use `/skill apply TOKEN` or `/skill discard`.

#### Portable drafts

A minimal package contains a UTF-8 `SKILL.md` with YAML `name` and `description`, followed by Markdown instructions. Prefer lower-case hyphenated names. Resolve referenced files relative to the skill folder, even when launched elsewhere. Keep agent-specific settings optional. Document required tools, versions, dependencies, installation and test commands in `README.md`. See the [Advisor packaging fixture](../tests/fixtures/skills/llm-deployment-advisor/README.md).

Both `draft_skill` and `/skill build` accept optional companion files, for example `"files":[{"path":"tests/check.py","content":"assert 1 + 1 == 2"}]`. Legacy strings with a path, newline and contents still work. A path and its contents can also be consecutive strings. Omit unchanged files to carry them forward. Use a full folder update to remove files.

During model authoring, `stage_skill_file` accepts one path and its complete content per call. Staging the same path again replaces its contents. The next successful `draft_skill` combines staged files, inline overrides and existing files into one validated preview. Staging is private to the current run. Only applying the preview writes the skill.

- Reference runtime files under `scripts/`, `references/` and `assets/` from the definition.
- Tests under `tests/` and root files `README.md`, `LICENSE`, `CHANGELOG.md`, `requirements.txt`, `pyproject.toml`, `Cargo.toml`, `Cargo.lock`, `go.mod`, `go.sum` and `CMakeLists.txt` can accompany the draft without runtime references. Packaging these files never installs dependencies or runs tests.
- Use distinct portable paths. Validation rejects case and Unicode normalization collisions, file/directory conflicts, Windows device names and names ending in dots or spaces.

To export before installation, run `/skill export-draft TOKEN "portable copy"` using the draft token. Choose a new folder under an existing workspace directory outside the skill roots. Inspect the entire export and use its **new** token with `/skill apply TOKEN`. Applying or discarding the export returns to the original pending draft. Use `/skill preview` to inspect it again. A folder export is an unverified working copy.

#### Validation reports

Run `/skill preview` to find the current creation, revision or import token. Review the source first.

- `/skill validate TOKEN` rechecks package structure and runs **all** supported standalone sources under `scripts/` and `tests/` in separate offline Docker containers. It runs without arguments. Missing Docker leaves Python syntax checks available. The summary includes local diagnostics.
- `/skill test` checks the matching example and optional skip example with the current model. Imported folders without examples show these checks as not applicable.
- `/skill native TOKEN PATH` requests one approved host run. A standalone run of an installed copy using `@NAME` is separate from a draft report.
- `/skill report TOKEN` prints redacted JSON for the current draft. Save it before applying, discarding, replacing the draft or exiting. Rechecking one source updates its results for that environment.

The JSON includes a schema version, package SHA-256, numbered sources, languages, test or helper roles, check names, environments, statuses, timestamps and fixed diagnostics where available. Local output also identifies the files and commands. Share only the JSON. Success in one environment does not certify another.

For `hardware_probe.py`, output must be a JSON object with OS, CPU, RAM, disk and GPU information. The historical `_gb` fields mean GiB. An explicit `units` field must be `GiB`. Invalid JSON, zero total RAM, inconsistent memory values or double-counted unified memory fail validation. Missing GPU or CPU identification blocks a complete result. Generic helper outputs remain untested without a dedicated validator. Provide portable assertions in the package tests. See the [reference calculations and test command](../tests/fixtures/skills/llm-deployment-advisor/README.md).

#### Verify a draft in Docker

In Code, use [the offline development image](#compile-and-run-workspace-code). Set `INQUIRY_DEV_IMAGE=inquiry-loop-dev:local` or launch with `--dev-image inquiry-loop-dev:local`. The runner uses an existing local image. It does not pull images or install packages.

```text
/skill runner
/skill preview
/skill verify TOKEN scripts/hardware_probe.py
/skill verify TOKEN tests/test_probe.py
```

Replace `TOKEN` with the current creation, revision or import preview token. Use the exact relative path, quoted if it contains spaces. Inspect the files first. Each verification runs one selected source with no arguments in a fresh offline Linux container. It copies only the staged skill package. The installed copy, original preview and project files stay unchanged. Use the original token to apply the draft separately.

| Source under `scripts/` or `tests/` | Required toolchain and check |
|---|---|
| `.py` | Python 3.11+ recommended. Compile with `py_compile` and execute in isolated mode. Files named `test*.py` under `tests/` use the standard library unittest loader. Empty and fully skipped suites fail. |
| `.rs` | `rustc` with edition 2021 support. Compile one executable with a main function. |
| `.c` | GCC with C17 support. |
| `.cc`, `.cpp`, `.cxx` | G++ with C++17 support. |
| `.go` | Go 1.18+ with `go build -buildvcs=false` and a main package. |

Target standalone programs using standard libraries. Project builds, dependency installation and arbitrary build commands are outside this check. Declare versions and dependencies in the skill README. Package validation and local Python syntax checks can run without Docker. No draft code executes on the host. Missing prerequisites block execution. The runner reports the package digest, image ID, tool version, command stages, bounded output and exit status. Each container command has a 60-second limit and an 8,000-byte limit per output stream. The container has two CPUs, 1 GiB of memory and no external network.

A passing program exited successfully. Verify important output with assertions in tests. Hardware readings describe the container. They cannot verify a recipient's Mac or PC. Activation checks remain separate under `/skill test`.

#### Repair and retest

After `/skill validate TOKEN`, use `/skill repair TOKEN` for a Skill Builder draft with a failed local or Docker source check. The active tool-capable model receives up to 16,000 bytes of staged helper source, excerpts of the instructions and failing test, and bounded diagnostics. Review sensitive material before sharing. The model can propose one exact replacement per attempt within supplied `scripts/` helpers. Tests and instructions stay unchanged. The repair budget allows two attempts, up to 2,048 output tokens each and a five-minute deadline checked between operations.

Each accepted change refreshes the preview token, checks package references and reruns all supported offline checks. Use `/skill preview` for the latest draft even after interruption. Review any failed or blocked checks. Recheck native behavior separately before applying. Repair never installs a skill.

#### Invoke the Advisor directly

From a local macOS or Linux terminal in Code mode, send `$llm-deployment-advisor Recommend local model settings`. A managed Advisor referencing `scripts/hardware_probe.py` offers one native review. Type the displayed phrase to run the probe and share selected OS, CPU, RAM, GPU and free disk fields with the active model in this request. The model may be remote and can include those readings in saved answers. Enter declines. Pinned, automatic and nonterminal use do not issue this prompt. The standalone commands below keep the results local.

#### Review a native run

In interactive Code on macOS or Linux, request a review for a draft, an import preview or an enabled managed copy. The first form takes the current preview token. The second takes the managed folder name prefixed with `@`.

```text
/skill native TOKEN scripts/hardware_probe.py
/skill native @llm-deployment-advisor scripts/hardware_probe.py
```

Choose one command. For a standalone program, append arguments as separate words with shell-style quoting. Arguments are passed directly. Avoid secrets in arguments, files and output. The execution machine is the machine running the CLI, including when you use SSH. A remote inference endpoint does not move execution.

Review the complete source, package fingerprint, temporary directory, compiler or interpreter, arguments and every command. **Native execution grants the program and its children your account permissions.** They can read private data, write or delete files and use the network. This includes compile-time code and subprocesses the program chooses to launch. Approve only code you trust. The tool cannot predict or independently approve every subprocess. For untrusted inputs, use Docker or decline execution.

Type the displayed one-time phrase within five minutes. Press Enter to decline. A new invocation requires another review. Source changes invalidate approval. A reviewed draft runs its staged bytes. Changes to the original import folder require a new import to take effect. Native verification never applies the draft or sends the result to a model automatically.

A temporary copy, a minimal process environment and closed standard input reduce incidental exposure. These measures do not sandbox code. Each phase is limited to 60 seconds and 16,000 combined output bytes. Ctrl+C interrupts execution. The runner attempts to stop the process group and remove the temporary copy. External writes and detached processes can persist.

The [standalone source formats](#verify-a-draft-in-docker) also apply here. Python uses the running interpreter. Other toolchains must be installed locally. No toolchain is downloaded. Docker is never a fallback. If hardware detection is unavailable, supply the target OS, CPU, total and available RAM, GPU, memory type and free disk space manually.

Use `/skill manage` to list managed copies. Each operation below prepares a preview and needs its own approval.

| Command | Effect after approval |
|---|---|
| `/skill import "incoming/python review"` | Copy a workspace folder into `.skills/<name>`. |
| `/skill import @KEY` | Copy a discovered skill, including an external Codex or Claude skill. Use the exact key from `/skills`. |
| `/skill update NAME FOLDER` | Replace a managed copy with a complete same-name package. Review any file deletions. The source can also be `@KEY`. |
| `/skill export KEY exports/python-review` | Write a portable copy to a new workspace folder. Create the parent directory first. |
| `/skill disable NAME` and `/skill enable NAME` | Move the managed folder out of discovery and back. |
| `/skill remove NAME` | Archive the managed folder under `.skills/.removed-*`. |

The registry refreshes after approval. Only copies created or imported through the manager can be replaced, disabled or removed. External originals stay in place and may still appear in discovery. When names overlap, use the qualified key from `/skills` for selection and export, and the managed folder name for changes. Updates, disabling and removal clear affected pins and trust.

Packages use UTF-8 text, up to 512 KiB total, 128 entries and ten levels. The definition can be up to 128 KiB and individual companion files up to 64 KiB. Finder metadata files named `.DS_Store` are omitted from package snapshots and replacements. Other hidden files, links and protected workspace paths are rejected. Review the entire package for private data before exporting. Portable copies include metadata and companions and omit the local management marker.


### Directory audits in Code mode

The CLI and web agent can use `list_tree` for a recursive inventory. Paths are relative to the requested folder. The tool skips symlinks, protected metadata, virtual environments, node_modules, Python caches and .DS_Store. It limits output to 400 entries, 12,000 path characters, eight levels and 4,096 scanned names. Check the skipped count and truncation flag. For a partial tree, request a narrower folder. File presence alone does not establish functionality.

For explicit completeness questions such as “Is the go folder learning path complete?”, Code can automatically inventory the named folder, read up to 12,000 characters of README.md, and sample up to 2,000 characters each from one source file and one test. Similar filenames are review hints only. These reads do not execute code.

### Qwen4 reasoning

Select Qwen4 on MoE and use `/effort off`, `/effort low`, `/effort high` or `/effort xhigh`. The alias `/reasoning` also works. The web and Tauri clients use the same Reasoning effort control. For Qwen4 and supported OpenAI models, the first request saves the current effort. Later changes save immediately in that conversation. Both `/resume ID` and `--resume ID` restore it across restarts. Older sessions use the effort recorded at the start of the latest run. If no level was recorded or the model no longer supports it, the current setting stays in effect. With tracing disabled, effort stays in memory per model. Set `MOE_QWEN4_REASONING=low` in the client .env to change the initial level from off. Reasoning shares the output budget. Explicitly short helper requests and recovery calls run with reasoning off. Older gateways must be updated for this setting.

When MoE rejects an invalid tool call, Code mode announces an automatic retry if available. The first HTTP 502 diagnostic stays at debug level. If the engine rejects the retry too, the final error includes the HTTP status and reason.

### Go server demos

When a Docker workspace `go run` times out after announcing a running server and a Ctrl+C stop instruction, Inquiry Loop checks that Docker removed the container. After confirmed removal it keeps the output for diagnosis and allows file inspection and edits. Further workspace, shell and skill commands are blocked for that request. Verify changes in a new request. A timeout never counts as a passing check. Other timeouts retain the existing safeguards.
