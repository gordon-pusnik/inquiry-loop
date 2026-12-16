# Graceful recovery from token limits

**Hardware compatibility.** Use the older MacBook as the low-memory baseline. Keep context and output limits configurable per backend so users can select larger budgets when their hardware, model and server support them. Recovery must respect the active configuration on every machine and must never raise limits automatically.

Make short requests cost the same number of model calls as today. When a response runs out of space, preserve useful work, show what happened and stop safely if recovery cannot finish.

M1 through M4 are implemented. M5 is planned. Each checkbox is a separate change with its own tests. Start with Strata fixtures, then repeat each applicable change for one adapter per commit. Keep automatic recovery opt-in until the final checks pass. No model downloads or live API calls are required for unit tests.

## M1 · Report what ran out

- [x] Extend [ModelTokenLimitError and RunContext](../inquiry_loop/response_types.py) with a cause (output, context, unknown) and a response kind (visible text, tool call, mixed, unknown). Keep existing usage fields and ValueError compatibility. Hold any recoverable visible text in memory only. Never put fragments, reasoning or tool arguments in the exception message or telemetry.
- [x] Translate Strata length stops first. Read usage before raising. A configured ceiling alone does not prove how many tokens were generated. Use unknown when evidence is missing. Add adapter fixtures from the table below.
- [x] Extend [request metrics](../inquiry_loop/request_metrics.py) and the existing model_token_limit event path. Count each attempt once, including failed attempts. Show actual usage, configured cap, known context headroom, omitted turns and recovery count in CLI, then web. Label estimates and leave unavailable values unknown. Warn when the next planned generation would exceed known headroom.

**Pass when** a simulated Strata length stop at a configured 4,096 shows available counts and a useful reason in both interfaces. A missing usage object still works. No tool executes, traces contain no partial payload and normal response totals remain unchanged.

## M2 · Fit requests into the existing context

[Enable context budgeting in the CLI or web app](cli.md#context-budgeting). It defaults to off.

- [x] Add a pure budget function. Where counts are reliable, cap output at the smaller of the configured limit and context minus formatted input minus a safety margin. Count system instructions, history, tool schemas, tool results, images and recovery prompts. Respect model-specific minimums. Test the same prompt with small and large configured budgets. Verify that the smaller budget triggers recovery when needed and the larger one can complete in a single call without inheriting a MacBook-specific cap. Avoid loading a second model to count tokens.
- [x] Test trimming on a temporary prompt. Omit oldest complete prior turns first. Preserve system instructions, the current user request, tool pairs and required replay items. Keep saved history intact. If the current turn alone cannot fit, give a specific suggestion such as reading a smaller file range.
- [x] Introduce a shared per-request recovery allowance in RunContext. Start with **one extra model call total**, serially, across all steps. Zero disables new retries. Account for llama.cpp's existing retries before enabling shared retries there. Preserve its legacy behavior while the new policy is disabled. Check cancellation and existing step and time limits before each call.
- [x] Wire in exact local counts where available. For unknown remote windows, keep configured caps and use explicit server signals. Allow one compact retry on confirmed overflow if removable history exists. Never guess a context size from the output cap.

**Pass when** exact-fit, one-token-over, unknown-window and oversized-current-turn fixtures all behave predictably. A llama.cpp overflow followed by another limit cannot trigger nested retries. No saved turn changes.

## M3 · Continue interrupted answers

[Answer recovery](cli.md#interrupted-answers) shares M2’s opt-in switch and retry allowance. A length stop without visible text can trigger a concise, tool-free regeneration from the original prompt.

- [x] Begin with tool-free Chat through [engine.py](../inquiry_loop/engine.py). On a length stop with verified visible prose, keep the prefix and request only the missing ending with tools disabled. Recheck the budget. Use a bounded tail for continuity when the full prefix will not fit. Skip automatic continuation if the original instructions or essential context would be lost.
- [x] Join segments once, removing only unambiguous overlap. Stop on repeated text, empty output, another limit or cancellation. Return clearly labelled partial text when exhausted. Keep failed fragments and synthetic prompts out of future model history. Preserve the existing interrupted status on cancellation.
- [x] Extend to Research and verified final prose in Code separately. Validate assembled answers through each mode's normal checks. Keep structured incident results on their existing validation path. Handle streams separately so already displayed text is never printed twice.

**Pass when** a deliberately short output cap produces one coherent answer and one saved assistant turn after continuation. Repeated truncation yields a visible incomplete answer within the call cap. Mixed content, hidden reasoning and partial structured output never enter the prose path.

## M4 · Retry interrupted tool calls safely

[Code-mode tool recovery](cli.md#interrupted-tool-calls) uses the same opt-in setting and request-wide allowance as M2 and M3.

- [x] In [agent.py](../inquiry_loop/agent.py), discard the entire truncated batch, including any complete-looking siblings. Retry from the last valid state with a short instruction to request one smaller operation, such as a narrower read or an exact replacement. Never repair or execute fragments.
- [x] Validate the new response normally before dispatch. Retain previous tool results and prevent replay of already completed mutations. If the outcome of an earlier write or command is uncertain, stop and report it. Do not retry timeouts, refusals, unrelated malformed responses or cancellations as token failures.

**Pass when** a truncated write followed by a valid smaller edit changes a temporary file exactly once. A second truncation makes no new changes. A completed command earlier in the turn runs only once. Test cancellation between attempts.

## M5 · Write large files in small pieces

- [ ] First teach Code mode to prefer the existing unique old_text replacement for small edits. Test repeated matches, CRLF and unchanged surrounding content.
- [ ] For large new files or rewrites, add a request-scoped draft with ordered chunks, byte limits, duplicate detection and explicit finalization. Accept only fully validated calls. Keep draft bytes on disk and return compact progress receipts. Bound prompt growth by replacing acknowledged draft payloads with receipts in the working prompt where the backend permits it. Keep tool pairs valid.
- [ ] Apply existing workspace restrictions at creation and finalization. Verify the destination has not changed, preserve permissions and publish by atomic replacement on the same filesystem. Clean up on failure, cancellation and session close. Count ordinary chunk calls against the existing step limit. Reserve recovery calls for actual truncation.

**Pass when** a file larger than one completion matches expected UTF-8 bytes under a tiny simulated cap. Duplicate, missing or reordered chunks, changed destinations, disallowed paths, disk errors and cancellation leave the original intact and no abandoned draft.

## Context compaction track

These milestones cover conversation context separately from the large-file work above. Keep full saved history and test CLI and web together.

- [x] **M5.1** [Monitor context usage](cli.md#context-monitoring) and warn at the configured threshold. Verify known windows, missing counts, configured limits and tool follow-ups without changing model inputs.
- [x] **M5.2** [Compact duplicate read-only observations](cli.md#duplicate-tool-results) in the working prompt. Preserve tool pairs, latest results and full history. Estimate text contributions and savings and consolidate pressure warnings.
- [x] **M5.3a** [Separate history, current request and tool arguments](cli.md#prompt-breakdown) in CLI and web estimates. Keep continuation instructions and partial answers separate from the user request.
- [x] **M5.3b** [Compact large completed write and edit arguments](cli.md#completed-file-writes) and rank argument estimates by tool. Preserve full saved arguments, native replay items and repeat-operation checks.
- [x] **M5.3c** [Preview large local tool observations from completed earlier requests](cli.md#older-tool-observations). Preserve active results, error details and saved history. Report estimated savings.
- [x] **M5.3d** [Extract long older answers](cli.md#earlier-conversation-history) without additional inference. Preserve user messages, recent dialogue, native replay and stored history. Report separate savings in CLI and web.
- [x] **M5.3e** Optionally [summarize older assistant answers](cli.md#model-generated-history-summaries) one at a time. Cache successful notes in SQLite, preserve user requests and original history, and fall back to deterministic excerpts on failure.
- [x] **M5.4** Add [opt-in automatic compaction](cli.md#automatic-context-compaction) with configurable trigger, target and recent-turn retention. Report estimated prompt size before and after and surface unmet targets.
- [x] **M5.5** Add [manual `/compact` and `/compact off`](cli.md#manual-context-compaction) and matching web actions. Report the change and verify the selection and full saved history survive reload.

## Backend rollout

| Backend | First adapter test and boundary |
| --- | --- |
| Strata | Reproduce the reported length stop with and without usage. Distinguish plain text from tool fragments. |
| llama.cpp | Reuse existing context detection, history omission and usage reporting in llama_eng.py. Test the shared allowance across both layers. |
| MLX | Reuse formatted prompt token counts. Separate preflight overflow from generation exhaustion. Exclude unfinished reasoning and tool markup. |
| OpenAI Chat Completions | Test regular and streamed length stops separately, including incomplete tool deltas. Avoid duplicate display. |
| OpenAI Responses | Recover only confirmed token-related incomplete results. Preserve required replay items. Stop safely when replay is ambiguous. |
| AirLLM | Distinguish exhausted generation loop from EOS or iterator completion before parsing tools. Enable continuation only for reliably separated prose. |
| Stub | Script stop sequences, usage and cancellation for deterministic cross-backend tests. |

## Release checks

After each checkbox run the affected unittest module, starting with `python3 -m unittest tests.test_strata`. At each milestone run `python3 -m unittest discover` in the project environment. Record skips and failures separately. Check CLI and web independently, including saved-session reload.

Before enabling recovery by default, run one local backend at a time on the MacBook with its current context setting. Temporarily lower the output cap in a test process to force truncation. Compare a short answer, long answer, interrupted edit and multi-chunk file against recovery disabled. Record calls, elapsed time, peak memory where available and file hashes. Require no extra call on ordinary requests, no parallel generation, no increase in configured limits and no duplicate side effects. Keep an off switch and document unsupported cases in the CLI and web guides.
