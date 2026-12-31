# Tests and benchmarks

Run all commands from the repository root. See the [Getting Started](../README.md#getting-started) for the base dependencies.

## Regression tests

```bash
python3 -m pip install -r requirements-web.txt
python3 -m unittest discover -v
python3 -m unittest tests.test_research tests.test_research_enforcement tests.test_search tests.test_benchmark_search -v
```

To run the live [draft verification](cli.md#verify-a-draft-in-docker) fixtures with a locally built development image, start Docker and run

```bash
INQUIRY_TEST_DEV_IMAGE=inquiry-loop-dev:local python3 -m unittest tests.test_skill_verification tests.test_development -v
```

The fixtures include passing and failing Python, Rust, C++, C and Go programs, an Advisor unittest module and isolation checks. Without the variable, live Docker cases are skipped.

On macOS or Linux, run `python3 -m unittest tests.test_skill_native` for permission and lifecycle tests. The optional `INQUIRY_TEST_NATIVE=1 python3 -m unittest tests.test_skill_native` additionally compiles and executes the five reviewed [language fixtures](../tests/test_skill_verification.py) directly on the host. Review them before opting in. This requires installed toolchains.

Install Node.js to include the browser JavaScript checks in the Python suite. The regression suite uses mocks for provider calls and model generation. Run `python3 -m unittest tests.test_llama -v` for llama.cpp server selection, tool calls, session resume, and research coverage. The project has been exercised with live OpenAI, MLX, llama.cpp, Strata, Tavily, and TypeSafe integrations. AirLLM remains experimental.

### Engine dashboard tests

Run the dashboard regression tests without loading a model. The Python suite runs the [tile rendering test](../tests/web_dashboard.mjs) when Node.js is available. The second command runs that test on its own.

```bash
python3 -m unittest -v -k dashboard tests.test_llama tests.test_web
node tests/web_dashboard.mjs
```

The tests cover API responses, backend switches, live and idle states, partial telemetry, cache reuse, and the bounded llama.cpp request history. The JavaScript test uses a simulated document. To verify the [dashboard](web.md#engine-dashboard) with a running server, follow these steps.

1. Start `python3 -m inquiry_loop.web --llm llama --model-path /path/to/model.gguf` with a local GGUF. Open the chat and **Dashboard** in separate tabs.
2. In Chat, ask for a response long enough to span several three-second refreshes. Look for **Generating** and **Current Output** during generation, then **Idle** and a row in **Recent Requests**. Check that generated token totals increase.
3. Send a follow-up in the same conversation. Check for speed trends after two calls and **Last Prompt Reuse** if the server reports cache counts. A zero reuse count is valid.
4. If Strata is configured, switch with `/model strata` and check that the same dashboard tab displays Strata data. Hardware tiles depend on the server’s sensors.

### Image attachment tests

Run `python3 -m unittest tests.test_attachments tests.test_web -v` to exercise CLI and browser attachment handling. The tests use real image processing and temporary SQLite databases, but simulate clipboard access and model responses. For a live macOS check, copy a screenshot, run `/paste` in CLI Chat with a vision-capable model, check the dimensions with `/attach`, then ask about a visible detail without describing it in the prompt.

### Development runner tests

Run the [development runner unit tests](../tests/test_development.py) on the host **without Docker**:

```bash
python3 -m unittest tests.test_development -v
```

The snapshot test builds a real archive in a temporary workspace and checks that it excludes `.env`, symbolic links, and `target/`. The other tests mock Docker commands or the runner itself. They check container isolation flags, reuse and cleanup (including cancellation), CLI registration of `run_workspace` with `--dev-image`, and how Code mode saves files and returns command output to the model. Passing these tests does not verify the Docker image or daemon.

**Live Docker check:** With Docker running, follow [Run Inquiry Loop tests from the browser](web.md#run-inquiry-loop-tests-from-the-browser) to build the image and launch the web app. In Code mode, ask a tool-capable model to use `run_workspace` to run `python3 -m unittest discover`. Omit `-v` to stay within the runner’s output limit. Expand the tool result and check for exit code `0` and `OK` on stderr. If the summary reports skips, rerun the affected module with `-v` to see why. A timeout or output-limit error means the suite did not finish; run smaller groups before interpreting the results.

## Search and research

```bash
mkdir -p .agent

# Evaluate Tavily results on 20 public queries.
python3 -m benchmarks.benchmark_search --provider tavily > .agent/tavily-search-report.json

# Replay labeled evidence cases without a provider call.
python3 -m benchmarks.benchmark_research

# Replay one public case against Jev using the configured TypeSafe key.
python3 -m benchmarks.benchmark_research --live --case gpt-names
```

Set `TAVILY_API_KEY` for the Tavily run and `TYPESAFE_API_KEY` for the live Jev run. For the Tavily benchmark, mark `useful_top_5` for each query, then run `python3 -m benchmarks.benchmark_search --score .agent/tavily-search-report.json`. The research benchmark measures label agreement, false `supported` judgments, and latency on frozen excerpts. Jev matched all 18 judged cases in the initial pilot, skipped two empty cases, and had a median latency of 195 ms. A proposed 75% cutoff would have triggered extra searches for four of five adequately supported held-out cases. See the [research benchmark runner](../benchmarks/benchmark_research.py) for the replay and live evaluation options.

## Incident runbook benchmarks

These are separate evaluation scripts, not a mode in `agent.py`. The incident workflow explains synthetic incidents from cited evidence; it does not query clusters or run remediation. **Citation verification is off by default** and runs only in the verified arm of the grounding benchmark. It is separate from Jev’s shadow check in web research.

| Evaluation | Result | Artifacts |
| --- | --- | --- |
| **Retrieval** | On 12 answerable held-out cases, BM25 scored **80.56% Recall@5** and hybrid **83.33%**. Both recovered all labeled passages in 7/12; four insufficient cases were reported separately. | [Report](../benchmarks/results/incident_retrieval_report.json) |
| **Cited diagnosis** | The fixed and bounded read-only workflows each scored **10/16 fully correct**. The lookup added observations in three cases without improving that total. Citation support, conclusion correctness, and abstention were graded separately. | [Report](../benchmarks/results/incident_diagnosis_report.json) |
| **Local vs. hosted inference** | On the same 16 cases per condition, warm MLX and OpenAI median times to first text were **5.22 s** and **0.50 s**; median end-to-end times were **9.49 s** and **1.69 s**. Warm fully correct counts were **4/16** and **10/16**. MLX peaked at **2.94 GiB of allocator memory** on the 32 GiB M1 Pro. Estimated OpenAI cost was **$0.00772** for 32 measured requests, excluding priming. | [Report](../benchmarks/results/incident_inference_report.json) |
| **Citation verification pilot** | On 10 fresh cases, unsupported conclusions fell from **7/16 to 6/15** and fully correct runs rose from **3/10 to 4/10**, with no unnecessary abstentions in either arm. Median latency rose from **2.30 s to 5.49 s**. The pilot did not justify enabling verification by default. | [Report](../benchmarks/results/incident_grounding_report.json) |

To regrade the published diagnosis and grounding results without model calls or credentials:

```bash
python3 -m benchmarks.benchmark_diagnosis grade benchmarks/results/incident_diagnosis_report.json benchmarks/results/incident_diagnosis_reviews.json
python3 -m benchmarks.benchmark_grounding grade benchmarks/results/incident_grounding_report.json benchmarks/results/incident_grounding_reviews.json
```

### Replay the benchmarks

| Module | How to replay |
| --- | --- |
| `benchmarks.benchmark_incidents` | [Runner](../benchmarks/benchmark_incidents.py). Requires SQLite FTS5 and [optional dependencies](../benchmarks/requirements.txt); replay is offline after the one-time download. |
| `benchmarks.benchmark_diagnosis` | [Runner](../benchmarks/benchmark_diagnosis.py). |
| `benchmarks.benchmark_inference` | [Runner](../benchmarks/benchmark_inference.py). MLX requires Apple Silicon, Metal access, and the pinned snapshot. |
| `benchmarks.benchmark_grounding` | [Runner](../benchmarks/benchmark_grounding.py). |

Hosted replays require `OPENAI_API_KEY` and incur token charges. New runs need fresh semantic reviews. Keep local replays and traces in `.agent/` so the published artifacts in [`benchmarks/results/`](../benchmarks/results/) stay intact.

### Regrade published inference recordings

The published report embeds both original recordings. Extract them to `.agent/` and apply the published reviews without making any model calls:

```bash
mkdir -p .agent
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path('benchmarks/results/incident_inference_report.json').read_text())
for recording in report['recordings']:
    path = Path('.agent') / ('published-inference-' + recording['backend'] + '.json')
    path.write_text(json.dumps(recording))
PY
python3 -m benchmarks.benchmark_inference grade \
  .agent/published-inference-mlx.json .agent/published-inference-openai.json \
  benchmarks/results/incident_inference_reviews.json
```

## Code tool parity

Run from the repository root with a ready MoE gateway or a configured OpenAI account.

```sh
python3 -m benchmarks.benchmark_code_parity openai
python3 -m benchmarks.benchmark_code_parity qwen4
python3 -m benchmarks.benchmark_code_parity qwen3
python3 -m benchmarks.benchmark_code_parity gemma
python3 -m benchmarks.benchmark_code_parity gemma --thinking
```

Each run gives the shared Code agent eight steps per independent task. It can list, read, search and write files in a fresh temporary workspace. It cannot execute the generated code. The OpenAI option sends synthetic content to the configured model and uses API credits. Selecting a different local model switches the gateway for all clients.

The JSON lines report exact file bytes against the expected edit, terminal status, model attempts, tool errors, repeated name/argument pairs, elapsed seconds and total reported input and output tokens. Alternative correct implementations can miss the exact match. Timing includes model loading on switches. Two small edits are a diagnostic, not a general model ranking.

### First parity check, 2026-12-21

One run per configuration across the attribute and Unicode cases, with the updated M20.9 gateway. Totals include all reported attempts for both tasks. The OpenAI run used the configured GPT-6.3 Astra model. Local models were Qwen3 30B A3B Instruct 2507, Qwen4 35B A3B Instruct E3 and Gemma 4 26B A4B MLX 4-bit.

| Model | Exact edits | Calls | Tool errors | Repeats | Input tokens | Output tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.3 Astra | 2/2 | 6 | 0 | 0 | 6,056 | 193 | 12.00 |
| Qwen3 | 2/2 | 6 | 0 | 0 | 7,217 | 212 | 27.59 |
| Qwen4 | 2/2 | 7 | 0 | 1 | 8,979 | 302 | 32.12 |
| Gemma, thinking off | 1/2 | 10 | 3 | 2 | 16,260 | 520 | 76.67 |
| Gemma, thinking on | 2/2 | 8 | 0 | 0 | 12,630 | 1,038 | 61.93 |

Gemma without thinking reached the tool error limit on the Unicode case. The same case passed with thinking enabled. Both Gemma runs used the corrected template. We did not isolate the effect of removing the extra instructions. The initial Qwen4 startup rejections were excluded and both cases rerun after readiness. Gemma with thinking ran warm. Model switches, cache state and different tokenizers limit direct comparisons.

### Qwen4 effort comparison

Run `python3 -m benchmarks.benchmark_code_parity qwen4 --extended --effort low` and repeat with off, high and xhigh. Use a loaded worker. The reasoning count includes reported tokens across attempts. Failed requests can lack usage.
