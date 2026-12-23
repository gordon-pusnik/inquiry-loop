# Worker status v1

[The JSON Schema](v1.schema.json) describes one point-in-time observation of a worker
and its inference runtimes. It contains no prompts, credentials, file paths, tool
results or raw error messages. Use public model identifiers and opaque worker IDs.

## Compatibility

Read the required string `version` first. Reject missing or unsupported versions
without interpreting their fields or updating available capacity. Validate v1
with JSON Schema draft 2020-12 and date-time format checking enabled. Reject
unknown object properties. Publish a separate schema and version for any change
to the accepted shape, units or meaning. Keep v1 available for existing readers.
Backend names and capabilities are open identifiers. Ignore unrecognized
capabilities and never infer support from an unknown backend.

## Identity and availability

- Assign each installation a stable unique `worker_id`. Preserve it across
  restarts. Each configured runtime has a stable `runtime_id` within its worker.
  Use the pair as the capacity key even when two hosts serve the same model.
- Use UTC timestamps ending in `Z`. The observation time is when status was
  sampled. A reader must ignore out-of-order observations and expire stale
  capacity according to its polling policy.
- Worker health is independent of model readiness. A healthy worker may have
  an empty runtime list or a loading runtime. Use `null` for unknown health.
- Common backends include `llama.cpp`, `mlx`, `moe` and `strata`. Capabilities
  such as `chat`, `tools`, `vision` and `streaming` describe verified support
  for the current runtime and model. An empty list advertises no capabilities.
- Use `model: null` when no model is identified. A ready runtime must identify
  its model. A null revision cannot satisfy a request for a specific revision.
- Slots count simultaneous generations. For a fresh, healthy worker with a
  ready runtime and known counts, free slots equal total minus occupied.
  A busy runtime can still be ready. Unknown counts, health or readiness
  provide no schedulable capacity. Missing or null metrics mean unavailable.
  Zero is a measurement. CPU and GPU percentages are normalized to 0–100.

## Checks beyond JSON Schema

Python and Go readers must reject duplicate runtime IDs in a snapshot and
reject occupied counts above total when both are known. These comparisons
require application validation. Validate the whole snapshot before publishing it.

## Shared fixtures

Each JSON file under [fixtures](fixtures/) is one synthetic snapshot. Discover
files by directory in both Python and Go. The filename describes the case and
the parent directory specifies the expected outcome.

| Directory | Draft 2020-12 with date-time checks | Full reader |
| --- | --- | --- |
| `valid` | Accept | Accept |
| `invalid-schema` | Reject | Reject |
| `invalid-semantic` | Accept | Reject |

Check versions before decoding v1 fields. The invalid date requires format
checking. The offset timestamp is a valid date-time but lacks the required
literal `Z`. The two semantic cases isolate duplicate runtime IDs and occupied
slots above total.

Treat each case independently except for the paired `macos-busy` and
`linux-available` samples. At their observation time both advertise the same
model revision and runtime ID. The Mac has no free slots and Linux has one,
for a combined capacity of one. Linux omits the entire metrics object.

The `unknown` sample distinguishes measured zero from null and omitted metrics.
The `partial-knowledge` sample has a ready model with an unknown revision and
occupancy. Its extra capability is an open identifier. Neither sample offers
schedulable capacity. Loading and empty workers are also valid. Use the
observation time as the test clock when checking capacity so fixtures do not
expire as wall time advances.

## Python reader

Install the base dependencies with `python3 -m pip install -r requirements.txt`.
From the repository root, run `python3 -m unittest tests.test_worker_status tests.test_worker_status_fixtures`.

```python
from pathlib import Path
from inquiry_loop.worker_status import parse_worker_status

payload = Path("contracts/worker-status/fixtures/valid/linux-available.json").read_bytes()
snapshot = parse_worker_status(payload)
```

Use `parse_worker_status` for JSON bytes or text. It rejects duplicate JSON
fields. For a previously decoded JSON value, `validate_worker_status(snapshot)`
returns `None` on success. Both functions raise `WorkerStatusError` for invalid
snapshots. The reader checks a whole snapshot without publishing capacity.
Ordering and expiration require a polling policy and are outside this reader.

## Go reader

Use Go 1.23 or newer from the repository root. Run `go mod download` to
populate the module cache, then `go test -race ./...` and `go vet ./...`.
The package embeds the v1 schema at build time. Validation uses no network
access and requires no running inference engine.

```go
import workerstatus "github.com/gordon-pusnik/inquiry-loop/contracts/worker-status"

// Inside a function returning an error:
snapshot, err := workerstatus.Parse(payload)
if err != nil {
    return err
}
```

Pass one UTF-8 JSON document as a byte slice. On success, `snapshot` is a
`map[string]any` with numbers retained as `json.Number`. Check for missing
keys and nulls before using metrics or slot counts. On failure, the reader
returns a nil snapshot and an error that omits input values. Each call
validates one observation independently, leaving freshness and ordering to
the polling policy.

## Python and Go interoperability

Send one UTF-8 JSON document without a byte order mark. Both readers reject
duplicate object keys, invalid encodings and trailing documents.

With the Python requirements and Go module dependencies installed, run the
following from the repository root.

```bash
python3 -m tests.worker_status_interop -v
```

The suite builds a temporary [Go test helper](testdata/roundtrip.go) with
module downloads disabled. It sends each original fixture to both readers and
checks each decision against the fixture directory. For valid cases, it also
passes Go output to Python and Python output through Go and back to Python.
It compares JSON data independently of key order and whitespace. Additional
cases cover wire errors and an integer above the exact range of float64.

Run this suite explicitly alongside the language-specific tests. Ordinary
Python test discovery does not require a Go toolchain.
