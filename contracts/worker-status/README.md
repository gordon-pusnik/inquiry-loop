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
