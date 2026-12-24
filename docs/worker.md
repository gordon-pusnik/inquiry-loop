# Local Go worker

The optional Go worker observes one existing llama.cpp server or a fixture. It runs
independently of Inquiry Loop's CLI and web app. It does not load models,
start inference processes, or accept prompts.

## Observe a running llama.cpp server

Use Go 1.23 or newer. For an existing single-model server on port 8080, run

```bash
go run ./cmd/worker -llama-port 8080
```

Use the actual server port. If authentication is enabled, export
`INQUIRY_WORKER_LLAMA_KEY` in the worker process environment only. The worker
sends it as a bearer token to that port. It does not discover private keys or
ports from Inquiry Loop sessions, follow redirects or use HTTP proxies.

Readiness checks `/health` for status `ok`. Upstream 503 means loading.
Status also reads the aggregate `llamacpp:requests_processing` gauge from
`/metrics` when ready. Enable server metrics to see a count. Compare with the
engine dashboard for the same server. Requests queued for a slot are excluded.

## Local operator preview

With either source running, use a separate terminal or open `/worker` on the
local web app (normally http://127.0.0.1:8765/worker).

```bash
python3 agent.py --worker-status
curl http://127.0.0.1:8790/status
```

The CLI exits 0 for a responding worker even if the runtime is down, or 1
when worker status is unavailable. The page is disabled in LAN mode. Each
page load or CLI invocation requests a fresh snapshot. Normal chat and the
dashboard make no worker requests. Export `INQUIRY_WORKER_PORT` before starting
the CLI or web app to match a custom worker port. The preview waits up to
three seconds for network I/O.

`GET /status` returns only these fields, including the UTC time the probe
finished. A failed probe replaces the earlier reading. Missing metrics show
as unknown (`null`). Zero means idle. In fixture mode the count comes from
occupied slots. The worker listener is unauthenticated and local to this
machine. Keep it off shared networks.

```json
{"state":"ready","active":0,"observed_at":"2026-12-24T13:43:14Z"}
```

## Try a fixture

Run each terminal from the repository root. In the
first, serve only the directory of valid synthetic snapshots on loopback.

```bash
python3 -m http.server 8791 --bind 127.0.0.1 --directory contracts/worker-status/fixtures/valid
```

In the second, start the worker against the Linux sample.

```bash
go run ./cmd/worker -fixture-url http://127.0.0.1:8791/linux-available.json
```

In the third, check both endpoints.

```bash
curl -i http://127.0.0.1:8790/healthz
curl -i http://127.0.0.1:8790/readyz
```

Both should return HTTP 200. Stop the fixture server with Ctrl+C and repeat
the checks. Health stays at 200 while readiness returns 503. Restart the
fixture server and readiness should recover on the next request. To simulate
a loading model, restart the worker with the URL ending in `loading.json`.
Stop the worker with Ctrl+C or SIGTERM. Shutdown cancels active probes and
allows up to three seconds to drain HTTP connections.

## Configuration and results

| Flag | Default | Purpose |
| --- | --- | --- |
| `-llama-port` | Disabled | Existing single-model llama-server on IPv4 loopback. Choose exactly one source. |
| `-fixture-url` | Disabled | HTTP URL on literal 127.0.0.1 with an explicit port distinct from the worker. No credentials, queries, fragments or redirects. |
| `-port` | 8790 | IPv4 loopback listener. Use 0 for an automatically assigned port printed at startup. |
| `-runtime-id` | primary | Select one runtime by exact ID. |
| `-timeout` | 2s | Positive deadline per runtime probe, including response body transfer. |

- `GET /healthz` returns `{"healthy":true}` while the worker can respond. It makes no runtime request.
- In fixture mode, `GET /readyz` fetches a fresh copy of the [v1 fixture](../contracts/worker-status/README.md)
  and validates the entire document. Only a healthy fixture with the selected
  runtime ready returns 200 and `{"ready":true,"state":"ready"}`. A busy model
  can be ready even with no free slots.
- HTTP 503 returns `ready: false` and a state of `loading`, `unknown`,
  `unavailable` or `timeout`. Missing runtimes, unhealthy or unknown worker
  health, invalid snapshots, bodies over 1 MiB and upstream failures produce
  `unavailable`. The worker never reuses an earlier positive result.

Fixture timestamps are synthetic. This milestone checks the configured
example state on demand without applying a wall-clock expiration policy.

Run `go test -race ./...` with local socket access. Tests serve fixtures on
temporary loopback ports and need no inference hardware.
