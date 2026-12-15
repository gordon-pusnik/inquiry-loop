"""Numeric dashboard snapshots for the private, single-slot llama.cpp server."""

import math


def number(value):
    if type(value) in (int, float) and 0 <= value < math.inf:
        return value
    return None


def completion_metrics(usage, timings):
    """Keep only counters and timings, never the completion or prompt."""
    details = usage.get("prompt_tokens_details")
    cached = number(timings.get("cache_n"))
    if cached is None and isinstance(details, dict):
        cached = number(details.get("cached_tokens"))
    processed = number(timings.get("prompt_n"))
    prompt = number(usage.get("prompt_tokens"))
    if processed is not None and cached is not None:
        prompt = processed + cached
    output = number(timings.get("predicted_n")) or number(usage.get("completion_tokens"))
    row = {"prompt_tokens": prompt, "output_tokens": output, "cached_tokens": cached}
    for key, prefix, count in (("prompt", "prompt", processed), ("decode", "predicted", output)):
        ms = number(timings.get(prefix + "_ms"))
        rate = number(timings.get(prefix + "_per_second"))
        if rate is None and count and ms:
            rate = number(1000 * count / ms)
        row[key + "_ms"] = ms
        row[key + "_tok_s"] = rate
    return row


def _metrics(text):
    values = {}
    for line in text.splitlines():
        if not line.startswith("llamacpp:"):
            continue
        parts = line.split()
        if len(parts) < 2 or "{" in parts[0]:
            continue
        try:
            value = number(float(parts[1]))
        except ValueError:
            continue
        if value is not None:
            values[parts[0].removeprefix("llamacpp:")] = value
    return values


def _activity(slots, metrics):
    live = {}
    for key, name in (("active", "requests_processing"), ("queued", "requests_deferred")):
        if name in metrics:
            live[key] = int(metrics[name])
    slot = slots[0] if isinstance(slots, list) and slots and isinstance(slots[0], dict) else {}
    busy = slot.get("is_processing")
    if type(busy) is bool:
        live["active"] = int(busy)
    if "active" in live:
        live["state"] = "busy" if live["active"] else "idle"
    if busy is True:
        token = slot.get("next_token")
        if isinstance(token, list) and token:
            token = token[0]
        if isinstance(token, dict):
            decoded = number(token.get("n_decoded"))
            if decoded is not None:
                live["generated"] = decoded
                live["phase"] = "Generating" if decoded else "Processing prompt"
        for field, name in (("context_used", "n_prompt_tokens"), ("cached_tokens", "n_prompt_tokens_cache"),
                            ("processed", "n_prompt_tokens_processed")):
            value = number(slot.get(name))
            if value is not None:
                live[field] = value
    return live


def server_snapshot(client):
    """Poll optional endpoints independently. A model switch can close the client mid-poll."""
    import httpx

    slots, metrics = [], {}
    for path in ("/slots", "/metrics"):
        try:
            response = client.get(path, timeout=1)
            if not response.is_success:
                continue
            if path == "/slots":
                slots = response.json()
            else:
                metrics = _metrics(response.text)
        except (httpx.RequestError, ValueError, RuntimeError):
            continue

    totals = {}
    for key, name in (("prompt_tokens", "prompt_tokens_total"), ("output_tokens", "tokens_predicted_total"),
                      ("peak_context", "n_tokens_max"), ("drafted", "spec_decode_num_draft_tokens_total"),
                      ("accepted", "spec_decode_num_accepted_tokens_total")):
        if name in metrics:
            totals[key] = int(metrics[name])
    for key, prefix in (("prompt", "prompt"), ("decode", "predicted")):
        seconds = metrics.get("prompt_seconds_total" if key == "prompt" else "tokens_predicted_seconds_total")
        count = totals.get("prompt_tokens" if key == "prompt" else "output_tokens")
        rate = number(count / seconds) if count and seconds else metrics.get(prefix + "_tokens_seconds")
        if rate:
            totals[key + "_tok_s"] = rate
    return {"live": _activity(slots, metrics), "totals": totals}
