"""Engine metrics shared by the web dashboard and local terminal monitor."""
import math
import os
from pathlib import PureWindowsPath


def engine_metrics(backend, model, base_url=None):
    if backend == "llama" and hasattr(model, "dashboard_snapshot"):
        return model.dashboard_snapshot()
    if backend == "moe":
        from inquiry_loop.backends.moe_eng import dashboard_metrics
    elif backend == "strata":
        from inquiry_loop.backends.strata_eng import dashboard_metrics
    else:
        return None
    return dashboard_metrics(getattr(model, "base_url", None) or base_url)


# Never forward arbitrary server payloads, including request bodies, paths or exception details.
_FIELDS = {
    "engine": "context max_context max_tokens reasoning_budget experts expert_slots expert_cache_mib load_s",
    "live": "active queued generated processed cached_tokens context_used prompt_tokens prompt_read prompt_total ttft_s",
    "hardware": ("tok_s tok_s_mean gpu_util gpu_mem_used gpu_mem_total cpu disk_read_mb disk_write_mb "
                 "ram_used ram_total gpu_temp gpu_power gpu_pcie_rx_mb process_footprint mlx_active mlx_peak"),
    "hardware_static": "cores gpu_vram_total_mib",
    "totals": ("requests prompt_tokens output_tokens peak_context drafted accepted prompt_tok_s decode_tok_s "
               "errors cancelled rejected tool_calls since"),
    "conversation_cache": "parked slots bytes budget_mib evictions hits misses reused_tokens",
}
_REQUEST = "time prompt_tokens output_tokens cached_tokens prompt_ms decode_ms prompt_tok_s decode_tok_s duration_s ttft_s"
_STATS = ("prompt_tokens generation_tokens completion_tokens reasoning_tokens generation_seconds generation_tps "
          "prompt_tps ttft_seconds peak_memory_bytes peak_memory")


def valid_number(value):
    return type(value) in (int, float) and abs(value) < 1e30 and math.isfinite(value)


def numbers(data, fields):
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in fields.split() if valid_number(data.get(k))}


def label(value):
    if isinstance(value, (str, os.PathLike)):
        return "".join(c for c in str(value) if c.isprintable())[:96]
    return ""


def snapshot(backend, model, mode, busy, sid=None, base_url=None):
    result = {"backend": backend or "none", "mode": mode, "busy": bool(busy),
              "session": label(sid)[:8], "loaded": model is not None}
    data = {}
    try:
        data = engine_metrics(backend, model, base_url) or {}
    except Exception:
        # A server can go offline or be unloaded mid-poll. Retain local metrics.
        result["unavailable"] = True
    for section, fields in _FIELDS.items():
        values = numbers(data.get(section), fields)
        if values:
            result[section] = values
    # The browser can read sensor history even when the current hardware sample is sparse.
    history = data.get("history")
    if isinstance(history, dict):
        for key in _FIELDS["hardware"].split():
            series = history.get(key)
            if isinstance(series, list) and series:
                samples = [n if valid_number(n) else None for n in series[-48:]]
                result.setdefault("history", {})[key] = samples
                if key in ("gpu_temp", "gpu_power", "gpu_pcie_rx_mb") and samples[-1] is not None:
                    result.setdefault("hardware", {}).setdefault(key, samples[-1])
    engine = data.get("engine") if isinstance(data.get("engine"), dict) else {}
    name = next((v for v in (getattr(model, "model_id", None), getattr(model, "model", None),
                             getattr(model, "model_path", None), engine.get("model"))
                 if isinstance(v, (str, os.PathLike)) and v), "")
    # A different session can switch the shared MoE worker between polls.
    active = label(engine.get("model")).strip() if backend == "moe" else ""
    if active:
        if active != name:
            # Local limits and last-request stats describe the selected model.
            model = None
        name = active
    model_path = PureWindowsPath(name)
    result["model"] = label(model_path.name if model_path.root else name)
    for attr, key in (("max_context_tokens", "context"), ("max_tokens", "max_tokens"),
                      ("max_new_tokens", "max_tokens"), ("reasoning_budget", "reasoning_budget")):
        value = getattr(model, attr, None)
        if type(value) is int:
            result.setdefault("engine", {}).setdefault(key, value)
    for section, keys in (("live", ("state", "phase")), ("hardware_static", ("gpu_name", "cpu_name")),
                          ("engine", ("version",))):
        fields = data.get(section)
        if isinstance(fields, dict):
            for key in keys:
                if text := label(fields.get(key)):
                    result.setdefault(section, {})[key] = text
    requests = data.get("requests")
    if isinstance(requests, list):
        result["requests"] = []
        for row in requests[:12]:
            if isinstance(row, dict):
                entry = numbers(row, _REQUEST)
                if finish := label(row.get("finish")):
                    entry["finish"] = finish
                result["requests"].append(entry)
    last = getattr(model, "last_stats", None)
    stats = numbers(last, _STATS)
    if stats:
        output = stats.pop("generation_tokens", stats.get("completion_tokens"))
        if output is not None:
            stats["completion_tokens"] = output
            seconds = stats.get("generation_seconds")
            if seconds and seconds > 0 and "generation_tps" not in stats:
                kind = "request" if last.get("speed_kind") == "request" else "generation"
                stats[kind + "_tps"] = output / seconds
        result["last"] = stats
    return result
