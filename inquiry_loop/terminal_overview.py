"""Live terminal overview. Only the local monitor keeps rolling samples."""
from inquiry_loop.dashboard import label


def first(*values):
    return next((v for v in values if v is not None), None)


def measurements(item):
    hw = item.get("hardware", {})
    last = item.get("last", {})
    recent = (item.get("requests") or [{}])[0]
    speed = first(hw.get("tok_s"), recent.get("decode_tok_s"), last.get("generation_tps"),
                  last.get("request_tps"), rate(recent))
    return {**hw, "tok_s": speed}


def update_history(items, previous):
    """Use engine history when available, otherwise retain the last 48 polls per model."""
    updated = {}
    for item in items:
        key = identity(item)
        before = previous.get(key, {})
        reported = item.get("history", {})
        values = measurements(item)
        series = {}
        for field in values.keys() | before.keys() | reported.keys():
            samples = reported.get(field, [])
            value = values.get(field)
            if len(samples) > 1:
                series[field] = samples if value is None or samples[-1] == value else samples[1:] + [value]
            else:
                series[field] = before.get(field, [])[-47:] + [value]
        updated[key] = series
    return updated


def identity(item):
    return item["source"], item.get("pid"), item.get("backend"), item.get("model")


def sparkline(samples, width):
    values = samples[-width:]
    valid = [n for n in values if n is not None]
    if not valid:
        return " " * width
    low, high = min(valid), max(valid)
    levels = "▁▂▃▄▅▆▇█"
    return "".join(" " if n is None else levels[round(7 * (n - low) / (high - low)) if high > low else 0]
                   for n in values).rjust(width)


def rate(row):
    if "decode_tok_s" in row:
        return row["decode_tok_s"]
    if row.get("duration_s", 0) > 0 and "output_tokens" in row:
        return row["output_tokens"] / row["duration_s"]
    return None


def tiles(item, history):
    hw = measurements(item)
    device = item.get("hardware_static", {})
    live = item.get("live", {})
    last = item.get("last", {})
    recent = (item.get("requests") or [{}])[0]
    cards = []

    def add(key, title, unit, detail="", scale=1, required=False):
        value = hw.get(key)
        if required or value is not None or any(n is not None for n in history.get(key, [])):
            text = f"{value / scale:,.1f} {unit}" if value is not None else f"— {unit}"
            cards.append((title, text, detail, history.get(key, [])))

    sensors = item.get("backend") in ("strata", "moe") or "gpu_util" in hw
    add("tok_s", "Speed", "tok/s", "current" if "tok_s" in item.get("hardware", {}) else "last call", required=True)
    add("gpu_util", "GPU load", "%", device.get("gpu_name", ""))
    total = hw.get("gpu_mem_total")
    add("gpu_mem_used", "GPU memory", "GiB", f"of {total / 2**30:.1f} GiB" if total else "", 2**30)
    add("gpu_temp", "GPU temp", "°C", required=sensors)
    add("gpu_power", "Power", "W", required=sensors)
    add("gpu_pcie_rx_mb", "PCIe RX", "MB/s")
    add("cpu", "CPU", "%", f"{device['cores']} cores" if device.get("cores") else "")
    add("disk_read_mb", "Disk read", "MB/s",
        f"write {hw['disk_write_mb']:.1f} MB/s" if "disk_write_mb" in hw else "")
    add("process_footprint", "Process", "GiB", scale=2**30)
    add("mlx_active", "MLX memory", "GiB", scale=2**30)
    if len(cards) < 4:
        for name, value, unit in (
            ("Prefill", first(recent.get("prompt_tok_s"), last.get("prompt_tps")), "tok/s"),
            ("First token", first(live.get("ttft_s"), recent.get("ttft_s"), last.get("ttft_seconds")), "s"),
            ("Prompt", first(live.get("prompt_tokens"), recent.get("prompt_tokens"), last.get("prompt_tokens")), "tokens"),
            ("Output", first(live.get("generated"), recent.get("output_tokens"), last.get("completion_tokens")), "tokens"),
        ):
            if value is not None:
                cards.append((name, f"{value:,} {unit}" if unit == "tokens" else f"{value:.2f} {unit}", "", []))
    return cards[:8]


def overview(item, history, width, height, clock, color=False):
    """Return terminal lines with fixed cell widths before ANSI styling."""
    def paint(text, style="accent"):
        if not color:
            return text
        code = {"accent": "38;5;78", "bold": "1", "dim": "2", "warn": "33"}[style]
        return f"\033[{code}m{text}\033[0m"

    def fit(text, size):
        return text[:size].ljust(size)

    def bar(value, maximum, size):
        count = round(size * min(1, max(0, value / maximum)))
        return paint("█" * count) + paint("░" * (size - count), "dim")

    width = max(1, width)
    live = item.get("live", {})
    engine = item.get("engine", {})
    hw = item.get("hardware", {})
    last = item.get("last", {})
    requests = item.get("requests", [])
    state = live.get("phase") or live.get("state") or ("Busy" if item.get("busy") else "Idle")
    if item["source"] == "server" and not (live.get("phase") or live.get("state")):
        state = "Active" if live.get("active") else "Idle" if "active" in live else "Unknown"
    if item.get("unavailable"):
        state = "Metrics unavailable"
    elif item.get("loaded") is False and not live:
        state = "Unloaded"
    backend = item.get("backend", "Inquiry Loop").upper()
    source = f"{item['source'].upper()} {item.get('pid', '')}".rstrip()
    mode = item.get("mode", "")
    name = label(item.get("model"))
    title = f"{backend}   {source}   {mode}   {name}"
    lines = [paint(title[:width], "bold"), paint("─" * width, "dim")]
    details = [state]
    for key in ("generated", "queued", "active"):
        if key in live and (live[key] or key == "generated"):
            details.append(f"{key} {live[key]:,}")
    if item.get("session"):
        details.append("#" + item["session"])
    lines.append(paint(("Model state   " + "   ·   ".join(details))[:width],
                       "warn" if item.get("unavailable") else "accent"))
    if live.get("prompt_total", 0) > 0 and "prompt_read" in live:
        lines.append(bar(live["prompt_read"], live["prompt_total"], width))

    cards = tiles(item, history)
    cols = min(len(cards), 4 if width >= 76 else 3 if width >= 57 else 2 if width >= 36 else 1)
    cell = (width + 1) // cols - 1
    inner = max(1, cell - 4)
    rows = (len(cards) + cols - 1) // cols
    show_detail = height >= (13 if requests and width < 101 else 10) + rows * 5
    if width >= 17 and height >= 7 + rows * 4:
        for start in range(0, len(cards), cols):
            group = cards[start:start + cols]
            lines.append(" ".join(paint("╭ " + k[:inner] + " " + "─" * (inner - len(k[:inner])) + "╮", "dim")
                                  for k, *_ in group))
            for index in ([1, 2, 3] if show_detail else [1, 3]):
                cells = []
                for card in group:
                    text = sparkline(card[3], inner) if index == 3 else fit(card[index], inner)
                    cells.append(paint("│ ", "dim") + paint(text, ("", "bold", "dim", "accent")[index]) + paint(" │", "dim"))
                lines.append(" ".join(cells))
            lines.append(" ".join(paint("╰" + "─" * (cell - 2) + "╯", "dim") for _ in group))
    else:
        for start in range(0, len(cards), cols):
            lines.append(" ".join(fit(f"{k} {v}", cell) for k, v, *_ in cards[start:start + cols]))

    split = width >= 101 and bool(requests)
    left = min(48, width - 65) if split else width
    meters = []

    def meter(title, value, limit, unit=""):
        if value is None or not limit or limit <= 0:
            return
        caption = f"{title}   {value:,} / {limit:,}{unit}   {value / limit:.0%}"
        if not split and requests and height - len(lines) <= 9:
            size = left - len(caption) - 2
            meters.append(caption[:left] + ("  " + bar(value, limit, size) if size >= 5 else ""))
        else:
            meters.extend([caption[:left], bar(value, limit, left)])

    context = first(engine.get("context"), engine.get("max_context"))
    used = live.get("context_used")
    if used is None and "prompt_tokens" in live:
        used = live["prompt_tokens"] + live.get("generated", 0)
    if used is not None:
        meter("Context", used, context)
    else:
        row = (requests or [last])[0]
        output = first(row.get("output_tokens"), row.get("completion_tokens"))
        if output is not None and "prompt_tokens" in row:
            meter("Last context", row["prompt_tokens"] + output, context)
    meter("Experts", engine.get("expert_slots"), engine.get("experts"))
    if hw.get("ram_total") and "ram_used" in hw:
        meter("RAM", round(hw["ram_used"] / 2**30, 1), round(hw["ram_total"] / 2**30, 1), " GiB")
    if engine.get("max_tokens") and not meters:
        meters.append(f"Output limit   {engine['max_tokens']:,}"[:left])

    table = []
    if requests:
        right = width - left - 3 if split else width
        table.append(paint("Recent requests"[:right]))
        table.append(paint("Time       Status     Prompt  Output   Tok/s  Duration   Reused"[:right], "dim"))
        for row in requests:
            stamp = clock(row["time"]) if "time" in row else "—"
            speed = rate(row)
            speed = f"{speed:.1f}" if speed is not None else "—"
            duration = f"{row['duration_s']:.1f}s" if "duration_s" in row else "—"
            status = label(row.get("finish"))
            if status == "tool_calls":
                status = "tool_call"
            text = (f"{stamp:<10} {status[:9]:9} {row.get('prompt_tokens', '—'):>7} "
                    f"{row.get('output_tokens', '—'):>7} {speed:>7} {duration:>9} {row.get('cached_tokens', '—'):>8}")
            table.append(text[:right])
    if split:
        for index in range(max(len(meters), len(table))):
            line = meters[index] if index < len(meters) else ""
            lines.append((line if "\033" in line else line.ljust(left)) + "   " + (table[index] if index < len(table) else ""))
    else:
        lines.extend(meters + table)
    return lines[:height]
