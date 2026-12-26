"""Read-only, on-demand snapshots over per-user Unix sockets. No inference or session database."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket as sockets
from socket import socket
import stat
import sys
from threading import Event, Thread
import time

from inquiry_loop import paths
from inquiry_loop.dashboard import label, snapshot
from inquiry_loop.terminal_overview import identity, overview, update_history

AF_UNIX = getattr(sockets, "AF_UNIX", None)


def directory():
    if paths.WINDOWS:
        raise OSError("Local socket monitoring is unavailable on Windows.")
    # Short enough for macOS sockaddr_un even with long login names.
    path = Path("/tmp") / f"inquiry-loop-{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private monitor directory.")
    return path


@contextmanager
def publish(source, collect):
    """Serve one snapshot per connection. No polling or model access without a reader."""
    if paths.WINDOWS:
        yield
        return
    stop = Event()
    listener = None
    bound = None

    def serve():
        while not stop.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with client:
                if stop.is_set():
                    return
                try:
                    data = collect()
                    payload = json.dumps(data, allow_nan=False).encode()
                except Exception:
                    payload = b'{"unavailable":true}'
                try:
                    client.settimeout(1)
                    client.sendall(payload)
                except OSError:
                    pass

    try:
        try:
            path = directory() / f"{os.getpid()}-{source}-{secrets.token_hex(4)}.sock"
            listener = socket(AF_UNIX)
            listener.bind(str(path))
            bound = path
            listener.listen(4)
            listener.settimeout(1)
            Thread(target=serve, daemon=True, name="dashboard").start()
        except (OSError, RuntimeError):
            # Restricted environments must still be able to run the assistant.
            pass
        yield
    finally:
        stop.set()
        if listener is not None:
            listener.close()
        if bound:
            try:
                bound.unlink(missing_ok=True)
            except OSError:
                pass


def read_instance(path):
    pid, source, _ = path.stem.split("-", 2)
    try:
        with socket(AF_UNIX) as client:
            client.settimeout(6)
            client.connect(str(path))
            with client.makefile("rb") as stream:
                data = json.loads(stream.read(65536))
        if not isinstance(data, dict):
            raise ValueError
    except (FileNotFoundError, ConnectionRefusedError):
        return None  # A process exited between polls or left a stale socket.
    except (OSError, ValueError):
        data = {"unavailable": True}
    return {**data, "pid": int(pid), "source": source}


def discover(pid=None):
    paths = sorted(path for path in directory().glob("*.sock")
                   if re.fullmatch(r"[0-9]{1,10}-(cli|web)-[a-f0-9]{8}\.sock", path.name)
                   and (pid is None or path.name.startswith(f"{pid}-")))
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=8) as readers:
        return [item for item in readers.map(read_instance, paths) if item]


def number(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else f"{value:,}"


def clock_time(value):
    try:
        return time.strftime("%H:%M:%S", time.localtime(value))
    except (OSError, OverflowError, ValueError):
        return "-"


def metric(key, value):
    title = key.replace("_", " ")
    if key in ("state", "phase"):
        return label(value)
    if key in ("gpu_name", "cpu_name", "version"):
        return f"{title} {label(value)}"
    if key in ("gpu_mem_used", "gpu_mem_total", "ram_used", "ram_total", "mlx_peak", "mlx_active",
               "peak_memory_bytes", "bytes", "process_footprint"):
        return f"{title.removesuffix(' bytes')} {number(value / 1048576)} MiB"
    if key.endswith(("_tok_s", "_tps")) or key in ("tok_s", "tok_s_mean"):
        name = {"tok_s": "speed", "tok_s_mean": "avg"}.get(key, key.split("_")[0])
        return f"{name} {number(value)} tok/s"
    if key in ("gpu_util", "cpu"):
        return f"{title} {number(value)}%"
    if key == "since":
        return f"since {clock_time(value)}"
    if key.endswith(("_seconds", "_s")):
        return f"{key.rsplit('_', 1)[0]} {number(value)}s"
    if key == "peak_memory":
        return f"peak {number(value)} GB"
    if key in ("gpu_temp", "gpu_power"):
        return f"{title} {number(value)}{'°C' if key == 'gpu_temp' else 'W'}"
    return f"{title} {number(value)}"


def context_bar(item, width):
    engine = item.get("engine", {})
    capacity = engine.get("context") or engine.get("max_context")
    if not capacity or capacity <= 0:
        return ""
    live = item.get("live", {})
    used = live.get("context_used")
    title = "Context"
    if used is None and "prompt_tokens" in live:
        used = live["prompt_tokens"] + live.get("generated", 0)
    if used is None:
        last = (item.get("requests") or [item.get("last", {})])[0]
        output = last.get("output_tokens", last.get("completion_tokens"))
        if "prompt_tokens" not in last or output is None:
            return ""
        used = last["prompt_tokens"] + output
        title = "Last ctx"
    ratio = used / capacity
    detail = f"{number(used)} / {number(capacity)} tokens  {ratio:.0%}"
    length = max(0, min(25, width - len(detail) - 16))
    count = round(length * max(0, min(1, ratio)))
    bar = "[" + "#" * count + "-" * (length - count) + "]  " if length else ""
    return f"  {title:<10}{bar}{detail}"


def panel(item, width):
    head = f"{item['source'].upper()} {item.get('pid', '')}  {item.get('backend', '')}  {item.get('mode', '')}"
    if item.get("session"):
        head += "  #" + item["session"]
    if "busy" in item:
        head += "  " + ("BUSY" if item["busy"] else "idle")
    name = item.get("model", "")
    if item.get("loaded") is False:
        name = f"{name} (unloaded)".strip()
    lines = [head + "  " + name] if len(head) + len(name) + 2 <= width else [head, "  " + name]
    if item.get("unavailable"):
        lines.append("  Engine metrics unavailable")
    if bar := context_bar(item, width):
        lines.append(bar)
    for section, title in (("live", "Server"), ("engine", "Engine"), ("last", "Last call"),
                           ("hardware", "Hardware"), ("hardware_static", "Device"),
                           ("conversation_cache", "Cache"), ("totals", "Totals")):
        values = item.get(section)
        if not values:
            continue
        line = f"  {title:<10}"
        for key, value in values.items():
            field = metric(key, value)
            if len(line) > 12 and len(line) + 3 + len(field) > width:
                lines.append(line)
                line = " " * 12
            line += ("   " if len(line) > 12 else "") + field
        lines.append(line)
    rows = item.get("requests", [])
    if rows:
        lines.append("  Recent       Prompt   Output    Tok/s   Duration    Reused    Prefill   Status")
        for row in rows:
            def cell(key, suffix=""):
                return number(row[key]) + suffix if key in row else "-"
            stamp = clock_time(row["time"]) if "time" in row else "       -"
            rate = row.get("decode_tok_s")
            if rate is None and row.get("duration_s") and "output_tokens" in row:
                rate = row["output_tokens"] / row["duration_s"]
            lines.append(f"  {stamp} {cell('prompt_tokens'):>9} {cell('output_tokens'):>8} "
                         f"{number(rate) if rate is not None else '-':>8} {cell('duration_s', 's'):>9} "
                         f"{cell('cached_tokens'):>9} {cell('prompt_ms', 'ms'):>10}   {row.get('finish', '')}")
    return ["".join(c for c in line if c.isprintable())[:width] for line in lines]


@contextmanager
def keyboard():
    """Keep Ctrl+C enabled and restore the user's terminal settings on exit."""
    if not sys.stdin.isatty():
        yield None
        return
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)

    def read():
        return os.read(fd, 1) if select.select([fd], [], [], 3)[0] else None

    try:
        tty.setcbreak(fd)
        yield read
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def collect(args):
    if not args.engine:
        return discover(args.pid)
    item = snapshot(args.engine, None, "", False, base_url=args.base_url)
    # A shared engine has no local session, client model or process status.
    for field in ("loaded", "mode", "busy", "session"):
        del item[field]
    return [dict(item, source="server")]


def watch_instances(poll, read):
    history = {}
    items = []
    selected = None
    paused = False
    refresh = True
    color = "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
    while True:
        if refresh:
            items = poll()
            history = update_history(items, history)
            stamp = time.strftime("%H:%M:%S")
        width, height = shutil.get_terminal_size()
        width = max(1, width - 1)
        keys = [identity(item)[:2] for item in items]
        index = keys.index(selected) if selected in keys else 0
        if items:
            selected = keys[index]
            item = items[index]
            lines = overview(item, history[identity(item)], width, max(1, height - 3), clock_time, color)
        else:
            lines = ["Waiting for local CLI or web instances. Try --engine moe or --engine strata."[:width]]
        status = "PAUSED" if paused else "LIVE"
        switch = f"{index + 1}/{len(items)}   Tab next   " if len(items) > 1 else ""
        footer = f"[{status}]  {stamp}   {switch}Space {'resume' if paused else 'pause'}   r refresh   q quit"
        lines.extend([""] * max(0, height - 3 - len(lines)))
        lines.extend(["─" * width, footer[:width]])
        # Redraw in one write, clearing only the remainder of each line.
        print("\033[H" + "\033[K\n".join(lines) + "\033[K", end="", flush=True)
        key = read() if read else time.sleep(3)
        if key in (b"q", b"Q", b""):
            return
        if key == b" ":
            paused = not paused
        if keys and key in (b"\t", b"n", b"p"):
            selected = keys[(index + (-1 if key == b"p" else 1)) % len(keys)]
        refresh = key == b"r" or (not paused and key in (None, b" "))


def main(argv):
    parser = argparse.ArgumentParser(prog="agent.py --dashboard", description="Watch local Inquiry Loop instances or a shared inference server.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--engine", choices=("moe", "strata"), help="Read server metrics directly")
    parser.add_argument("--base-url", help="Override the selected engine URL (requires --engine)")
    target.add_argument("--pid", type=int, help="Only monitor this process")
    parser.add_argument("--once", action="store_true", help="Print one snapshot")
    parser.add_argument("--json", action="store_true", help="Print one JSON snapshot")
    args = parser.parse_args(argv)
    if args.base_url is not None and not args.engine:
        parser.error("--base-url requires --engine")
    watch = sys.stdout.isatty() and not (args.once or args.json)
    try:
        if watch:
            print("\033[?1049h\033[?25l", end="", flush=True)
            with keyboard() as read:
                watch_instances(lambda: collect(args), read)
        else:
            items = collect(args)
            if args.json:
                print(json.dumps(items))
                return 0
            width = shutil.get_terminal_size().columns - 1
            scope = "Shared engine" if args.engine else f"{len(items)} local instance(s)"
            print(f"Inquiry Loop  |  {time.strftime('%H:%M:%S')}  |  {scope}")
            print("-" * width)
            for item in items:
                print(*panel(item, width), "", sep="\n")
            if not items:
                print("Waiting for local CLI or web instances. Try --engine moe or --engine strata.")
        return 0
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        parser.error(str(exc))
    finally:
        if watch:
            print("\033[?25h\033[?1049l", end="", flush=True)
