"""Portable, read-only host summary. Unknown values are JSON null, sizes in GiB."""
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess


def read(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def gib(value):
    return round(value / 2**30, 2) if value is not None else None


def number(value):
    return int(value) if value.isdecimal() else None


def mac_memory():
    total = number(read("sysctl", "-n", "hw.memsize"))
    stats = read("vm_stat")
    values = [re.search(pattern, stats) for pattern in
              (r"page size of (\d+)", r"Pages free:\s+(\d+)", r"Pages inactive:\s+(\d+)")]
    if not all(values):
        return total, None
    size, free, inactive = (int(item[1]) for item in values)
    return total, size * (free + inactive)


def linux_memory():
    try:
        data = Path("/proc/meminfo").read_text()
    except OSError:
        return None, None
    fields = {key: int(value) * 1024 for key, value in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB", data, re.M)}
    return fields.get("MemTotal"), fields.get("MemAvailable")


def linux_gpu():
    devices = []
    rows = read("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
    for row in rows.splitlines():
        name, _, raw = row.rpartition(",")
        if name.strip():
            mb = number(raw.strip())
            devices.append(dict(model=name.strip(), memory_type="dedicated", vram_gb=gib(mb * 2**20) if mb else None))
    for card in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            if (card / "vendor").read_text().strip() != "0x1002":
                continue
            devices.append(dict(model="AMD GPU", memory_type=None, vram_gb=None))
            devices[-1]["vram_gb"] = gib(number((card / "mem_info_vram_total").read_text().strip()))
        except OSError:
            continue
    return devices or None


def report():
    system = platform.system()
    model = total = available = devices = None
    if system == "Darwin":
        model = read("sysctl", "-n", "machdep.cpu.brand_string") or None
        total, available = mac_memory()
        if model and model.startswith("Apple M"):
            devices = [dict(model=model + " integrated GPU", memory_type="unified", vram_gb=None)]
    elif system == "Linux":
        try:
            model = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")), None)
        except OSError:
            pass
        total, available = linux_memory()
        devices = linux_gpu()
    try:
        free = shutil.disk_usage(Path.cwd().anchor).free
    except OSError:
        free = None
    return {"os": {"system": system, "release": platform.release(), "machine": platform.machine()},
            "cpu": {"model": model, "cores": os.cpu_count()},
            "ram": {"total_gb": gib(total), "available_gb": gib(available)},
            "disk": {"free_gb": gib(free)}, "gpu": devices}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
