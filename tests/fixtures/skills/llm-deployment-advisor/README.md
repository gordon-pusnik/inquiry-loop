# Advisor probe fixture

Copy the folder to your agent's skills directory. Requires Python 3.11+ and the standard library. Review the source before running from the skill directory on the target computer.

    python3 -I -B scripts/hardware_probe.py
    python3 -B -m unittest discover -s tests

The probe reads system metadata and root volume space. On macOS it uses sysctl and vm_stat. Available RAM is an estimate from free and inactive pages. Apple Silicon GPUs share system RAM. On Linux the probe reads procfs and sysfs and optionally calls nvidia-smi. Missing data is null. Memory and disk values use GiB despite the historical _gb keys. No serial numbers or hostnames are requested.

Confirm CPU and total RAM exactly against the host's system report. Compare disk and available memory within 0.1 GiB on an idle system, taking fresh readings if other workloads change memory or disk use. Never use container measurements to size a host deployment. Supply missing data manually. Only share measurements you are comfortable sending to your model.

Run the test command above from the package root. Expect nine tests to pass. The simulated Apple Silicon and Linux reports verify units and missing-tool handling. The Windows fixture verifies the manual fallback only. No fixture proves access to the recipient's hardware.

For a one-sequence estimate run the following from the package root.

    python3 -I scripts/memory.py '{"parameters":8000000000,"weight_bits":4,"layers":32,"kv_heads":8,"head_dim":128,"context":4096,"cache_bits":16,"overhead_bytes":1073741824,"ram_bytes":5368709120,"unified":true}'

Expect a 536870912-byte KV cache and a 5610612736-byte total. The sample exceeds the 5 GiB unified memory budget.
