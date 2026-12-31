---
name: llm-deployment-advisor
description: Estimate local model memory requirements from a host report.
---

Read the [memory guide](references/memory.md). Ask for a host report or, with
permission, run [the probe](scripts/hardware_probe.py) from this skill directory.
Confirm the target host with the user. Ask for missing memory figures and model
parameters before estimating. Report assumptions and uncertainty.

Use the [memory calculator](scripts/memory.py) with the model's actual KV head count and effective weight precision. If total RAM is missing or zero, request a manual reading. Never treat a synthetic test or container as a measurement of the user's host.
