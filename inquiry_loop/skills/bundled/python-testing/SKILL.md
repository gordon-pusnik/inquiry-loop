---
name: python-testing
description: Design and run focused Python regression tests.
modes: [code]
---

Inspect the nearest tests and reuse their framework and fixture conventions.
Translate the requested behavior into an observable assertion at a public boundary.
Include a normal case and the smallest boundary or failure case that matters.
Use temporary paths and deterministic substitutes for network calls.

For a regression, confirm the test exposes the original problem when feasible.
Run the focused tests, then the relevant suite. Report failures and skips separately.
