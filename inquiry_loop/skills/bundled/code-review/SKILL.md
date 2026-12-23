---
name: code-review
description: Review a diff for regressions and missing tests.
modes: [code]
---

Start with the requested diff and read the affected callers. Trace each suspected
regression to a concrete input and observable consequence. Check whether existing
tests cover that case. Run relevant checks when available.

Lead with findings in severity order. For each, give a file location, the failing
scenario and a minimal correction. Separate verified problems from questions.
If no findings remain, say which checks ran and what remains untested.

For changes to saved data or versioned interfaces, consult the
[compatibility checklist](references/compatibility.md) with read_skill_file when available.
