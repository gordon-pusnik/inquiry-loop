---
name: skill-creator
description: Create or revise a reusable Inquiry Loop skill when the user explicitly asks to package a workflow or improve a skill.
modes: [code]
---

Identify the recurring task, trigger and desired output. For a successful prior
workflow, extract the decisions and verification steps that mattered. Leave out
session details, secrets, temporary paths and workarounds specific to one run.
Ask a focused question if the trigger or required outcome is unclear.

Omit unchanged companion files. For new or changed companions, call
stage_skill_file with path and content once per file before drafting. Staging
lasts only for this run. Then call draft_skill with concise complete SKILL.md
and examples, omitting staged files. For small inline files use objects with
path and content in files. Never install a draft yourself.
Choose a short lower-case hyphenated name and a description that distinguishes
the workflow from similar tasks. Include required inputs, steps and a check
for success. Refer to optional resources by relative Markdown links and supply
their contents only when useful. Use references/, assets/ or scripts/ for runtime resources.
For portable packages include tests/ and README.md with requirements, installation,
usage, exact test commands and expected results. For executable skills generate
portable, deterministic tests with known inputs, expected outputs and failure cases.
Use tests/test_*.py with standard-library unittest for Python. Test malformed
output and unavailable dependencies. Keep fixtures independent of the author's host. Resolve paths from the skill folder. Avoid private data,
absolute paths and runtime-specific commands. Include CHANGELOG.md and dependency
manifests when relevant. Only include LICENSE with terms supplied by the author.
Do not claim that generated tests passed without execution evidence.
When updating, read the existing .skills/<name>/SKILL.md first, keep compatible
metadata and preserve useful behavior. Existing companion files carry forward.

Supply a matching request. Include a near miss when useful unless the user asks to omit it. For example, a Python
review skill should match "Review my Python diff for regressions" and skip
"Explain how Python list slicing works". Correct validation failures and retry.
Report the proposed destination, changes and example expectations. Tell the
user to review the preview and apply or discard it. Never claim a draft is saved.
