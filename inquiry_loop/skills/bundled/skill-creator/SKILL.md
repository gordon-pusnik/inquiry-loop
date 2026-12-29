---
name: skill-creator
description: Create or revise a reusable Inquiry Loop skill when the user explicitly asks to package a workflow or improve a skill.
modes: [code]
---

Identify the recurring task, trigger and desired output. For a successful prior
workflow, extract the decisions and verification steps that mattered. Leave out
session details, secrets, temporary paths and workarounds specific to one run.
Ask a focused question if the trigger or required outcome is unclear.

Use draft_skill to propose a complete SKILL.md. Never install a draft yourself.
Choose a short lower-case hyphenated name and a description that distinguishes
the workflow from similar tasks. Include required inputs, steps and a check
for success. Refer to optional resources by relative Markdown links and supply
their contents only when useful. Use paths under references/, assets/ or scripts/.
When updating, read the existing .skills/<name>/SKILL.md first, keep compatible
metadata and preserve useful behavior. Existing companion files carry forward.

Supply a matching request. Include a near miss when useful unless the user asks to omit it. For example, a Python
review skill should match "Review my Python diff for regressions" and skip
"Explain how Python list slicing works". Correct validation failures and retry.
Report the proposed destination, changes and example expectations. Tell the
user to review the preview and apply or discard it. Never claim a draft is saved.
