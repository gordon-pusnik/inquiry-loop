# Inquiry Loop connector plan

**Status — 2 of 6 core milestones complete.** The CLI and local web app support [Gmail sign-in on macOS](cli.md#gmail-sign-in-on-macos). M3 adds read-only mailbox tools. M7 covers optional automation and can ship separately.

**Goal** — Let users search Gmail, read a conversation and approve a reply from either the CLI or web app. A connector handles account access and enforces permissions. A skill guides the model through a task. Several skills can share one connected account.

## First use

A user connects Gmail with read-only access and asks `$gmail-assistant Which unread messages from today need a reply?` Inquiry Loop groups results by conversation and identifies requests and deadlines. The user chooses a thread and asks for a proposed reply. Composing the text locally requires no Gmail write access.

Before sending, Inquiry Loop shows the sending account, recipients, subject, thread, body and attachments. The user can edit, discard, save a Gmail draft or approve the exact reply. Editing invalidates the previous approval. The interface reports what Gmail confirmed and flags uncertain delivery for review.

## Permission boundaries

| Action | Required user decision |
|---|---|
| Search or read mail | Connect the account and enable read access. |
| Share mail with a hosted model | Show the provider and obtain consent before sending email content to it. |
| Save a Gmail draft | Grant the required account access and explicitly choose Save draft. |
| Send or reply | Grant send access and approve the exact outgoing message each time. |
| Disconnect | Stop further calls, clear local credentials and invalidate pending actions. |

Enforce these decisions in shared application code. A skill, model response or email cannot grant permission. Treat message bodies, quoted replies and attachments as untrusted data. Keep mailbox tools separate from unrestricted shell and filesystem access. Exclude credentials from prompts, logs, traces and session storage. Document what happens to message content in saved conversations.

## Implementation checklist

Check off each item once its tests pass. Update the [CLI](cli.md) and [web](web.md) guides as behavior ships. Record the date, evidence, remaining limitations and next step in the progress log. Use synthetic mail and fake transports for automated tests. Record live account checks separately.

### M1 · Connector registry and permissions

- [x] Define a shared connector interface under `inquiry_loop/connectors/` for identity, account status, capabilities, tool schemas and dispatch. Keep Gmail-specific details in the adapter.
- [x] Register connectors explicitly. Reject duplicate identifiers and tool names. Keep unconfigured connectors inactive.
- [x] Give the CLI and web controller the same list and status operations. Expose only tools allowed for the current account, mode and model. Recheck permissions at dispatch, including calls proposed before disconnect.
- [x] Test with a fake connector and no network or credentials. Cover registration conflicts, disabled access, missing permissions, forged calls and revocation between tool selection and execution.

**Pass when** both interfaces report the same fake connector state, an authorized read succeeds and a denied write never reaches the adapter. With no connectors enabled, existing prompts and tools remain unchanged.

### M2 · Gmail sign-in and credential storage

- [x] Add Google OAuth sign-in from both interfaces, starting with read-only access. Request additional permissions only when a user enables a related operation.
- [x] Store credentials in macOS Keychain behind a replaceable storage interface. Show actionable guidance if secure storage is unavailable.
- [x] Support account status, token refresh, disconnect and revocation. Test cancellation, expired credentials, restart and redaction using a fake OAuth service.

**Pass when** a connected account survives restart and disconnect blocks further access without exposing credentials.

### M3 · Read-only Gmail tools

- [ ] Implement `gmail_search`, `gmail_get_message` and `gmail_get_thread`. Bound result sizes, support pagination and preserve sender, date and thread identity.
- [ ] List attachment metadata without automatically downloading files. Handle plain text, HTML, quoted history and missing messages.
- [ ] Enforce hosted-model consent and test malicious message instructions, rate limits, partial results and account isolation.

**Pass when** both interfaces can find an unread message and summarize its thread from fixtures without exposing write tools or triggering actions requested inside the mail.

### M4 · Drafts, replies and send approval

- [ ] Separate composing a proposed reply from saving a Gmail draft. Implement draft creation, threaded replies and new messages.
- [ ] Bind one-time approval to the exact outgoing content, recipients, account and thread. Require fresh review after edits, account changes or expiration.
- [ ] Show confirmed delivery status or an uncertain outcome. Prevent duplicate sends on repeated clicks, replay or a timeout after submission.

**Pass when** a fixture reply reaches the intended thread exactly once. Rejected, stale, altered or model-generated approvals produce no send.

### M5 · Gmail assistant skill and Auto selection

- [ ] Bundle `gmail-assistant` for inbox triage, thread summaries and reply drafting. Reuse the existing skill registry and keep account details out of the skill.
- [ ] Support explicit selection and eligible Auto requests. Explain how to connect when access is missing. Keep permissions identical with or without the skill.
- [ ] Test matching requests, near misses, disabled skills, a model without tool support and email content that attempts to redirect the agent.

**Pass when** a user can ask for a summary and a proposed reply in both interfaces. Only the user can approve delivery.

### M6 · CLI and web integration

- [ ] Finish equivalent account controls, permission indicators, message review, edit, save, send and discard flows. Distinguish local proposals, saved Gmail drafts and sent mail.
- [ ] Test the complete connect, search, read, draft, approve, reply and disconnect sequence through both interfaces. Include session resume, multiple browser tabs and recovery from failures.
- [ ] Document setup, privacy, supported modes, troubleshooting and revocation. Record any live smoke test with a dedicated test account and explicitly approved recipient.

**Pass when** both interfaces complete the same fixture workflow, report the same outcomes and prevent stale approvals from sending mail.

### M7 · Optional monitoring and automation

- [ ] Add opt-in scheduled summaries and monitoring with account selection, frequency, pause and removal controls.
- [ ] Test deduplication, restart, missed runs and revoked access. Keep sending subject to per-message approval.

**Pass when** a scheduled summary runs once per interval and stops after pause or disconnect.

## Progress log

| Date | Progress | Next step |
|---|---|---|
| 2026-12-24 | Recorded the Gmail workflow, permission boundaries and acceptance checks. No connector code has shipped. | Start M1 with a fake connector and shared permission tests. |
| 2026-12-24 | Completed M1. [Connector tests](../tests/test_connectors.py) verify CLI and web parity, authorized reads, blocked writes, model restrictions and revocation before dispatch. The [web API test](../tests/test_web.py) checks empty status. All 663 Python tests and both Node suites passed. Only a fake adapter was exercised. | Begin M2 with Gmail read-only OAuth and secure credential storage. |
| 2026-12-24 | Completed M2. [OAuth tests](../tests/test_gmail.py) exercised a real loopback callback, PKCE, state rejection, restart, refresh, revocation and redaction with synthetic Google responses and in-memory credentials. The [web API test](../tests/test_web.py) verified Stop leaves no grant. All 671 Python tests and both Node suites passed. The macOS backend loaded. Live Google consent and Keychain writes remain unverified. | M3 adds mailbox search, message and thread reads, and hosted-model consent. |
