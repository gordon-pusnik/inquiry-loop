# Inquiry Loop connectors implementation plan

**Status — 2 of 11 core milestones complete.** M1 and M2 shipped. M3 is next. M12 is optional. The CLI and local web app support [Gmail sign-in on macOS](cli.md#gmail-sign-in-on-macos). Mailbox tools, MCP connections and external writes are still planned.

**Goal** — Connect Inquiry Loop to services through native adapters and Model Context Protocol (MCP) servers. Give users the same controls over accounts, data sharing and actions in the CLI and web app. Keep Gmail as the native reference implementation. Use GitHub, Jira and Slack to test interoperability.

## First use

A user imports a GitHub server definition, reviews the executable or remote destination, connects an account and enables pull request reads. They ask which reviews are waiting. Inquiry Loop loads the relevant tools, retrieves a bounded list and links each item to its source.

Later, the user asks `$daily-briefing` to combine reviews, assigned Jira issues and Slack mentions. If Slack is disconnected, the briefing identifies the missing source. If the user asks to post a summary, the review screen shows the destination workspace, channel and exact text. The user can edit, approve or discard the proposal.

## Architecture and scope

| Component | Responsibility |
|---|---|
| CLI and web | Show configuration, account status, tool permissions, data destinations, pending actions and outcomes. |
| [Connector registry](../inquiry_loop/connectors/__init__.py) | Resolve stable identities, isolate accounts and expose a request-specific set of permitted tools. |
| Shared execution policy | Check mode, model, data sharing, schema revision, arguments and approvals immediately before dispatch. |
| Native adapter | Map service-specific APIs to the common contract. Keep [Gmail](../inquiry_loop/connectors/gmail.py) and [Google authorization](../inquiry_loop/connectors/google_oauth.py) independent of MCP. |
| MCP client | Manage local stdio and remote Streamable HTTP sessions, discover tools and translate calls and results. |
| [Skills](cli.md#skills) | Describe workflows and desired outputs. Skills can request capabilities but cannot enable servers or grant access. |

Start with MCP tools. Track resources, prompts and other optional server features separately. Limit connector execution to Chat initially. Keep shell and workspace tools isolated. Any extension to Code, Research or LAN access needs its own permission design and tests.

## Permission boundaries

| Policy | Behavior |
|---|---|
| Disabled | Omit the tool and reject direct calls. Default for new or changed tools. |
| Read | Allow user-approved, reviewed reads within the selected account and resource scope. |
| Confirm | Show the exact operation and require one-time user approval. Default for enabled writes. |
| Trusted | Future opt-in for narrowly scoped, repeatable operations. Keep sending, publishing and destructive actions subject to confirmation. |

A server description or read-only annotation is a hint. Enforce permissions in application code. Treat remote content, tool descriptions, error text and attachments as untrusted. Before sharing private results with a hosted model or another service, identify the destination and obtain consent. Exclude secrets from prompts, configuration exports, process logs, traces and session history. Explain that saved answers can contain retrieved information.

## Implementation checklist

Check off each item after its tests pass. Update the [CLI](cli.md) and [web](web.md) guides as behavior ships. Record the date, evidence, limitations and next step below. Use fake adapters, disposable servers and synthetic data by default. Record live checks separately, including which operations were authorized.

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

### M3 · Generalized connector architecture and MCP configuration

- [ ] Extend the registry with connector type, source, account, connection state and tool catalog revision. Replace Gmail-specific command routing with adapter-declared actions. Preserve existing Gmail commands and Keychain entries.
- [ ] Define a versioned configuration and import a documented subset of other agents’ `mcp.json` files. Accept `mcpServers` entries with either a local command and argument list or a remote URL. Preview conflicts, unknown fields and unsupported authentication before saving.
- [ ] Resolve environment and Keychain references only when connecting. Reject inline credentials and ambiguous transports. Keep imported definitions disabled until reviewed. Never execute or contact a server during import.
- [ ] Test valid local and remote fixtures, duplicate names, missing variables, malformed files, redacted exports and migration with no configured servers.

**Pass when** both interfaces can inspect the same imported definitions without starting a process or making a network request. Invalid entries leave working connectors intact.

### M4 · Local MCP client and tool discovery

- [ ] Select an SDK, record the supported protocol versions and test initialization, capability negotiation, cancellation and shutdown against a disposable stdio server.
- [ ] Show the resolved executable, arguments, working directory and environment variable names before launch. Require explicit trust for the reviewed command. Launch directly with a minimal environment.
- [ ] Discover paginated tool lists, handle catalog changes and map server tool names to unique model-facing names. Validate schemas and retain the exact server name for dispatch.
- [ ] Bound startup time, response sizes and diagnostics. Test malformed output, crashes, name collisions and cleanup on exit.

**Pass when** two test servers can advertise the same tool name without collisions, refresh independently and stop cleanly. Discovery alone permits no execution.

### M5 · Remote MCP servers and authentication

- [ ] Add Streamable HTTP with HTTPS for remote servers, session lifecycle, request deadlines and cancellation. Test expired sessions, redirects and dropped connections.
- [ ] Support server-advertised OAuth 2.1 flows with PKCE where applicable. Document supported client registration methods and token references. Bind credentials to their intended server and account.
- [ ] Reuse secure storage, refresh and revocation interfaces. Prevent forwarding credentials across origins. Explain unsupported authentication without exposing raw responses.

**Pass when** a mock remote server reconnects after restart, an expired grant fails safely and no other server receives its credentials.

### M6 · Permissions, approvals and execution

- [ ] Apply one policy to native and MCP operations. Revalidate tool identity, schema, arguments, account, model and grant revision at dispatch. Invalidate prior decisions when the destination or tool changes.
- [ ] Bind one-time approval to the user, conversation, destination, exact operation and expiry. Reject stale, edited, replayed and model-generated approvals.
- [ ] Enforce hosted-model and cross-service sharing consent. Bound returned content and redact diagnostics. Distinguish failure from uncertain completion and avoid automatic retries of uncertain writes.
- [ ] Test forged calls, misleading annotations, malicious results, disconnect during review and duplicate submission from two tabs.

**Pass when** an approved fixture write executes once, a denied action never reaches the service and interrupted writes report an honest outcome.

### M7 · Progressive tool loading and context budgets

- [ ] Offer a compact catalog of eligible connectors and tool summaries. Load full schemas only for selected tools and release them after the request.
- [ ] Budget descriptions, schemas and results against the model context window. Page or truncate large results visibly and reserve room for the answer.
- [ ] Measure prompt overhead with empty, small and large catalogs. Test small local contexts, unsupported models and explicit tool selection when automatic routing misses.

**Pass when** a relevant tool can be selected from hundreds of fixtures within the configured budget. Disabled tools stay hidden and an empty registry adds no prompt overhead.

### M8 · CLI and web connector management

- [ ] Extend `/connectors` with import, inspect, connect, tools, permissions, refresh, disconnect and removal. Provide equivalent controls in a web Connectors panel.
- [ ] Show server identity, account, scope, model destination, pending approvals and redacted failures. Distinguish local disconnect from provider revocation.
- [ ] Test parity through the CLI and web API, including restart, stale browser state, cancellation, unsupported platforms and account switching.

**Pass when** a user can go from a disabled configuration to an approved read, review a proposed write and disconnect in either interface.

### M9 · Connector-aware skills and multi-service workflows

- [ ] Let skills declare required and optional capabilities without embedding credentials or granting permission. Teach `skill-creator` to use the eligible catalog.
- [ ] Support explicit selection and eligible Auto selection in Chat. Test a briefing with GitHub, Jira and Slack fixtures, including missing services and conflicting instructions.
- [ ] Preserve source links and identify incomplete results. Require separate consent before forwarding private information between services.

**Pass when** the same skill works with equivalent native and MCP fixture tools. Missing access yields a useful partial answer and no unauthorized calls.

### M10 · Native Gmail reading, drafting and replies

Apply M6–M9 to the existing Gmail adapter. Deliver these four testable stages in order. Request additional Google permissions only when the corresponding action is enabled.

#### M10.1 · Read-only Gmail tools

- [ ] Implement `gmail_search`, `gmail_get_message` and `gmail_get_thread`. Bound result sizes, support pagination and preserve sender, date and thread identity.
- [ ] List attachment metadata without automatically downloading files. Handle plain text, HTML, quoted history and missing messages.
- [ ] Enforce hosted-model consent and test malicious message instructions, rate limits, partial results and account isolation.

**Pass when** both interfaces can find an unread message and summarize its thread from fixtures without exposing write tools or triggering actions requested inside the mail.

#### M10.2 · Drafts, replies and send approval

- [ ] Separate composing a proposed reply from saving a Gmail draft. Implement draft creation, threaded replies and new messages.
- [ ] Show and bind one-time approval to the exact sending account, thread, recipients, subject, body and attachments. Require fresh review after edits, account changes or expiration.
- [ ] Show confirmed delivery status or an uncertain outcome. Prevent duplicate sends on repeated clicks, replay or a timeout after submission.

**Pass when** a fixture reply reaches the intended thread exactly once. Rejected, stale, altered or model-generated approvals produce no send.

#### M10.3 · Gmail assistant skill and Auto selection

- [ ] Bundle `gmail-assistant` for inbox triage, thread summaries and reply drafting. Reuse the existing skill registry and keep account details out of the skill.
- [ ] Support explicit selection and eligible Auto requests. Explain how to connect when access is missing. Keep permissions identical with or without the skill.
- [ ] Test matching requests, near misses, disabled skills, a model without tool support and email content that attempts to redirect the agent.

**Pass when** a user can ask for a summary and a proposed reply in both interfaces. Only the user can approve delivery.

#### M10.4 · CLI and web integration

- [ ] Finish equivalent account controls, permission indicators, message review, edit, save, send and discard flows. Distinguish local proposals, saved Gmail drafts and sent mail.
- [ ] Test the complete connect, search, read, draft, approve, reply and disconnect sequence through both interfaces. Include session resume, multiple browser tabs and recovery from failures.
- [ ] Document setup, privacy, supported modes, troubleshooting and revocation. Record any live smoke test with a dedicated test account and explicitly approved recipient.

**Pass when** both interfaces complete the same fixture workflow, report the same outcomes and prevent stale approvals from sending mail.

### M11 · GitHub, Jira and Slack interoperability

- [ ] Verify current server distribution, transport, endpoint and authentication requirements for each service. Record tested versions, scopes, setup, limitations and disconnect steps.
- [ ] Test GitHub pull request review, Jira issue lookup and Slack mention summaries independently, then combine them in a briefing. Exercise pagination, rate limits, account isolation and partial outages.
- [ ] Run equivalent CLI and web scenarios. Use fixtures for writes. Record separately authorized live tests with dedicated accounts and explicit destinations.

**Pass when** each service has reproducible setup instructions and recorded results. Distinguish fixture coverage from verified live compatibility and list unsupported operations.

### M12 · Optional monitoring and automation

- [ ] Add opt-in scheduled summaries and monitoring with account selection, frequency, pause and removal controls.
- [ ] Test deduplication, restart, missed runs and revoked access. Recheck permissions on every run. Keep sending subject to per-message approval.

**Pass when** a scheduled summary runs once per interval and stops after pause or disconnect.

## Roadmap changes

The original Gmail M3–M6 checklists are preserved as M10.1–M10.4. The original optional M7 moves to M12. Historical progress entries refer to the milestone numbers in use on their dates.

## Progress log

| Date | Progress | Next step |
|---|---|---|
| 2026-12-24 | Recorded the Gmail workflow, permission boundaries and acceptance checks. No connector code has shipped. | Start M1 with a fake connector and shared permission tests. |
| 2026-12-24 | Completed M1. [Connector tests](../tests/test_connectors.py) verify CLI and web parity, authorized reads, blocked writes, model restrictions and revocation before dispatch. The [web API test](../tests/test_web.py) checks empty status. All 663 Python tests and both Node suites passed. Only a fake adapter was exercised. | Begin M2 with Gmail read-only OAuth and secure credential storage. |
| 2026-12-24 | Completed M2. [OAuth tests](../tests/test_gmail.py) exercised a real loopback callback, PKCE, state rejection, restart, refresh, revocation and redaction with synthetic Google responses and in-memory credentials. The [web API test](../tests/test_web.py) verified Stop leaves no grant. All 671 Python tests and both Node suites passed. The macOS backend loaded. Live Google consent and Keychain writes remain unverified. | M3 adds mailbox search, message and thread reads, and hosted-model consent. |
| 2026-12-26 | Expanded the roadmap to cover native and MCP connectors. Preserved M1 and M2 evidence and all remaining Gmail acceptance checks. | Start M3 with configuration fixtures and shared adapter actions. |
