const get = (id) => document.getElementById(id);
const conversation = get("conversation-scroll");
const results = get("results");
const showToolCalls = get("show-tool-calls");
const toolCallsPreference = "inquiryLoop.showToolCalls";
const thread = get("thread");
const thinkingStatus = get("thinking-status");
const stopRequest = get("stop-request");
const composer = get("composer");
const message = get("message");
const renameDialog = get("rename-session");
const renameForm = get("rename-form");
const sessionTitle = get("session-title");
let stream = null;
let submitting = false;
let failedRun = false;
let threadKey = null;

function atLatestMessage() {
  return conversation.scrollHeight - conversation.clientHeight - conversation.scrollTop <= 24;
}

function scrollToLatest() {
  conversation.scrollTop = conversation.scrollHeight;
}

function isPrompt(text) {
  const request = text.trim().toLowerCase();
  return !request.startsWith("/") && request !== "quit" && request !== "exit";
}

function updateToolCallVisibility() {
  const follow = atLatestMessage();
  results.classList.toggle("hide-tool-calls", !showToolCalls.checked);
  if (follow) scrollToLatest();
}

try {
  showToolCalls.checked = localStorage.getItem(toolCallsPreference) !== "false";
} catch {
  // The preference still works for the current page if storage is unavailable.
}
updateToolCallVisibility();
showToolCalls.addEventListener("change", () => {
  updateToolCallVisibility();
  try {
    localStorage.setItem(toolCallsPreference, String(showToolCalls.checked));
  } catch {
    // Keep the selected setting for the current page.
  }
});

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function button(label, command) {
  const element = node("button", label);
  element.dataset.command = command;
  return element;
}

// Slash commands use the same shell-style quoting as the server.
const quote = (text) => "'" + text.replaceAll("'", "'\"'\"'") + "'";
const command = (...parts) => parts.map(quote).join(" ").replace(/^'([^']+)'/, "$1");

function requestId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}

function note(text, error = false) {
  const entry = node("div", text, error ? "result error" : "result");
  results.append(entry);
  return entry;
}

function activity(label, data) {
  const details = node("details", undefined, "result");
  details.append(node("summary", label), node("pre", JSON.stringify(data, null, 2)));
  results.append(details);
  return details;
}

async function copyResponse(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // The browser may require selection-based copying instead.
    }
  }
  // The Clipboard API may be unavailable over LAN HTTP.
  const previousFocus = document.activeElement;
  const buffer = node("textarea", undefined, "visually-hidden");
  buffer.value = text;
  buffer.readOnly = true;
  document.body.append(buffer);
  try {
    buffer.focus({ preventScroll: true });
    buffer.select();
    if (!document.execCommand("copy")) throw new Error("Unable to copy.");
  } finally {
    buffer.remove();
    previousFocus?.focus({ preventScroll: true });
  }
}

function messageCard(role, text, evidenceChecks = []) {
  const card = node("article", undefined, "message " + role);
  const content = node("p");
  // Accept link syntax produced by the research workflow and use DOM text nodes.
  const linkPattern = /\[([^\]\n]+)\]\(<(https?:\/\/[^>\s]+)>\)/g;
  let offset = 0;
  for (const match of text.matchAll(linkPattern)) {
    content.append(document.createTextNode(text.slice(offset, match.index)));
    const [, label, url] = match;
    const citation = role === "assistant" && /^S\d+$/.test(label);
    const link = node("a", citation ? `[${label}] ${url}` : label);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    content.append(link);
    offset = match.index + match[0].length;
  }
  content.append(document.createTextNode(text.slice(offset)));
  const header = node("div", undefined, "message-header");
  header.append(node("h2", role === "user" ? "You" : "Assistant"));
  if (role === "assistant" && text) {
    const actions = node("div", undefined, "message-actions");
    const feedback = node("span", "", "copy-feedback");
    feedback.setAttribute("role", "status");
    const copy = node("button", undefined, "copy-response");
    copy.type = "button";
    copy.title = "Copy response";
    copy.setAttribute("aria-label", "Copy response");
    const icon = node("span", undefined, "copy-icon");
    icon.setAttribute("aria-hidden", "true");
    copy.append(icon);
    copy.onclick = async () => {
      feedback.textContent = "";
      try {
        await copyResponse(text);
        feedback.textContent = "Copied";
      } catch {
        feedback.textContent = "Could not copy";
      }
    };
    actions.append(feedback, copy);
    header.append(actions);
  }
  card.append(header, content);
  if (evidenceChecks.length) {
    const evidence = node("footer", undefined, "evidence-verdicts");
    for (const summary of evidenceChecks) evidence.append(node("p", summary));
    card.append(evidence);
  }
  return card;
}

function renderSessions(items) {
  const panel = get("sessions");
  panel.replaceChildren();
  if (!items.length) panel.append(node("p", "No saved sessions.", "muted"));
  for (const item of items) {
    const itemRow = node("div", undefined, "session");
    const resume = button(item.title, command("/resume", item.id));
    resume.title = item.backend + " · " + item.model + " · " + item.mode;
    const rename = node("button", "Rename");
    rename.setAttribute("aria-label", "Rename " + item.title);
    rename.onclick = () => {
      if (submitting) return;
      renameForm.dataset.sessionId = item.id;
      sessionTitle.value = item.title;
      renameDialog.showModal();
      sessionTitle.select();
    };
    const remove = button("Delete", command("/session", "delete", item.id));
    remove.setAttribute("aria-label", "Delete " + item.title);
    const actions = node("div", undefined, "session-actions");
    actions.append(rename, button("Stats", command("/stats", item.id)), remove);
    itemRow.append(resume, actions);
    panel.append(itemRow);
  }
}

function render(state, preserveThread = false) {
  const fields = {
    Host: state.host,
    Engine: state.backend || state.default_backend + " (on first request)",
    Model: state.model || "Waiting to load",
    Revision: state.revision,
    Workspace: state.workspace || "Unconfigured",
    Effort: state.effort || "Unavailable",
    Tracing: state.tracing ? "On" : "Off",
  };
  const status = get("status");
  status.replaceChildren();
  for (const [label, value] of Object.entries(fields)) {
    if (value) status.append(node("dt", label), node("dd", value));
  }
  get("mode-title").textContent = {chat: "Chat", code: "Code", research: "Public research"}[state.mode];
  get("mode-description").textContent = {
    chat: "Conversation with the selected model.",
    code: state.workspace ? "The model can read and edit files in your workspace." : "Start the server with --workspace to enable Code.",
    research: "Questions go to Tavily. Evidence checks can send excerpts to Jev.",
  }[state.mode];
  for (const control of document.querySelectorAll("[data-mode]")) {
    control.setAttribute("aria-pressed", String(control.dataset.mode === state.mode));
  }
  get("research-settings").hidden = state.mode !== "research";
  get("evidence").value = state.evidence.evidence_check;
  get("cutoff").value = String(state.evidence.supported_cutoff ?? 0.60);
  get("cutoff-label").hidden = get("evidence").value !== "enforce";
  if (state.effort) get("effort").value = state.effort;
  renderSessions(state.sessions);
  if (!preserveThread) {
    const key = JSON.stringify([state.backend, state.model, state.mode, state.session]);
    const follow = key !== threadKey || atLatestMessage();
    const previousTop = conversation.scrollTop;
    threadKey = key;
    thread.replaceChildren(...state.history.map(
      ({role, content, evidence_checks}) => messageCard(role, content, evidence_checks),
    ));
    if (!state.history.length) thread.append(node("p", "Send a message to start.", "muted"));
    if (follow) scrollToLatest();
    else conversation.scrollTop = previousTop;
  }
}

function showEvent({kind, payload}) {
  const follow = kind === "request" || atLatestMessage();
  if (kind === "request") {
    if (thread.firstChild?.className === "muted") thread.replaceChildren();
    thread.append(messageCard("user", payload.text));
    thinkingStatus.hidden = false;
  } else if (kind === "outcome") {
    thinkingStatus.hidden = true;
    failedRun = Boolean(payload.error || payload.status !== "completed");
    if (payload.answer || payload.evidence_checks?.length) {
      thread.append(messageCard("assistant", payload.answer, payload.evidence_checks));
    }
    if (payload.error) note(payload.error, true);
    note(payload.status === "interrupted" ? "Request stopped." : payload.status + " · " + payload.timing);
    if (payload.omitted_turns) note("Older turns omitted from the model context: " + payload.omitted_turns);
  } else if (kind === "stopped") {
    failedRun = true;
    thinkingStatus.hidden = true;
    note("Request stopped.");
  } else if (kind === "error" || kind === "notice") {
    if (kind === "error") {
      failedRun = true;
      thinkingStatus.hidden = true;
    }
    note(payload.message, kind === "error");
  } else if (kind === "tool_started") {
    note("Tool started · " + payload.call.name).classList.add("tool-call");
  } else if (kind === "tool_result") {
    activity(payload.name + " result", payload).classList.add("tool-call");
  } else if (kind === "source_links_filtered") {
    note(payload.message).classList.add("tool-call");
  } else if (kind === "evidence_check") {
    activity("evidence check", payload).classList.add("tool-call");
  } else if (kind === "research_followup") {
    activity("research followup", payload).classList.add("tool-call");
  } else if (kind === "model_token_limit") {
    const {prompt_tokens, completion_tokens, max_tokens, context_size} = payload;
    note(`Token limit reached · Prompt: ${prompt_tokens ?? "unavailable"} · Generated: ${completion_tokens ?? "unavailable"}` +
         ` · Output limit: ${max_tokens} · Context size: ${context_size}`);
  } else if (kind === "models") {
    const panel = node("div", undefined, "result");
    if (!payload.items.length) panel.append(node("p", "No matching models."));
    for (const item of payload.items) {
      const row = node("div", undefined, "model-row");
      row.append(button(item.label, command("/model", item.backend, item.selector)));
      if (item.row) {
        const remove = button("Delete", command("/model", "delete", item.row));
        remove.setAttribute("aria-label", "Delete " + item.label);
        row.append(remove);
      }
      panel.append(row);
    }
    results.append(panel);
  } else if (kind === "model_delete_preview" || kind === "model_delete_partial") {
    const panel = node("section", undefined, "result model-delete");
    if (kind === "model_delete_preview") {
      panel.setAttribute("role", "dialog");
      panel.setAttribute("aria-label", "Confirm cached model deletion");
      panel.append(node("h2", "Delete cached model"), node("p", payload.repo + " · " + payload.revision));
      if (payload.estimated_space) panel.append(node("p", "Estimated space reclaimed: " + payload.estimated_space));
      const confirm = button("Delete these files", command("/model", "delete", "confirm", payload.token));
      confirm.dataset.confirmModel = "true";
      const cancel = button("Cancel", command("/model", "delete", "cancel", payload.token));
      cancel.dataset.cancelModel = "true";
      panel.append(node("pre", payload.files.join("\n")), cancel, confirm);
    } else {
      panel.append(node("p", payload.message), node("pre", payload.remaining.join("\n")),
                   button("Review remaining files", "/model delete retry"));
    }
    results.append(panel);
  } else if (kind === "variants") {
    results.append(node("h3", "Choose a GGUF variant for " + payload.repo));
    for (const {filename, size_gib} of payload.variants) {
      const row = node("div", undefined, "result gguf-variant");
      const download = button("Download", command("/download", payload.repo, filename));
      download.setAttribute("aria-label", "Download " + filename);
      row.append(node("span", filename), node("span", size_gib === null ? "Size unknown" : size_gib + " GiB", "muted"),
                 download);
      results.append(row);
    }
  } else if (kind === "search_match" || kind === "download") {
    const panel = node("div", undefined, "result");
    if (kind === "search_match") {
      const download = button("Download", command("/download", payload.repo));
      download.setAttribute("aria-label", "Download " + payload.repo);
      panel.append(node("p", `${payload.rank}. ${payload.repo} (${payload.format}) — ${payload.estimate}`), download);
    } else {
      panel.append(button("Load downloaded model", command("/model", payload.backend, payload.path)));
    }
    results.append(panel);
  } else if (kind === "sessions") {
    renderSessions(payload.items);
  } else if (kind === "stats") {
    results.append(node("pre", payload.text, "result"));
  } else if (kind === "help") {
    const panel = node("div", undefined, "result");
    for (const [syntax, detail] of payload.items) {
      const row = node("p");
      const fill = node("button", syntax);
      fill.onclick = () => {
        message.value = syntax.split(" ")[0] + " ";
        message.focus();
      };
      row.append(fill, document.createTextNode(detail));
      panel.append(row);
    }
    results.append(panel);
  }
  if (follow) scrollToLatest();
}

async function loadState(preserveThread = false) {
  const response = await fetch("/api/state");
  if (!response.ok) throw new Error("Could not connect to the local service.");
  const snapshot = await response.json();
  render(snapshot.state, preserveThread);
  get("connection").textContent = snapshot.active ? "Working" : "Local";
  return snapshot.active;
}

function setBusy(busy) {
  submitting = busy;
  if (!busy) {
    thinkingStatus.hidden = true;
    stopRequest.hidden = true;
  }
  for (const control of document.querySelectorAll("button:not(.copy-response, #stop-request)")) control.disabled = busy;
  get("connection").textContent = busy ? "Working" : "Local";
}

function watch(id, isRunningPrompt = false) {
  stream?.close();
  let completed = false;
  const events = new EventSource("/api/commands/" + id + "/events");
  stream = events;
  stopRequest.hidden = !isRunningPrompt;
  stopRequest.disabled = false;
  stopRequest.textContent = "Stop";
  stopRequest.onclick = async () => {
    stopRequest.disabled = true;
    stopRequest.textContent = "Stopping…";
    try {
      const response = await fetch("/api/commands/" + id + "/cancel", {method: "POST"});
      if (response.status === 404) {
        if (stream === events) stopRequest.hidden = true;
        return;
      }
      if (!response.ok) throw new Error("Could not stop the request. Try again.");
      const {accepted} = await response.json();
      if (stream === events && !accepted) stopRequest.hidden = true;
    } catch (error) {
      if (stream !== events || completed) return;
      stopRequest.disabled = false;
      stopRequest.textContent = "Stop";
      note(error.message, true);
    }
  };
  events.addEventListener("update", ({data}) => {
    const event = JSON.parse(data);
    if (event.kind === "request") stopRequest.hidden = false;
    if (["outcome", "stopped", "error"].includes(event.kind)) stopRequest.hidden = true;
    showEvent(event);
  });
  events.addEventListener("done", async () => {
    completed = true;
    stopRequest.hidden = true;
    events.close();
    sessionStorage.removeItem("inquiryPending");
    try {
      await loadState(failedRun);
    } catch (error) {
      note(error.message, true);
    } finally {
      setBusy(false);
      results.querySelector("[data-cancel-model]")?.focus();
    }
  });
  events.onerror = async () => {
    if (completed || events.readyState !== EventSource.CLOSED) return;
    sessionStorage.removeItem("inquiryPending");
    note("The previous run is unavailable. Refresh to reload saved history.", true);
    setBusy(false);
  };
}

async function send(text, confirmModel = false) {
  if (submitting || !text.trim()) return;
  const deletion = /^\/session\s+(?:"delete"|'delete'|delete)(?:\s|$)/.test(text.trim());
  if (deletion && !window.confirm("Delete the selected saved session or sessions and their run traces?")) return;
  setBusy(true);
  thinkingStatus.hidden = !isPrompt(text);
  results.replaceChildren();
  scrollToLatest();
  failedRun = false;
  const id = requestId();
  const pending = {id, text, confirm_delete: deletion || confirmModel};
  sessionStorage.setItem("inquiryPending", JSON.stringify(pending));
  try {
    await submit(pending);
  } catch (error) {
    if (error.rejected) sessionStorage.removeItem("inquiryPending");
    note(error.message, true);
    setBusy(false);
  }
}

async function submit(pending) {
  const response = await fetch("/api/commands", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(pending),
  });
  if (!response.ok) {
    const {detail} = await response.json();
    const error = new Error(typeof detail === "string" ? detail : "The command was rejected.");
    error.rejected = true;
    throw error;
  }
  watch(pending.id, isPrompt(pending.text));
}

document.addEventListener("click", (event) => {
  const target = event.target.closest("button[data-command]");
  if (target) send(target.dataset.command, target.dataset.confirmModel === "true");
});
get("cancel-rename").onclick = () => renameDialog.close();
renameForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (submitting) return;
  renameDialog.close();
  send(command("/session", renameForm.dataset.sessionId, "rename", sessionTitle.value));
});
composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = message.value.trim();
  if (!text || submitting) return;
  send(text);
  message.value = "";
});
message.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    composer.requestSubmit();
  }
});
get("models-form").addEventListener("submit", (event) => {
  event.preventDefault();
  send(command("/models", get("backend").value, ...[get("model-filter").value.trim()].filter(Boolean)));
});
get("load-default").onclick = () => send(command("/model", get("backend").value));
get("explicit-model-form").addEventListener("submit", (event) => {
  event.preventDefault();
  send(command("/model", get("backend").value, get("model-selector").value.trim()));
});
get("hub-form").addEventListener("submit", (event) => {
  event.preventDefault();
  send(command("/search", ...[get("format").value, get("hub-query").value.trim()].filter(Boolean)));
});
get("effort-form").addEventListener("submit", (event) => {
  event.preventDefault();
  send(command("/effort", get("effort").value));
});
get("evidence").onchange = () => { get("cutoff-label").hidden = get("evidence").value !== "enforce"; };
get("apply-evidence").onclick = () => {
  const mode = get("evidence").value;
  if (mode === "enforce" && !get("cutoff").reportValidity()) return;
  send(command("/research", mode, ...(mode === "enforce" ? [get("cutoff").value] : [])));
};

try {
  const active = await loadState();
  const pending = JSON.parse(sessionStorage.getItem("inquiryPending") || "null");
  if (pending) {
    setBusy(true);
    thinkingStatus.hidden = !isPrompt(pending.text);
    // Reattach to the command by ID. A missing stream after restart is not a resubmission.
    watch(pending.id, isPrompt(pending.text));
  } else if (active) {
    setBusy(true);
    watch(active);
  }
} catch (error) {
  get("connection").textContent = "Disconnected";
  note(error.message, true);
}
