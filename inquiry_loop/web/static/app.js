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
const picker = get("image-picker");
const attach = get("attach-image");
const preview = get("attachment-preview");
let attachment = null;
let reading = null;
let imageWarning = "";
let lastLimitSummary = null;
const imageNotice = "Sending shares this image with the selected model. Tracing saves it with the conversation.";

function attachmentStatus(text) {
  get("attachment-status").textContent = text;
  get("attachment-status").hidden = !text;
}

function clearImage() {
  reading = null;
  attachment = null;
  picker.value = "";
  preview.removeAttribute("src");
  get("attachment-name").textContent = "";
  get("attachment").hidden = true;
  attachmentStatus("");
}

function chooseImage(file) {
  if (!file || submitting) return;
  clearImage();
  if (attach.hidden) return attachmentStatus("Images are available in Chat and Code only.");
  if (!["image/png", "image/jpeg", "image/gif", "image/webp"].includes(file.type) || file.size > 10 * 1024 ** 2) {
    return attachmentStatus("Choose a PNG, JPEG, GIF or WebP image up to 10 MiB.");
  }
  const reader = new FileReader();
  reading = reader;
  attachmentStatus("Reading image…");
  reader.onerror = () => {
    if (reading !== reader) return;
    reading = null;
    attachmentStatus("Could not read this file. Choose another image.");
  };
  reader.onload = () => {
    if (reading !== reader) return;
    reading = null;
    attachment = reader.result;
    preview.src = attachment;
    get("attachment-name").textContent = file.name || "Screenshot";
    get("attachment").hidden = false;
    attachmentStatus(imageWarning || imageNotice);
    message.focus();
  };
  reader.readAsDataURL(file);
}
attach.onclick = () => picker.click();
picker.onchange = () => chooseImage(picker.files[0]);
get("remove-image").onclick = () => { clearImage(); message.focus(); };
message.addEventListener("paste", (event) => {
  const file = Array.from(event.clipboardData?.files || []).find((item) => item.type.startsWith("image/"));
  if (file) {
    event.preventDefault();
    chooseImage(file);
  }
});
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

function messageCard(role, text, evidenceChecks = [], image = null) {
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
  if (role === "user" && image?.startsWith("data:image/png;base64,")) {
    const img = node("img", undefined, "message-image");
    img.alt = "Attached image";
    img.src = image;
    card.append(img);
  }
  if (evidenceChecks.length) {
    const evidence = node("footer", undefined, "evidence-verdicts");
    for (const summary of evidenceChecks) evidence.append(node("p", summary));
    card.append(evidence);
  }
  return card;
}

let sessionTitles = new Map();

function renderSessions(items) {
  sessionTitles = new Map(items.map(item => [item.id, item.title]));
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

const skillChoice = get("skill-choice");
const suggestions = get("skill-suggestions");
let skillOptions = [];
let skillScope;
let pinnedSkill = null;

function suggestSkills() {
  suggestions.replaceChildren();
  const prefix = message.value || "";
  if (prefix.startsWith("$") && !/\s/.test(prefix)) {
    for (const skill of skillOptions.filter(s => ("$" + s.key).startsWith(prefix)).slice(0, 8)) {
      const item = node("button", "$" + skill.key);
      item.type = "button";
      item.title = skill.description;
      item.onclick = () => {
        message.value = "$" + skill.key + " ";
        suggestSkills();
        message.focus();
      };
      suggestions.append(item);
    }
  }
  suggestions.hidden = !suggestions.children.length;
}

message.addEventListener("input", suggestSkills);
message.addEventListener("keydown", event => {
  if (event.key === "Tab" && !event.shiftKey && suggestions.children.length === 1) {
    event.preventDefault();
    suggestions.children[0].click();
  }
});
skillChoice.onchange = () => {
  const skill = skillOptions.find(s => s.key === skillChoice.value);
  const active = skill && skill.key === pinnedSkill;
  get("skill-preview").hidden = !skill;
  get("skill-pin").hidden = !skill || active;
  get("skill-description").textContent = skill
    ? [active ? "Pinned" : "Choose Pin to apply this skill", skill.description, skill.path,
       skill.trust, ...skill.warnings].filter(Boolean).join(" · ") : "";
  const trust = get("skill-trust");
  trust.hidden = !["trusted", "untrusted"].includes(skill?.trust);
  if (!trust.hidden) {
    const trusted = skill.trust === "trusted";
    trust.textContent = trusted ? "Revoke trust" : "Trust for Auto";
    trust.dataset.command = command("/skill", trusted ? "untrust" : "trust", skill.key);
  }
};

const manager = get("skill-manager");
const review = get("skill-review");
const managerAction = get("manager-action");
const managerKey = get("manager-key");
const managerPath = get("manager-path");
let managed = [];
let creatorKey = null;
let exportable = [];

function managerFields() {
  const action = managerAction.value;
  const needsKey = !["create", "import"].includes(action);
  const needsPath = ["import", "export", "update"].includes(action);
  managerKey.disabled = !needsKey;
  const keys = !needsKey ? [] : action === "export" ? exportable
    : managed.filter(s => action === "enable" ? s.disabled : action === "disable" ? !s.disabled : true)
             .map(s => s.name);
  managerKey.replaceChildren(...keys.map(key => node("option", key)));
  if (keys.includes(skillChoice.value)) managerKey.value = skillChoice.value;
  get("manager-key-label").hidden = !needsKey;
  get("manager-path-label").hidden = !needsPath;
  get("manager-path-text").textContent = action === "export" ? "New destination folder" : "Source folder";
  managerPath.required = needsPath;
  managerPath.disabled = !needsPath;
  const unavailable = (needsKey && !keys.length) || (action === "create" && !creatorKey);
  const submit = get("manager-submit");
  submit.disabled = unavailable;
  submit.textContent = action === "create" ? "Start in composer" : "Preview";
  get("manager-help").textContent = unavailable ? "No eligible skills for this action."
    : action === "create" ? "Continue in the main message box. To improve a skill, include its name in your request."
    : action === "import" ? "Enter a folder in the server workspace or @ followed by a discovered skill key."
    : action === "export" ? "Use a new folder under an existing workspace directory."
    : action === "remove" ? "The managed copy moves to a hidden archive. The original stays in place."
    : "Review the change before applying it to this workspace.";
}
managerAction.onchange = managerFields;
get("manage-skills").onclick = () => {
  managerFields();
  manager.showModal();
};
get("manager-close").onclick = () => manager.close();
get("manager-form").onsubmit = event => {
  event.preventDefault();
  const action = managerAction.value;
  manager.close();
  if (action === "create") {
    get("skill-picker").open = false;
    const prefix = "$" + creatorKey + " ";
    const draft = message.value || "";
    message.value = draft.startsWith(prefix) ? draft : prefix + draft;
    suggestSkills();
    message.focus();
    message.setSelectionRange(message.value.length, message.value.length);
    message.scrollIntoView({block: "nearest"});
    return;
  }
  const args = action === "import" ? [] : [managerKey.value];
  if (!managerPath.disabled) args.push(managerPath.value.trim());
  send(command("/skill", action, ...args));
};
get("review-skill").onclick = () => review.showModal();
for (const id of ["review-close", "review-apply", "review-test", "review-discard"]) {
  get(id).onclick = () => review.close();
}

const builder = get("skill-builder");
const builderAction = get("builder-action");
const builderChoice = get("builder-choice");
const builderPreview = get("builder-preview");
const builderGenerate = get("builder-generate");
const builderError = get("builder-error");
const builderFields = ["name", "description", "instructions", "activate", "skip"];
let revision = "";
let builderLoad = 0;
let previewing = false;

function builderNotice(text) {
  builderError.textContent = text;
  builderError.hidden = !text;
}

async function builderRequest(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the skill fields.");
  return data;
}

async function loadBuilder() {
  const load = ++builderLoad;
  const edit = builderAction.value === "edit";
  get("builder-choice-label").hidden = !edit;
  builderChoice.disabled = !edit;
  get("builder-name").readOnly = edit;
  revision = "";
  builderNotice("");
  builderPreview.disabled = builderGenerate.disabled = edit;
  for (const key of builderFields) {
    const field = get("builder-" + key);
    field.value = "";
    field.disabled = edit;
  }
  if (!edit) return;
  if (!builderChoice.value) return builderNotice("Choose an enabled workspace skill to edit.");
  try {
    const fields = await builderRequest("/api/skill-builder?name=" + encodeURIComponent(builderChoice.value));
    if (load !== builderLoad) return;
    revision = fields.revision;
    for (const key of builderFields) {
      const field = get("builder-" + key);
      field.value = fields[key] || "";
      field.disabled = false;
    }
    builderPreview.disabled = builderGenerate.disabled = false;
  } catch (error) {
    if (load === builderLoad) builderNotice(error.message);
  }
}

get("open-builder").onclick = () => {
  if (!get("review-skill").hidden) {
    review.showModal();
    return;
  }
  const choices = managed.filter(s => !s.disabled).map(s => {
    const option = node("option", s.name);
    option.value = s.name;
    return option;
  });
  builderChoice.replaceChildren(...choices);
  builderAction.value = "create";
  loadBuilder();
  builder.showModal();
  get("builder-name").focus();
};
builderAction.onchange = builderChoice.onchange = loadBuilder;
get("builder-cancel").onclick = () => builder.close();
builder.oncancel = event => { if (previewing) event.preventDefault(); };
get("builder-form").onsubmit = async event => {
  event.preventDefault();
  if (previewing || builderPreview.disabled || (builderAction.value === "edit" && !revision)) return;
  const fields = {revision};
  for (const key of builderFields) fields[key] = get("builder-" + key).value.trim();
  if (event.submitter === builderGenerate) {
    if (!creatorKey) return builderNotice("Enable skills and refresh the skill list to use skill-creator.");
    if (!fields.name || !fields.description || !fields.instructions || !fields.activate)
      return builderNotice("Complete all fields except the optional skip example.");
    if (!revision && managed.some(skill => skill.name === fields.name))
      return builderNotice("That name already exists. Choose Edit existing or another name.");
    if (fields.skip.toLowerCase() === fields.activate.toLowerCase())
      return builderNotice("Use different matching and nonmatching examples.");
    const prompt = [
      "$" + creatorKey + (revision ? " Revise the existing" : " Create a new Code-only") +
        " workspace skill named " + fields.name + ".",
      revision
        ? "Use the edited instructions below as the source of truth. Preserve edits and deletions. Do not restore removed rules from the existing file."
        : "Expand this brief into reusable step-by-step instructions with inputs, checks and an output format.",
      "Do not perform the workflow. Call draft_skill to preview the complete SKILL.md. Keep the exact name and examples.",
      "Description: " + fields.description,
      "Should activate: " + fields.activate,
      fields.skip ? "Should skip: " + fields.skip : "Omit the optional skip example.",
      (revision ? "Edited instructions:\n" : "Brief:\n") + fields.instructions
    ].join("\n");
    if (prompt.length > 64000) return builderNotice("Shorten the brief to fit the message limit.");
    if (await send(prompt)) builder.close();
    else builderNotice("Could not start the model request. Check the connection and try again.");
    return;
  }
  previewing = true;
  const controls = Array.from(get("builder-form").elements);
  const enabled = controls.filter(control => !control.disabled);
  for (const control of enabled) control.disabled = true;
  try {
    const change = await builderRequest("/api/skill-builder", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(fields)
    });
    renderSkillChange(change);
    builder.close();
    review.showModal();
  } catch (error) {
    builderNotice(error.message);
  } finally {
    previewing = false;
    for (const control of enabled) control.disabled = false;
  }
};

const nativeDialog = get("native-dialog");
function confirmNative({text, token}, runId = null) {
  const allow = get("native-allow");
  const deny = get("native-deny");
  allow.disabled = deny.disabled = false;
  allow.textContent = runId ? "Run once and share measurements" : "Approve and run once";
  deny.textContent = runId ? "Continue without probe" : "Cancel";
  nativeDialog.dataset.run = runId || "";
  get("native-source").textContent = text;
  nativeDialog.returnValue = "";
  get("native-deny").onclick = () => nativeDialog.close("deny");
  get("native-allow").onclick = () => nativeDialog.close("approve");
  nativeDialog.onclose = () => {
    get("native-source").textContent = "";
    nativeDialog.onclose = null;
    nativeDialog.dataset.run = "";
    if (runId) {
      if (nativeDialog.returnValue === "resolved") return;
      allow.disabled = deny.disabled = true;
      const approve = nativeDialog.returnValue === "approve";
      fetch("/api/commands/" + runId + "/probe", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({token, approve})
      }).then(response => {
        if (!response.ok) note("The probe review is no longer available.", true);
      }).catch(() => note("Could not send the probe decision. Refresh to reconnect.", true));
      return;
    }
    if (nativeDialog.returnValue === "approve") send("/skill run-native", false, null, token);
    else send("/skill cancel-native");
  };
  nativeDialog.showModal();
  get("native-source").scrollTop = 0;
}

const skillCheck = get("skill-check");
get("review-native").onclick = () => {
  if (skillCheck.hidden || !get("check-source").value) return;
  review.close();
  send(command("/skill", "native", skillCheck.dataset.token, get("check-source").value));
};
get("check-runner").onclick = () => {
  review.close();
  send("/skill runner");
};
skillCheck.onsubmit = event => {
  event.preventDefault();
  if (skillCheck.hidden || !get("check-source").value) return;
  review.close();
  send(command("/skill", "verify", skillCheck.dataset.token, get("check-source").value));
};

const draftExport = get("draft-export");
draftExport.onsubmit = event => {
  event.preventDefault();
  const path = get("draft-folder").value.trim();
  if (!path || draftExport.hidden) return;
  review.close();
  send(command("/skill", "export-draft", draftExport.dataset.token, path));
};

get("review-validate").onclick = () => {
  if (get("review-validate").hidden) return;
  review.close();
  send(command("/skill", "validate", skillCheck.dataset.token));
};
get("review-repair").onclick = () => {
  if (get("review-repair").hidden) return;
  review.close();
  send(command("/skill", "repair", skillCheck.dataset.token));
};
get("select-report").onclick = () => {
  get("validation-json").focus();
  get("validation-json").select();
};

function renderSkillChange(change, validation = null) {
  get("review-validate").hidden = get("validation-help").hidden = !change?.can_validate;
  get("review-repair").hidden = get("repair-help").hidden = !(change?.examples &&
    validation?.report.checks.some(row => row.status === "Failed" && ["local", "docker"].includes(row.environment) && row.source));
  get("validation-panel").hidden = !validation;
  get("validation-summary").textContent = validation?.summary || "";
  get("validation-json").value = validation ? JSON.stringify(validation.report, null, 2) : "";
  const counts = get("validation-counts");
  counts.replaceChildren();
  for (const status of ["Failed", "Blocked", "Untested", "Passed", "Not applicable"]) {
    const count = validation?.report.checks.filter(row => row.status === status).length;
    if (count) {
      const item = node("span", count + " " + status);
      item.dataset.status = status;
      counts.append(item);
    }
  }
  const sources = change?.sources || [];
  skillCheck.hidden = !sources.length;
  if (skillCheck.dataset.token !== change?.token) {
    get("check-source").replaceChildren(...sources.map(path => new Option(path, path)));
  }
  skillCheck.dataset.token = change?.token || "";
  draftExport.hidden = !change?.can_export_draft;
  if (draftExport.dataset.token !== change?.token) get("draft-folder").value = "";
  draftExport.dataset.token = change?.token || "";
  get("review-skill").hidden = !change;
  const proposed = get("proposed-definition");
  get("skill-proposal").hidden = get("skill-diff-title").hidden = !change?.proposed_definition;
  if (proposed.dataset.token !== (change?.token || "")) {
    proposed.dataset.token = change?.token || "";
    proposed.textContent = change?.proposed_definition || "";
    proposed.scrollTop = get("skill-diff").scrollTop = review.scrollTop = 0;
    get("proposed-file").open = true;
  }
  get("skill-diff").textContent = change?.preview || "";
  get("review-test").hidden = !change?.examples;
  get("review-apply").dataset.command = change ? command("/skill", "apply", change.token) : "";
}

function renderSkills(state) {
  skillOptions = state.skills_enabled ? state.skills : [];
  managed = state.managed_skills || [];
  exportable = state.exportable_skills || [];
  creatorKey = skillOptions.find(s => s.creator)?.key;
  get("manage-skills").hidden = state.mode !== "code" || !state.workspace;
  get("open-builder").hidden = get("manage-skills").hidden || !!state.windows_preview;
  get("review-native").hidden = !state.native_enabled;
  get("check-environment").textContent = (state.development || "Disabled") +
    " · Docker reports container hardware. Native runs require separate approval on the local server.";
  renderSkillChange(state.skill_change, state.skill_validation);
  get("skill-status").textContent = state.skill_status || "Skills";
  pinnedSkill = state.skill_pin || null;
  const scope = JSON.stringify([state.backend, state.model, state.mode, state.session, pinnedSkill]);
  const selected = scope === skillScope ? skillChoice.value : pinnedSkill;
  skillScope = scope;
  const placeholder = node("option", "Choose a skill…");
  placeholder.value = "";
  skillChoice.replaceChildren(placeholder, ...skillOptions.map(skill => {
    const option = node("option", skill.key);
    option.value = skill.key;
    return option;
  }));
  skillChoice.value = skillOptions.some(s => s.key === selected) ? selected : (pinnedSkill || "");
  skillChoice.onchange();
  for (const [id, action] of [["skill-preview", "/skills"], ["skill-pin", "/skill"]]) {
    get(id).onclick = () => send(command(action, skillChoice.value));
  }
  skillChoice.hidden = !skillOptions.length;
  const auto = get("skill-auto");
  auto.hidden = !state.skills_enabled;
  auto.textContent = state.skills_auto ? "Use manual" : "Enable Auto in Code";
  auto.dataset.command = state.skills_auto ? "/skill manual" : "/skill auto";
  const toggle = get("skill-toggle");
  toggle.textContent = state.skills_enabled ? "Turn off" : "Enable skills";
  toggle.dataset.command = state.skills_enabled ? "/skill off" : "/skill manual";
  suggestSkills();
}

function render(state, preserveThread = false) {
  renderSkills(state);
  const gmail = state.connectors?.find(item => item.name === "gmail");
  get("gmail-controls").hidden = !gmail;
  const connected = gmail?.state === "enabled";
  get("gmail-account").textContent = connected ? gmail.account + " · Read only" : gmail?.state || "";
  get("gmail-connect").hidden = connected;
  for (const action of ["refresh", "disconnect", "revoke"]) get("gmail-" + action).hidden = !connected;
  const fields = {
    Host: state.host,
    Engine: ((state.backend || state.default_backend) === "moe" ? "MoE Engine" : (state.backend || state.default_backend))
      + (state.backend ? "" : " (on first request)"),
    Model: state.model || "Waiting to load",
    Revision: state.revision,
    Workspace: state.workspace || "Unconfigured",
    Effort: state.effort || "Unavailable",
    "Development tools": state.development,
    "Workspace instructions": state.workspace_instructions,
    "Token recovery": state.recovery?.detail,
    "Manual compaction": state.compact_through ? "Through turn " + state.compact_through : null,
    Tracing: state.tracing ? "On" : "Off",
  };
  const status = get("status");
  status.replaceChildren();
  for (const [label, value] of Object.entries(fields)) {
    if (value) status.append(node("dt", label), node("dd", value));
  }
  const canCompact = state.tracing && state.session && state.mode !== "research";
  get("compact-context").hidden = !canCompact;
  get("undo-compact").hidden = !canCompact || !state.compact_through;
  const recovery = get("token-recovery");
  recovery.hidden = !state.recovery;
  if (state.recovery) {
    recovery.dataset.label = state.recovery.label;
    recovery.textContent = "Token recovery: " + state.recovery.label;
    recovery.title = state.recovery.detail;
  }
  get("mode-title").textContent = {chat: "Chat", code: "Code", research: "Public research"}[state.mode];
  get("mode-description").textContent = {
    chat: state.windows_preview
      ? (state.tracing ? "Windows preview · Conversations are saved locally."
                       : "Windows preview · Chat is temporary.")
      : "Conversation with the selected model.",
    code: state.workspace ? "The model can read and edit files in your workspace."
      : state.windows_preview ? "Reopen Inquiry Loop and select a workspace folder to enable Code."
      : "Start the server with --workspace to enable Code.",
    research: "Questions go to Tavily. Evidence checks can send excerpts to Jev.",
  }[state.mode];
  for (const control of document.querySelectorAll("[data-mode]")) {
    control.setAttribute("aria-pressed", String(control.dataset.mode === state.mode));
  }
  get("research-settings").hidden = state.mode !== "research";
  attach.hidden = state.mode === "research";
  imageWarning = state.accepts_images === false || (!state.backend && state.default_backend === 'stub')
    ? "Select a vision-capable model before sending this image." : "";
  if (attach.hidden && (attachment || reading)) clearImage();
  if (attachment) attachmentStatus(imageWarning || "Sent to the selected model. Saved with the conversation when tracing is on.");
  get("evidence").value = state.evidence.evidence_check;
  get("cutoff").value = String(state.evidence.supported_cutoff ?? 0.60);
  get("cutoff-label").hidden = get("evidence").value !== "enforce";
  const levels = state.effort_options || [];
  const effortSelect = get("effort");
  get("effort-form").hidden = !levels.length;
  const effortSession = state.session || "";
  if (effortSelect.dataset.session !== effortSession || effortSelect.dataset.levels !== levels.join(",") ||
      effortSelect.dataset.active !== state.effort) {
    effortSelect.dataset.session = effortSession;
    effortSelect.replaceChildren(...levels.map(level => new Option(level, level)));
    effortSelect.dataset.levels = levels.join(",");
    effortSelect.dataset.active = state.effort || "";
    effortSelect.value = state.effort || "";
  }
  renderSessions(state.sessions);
  if (!preserveThread) {
    const key = JSON.stringify([state.backend, state.model, state.mode, state.session]);
    const follow = key !== threadKey || atLatestMessage();
    const previousTop = conversation.scrollTop;
    threadKey = key;
    thread.replaceChildren(...state.history.map(
      ({role, content, evidence_checks, image}) => messageCard(role, content, evidence_checks, image),
    ));
    if (!state.history.length) thread.append(node("p", "Send a message to start.", "muted"));
    if (follow) scrollToLatest();
    else conversation.scrollTop = previousTop;
  }
}

function showEvent({kind, payload}) {
  const follow = kind === "request" || atLatestMessage();
  if (kind === "request") {
    lastLimitSummary = null;
    if (thread.firstChild?.className === "muted") thread.replaceChildren();
    thread.append(messageCard("user", payload.text, [], payload.image));
    thinkingStatus.hidden = false;
  } else if (kind === "outcome") {
    thinkingStatus.hidden = true;
    failedRun = Boolean(payload.error || payload.status !== "completed");
    if (payload.answer || payload.evidence_checks?.length) {
      thread.append(messageCard("assistant", payload.answer, payload.evidence_checks));
    }
    if (payload.error) note(payload.error, true);
    if (payload.token_summary && !payload.error && payload.token_summary !== lastLimitSummary) note(payload.token_summary);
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
    const entry = note(payload.message, kind === "error");
    if (kind === "notice" && payload.tool_activity) entry.classList.add("tool-call");
  } else if (kind === "tool_started") {
    note("Tool started · " + payload.call.name).classList.add("tool-call");
  } else if (kind === "tool_result") {
    const image = payload.observation;
    if (payload.name === "read_file_image" && image?.data_base64 &&
        ["image/png", "image/jpeg", "image/gif", "image/webp"].includes(image.mime_type)) {
      const details = node("details", undefined, "result tool-call");
      details.append(node("summary", payload.name + " result"));
      const imgContainer = node("div", undefined, "image-preview");
      const img = node("img");
      img.src = `data:${image.mime_type};base64,${image.data_base64}`;
      img.alt = image.path || "Workspace image";
      imgContainer.append(img);
      const meta = node("div", undefined, "image-meta");
      if (image.format) meta.append(node("span", `Format: ${image.format}`));
      if (image.width && image.height) meta.append(node("span", `Dimensions: ${image.width}×${image.height}`));
      if (image.size_bytes) meta.append(node("span", `Size: ${(image.size_bytes / 1024).toFixed(1)} KB`));
      details.append(imgContainer, meta);
      const rawDetails = node("details");
      rawDetails.append(node("summary", "Show raw data"));
      rawDetails.append(node("pre", JSON.stringify(payload, null, 2)));
      details.append(rawDetails);
      results.append(details);
    } else {
      activity(payload.name + " result", payload).classList.add("tool-call");
    }
  } else if (kind === "source_links_filtered") {
    note(payload.message).classList.add("tool-call");
  } else if (kind === "evidence_check") {
    activity("evidence check", payload).classList.add("tool-call");
  } else if (kind === "research_followup") {
    activity("research followup", payload).classList.add("tool-call");
  } else if (kind === "tool_recovery") {
    if (!payload.notice_sent && payload.cause !== "invalid_tool_call") {
      note("Discarded the interrupted tool batch. Requesting one smaller operation.");
    }
  } else if (kind === "answer_recovery") {
    note(payload.action === "continue" ? "Continuing the interrupted answer with tools disabled."
                                        : "Requesting a shorter answer with tools disabled.");
  } else if (kind === "context_retry") {
    if (!payload.read_preview_chars) {
      note("Context limit reached. Retrying without older conversation turns. Saved history is unchanged.");
    }
  } else if (kind === "model_token_limit") {
    lastLimitSummary = payload.summary;
    const {prompt_tokens, completion_tokens, max_tokens, context_size} = payload;
    note(payload.summary ? "Token limit reached · " + payload.summary :
         `Token limit reached · Prompt: ${prompt_tokens ?? "unavailable"} · Generated: ${completion_tokens ?? "unavailable"}` +
         ` · Output limit: ${max_tokens ?? "unknown"} · Context size: ${context_size ?? "unknown"}`);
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
  let nativeReview = null;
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
    if (event.kind === "probe_review") {
      confirmNative(event.payload, id);
      return;
    }
    if (event.kind === "probe_resolved") {
      if (nativeDialog.open && nativeDialog.dataset.run === id) nativeDialog.close("resolved");
      return;
    }
    if (event.kind === "native_review") nativeReview = event.payload;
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
      if (nativeReview) confirmNative(nativeReview);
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

function confirmSessionDeletion(target) {
  const dialog = get("delete-session");
  const all = target === "all";
  const title = sessionTitles.get(target);
  const name = title ? `“${title}” (${target.slice(0, 8)})` : target;
  get("delete-heading").textContent = all ? "Delete all saved sessions?" : "Delete saved session?";
  get("delete-description").textContent = all
    ? "This permanently deletes every saved session and its run traces from this database, including sessions from other workspaces."
    : `This permanently deletes ${name} and its run traces.`;
  get("confirm-session-delete").textContent = all ? "Delete all sessions" : "Delete session";
  // Escape can leave the previous return value intact when a dialog is reused.
  dialog.returnValue = "";
  return new Promise(resolve => {
    dialog.onclose = () => resolve(dialog.returnValue === "delete");
    dialog.showModal();
  });
}

async function send(text, confirmModel = false, image = null, nativeToken = null) {
  if (submitting || get("delete-session").open || !text.trim()) return;
  if (text.trim() === "/connectors gmail revoke" &&
      !window.confirm("Disconnect locally and revoke Google access for this app, including other installations?")) return;
  const deletion = /^\/session\s+(?:"delete"|'delete'|delete)(?:\s|$)/.test(text.trim());
  if (deletion) {
    const target = text.trim().match(/\s(['"]?)(all|[a-f0-9]+)\1$/);
    if (!target) {
      note("Use /session delete ID or /session delete all.", true);
      return;
    }
    if (!await confirmSessionDeletion(target[2])) return;
  }
  setBusy(true);
  thinkingStatus.hidden = !isPrompt(text);
  results.replaceChildren();
  scrollToLatest();
  failedRun = false;
  const id = requestId();
  const pending = {id, text, confirm_delete: deletion || confirmModel};
  try {
    // Reconnection needs only the command ID and prompt type, not the image bytes.
    sessionStorage.setItem("inquiryPending", JSON.stringify(pending));
    await submit(nativeToken ? {...pending, native_token: nativeToken} : image ? {...pending, image} : pending);
    if (/^\/(new|resume|quit|exit)(\s|$)/.test(text) || /^(quit|exit)$/i.test(text)) clearImage();
    return true;
  } catch (error) {
    if (error.rejected) sessionStorage.removeItem("inquiryPending");
    note(error.message, true);
    setBusy(false);
  }
}

function canStop(text) {
  return text === "/skill run-native" || isPrompt(text) || /^\/connectors\s+gmail\s+connect$/.test(text.trim()) ||
    /^\/skill\s+['"]?(?:verify|validate|repair)['"]?\s/.test(text.trim());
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
  watch(pending.id, canStop(pending.text));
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
composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitting || reading) return;
  const draft = message.value;
  const text = draft.trim();
  if (!text) {
    if (attachment) attachmentStatus("Add a question about the image before sending.");
    return;
  }
  const image = isPrompt(text) ? attachment : null;
  if (image && imageWarning) return attachmentStatus(imageWarning);
  if (await send(text, false, image)) {
    if (message.value === draft) message.value = "";
    suggestSkills();
    if (image) clearImage();
  }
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
    watch(pending.id, canStop(pending.text));
  } else if (active) {
    setBusy(true);
    watch(active);
  }
} catch (error) {
  get("connection").textContent = "Disconnected";
  note(error.message, true);
}
