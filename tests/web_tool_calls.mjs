import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import { readFile } from "node:fs/promises";

class Element {
  children = [];
  dataset = {};
  listeners = {};
  checked = true;
  scrollHeight = 0;
  clientHeight = 0;
  scrollTop = 0;
  classList = new Set();

  constructor() {
    this.classList.toggle = (name, enabled) => {
      if (enabled) this.classList.add(name);
      else this.classList.delete(name);
    };
  }

  addEventListener(type, handler) { this.listeners[type] = handler; }
  setAttribute(name, value) { this[name] = value; }
  removeAttribute(name) { delete this[name]; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  focus() { document.activeElement = this; }
  select() { document.selectedElement = this; }
  remove() { document.body.children = document.body.children.filter((child) => child !== this); }
}

const elements = new Map();
function get(id) {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
}

globalThis.document = {
  body: new Element(),
  getElementById: get,
  createElement: () => new Element(),
  createTextNode: (textContent) => ({ textContent }),
  querySelectorAll: () => [],
  addEventListener() {},
};
const preference = "inquiryLoop.showToolCalls";
const stored = new Map([[preference, "false"]]);
globalThis.localStorage = { getItem: (key) => stored.get(key), setItem: (key, value) => stored.set(key, value) };
globalThis.sessionStorage = { setItem() {}, removeItem() {} };
if (!globalThis.crypto) globalThis.crypto = webcrypto;
globalThis.fetch = async () => ({ ok: false });

const source = await readFile(new URL("../inquiry_loop/web/static/app.js", import.meta.url), "utf8");
const moduleUrl = "data:text/javascript;base64," + Buffer.from(source + "\nexport { send, showEvent, render };").toString("base64");
const { send, showEvent, render } = await import(moduleUrl);
const checkbox = get("show-tool-calls");
const results = get("results");
const thinking = get("thinking-status");
const imageObservation = {path: "example.png", mime_type: "image/png", data_base64: "iVBORw0KGgo=",
                          width: 64, height: 64, format: "png", size_bytes: 1024};
results.replaceChildren();
showEvent({kind: "tool_result", payload: {name: "read_file_image", observation: imageObservation}});
const preview = results.children[0];
assert.equal(preview.className, "result tool-call");
assert.equal(preview.children[1].children[0].src, "data:image/png;base64,iVBORw0KGgo=");
assert.equal(preview.children[1].children[0].alt, "example.png");
assert.equal(preview.children[2].children[1].textContent, "Dimensions: 64×64");
showEvent({kind: "tool_result", payload: {
  name: "read_file_image", observation: {...imageObservation, mime_type: "image/svg+xml"},
}});
assert.equal(results.children[1].children.length, 2);
results.replaceChildren();
assert.equal(checkbox.checked, false);
assert.equal(results.classList.has("hide-tool-calls"), true);

showEvent({ kind: "request", payload: { text: "Research question" } });
assert.equal(thinking.hidden, false);
showEvent({ kind: "tool_started", payload: { call: { name: "list_dir" } } });
showEvent({ kind: "tool_result", payload: { name: "list_dir" } });
showEvent({ kind: "source_links_filtered", payload: { message: "Skipped 1 unavailable research source." } });
showEvent({ kind: "evidence_check", payload: {} });
showEvent({ kind: "research_followup", payload: { status: "started" } });
showEvent({ kind: "notice", payload: { message: "Other activity" } });
assert.equal(thinking.hidden, false);
const verdict = "Jev evidence check (shadow) — partial (96%, jev-test)";
const responseText = "Research answer [S1].\n\nSources\n\n- [S1](<https://example.test/source>)";
showEvent({
  kind: "outcome",
  payload: { status: "completed", answer: responseText, evidence_checks: [verdict], timing: "1s", token_summary: "generated 15" },
});
assert.deepEqual(results.children.map((entry) => entry.classList.has("tool-call")),
                 [true, true, true, true, true, false, false, false]);
assert.equal(results.children.at(-2).textContent, "generated 15");
assert.equal(thinking.hidden, true);
const answer = get("thread").children.at(-1);
assert.equal(answer.children[2].children[0].textContent, verdict);
assert.equal(get("thread").children[0].children[0].children.length, 1);
const [copyFeedback, copyButton] = answer.children[0].children[1].children;
assert.equal(copyButton["aria-label"], "Copy response");

let clipboard;
Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
  clipboard: { writeText: async (text) => { clipboard = text; } },
} });
await copyButton.onclick();
assert.equal(clipboard, responseText);
assert.equal(copyFeedback.textContent, "Copied");

delete navigator.clipboard;
document.activeElement = copyButton;
document.execCommand = (command) => {
  assert.equal(command, "copy");
  clipboard = document.selectedElement.value;
  return true;
};
await copyButton.onclick();
assert.equal(clipboard, responseText);
assert.equal(copyFeedback.textContent, "Copied");
assert.equal(document.activeElement, copyButton);
assert.equal(document.body.children.length, 0);

document.execCommand = () => false;
await copyButton.onclick();
assert.equal(copyFeedback.textContent, "Could not copy");
assert.equal(document.body.children.length, 0);

checkbox.checked = true;
checkbox.listeners.change();
assert.equal(results.classList.has("hide-tool-calls"), false);
assert.equal(stored.get(preference), "true");
assert.equal(results.children.length, 8);

checkbox.checked = false;
checkbox.listeners.change();
assert.equal(results.classList.has("hide-tool-calls"), true);
assert.equal(stored.get(preference), "false");

let finishSubmit;
globalThis.fetch = () => new Promise((resolve) => { finishSubmit = resolve; });
const prompt = send("Question before the server replies");
assert.equal(thinking.hidden, false);
finishSubmit({ ok: false, json: async () => ({ detail: "Server is busy." }) });
await prompt;
assert.equal(thinking.hidden, true);

const command = send("/status");
assert.equal(thinking.hidden, true);
finishSubmit({ ok: false, json: async () => ({ detail: "Server is busy." }) });
await command;

showEvent({ kind: "request", payload: { text: "A request that fails after starting" } });
showEvent({ kind: "tool_recovery", payload: {} });
assert.match(results.children.at(-1).textContent, /one smaller operation/);
for (const message of ["Preparing a working note", "Working note shortened", "Auto-compaction"]) {
  showEvent({kind: "notice", payload: {message, tool_activity: true}});
  assert.equal(results.children.at(-1).classList.has("tool-call"), true);
}
showEvent({kind: "notice", payload: {message: "Working note unavailable"}});
assert.equal(results.children.at(-1).classList.has("tool-call"), false);
const countBeforeRecovery = results.children.length;
showEvent({ kind: "tool_recovery", payload: {notice_sent: true} });
assert.equal(results.children.length, countBeforeRecovery);
assert.equal(results.children.at(-1).classList.has("tool-call"), false);
showEvent({ kind: "answer_recovery", payload: {action: "continue"} });
assert.match(results.children.at(-1).textContent, /Continuing the interrupted answer/);
showEvent({ kind: "answer_recovery", payload: {action: "regenerate"} });
assert.match(results.children.at(-1).textContent, /shorter answer/);
showEvent({ kind: "context_retry", payload: {history_turns_omitted: 1} });
assert.match(results.children.at(-1).textContent, /Retrying without older conversation turns/);
assert.equal(results.children.at(-1).classList.has("tool-call"), false);
showEvent({ kind: "model_token_limit", payload: {
  prompt_tokens: 8300, completion_tokens: null, max_tokens: 2048, context_size: 8192,
} });
const tokenNotice = results.children.at(-1);
assert.equal(tokenNotice.textContent,
             "Token limit reached · Prompt: 8300 · Generated: unavailable · Output limit: 2048 · Context size: 8192");
assert.equal(tokenNotice.classList.has("tool-call"), false);
showEvent({ kind: "model_token_limit", payload: { summary: "generated unknown · output cap 4096" } });
assert.equal(results.children.at(-1).textContent, "Token limit reached · generated unknown · output cap 4096");
assert.equal(results.children.at(-1).classList.has("tool-call"), false);
const beforeOutcome = results.children.length;
showEvent({kind: "outcome", payload: {status: "incomplete", timing: "1s", token_summary: "generated unknown · output cap 4096"}});
assert.equal(results.children.length, beforeOutcome + 1);
assert.equal(results.children.at(-1).textContent, "incomplete · 1s");
showEvent({ kind: "error", payload: { message: "Model failed." } });
assert.equal(thinking.hidden, true);

let eventSource;
globalThis.EventSource = class extends Element {
  constructor(url) {
    super();
    this.url = url;
    eventSource = this;
  }
  close() {}
};
const calls = [];
globalThis.fetch = async (url, options) => {
  calls.push({url, method: options.method});
  return {ok: true, json: async () => ({accepted: true})};
};
await send("A prompt to cancel");
const stop = get("stop-request");
assert.equal(stop.hidden, false);
await stop.onclick();
assert.equal(calls[1].url, eventSource.url.replace(/\/events$/, "/cancel"));
assert.equal(calls[1].method, "POST");
assert.equal(stop.disabled, true);
assert.equal(stop.textContent, "Stopping…");
eventSource.listeners.update({data: JSON.stringify({
  kind: "outcome",
  payload: {status: "interrupted", answer: "", timing: "1s"},
})});
assert.equal(stop.hidden, true);
assert.equal(thinking.hidden, true);
assert.equal(results.children.at(-1).textContent, "Request stopped.");

results.replaceChildren();
for (const rank of [1, 2, 3, 4, 5]) {
  showEvent({
    kind: "search_match",
    payload: {rank, repo: "fixture/model-" + rank, format: "mlx", estimate: "est. VRAM: 4.0 GiB (weights only)"},
  });
}
assert.equal(results.children.length, 5);
for (const [index, card] of results.children.entries()) {
  assert.equal(card.children.length, 2);
  const [label, download] = card.children;
  const repo = "fixture/model-" + (index + 1);
  assert.equal(label.textContent, (index + 1) + ". " + repo + " (mlx) — est. VRAM: 4.0 GiB (weights only)");
  assert.equal(download.textContent, "Download");
  assert.equal(download.dataset.command, "/download '" + repo + "'");
}

results.replaceChildren();
showEvent({
  kind: "variants",
  payload: {
    repo: "fixture/model",
    variants: [
      {filename: "model-Q4.gguf", size_gib: "4.0"},
      {filename: "split/model-Q8-00001-of-00002.gguf", size_gib: null},
    ],
  },
});
const [variantHeading, firstVariant, secondVariant] = results.children;
assert.equal(results.children.length, 3);
assert.equal(variantHeading.textContent, "Choose a GGUF variant for fixture/model");
assert.deepEqual(firstVariant.children.map((element) => element.textContent), ["model-Q4.gguf", "4.0 GiB", "Download"]);
assert.equal(firstVariant.children[2].dataset.command, "/download 'fixture/model' 'model-Q4.gguf'");
assert.deepEqual(secondVariant.children.map((element) => element.textContent),
                 ["split/model-Q8-00001-of-00002.gguf", "Size unknown", "Download"]);
assert.equal(secondVariant.children[2].dataset.command, "/download 'fixture/model' 'split/model-Q8-00001-of-00002.gguf'");

// Finish the cancellation above and exercise the composer and saved-history render.
Element.prototype.querySelector = () => null;
const view = {mode: 'chat', backend: 'openai', accepts_images: true, sessions: [], history: [], evidence: {}};
globalThis.Option = class extends Element {
  constructor(text, value) { super(); this.textContent = text; this.value = value; }
};
const qwen = {...view, backend: "moe", effort_options: ["off", "high"], effort: "high"};
render({...qwen, session: "first"});
assert.equal(get("effort").value, "high");
get("effort").value = "off"; // Unsubmitted change belongs only to this conversation.
render({...qwen, session: "second"});
assert.equal(get("effort").value, "high");
render({...qwen, session: "third", effort: "off"});
assert.equal(get("effort").value, "off");

render({...view, skills_enabled: true, skill_pin: "technical-writing", skill_status: "Pinned skill: technical-writing",
        skills: [{key: "technical-writing", description: "Write", path: "SKILL.md", warnings: []}]});
assert.equal(get("skill-status").textContent, "Pinned skill: technical-writing");
assert.equal(get("skill-choice").value, "technical-writing");
assert.equal(get("skill-pin").hidden, true);
get("message").value = "$tech";
get("message").listeners.input();
const suggestions = get("skill-suggestions");
assert.equal(suggestions.hidden, false);
suggestions.children[0].onclick();
assert.equal(get("message").value, "$technical-writing ");
assert.equal(suggestions.hidden, true);
get("message").value = "";
for (const trust of ["trusted", "untrusted", "manual only"]) {
  render({...view, mode: "code", skills_enabled: true, skills_auto: true,
          skills: [{key: "local", description: "Check", path: "SKILL.md", warnings: [], trust}]});
  get("skill-choice").value = "local";
  get("skill-choice").onchange();
  assert.equal(get("skill-pin").hidden, false);
  assert.equal(get("skill-auto").dataset.command, "/skill manual");
  assert.equal(get("skill-trust").hidden, trust === "manual only");
  if (trust !== "manual only") {
    const action = trust === "trusted" ? "untrust" : "trust";
    assert.equal(get("skill-trust").dataset.command, "/skill '" + action + "' 'local'");
  }
}
const codeSkills = [{key: "local", description: "Check", path: "SKILL.md", warnings: []},
                    {key: "debugging", description: "Debug", path: "SKILL.md", warnings: []}];
render({...view, mode: "code", session: "a", skills_enabled: true, skills: codeSkills, skill_pin: "debugging"});
assert.equal(get("skill-choice").value, "debugging");
render({...view, mode: "code", session: "b", skills_enabled: true, skills: codeSkills, skill_pin: null});
assert.equal(get("skill-choice").value, "");
assert.equal(get("skill-pin").hidden, true);
assert.equal(get("manage-skills").hidden, true);
render({...view, mode: "code", workspace: "/project", skills_enabled: true, skills: codeSkills,
        managed_skills: [{name: "local", disabled: false}],
        skill_change: {token: "abc", examples: true, preview: "+ <script>"}});
assert.equal(get("manage-skills").hidden, false);
for (const managed_skills of [[], [{name: "local", disabled: false}]]) {
  render({...view, mode: "code", workspace: "/project", skills_enabled: true, managed_skills,
          skills: [...codeSkills, {key: "skill-creator", creator: true}],
          skill_change: {token: "abc", examples: true, preview: "+ <script>"}});
  get("skill-choice").value = "local";
  get("manager-action").value = "create";
  const dialog = get("skill-manager");
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
  const box = get("message");
  box.value = "Write a skill";
  box.setSelectionRange = (a, b) => assert.deepEqual([a, b], [box.value.length, box.value.length]);
  box.scrollIntoView = () => {};
  for (let i = 0; i < 2; i++) {
    get("skill-picker").open = true;
    get("manage-skills").onclick();
    assert.equal(get("manager-key").children.length, 0);
    assert.equal(get("manager-key").disabled, true);
    assert.equal(get("manager-key-label").hidden, true);
    assert.equal(get("manager-path-label").hidden, true);
    assert.equal(get("manager-submit").disabled, false);
    get("manager-form").onsubmit({preventDefault() {}});
    assert.equal(dialog.open, false);
    assert.equal(get("skill-picker").open, false);
    assert.equal(document.activeElement, box);
    assert.equal(box.value, "$skill-creator Write a skill");
  }
  box.value = "";
}
const previousFetch = globalThis.fetch;
const skillBuilder = get("skill-builder");
skillBuilder.showModal = () => { skillBuilder.open = true; };
skillBuilder.close = () => { skillBuilder.open = false; };
get("skill-review").showModal = () => { get("skill-review").open = true; };
assert.equal(get("skill-diff").textContent, "+ <script>");
assert.equal(get("review-apply").dataset.command, "/skill 'apply' 'abc'");
get("open-builder").onclick();
assert.equal(get("skill-review").open, true);
get("skill-review").open = false;
render({...view, mode: "code", workspace: "/project", skills_enabled: true, skills: codeSkills,
        managed_skills: [{name: "local", disabled: false}]});
assert.equal(get("open-builder").hidden, false);
get("message").value = "Keep this draft";
get("open-builder").onclick();
assert.equal(get("builder-choice-label").hidden, true);
assert.equal(get("builder-name").value, "");
get("builder-cancel").onclick();
assert.equal(skillBuilder.open, false);
assert.equal(get("message").value, "Keep this draft");
get("open-builder").onclick();
get("builder-action").value = "edit";
get("builder-choice").value = "local";
globalThis.fetch = async url => {
  assert.equal(url, "/api/skill-builder?name=local");
  return {ok: true, json: async () => ({name: "local", instructions: "Original", revision: "v1", activate: "Review patch", skip: "Explain git"})};
};
await get("builder-action").onchange();
assert.equal(get("builder-name").readOnly, true);
assert.equal(get("builder-instructions").value, "Original");
assert.equal(get("builder-activate").value, "Review patch");
assert.equal(get("builder-skip").value, "Explain git");
get("builder-instructions").value = "Updated";
get("builder-form").elements = [];
globalThis.fetch = async () => ({ok: false, json: async () => ({detail: "Try again"})});
await get("builder-form").onsubmit({preventDefault() {}});
assert.equal(get("builder-error").textContent, "Try again");
assert.equal(skillBuilder.open, true);
globalThis.fetch = async (url, options) => {
  assert.equal(JSON.parse(options.body).revision, "v1");
  assert.equal(JSON.parse(options.body).instructions, "Updated");
  return {ok: true, json: async () => ({token: "new", preview: "-Original\n+Updated", proposed_definition: "Updated", examples: true, can_export_draft: true, sources: ["tests/check.py"]})};
};
await get("builder-form").onsubmit({preventDefault() {}});
assert.equal(get("skill-review").open, true);
assert.equal(get("skill-proposal").hidden, false);
assert.equal(get("proposed-definition").textContent, "Updated");
assert.equal(get("skill-check").hidden, false);
render({...view, mode: "code", workspace: "/project", skills_enabled: true, skills: codeSkills,
        managed_skills: [{name: "local", disabled: false}],
        skill_change: {token: "new", preview: "-Original\n+Updated", proposed_definition: "Updated", examples: true, sources: ["tests/check.py"],
                       can_validate: true, can_export_draft: true},
        skill_validation: {summary: "tests/check.py", report: {checks: [{status: "Failed", environment: "docker", source: 1}]}}});
assert.equal(get("review-validate").hidden, false);
assert.equal(get("validation-panel").hidden, false);
assert.equal(get("review-repair").hidden, false);
assert.equal(get("validation-counts").children[0].textContent, "1 Failed");
assert.equal(JSON.parse(get("validation-json").value).checks[0].status, "Failed");
assert.equal(get("skill-check").dataset.token, "new");
assert.equal(get("check-source").children[0].value, "tests/check.py");
assert.equal(get("draft-export").hidden, false);
assert.equal(get("draft-export").dataset.token, "new");
assert.equal(get("skill-diff").textContent, "-Original\n+Updated");
assert.equal(get("proposed-definition").textContent, "Updated");
assert.equal(get("message").value, "Keep this draft");
get("message").value = "";
globalThis.fetch = previousFetch;
get("manager-action").value = "disable";
get("manager-action").onchange();
assert.equal(get("manager-key").children[0].textContent, "local");
assert.equal(get("manager-path").disabled, true);
assert.equal(get("review-skill").hidden, false);
assert.equal(get("skill-diff").textContent, "-Original\n+Updated");
assert.equal(get("proposed-definition").textContent, "Updated");
assert.equal(get("review-apply").dataset.command, "/skill 'apply' 'new'");
assert.equal(get("review-test").hidden, false);
render(view);
assert.equal(get("review-skill").hidden, true);
assert.equal(get("gmail-controls").hidden, true);
render({...view, connectors: [{name: "gmail", state: "unconfigured"}]});
assert.equal(get("gmail-controls").hidden, false);
assert.equal(get("gmail-connect").hidden, false);
assert.equal(get("gmail-revoke").hidden, true);
render({...view, connectors: [{name: "gmail", state: "enabled", account: "me@example.com"}]});
assert.equal(get("gmail-account").textContent, "me@example.com · Read only");
assert.equal(get("gmail-connect").hidden, true);
assert.equal(get("gmail-disconnect").hidden, false);
assert.equal(get("gmail-refresh").hidden, false);
assert.equal(get("gmail-revoke").hidden, false);
const getState = async () => ({ok: true, json: async () => ({state: view})});
globalThis.fetch = getState;
await eventSource.listeners.done();
render({...view, tracing: true, session: "saved", compact_through: 2});
assert.equal(get("compact-context").hidden, false);
assert.equal(get("undo-compact").hidden, false);
render({...view, tracing: true, session: "saved", compact_through: 0});
assert.equal(get("undo-compact").hidden, true);
render({...view, tracing: true, session: "saved", mode: "research"});
assert.equal(get("compact-context").hidden, true);
render(view);
assert.equal(get("compact-context").hidden, true);
for (const label of ["On", "Budget only", "Off", "Invalid settings"]) {
  render({...view, recovery: {label, detail: "Policy details"}});
  assert.equal(get("token-recovery").hidden, false);
  assert.equal(get("token-recovery").textContent, "Token recovery: " + label);
  assert.equal(get("token-recovery").title, "Policy details");
}
const picture = 'data:image/png;base64,iVBORw0KGgo=';
const screenshot = {name: 'screen.png', type: 'image/png', size: 8};
globalThis.FileReader = class {
  readAsDataURL(file) { assert.equal(file, screenshot); this.result = picture; this.onload(); }
};
const input = get('image-picker');
input.files = [screenshot];
input.onchange();
assert.equal(get('attachment-preview').src, picture);
get('remove-image').onclick();
assert.equal(get('attachment').hidden, true);
const draft = get('message');
const submitDraft = () => get('composer').listeners.submit({preventDefault() {}});
draft.listeners.paste({clipboardData: {files: [screenshot]}, preventDefault() {}});
assert.equal(get('attachment').hidden, false);
draft.value = 'Describe this';
let storedPending;
globalThis.sessionStorage.setItem = (_, value) => { storedPending = value; };
globalThis.fetch = async () => ({ok: false, json: async () => ({detail: 'Busy'})});
await submitDraft();
assert.equal(draft.value, 'Describe this');
assert.equal(get('attachment-preview').src, picture);
let submitted;
globalThis.fetch = async (url, options) => {
  assert.equal(url, '/api/commands');
  submitted = JSON.parse(options.body);
  return {ok: true};
};
await submitDraft();
assert.equal(submitted.image, picture);
assert.equal(submitted.text, 'Describe this');
assert.equal(storedPending.includes(picture), false);
assert.equal(get('attachment').hidden, true);
assert.equal(draft.value, '');
showEvent({kind: 'request', payload: submitted});
assert.equal(get('thread').children.at(-1).children.at(-1).src, picture);
view.history = [{role: 'user', content: submitted.text, image: picture}];
globalThis.fetch = getState;
await eventSource.listeners.done();
assert.equal(get('thread').children[0].children.at(-1).src, picture);

// Session deletion must work in webviews without native window.confirm support.
const dialog = get("delete-session");
dialog.showModal = () => { dialog.open = true; };
function dismiss(value) {
  assert.equal(dialog.open, true);
  if (value !== undefined) dialog.returnValue = value;
  dialog.open = false;
  dialog.onclose();
}
const deletes = [];
function deleteRequest(text) {
  globalThis.fetch = async (url, options) => {
    assert.equal(url, "/api/commands");
    deletes.push(JSON.parse(options.body));
    return {ok: true};
  };
  return send(text);
}
render({...view, sessions: [{id: "ab1234567890", title: "Sample conversation"}]});
const singleDelete = get("sessions").children[0].children[1].children[2].dataset.command;
const allDelete = "/session delete all";
const cancelled = deleteRequest(singleDelete);
assert.match(get("delete-description").textContent, /Sample conversation/);
dismiss("cancel");
await cancelled;
assert.equal(deletes.length, 0);

const accepted = deleteRequest(singleDelete);
dismiss("delete");
await accepted;
assert.equal(deletes.length, 1);
assert.equal(deletes[0].text, singleDelete);
assert.equal(deletes[0].confirm_delete, true);
globalThis.fetch = getState;
await eventSource.listeners.done();

const escaped = deleteRequest(allDelete);
assert.match(get("delete-heading").textContent, /all saved sessions/);
dismiss(); // Escape after an earlier confirmation must not reuse "delete".
await escaped;
assert.equal(deletes.length, 1);

const allAccepted = deleteRequest(allDelete);
dismiss("delete");
await allAccepted;
assert.equal(deletes.length, 2);
assert.equal(deletes[1].text, allDelete);
assert.equal(deletes[1].confirm_delete, true);

globalThis.fetch = getState;
await eventSource.listeners.done();
render({...view, mode: "code", workspace: "/project", skills_enabled: true,
        skills: [{key: "skill-creator", creator: true}]});
get("open-builder").onclick();
get("builder-name").value = "python-review";
get("builder-description").value = "Review Python";
get("builder-instructions").value = "Inspect the diff";
get("builder-activate").value = "Review my Python diff";
get("message").value = "Unsent";
let buildRequest;
globalThis.fetch = async (url, options) => {
  buildRequest = JSON.parse(options.body);
  return {ok: true};
};
await get("builder-form").onsubmit({preventDefault() {}, submitter: get("builder-generate")});
assert.match(buildRequest.text, /^\$skill-creator Create a new Code-only workspace skill named python-review/);
assert.match(buildRequest.text, /Omit the optional skip example/);
assert.match(buildRequest.text, /Inspect the diff/);
assert.equal(skillBuilder.open, false);
assert.equal(get("message").value, "Unsent");

const nativeDialog = get("native-dialog");
nativeDialog.showModal = () => { nativeDialog.open = true; };
nativeDialog.close = decision => {
  nativeDialog.returnValue = decision;
  nativeDialog.open = false;
  nativeDialog.onclose();
};
let decision;
globalThis.fetch = async (url, options) => {
  assert.match(url, /^\/api\/commands\/[^/]+\/probe$/);
  decision = JSON.parse(options.body);
  return {ok: true};
};
for (const approve of [false, true]) {
  eventSource.listeners.update({data: JSON.stringify({kind: "probe_review", payload: {
    token: "one-time", text: "review source"
  }})});
  assert.equal(nativeDialog.open, true);
  assert.equal(get("native-allow").disabled, false);
  get(approve ? "native-allow" : "native-deny").onclick();
  assert.deepEqual(decision, {token: "one-time", approve});
}
globalThis.fetch = getState;
eventSource.listeners.update({data: JSON.stringify({kind: "native_review", payload: {
  token: "approval", text: "<script>source</script>"
}})});
await eventSource.listeners.done();
assert.equal(nativeDialog.open, true);
assert.equal(get("native-source").textContent, "<script>source</script>");
let approval;
globalThis.fetch = async (url, options) => {
  approval = JSON.parse(options.body);
  return {ok: true};
};
get("native-allow").onclick();
assert.equal(approval.native_token, "approval");
assert.equal(approval.text, "/skill run-native");
