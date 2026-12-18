import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

class Element {
  children = [];
  style = {};
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

const elements = new Map();
function get(id) {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
}
const document = {
  getElementById: get,
  createElement: () => new Element(),
  addEventListener() {},
};
const source = await readFile(new URL("../inquiry_loop/web/static/dashboard.js", import.meta.url), "utf8");
let data = { backend: "strata", live: { state: "idle" }, hardware: { gpu_util: 0 } };
let refresh;
runInNewContext(source, {
  document,
  fetch: async () => ({ ok: true, json: async () => data }),
  setInterval(fn) { refresh = fn; },
});
await new Promise(resolve => setImmediate(resolve));
const titles = () => get("dash-grid").children.map(tile => tile.children[0].textContent);
assert.deepEqual(titles(), ["State", "GPU Load"]);

data = { backend: "llama", engine: { context: 8192, images: false } };
await refresh();
assert.deepEqual(titles(), ["Context Capacity", "Model Input"]);
const tile = name => get("dash-grid").children[titles().indexOf(name)];
data.requests = [{ prompt_tokens: 512, cached_tokens: 384, decode_tok_s: 20, output_tokens: 64,
  prompt_ms: 250, prompt_tok_s: 512, duration_s: 4 }, { decode_tok_s: 19, prompt_tok_s: 450 }];
data.live = { state: "busy", phase: "Generating", active: 1, queued: 0, generated: 15, context_used: 1024 };
data.totals = { peak_context: 1200, prompt_tokens: 900, output_tokens: 400, decode_tok_s: 19.5,
  drafted: 80, accepted: 40 };
await refresh();
assert.equal(tile("Current Output").children[1].textContent, "15 tokens");
assert.equal(tile("Last Decode Speed").children[1].textContent, "20.0 tok/s");
assert.match(tile("Last Decode Speed").children.at(-1).innerHTML, /polyline/);
assert.equal(tile("Last Prefill Speed").children[1].textContent, "512.0 tok/s");
const width = name => tile(name).children[1].children[0].style.width;
assert.equal(width("Live Context"), "12.5%");
assert.equal(width("Draft Acceptance"), "50.0%");
assert.equal(width("Last Prompt Reuse"), "75.0%");
assert.ok(tile("Server Tokens"));
assert.ok(tile("Recent Requests"));
data.live = { state: "idle", active: 0 };
await refresh();
assert.equal(width("Last Context"), "7.0%");
assert.ok(!tile("Current Output"));
assert.ok(!tile("Live Context"));

data = {backend: "moe", engine: {model: "qwen", version: "M11", context: 32768, experts: 6144,
  expert_slots: 6144, expert_precision_counts: {"2":4201,"3":1390,"4":553}},
  hardware: {gpu_util: 55, gpu_temp: 70, gpu_power: 20, mlx_active: 1024, process_footprint: 1048576},
  conversation_cache: {enabled:true, hits:1, misses:1, slots:3, parked:1, bytes:1048576,
    budget_mib:3072, reused_tokens:504, evictions:0},
  live: {state:"reading",phase:"prefill",prompt_read:512,prompt_total:1024,prompt_tokens:1024,cached_tokens:504,generated:0},
  requests:[{prompt_tokens:512,cached_tokens:256,prompt_ms:310,ttft_s:0.31,decode_tok_s:43,output_tokens:12}]};
await refresh();
assert.match(get("dash-subtitle").textContent, /^MoE Engine/);
assert.equal(width("Prompt Progress"),"50.0%");
assert.equal(width("Last Prompt Reuse"),"50.0%");
assert.equal(tile("Time to First Token").children[1].textContent,"310 ms");
for (const name of ["GPU Load","GPU Temp","Power","Process Memory","MLX Memory","Resident Experts",
                    "Conversation Cache","Cache Hits","Live Context","Recent Requests"]) assert.ok(tile(name), name);
assert.match(tile("Resident Experts").children[2].textContent,/3-bit/);
