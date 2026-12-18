const POLL_MS = 3000;
let timer = null;
let polling = false;

// --- Helpers ---

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") e.className = v;
    else if (k === "textContent") e.textContent = v;
    else if (k.startsWith("on")) e[k] = v;
    else e.setAttribute(k, v);
  }
  for (const child of children) {
    if (typeof child === "string") e.append(document.createTextNode(child));
    else if (child) e.append(child);
  }
  return e;
}

function fmtBytes(bytes) {
  if (!bytes || bytes <= 0) return null;
  const gb = bytes / 1073741824;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${(bytes / 1048576).toFixed(0)} MB`;
}

function fmtTime(epoch) {
  if (!epoch) return null;
  return new Date(epoch * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function sparkline(values, width = 100, height = 24) {
  const valid = values.filter(v => v !== null && v !== undefined);
  if (valid.length < 2) return "";
  const max = Math.max(...valid, 1);
  const points = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width;
    const y = height - ((v || 0) / max) * (height - 2) - 1;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg class="spark" width="${width}" height="${height}" aria-hidden="true"><polyline points="${points}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

// --- Tile builders (return null when the engine provides no data for them) ---

function tile(title, valueHtml, detail = "", sparkHtml = "") {
  if (valueHtml === null || valueHtml === undefined || valueHtml === "") return null;
  const t = el("div", { className: "dash-tile" });
  t.append(el("h3", { textContent: title }));
  const val = el("div", { className: "dash-value" });
  if (typeof valueHtml === "string") val.textContent = valueHtml;
  else val.append(valueHtml);
  t.append(val);
  if (detail) t.append(el("div", { className: "dash-detail", textContent: detail }));
  if (sparkHtml) {
    const s = el("div", { className: "dash-spark" });
    s.innerHTML = sparkHtml;
    t.append(s);
  }
  return t;
}

function barTile(title, used, max, unit = "") {
  if (!(max > 0)) return null;
  const pct = Math.min(100, (used / max) * 100);
  const t = el("div", { className: "dash-tile" });
  t.append(el("h3", { textContent: title }));
  const track = el("div", { className: "dash-bar-track" });
  const fill = el("div", { className: "dash-bar-fill" });
  fill.style.width = `${pct.toFixed(1)}%`;
  track.append(fill);
  t.append(track);
  const label = used.toLocaleString() + (unit ? ` ${unit}` : "") + " / " + max.toLocaleString() + (unit ? ` ${unit}` : "");
  t.append(el("div", { className: "dash-detail", textContent: `${label} (${pct.toFixed(0)}%)` }));
  return t;
}

function statusBadge(state, phase) {
  const label = state === "idle" ? "Idle" : (phase || state || "Busy");
  const cls = state === "idle" ? "dash-badge-idle" : "dash-badge-busy";
  return el("span", { className: `dash-badge ${cls}`, textContent: label });
}

function addTile(grid, built) {
  if (built) grid.append(built);
}

function requestTiles(grid, eng, live, totals, requests, moe) {
  const last = requests[0];
  const trend = key => sparkline(requests.map(r => r[key]).filter(Number.isFinite).reverse());
  if (live.generated != null) {
    const detail = [];
    if (live.processed != null) detail.push(`${live.processed.toLocaleString()} processed`);
    if (live.cached_tokens != null) detail.push(`${live.cached_tokens.toLocaleString()} cached`);
    addTile(grid, tile("Current Output", `${live.generated.toLocaleString()} tokens`, detail.join(" · ")));
  }
  if (moe && live.prompt_tokens != null) {
    addTile(grid, barTile("Live Context", live.prompt_tokens + (live.generated || 0), eng.context, "tokens"));
  } else if (live.context_used != null) {
    addTile(grid, barTile("Live Context", live.context_used, eng.context, "tokens"));
  } else if (last?.prompt_tokens != null && last.output_tokens != null) {
    addTile(grid, barTile("Last Context", last.prompt_tokens + last.output_tokens, eng.context, "tokens"));
  } else if (eng.context) {
    addTile(grid, tile("Context Capacity", `${eng.context.toLocaleString()} tokens`));
  }
  for (const [key, label] of [["decode", "Decode"], ["prompt", "Prefill"]]) {
    const field = key + "_tok_s";
    const rate = last?.[field];
    const avg = totals[field];
    const ms = last?.[key + "_ms"];
    if (rate != null || avg != null) {
      const detail = [];
      if (ms != null) detail.push(`${ms.toLocaleString()} ms`);
      if (rate != null && avg != null) detail.push(`avg ${avg.toFixed(1)} tok/s`);
      addTile(grid, tile(`${rate != null ? "Last" : "Average"} ${label} Speed`,
        `${(rate ?? avg).toFixed(1)} tok/s`, detail.join(" · "), trend(field)));
    } else if (ms != null) {
      addTile(grid, tile(`Last ${label} Time`, `${ms.toLocaleString()} ms`, "", trend(key + "_ms")));
    }
  }
  if (last?.cached_tokens != null && last.prompt_tokens > 0) {
    addTile(grid, barTile("Last Prompt Reuse", last.cached_tokens, last.prompt_tokens, "tokens"));
  }
  if (totals.peak_context > 0) {
    addTile(grid, barTile("Peak Context", totals.peak_context, eng.context, "tokens"));
  }
  if (!moe && (totals.prompt_tokens != null || totals.output_tokens != null)) {
    addTile(grid, tile("Server Tokens", `${totals.output_tokens?.toLocaleString() ?? "—"} generated`,
      `${totals.prompt_tokens?.toLocaleString() ?? "—"} prompt tokens processed`));
  }
  if (totals.drafted > 0 && totals.accepted != null) {
    addTile(grid, barTile("Draft Acceptance", totals.accepted, totals.drafted, "tokens"));
  }
  if (eng.max_tokens) {
    const budget = eng.reasoning_budget;
    const detail = budget == null ? "" : `Reasoning budget · ${budget < 0 ? "Unlimited" : budget.toLocaleString()}`;
    addTile(grid, tile("Output Limit", `${eng.max_tokens.toLocaleString()} tokens`, detail));
  }
}

// --- Main render ---

function render(data) {
  const eng = data.engine || {};
  const live = data.live || {};
  const hw = data.hardware || {};
  const staticHw = data.hardware_static || {};
  const totals = data.totals || {};
  const history = data.history || {};
  const requests = (data.requests || []).slice(0, 12);
  const convCache = data.conversation_cache || {};

  // Subtitle
  const subtitle = document.getElementById("dash-subtitle");
  const moe = data.backend === "moe";
  const llama = data.backend === "llama";
  const modelLabel = llama ? eng.model?.split("/").pop() : eng.model;
  const context = eng.context ?? eng.max_context;
  const ctxLabel = context ? `${context.toLocaleString()} token context` : "";
  const engineLabel = eng.version ? `Engine ${eng.version}` : "";
  subtitle.textContent = [moe ? "MoE Engine" : llama ? "llama.cpp" : "Strata", modelLabel, ctxLabel, engineLabel].filter(Boolean).join(" · ");

  const grid = document.getElementById("dash-grid");
  grid.replaceChildren();

  // --- Row 1: State, Speed, Model info ---
  if (live.state || live.phase) {
    const stateTile = el("div", { className: "dash-tile" });
    stateTile.append(el("h3", { textContent: "State" }));
    stateTile.append(statusBadge(live.state, live.phase));
    if ((llama || moe) && live.active != null) {
      const queue = live.queued == null ? "" : ` · ${live.queued} queued`;
      stateTile.append(el("div", { className: "dash-detail", textContent: `${live.active} active${queue}` }));
    } else if (live.queued > 0) stateTile.append(el("div", { className: "dash-detail", textContent: `${live.queued} queued` }));
    grid.append(stateTile);
  }

  if (llama || moe) requestTiles(grid, eng, live, totals, requests, moe);
  if (moe) {
    if (live.state === "reading" && live.prompt_total > 0)
      addTile(grid, barTile("Prompt Progress", live.prompt_read || 0, live.prompt_total, "tokens"));
    const first = live.ttft_s ?? requests[0]?.ttft_s;
    if (Number.isFinite(first)) addTile(grid, tile("Time to First Token", (first * 1000).toFixed(0) + " ms",
      live.ttft_s != null ? "Current request" : "Last request", sparkline(requests.map(r => r.ttft_s).reverse())));
    if (convCache.enabled) {
      addTile(grid, tile("Conversation Cache", `${convCache.parked} / ${convCache.slots} parked`,
        `${(convCache.bytes / 1048576).toFixed(1)} / ${convCache.budget_mib} MiB · ${convCache.evictions} evicted`));
      addTile(grid, tile("Cache Hits", `${convCache.hits} hits · ${convCache.misses} misses`,
        `${convCache.reused_tokens.toLocaleString()} tokens reused`));
    }
    addTile(grid, tile("Process Memory", fmtBytes(hw.process_footprint), "", sparkline(history.process_footprint || [])));
    addTile(grid, tile("MLX Memory", fmtBytes(hw.mlx_active), hw.mlx_peak ? "Peak " + fmtBytes(hw.mlx_peak) : "",
      sparkline(history.mlx_active || [])));
    if (eng.load_s != null) addTile(grid, tile("Model Load", eng.load_s.toFixed(1) + " s"));
    if (totals.errors != null) addTile(grid, tile("Request Outcomes",
      `${totals.errors} errors · ${totals.cancelled} cancelled`, `${totals.rejected} rejected · ${totals.tool_calls} tool calls`));
  }
  if (typeof eng.images === "boolean") {
    addTile(grid, tile("Model Input", eng.images ? "Text and images" : "Text"));
  }
  const rate = hw.tok_s;
  const average = hw.tok_s_mean > 0 ? `avg: ${hw.tok_s_mean.toFixed(1)} tok/s` : "";
  if (Number.isFinite(rate)) {
    addTile(grid, tile("Speed", `${rate.toFixed(1)} tok/s`, average,
      sparkline(history.tok_s || [])));
  }

  // GPU Load
  const gpuUtil = hw.gpu_util != null ? `${hw.gpu_util}%` : null;
  const cores = staticHw.cores ? `${staticHw.cores} cores` : "";
  addTile(grid, tile("GPU Load", gpuUtil, cores, sparkline(history.gpu_util || [])));

  // VRAM / memory used (labelled per engine)
  const vramUsed = fmtBytes(hw.gpu_mem_used);
  const vramTotal = fmtBytes(hw.gpu_mem_total);
  const expertCache = eng.expert_cache_mib ? `cache: ${(eng.expert_cache_mib / 1024).toFixed(1)} GB` : "";
  addTile(grid, tile(moe ? "Metal Memory" : llama ? "Memory Used" : "VRAM",
    vramUsed && vramTotal ? `${vramUsed} / ${vramTotal}` : vramUsed,
    expertCache, sparkline((history.gpu_mem_used || []).map(v => v != null ? v / 1073741824 : null))));

  // CPU
  const cpuVal = hw.cpu != null ? `${hw.cpu}%` : null;
  addTile(grid, tile("CPU", cpuVal, staticHw.cpu_name || "", sparkline(history.cpu || [])));

  // Disk I/O
  const diskR = hw.disk_read_mb != null ? `R: ${hw.disk_read_mb.toFixed(1)} MB/s` : null;
  const diskW = hw.disk_write_mb != null ? `W: ${hw.disk_write_mb.toFixed(1)} MB/s` : "";
  addTile(grid, tile("Disk I/O", diskR, diskW, sparkline(history.disk_read_mb || [])));

  // --- Row 2: Context and experts, RAM ---
  if (!llama && !moe && live.prompt_tokens != null) {
    addTile(grid, barTile("Context Fill", live.prompt_tokens, context, "tokens"));
  } else if (!llama && !moe && context) {
    addTile(grid, tile("Context Capacity", `${context.toLocaleString()} tokens`));
  }


  if ((moe || data.backend === "strata") && eng.experts) {
    const expertsLabel = `${(eng.expert_slots || 0).toLocaleString()} / ${(eng.experts || 0).toLocaleString()}`;
    const expertDetail = eng.expert_cache_mib ? `${(eng.expert_cache_mib / 1024).toFixed(1)} GB in VRAM` : "";
    const counts = Object.entries(eng.expert_precision_counts || {}).map(([bits, n]) => `${bits}-bit ${n.toLocaleString()}`);
    addTile(grid, tile(moe ? "Resident Experts" : "Experts in VRAM", expertsLabel, moe ? counts.join(" · ") : expertDetail));
  }

  const ramUsed = fmtBytes(hw.ram_used);
  const ramTotal = fmtBytes(hw.ram_total);
  addTile(grid, tile("System RAM", ramUsed && ramTotal ? `${ramUsed} / ${ramTotal}` : ramUsed, "",
    sparkline((history.ram_used || []).map(v => v != null ? v / 1073741824 : null))));

  // --- Row 3: Hardware sensors (may be null on Mac) ---
  for (const [key, title, unit] of [
    ["gpu_temp", "GPU Temp", "°C"], ["gpu_power", "Power", "W"], ["gpu_pcie_rx_mb", "PCIe RX", "MB/s"],
  ]) {
    const value = hw[key] ?? history[key]?.at(-1);
    if (Number.isFinite(value)) addTile(grid, tile(title, `${value.toFixed(1)} ${unit}`));
  }

  // GPU name if available
  if (staticHw.gpu_name) {
    addTile(grid, tile("GPU", staticHw.gpu_name,
      staticHw.gpu_vram_total_mib ? `${(staticHw.gpu_vram_total_mib / 1024).toFixed(0)} GB VRAM` : ""));
  }

  // --- Conversation cache (Strata only) ---
  if (data.backend === "strata" && convCache.enabled) {
    const cacheDetail = convCache.budget_mib ? `${(convCache.budget_mib / 1024).toFixed(1)} GB budget` : "";
    const parked = convCache.parked != null ? `, ${convCache.parked} parked` : "";
    addTile(grid, tile("Conversation Cache", convCache.slots ? `${convCache.slots} slots` : "Active", cacheDetail + parked));
  }

  // --- Totals ---
  if (totals.requests) {
    const uptime = totals.since ? `since ${fmtTime(totals.since)}` : "";
    addTile(grid, tile("Session Totals", `${totals.requests} requests`,
      `${(totals.prompt_tokens || 0).toLocaleString()} prompt · ${(totals.output_tokens || 0).toLocaleString()} output tokens · ${uptime}`));
  }

  // --- Recent Requests table (columns adapt to what the engine reports) ---
  if (requests.length) {
    const section = el("div", { className: "dash-tile dash-wide" });
    section.append(el("h3", { textContent: "Recent Requests" }));
    const table = el("table", { className: "dash-table" });
    const thead = el("thead");
    const headerRow = el("tr");
    const showCache = (llama || moe) && requests.some(r => r.cached_tokens != null);
    const showPrefill = (llama || moe) && requests.some(r => r.prompt_ms != null);
    const columns = ["Time", "Status", "Prompt"];
    if (showCache) columns.push("Reused");
    if (showPrefill) columns.push(moe ? "First token" : "Prefill");
    columns.push("Output", "Tok/s", "Duration");
    for (const col of columns) {
      headerRow.append(el("th", { textContent: col }));
    }
    thead.append(headerRow);
    table.append(thead);
    const tbody = el("tbody");
    for (const r of requests) {
      const row = el("tr");
      row.append(el("td", { textContent: fmtTime(r.time) || "—" }));
      row.append(el("td", { textContent: r.finish || "—" }));
      row.append(el("td", { textContent: r.prompt_tokens?.toLocaleString() ?? "—" }));
      if (showCache) row.append(el("td", { textContent: r.cached_tokens?.toLocaleString() ?? "—" }));
      if (showPrefill) row.append(el("td", { textContent: r.prompt_ms != null ? `${r.prompt_ms.toFixed(1)} ms` : "—" }));
      row.append(el("td", { textContent: r.output_tokens?.toLocaleString() ?? "—" }));
      const tps = r.decode_tok_s != null ? r.decode_tok_s
        : (r.output_tokens > 0 && r.duration_s > 0 ? r.output_tokens / r.duration_s : null);
      row.append(el("td", { textContent: tps != null ? tps.toFixed(1) : "—" }));
      row.append(el("td", { textContent: r.duration_s ? `${r.duration_s.toFixed(1)}s` : "—" }));
      tbody.append(row);
    }
    table.append(tbody);
    section.append(table);
    grid.append(section);
  }

  document.getElementById("conn-status").textContent = "Live";
}

// --- Polling ---

async function poll() {
  if (polling) return;
  polling = true;
  try {
    const response = await fetch("/api/dashboard");
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || `HTTP ${response.status}`);
    }
    render(await response.json());
  } catch (error) {
    document.getElementById("conn-status").textContent = "Disconnected";
    document.getElementById("dash-subtitle").textContent = "";
    document.getElementById("dash-grid").replaceChildren(
      el("p", { className: "muted dash-error", textContent: error.message }));
  } finally {
    polling = false;
  }
}

function startPolling() {
  poll();
  timer = setInterval(poll, POLL_MS);
}

function stopPolling() {
  clearInterval(timer);
  timer = null;
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopPolling();
  else startPolling();
});

startPolling();
