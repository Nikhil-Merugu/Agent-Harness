import { apiFetch, openTraceStream, resolveApiBase } from "./api.js";
import {
  escapeHtml,
  renderAttachmentChips,
  renderChatTimeline,
  renderMemoriesList,
  renderSidebarRuns,
  renderXRayPanel,
} from "./render.js";

const state = {
  mode: "supervised",
  catalog: {},
  providers: [],
  tools: {},
  attachments: [],
  mountedDatasets: {},
  workspaceFilesCache: [],
  currentRunId: null,
  currentRun: null,
  events: [],
  liveStream: { turn: 1, thought: "", answer: "" },
  sse: null,
};

function populateModels() {
  const prov = document.getElementById("provider-select").value;
  const catalogSel = document.getElementById("model-select");
  const composerSel = document.getElementById("composer-model-select");
  const models = state.catalog[prov] || [];
  [catalogSel, composerSel].forEach((sel) => {
    sel.innerHTML = "";
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      sel.appendChild(opt);
    });
  });
  const info = state.providers.find((p) => p.provider === prov);
  if (info && info.default_model) {
    catalogSel.value = info.default_model;
    composerSel.value = info.default_model;
  }
  document.getElementById("sidebar-provider-chip").textContent = prov;
}

async function loadProviders() {
  const data = await apiFetch("/api/providers");
  state.catalog = data.model_catalog || {};
  state.providers = data.providers || [];
  if (data.active_provider) {
    document.getElementById("provider-select").value = data.active_provider;
  }
  populateModels();
  const summary = state.providers
    .map((p) => `${p.provider}: ${p.configured ? p.api_key_masked || "local" : "unset"}`)
    .join(" | ");
  document.getElementById("provider-status").textContent = `Active: ${data.active_provider} (${summary})`;
}

async function loadSkillsAgentsTools() {
  const [sk, ag, tl] = await Promise.all([
    apiFetch("/api/skills"),
    apiFetch("/api/agents"),
    apiFetch("/api/tools"),
  ]);
  const skSel = document.getElementById("skill-select");
  skSel.innerHTML = "";
  (sk.skills || []).forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = `${s.name} (${(s.allowed_tools || []).join(", ")})`;
    skSel.appendChild(opt);
  });
  const agSel = document.getElementById("agent-select");
  agSel.innerHTML = `<option value="">(Direct skill run)</option>`;
  (ag.agents || []).forEach((a) => {
    const opt = document.createElement("option");
    opt.value = a.name;
    opt.textContent = `${a.name} -> skill:${a.skill_name}`;
    agSel.appendChild(opt);
  });
  state.tools = {};
  (tl.tools || []).forEach((t) => {
    state.tools[t.name] = t;
  });
}

async function loadRunList() {
  const q = document.getElementById("run-search").value.trim();
  const data = await apiFetch(`/api/runs${q ? `?q=${encodeURIComponent(q)}` : ""}`);
  renderSidebarRuns(data.runs || [], state.currentRunId, selectRun);
}

async function loadMemories() {
  const mtype = document.getElementById("mem0-type-filter").value;
  const q = document.getElementById("mem0-search").value.trim();
  const params = new URLSearchParams();
  if (mtype) params.set("memory_type", mtype);
  if (q) params.set("q", q);
  const data = await apiFetch(`/api/memories?${params.toString()}`);
  renderMemoriesList(data.memories || []);
}

function redrawTimeline() {
  renderChatTimeline({
    events: state.events,
    runInfo: state.currentRun,
    tools: state.tools,
    mode: state.mode,
    liveStream: state.liveStream,
    onDecision: sendDecision,
    onForkStep: prepareFork,
  });
}

function updateRunXRay(runInfo) {
  state.currentRun = runInfo;
  if (runInfo && runInfo.tool_metadata) state.tools = runInfo.tool_metadata;
  const exportBtn = document.getElementById("export-fixture-btn");
  if (exportBtn) {
    const canExport = Boolean(
      runInfo && ["done", "halted_needs_human", "budget_exceeded", "aborted", "failed"].includes(runInfo.status)
    );
    exportBtn.style.display = canExport ? "inline-flex" : "none";
  }
  renderXRayPanel(runInfo);
}

function prepareFork(stepNum) {
  document.getElementById("replay-from-step").value = String(stepNum);
  document.getElementById("xray-drawer").classList.add("open");
  document.getElementById("inspect-run-btn").classList.add("active");
}

function connectStream(runId) {
  if (state.sse) state.sse.close();
  state.events = [];
  state.liveStream = { turn: 1, thought: "", answer: "" };
  const es = openTraceStream(runId, {
    onReasoningDelta: (payload) => {
      const t = payload.turn || 1;
      if (state.liveStream.turn !== t) {
        state.liveStream = { turn: t, thought: "", answer: "" };
      }
      state.liveStream.thought += payload.delta || "";
      redrawTimeline();
    },
    onTokenDelta: (payload) => {
      const t = payload.turn || 1;
      if (state.liveStream.turn !== t) {
        state.liveStream = { turn: t, thought: "", answer: "" };
      }
      state.liveStream.answer += payload.delta || "";
      redrawTimeline();
    },
    onHarnessEvent: async (ev) => {
      state.events.push(ev);
      if (ev.type === "run_finished") {
        const runInfo = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
        updateRunXRay(runInfo);
        redrawTimeline();
        await loadRunList();
      } else {
        redrawTimeline();
      }
    },
  });
  es.addEventListener("error", () => {
    if (state.sse === es) es.close();
  });
  state.sse = es;
}

async function selectRun(runId) {
  state.currentRunId = runId;
  const runInfo = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
  updateRunXRay(runInfo);
  connectStream(runId);
  await loadRunList();
}

async function sendDecision(decision) {
  if (!state.currentRunId) return;
  const payload = { decision };
  if (decision === "edit") {
    payload.edited_args = JSON.parse(document.getElementById("pending-args-editor").value);
  }
  const res = await apiFetch(`/api/runs/${encodeURIComponent(state.currentRunId)}/resume`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  updateRunXRay(res);
  connectStream(state.currentRunId);
  await loadRunList();
}

async function startNewRun() {
  const taskEl = document.getElementById("run-task");
  const task = taskEl.value.trim();
  if (!task) return;
  const model =
    document.getElementById("custom-model").value.trim() ||
    document.getElementById("composer-model-select").value ||
    document.getElementById("model-select").value;

  const isFollowUp =
    Boolean(state.currentRunId) && Boolean(state.currentRun && state.currentRun.status === "done");
  const endpoint = isFollowUp
    ? `/api/runs/${encodeURIComponent(state.currentRunId)}/turn`
    : "/api/runs";

  const res = await apiFetch(endpoint, {
    method: "POST",
    body: JSON.stringify({
      task,
      mode: state.mode,
      skill_name: document.getElementById("skill-select").value || null,
      agent_name: document.getElementById("agent-select").value || null,
      provider: document.getElementById("provider-select").value,
      model: model || null,
      attachments: state.attachments,
    }),
  });
  taskEl.value = "";
  state.currentRunId = res.run_id;
  updateRunXRay(res);
  connectStream(res.run_id);
  await loadRunList();
}

// Sidebar / X-Ray / Modal Toggles
const sidebar = document.getElementById("left-sidebar");
const expandBtn = document.getElementById("expand-sidebar-btn");
document.getElementById("collapse-sidebar-btn").addEventListener("click", () => {
  sidebar.classList.add("collapsed");
  expandBtn.style.display = "inline-flex";
});
expandBtn.addEventListener("click", () => {
  sidebar.classList.toggle("collapsed");
  expandBtn.style.display = sidebar.classList.contains("collapsed") ? "inline-flex" : "none";
});

const xray = document.getElementById("xray-drawer");
const inspectBtn = document.getElementById("inspect-run-btn");
inspectBtn.addEventListener("click", () => {
  xray.classList.toggle("open");
  inspectBtn.classList.toggle("active", xray.classList.contains("open"));
});
document.getElementById("close-xray-btn").addEventListener("click", () => {
  xray.classList.remove("open");
  inspectBtn.classList.remove("active");
});

const modal = document.getElementById("settings-modal");
document.getElementById("open-settings-btn").addEventListener("click", async () => {
  document.getElementById("backend-url-input").value = resolveApiBase();
  modal.classList.add("open");
  await loadMemories();
});
document.getElementById("close-settings-btn").addEventListener("click", () => modal.classList.remove("open"));
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    document.getElementById("tab-byok").style.display = tab === "byok" ? "flex" : "none";
    document.getElementById("tab-mem0").style.display = tab === "mem0" ? "flex" : "none";
  });
});

document.getElementById("save-backend-url-btn").addEventListener("click", async () => {
  const val = document.getElementById("backend-url-input").value.trim().replace(/\/+$/, "");
  if (val) window.localStorage.setItem("harness_api_base", val);
  else window.localStorage.removeItem("harness_api_base");
  await Promise.all([loadProviders(), loadSkillsAgentsTools(), loadRunList()]);
});

document.querySelectorAll(".mode-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.mode = pill.dataset.mode;
  });
});

document.getElementById("run-task").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    startNewRun();
  }
});
document.getElementById("start-run-btn").addEventListener("click", startNewRun);

document.getElementById("new-run-btn").addEventListener("click", () => {
  if (state.sse) state.sse.close();
  state.currentRunId = null;
  state.currentRun = null;
  state.events = [];
  document.getElementById("thread-title").textContent = "New Guarded Session";
  document.getElementById("thread-status-badge").style.display = "none";
  document.getElementById("thread-taint-badge").style.display = "none";
  const exportBtn = document.getElementById("export-fixture-btn");
  if (exportBtn) exportBtn.style.display = "none";
  const exportOut = document.getElementById("fixture-export-output");
  if (exportOut) exportOut.textContent = "Export any completed or halted chat thread to YAML for harness eval.";
  document.getElementById("run-status").textContent = "Ready.";
  document.getElementById("chat-stream").innerHTML = `
    <div class="empty-state" id="empty-state">
      <h2>Deterministic Agent Harness</h2>
      <p>Choose a mode, optionally attach workspace files, and run a guarded session.</p>
    </div>
  `;
  document.getElementById("run-task").focus();
  loadRunList();
});

document.querySelectorAll(".starter-card").forEach((card) => {
  card.addEventListener("click", () => {
    document.getElementById("run-task").value = card.dataset.prompt || "";
    if (card.dataset.skill) document.getElementById("skill-select").value = card.dataset.skill;
    startNewRun();
  });
});

const attachPopover = document.getElementById("attach-popover");
const mentionPopover = document.getElementById("mention-popover");
const composerPill = document.getElementById("composer-pill");
const taskInput = document.getElementById("run-task");

function syncChips() {
  renderAttachmentChips(
    state.attachments,
    (path) => {
      state.attachments = state.attachments.filter((p) => p !== path);
      syncChips();
    },
    state.mountedDatasets
  );
}

async function mountWorkspaceTarget(pathStr) {
  const res = await apiFetch("/api/workspace/mount", {
    method: "POST",
    body: JSON.stringify({ paths: [pathStr] }),
  });
  (res.mounted_datasets || []).forEach((ds) => {
    state.mountedDatasets[ds.source_path] = ds;
  });
  if (!state.attachments.includes(pathStr)) state.attachments.push(pathStr);
  syncChips();
  return res;
}

async function refreshWorkspaceFiles() {
  const data = await apiFetch("/api/workspace/files");
  state.workspaceFilesCache = data.files || [];
  return state.workspaceFilesCache;
}

function uint8ToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

async function uploadBrowserFile(file, relPath) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const res = await apiFetch("/api/workspace/upload", {
    method: "POST",
    body: JSON.stringify({
      filename: relPath || file.name,
      content_b64: uint8ToBase64(buf),
    }),
  });
  (res.mounted_datasets || []).forEach((ds) => {
    state.mountedDatasets[ds.source_path] = ds;
  });
  if (res.uploaded_path && !state.attachments.includes(res.uploaded_path)) {
    state.attachments.push(res.uploaded_path);
  }
  syncChips();
  return res;
}

async function collectDroppedEntry(entry, prefix = "") {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
    await uploadBrowserFile(file, prefix ? `${prefix}/${file.name}` : file.name);
    return;
  }
  if (entry.isDirectory) {
    const reader = entry.createReader();
    const entries = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    const subPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    for (const child of entries) {
      await collectDroppedEntry(child, subPrefix);
    }
  }
}

composerPill.addEventListener("dragover", (e) => {
  e.preventDefault();
  composerPill.classList.add("drag-over");
});
composerPill.addEventListener("dragleave", () => {
  composerPill.classList.remove("drag-over");
});
composerPill.addEventListener("drop", async (e) => {
  e.preventDefault();
  composerPill.classList.remove("drag-over");
  const dt = e.dataTransfer;
  if (!dt) return;
  document.getElementById("run-status").textContent = "Mounting dropped file(s)/folder...";
  try {
    if (dt.items && dt.items.length && typeof dt.items[0].webkitGetAsEntry === "function") {
      for (const item of dt.items) {
        const entry = item.webkitGetAsEntry();
        if (entry) await collectDroppedEntry(entry);
      }
    } else if (dt.files && dt.files.length) {
      for (const f of dt.files) {
        await uploadBrowserFile(f, f.name);
      }
    }
    await refreshWorkspaceFiles();
    document.getElementById("run-status").textContent = "Dataset/file mounted into sandbox.";
  } catch (err) {
    document.getElementById("run-status").textContent = `Mount error: ${err.message}`;
  }
});

// `@mention` autocomplete inside the prompt textarea
taskInput.addEventListener("input", async () => {
  const pos = taskInput.selectionStart || 0;
  const before = taskInput.value.slice(0, pos);
  const match = before.match(/(?:^|\s)@([A-Za-z0-9_./\\-]*)$/);
  if (!match) {
    mentionPopover.classList.remove("open");
    return;
  }
  const needle = match[1].toLowerCase();
  const files = state.workspaceFilesCache.length ? state.workspaceFilesCache : await refreshWorkspaceFiles();
  const hits = files.filter((f) => f.path.toLowerCase().includes(needle)).slice(0, 12);
  if (!hits.length) {
    mentionPopover.classList.remove("open");
    return;
  }
  mentionPopover.innerHTML = hits
    .map(
      (f) =>
        `<div class="attach-item" data-path="${escapeHtml(f.path)}"><span>@${escapeHtml(f.path)}</span><span class="status-line">${f.size_bytes}B</span></div>`
    )
    .join("");
  mentionPopover.querySelectorAll(".attach-item").forEach((el) => {
    el.addEventListener("click", async () => {
      const p = el.dataset.path;
      const startAt = before.lastIndexOf("@");
      taskInput.value = `${taskInput.value.slice(0, startAt)}@${p} ${taskInput.value.slice(pos)}`;
      mentionPopover.classList.remove("open");
      taskInput.focus();
      await mountWorkspaceTarget(p);
    });
  });
  mentionPopover.classList.add("open");
});

document.getElementById("attach-file-btn").addEventListener("click", async () => {
  if (attachPopover.classList.contains("open")) {
    attachPopover.classList.remove("open");
    return;
  }
  const files = await refreshWorkspaceFiles();
  attachPopover.innerHTML = `
    <div class="attach-item" id="browse-local-file-btn" style="border-bottom:1px solid #243046;margin-bottom:4px;">
      <span><strong>+ Upload / Drop CSV, Parquet, DuckDB...</strong></span>
    </div>
    ${
      files.length
        ? files
            .map(
              (f) =>
                `<div class="attach-item ws-pick-item" data-path="${escapeHtml(f.path)}"><span>${escapeHtml(f.path)}</span><span class="status-line">${f.size_bytes}B</span></div>`
            )
            .join("")
        : `<div class="status-line" style="padding:6px;">No workspace files found.</div>`
    }`;
  document.getElementById("browse-local-file-btn").addEventListener("click", () => {
    attachPopover.classList.remove("open");
    document.getElementById("dataset-file-input").click();
  });
  attachPopover.querySelectorAll(".ws-pick-item").forEach((el) => {
    el.addEventListener("click", async () => {
      const p = el.dataset.path;
      if (p) await mountWorkspaceTarget(p);
      attachPopover.classList.remove("open");
    });
  });
  attachPopover.classList.add("open");
});

document.getElementById("dataset-file-input").addEventListener("change", async (e) => {
  for (const f of e.target.files || []) {
    await uploadBrowserFile(f, f.name);
  }
  await refreshWorkspaceFiles();
  e.target.value = "";
});

document.getElementById("provider-select").addEventListener("change", populateModels);
document.getElementById("refresh-providers-btn").addEventListener("click", loadProviders);
document.getElementById("save-provider-btn").addEventListener("click", async () => {
  const provider = document.getElementById("provider-select").value;
  const model =
    document.getElementById("custom-model").value.trim() || document.getElementById("model-select").value;
  const apiKey = document.getElementById("api-key").value.trim() || null;
  const baseUrl = document.getElementById("base-url").value.trim() || null;
  await apiFetch("/api/providers", {
    method: "POST",
    body: JSON.stringify({ provider, api_key: apiKey, base_url: baseUrl, default_model: model, set_active: true }),
  });
  document.getElementById("api-key").value = "";
  await loadProviders();
});

document.getElementById("run-search").addEventListener("input", () => loadRunList().catch(() => {}));
document.getElementById("mem0-type-filter").addEventListener("change", () => loadMemories().catch(() => {}));
document.getElementById("mem0-search").addEventListener("input", () => loadMemories().catch(() => {}));
document.getElementById("refresh-mem0-btn").addEventListener("click", () => loadMemories().catch(() => {}));
document.getElementById("mem0-add-btn").addEventListener("click", async () => {
  const content = document.getElementById("mem0-add-text").value.trim();
  if (!content) return;
  await apiFetch("/api/memories", {
    method: "POST",
    body: JSON.stringify({
      content,
      memory_type: document.getElementById("mem0-add-type").value,
    }),
  });
  document.getElementById("mem0-add-text").value = "";
  await loadMemories();
});

async function exportCurrentRunAsFixture(useCustomFields = false) {
  if (!state.currentRunId) return;
  const payload = {};
  if (useCustomFields) {
    const fid = document.getElementById("export-fixture-id").value.trim();
    const cat = document.getElementById("export-fixture-category").value;
    if (fid) payload.fixture_id = fid;
    if (cat) payload.category = cat;
  }
  document.getElementById("run-status").textContent = "Exporting regression fixture...";
  try {
    const res = await apiFetch(
      `/api/runs/${encodeURIComponent(state.currentRunId)}/export-fixture`,
      { method: "POST", body: JSON.stringify(payload) }
    );
    document.getElementById("run-status").textContent = `Saved fixture: ${res.path}`;
    const outEl = document.getElementById("fixture-export-output");
    if (outEl) outEl.textContent = `# ${res.path}\n${res.yaml}`;
  } catch (err) {
    document.getElementById("run-status").textContent = `Export failed: ${err.message}`;
  }
}

document.getElementById("export-fixture-btn").addEventListener("click", () => {
  exportCurrentRunAsFixture(false);
});
document.getElementById("xray-export-fixture-btn").addEventListener("click", () => {
  exportCurrentRunAsFixture(true);
});

document.getElementById("run-replay-btn").addEventListener("click", async () => {
  const runId = document.getElementById("replay-run-id").value.trim();
  const fromStep = Number(document.getElementById("replay-from-step").value || 0);
  if (!runId) return;
  const res = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/replay?from_step=${fromStep}`);
  document.getElementById("replay-output").textContent = JSON.stringify(res, null, 2);
});

document.getElementById("fork-replay-btn").addEventListener("click", async () => {
  const runId = document.getElementById("replay-run-id").value.trim();
  const fromStep = Number(document.getElementById("replay-from-step").value || 0);
  if (!runId) return;
  const taskOv = document.getElementById("fork-task-input").value.trim() || null;
  const argsRaw = document.getElementById("fork-edited-args").value.trim();
  const body = { from_step: fromStep, mode: state.mode };
  if (taskOv) body.task = taskOv;
  if (argsRaw) body.edited_args = JSON.parse(argsRaw);
  const forked = await apiFetch(`/api/runs/${encodeURIComponent(runId)}/fork`, {
    method: "POST",
    body: JSON.stringify(body),
  });
  document.getElementById("replay-output").textContent = JSON.stringify(forked, null, 2);
  state.currentRunId = forked.run_id;
  updateRunXRay(forked);
  connectStream(forked.run_id);
  await loadRunList();
});

// Boot
loadProviders().catch((e) => {
  document.getElementById("provider-status").textContent = e.message;
});
loadSkillsAgentsTools().catch((e) => {
  document.getElementById("run-status").textContent = e.message;
});
loadRunList().catch(() => {});
