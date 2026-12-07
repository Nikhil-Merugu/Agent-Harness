/**
 * Pure DOM rendering helpers for the DeepSeek-style Studio UI.
 */
export function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function parseThinkContent(text) {
  const m = String(text || "").match(/<think>([\s\S]*?)<\/think>([\s\S]*)/);
  if (!m) return { thought: "", answer: String(text || "").trim() };
  return { thought: m[1].trim(), answer: m[2].trim() };
}

export function renderSidebarRuns(runs, currentRunId, onSelectRun) {
  const listEl = document.getElementById("sidebar-run-list");
  if (!runs.length) {
    listEl.innerHTML = `<div class="status-line" style="padding:8px;">No matching trace runs found.</div>`;
    return;
  }
  listEl.innerHTML = runs
    .map((r) => {
      const activeCls = r.run_id === currentRunId ? "active" : "";
      const badgeCls = escapeHtml(r.status);
      const forkTag = r.forked_from_run_id ? " &middot; fork" : "";
      const turnTag = r.turn && r.turn > 1 ? ` &middot; ${r.turn}T` : "";
      return `
        <button class="run-item ${activeCls}" data-run-id="${escapeHtml(r.run_id)}">
          <div class="run-item-title">${escapeHtml(r.task)}</div>
          <div class="run-item-meta">
            <span>${escapeHtml(r.run_id)}${turnTag}${forkTag}</span>
            <span class="badge ${badgeCls}">${escapeHtml(r.status)}</span>
          </div>
        </button>`;
    })
    .join("");
  listEl.querySelectorAll(".run-item").forEach((btn) => {
    btn.addEventListener("click", () => onSelectRun(btn.dataset.runId));
  });
}

export function renderMemoriesList(items) {
  const list = document.getElementById("mem0-list");
  if (!items.length) {
    list.innerHTML = `<div class="status-line">No memories recorded for this filter.</div>`;
    return;
  }
  list.innerHTML = items
    .map(
      (m) => `
        <div class="mem-card">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span class="badge pure">${escapeHtml(m.memory_type)}</span>
            <span class="status-line">${escapeHtml(m.source || "")}</span>
          </div>
          <div>${escapeHtml(m.content)}</div>
        </div>`
    )
    .join("");
}

export function renderXRayPanel(runInfo) {
  if (!runInfo) return;
  document.getElementById("thread-title").textContent = runInfo.task || runInfo.run_id;
  const stBadge = document.getElementById("thread-status-badge");
  stBadge.style.display = "inline-flex";
  stBadge.className = `badge ${escapeHtml(runInfo.status)}`;
  stBadge.textContent = runInfo.status;
  document.getElementById("thread-taint-badge").style.display = runInfo.is_tainted ? "inline-flex" : "none";
  const turnLabel = runInfo.turn && runInfo.turn > 1 ? `Turn ${runInfo.turn} · ` : "";
  document.getElementById("run-status").textContent = `${turnLabel}${runInfo.run_id} · ${runInfo.status}`;
  document.getElementById("replay-run-id").value = runInfo.run_id;

  const b = runInfo.budgets || {};
  const setGauge = (lblId, barId, used, maxVal) => {
    const cap = Math.max(1, Number(maxVal || 1));
    const pct = Math.min(100, Math.round((Number(used || 0) / cap) * 100));
    document.getElementById(lblId).textContent = `${used ?? 0} / ${cap}`;
    document.getElementById(barId).style.width = `${pct}%`;
  };
  setGauge("g-steps-lbl", "g-steps-bar", runInfo.steps, b.max_steps || 25);
  setGauge("g-calls-lbl", "g-calls-bar", runInfo.tool_calls, b.max_tool_calls || 20);
  setGauge("g-tokens-lbl", "g-tokens-bar", runInfo.total_tokens, b.max_tokens || 100000);
  setGauge("g-wall-lbl", "g-wall-bar", Math.round(runInfo.elapsed_ms || 0), b.max_wall_time_ms || 120000);

  document.getElementById("xray-state-hash").textContent = (runInfo.state_hash || "-").slice(0, 16);
  document.getElementById("xray-state-json").textContent = JSON.stringify(runInfo.state || {}, null, 2);
  const diffs = runInfo.state_diffs || [];
  document.getElementById("xray-state-diffs").textContent = diffs.length
    ? diffs.map((d) => `Step ${d.step} (${d.tool || "-"}): ${JSON.stringify(d.diff)}`).join("\n")
    : "No state mutations recorded yet.";
}

export function renderAttachmentChips(attachments, onRemove, datasetsByPath = {}) {
  const box = document.getElementById("attached-chips");
  box.innerHTML = attachments
    .map((p) => {
      const ds = datasetsByPath[p];
      const schemaMeta = ds
        ? ` · ${escapeHtml(ds.table)} (${(ds.columns || []).length} cols${ds.row_count != null ? `, ${ds.row_count} rows` : ""})`
        : "";
      return `<span class="attached-chip">${escapeHtml(p)}${schemaMeta} <button class="ghost remove-attach-btn" data-path="${escapeHtml(p)}" style="padding:0 3px;">&times;</button></span>`;
    })
    .join("");
  box.querySelectorAll(".remove-attach-btn").forEach((btn) => {
    btn.addEventListener("click", () => onRemove(btn.dataset.path));
  });
}

export function renderChatTimeline({ events, runInfo, tools, mode, liveStream, onDecision, onForkStep }) {
  const container = document.getElementById("chat-stream");
  if (!events.length && !runInfo && !(liveStream && (liveStream.thought || liveStream.answer))) return;

  const started = events.find((e) => e.type === "run_started");
  const initialAttachments =
    (started && started.initial_state && started.initial_state.attached_files) ||
    (runInfo && runInfo.attachments) ||
    [];

  // Split cumulative trace into chronological conversational turns.
  const turnSegments = [
    {
      turn: 1,
      task: (started && started.task) || (runInfo && runInfo.task) || "Guarded Run",
      attachments: initialAttachments,
      stepOffset: 0,
      events: [],
    },
  ];
  let maxGlobalStep = -1;
  for (const ev of events) {
    if (ev.type === "run_started") continue;
    if (ev.type === "guard_verdict" && ev.guard === "turn.continue") {
      let parsedMsg = { turn: turnSegments.length + 1, task: "Follow-up turn" };
      try {
        parsedMsg = JSON.parse((ev.verdict && ev.verdict.message) || "{}");
      } catch (_err) {
        // Fallback to raw message if non-JSON
      }
      turnSegments.push({
        turn: parsedMsg.turn || turnSegments.length + 1,
        task: parsedMsg.task || "Follow-up turn",
        attachments: [],
        stepOffset: maxGlobalStep + 1,
        events: [],
      });
      continue;
    }
    const curSeg = turnSegments[turnSegments.length - 1];
    if (typeof ev.step === "number") {
      maxGlobalStep = Math.max(maxGlobalStep, curSeg.stepOffset + ev.step);
    }
    curSeg.events.push(ev);
  }

  let html = "";
  turnSegments.forEach((seg, segIdx) => {
    const isLastSeg = segIdx === turnSegments.length - 1;
    html += `
      <div class="msg-user">
        <div>${escapeHtml(seg.task)}</div>
        ${seg.attachments.length ? `<div class="attached-chips" style="margin-top:6px;">${seg.attachments.map((f) => `<span class="attached-chip">${escapeHtml(f)}</span>`).join("")}</div>` : ""}
      </div>
      <div class="msg-assistant">
        <div class="assistant-hdr">
          <span><strong>agent-harness</strong> &middot; Turn ${seg.turn} &middot; ${escapeHtml((runInfo && runInfo.mode) || mode)}</span>
          ${segIdx === 0 && runInfo && runInfo.forked_from_run_id ? `<span class="badge pure">forked from ${escapeHtml(runInfo.forked_from_run_id)} @ step ${runInfo.forked_from_step}</span>` : ""}
        </div>
    `;

    const verdictByCall = {};
    const startedByCall = {};
    const finishedByCall = {};
    const blocks = [];

    for (const ev of seg.events) {
      if (ev.type === "model_proposed") {
        blocks.push({ kind: "model", ev, ...parseThinkContent(ev.text) });
      } else if (ev.type === "guard_verdict") {
        const cid = ev.call_id || `step_${ev.step}`;
        if (!verdictByCall[cid]) verdictByCall[cid] = [];
        verdictByCall[cid].push(ev);
        const vkind = ev.verdict && ev.verdict.kind;
        if (!startedByCall[cid] && (vkind === "reject" || vkind === "repair")) {
          blocks.push({ kind: "guard_block", ev });
        }
      } else if (ev.type === "tool_started") {
        startedByCall[ev.call.call_id] = ev;
        blocks.push({ kind: "tool", callId: ev.call.call_id, started: ev });
      } else if (ev.type === "tool_finished") {
        finishedByCall[ev.call_id] = ev;
      }
    }

    const answers = [];
    for (const blk of blocks) {
      if (blk.kind === "model") {
        if (blk.thought) {
          const tok = blk.ev.usage
            ? `${(blk.ev.usage.input_tokens || 0) + (blk.ev.usage.output_tokens || 0)} tok`
            : "";
          html += `
            <details class="think-block" open>
              <summary><span>Thinking Process</span><span class="status-line">${escapeHtml(tok)} &middot; ${Math.round(blk.ev.latency_ms || 0)}ms</span></summary>
              <div class="think-body">${escapeHtml(blk.thought)}</div>
            </details>
          `;
        }
        if (blk.answer) answers.push(blk.answer);
      } else if (blk.kind === "guard_block") {
        const v = blk.ev.verdict || {};
        const isRepair = v.kind === "repair";
        html += `
          <div class="tool-card">
            <div class="tool-card-hdr">
              <div class="tool-left">
                <span class="tool-name">${escapeHtml(blk.ev.guard)}</span>
                <span class="badge ${isRepair ? "halted_needs_human" : "aborted"}">STEP ${seg.stepOffset + blk.ev.step}</span>
              </div>
              <div class="tool-right">
                <span class="verdict-pill ${isRepair ? "verdict-repair" : "verdict-blocked"}">${isRepair ? "REPAIR" : "BLOCKED"}: ${escapeHtml(v.reason || "REJECTED")}</span>
              </div>
            </div>
            <div class="tool-hint ${isRepair ? "" : "err"}">${escapeHtml(v.message || "")}</div>
          </div>
        `;
      } else if (blk.kind === "tool") {
        const stEv = blk.started;
        const globalStep = seg.stepOffset + stEv.step;
        const finEv = finishedByCall[blk.callId];
        const gList = verdictByCall[blk.callId] || [];
        const tMeta = tools[stEv.call.tool] || {};
        const se = tMeta.side_effect || "write";
        const taintedRead = se === "read" && (tMeta.untrusted || (finEv && finEv.is_tainted));

        let vCls = "verdict-ok";
        let vTxt = "RUNNING...";
        let hintText = "";
        if (finEv) {
          if (finEv.cache_hit) {
            vCls = "verdict-cache";
            vTxt = `CACHE HIT (${finEv.latency_ms.toFixed(1)}ms)`;
          } else if (finEv.outcome && finEv.outcome.ok) {
            vCls = "verdict-ok";
            vTxt = `OK in ${finEv.latency_ms.toFixed(1)}ms`;
          } else {
            const reason = (finEv.outcome && finEv.outcome.error && finEv.outcome.error.code) || "ERROR";
            vCls = "verdict-blocked";
            vTxt = `BLOCKED: ${reason}`;
            hintText = (finEv.outcome && finEv.outcome.error && finEv.outcome.error.message) || "";
          }
        } else {
          const haltV = gList.find((g) => g.verdict && g.verdict.kind !== "allow");
          if (haltV) {
            vCls = "verdict-repair";
            vTxt = `GATE: ${haltV.verdict.reason || haltV.verdict.kind}`;
            hintText = haltV.verdict.message || "";
          }
        }

        html += `
          <div class="tool-card">
            <div class="tool-card-hdr">
              <div class="tool-left">
                <span class="tool-name">${escapeHtml(stEv.call.tool)}</span>
                <span class="badge ${escapeHtml(se)}">${escapeHtml(se)}${taintedRead ? " [TAINTED]" : ""}</span>
                <span class="status-line">step ${globalStep}</span>
              </div>
              <div class="tool-right">
                <span class="verdict-pill ${vCls}">${escapeHtml(vTxt)}</span>
                <button class="ghost fork-step-btn" data-step="${globalStep}" style="padding:2px 7px;font-size:0.72rem;">Fork @ ${globalStep}</button>
              </div>
            </div>
            ${hintText ? `<div class="tool-hint ${vCls === "verdict-blocked" ? "err" : ""}">${escapeHtml(hintText)}</div>` : ""}
            <div class="tool-body">
              <div class="status-line">Arguments</div>
              <pre>${escapeHtml(JSON.stringify(stEv.call.args || {}, null, 2))}</pre>
              ${finEv ? `<div class="status-line">Outcome</div><pre>${escapeHtml(JSON.stringify(finEv.outcome, null, 2))}</pre>` : ""}
              ${finEv && finEv.state_diff && Object.keys(finEv.state_diff).length ? `<div class="status-line">State Diff</div><pre>${escapeHtml(JSON.stringify(finEv.state_diff, null, 2))}</pre>` : ""}
            </div>
          </div>
        `;
      }
    }

    if (isLastSeg && runInfo && runInfo.status === "halted_needs_human" && runInfo.pending_call) {
      const p = runInfo.pending_call;
      html += `
        <div class="approval-bubble" id="approval-card">
          <div>
            <strong>HALTED_NEEDS_HUMAN</strong> &mdash; Supervised gate paused before executing
            <code>${escapeHtml(p.tool)}</code>:
          </div>
          <label style="font-size:0.76rem;color:var(--muted);" for="pending-args-editor">Arguments (editable JSON)</label>
          <textarea id="pending-args-editor" rows="3">${escapeHtml(JSON.stringify(p.args || {}, null, 2))}</textarea>
          <div class="approval-actions">
            <button class="ok" id="approve-btn">Approve</button>
            <button class="warn" id="edit-approve-btn">Edit &amp; Run</button>
            <button class="danger" id="deny-btn">Deny &amp; Abort</button>
          </div>
        </div>
      `;
    }

    if (answers.length) {
      html += `<div class="final-answer">${escapeHtml(answers[answers.length - 1])}</div>`;
    } else if (isLastSeg && liveStream && liveStream.turn === seg.turn) {
      const hasThinkBlock = blocks.some((b) => b.kind === "model" && b.thought);
      if (!hasThinkBlock && liveStream.thought) {
        html += `
          <details class="think-block" open>
            <summary><span>Thinking Process (streaming...)</span><span class="status-line">live</span></summary>
            <div class="think-body">${escapeHtml(liveStream.thought)}</div>
          </details>
        `;
      }
      if (liveStream.answer) {
        html += `<div class="final-answer">${escapeHtml(liveStream.answer)}</div>`;
      }
    }

    html += `</div>`;
  });

  container.innerHTML = html;

  container.querySelectorAll(".tool-card-hdr").forEach((hdr) => {
    hdr.addEventListener("click", () => hdr.parentElement.classList.toggle("open"));
  });
  container.querySelectorAll(".fork-step-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      onForkStep(Number(btn.dataset.step));
    });
  });

  const appBtn = document.getElementById("approve-btn");
  if (appBtn) appBtn.addEventListener("click", () => onDecision("approve"));
  const editBtn = document.getElementById("edit-approve-btn");
  if (editBtn) editBtn.addEventListener("click", () => onDecision("edit"));
  const denyBtn = document.getElementById("deny-btn");
  if (denyBtn) denyBtn.addEventListener("click", () => onDecision("deny"));

  const scrollEl = document.getElementById("chat-scroll");
  scrollEl.scrollTop = scrollEl.scrollHeight;
}
