/**
 * Pure API & SSE transport client for the separated Studio frontend.
 * Resolves the backend origin via:
 *   1. `?api=http://127.0.0.1:8080` URL query param
 *   2. `window.__HARNESS_API_BASE__` (injected by standalone `harness frontend --api-url`)
 *   3. `localStorage.getItem("harness_api_base")`
 *   4. Same-origin `""` default (unified `harness ui`)
 */
export function resolveApiBase() {
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get("api");
  if (fromQuery) return fromQuery.replace(/\/+$/, "");
  if (typeof window.__HARNESS_API_BASE__ === "string" && window.__HARNESS_API_BASE__) {
    return window.__HARNESS_API_BASE__.replace(/\/+$/, "");
  }
  const stored = window.localStorage ? window.localStorage.getItem("harness_api_base") : "";
  return stored ? stored.replace(/\/+$/, "") : "";
}

export function apiUrl(path) {
  const base = resolveApiBase();
  return `${base}${path}`;
}

export async function apiFetch(path, opts = {}) {
  const res = await fetch(apiUrl(path), {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || data.error || res.statusText);
  return data;
}

export function openTraceStream(runId, handlers) {
  const es = new EventSource(apiUrl(`/api/runs/${encodeURIComponent(runId)}/stream`));
  const onEvent = typeof handlers === "function" ? handlers : handlers.onHarnessEvent;
  if (onEvent) {
    es.addEventListener("harness_event", (msg) => onEvent(JSON.parse(msg.data), es));
    es.addEventListener("trace", (msg) => onEvent(JSON.parse(msg.data), es));
  }
  if (handlers && handlers.onReasoningDelta) {
    es.addEventListener("reasoning_delta", (msg) => handlers.onReasoningDelta(JSON.parse(msg.data), es));
  }
  if (handlers && handlers.onTokenDelta) {
    es.addEventListener("token_delta", (msg) => handlers.onTokenDelta(JSON.parse(msg.data), es));
  }
  return es;
}
