// Thin wrappers around the demo backend's REST API (see demo/DESIGN.md).

async function postJson(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const detail = await resp.json().catch(() => ({}));
    const err = new Error(detail.detail || `${url} -> ${resp.status}`);
    err.status = resp.status;
    throw err;
  }
  return resp.json();
}

export async function getAgents() {
  const resp = await fetch("/api/agents");
  if (!resp.ok) throw new Error(`/api/agents -> ${resp.status}`);
  return resp.json();
}

export async function getState(moves) {
  return postJson("/api/state", { moves });
}

export async function getAgentMove(moves, agent) {
  return postJson("/api/agent_move", { moves, agent });
}

export async function getSolverHint(moves) {
  return postJson("/api/solver", { moves });
}

export async function logGame(record) {
  return postJson("/api/log_game", record);
}
