// Server-free version of demo/static/js/api.js: same functions, same response
// shapes, but everything is computed in the visitor's own browser.
import { stateOf, randomMove, heuristicMove } from "./rules.js";

const AGENTS = __AGENTS__;

function makeWorker(type) {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const waiting = new Map();
  let nextId = 0;
  const fail = (msg) => { for (const w of waiting.values()) w.reject(new Error(msg)); waiting.clear(); };
  worker.onmessage = ({ data }) => {
    const w = waiting.get(data.id);
    waiting.delete(data.id);
    if (w) data.error ? w.reject(new Error(data.error)) : w.resolve(data.result);
  };
  worker.onerror = (e) => fail(e.message || "worker error");
  return (args) => new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, type, args });
  });
}

const agents = makeWorker("agents");
agents(null).catch(() => {}); // start downloading the networks while the menu is open
let solver = null;
let latestHint = 0;
const getSolver = () => (solver ??= makeWorker("solver"));
document.getElementById("toggle-solver-hint")?.addEventListener("change", (e) => {
  if (e.target.checked) getSolver()(null).catch(() => {});
});

export async function getAgents() { return AGENTS; }
export async function getState(moves) { return stateOf(moves); }

export async function getAgentMove(moves, agent) {
  const t0 = performance.now();
  if (stateOf(moves).result !== null) throw new Error("game already finished");
  const none = { kind: "none", visits: null, q: null, value: null };
  const res = agent === "random" ? { move: randomMove(moves), analysis: none }
    : agent === "heuristic" ? { move: heuristicMove(moves), analysis: none }
    : await agents([moves, agent]);
  return { ...res, think_ms: performance.now() - t0 };
}

export async function getSolverHint(moves) {
  const id = ++latestHint;
  // The empty board is a known constant; answering it here avoids the 26 MB
  // opening-book download for players who never turn the hint on.
  if (moves === "") return { scores: [-2, -1, 0, 1, 0, -1, -2], best: [3] };
  if (stateOf(moves).result !== null) return { scores: new Array(7).fill(null), best: [] };
  const res = await getSolver()([moves]);
  if (id !== latestHint) throw new Error("stale hint");
  return res;
}

export async function logGame() { return { ok: true }; } // nothing leaves the browser
