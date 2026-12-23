// Server-free version of demo/static/js/api.js: same functions, same response
// shapes, but everything is computed in the visitor's own browser.
import { stateOf, randomMove, heuristicMove } from "./rules.js";

const AGENTS = [
  {
    "id": "random",
    "name_tr": "Rastgele",
    "description_tr": "Hamleleri tamamen rastgele seçer.",
    "stars": 1,
    "kind": "baseline"
  },
  {
    "id": "heuristic",
    "name_tr": "Kural Tabanlı",
    "description_tr": "Kazanan hamleyi oynar, kaybettirecek hamleyi engeller, merkezi tercih eder.",
    "stars": 2,
    "kind": "baseline"
  },
  {
    "id": "minimax6",
    "name_tr": "Minimax-6",
    "description_tr": "6 hamle ileriye bakan minimax + alpha-beta arama.",
    "stars": 3,
    "kind": "baseline"
  },
  {
    "id": "td_linear",
    "name_tr": "TD-Lineer",
    "description_tr": "Sıfırdan self-play ile öğrenilmiş, basit doğrusal bir değerlendirme fonksiyonu.",
    "stars": 2,
    "kind": "td"
  },
  {
    "id": "td_cnn_d1",
    "name_tr": "TD-CNN",
    "description_tr": "Sıfırdan self-play ile öğrenilmiş bir CNN değerlendirme ağı (arama yok).",
    "stars": 3,
    "kind": "td"
  },
  {
    "id": "td_cnn_d3",
    "name_tr": "TD-CNN + Arama",
    "description_tr": "Aynı CNN ağı, 3 hamle ileriye bakan arama ile birlikte.",
    "stars": 4,
    "kind": "td"
  },
  {
    "id": "az_s0",
    "name_tr": "AlphaZero (sezgi)",
    "description_tr": "AlphaZero-lite ağının çıkardığı sezgiyle, hiç arama yapmadan oynar.",
    "stars": 3,
    "kind": "az"
  },
  {
    "id": "az_s50",
    "name_tr": "AlphaZero-50",
    "description_tr": "AlphaZero-lite: ağ + 50 simülasyonluk MCTS araması.",
    "stars": 4,
    "kind": "az"
  },
  {
    "id": "az_s200",
    "name_tr": "AlphaZero-200 (usta)",
    "description_tr": "AlphaZero-lite: ağ + 200 simülasyonluk MCTS araması. En güçlü ajanımız.",
    "stars": 5,
    "kind": "az"
  }
];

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
