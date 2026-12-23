// Runs one engine off the main thread so the 3D scene never stutters.
import { loadAgents, loadSolver } from "./engine.js";
const read = async (name) => {
  const r = await fetch(new URL(`../engine/${name}`, import.meta.url));
  if (!r.ok) throw new Error(`${name} -> ${r.status}`);
  return r.arrayBuffer();
};
let engine = null;
self.onmessage = async ({ data: { id, type, args } }) => {
  try {
    engine ??= (type === "solver" ? loadSolver : loadAgents)(read);
    const run = await engine;
    postMessage({ id, result: args ? run(...args) : null });
  } catch (err) {
    engine = null; // let the next call retry a failed download
    postMessage({ id, error: String(err?.message || err) });
  }
};
