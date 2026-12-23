// Loads the WebAssembly builds (see web_engine/) and exposes them in the same
// response shapes as demo/server.py. `read(name)` returns a file's bytes.
async function start(bytes) {
  const module = await WebAssembly.compile(bytes);
  const imports = {}; // the engines do no I/O: every system call is a no-op
  for (const { module: m, name } of WebAssembly.Module.imports(module)) (imports[m] ??= {})[name] = () => 0;
  const instance = await WebAssembly.instantiate(module, imports);
  instance.exports._initialize();
  return instance.exports;
}
const putMoves = (x, moves) => new Int32Array(x.memory.buffer, x.moves_ptr(), 42).set([...moves].map(Number));
const ORDER = [3, 2, 4, 1, 5, 0, 6];
const COLS = [0, 1, 2, 3, 4, 5, 6];
const argmax = (cols, v) => cols.reduce((a, c) => (v[c] > v[a] ? c : a));
const SEARCH = { minimax6: [0, 6], td_linear: [1, 1], td_cnn_d1: [2, 1], td_cnn_d3: [2, 3] };
const SIMS = { az_s0: 0, az_s50: 50, az_s200: 200 };

export async function loadAgents(read) {
  const [wasm, ...weights] = await Promise.all(["agents.wasm", "az.bin", "td.bin", "lin.bin"].map(read));
  const x = await start(wasm);
  x.set_weights(...weights.map((w) => {
    const p = x.alloc(w.byteLength);
    new Uint8Array(x.memory.buffer, p, w.byteLength).set(new Uint8Array(w));
    return p;
  }));
  return (moves, agent) => {
    putMoves(x, moves);
    x.load(moves.length);
    const legal = (c) => [...moves].filter((m) => Number(m) === c).length < 6;
    const out = () => Array.from(new Float64Array(x.memory.buffer, x.out_ptr(), 24));
    if (agent in SIMS) {
      x.az(SIMS[agent]);
      const o = out(), q = o.slice(7, 14).map((v, c) => (legal(c) ? v : null));
      if (!SIMS[agent]) return { move: argmax(COLS.filter(legal), q), analysis: { kind: "az_raw", visits: null, q, value: o[14] } };
      const visits = o.slice(0, 7);
      return { move: argmax(COLS, visits), analysis: { kind: "az_mcts", visits, q, value: o[14] } };
    }
    x.search(...SEARCH[agent]);
    const o = out(), cols = ORDER.filter(legal), max = Math.max(...cols.map((c) => Math.abs(o[c]))) || 1;
    const q = COLS.map((c) => (legal(c) ? o[c] / max : null));
    return { move: argmax(cols, o), analysis: { kind: "search", visits: null, q, value: Math.max(...cols.map((c) => q[c])) } };
  };
}

async function gunzip(parts) {
  const blob = new Blob(parts);
  const magic = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (magic[0] !== 0x1f || magic[1] !== 0x8b) return blob.arrayBuffer(); // the host already unpacked it
  return new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

/** Pascal Pons' perfect solver plus its opening book (two ~13 MB parts). */
export async function loadSolver(read) {
  const [wasm, ...parts] = await Promise.all(["solver.wasm", "book-1.bin", "book-2.bin"].map(read));
  const book = new Uint8Array(await gunzip(parts));
  const [width, height, depth, keyBytes, valueBytes, logSize] = book;
  if (width !== 7 || height !== 6 || valueBytes !== 1) throw new Error("bad opening book");
  const x = await start(wasm);
  x.init();
  const keys = x.book_begin(keyBytes, logSize), size = x.book_size();
  if (book.length !== 6 + size * (keyBytes + 1)) throw new Error("truncated opening book");
  new Uint8Array(x.memory.buffer).set(book.subarray(6, 6 + size * keyBytes), keys);
  new Uint8Array(x.memory.buffer).set(book.subarray(6 + size * keyBytes), x.book_values());
  x.book_end(depth);
  return (moves) => {
    putMoves(x, moves);
    x.analyze(moves.length);
    const raw = Array.from(new Int32Array(x.memory.buffer, x.out_ptr(), 7)), best = Math.max(...raw);
    return { scores: raw.map((s) => (s === -1000 ? null : s)), best: COLS.filter((c) => raw[c] === best) };
  };
}
