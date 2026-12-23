// Connect Four rules + the two agents that need no search or network. Browser
// counterpart of c4/board.py, demo/server.py's state helpers and
// c4/agents/{random,heuristic}_agent.py. Players are 1 (moves first) and 2.
export const COLS = 7, ROWS = 6;
const LINES = [];
for (let c = 0; c < COLS; c++) for (let r = 0; r < ROWS; r++) for (const [dc, dr] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
  const ec = c + 3 * dc, er = r + 3 * dr;
  if (ec < COLS && er >= 0 && er < ROWS) LINES.push([0, 1, 2, 3].map((k) => [c + k * dc, r + k * dr]));
}

export class Board {
  constructor() { this.cells = Array.from({ length: COLS }, () => []); this.n = 0; }
  static parse(moves) {
    const b = new Board();
    for (const ch of moves) {
      const col = Number(ch);
      if (!(col >= 0 && col < COLS) || !b.canPlay(col) || b.result() !== null) throw new Error(`illegal move sequence: ${moves}`);
      b.push(col);
    }
    return b;
  }
  get player() { return (this.n % 2) + 1; }
  canPlay(c) { return this.cells[c].length < ROWS; }
  push(c, player = this.player) { this.cells[c].push(player); this.n++; }
  pop(c) { this.cells[c].pop(); this.n--; }
  legal() { return [0, 1, 2, 3, 4, 5, 6].filter((c) => this.canPlay(c)); }
  winningLine() { return LINES.find((l) => { const p = this.cells[l[0][0]][l[0][1]]; return p && l.every(([c, r]) => this.cells[c][r] === p); }) || null; }
  wouldWin(c, player) { this.push(c, player); const w = this.winningLine() !== null; this.pop(c); return w; }
  result() { return this.winningLine() ? `p${3 - this.player}` : this.n === COLS * ROWS ? "draw" : null; }
}

export function stateOf(moves) {
  const b = Board.parse(moves), result = b.result(), legal = b.legal(), me = b.player;
  return {
    legal, next_player: me, result, winning_cells: b.winningLine(),
    threats: result !== null ? { mover: [], waiting: [] }
      : { mover: legal.filter((c) => b.wouldWin(c, me)), waiting: legal.filter((c) => b.wouldWin(c, 3 - me)) },
  };
}

const pick = (a) => a[Math.floor(Math.random() * a.length)];
export const randomMove = (moves) => pick(Board.parse(moves).legal());
const CENTER = [3, 4, 5, 7, 5, 4, 3];
/** Every move the rule-based agent considers equally good. */
export function heuristicMoves(moves) {
  const { legal, threats } = stateOf(moves);
  if (threats.mover.length) return threats.mover;
  if (threats.waiting.length) return threats.waiting;
  const b = Board.parse(moves), me = b.player;
  const safe = legal.filter((c) => { b.push(c); const bad = b.canPlay(c) && b.wouldWin(c, 3 - me); b.pop(c); return !bad; });
  const cand = safe.length ? safe : legal, best = Math.max(...cand.map((c) => CENTER[c]));
  return cand.filter((c) => CENTER[c] === best);
}
export const heuristicMove = (moves) => pick(heuristicMoves(moves));
