// Game loop and state machine: menu -> play -> end banner -> menu/replay,
// plus the M8.4 "demo mode" (AI vs AI, auto-looping) and the M8.5 speed
// profiles that make demo mode's "Hızlı" setting actually overlap network/
// search latency with the drop animation. Talks to the backend for all
// rules (legal moves, win detection, AI moves, threats); this file only
// drives the 3D view and the DOM.

import * as THREE from "three";
import { createScene, TABLE_TOP_Y, BOARD_CENTER_Y } from "./scene.js";
import { BoardView, COLS, ROWS, BOARD_HALF_H, BOARD_HALF_W, colX, rowY, HOLE_RADIUS } from "./board.js";
import { CHAIR_Z, TABLE_CENTER_Z, TABLE_DEPTH } from "./room.js";
import { Character } from "./character.js";
import { Hologram } from "./hologram.js";
import { computeWinPct, lockResultPct } from "./winprob.js";
import { getAgents, getState, getAgentMove, getSolverHint, logGame } from "./api.js";
import { getClientId } from "./clientId.js";
import * as ui from "./ui.js";

const AI_THINK_MIN_MS = 700;
// M8.5: character.js's react() now holds "block"/"worried"/"threat" on
// screen for a full 1.5s (was 1.1s, and these waits were 900ms -- the pose
// was getting cut short by the next startThinking() call before the player
// could really see it). Slightly above 1.5s for a small visible buffer.
const THREAT_REACTION_MS = 1600;
const DEBUG = new URLSearchParams(window.location.search).get("debug") === "1";

// M8.5: single source of truth for demo mode's speed settings (previously
// only `minThinkMs` existed, and for any agent slower than the "fast"
// threshold -- which is every real agent, see the session's speed
// measurements -- "fast" and "normal" were indistinguishable, since the
// agent's own compute time already exceeded both). `animMultiplier` scales
// the drop physics / Berk's arm / hologram grow animations; `overlapNext`
// is fast mode's real win: the NEXT move's compute is kicked off while the
// CURRENT piece is still animating, instead of strictly after it.
const SPEED_PROFILES = {
  slow: { minThinkMs: 1500, interMoveWaitMs: 1500, ghostAimMs: 400, reactionMs: THREAT_REACTION_MS, animMultiplier: 1 },
  normal: { minThinkMs: 700, interMoveWaitMs: 600, ghostAimMs: 200, reactionMs: THREAT_REACTION_MS, animMultiplier: 1 },
  fast: { minThinkMs: 0, interMoveWaitMs: 80, ghostAimMs: 0, reactionMs: 80, animMultiplier: 2 },
};

const canvas = document.getElementById("scene-canvas");
const { scene, camera, composer, updateCamera, room } = createScene(canvas);
const boardView = new BoardView(scene, { tableTopY: TABLE_TOP_Y });

const BOARD_TOP_Y = BOARD_CENTER_Y + BOARD_HALF_H;

const character = new Character(scene, {
  boardTopY: BOARD_TOP_Y,
  boardCenterY: BOARD_CENTER_Y,
  // Raised 8cm above table height (not literal seat height): this clears the
  // whole face -- down to the chin -- above the board's top edge with a real
  // margin, with shoulders just peeking over the board like a real photo of
  // someone sitting across a table from it. The lap/chair stay hidden behind
  // the table either way.
  seatPosition: { x: 0, y: TABLE_TOP_Y + 0.08, z: CHAIR_Z },
});

const hologram = new Hologram(scene, { tableTopY: TABLE_TOP_Y });

boardView.setupPiles({
  human: { x: colX(6) + 0.19, y: TABLE_TOP_Y + 0.002, z: TABLE_CENTER_Z + TABLE_DEPTH / 2 - 0.3 },
  ai: { x: colX(0) - 0.19, y: TABLE_TOP_Y + 0.002, z: TABLE_CENTER_Z - TABLE_DEPTH / 2 + 0.14 },
});

// Persistent hook for automated visual-regression checks (headless
// Playwright scripts): screen-projecting the board's top edge / Berk's
// face points, scanning what's visible behind the board for stray
// red/yellow hues, driving the hologram/ghost piece deterministically, etc.
// Inert unless ?debug=1.
if (DEBUG) {
  window.__debug = {
    THREE,
    scene,
    camera,
    boardView,
    character,
    hologram,
    BOARD_TOP_Y,
    BOARD_HALF_W,
    BOARD_HALF_H,
    COLS,
    ROWS,
    colX,
    rowY,
    HOLE_RADIUS,
    canvas,
  };
}

const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();

const game = {
  mode: "normal", // "normal" | "demo"
  agentId: null,
  agentName: "",
  humanPlayer: 1,
  aiPlayer: 2,
  moves: "",
  colHeights: new Array(COLS).fill(0),
  legalCols: [],
  phase: "menu", // menu | human_turn | ai_turn | animating | over
  score: { me: 0, ai: 0, draw: 0 },
  demoScore: { me: 0, ai: 0, draw: 0 },
  demoRedAgentId: null,
  demoYellowAgentId: null,
  demoSpeed: "normal",
  demoTimer: null,
  lastThreats: { mover: [], waiting: [] },
  solverAvailable: false,
  gameLog: null,
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** M8.6: a per-move millisecond timeline (think / reach-or-aim / fall /
 * state fetch / reaction / inter-move wait), exposed via
 * window.__debug.lastMoveTiming for the speed-profile investigation --
 * `new MoveTimer().mark("think", ms).mark("fall", ms)...finish()` records
 * each named phase's own duration plus the total. Inert cost when DEBUG is
 * off (a plain array push). */
class MoveTimer {
  constructor() {
    this.phases = [];
    this.infoPhases = [];
  }
  mark(label, ms) {
    this.phases.push({ label, ms: Math.round(ms) });
    return this;
  }
  /** Informational only -- NOT summed into totalMs (e.g. the agent's raw
   * compute time, which the overlap optimization hides behind other real
   * wall-clock phases rather than adding to them). */
  info(label, ms) {
    this.infoPhases.push({ label, ms: Math.round(ms) });
    return this;
  }
  finish() {
    const total = this.phases.reduce((s, p) => s + p.ms, 0);
    const record = { phases: this.phases, info: this.infoPhases, totalMs: total };
    if (DEBUG) {
      window.__debug.lastMoveTiming = record;
      const phaseStr = this.phases.map((p) => `${p.label}=${p.ms}ms`).join(" ");
      const infoStr = this.infoPhases.map((p) => `${p.label}=${p.ms}ms`).join(" ");
      console.log(`[timing] ${phaseStr} total=${total}ms  (bilgi: ${infoStr})`);
    }
    return record;
  }
}

function speedProfile() {
  return SPEED_PROFILES[game.demoSpeed];
}

/** M8.5: applies a speed setting to every animated system immediately (so
 * changing speed mid-demo takes effect on the very next turn, per the
 * design brief), and remembers it for the turn-timing math. */
function applySpeedProfile(speed) {
  game.demoSpeed = speed;
  const profile = SPEED_PROFILES[speed];
  boardView.setSpeedMultiplier(profile.animMultiplier);
  character.setSpeedMultiplier(profile.animMultiplier);
  hologram.setSpeedMultiplier(profile.animMultiplier);
}
applySpeedProfile("normal");

// -- menu wiring -------------------------------------------------------

async function init() {
  const agents = await getAgents();
  ui.renderAgentCards(agents);
  ui.renderDemoAgentOptions(agents);
  ui.renderAboutAgentList(agents);
  game.agentsById = Object.fromEntries(agents.map((a) => [a.id, a]));

  try {
    await getSolverHint("");
    game.solverAvailable = true;
  } catch (err) {
    game.solverAvailable = err.status !== 503;
    if (!game.solverAvailable) ui.hideSolverHintOption();
  }

  ui.onStartGame(() => startNewGame());
  ui.onNewGame(() => startNewGame());
  ui.onStartDemo(() => startDemoGame());
  ui.onDemoSpeedChange((speed) => applySpeedProfile(speed));
  ui.onBackToMenu(() => {
    stopDemo();
    game.phase = "menu";
    ui.showMenu();
  });
  ui.onAboutOpen(() => ui.showAbout());
  ui.onAboutClose(() => ui.hideAbout());
  ui.wireCopyLastGameButton();

  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("click", onClick);
  window.addEventListener("keydown", onKeyDown);

  ui.showMenu();
  requestAnimationFrame(tick);
}

function commonResetState() {
  game.moves = "";
  game.colHeights.fill(0);
  game.legalCols = Array.from({ length: COLS }, (_, i) => i);
  game.lastThreats = { mover: [], waiting: [] };
  boardView.reset();
  character.setIdle();
  hologram.hide();
  ui.hideEndBanner();
  ui.updateWinProb(null);
  ui.setStatus("");
}

function startNewGame() {
  clearTimeout(game.demoTimer);
  game.mode = "normal";
  // Normal (human vs Berk) play always runs at 1x -- the demo-speed radios
  // are only ever reachable before starting a game (menu) or during an
  // active demo (in-HUD copy), but reset here too so leftover demo
  // settings from a previous session can never leak into a normal game.
  boardView.setSpeedMultiplier(1);
  character.setSpeedMultiplier(1);
  hologram.setSpeedMultiplier(1);
  const agentId = ui.getSelectedAgentId();
  const starter = ui.getStarterChoice();

  let humanStarts;
  if (starter === "me") humanStarts = true;
  else if (starter === "ai") humanStarts = false;
  else humanStarts = Math.random() < 0.5;

  game.agentId = agentId;
  game.agentName = game.agentsById[agentId]?.name_tr ?? agentId;
  game.humanPlayer = humanStarts ? 1 : 2;
  game.aiPlayer = humanStarts ? 2 : 1;
  commonResetState();
  game.gameLog = {
    agents: { p1: humanStarts ? "human" : agentId, p2: humanStarts ? agentId : "human" },
    per_move: [],
  };
  ui.showGame(game.agentName);
  ui.updateScore(game.score);

  if (game.aiPlayer === 1) {
    runAgentTurn(1);
  } else {
    game.phase = "human_turn";
    maybeFetchSolverHint();
  }
}

function startDemoGame() {
  game.demoScore = { me: 0, ai: 0, draw: 0 };
  beginDemoRound();
}

function beginDemoRound() {
  clearTimeout(game.demoTimer);
  game.mode = "demo";
  game.humanPlayer = 1; // red / ghost-piece side
  game.aiPlayer = 2; // yellow / Berk side
  game.demoRedAgentId = ui.getDemoRedAgentId();
  game.demoYellowAgentId = ui.getDemoYellowAgentId();
  applySpeedProfile(ui.getDemoSpeed());
  commonResetState();
  // runDemoLoop()'s stop-signal checks look for game.phase === "menu" (set
  // by stopDemo()/onBackToMenu); without this, a demo started straight from
  // the menu screen would inherit the initial "menu" phase and the very
  // first guard check would silently abort the loop before it played a
  // single move.
  game.phase = "ai_turn";
  game.gameLog = {
    agents: { p1: game.demoRedAgentId, p2: game.demoYellowAgentId },
    per_move: [],
  };

  const redName = game.agentsById[game.demoRedAgentId]?.name_tr ?? game.demoRedAgentId;
  const yellowName = game.agentsById[game.demoYellowAgentId]?.name_tr ?? game.demoYellowAgentId;
  ui.showDemoGame(redName, yellowName);
  ui.updateScore(game.demoScore);
  runDemoLoop(1);
}

function stopDemo() {
  clearTimeout(game.demoTimer);
  if (game.mode !== "demo") return;
  game.mode = "normal";
  game.phase = "menu";
  character.setIdle();
  boardView.setGhostColumn(null);
  hologram.hide();
  ui.hideDemoBadge();
}

// -- shared helpers --------------------------------------------------------

function winProbLabel() {
  if (game.mode === "demo") {
    const name = game.agentsById[game.demoYellowAgentId]?.name_tr ?? game.demoYellowAgentId;
    return `Sarı (${name}) kazanma tahmini`;
  }
  return "Berk'in kazanma tahmini";
}

/** Appends one ply to the in-progress game log (M8.5 "Oyun kaydı"). agentId
 * is null for a real human move (normal mode's player side). */
function logMove(col, agentId, analysis) {
  if (!game.gameLog) return;
  game.gameLog.per_move.push({ ply: game.gameLog.per_move.length + 1, agent: agentId, move: col, analysis: analysis ?? null });
}

/** Finalizes and POSTs the game log, then enables the menu's copy button
 * with the plain move string -- fire-and-forget, a logging hiccup should
 * never interrupt the game itself. */
function finalizeGameLog(resultStr) {
  if (!game.gameLog) return;
  const record = {
    moves: game.moves,
    agents: game.gameLog.agents,
    result: resultStr,
    per_move: game.gameLog.per_move,
    client_id: getClientId(),
  };
  logGame(record).catch(() => {});
  ui.setLastGameMoves(game.moves);
  game.gameLog = null;
}

// -- turn handling (normal mode: human vs Berk) -----------------------------

async function playColumn(col, player, analysis) {
  if (game.phase === "animating" || game.phase === "over" || game.phase === "menu") return;
  const row = game.colHeights[col];
  if (row >= 6) return;

  game.phase = "animating";
  boardView.setHighlight(null);
  hologram.clearHint();
  const role = player === game.humanPlayer ? "human" : "ai";
  boardView.piles[role]?.take();
  logMove(col, role === "human" ? null : game.agentId, analysis);

  if (role === "human") {
    boardView.setGhostColumn(null);
  } else {
    await character.reachAndRelease(col);
  }

  await boardView.dropPiece(col, row, role);
  game.colHeights[col] += 1;
  game.moves += String(col);

  const state = await getState(game.moves);
  game.legalCols = state.legal;
  const prevThreats = game.lastThreats;
  game.lastThreats = state.threats;

  if (state.result !== null) {
    endGame(state);
    return;
  }

  await reactToThreats(player, prevThreats, state.threats, THREAT_REACTION_MS);
  if (game.phase === "menu") return; // stopped while reacting

  if (state.next_player === game.humanPlayer) {
    game.phase = "human_turn";
    ui.setStatus("");
    hologram.setDim(true);
    maybeFetchSolverHint();
  } else {
    runAgentTurn(game.aiPlayer);
  }
}

/** Compares the immediate-win columns just before/after a move to drive
 * Berk's threat reactions (M8.4): he smiles when his own move just created
 * a new winning threat, looks surprised when the opponent's move blocked
 * one of his threats, and looks worried when the opponent's move just
 * created a new threat of their own. `prevThreats`/`newThreats` are
 * {mover, waiting} from /api/state, computed relative to whoever was to
 * move at that position (see demo/server.py's `_threats`). */
async function reactToThreats(moverPlayer, prevThreats, newThreats, reactionMs) {
  const moverBefore = new Set(prevThreats.mover);
  const moverAfter = new Set(newThreats.waiting);

  if (moverPlayer === game.aiPlayer) {
    const gained = [...moverAfter].some((c) => !moverBefore.has(c));
    if (gained) {
      character.react("threat");
      await sleep(reactionMs);
    }
    return;
  }

  const otherBefore = new Set(prevThreats.waiting);
  const otherAfter = new Set(newThreats.mover);
  const blocked = [...otherBefore].some((c) => !otherAfter.has(c));
  if (blocked) {
    character.react("block");
    await sleep(reactionMs);
    return;
  }
  const gained = [...moverAfter].some((c) => !moverBefore.has(c));
  if (gained) {
    character.react("worried");
    await sleep(reactionMs);
  }
}

/** Columns the AI "considered most", most-considered first, with the move
 * it actually picked last (so the eye-scan settles on it). Falls back to
 * just the final move for agents with no analysis (random/heuristic). */
function topCandidateColumns(analysis, finalMove) {
  const scores = analysis.visits || analysis.q;
  if (!scores) return [finalMove];
  const ranked = scores
    .map((v, col) => [col, v])
    .filter(([, v]) => v !== null && v !== undefined)
    .sort((a, b) => b[1] - a[1])
    .map(([col]) => col);
  const top = ranked.slice(0, 3).filter((col) => col !== finalMove);
  top.push(finalMove);
  return top;
}

function applyAnalysisUi(resp) {
  if (ui.getHologramToggle()) {
    hologram.showThinking(Hologram.heightsFromAnalysis(resp.analysis), resp.move);
  } else {
    hologram.hide();
  }
}

/** Normal-mode-only (Berk vs a human): thinking pose/status, hologram, the
 * minimum think-time pause, the arm-reach animation, then hands off to
 * playColumn(). Demo mode uses the overlapping runDemoLoop() below instead
 * (see its own comment for why). */
async function runAgentTurn(player) {
  game.phase = "ai_turn";
  ui.setStatus("Berk düşünüyor...");
  character.startThinking(game.legalCols);
  if (ui.getHologramToggle()) hologram.resetForThinking();

  const t0 = performance.now();
  const resp = await getAgentMove(game.moves, game.agentId);
  if (game.phase === "menu") return;
  const elapsed = performance.now() - t0;

  applyAnalysisUi(resp);
  const pct = computeWinPct(resp.analysis, resp.move);
  ui.updateWinProb(pct && { label: winProbLabel(), ...pct });
  character.setCandidateColumns(topCandidateColumns(resp.analysis, resp.move));

  const remaining = AI_THINK_MIN_MS - elapsed;
  if (remaining > 0) await sleep(remaining);
  if (game.phase === "menu") return;
  ui.setStatus("");

  await playColumn(resp.move, player, resp.analysis);
}

async function maybeFetchSolverHint() {
  hologram.clearHint();
  if (game.mode === "demo" || !game.solverAvailable || !ui.getSolverHintToggle()) return;
  try {
    const data = await getSolverHint(game.moves);
    if (game.phase === "human_turn") hologram.showHint(data.best);
  } catch (err) {
    // Transient solver hiccup -- not worth surfacing to the player.
  }
}

// -- demo mode: AI vs AI, with M8.5's fast-mode compute/animation overlap --

/** Just the network call + the UI reactions to its result (hologram,
 * win-probability for the yellow/Berk side only, status). No board
 * mutation, no animation -- this is the piece that fast mode kicks off
 * EARLY (while the previous move is still animating), so it needs to be
 * side-effect-free on game state.
 *
 * Returns null (instead of throwing) if the request fails -- in
 * particular, the speculative "next player" request kicked off by the
 * overlap optimization below targets `game.moves` as it stood when it was
 * fired; if THIS move turns out to end the game, that request's board is
 * already terminal and the backend 400s it. That rejection would otherwise
 * be unhandled (the loop returns from endGame() before ever awaiting it
 * again) -- caught here so it can't surface as a console error. */
async function computeDemoMove(player) {
  const isBerk = player === game.aiPlayer;
  const agentId = player === 1 ? game.demoRedAgentId : game.demoYellowAgentId;
  if (isBerk) {
    ui.setStatus("Berk düşünüyor...");
    character.startThinking(game.legalCols);
  }
  if (ui.getHologramToggle()) hologram.resetForThinking();

  const t0 = performance.now();
  try {
    const resp = await getAgentMove(game.moves, agentId);
    const elapsed = performance.now() - t0;
    return { player, isBerk, resp, elapsed };
  } catch (err) {
    return null;
  }
}

/** reach/ghost + physics drop for one move. Does NOT touch game.moves/
 * game.colHeights (the caller already updated those synchronously as soon
 * as the move was known, specifically so the NEXT move's compute can be
 * kicked off without waiting for this animation). Returns {reachOrAimMs,
 * fallMs} for the M8.6 timing breakdown. */
async function animateDemoDrop(col, row, role) {
  const t0 = performance.now();
  if (role === "human") {
    await sleep(speedProfile().ghostAimMs);
    boardView.setGhostColumn(null);
  } else {
    await character.reachAndRelease(col);
  }
  const t1 = performance.now();
  await boardView.dropPiece(col, row, role);
  const t2 = performance.now();
  return { reachOrAimMs: t1 - t0, fallMs: t2 - t1 };
}

/** M8.5: the demo-mode turn loop. Unlike runAgentTurn()/playColumn(), this
 * kicks off the NEXT player's compute (network + search) as soon as the
 * CURRENT move is known -- not after its animation finishes -- so in fast
 * mode (where the minimum-think/inter-move pauses are near-zero) the
 * dominant cost, agent compute time, overlaps with the drop animation
 * instead of stacking serially after it. In slow/normal mode the explicit
 * pauses below dominate anyway, so the overlap is harmless there (the
 * early-started request just finishes well before it's needed). */
async function runDemoLoop(firstPlayer) {
  let player = firstPlayer;
  let pending = computeDemoMove(player);

  while (game.mode === "demo") {
    const timer = new MoveTimer();
    const profile = speedProfile();
    const tWaitStart = performance.now();
    const result = await pending;
    // Real wall-clock cost of "thinking" THIS iteration -- near-zero when
    // the overlap optimization actually hid it behind the previous move's
    // animation; `result.elapsed` (logged separately, not summed into the
    // total below) is the agent's raw compute time regardless of overlap.
    const waitedForPending = performance.now() - tWaitStart;
    if (game.phase === "menu" || !result) return; // stopped, or a stale/terminal speculative request
    const { isBerk, resp, elapsed } = result;
    timer.mark("bekleme(think)", waitedForPending).info("agent_compute_ms", elapsed);

    applyAnalysisUi(resp);
    if (isBerk) {
      const pct = computeWinPct(resp.analysis, resp.move);
      ui.updateWinProb(pct && { label: winProbLabel(), ...pct });
      character.setCandidateColumns(topCandidateColumns(resp.analysis, resp.move));
    }

    const remaining = profile.minThinkMs - elapsed;
    const tMinThink = performance.now();
    if (remaining > 0) await sleep(remaining);
    timer.mark("min_think_pad", performance.now() - tMinThink);
    if (game.phase === "menu") return;
    ui.setStatus("");

    const col = resp.move;
    const row = game.colHeights[col];
    const role = player === game.humanPlayer ? "human" : "ai";
    boardView.setHighlight(null);
    hologram.clearHint();
    boardView.piles[role]?.take();
    logMove(col, player === 1 ? game.demoRedAgentId : game.demoYellowAgentId, resp.analysis);
    if (role === "human") boardView.setGhostColumn(col); // brief "aim" before animateDemoDrop hides it

    game.colHeights[col] += 1;
    game.moves += String(col);
    const nextPlayer = player === 1 ? 2 : 1;

    // getState() is cheap (board logic, no agent compute) -- checked FIRST
    // so the overlap optimization below never fires a speculative request
    // for a player whose turn won't actually happen (the board this move
    // just produced is already terminal). That request would 400 ("game
    // already finished"), and even though computeDemoMove() catches the
    // rejection, the browser still logs the failed fetch itself as a
    // console error -- not worth it for the one move per game it'd save.
    const tState = performance.now();
    const state = await getState(game.moves);
    timer.mark("getState", performance.now() - tState);
    game.legalCols = state.legal;
    const prevThreats = game.lastThreats;
    game.lastThreats = state.threats;

    if (state.result !== null) {
      const anim = await animateDemoDrop(col, row, role);
      timer.mark("reach_or_aim", anim.reachOrAimMs).mark("fall", anim.fallMs);
      timer.finish();
      endGame(state);
      return;
    }

    // The core M8.5 optimization: this call needs only `game.moves`
    // (already updated above), not the animation below to have finished.
    pending = computeDemoMove(nextPlayer);
    const anim = await animateDemoDrop(col, row, role);
    timer.mark("reach_or_aim", anim.reachOrAimMs).mark("fall", anim.fallMs);

    const tReact = performance.now();
    await reactToThreats(player, prevThreats, state.threats, profile.reactionMs);
    timer.mark("reaction", performance.now() - tReact);
    if (game.phase === "menu") return;

    const tWait = performance.now();
    await sleep(profile.interMoveWaitMs);
    timer.mark("inter_move_wait", performance.now() - tWait);
    timer.finish();
    if (game.phase === "menu") return;
    player = nextPlayer;
  }
}

function endGame(state) {
  game.phase = "over";
  ui.setStatus("");
  hologram.setDim(true);
  hologram.clearHint();

  const score = game.mode === "demo" ? game.demoScore : game.score;
  let message;
  if (state.result === "draw") {
    score.draw += 1;
    message = "Berabere!";
    character.react("draw");
  } else {
    const winner = state.result === "p1" ? 1 : 2;
    if (game.mode === "demo") {
      if (winner === game.aiPlayer) {
        score.ai += 1;
        message = "Sarı (Berk) kazandı";
        character.react("win");
      } else {
        score.me += 1;
        message = "Kırmızı kazandı";
        character.react("lose");
      }
    } else if (winner === game.humanPlayer) {
      score.me += 1;
      message = "Kazandın!";
      character.react("lose");
    } else {
      score.ai += 1;
      message = "Berk kazandı";
      character.react("win");
    }
    if (state.winning_cells) boardView.highlightWin(state.winning_cells);
  }
  ui.showEndBanner(message);
  ui.updateScore(score);

  // M8.5: lock the win-probability indicator to the real outcome, from the
  // analyzed (Berk/yellow) side's own perspective.
  const lockedPct = lockResultPct(state.result, game.aiPlayer === 1);
  ui.updateWinProb({ label: winProbLabel(), primaryPct: lockedPct, secondaryPct: null });

  finalizeGameLog(state.result);

  if (game.mode === "demo") {
    game.demoTimer = setTimeout(() => {
      if (game.mode === "demo") beginDemoRound();
    }, 3000);
  }
}

// -- input: pointer hover/click + number keys ----------------------------

function pointerColumn(event) {
  const rect = canvas.getBoundingClientRect();
  pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);
  const hit = raycaster.intersectObject(boardView.hoverPlane)[0];
  if (!hit) return null;
  return boardView.colFromLocalX(hit.point.x);
}

function onPointerMove(event) {
  if (game.phase !== "human_turn") return;
  const col = pointerColumn(event);
  const valid = col !== null && game.legalCols.includes(col);
  boardView.setHighlight(valid ? col : null);
  boardView.setGhostColumn(valid ? col : null);
  character.watchColumn(valid ? col : null);
}

function onClick(event) {
  if (game.phase !== "human_turn") return;
  const col = pointerColumn(event);
  if (col !== null && game.legalCols.includes(col)) {
    playColumn(col, game.humanPlayer);
  }
}

function onKeyDown(event) {
  if (game.mode === "demo") {
    stopDemo();
    ui.showMenu();
    return;
  }
  if (game.phase !== "human_turn") return;
  const col = Number(event.key) - 1;
  if (Number.isInteger(col) && col >= 0 && col < COLS && game.legalCols.includes(col)) {
    playColumn(col, game.humanPlayer);
  }
}

// -- render loop -----------------------------------------------------------

const clock = new THREE.Clock();
const fpsCounter = DEBUG ? createFpsCounter() : null;

function createFpsCounter() {
  const el = document.createElement("div");
  el.style.cssText =
    "position:fixed;top:48px;right:8px;z-index:50;color:#9f9;font:12px monospace;" +
    "background:rgba(0,0,0,0.5);padding:3px 6px;border-radius:4px;pointer-events:none;";
  document.body.appendChild(el);
  return { el, frames: 0, acc: 0 };
}

function tick() {
  const dt = clock.getDelta();
  boardView.update(dt);
  character.update(dt);
  hologram.update(dt);
  updateCamera(dt);
  room.update(dt);
  composer.render();

  if (fpsCounter) {
    fpsCounter.frames += 1;
    fpsCounter.acc += dt;
    if (fpsCounter.acc >= 0.5) {
      fpsCounter.el.textContent = `${Math.round(fpsCounter.frames / fpsCounter.acc)} fps`;
      fpsCounter.frames = 0;
      fpsCounter.acc = 0;
    }
  }

  requestAnimationFrame(tick);
}

init();
