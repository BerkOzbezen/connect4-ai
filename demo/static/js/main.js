// Game loop and state machine: menu -> play -> end banner -> menu/replay,
// plus the M8.4 "demo mode" (AI vs AI, auto-looping). Talks to the backend
// for all rules (legal moves, win detection, AI moves, threats); this file
// only drives the 3D view and the DOM.

import * as THREE from "three";
import { createScene, TABLE_TOP_Y, BOARD_CENTER_Y } from "./scene.js";
import { BoardView, COLS, ROWS, BOARD_HALF_H, BOARD_HALF_W, colX, rowY, HOLE_RADIUS } from "./board.js";
import { CHAIR_Z, TABLE_CENTER_Z, TABLE_DEPTH } from "./room.js";
import { Character } from "./character.js";
import { Hologram } from "./hologram.js";
import { getAgents, getState, getAgentMove, getSolverHint } from "./api.js";
import * as ui from "./ui.js";

const AI_THINK_MIN_MS = 700;
const DEMO_THINK_MS = { slow: 1400, normal: 700, fast: 250 };
const THREAT_REACTION_MS = 900;
const DEBUG = new URLSearchParams(window.location.search).get("debug") === "1";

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
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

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
  ui.onBackToMenu(() => {
    stopDemo();
    game.phase = "menu";
    ui.showMenu();
  });
  ui.onAboutOpen(() => ui.showAbout());
  ui.onAboutClose(() => ui.hideAbout());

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
  game.demoSpeed = ui.getDemoSpeed();
  commonResetState();

  const redName = game.agentsById[game.demoRedAgentId]?.name_tr ?? game.demoRedAgentId;
  const yellowName = game.agentsById[game.demoYellowAgentId]?.name_tr ?? game.demoYellowAgentId;
  ui.showDemoGame(redName, yellowName);
  ui.updateScore(game.demoScore);
  runAgentTurn(1);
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

// -- turn handling -------------------------------------------------------

async function playColumn(col, player) {
  if (game.phase === "animating" || game.phase === "over" || game.phase === "menu") return;
  const row = game.colHeights[col];
  if (row >= 6) return;

  game.phase = "animating";
  boardView.setHighlight(null);
  hologram.clearHint();
  const role = player === game.humanPlayer ? "human" : "ai";
  boardView.piles[role]?.take();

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

  await reactToThreats(player, prevThreats, state.threats);
  if (game.phase === "menu") return; // stopped (e.g. demo) while reacting

  if (game.mode === "demo") {
    runAgentTurn(state.next_player);
  } else if (state.next_player === game.humanPlayer) {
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
async function reactToThreats(moverPlayer, prevThreats, newThreats) {
  const moverBefore = new Set(prevThreats.mover);
  const moverAfter = new Set(newThreats.waiting);

  if (moverPlayer === game.aiPlayer) {
    const gained = [...moverAfter].some((c) => !moverBefore.has(c));
    if (gained) {
      character.react("threat");
      await sleep(THREAT_REACTION_MS);
    }
    return;
  }

  const otherBefore = new Set(prevThreats.waiting);
  const otherAfter = new Set(newThreats.mover);
  const blocked = [...otherBefore].some((c) => !otherAfter.has(c));
  if (blocked) {
    character.react("block");
    await sleep(THREAT_REACTION_MS);
    return;
  }
  const gained = [...moverAfter].some((c) => !moverBefore.has(c));
  if (gained) {
    character.react("worried");
    await sleep(THREAT_REACTION_MS);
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

/** Runs one agent's turn (normal-mode Berk, or either side in demo mode)
 * end-to-end: thinking pose/status (Berk only), the hologram/win-probability
 * update, the minimum think-time pause, the drop animation (Berk's arm, or
 * a brief ghost-piece "aim" for the other side), then hands off to
 * playColumn(). */
async function runAgentTurn(player) {
  const isBerk = player === game.aiPlayer;
  const agentId = game.mode === "demo" ? (player === 1 ? game.demoRedAgentId : game.demoYellowAgentId) : game.agentId;
  const minThinkMs = game.mode === "demo" ? DEMO_THINK_MS[game.demoSpeed] : AI_THINK_MIN_MS;

  game.phase = "ai_turn";
  if (isBerk) {
    ui.setStatus("Berk düşünüyor...");
    character.startThinking(game.legalCols);
  }
  if (ui.getHologramToggle()) hologram.resetForThinking();

  const t0 = performance.now();
  const resp = await getAgentMove(game.moves, agentId);
  if (game.phase === "menu") return; // stopped mid-think
  const elapsed = performance.now() - t0;

  if (ui.getHologramToggle()) {
    hologram.showThinking(Hologram.heightsFromAnalysis(resp.analysis), resp.move);
  } else {
    hologram.hide();
  }
  if (isBerk) {
    const value = resp.analysis && resp.analysis.value !== null && resp.analysis.value !== undefined ? resp.analysis.value : null;
    ui.updateWinProb(value);
    character.setCandidateColumns(topCandidateColumns(resp.analysis, resp.move));
  }

  const remaining = minThinkMs - elapsed;
  if (remaining > 0) await sleep(remaining);
  if (game.phase === "menu") return; // stopped while waiting
  ui.setStatus("");

  if (!isBerk) {
    boardView.setGhostColumn(resp.move);
    if (game.mode === "demo") await sleep(Math.min(300, minThinkMs));
  }
  if (game.phase === "menu") return;
  await playColumn(resp.move, player);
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
