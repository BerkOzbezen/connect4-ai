// Game loop and state machine for the M8.1 skeleton: menu -> play -> end
// banner -> menu/replay. Talks to the backend for all rules (legal moves,
// win detection, AI moves); this file only drives the 3D view and the DOM.

import * as THREE from "three";
import { createScene, TABLE_TOP_Y, BOARD_CENTER_Y } from "./scene.js";
import { BoardView, COLS, ROWS, BOARD_HALF_H, BOARD_HALF_W, colX, rowY, HOLE_RADIUS } from "./board.js";
import { CHAIR_Z, TABLE_CENTER_Z, TABLE_DEPTH } from "./room.js";
import { Character } from "./character.js";
import { PlayerHand } from "./hand.js";
import { getAgents, getState, getAgentMove } from "./api.js";
import * as ui from "./ui.js";

const AI_THINK_MIN_MS = 700;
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

const hand = new PlayerHand(scene, {
  boardTopY: BOARD_TOP_Y,
  // Idles on the table next to the red pile, lower-right of frame.
  restPosition: { x: colX(6) + 0.24, y: TABLE_TOP_Y + 0.07, z: TABLE_CENTER_Z + TABLE_DEPTH / 2 - 0.2 },
});

boardView.setupPiles({
  human: { x: colX(6) + 0.3, y: TABLE_TOP_Y + 0.002, z: TABLE_CENTER_Z + TABLE_DEPTH / 2 - 0.22 },
  ai: { x: colX(0) - 0.2, y: TABLE_TOP_Y + 0.002, z: TABLE_CENTER_Z - TABLE_DEPTH / 2 + 0.14 },
});

// Persistent hook for automated visual-regression checks (headless
// Playwright scripts): screen-projecting the board's top edge / Deniz's
// face points / the hand's bounding box, scanning what's visible behind
// the board for stray red/yellow hues, etc. Inert unless ?debug=1.
if (DEBUG) {
  window.__debug = {
    THREE,
    scene,
    camera,
    boardView,
    character,
    hand,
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
  agentId: null,
  humanPlayer: 1,
  aiPlayer: 2,
  moves: "",
  colHeights: new Array(COLS).fill(0),
  legalCols: [],
  phase: "menu", // menu | human_turn | ai_turn | animating | over
  score: { me: 0, ai: 0, draw: 0 },
  agentName: "",
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// -- menu wiring -------------------------------------------------------

async function init() {
  const agents = await getAgents();
  ui.renderAgentCards(agents);
  game.agentsById = Object.fromEntries(agents.map((a) => [a.id, a]));

  ui.onStartGame(() => startNewGame());
  ui.onNewGame(() => startNewGame());
  ui.onBackToMenu(() => {
    game.phase = "menu";
    ui.showMenu();
  });

  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("click", onClick);
  window.addEventListener("keydown", onKeyDown);

  ui.showMenu();
  requestAnimationFrame(tick);
}

function startNewGame() {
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
  game.moves = "";
  game.colHeights.fill(0);
  game.legalCols = Array.from({ length: COLS }, (_, i) => i);
  game.phase = "human_turn";

  boardView.reset();
  character.setIdle();
  hand.setHoverColumn(null);
  ui.hideEndBanner();
  ui.showGame(game.agentName);
  ui.updateScore(game.score);
  ui.setStatus("");

  if (game.aiPlayer === 1) {
    triggerAiMove();
  }
}

// -- turn handling -------------------------------------------------------

async function playColumn(col, player) {
  if (game.phase === "animating" || game.phase === "over") return;
  const row = game.colHeights[col];
  if (row >= 6) return;

  game.phase = "animating";
  boardView.setHighlight(null);
  const role = player === game.humanPlayer ? "human" : "ai";
  boardView.piles[role]?.take();

  if (role === "human") {
    hand.setHoverColumn(col);
    await hand.dropAndReturn();
  } else {
    await character.reachAndRelease(col);
  }

  await boardView.dropPiece(col, row, role);
  game.colHeights[col] += 1;
  game.moves += String(col);

  const state = await getState(game.moves);
  game.legalCols = state.legal;

  if (state.result !== null) {
    endGame(state);
    return;
  }

  if (state.next_player === game.humanPlayer) {
    game.phase = "human_turn";
    ui.setStatus("");
  } else {
    triggerAiMove();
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

async function triggerAiMove() {
  game.phase = "ai_turn";
  ui.setStatus("Deniz düşünüyor...");
  character.startThinking(game.legalCols);
  const t0 = performance.now();
  const resp = await getAgentMove(game.moves, game.agentId);
  const elapsed = performance.now() - t0;
  character.setCandidateColumns(topCandidateColumns(resp.analysis, resp.move));
  const remaining = AI_THINK_MIN_MS - elapsed;
  if (remaining > 0) await sleep(remaining);
  ui.setStatus("");
  await playColumn(resp.move, game.aiPlayer);
}

function endGame(state) {
  game.phase = "over";
  ui.setStatus("");

  if (state.result === "draw") {
    game.score.draw += 1;
    ui.showEndBanner("Berabere!");
    character.react("draw");
  } else {
    const winner = state.result === "p1" ? 1 : 2;
    if (winner === game.humanPlayer) {
      game.score.me += 1;
      ui.showEndBanner("Kazandın!");
      character.react("lose");
    } else {
      game.score.ai += 1;
      ui.showEndBanner("Deniz kazandı");
      character.react("win");
    }
    if (state.winning_cells) boardView.highlightWin(state.winning_cells);
  }
  ui.updateScore(game.score);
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
  hand.setHoverColumn(valid ? col : null);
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
  hand.update(dt);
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
