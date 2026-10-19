// Game loop and state machine for the M8.1 skeleton: menu -> play -> end
// banner -> menu/replay. Talks to the backend for all rules (legal moves,
// win detection, AI moves); this file only drives the 3D view and the DOM.

import * as THREE from "three";
import { createScene, TABLE_TOP_Y } from "./scene.js";
import { BoardView, COLS } from "./board.js";
import { getAgents, getState, getAgentMove } from "./api.js";
import * as ui from "./ui.js";
import * as audio from "./audio.js";

const AI_THINK_MIN_MS = 700;
const DEBUG = new URLSearchParams(window.location.search).get("debug") === "1";

const canvas = document.getElementById("scene-canvas");
const { scene, camera, composer, updateCamera, room } = createScene(canvas);
const boardView = new BoardView(scene, { tableTopY: TABLE_TOP_Y });
boardView.onImpact = (intensity) => audio.playClick(intensity);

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

  // AudioContext can only start after a user gesture -- hook the first one.
  const startAudioOnce = () => {
    audio.ensureStarted();
    window.removeEventListener("pointerdown", startAudioOnce);
    window.removeEventListener("keydown", startAudioOnce);
  };
  window.addEventListener("pointerdown", startAudioOnce);
  window.addEventListener("keydown", startAudioOnce);
  ui.onSoundToggle((on) => audio.setEnabled(on));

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

async function triggerAiMove() {
  game.phase = "ai_turn";
  ui.setStatus("Düşünüyor...");
  const t0 = performance.now();
  const resp = await getAgentMove(game.moves, game.agentId);
  const elapsed = performance.now() - t0;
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
  } else {
    const winner = state.result === "p1" ? 1 : 2;
    if (winner === game.humanPlayer) {
      game.score.me += 1;
      ui.showEndBanner("Kazandın!");
      audio.playWinChord();
    } else {
      game.score.ai += 1;
      ui.showEndBanner("Makine kazandı");
      audio.playLoseChord();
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
