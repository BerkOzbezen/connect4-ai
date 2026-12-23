// DOM-only concerns: the start menu, the in-game HUD, the end-of-game
// banner, the about panel, and the demo-mode controls. No game rules and no
// three.js here.

const menuScreen = document.getElementById("menu-screen");
const agentCardsEl = document.getElementById("agent-cards");
const startBtn = document.getElementById("start-game-btn");

const hud = document.getElementById("game-hud");
const scoreMeEl = document.getElementById("score-me");
const scoreAiEl = document.getElementById("score-ai");
const scoreDrawEl = document.getElementById("score-draw");
const opponentNameEl = document.getElementById("opponent-name");
const statusLineEl = document.getElementById("status-line");
const newGameBtn = document.getElementById("new-game-btn");
const menuBtn = document.getElementById("menu-btn");

const endBanner = document.getElementById("end-banner");
const endMessageEl = document.getElementById("end-message");
const retryBtn = document.getElementById("retry-btn");

const hologramToggle = document.getElementById("toggle-hologram");
const solverHintToggle = document.getElementById("toggle-solver-hint");
const solverHintRow = document.getElementById("solver-hint-row");

const demoRedSelect = document.getElementById("demo-red-agent");
const demoYellowSelect = document.getElementById("demo-yellow-agent");
const startDemoBtn = document.getElementById("start-demo-btn");
const demoBadge = document.getElementById("demo-badge");

const winProbEl = document.getElementById("win-prob");
const winProbLabelTextEl = document.getElementById("win-prob-label-text");
const winProbPctEl = document.getElementById("win-prob-pct");
const winProbFillEl = document.getElementById("win-prob-fill");
const winProbSecondaryEl = document.getElementById("win-prob-secondary");

const demoSpeedHud = document.getElementById("demo-speed-hud");
const copyLastGameBtn = document.getElementById("copy-last-game-btn");

const aboutScreen = document.getElementById("about-screen");
const aboutBtn = document.getElementById("about-btn");
const aboutCloseBtn = document.getElementById("about-close-btn");
const aboutAgentListEl = document.getElementById("about-agent-list");

let selectedAgentId = null;

const STARS_FULL = "★";
const STARS_EMPTY = "☆";

export function renderAgentCards(agents) {
  agentCardsEl.innerHTML = "";
  agents.forEach((agent, i) => {
    const card = document.createElement("div");
    card.className = "agent-card";
    card.dataset.agentId = agent.id;
    const stars = STARS_FULL.repeat(agent.stars) + STARS_EMPTY.repeat(5 - agent.stars);
    card.innerHTML = `
      <div class="agent-name">${agent.name_tr}</div>
      <div class="agent-desc">${agent.description_tr}</div>
      <div class="agent-stars">${stars}</div>
    `;
    card.addEventListener("click", () => selectAgentCard(agent.id));
    agentCardsEl.appendChild(card);
    if (i === 0) selectAgentCard(agent.id);
  });
}

function selectAgentCard(agentId) {
  selectedAgentId = agentId;
  for (const card of agentCardsEl.children) {
    card.classList.toggle("selected", card.dataset.agentId === agentId);
  }
}

export function getSelectedAgentId() {
  return selectedAgentId;
}

export function getStarterChoice() {
  return document.querySelector('input[name="starter"]:checked').value;
}

export function onStartGame(callback) {
  startBtn.addEventListener("click", callback);
}

export function onNewGame(callback) {
  newGameBtn.addEventListener("click", callback);
  retryBtn.addEventListener("click", callback);
}

export function onBackToMenu(callback) {
  menuBtn.addEventListener("click", callback);
}

export function showMenu() {
  menuScreen.classList.remove("hidden");
  hud.classList.add("hidden");
  endBanner.classList.add("hidden");
  winProbEl.classList.add("hidden");
  hideDemoBadge();
}

export function setScoreLabels(meLabel, aiLabel) {
  document.getElementById("score-me-label").textContent = meLabel;
  document.getElementById("score-ai-label").textContent = aiLabel;
}

export function showGame(opponentNameTr) {
  menuScreen.classList.add("hidden");
  hud.classList.remove("hidden");
  endBanner.classList.add("hidden");
  hideDemoBadge();
  setScoreLabels("Sen", "Berk");
  opponentNameEl.textContent = `Rakip: Berk (${opponentNameTr})`;
}

export function showDemoGame(redNameTr, yellowNameTr) {
  menuScreen.classList.add("hidden");
  hud.classList.remove("hidden");
  endBanner.classList.add("hidden");
  showDemoBadge();
  setScoreLabels("Kırmızı", "Sarı (Berk)");
  opponentNameEl.textContent = `Demo: ${redNameTr} vs ${yellowNameTr}`;
}

export function setStatus(text) {
  statusLineEl.textContent = text;
}

export function updateScore(score) {
  scoreMeEl.textContent = score.me;
  scoreAiEl.textContent = score.ai;
  scoreDrawEl.textContent = score.draw;
}

export function showEndBanner(message) {
  endMessageEl.textContent = message;
  endBanner.classList.remove("hidden");
}

export function hideEndBanner() {
  endBanner.classList.add("hidden");
}

// -- toggles (hologram / solver hint) ------------------------------------

export function getHologramToggle() {
  return hologramToggle.checked;
}

export function getSolverHintToggle() {
  return solverHintToggle.checked;
}

export function hideSolverHintOption() {
  solverHintRow.classList.add("hidden");
  solverHintToggle.checked = false;
}

// -- win-probability indicator --------------------------------------------

/** result: null to hide the indicator (no analysis available this turn),
 * or {label, primaryPct, secondaryPct}. `label` is the full prefix text,
 * e.g. "Berk'in kazanma tahmini" or "Sarı (AlphaZero-200) kazanma
 * tahmini" in demo mode -- callers decide this since it depends on game
 * mode/agent name, not something ui.js knows on its own. */
export function updateWinProb(result) {
  if (!result) {
    winProbEl.classList.add("hidden");
    return;
  }
  winProbEl.classList.remove("hidden");
  winProbLabelTextEl.textContent = result.label;
  winProbPctEl.textContent = `%${result.primaryPct}`;
  winProbFillEl.style.width = `${result.primaryPct}%`;
  if (result.secondaryPct !== null && result.secondaryPct !== undefined) {
    winProbSecondaryEl.textContent = `Sezgi: %${result.secondaryPct}`;
    winProbSecondaryEl.classList.remove("hidden");
  } else {
    winProbSecondaryEl.classList.add("hidden");
  }
}

// -- demo mode --------------------------------------------------------

export function renderDemoAgentOptions(agents) {
  for (const select of [demoRedSelect, demoYellowSelect]) {
    select.innerHTML = "";
    for (const agent of agents) {
      const opt = document.createElement("option");
      opt.value = agent.id;
      opt.textContent = agent.name_tr;
      select.appendChild(opt);
    }
  }
  // Sensible defaults: a weaker agent for red, the strongest for yellow/Berk.
  demoRedSelect.value = agents[0]?.id ?? "";
  demoYellowSelect.value = agents[agents.length - 1]?.id ?? "";
}

export function getDemoRedAgentId() {
  return demoRedSelect.value;
}

export function getDemoYellowAgentId() {
  return demoYellowSelect.value;
}

export function getDemoSpeed() {
  return document.querySelector('input[name="demo-speed"]:checked').value;
}

/** Fires whenever ANY "demo-speed" radio changes (menu copy or the live
 * in-HUD copy -- same `name`, so the browser already keeps their checked
 * state in sync; this just lets main.js react immediately). */
export function onDemoSpeedChange(callback) {
  for (const input of document.querySelectorAll('input[name="demo-speed"]')) {
    input.addEventListener("change", () => callback(getDemoSpeed()));
  }
}

export function onStartDemo(callback) {
  startDemoBtn.addEventListener("click", callback);
}

export function showDemoBadge() {
  demoBadge.classList.remove("hidden");
  demoSpeedHud.classList.remove("hidden");
}

export function hideDemoBadge() {
  demoBadge.classList.add("hidden");
  demoSpeedHud.classList.add("hidden");
}

// -- about panel --------------------------------------------------------

export function renderAboutAgentList(agents) {
  aboutAgentListEl.innerHTML = "";
  for (const agent of agents) {
    const li = document.createElement("li");
    li.innerHTML = `<strong>${agent.name_tr}:</strong> ${agent.description_tr}`;
    aboutAgentListEl.appendChild(li);
  }
}

export function onAboutOpen(callback) {
  aboutBtn.addEventListener("click", callback);
}

export function showAbout() {
  menuScreen.classList.add("hidden");
  aboutScreen.classList.remove("hidden");
}

export function hideAbout() {
  aboutScreen.classList.add("hidden");
  menuScreen.classList.remove("hidden");
}

export function onAboutClose(callback) {
  aboutCloseBtn.addEventListener("click", callback);
}

// -- last-game-moves copy button ------------------------------------------

let lastGameMoves = null;

/** Called once a game finishes; enables the menu's copy button. */
export function setLastGameMoves(moves) {
  lastGameMoves = moves;
  copyLastGameBtn.disabled = !moves;
}

/** Self-contained: copies demo/server.py's `moves` string for the most
 * recently finished game to the clipboard. No game-state knowledge needed
 * from main.js beyond calling setLastGameMoves() when a game ends. */
export function wireCopyLastGameButton() {
  copyLastGameBtn.addEventListener("click", async () => {
    if (!lastGameMoves) return;
    try {
      await navigator.clipboard.writeText(lastGameMoves);
      const original = copyLastGameBtn.textContent;
      copyLastGameBtn.textContent = "Kopyalandı!";
      setTimeout(() => {
        copyLastGameBtn.textContent = original;
      }, 1500);
    } catch (err) {
      // Clipboard permission denied/unavailable -- not worth a hard error.
    }
  });
}
