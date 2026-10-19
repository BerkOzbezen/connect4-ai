// DOM-only concerns: the start menu, the in-game HUD, and the end-of-game
// banner. No game rules and no three.js here.

const menuScreen = document.getElementById("menu-screen");
const agentCardsEl = document.getElementById("agent-cards");
const startBtn = document.getElementById("start-game-btn");
const soundToggle = document.getElementById("sound-toggle");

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

export function onSoundToggle(callback) {
  soundToggle.addEventListener("change", () => callback(soundToggle.checked));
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
}

export function showGame(opponentNameTr) {
  menuScreen.classList.add("hidden");
  hud.classList.remove("hidden");
  endBanner.classList.add("hidden");
  opponentNameEl.textContent = `Rakip: ${opponentNameTr}`;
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
