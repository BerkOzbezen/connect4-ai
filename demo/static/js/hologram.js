// Berk's "thinking" visualization: one translucent cyan bar per column,
// standing on the table in FRONT of the board (never above it -- that's
// where Berk's face is). Bar height is the agent's own analysis of that
// column (MCTS visit share for AlphaZero, normalized q for TD/minimax);
// the chosen column glows. A green ring marks the solver's best column(s)
// when the solver-hint toggle is on. Hidden entirely for agents with no
// analysis (random/heuristic).

import * as THREE from "three";
import { COLS, colX } from "./board.js";
import { clamp01 } from "./anim.js";

const BAR_MAX_HEIGHT = 0.035;
const BAR_RADIUS = 0.011;
const Z_OFFSET = 0.22; // well clear of the board's stand, on the table
const DIM_OPACITY = 0.22;
const ACTIVE_OPACITY = 0.8;
const BASE_EMISSIVE = 0.35;
const SELECTED_EMISSIVE = 1.4;
const GROW_DURATION = 0.5;
const COLOR = 0x22d3ee;
const HINT_COLOR = 0x22c55e;

function labelCanvas(text) {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 32;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, 64, 32);
  ctx.font = "bold 20px sans-serif";
  ctx.fillStyle = "#eafdff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.shadowColor = "rgba(34,211,238,0.9)";
  ctx.shadowBlur = 6;
  ctx.fillText(text, 32, 17);
  return canvas;
}

export class Hologram {
  /** tableTopY: world Y of the table surface the bars stand on. */
  constructor(scene, { tableTopY }) {
    this.group = new THREE.Group();
    this.group.position.y = tableTopY;
    scene.add(this.group);

    this.bars = [];
    this.rings = [];
    this._targetHeights = new Array(COLS).fill(0);
    this._currentHeights = new Array(COLS).fill(0);
    this._selectedCol = null;
    this._dimmed = false;
    this._pulseClock = new THREE.Clock();
    this._speedMultiplier = 1;

    this._buildBars();
    this._buildRings();
    this.hide();
  }

  _buildBars() {
    const geo = new THREE.CylinderGeometry(BAR_RADIUS, BAR_RADIUS * 1.15, 1, 12);
    geo.translate(0, 0.5, 0); // pivot at the base so scale.y grows upward
    for (let c = 0; c < COLS; c++) {
      const material = new THREE.MeshPhysicalMaterial({
        color: COLOR,
        emissive: COLOR,
        emissiveIntensity: BASE_EMISSIVE,
        transparent: true,
        opacity: DIM_OPACITY,
        roughness: 0.25,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, material);
      mesh.position.set(colX(c), 0, Z_OFFSET);
      mesh.scale.y = 0.001;
      mesh.renderOrder = 1;
      this.group.add(mesh);

      const spriteMat = new THREE.SpriteMaterial({
        map: new THREE.CanvasTexture(labelCanvas("")),
        transparent: true,
        depthWrite: false,
      });
      const label = new THREE.Sprite(spriteMat);
      label.scale.set(0.05, 0.025, 1);
      label.position.set(colX(c), 0.014, Z_OFFSET);
      label.visible = false;
      this.group.add(label);

      this.bars.push({ mesh, material, label });
    }
  }

  _buildRings() {
    const geo = new THREE.RingGeometry(BAR_RADIUS * 1.8, BAR_RADIUS * 2.6, 24);
    for (let c = 0; c < COLS; c++) {
      const material = new THREE.MeshBasicMaterial({
        color: HINT_COLOR,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, material);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.set(colX(c), 0.002, Z_OFFSET);
      mesh.visible = false;
      this.group.add(mesh);
      this.rings.push(mesh);
    }
  }

  _setLabel(bar, value) {
    if (value === null) {
      bar.label.visible = false;
      return;
    }
    bar.label.visible = true;
    const pct = Math.round(clamp01(value) * 100);
    bar.label.material.map = new THREE.CanvasTexture(labelCanvas(`%${pct}`));
    bar.label.material.needsUpdate = true;
  }

  // -- public API ---------------------------------------------------------

  /** Converts an /api/agent_move `analysis` object into 0..1 bar heights
   * per column, or null for columns with no value (illegal/no data).
   *
   * AZ (`visits` present): the TRUE visit share (visits[c] / total visits)
   * -- labels sum to ~100%. M8.5 fix: this used to normalize by the MAX
   * visit count instead of the total, which could show e.g. "%100" and
   * "%88" on two different bars at once (both just close to the best
   * column, not "88% and 100% of the search").
   * TD/minimax (`kind: "search"`): each column's own estimated win chance,
   * `(q+1)/2` -- q is already scaled to [-1,1] by
   * demo/agents_registry.py's `_normalize_scores` (divides by the
   * largest-magnitude raw score).
   * AZ with no search (`kind: "az_raw"`, sims=0): `q` here is the network's
   * raw masked POLICY probability, not a [-1,1] value-like score -- it's
   * already a 0..1 preference, so it's used directly (no (q+1)/2, which
   * would wrongly inflate e.g. a 14% preference into "57%"). */
  static heightsFromAnalysis(analysis) {
    if (!analysis || analysis.kind === "none") return null;
    if (analysis.kind === "az_mcts") {
      const total = analysis.visits.reduce((s, v) => s + (v || 0), 0);
      if (total === 0) return analysis.visits.map(() => null);
      return analysis.visits.map((v) => (v === null || v === undefined ? null : v / total));
    }
    if (analysis.kind === "az_raw") {
      return analysis.q.map((v) => (v === null || v === undefined ? null : clamp01(v)));
    }
    if (analysis.kind === "search") {
      return analysis.q.map((v) => (v === null || v === undefined ? null : clamp01((v + 1) / 2)));
    }
    return null;
  }

  /** Call right when an agent starts "thinking": collapses every bar back
   * to 0 so the next showThinking() call reads as a fresh grow-from-zero,
   * per the design brief ("çubuklar 0'dan gerçek değerlere animasyonla
   * büyür"). */
  resetForThinking() {
    this._dimmed = false;
    this._selectedCol = null;
    for (let c = 0; c < COLS; c++) {
      this._targetHeights[c] = 0;
      this.bars[c].material.opacity = ACTIVE_OPACITY;
    }
  }

  /** Call once a move's analysis is known: animates the bars from their
   * current heights to the new ones and glows `selectedCol`. `null`
   * heights (illegal columns, or no analysis at all) collapse that bar. */
  showThinking(heights, selectedCol) {
    if (!heights) {
      this.hide();
      return;
    }
    this._dimmed = false;
    this._selectedCol = selectedCol;
    for (let c = 0; c < COLS; c++) {
      const h = heights[c];
      this._targetHeights[c] = h === null ? 0 : Math.max(0.03, h);
      this.bars[c].material.opacity = ACTIVE_OPACITY;
      this._setLabel(this.bars[c], h);
    }
  }

  /** Player's turn (or no move to show yet): dim the bars but keep the
   * last known analysis visible, per the design brief. */
  setDim(dimmed) {
    this._dimmed = dimmed;
    const opacity = dimmed ? DIM_OPACITY : ACTIVE_OPACITY;
    for (const bar of this.bars) bar.material.opacity = opacity;
  }

  /** Fully hides every bar/label -- agents with no analysis, or the
   * "Düşünceyi göster" toggle switched off. The solver-hint rings are a
   * separate, independently-toggled feature (see showHint/clearHint) and
   * are NOT a child of this bars-only visibility -- both live in the same
   * three.js group, but hiding the bars must never hide the rings. */
  hide() {
    this._dimmed = true;
    this._selectedCol = null;
    for (let c = 0; c < COLS; c++) {
      this._targetHeights[c] = 0;
      this.bars[c].material.opacity = 0;
      this.bars[c].label.visible = false;
    }
    this.clearHint();
  }

  /** Green rings under the solver's best column(s), shown during the
   * player's own turn when the solver-hint toggle is on. */
  showHint(cols) {
    for (let c = 0; c < COLS; c++) {
      const active = cols.includes(c);
      this.rings[c].visible = active;
      this.rings[c].material.opacity = active ? 0.85 : 0;
    }
  }

  clearHint() {
    for (const ring of this.rings) ring.visible = false;
  }

  /** M8.5 demo speed profiles: >1 shortens the bars' grow-in animation
   * ("Hızlı: ... hologram animasyonu kısa"). */
  setSpeedMultiplier(multiplier) {
    this._speedMultiplier = multiplier;
  }

  update(dt) {
    // Per-frame exponential approach towards the target heights -- smooth,
    // self-correcting growth that stays stable even if showThinking() is
    // called again before the previous grow finished.
    const growRate = 1 - Math.exp((-dt * this._speedMultiplier) / GROW_DURATION);
    for (let c = 0; c < COLS; c++) {
      this._currentHeights[c] += (this._targetHeights[c] - this._currentHeights[c]) * growRate;
      const bar = this.bars[c];
      bar.mesh.scale.y = Math.max(0.001, this._currentHeights[c] * BAR_MAX_HEIGHT);
      bar.label.position.y = bar.mesh.scale.y + 0.016;
    }

    const pulse = this._selectedCol !== null ? 0.5 + 0.5 * Math.abs(Math.sin(this._pulseClock.getElapsedTime() * 4)) : 0;
    for (let c = 0; c < COLS; c++) {
      const isSelected = c === this._selectedCol && !this._dimmed;
      this.bars[c].material.emissiveIntensity = isSelected ? BASE_EMISSIVE + pulse * SELECTED_EMISSIVE : BASE_EMISSIVE;
    }
  }
}
