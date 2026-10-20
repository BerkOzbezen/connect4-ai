// The 3D board: two thin panels (front/back) with aligned holes so the room
// behind is visible through them, falling pieces that slide in the gap
// between the panels, column hover highlight, and the win-line glow.
// No game rules live here -- board.js only knows how to place/animate
// pieces at (col, row) slots; main.js decides where those come from.

import * as THREE from "three";

export const COLS = 7;
export const ROWS = 6;

// Real-world scale, in meters: ~3.2cm-diameter pieces, a ~31x27cm board
// standing on a small stand. Everything below (bevels, corner radii, drop
// physics) is sized relative to this -- see createScene()'s camera framing
// for how this in turn drives a realistic eye distance (~0.6-0.8m).
const CELL = 0.037;
const HOLE_R = 0.017;
const PIECE_R = 0.016;
const PIECE_THICK = 0.012;
const FRAME_MARGIN = 0.025;
const PANEL_THICK = 0.006;
const PANEL_GAP = 0.016; // pieces (0.012 thick) slide in this gap, between the two panels
const STAND_HEIGHT = 0.02;
const GRAVITY = -9.8; // real g (m/s^2): pieces fall only a few cm, no need to exaggerate
const BOUNCE_DAMPING = 0.38;
const MAX_BOUNCES = 2;
const DROP_HEIGHT = 0.07; // meters above the top row a piece starts falling from
const SETTLE_SPEED = 0.08; // m/s; a bounce slower than this just settles

export const BOARD_HALF_W = (COLS * CELL) / 2 + FRAME_MARGIN;
export const BOARD_HALF_H = (ROWS * CELL) / 2 + FRAME_MARGIN;
// How far below the board's own origin its stand's feet reach -- callers
// that want the board resting on a table add this to the table-top Y.
export const BOARD_STAND_DROP = BOARD_HALF_H + STAND_HEIGHT;

/** World-local X of a column's center (0-based, 0 = leftmost). Exported for
 * character.js/hand.js, which both need to target columns precisely. */
export function colX(col) {
  return (col - (COLS - 1) / 2) * CELL;
}

/** World-local Y of a row's center (0-based, 0 = bottom row). Exported
 * alongside colX for the same reason (and for debug/verification tooling). */
export function rowY(row) {
  return (row - (ROWS - 1) / 2) * CELL;
}

export const HOLE_RADIUS = HOLE_R;

function roundedRectShape(halfW, halfH, r) {
  const shape = new THREE.Shape();
  shape.moveTo(-halfW + r, -halfH);
  shape.lineTo(halfW - r, -halfH);
  shape.quadraticCurveTo(halfW, -halfH, halfW, -halfH + r);
  shape.lineTo(halfW, halfH - r);
  shape.quadraticCurveTo(halfW, halfH, halfW - r, halfH);
  shape.lineTo(-halfW + r, halfH);
  shape.quadraticCurveTo(-halfW, halfH, -halfW, halfH - r);
  shape.lineTo(-halfW, -halfH + r);
  shape.quadraticCurveTo(-halfW, -halfH, -halfW + r, -halfH);
  return shape;
}

function holedPanelShape() {
  const shape = roundedRectShape(BOARD_HALF_W, BOARD_HALF_H, 0.012);
  for (let c = 0; c < COLS; c++) {
    for (let r = 0; r < ROWS; r++) {
      const hole = new THREE.Path();
      hole.absarc(colX(c), rowY(r), HOLE_R, 0, Math.PI * 2, true);
      shape.holes.push(hole);
    }
  }
  return shape;
}

/** Extrudes the holed rounded-rect shape and shifts it along Z so it spans
 * exactly [zFront, zFront - PANEL_THICK] (extrusion always grows from z=0
 * towards +Z, so panels behind the camera need a negative shift). */
function createPanelGeometry(zFront) {
  const geo = new THREE.ExtrudeGeometry(holedPanelShape(), {
    depth: PANEL_THICK,
    bevelEnabled: true,
    bevelThickness: 0.0015,
    bevelSize: 0.0015,
    bevelSegments: 2,
    curveSegments: 20,
  });
  geo.translate(0, 0, zFront - PANEL_THICK);
  return geo;
}

function createPieceGeometry() {
  const t = PIECE_THICK / 2;
  const bevel = 0.0025;
  const pts = [
    new THREE.Vector2(0, -t),
    new THREE.Vector2(PIECE_R - bevel, -t),
    new THREE.Vector2(PIECE_R, -t + bevel),
    new THREE.Vector2(PIECE_R, t - bevel),
    new THREE.Vector2(PIECE_R - bevel, t),
    new THREE.Vector2(0, t),
  ];
  const geo = new THREE.LatheGeometry(pts, 28);
  geo.rotateX(Math.PI / 2); // lathe spins around Y; we want the round face facing +Z
  return geo;
}

export class BoardView {
  /** tableTopY: world Y of the table surface the board's stand rests on. */
  constructor(scene, { tableTopY = 0 } = {}) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.position.y = tableTopY + BOARD_STAND_DROP;
    scene.add(this.group);

    this._buildPanels();
    this._buildSmokeBacking();
    this._buildStand();
    this._buildHighlights();
    this._buildHoverPlane();

    this.pieceGeometry = createPieceGeometry();
    // A tiny self-emissive safety floor (own color, not white -- see
    // highlightWin): under the now-even daytime lighting this barely
    // registers, but it keeps a piece from ever going fully black if a
    // player's head-look angle puts it deep in the board's own shadow.
    this.redMaterial = new THREE.MeshPhysicalMaterial({
      color: 0xd62828,
      emissive: 0xd62828,
      emissiveIntensity: 0.05,
      roughness: 0.3,
      metalness: 0.05,
      clearcoat: 0.6,
      clearcoatRoughness: 0.25,
    });
    this.yellowMaterial = new THREE.MeshPhysicalMaterial({
      color: 0xf6c90e,
      emissive: 0xf6c90e,
      emissiveIntensity: 0.05,
      roughness: 0.3,
      metalness: 0.05,
      clearcoat: 0.6,
      clearcoatRoughness: 0.25,
    });

    this._buildGhost();

    this.piecesGroup = new THREE.Group();
    this.group.add(this.piecesGroup);

    this.cells = Array.from({ length: COLS }, () => Array(ROWS).fill(null));
    this.falling = [];
    this.glowing = [];
    this._glowClock = 0;
    this._winSweepMesh = null;
    this._winSweepT = 0;
    this._pileConfig = null;
    this.piles = {};
    this._ghostCol = null;
    this._ghostClock = 0;
    this._speedMultiplier = 1;
  }

  /** M8.5 demo speed profiles: >1 makes the drop/bounce physics run
   * proportionally faster (time itself is scaled, not just gravity, so
   * bounces stay physically consistent at any multiplier). */
  setSpeedMultiplier(multiplier) {
    this._speedMultiplier = multiplier;
  }

  _buildPanels() {
    const material = new THREE.MeshPhysicalMaterial({
      color: 0x2563eb,
      roughness: 0.22,
      metalness: 0.1,
      clearcoat: 0.5,
      clearcoatRoughness: 0.3,
    });
    const front = new THREE.Mesh(createPanelGeometry(PANEL_GAP / 2 + PANEL_THICK), material);
    const back = new THREE.Mesh(createPanelGeometry(-PANEL_GAP / 2), material);
    for (const panel of [front, back]) {
      panel.castShadow = true;
      panel.receiveShadow = true;
      this.group.add(panel);
    }
  }

  /** A solid, unholed, dark translucent pane just behind the back panel.
   * The holes stay genuinely open (you still see depth/motion through
   * them), but whatever is visible beyond -- Berk's sweater, the room --
   * is muted and darkened by this veil instead of reading at full
   * brightness/saturation, so an empty hole never gets mistaken for a
   * piece. */
  _buildSmokeBacking() {
    const geo = new THREE.PlaneGeometry(BOARD_HALF_W * 2, BOARD_HALF_H * 2);
    const material = new THREE.MeshBasicMaterial({
      color: 0x121417,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
    });
    const panel = new THREE.Mesh(geo, material);
    panel.position.z = -PANEL_GAP / 2 - PANEL_THICK - 0.012;
    this.group.add(panel);
  }

  _buildStand() {
    const material = new THREE.MeshStandardMaterial({ color: 0x1e3a6e, roughness: 0.6, metalness: 0.2 });
    const depth = PANEL_GAP + 2 * PANEL_THICK + 0.004;
    const geo = new THREE.BoxGeometry(BOARD_HALF_W * 1.8, STAND_HEIGHT, depth);
    const stand = new THREE.Mesh(geo, material);
    stand.position.set(0, -BOARD_HALF_H - STAND_HEIGHT / 2, 0);
    stand.castShadow = true;
    stand.receiveShadow = true;
    this.group.add(stand);
  }

  _buildHighlights() {
    this.highlights = [];
    const geo = new THREE.PlaneGeometry(CELL * 0.92, ROWS * CELL + FRAME_MARGIN * 0.6);
    for (let c = 0; c < COLS; c++) {
      const material = new THREE.MeshBasicMaterial({
        color: 0x60a5fa,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geo, material);
      mesh.position.set(colX(c), 0, PANEL_GAP / 2 + PANEL_THICK + 0.001);
      mesh.visible = false;
      this.group.add(mesh);
      this.highlights.push(mesh);
    }
  }

  _buildHoverPlane() {
    const geo = new THREE.PlaneGeometry(BOARD_HALF_W * 2, BOARD_HALF_H * 2);
    const material = new THREE.MeshBasicMaterial({ visible: false });
    this.hoverPlane = new THREE.Mesh(geo, material);
    this.hoverPlane.position.set(0, 0, PANEL_GAP / 2 + PANEL_THICK + 0.01);
    this.group.add(this.hoverPlane);
  }

  /** The classic "ghost piece": a translucent red disc that hovers just
   * above the board's top edge, in the hovered column, in place of a
   * player hand/arm. Reuses the real piece geometry so it reads as "the
   * same piece, not-yet-committed" rather than a generic marker.
   *
   * M8.5 fix: at the edge columns the disc sits right in front of Berk's
   * shoulder/collar (skin-toned), and the old 0.4 opacity blended with it
   * into a washed-out pink that no longer read as "red". Raised opacity +
   * a thin light rim (a slightly larger ring just behind the disc) keeps
   * it identifiable as a red piece against any background. */
  _buildGhost() {
    const material = new THREE.MeshPhysicalMaterial({
      color: 0xd62828,
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
      roughness: 0.25,
      clearcoat: 0.5,
      emissive: 0xd62828,
      emissiveIntensity: 0.25,
    });
    this.ghostMesh = new THREE.Mesh(this.pieceGeometry, material);
    this.ghostMesh.position.z = PANEL_GAP / 2 + PANEL_THICK + 0.012;
    this.ghostMesh.visible = false;
    this.ghostMesh.renderOrder = 1;
    this.group.add(this.ghostMesh);

    const rimMaterial = new THREE.MeshBasicMaterial({
      color: 0xffe9d6,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const rimGeo = new THREE.RingGeometry(PIECE_R * 0.97, PIECE_R * 1.18, 28);
    this.ghostRim = new THREE.Mesh(rimGeo, rimMaterial);
    this.ghostRim.visible = false;
    this.ghostRim.renderOrder = 1;
    this.group.add(this.ghostRim);
  }

  /** col: hovered/chosen column (0..COLS-1) or null to hide. Never behind
   * the board plane, always just above its top edge -- see _updateGhost. */
  setGhostColumn(col) {
    this._ghostCol = col;
    this.ghostMesh.visible = col !== null;
    this.ghostRim.visible = col !== null;
    if (col !== null) {
      this.ghostMesh.position.x = colX(col);
      this.ghostRim.position.x = colX(col);
    }
  }

  _updateGhost(dt) {
    if (this._ghostCol === null) return;
    this._ghostClock += dt;
    const bob = Math.sin(this._ghostClock * 2.2) * 0.006;
    this.ghostMesh.position.y = BOARD_HALF_H + 0.028 + bob;
    this.ghostMesh.rotation.y += dt * 0.6;
    this.ghostRim.position.y = this.ghostMesh.position.y;
    this.ghostRim.position.z = this.ghostMesh.position.z - 0.003;
  }

  // -- public API -------------------------------------------------------

  /** Column index (0..COLS-1) under a local-space x coordinate from a
   * raycast hit on `hoverPlane`, or null if outside the board. */
  colFromLocalX(x) {
    const col = Math.round(x / CELL + (COLS - 1) / 2);
    if (col < 0 || col >= COLS) return null;
    return col;
  }

  setHighlight(col) {
    for (let c = 0; c < COLS; c++) {
      const active = c === col;
      this.highlights[c].material.opacity = active ? 0.16 : 0;
      this.highlights[c].visible = active;
    }
  }

  /** Decorative stacks of flat-lying pieces each player draws from --
   * "human" (red, near the player's ghost-piece side) and "ai" (yellow, near Berk).
   * `positions` is {human: {x,y,z}, ai: {x,y,z}} (world). Call once after
   * construction; reset() replenishes both back to `count` automatically. */
  setupPiles(positions, count = 21) {
    this._pileConfig = { positions, count };
    this._replenishPiles();
  }

  _replenishPiles() {
    if (!this._pileConfig) return;
    for (const role of ["human", "ai"]) {
      if (this.piles[role]) this.scene.remove(this.piles[role].group);
      this.piles[role] = this._buildPile(role, this._pileConfig.positions[role], this._pileConfig.count);
    }
  }

  _buildPile(role, position, count) {
    const group = new THREE.Group();
    group.position.copy(position);
    this.scene.add(group);
    const material = role === "human" ? this.redMaterial : this.yellowMaterial;
    const pieces = [];
    for (let i = 0; i < count; i++) {
      const mesh = new THREE.Mesh(this.pieceGeometry, material);
      mesh.rotation.x = -Math.PI / 2; // lie flat, round face up, instead of standing in a slot
      mesh.position.y = i * PIECE_THICK * 0.85;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
      pieces.push(mesh);
    }
    return {
      group,
      /** Removes and returns the top piece's mesh (or null once empty). */
      take() {
        const mesh = pieces.pop();
        if (mesh) group.remove(mesh);
        return mesh ?? null;
      },
    };
  }

  /** Drop a piece into (col, row); resolves once it has settled. `role` is
   * "human" (red) or "ai" (yellow) -- NOT the engine's 1/2 player number,
   * which player starts varies and is unrelated to piece color. */
  dropPiece(col, row, role) {
    // Cloned per piece (not shared) -- highlightWin() mutates emissive on
    // individual pieces, which would bleed into every same-colored piece if
    // they all pointed at one shared material instance.
    const material = (role === "human" ? this.redMaterial : this.yellowMaterial).clone();
    const mesh = new THREE.Mesh(this.pieceGeometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const startY = rowY(ROWS - 1) + DROP_HEIGHT;
    mesh.position.set(colX(col), startY, 0);
    this.piecesGroup.add(mesh);
    this.cells[col][row] = mesh;

    return new Promise((resolve) => {
      this.falling.push({
        mesh,
        vy: 0,
        targetY: rowY(row),
        bounces: 0,
        onSettle: resolve,
      });
    });
  }

  highlightWin(cells) {
    this.glowing = cells.map(([col, row]) => this.cells[col][row]).filter(Boolean);
    for (const mesh of this.glowing) {
      // Glow in the piece's own color, not white -- it must stay recognizably
      // red/yellow while pulsing, not wash out to a neutral color.
      mesh.material.emissive = mesh.material.color.clone();
      mesh.material.emissiveIntensity = 0;
    }
    this._glowClock = 0;
    this._buildWinSweep(cells);
  }

  _buildWinSweep(cells) {
    this._clearWinSweep();
    const [c0, r0] = cells[0];
    const [c1, r1] = cells[cells.length - 1];
    const start = new THREE.Vector3(colX(c0), rowY(r0), 0);
    const end = new THREE.Vector3(colX(c1), rowY(r1), 0);
    const length = start.distanceTo(end) + PIECE_R * 1.6;

    const geo = new THREE.CylinderGeometry(0.002, 0.002, length, 12);
    geo.rotateZ(Math.PI / 2); // cylinder's length axis becomes local X
    const material = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 });
    const mesh = new THREE.Mesh(geo, material);
    mesh.position.copy(start).lerp(end, 0.5);
    mesh.position.z = PIECE_THICK / 2 + 0.003;
    const dir = end.clone().sub(start).normalize();
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), dir);
    mesh.scale.x = 0;
    this.group.add(mesh);
    this._winSweepMesh = mesh;
    this._winSweepT = 0;
  }

  _clearWinSweep() {
    if (!this._winSweepMesh) return;
    this.group.remove(this._winSweepMesh);
    this._winSweepMesh.geometry.dispose();
    this._winSweepMesh.material.dispose();
    this._winSweepMesh = null;
  }

  reset() {
    for (const row of this.cells) row.fill(null);
    for (const mesh of this.piecesGroup.children) mesh.material.dispose();
    this.piecesGroup.clear();
    this.falling = [];
    this.glowing = [];
    this._clearWinSweep();
    this.setHighlight(null);
    this.setGhostColumn(null);
    this._replenishPiles();
  }

  update(dt) {
    this._updateFalling(dt);
    this._updateGlow(dt);
    this._updateGhost(dt);
  }

  _updateFalling(dt) {
    if (this.falling.length === 0) return;
    const sdt = dt * this._speedMultiplier;
    const remaining = [];
    for (const p of this.falling) {
      p.vy += GRAVITY * sdt;
      p.mesh.position.y += p.vy * sdt;
      if (p.mesh.position.y <= p.targetY) {
        p.mesh.position.y = p.targetY;
        const impactSpeed = Math.abs(p.vy);
        if (p.bounces < MAX_BOUNCES && impactSpeed > SETTLE_SPEED) {
          p.vy = -p.vy * BOUNCE_DAMPING;
          p.bounces += 1;
          remaining.push(p);
        } else {
          p.onSettle();
          continue;
        }
      } else {
        remaining.push(p);
      }
    }
    this.falling = remaining;
  }

  _updateGlow(dt) {
    if (this.glowing.length === 0) return;
    this._glowClock += dt;
    const pulse = 0.4 + 0.6 * Math.abs(Math.sin(this._glowClock * 4));
    for (const mesh of this.glowing) {
      mesh.material.emissiveIntensity = pulse;
    }
    if (this._winSweepMesh) {
      this._winSweepT += dt;
      const grow = Math.min(1, this._winSweepT / 0.5);
      this._winSweepMesh.scale.x = grow;
      this._winSweepMesh.material.opacity = 0.85 * grow * (0.6 + 0.4 * pulse);
    }
  }
}
