// The 3D board: frame with holes, falling pieces, column hover highlight,
// and the win-line glow. No game rules live here -- board.js only knows how
// to place/animate pieces at (col, row) slots; main.js decides where those
// come from.

import * as THREE from "three";

export const COLS = 7;
export const ROWS = 6;

const CELL = 1.0;
const HOLE_R = 0.42;
const PIECE_R = 0.38;
const PIECE_THICK = 0.22;
const FRAME_MARGIN = 0.55;
const FRAME_THICK = 0.4;
const GRAVITY = -30;
const BOUNCE_DAMPING = 0.38;
const MAX_BOUNCES = 2;

export const BOARD_HALF_W = (COLS * CELL) / 2 + FRAME_MARGIN;
export const BOARD_HALF_H = (ROWS * CELL) / 2 + FRAME_MARGIN;

function colX(col) {
  return (col - (COLS - 1) / 2) * CELL;
}

function rowY(row) {
  return (row - (ROWS - 1) / 2) * CELL;
}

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

function createFrameGeometry() {
  const shape = roundedRectShape(BOARD_HALF_W, BOARD_HALF_H, 0.35);
  for (let c = 0; c < COLS; c++) {
    for (let r = 0; r < ROWS; r++) {
      const hole = new THREE.Path();
      hole.absarc(colX(c), rowY(r), HOLE_R, 0, Math.PI * 2, true);
      shape.holes.push(hole);
    }
  }
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: FRAME_THICK,
    bevelEnabled: true,
    bevelThickness: 0.05,
    bevelSize: 0.05,
    bevelSegments: 2,
    curveSegments: 20,
  });
  geo.translate(0, 0, -FRAME_THICK / 2);
  return geo;
}

function createPieceGeometry() {
  const t = PIECE_THICK / 2;
  const bevel = 0.06;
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
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    scene.add(this.group);

    this._buildFrame();
    this._buildLegs();
    this._buildHighlights();
    this._buildHoverPlane();

    this.pieceGeometry = createPieceGeometry();
    this.redMaterial = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.35, metalness: 0.08 });
    this.yellowMaterial = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.35, metalness: 0.08 });

    this.piecesGroup = new THREE.Group();
    this.group.add(this.piecesGroup);

    this.cells = Array.from({ length: COLS }, () => Array(ROWS).fill(null));
    this.falling = [];
    this.glowing = [];
    this._glowClock = 0;
  }

  _buildFrame() {
    const material = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.5, metalness: 0.25 });
    const frame = new THREE.Mesh(createFrameGeometry(), material);
    frame.castShadow = true;
    frame.receiveShadow = true;
    this.group.add(frame);
  }

  _buildLegs() {
    const legMaterial = new THREE.MeshStandardMaterial({ color: 0x1e3a6e, roughness: 0.6, metalness: 0.2 });
    const legHeight = 1.6;
    const legGeo = new THREE.CylinderGeometry(0.12, 0.12, legHeight, 12);
    for (const sign of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, legMaterial);
      leg.position.set(sign * (BOARD_HALF_W - 0.3), -BOARD_HALF_H - legHeight / 2, 0);
      leg.castShadow = true;
      this.group.add(leg);
    }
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
      mesh.position.set(colX(c), 0, FRAME_THICK / 2 + 0.03);
      this.group.add(mesh);
      this.highlights.push(mesh);
    }
  }

  _buildHoverPlane() {
    const geo = new THREE.PlaneGeometry(BOARD_HALF_W * 2, BOARD_HALF_H * 2);
    const material = new THREE.MeshBasicMaterial({ visible: false });
    this.hoverPlane = new THREE.Mesh(geo, material);
    this.hoverPlane.position.set(0, 0, FRAME_THICK / 2 + 0.15);
    this.group.add(this.hoverPlane);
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
      this.highlights[c].material.opacity = c === col ? 0.16 : 0;
    }
  }

  /** Drop a piece into (col, row); resolves once it has settled. */
  dropPiece(col, row, player) {
    // Cloned per piece (not shared) -- highlightWin() mutates emissive on
    // individual pieces, which would bleed into every same-colored piece if
    // they all pointed at one shared material instance.
    const material = (player === 1 ? this.redMaterial : this.yellowMaterial).clone();
    const mesh = new THREE.Mesh(this.pieceGeometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const startY = rowY(ROWS - 1) + CELL * 3.5;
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
      mesh.material.emissive = new THREE.Color(0xffffff);
    }
    this._glowClock = 0;
  }

  reset() {
    for (const row of this.cells) row.fill(null);
    for (const mesh of this.piecesGroup.children) mesh.material.dispose();
    this.piecesGroup.clear();
    this.falling = [];
    this.glowing = [];
    this.setHighlight(null);
  }

  update(dt) {
    this._updateFalling(dt);
    this._updateGlow(dt);
  }

  _updateFalling(dt) {
    if (this.falling.length === 0) return;
    const remaining = [];
    for (const p of this.falling) {
      p.vy += GRAVITY * dt;
      p.mesh.position.y += p.vy * dt;
      if (p.mesh.position.y <= p.targetY) {
        p.mesh.position.y = p.targetY;
        if (p.bounces < MAX_BOUNCES && Math.abs(p.vy) > 0.4) {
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
    const intensity = 0.4 + 0.6 * Math.abs(Math.sin(this._glowClock * 4));
    for (const mesh of this.glowing) {
      mesh.material.emissiveIntensity = intensity;
    }
  }
}
