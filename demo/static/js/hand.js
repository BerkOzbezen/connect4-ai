// The player's own hand: just a hand + a short wrist cuff (no long arm/
// sleeve), the way a first-person viewmodel would be built. Rigidly
// repositioned between a resting pose (near the red pile) and a hover pose
// just above/in front of the hovered column -- never behind the board
// plane, never far above its top edge.

import * as THREE from "three";
import { colX } from "./board.js";
import { easeInOutQuad, clamp01 } from "./anim.js";

const SKIN = 0xe8b894;
const CUFF_COLOR = 0x5a6b78; // neutral denim/gray -- never red or yellow
const PIECE_COLOR = 0xd62828;

// Real-world hand scale (meters): ~8.5cm palm width, ~18cm total length.
const PALM_WIDTH = 0.085;
const PALM_HEIGHT = 0.1;
const FINGER_LEN = 0.075;

// How far above the board's top edge / in front of its face the hand's
// own origin (mid-palm) hovers while picking a column. Kept small -- the
// fingers/held piece extend a further ~6-7cm above this origin, and the
// whole hand must rise at most ~10cm above the board's top edge in total.
const HOVER_ABOVE_BOARD = 0.005;
const HOVER_IN_FRONT = 0.045;

export class PlayerHand {
  /** boardTopY: world Y of the board's top edge. restPosition: world
   * {x,y,z} the hand idles at (near the player's own piece pile). */
  constructor(scene, { boardTopY, restPosition }) {
    this.boardTopY = boardTopY;
    this.rest = new THREE.Vector3(restPosition.x, restPosition.y, restPosition.z);

    this.group = new THREE.Group();
    scene.add(this.group);

    this._buildHand();

    this._current = this.rest.clone();
    this._target = this.rest.clone();
    this.group.position.copy(this._current);
    this._setFingers(0); // closed, holding a piece
  }

  _buildHand() {
    const skinMat = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 });

    // Short cuff at the wrist -- a band, not a sleeve/arm reaching offscreen.
    const cuffMat = new THREE.MeshStandardMaterial({ color: CUFF_COLOR, roughness: 0.8 });
    const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.048, 0.035, 14), cuffMat);
    cuff.position.y = -PALM_HEIGHT / 2 - 0.012;
    cuff.castShadow = true;
    this.group.add(cuff);

    const palm = new THREE.Mesh(new THREE.SphereGeometry(PALM_WIDTH / 2, 12, 8), skinMat);
    palm.scale.set(1, PALM_HEIGHT / PALM_WIDTH, 0.75);
    palm.castShadow = true;
    this.group.add(palm);

    // Fingers wrap from behind (-Z, away from the camera) over the top;
    // the thumb presses the piece from the front (+Z, camera side) -- so
    // the piece reads as held upright and facing the viewer, like the
    // board's own pieces.
    this.fingers = [];
    const fingerXs = [-0.021, -0.007, 0.007, 0.021];
    for (const fx of fingerXs) {
      const pivot = new THREE.Group();
      pivot.position.set(fx, PALM_HEIGHT * 0.3, -0.012);
      this.group.add(pivot);
      const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.008, FINGER_LEN * 0.55, 4, 6), skinMat);
      finger.position.y = FINGER_LEN * 0.3;
      finger.castShadow = true;
      pivot.add(finger);
      this.fingers.push(pivot);
    }

    const thumbPivot = new THREE.Group();
    thumbPivot.position.set(0.028, -0.01, 0.048);
    thumbPivot.rotation.z = -Math.PI / 3.4;
    this.group.add(thumbPivot);
    const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.01, 0.024, 4, 6), skinMat);
    thumb.position.y = 0.016;
    thumbPivot.add(thumb);
    this.fingers.push(thumbPivot);

    // The held piece: a flat disc facing the camera, exactly like a board
    // piece standing in its slot (rotateX below points its round faces
    // along +-Z, not the cylinder's default +-Y).
    this.piece = new THREE.Mesh(
      new THREE.CylinderGeometry(0.016, 0.016, 0.012, 20),
      new THREE.MeshPhysicalMaterial({ color: PIECE_COLOR, roughness: 0.3, clearcoat: 0.5 })
    );
    this.piece.rotation.x = Math.PI / 2;
    // In front of the palm's own front surface (sphere radius*zScale ~=
    // 0.032) so it actually reads as held in front of the hand, not
    // swallowed inside the palm mesh.
    this.piece.position.set(0, PALM_HEIGHT * 0.15, 0.038);
    this.group.add(this.piece);
  }

  _setFingers(openAmount) {
    // 0 = curled over the held piece, 1 = open/spread to release it.
    for (let i = 0; i < this.fingers.length - 1; i++) {
      this.fingers[i].rotation.x = -1.1 + openAmount * 1.5;
    }
    const thumb = this.fingers[this.fingers.length - 1];
    thumb.rotation.y = -openAmount * 0.9;
  }

  // -- public API ---------------------------------------------------------

  /** col: hovered column (0..6) or null for the resting position. The
   * target always stays in front of the board's face (+Z) and only a few
   * centimeters above its top edge -- never behind the panels, never up
   * near Deniz's head. */
  setHoverColumn(col) {
    if (this._dropping) return;
    this._target =
      col === null ? this.rest : new THREE.Vector3(colX(col), this.boardTopY + HOVER_ABOVE_BOARD, HOVER_IN_FRONT);
  }

  /** Opens the fingers, releases the piece (caller drives the actual physics
   * drop in board.js), then curls back up and returns to rest to "take" a
   * new piece. Resolves once the piece should be considered released. */
  dropAndReturn() {
    this._dropping = true;
    const openDuration = 220;
    const t0 = performance.now();
    return new Promise((resolve) => {
      const openStep = () => {
        const t = clamp01((performance.now() - t0) / openDuration);
        this._setFingers(easeInOutQuad(t));
        if (t < 1) {
          requestAnimationFrame(openStep);
        } else {
          this.piece.visible = false;
          resolve();
          this._returnToRest();
        }
      };
      openStep();
    });
  }

  _returnToRest() {
    const t0 = performance.now();
    const duration = 420;
    const startPos = this._current.clone();
    const step = () => {
      const t = clamp01((performance.now() - t0) / duration);
      const eased = easeInOutQuad(t);
      this._current.lerpVectors(startPos, this.rest, eased);
      this.group.position.copy(this._current);
      if (t < 1) {
        requestAnimationFrame(step);
      } else {
        this._dropping = false;
        this.piece.visible = true;
        this._setFingers(0);
      }
    };
    step();
  }

  update(dt) {
    if (!this._dropping) {
      this._current.lerp(this._target, 1 - Math.exp(-8 * dt));
      this.group.position.copy(this._current);
    }
  }
}
