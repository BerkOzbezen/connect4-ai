// The player's own hand: a glove + short sweater sleeve entering from the
// screen's lower right, following the hovered column, opening its fingers
// to release a red piece. Pure procedural geometry.

import * as THREE from "three";
import { colX } from "./board.js";
import { easeInOutQuad, clamp01, solveTwoBoneIK, orientSegment } from "./anim.js";

const SKIN = 0xe8b894;
const SLEEVE_COLOR = 0xb23a3a; // a warm red sweater sleeve -- matches the player's red pieces
const PIECE_COLOR = 0xd62828;
// Two bendable segments (like Deniz's arm) instead of one rigid rod: the
// hover target ranges from right next to the anchor to clear across the
// board, and a single stretched segment either looks like a giant stick or
// -- capped short -- leaves the hand floating disconnected from the sleeve.
const UPPER_LEN = 0.28;
const LOWER_LEN = 0.26;
const BEND_HINT = new THREE.Vector3(0, 1, 1).normalize();
const ZERO = new THREE.Vector3(0, 0, 0); // the anchor, in the hand's own local space

export class PlayerHand {
  /** boardTopY: world Y of the board's top edge, where the hand hovers
   * just above a column. anchor: world {x,y,z} the arm is rooted at (off
   * in the lower-right, mostly out of frame) -- the hand never strays far
   * from there. */
  constructor(scene, { boardTopY, anchor }) {
    this.boardTopY = boardTopY;
    this.anchor = new THREE.Vector3(anchor.x, anchor.y, anchor.z);

    this.restLocal = new THREE.Vector3(0.03, 0.05, -0.22); // relative to anchor
    this.group = new THREE.Group();
    this.group.position.copy(this.anchor);
    scene.add(this.group);

    this._buildSleeve();
    this._buildHand();

    this._handLocal = this.restLocal.clone();
    this._targetLocal = this.restLocal.clone();
    this._setFingers(0); // closed, holding a piece
    this._updateVisual();
  }

  _buildSleeve() {
    const sleeveMat = new THREE.MeshStandardMaterial({ color: SLEEVE_COLOR, roughness: 0.75 });
    const skinMat = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 });
    this.upperArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.026, 1, 4, 8), sleeveMat);
    this.lowerArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.02, 1, 4, 8), skinMat);
    this.upperArm.castShadow = true;
    this.lowerArm.castShadow = true;
    this.group.add(this.upperArm, this.lowerArm);
  }

  _buildHand() {
    this.handGroup = new THREE.Group();
    this.group.add(this.handGroup);

    const skinMat = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 });
    const palm = new THREE.Mesh(new THREE.SphereGeometry(0.034, 12, 8), skinMat);
    palm.scale.set(1.1, 0.75, 1.2);
    palm.castShadow = true;
    this.handGroup.add(palm);

    this.fingers = [];
    const fingerPositions = [-0.022, -0.0075, 0.0075, 0.022];
    for (const fx of fingerPositions) {
      const pivot = new THREE.Group();
      pivot.position.set(fx, 0.01, 0.028);
      this.handGroup.add(pivot);
      const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.007, 0.034, 4, 6), skinMat);
      finger.position.y = 0.02;
      finger.castShadow = true;
      pivot.add(finger);
      this.fingers.push(pivot);
    }

    const thumbPivot = new THREE.Group();
    thumbPivot.position.set(0.034, 0.005, 0.01);
    thumbPivot.rotation.z = -Math.PI / 3;
    this.handGroup.add(thumbPivot);
    const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.008, 0.026, 4, 6), skinMat);
    thumb.position.y = 0.016;
    thumbPivot.add(thumb);
    this.fingers.push(thumbPivot);

    this.piece = new THREE.Mesh(
      new THREE.CylinderGeometry(0.015, 0.015, 0.01, 20),
      new THREE.MeshPhysicalMaterial({ color: PIECE_COLOR, roughness: 0.3, clearcoat: 0.5 })
    );
    this.piece.rotation.x = Math.PI / 2;
    this.piece.position.set(0, 0.012, 0.012);
    this.handGroup.add(this.piece);
  }

  _setFingers(openAmount) {
    // 0 = curled over the held piece, 1 = fully open/spread.
    for (let i = 0; i < this.fingers.length - 1; i++) {
      this.fingers[i].rotation.x = -0.9 + openAmount * 1.3;
    }
    const thumb = this.fingers[this.fingers.length - 1];
    thumb.rotation.y = -openAmount * 0.9;
  }

  // -- public API ---------------------------------------------------------

  /** col: hovered column (0..6) or null for the resting position. */
  setHoverColumn(col) {
    if (this._dropping) return;
    this._targetLocal =
      col === null
        ? this.restLocal
        : new THREE.Vector3(colX(col) - this.anchor.x, this.boardTopY - this.anchor.y + 0.04, -this.anchor.z + 0.015);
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
    const startLocal = this._handLocal.clone();
    const step = () => {
      const t = clamp01((performance.now() - t0) / duration);
      const eased = easeInOutQuad(t);
      this._handLocal.lerpVectors(startLocal, this.restLocal, eased);
      this._updateVisual();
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

  _updateVisual() {
    const anchorLocal = ZERO;
    const elbow = solveTwoBoneIK(anchorLocal, this._handLocal, UPPER_LEN, LOWER_LEN, BEND_HINT);
    orientSegment(this.upperArm, anchorLocal, elbow);
    orientSegment(this.lowerArm, elbow, this._handLocal);
    this.handGroup.position.copy(this._handLocal);
  }

  update(dt) {
    if (!this._dropping) {
      this._handLocal.lerp(this._targetLocal, 1 - Math.exp(-8 * dt));
    }
    this._updateVisual();
  }
}
