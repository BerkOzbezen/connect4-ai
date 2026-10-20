// "Berk": the opponent character. Nintendo Mii / Playmobil-style -- big
// round head, simple sweater body, chunky 2-segment arms, no attempt at
// realism (a realistic human face at this scale reads as unsettling, not
// charming). Pure procedural geometry, no external assets.
//
// Public API used by main.js:
//   update(dt)                         -- call every frame
//   setIdle()                          -- resting pose, breathing + blinking
//   watchColumn(col | null)            -- eyes track a column (player's hover)
//   startThinking(legalCols)           -- furrowed brow, glances between columns
//   setCandidateColumns(cols)          -- once the AI's analysis is known, glance these instead
//   reachAndRelease(col) -> Promise    -- resolves the instant the piece should start falling
//   react(kind)                        -- "win" | "lose" | "draw" | "block" | "threat" | "worried"

import * as THREE from "three";
import { colX } from "./board.js";
import { solveTwoBoneIK, orientSegment, easeInOutQuad, Timer, clamp01 } from "./anim.js";

const SKIN = 0xe8b894;
const HAIR = 0x4a3222;
// Deliberately NOT red or yellow -- those are reserved for the pieces, and
// Berk's own sweater is visible through the board's holes at this scale.
// A calm petrol green stays clearly distinct from both piece colors.
const SWEATER = 0x2d5a4f;
const MOUTH_COLOR = 0x6b3a2e;

const UPPER_ARM_LEN = 0.3;
const LOWER_ARM_LEN = 0.28;
const SHOULDER_X = 0.1;
const SHOULDER_Y = 0.3;

/** Resting-hand offset from the shoulder, in the character's own local
 * space. Deliberately far below the table-top plane (not just below the
 * shoulder) -- a hand merely "a bit lower" still lands just above the
 * table, in clear view beside the board and visible through its holes
 * (both are governed by screen-space alignment, not depth). Dropped into
 * the lap like this, the tabletop itself occludes it from the near-head-on
 * camera, exactly like a real photo of someone with their hands below the
 * table. */
function REST_ARM_OFFSET(side) {
  return new THREE.Vector3(side * 0.1, -0.5, 0.02);
}

function segmentMesh(radius, material) {
  const geo = new THREE.CapsuleGeometry(radius, 1, 4, 8);
  // CapsuleGeometry's "height" of 1 is the straight part only; orientSegment
  // scales Y to the true segment length, which also stretches the end caps
  // slightly -- an acceptable simplification for small chunky limbs.
  const mesh = new THREE.Mesh(geo, material);
  mesh.castShadow = true;
  return mesh;
}

function mouthGeometry(kind) {
  const w = 0.022;
  const h = 0.012;
  if (kind === "o") return new THREE.CircleGeometry(h * 1.15, 14);
  const shape = new THREE.Shape();
  if (kind === "smile") {
    shape.moveTo(-w, 0);
    shape.quadraticCurveTo(0, -h * 2.2, w, 0);
    shape.quadraticCurveTo(0, -h * 0.6, -w, 0);
  } else if (kind === "bigSmile") {
    shape.moveTo(-w * 1.25, 0);
    shape.quadraticCurveTo(0, -h * 3.2, w * 1.25, 0);
    shape.quadraticCurveTo(0, h * 0.6, -w * 1.25, 0);
  } else if (kind === "sad") {
    shape.moveTo(-w, 0);
    shape.quadraticCurveTo(0, h * 2.2, w, 0);
    shape.quadraticCurveTo(0, h * 0.6, -w, 0);
  } else {
    // neutral
    shape.moveTo(-w * 0.8, -h * 0.18);
    shape.lineTo(w * 0.8, -h * 0.18);
    shape.lineTo(w * 0.8, h * 0.18);
    shape.lineTo(-w * 0.8, h * 0.18);
  }
  return new THREE.ShapeGeometry(shape);
}

export class Character {
  /** boardTopY/boardCenterY: world Y of the board's top edge / vertical
   * center, so the reach animation's arc stays correctly above the board
   * regardless of board scale. seatPosition: {x,y,z} world seat position. */
  constructor(scene, { boardTopY, boardCenterY, seatPosition }) {
    this.boardTopY = boardTopY;
    this.boardCenterY = boardCenterY;

    this.group = new THREE.Group();
    this.group.position.set(seatPosition.x, seatPosition.y, seatPosition.z);
    scene.add(this.group);

    this._buildBody();
    this._buildArms();
    this._buildFace();

    this.state = "idle";
    this._blinkTimer = new Timer(0);
    this._scheduleBlink();
    this._breatheClock = new THREE.Clock();

    this._lookTarget = new THREE.Vector3(0, this.boardCenterY, this.group.position.z + 0.4);
    this._lookCurrent = this._lookTarget.clone();

    this._scanCols = [];
    this._scanTimer = new Timer(0.35);
    this._scanIndex = 0;

    this._reactTimer = new Timer(0);
    this._reactKind = null;
    this._reactBounce = 0;
    this._speedMultiplier = 1;
  }

  /** M8.5 demo speed profiles: >1 shortens the reach/retract arm animation
   * proportionally (fast mode's "düşme animasyonu 2 kat hızlı" extends
   * naturally to Berk's own arm, or his turns would still dominate a
   * fast-mode move's wall-clock time). */
  setSpeedMultiplier(multiplier) {
    this._speedMultiplier = multiplier;
  }

  // -- construction -----------------------------------------------------

  _buildBody() {
    const sweaterMat = new THREE.MeshStandardMaterial({ color: SWEATER, roughness: 0.75 });
    const torso = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.3, 0.17), sweaterMat);
    torso.position.y = 0.15;
    torso.castShadow = true;
    this.group.add(torso);

    const neck = new THREE.Mesh(
      new THREE.CylinderGeometry(0.035, 0.04, 0.05, 10),
      new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 })
    );
    neck.position.y = 0.26;
    this.group.add(neck);

    // Raised well clear of the torso: from the near-head-on camera, the
    // board's top edge sits close to this height, so the whole face (down
    // to the chin/mouth) needs a real margin above it or it reads through
    // the holes instead of over the top of the board.
    this.headGroup = new THREE.Group();
    this.headGroup.position.y = 0.42;
    this.group.add(this.headGroup);

    const head = new THREE.Mesh(
      new THREE.SphereGeometry(0.13, 20, 16),
      new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.75 })
    );
    head.castShadow = true;
    this.headGroup.add(head);

    // Smooth hair: one cap (top/back/sides) + one fringe band (forehead) --
    // not a scatter of separate balls.
    const hairMat = new THREE.MeshStandardMaterial({ color: HAIR, roughness: 0.6 });
    const hairCap = new THREE.Mesh(new THREE.SphereGeometry(0.137, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.64), hairMat);
    hairCap.rotation.x = Math.PI;
    hairCap.position.set(0, 0.05, -0.01);
    this.headGroup.add(hairCap);

    const fringe = new THREE.Mesh(new THREE.SphereGeometry(0.078, 14, 10), hairMat);
    fringe.scale.set(1, 0.5, 0.55);
    fringe.position.set(0, 0.095, 0.095);
    this.headGroup.add(fringe);
  }

  _buildArms() {
    this.arms = {};
    for (const side of [-1, 1]) {
      const skinMat = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 });
      const sleeveMat = new THREE.MeshStandardMaterial({ color: SWEATER, roughness: 0.75 });
      const shoulder = new THREE.Vector3(side * SHOULDER_X, SHOULDER_Y, 0.03);

      const upper = segmentMesh(0.032, sleeveMat);
      const lower = segmentMesh(0.026, skinMat);
      this.group.add(upper, lower);

      const hand = new THREE.Group();
      const palm = new THREE.Mesh(new THREE.SphereGeometry(0.032, 10, 8), skinMat);
      palm.scale.set(1, 0.8, 1.1);
      hand.add(palm);
      const thumb = new THREE.Mesh(new THREE.SphereGeometry(0.012, 8, 6), skinMat);
      thumb.position.set(side * 0.025, 0.01, 0.015);
      hand.add(thumb);
      this.group.add(hand);

      // Bowed strongly outward (not just downward): the idle arm swings from
      // shoulder to lap almost vertically, and the shoulder itself sits
      // within the board's own column span -- a straight-down elbow would
      // cross behind the board's hole grid along the way and peek through.
      // Bowing the elbow out past the board's half-width keeps the whole
      // forearm outside every hole's line of sight, not just the hand's
      // final resting spot.
      this.arms[side] = { shoulder, upper, lower, hand, restElbowHint: new THREE.Vector3(side * 0.5, -0.75, 0.15).normalize() };
    }
    this.activeArmSide = 1;
    this._poseArmsRest();
  }

  _buildFace() {
    const whiteMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4 });
    const pupilMat = new THREE.MeshStandardMaterial({ color: 0x241a14, roughness: 0.3 });
    const lidMat = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 });
    const browMat = new THREE.MeshStandardMaterial({ color: HAIR, roughness: 0.6 });

    this.eyes = {};
    for (const side of [-1, 1]) {
      const eyeGroup = new THREE.Group();
      eyeGroup.position.set(side * 0.05, 0.015, 0.118);
      this.headGroup.add(eyeGroup);

      const white = new THREE.Mesh(new THREE.SphereGeometry(0.022, 12, 10), whiteMat);
      white.scale.set(1, 1.15, 0.7);
      eyeGroup.add(white);

      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.01, 8, 8), pupilMat);
      pupil.position.z = 0.014;
      eyeGroup.add(pupil);

      const lid = new THREE.Mesh(new THREE.SphereGeometry(0.025, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2), lidMat);
      lid.rotation.x = -Math.PI / 2;
      lid.position.z = 0.006;
      lid.scale.set(1.05, 0.8, 1);
      lid.visible = false;
      eyeGroup.add(lid);

      const brow = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.01, 0.012), browMat);
      brow.position.set(side * 0.05, 0.048, 0.122);
      this.headGroup.add(brow);

      this.eyes[side] = { group: eyeGroup, pupil, lid, brow, browBaseY: brow.position.y };
    }

    this.mouthKinds = ["neutral", "smile", "bigSmile", "sad", "o"];
    this.mouths = {};
    for (const kind of this.mouthKinds) {
      const mesh = new THREE.Mesh(mouthGeometry(kind), new THREE.MeshBasicMaterial({ color: MOUTH_COLOR }));
      mesh.position.set(0, -0.078, 0.122);
      mesh.visible = kind === "neutral";
      this.headGroup.add(mesh);
      this.mouths[kind] = mesh;
    }
    this._mouthKind = "neutral";
  }

  _setMouth(kind) {
    if (this._mouthKind === kind) return;
    this.mouths[this._mouthKind].visible = false;
    this.mouths[kind].visible = true;
    this._mouthKind = kind;
  }

  _setBrows(rotZ, yOffset) {
    for (const side of [-1, 1]) {
      const eye = this.eyes[side];
      eye.brow.rotation.z = side * rotZ;
      eye.brow.position.y = eye.browBaseY + yOffset;
    }
  }

  // -- idle/blink/breathing ------------------------------------------------

  _scheduleBlink() {
    this._blinkTimer.start(2.5 + Math.random() * 3);
  }

  _updateBlink(dt) {
    this._blinkTimer.update(dt);
    if (this._blinkTimer.done) {
      this._blink();
      this._scheduleBlink();
    }
  }

  _blink() {
    for (const side of [-1, 1]) this.eyes[side].lid.visible = true;
    setTimeout(() => {
      for (const side of [-1, 1]) this.eyes[side].lid.visible = false;
    }, 110);
  }

  // -- looking --------------------------------------------------------------

  _columnWorldTarget(col) {
    return new THREE.Vector3(
      this.group.position.x + colX(col),
      this.boardCenterY,
      0
    );
  }

  watchColumn(col) {
    if (this.state === "thinking" || this.state === "moving" || this.state === "reacting") return;
    this._lookTarget = col === null ? new THREE.Vector3(0, this.boardCenterY, this.group.position.z + 0.4) : this._columnWorldTarget(col);
  }

  _updateLook(dt) {
    this._lookCurrent.lerp(this._lookTarget, 1 - Math.exp(-6 * dt));
    const headPos = new THREE.Vector3();
    this.headGroup.getWorldPosition(headPos);
    const dir = this._lookCurrent.clone().sub(headPos);
    const horiz = THREE.MathUtils.clamp(dir.x / 0.5, -1, 1);
    const vert = THREE.MathUtils.clamp(dir.y / 0.5, -1, 1);
    for (const side of [-1, 1]) {
      const pupil = this.eyes[side].pupil;
      pupil.position.x = horiz * 0.009;
      pupil.position.y = vert * 0.009;
    }
    // Subtle head turn follows the gaze too, more readable from a distance.
    this.headGroup.rotation.y = horiz * 0.18;
    this.headGroup.rotation.x = -vert * 0.1;
  }

  // -- thinking ---------------------------------------------------------

  startThinking(legalCols) {
    this.state = "thinking";
    this._setBrows(0.35, -0.006);
    this._setMouth("neutral");
    this.mouths.neutral.rotation.z = 0; // clears a lingering "worried" tilt
    // A hand-to-chin pose would sit level with the torso, well below the
    // board's top edge, and be invisible from this near-head-on camera --
    // a slight head tilt reads as "thinking" without needing a pose nobody
    // would see.
    this.headGroup.rotation.z = 0.09;
    this._scanCols = legalCols && legalCols.length ? legalCols : [3];
    this._scanIndex = 0;
    this._scanTimer.start(0.4);
    this.watchColumnDuringThinking(this._scanCols[0]);
  }

  watchColumnDuringThinking(col) {
    this._lookTarget = this._columnWorldTarget(col);
  }

  setCandidateColumns(cols) {
    if (cols && cols.length) {
      this._scanCols = cols;
      this._scanIndex = 0;
      this._scanTimer.start(0.32);
    }
  }

  _updateThinking(dt) {
    this._scanTimer.update(dt);
    if (this._scanTimer.done) {
      this._scanIndex = (this._scanIndex + 1) % this._scanCols.length;
      this.watchColumnDuringThinking(this._scanCols[this._scanIndex]);
      this._scanTimer.start(0.32 + Math.random() * 0.18);
    }
  }

  // -- reaching / dropping ------------------------------------------------

  _poseArmsRest() {
    for (const side of [-1, 1]) {
      const arm = this.arms[side];
      const target = arm.shoulder.clone().add(REST_ARM_OFFSET(side));
      const elbow = solveTwoBoneIK(arm.shoulder, target, UPPER_ARM_LEN, LOWER_ARM_LEN, arm.restElbowHint);
      this._applyArmPose(side, elbow, target);
    }
  }

  _applyArmPose(side, elbowLocal, handLocal) {
    const arm = this.arms[side];
    const shoulderWorld = this.group.localToWorld(arm.shoulder.clone());
    const elbowWorld = this.group.localToWorld(elbowLocal.clone());
    const handWorld = this.group.localToWorld(handLocal.clone());
    orientSegment(arm.upper, shoulderWorld, elbowWorld);
    orientSegment(arm.lower, elbowWorld, handWorld);
    this.group.worldToLocal(arm.upper.position);
    this.group.worldToLocal(arm.lower.position);
    arm.hand.position.copy(handLocal);
  }

  /** Debug-only: snaps the active arm straight to full reach extension for
   * `col` with no animation -- for deterministic screenshot verification,
   * where racing the timed reachAndRelease()/retract() animation against
   * screenshot capture is flaky (data updates a render tick before the
   * canvas actually paints it). */
  debugPoseReachFull(col) {
    // update() re-applies _poseArmsRest() every frame while state is
    // "idle" -- without this, the pose set below is overwritten before the
    // next render.
    this.state = "moving";
    const side = this.activeArmSide;
    const target = new THREE.Vector3(
      colX(col) - this.group.position.x,
      this.boardTopY - this.group.position.y + 0.05,
      -this.group.position.z + 0.02
    );
    const elbowHint = new THREE.Vector3(0, 1, -1).normalize();
    const elbow = solveTwoBoneIK(this.arms[side].shoulder, target, UPPER_ARM_LEN, LOWER_ARM_LEN, elbowHint);
    this._applyArmPose(side, elbow, target);
  }

  /** Reach the active arm over the board to `col` and release the piece.
   * Resolves the instant the piece should start falling (board.js's own
   * drop physics takes over from there); the retract keeps animating on
   * its own afterwards without needing to be awaited. */
  reachAndRelease(col) {
    this.state = "moving";
    this.headGroup.rotation.z = 0;
    this.watchColumnDuringThinking(col);
    this._setMouth("neutral");
    this._setBrows(0.1, 0);

    const side = this.activeArmSide;
    const target = new THREE.Vector3(
      colX(col) - this.group.position.x,
      this.boardTopY - this.group.position.y + 0.05,
      -this.group.position.z + 0.02
    );
    const elbowHint = new THREE.Vector3(0, 1, -1).normalize();

    return new Promise((resolve) => {
      const reachDuration = 0.55 / this._speedMultiplier;
      const t0 = performance.now();
      const step = () => {
        const t = clamp01((performance.now() - t0) / 1000 / reachDuration);
        const eased = easeInOutQuad(t);
        const rest = this.arms[side].shoulder.clone().add(REST_ARM_OFFSET(side));
        const handLocal = rest.clone().lerp(target, eased);
        const elbow = solveTwoBoneIK(this.arms[side].shoulder, handLocal, UPPER_ARM_LEN, LOWER_ARM_LEN, elbowHint);
        this._applyArmPose(side, elbow, handLocal);
        if (t < 1) {
          requestAnimationFrame(step);
        } else {
          resolve();
          this._retract(side);
        }
      };
      step();
    });
  }

  _retract(side) {
    const retractDuration = 0.45 / this._speedMultiplier;
    const t0 = performance.now();
    const target = this.arms[side].shoulder.clone().add(REST_ARM_OFFSET(side));
    const startLocal = this.arms[side].hand.position.clone();
    const elbowHint = this.arms[side].restElbowHint;
    const step = () => {
      const t = clamp01((performance.now() - t0) / 1000 / retractDuration);
      const eased = easeInOutQuad(t);
      const handLocal = startLocal.clone().lerp(target, eased);
      const elbow = solveTwoBoneIK(this.arms[side].shoulder, handLocal, UPPER_ARM_LEN, LOWER_ARM_LEN, elbowHint);
      this._applyArmPose(side, elbow, handLocal);
      if (t < 1) {
        requestAnimationFrame(step);
      } else if (this.state === "moving") {
        this.setIdle();
      }
    };
    step();
  }

  // -- reactions --------------------------------------------------------

  react(kind) {
    this.state = "reacting";
    this._reactKind = kind;
    // M8.5: "block"/"worried" were hard to tell apart from this camera
    // distance -- at least 1.5s on screen (was 1.1s) and roughly 2x the
    // brow rotation/lift (see the rotZ/yOff table below) so they actually
    // read instead of blending into "thinking".
    this._reactTimer.start(kind === "win" || kind === "lose" ? 2.2 : 1.5);
    if (kind === "win") this._setMouth("bigSmile");
    else if (kind === "lose") this._setMouth("sad");
    else if (kind === "draw") this._setMouth("neutral");
    else if (kind === "block") this._setMouth("o");
    else if (kind === "threat") this._setMouth("smile");
    else if (kind === "worried") this._setMouth("neutral");
    const rotZ = kind === "lose" ? -0.25 : kind === "block" ? 0.4 : kind === "worried" ? -0.3 : 0;
    const yOff = kind === "block" ? 0.02 : kind === "worried" ? 0.032 : 0;
    this._setBrows(rotZ, yOff);
    // A slight downward mouth tilt reads as "uneasy" without going all the
    // way to the full "sad" shape (already reserved for "lose"). Always
    // targets the neutral mesh specifically (not "whichever mouth is
    // current"), since that's the only shape "worried" ever uses -- and is
    // reset on every OTHER kind so it can never linger into a later idle/
    // thinking/other-reaction neutral mouth.
    this.mouths.neutral.rotation.z = kind === "worried" ? 0.18 : 0;
    this._reactBounce = 0;
  }

  _updateReacting(dt) {
    this._reactTimer.update(dt);
    this._reactBounce += dt;
    if (this._reactKind === "win") {
      this.group.position.y = this.group.userData.baseY + Math.abs(Math.sin(this._reactBounce * 10)) * 0.012;
    } else if (this._reactKind === "lose") {
      this.headGroup.rotation.z = Math.sin(this._reactBounce * 2) * 0.05;
    }
    if (this._reactTimer.done) this.setIdle();
  }

  setIdle() {
    this.state = "idle";
    this._setMouth("neutral");
    this.mouths.neutral.rotation.z = 0; // clears a lingering "worried" tilt
    this._setBrows(0, 0);
    this.group.position.y = this.group.userData.baseY ?? this.group.position.y;
    this.headGroup.rotation.z = 0;
  }

  // -- main loop ----------------------------------------------------------

  update(dt) {
    if (this.group.userData.baseY === undefined) this.group.userData.baseY = this.group.position.y;
    const breathe = Math.sin(this._breatheClock.getElapsedTime() * 1.1) * 0.004;
    if (this.state !== "reacting") this.group.position.y = this.group.userData.baseY + breathe;

    this._updateBlink(dt);
    this._updateLook(dt);

    if (this.state === "thinking") this._updateThinking(dt);
    if (this.state === "reacting") this._updateReacting(dt);
    if (this.state === "idle") this._poseArmsRest();
  }
}
