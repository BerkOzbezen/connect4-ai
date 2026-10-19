// Small animation helpers shared by character.js and hand.js: easing
// functions and a 2-bone IK solver for stylized (non-skinned) arms built
// from two simple segment meshes oriented directly with quaternions, not a
// bone hierarchy -- appropriate for chunky, toy-proportioned limbs.

import * as THREE from "three";

export function easeInOutQuad(t) {
  return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
}

export function easeOutBack(t) {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

export function easeOutCubic(t) {
  return 1 - Math.pow(1 - t, 3);
}

export function clamp01(t) {
  return Math.min(1, Math.max(0, t));
}

/** A one-shot timer: call update(dt) each frame, read .t (0..1 raw) and
 * .done. Start a new one with .start(). */
export class Timer {
  constructor(duration) {
    this.duration = duration;
    this.elapsed = duration; // starts "done"
  }

  start(duration) {
    if (duration !== undefined) this.duration = duration;
    this.elapsed = 0;
  }

  update(dt) {
    this.elapsed = Math.min(this.duration, this.elapsed + dt);
  }

  get t() {
    return this.duration <= 0 ? 1 : this.elapsed / this.duration;
  }

  get done() {
    return this.elapsed >= this.duration;
  }
}

/**
 * Two-bone IK in a single bend plane. Given a shoulder position, a target
 * position, the two segment lengths, and a "bend hint" direction (roughly
 * which way the elbow should point, e.g. up+forward), returns the elbow's
 * world position. The caller then orients each segment mesh to span
 * shoulder->elbow and elbow->target directly (see `orientSegment`).
 *
 * If the target is farther than upperLen+lowerLen, the arm just straightens
 * and reaches as far as it can (no error, no snapping).
 */
export function solveTwoBoneIK(shoulderPos, targetPos, upperLen, lowerLen, bendHint) {
  const toTarget = new THREE.Vector3().subVectors(targetPos, shoulderPos);
  let dist = toTarget.length();
  const maxReach = upperLen + lowerLen - 1e-4;
  const minReach = Math.abs(upperLen - lowerLen) + 1e-4;
  dist = Math.min(Math.max(dist, minReach), maxReach);

  const dir = toTarget.clone().normalize();
  // Law of cosines: angle at the shoulder between `dir` and the upper segment.
  const cosA = (upperLen * upperLen + dist * dist - lowerLen * lowerLen) / (2 * upperLen * dist);
  const angleA = Math.acos(Math.min(1, Math.max(-1, cosA)));

  // Bend axis perpendicular to both `dir` and the hint, so the elbow swings
  // out of the straight shoulder-target line towards bendHint.
  let bendAxis = new THREE.Vector3().crossVectors(dir, bendHint);
  if (bendAxis.lengthSq() < 1e-6) bendAxis = new THREE.Vector3(1, 0, 0);
  bendAxis.normalize();
  const rotatedDir = new THREE.Vector3().crossVectors(bendAxis, dir).normalize();

  const elbowPos = shoulderPos
    .clone()
    .add(dir.clone().multiplyScalar(Math.cos(angleA) * upperLen))
    .add(rotatedDir.multiplyScalar(Math.sin(angleA) * upperLen));

  return elbowPos;
}

/** Points a unit-length-along-+Y segment mesh so it spans from `a` to `b`,
 * scaling its length to match and positioning it at the midpoint. Use with
 * a CylinderGeometry/CapsuleGeometry built with height=1 along Y. */
export function orientSegment(mesh, a, b) {
  const delta = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(1e-4, delta.length());
  mesh.position.copy(a).addScaledVector(delta, 0.5);
  mesh.scale.set(1, len, 1);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.clone().normalize());
}
