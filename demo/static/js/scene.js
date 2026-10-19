// Renderer, camera, lights, post-processing and the room. The camera always
// frames the whole board (computed from its own half-extents + the current
// window aspect ratio) and adds a small, safety-clamped "head look" based on
// the mouse, so the board can never be rotated out of frame.

import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { BOARD_HALF_W, BOARD_HALF_H, BOARD_STAND_DROP } from "./board.js";
import { buildRoom, LAMP_POSITION, LAMP_BULB_HEIGHT } from "./room.js";

export const TABLE_TOP_Y = 0;
export const BOARD_CENTER_Y = TABLE_TOP_Y + BOARD_STAND_DROP;

const FOV_DEG = 45;
const FILL_FRACTION = 0.55; // board occupies ~55% of the binding screen axis
const PADDING = 1.1; // extra margin so the frame/stand/bevel are never tight against the edge
const EYE_TILT_DEG = 9; // camera sits a little below board center, looking slightly up
const MAX_YAW_DEG = 12;
const MAX_PITCH_DEG = 8;
const SAFETY = 0.8; // fraction of the theoretically-safe look-around angle we actually use

function computeFraming(camera) {
  const halfFovV = THREE.MathUtils.degToRad(camera.fov / 2);
  const halfFovH = Math.atan(Math.tan(halfFovV) * camera.aspect);

  const hPad = BOARD_HALF_H * PADDING;
  const wPad = BOARD_HALF_W * PADDING;
  const distForHeight = hPad / (FILL_FRACTION * Math.tan(halfFovV));
  const distForWidth = wPad / (FILL_FRACTION * Math.tan(halfFovH));
  const dist = Math.max(distForHeight, distForWidth);

  const thetaBoardV = Math.atan(hPad / dist);
  const thetaBoardH = Math.atan(wPad / dist);
  const maxPitch = Math.min(
    THREE.MathUtils.degToRad(MAX_PITCH_DEG),
    SAFETY * (halfFovV - thetaBoardV)
  );
  const maxYaw = Math.min(
    THREE.MathUtils.degToRad(MAX_YAW_DEG),
    SAFETY * (halfFovH - thetaBoardH)
  );

  return { dist, maxYaw: Math.max(0, maxYaw), maxPitch: Math.max(0, maxPitch) };
}

export function createScene(canvas) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c0c10);
  scene.fog = new THREE.FogExp2(0x0c0c10, 0.05);

  const camera = new THREE.PerspectiveCamera(FOV_DEG, window.innerWidth / window.innerHeight, 0.1, 100);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  // -- lights -------------------------------------------------------------

  // Note: this renderer uses physically-correct light units (candela for
  // point/spot lights -- irradiance falls off with 1/distance^2), so point
  // light intensities need to be in the hundreds at these multi-unit scene
  // distances, not the small 0..5-ish values that worked in older three.js
  // "legacy lights" mode.
  const ambient = new THREE.AmbientLight(0x45485c, 0.45);
  scene.add(ambient);

  const lampLight = new THREE.SpotLight(0xffd9a0, 1100, 18, Math.PI / 3.0, 0.55, 2);
  lampLight.position.set(LAMP_POSITION.x, TABLE_TOP_Y + LAMP_BULB_HEIGHT, LAMP_POSITION.z);
  lampLight.target.position.set(0, BOARD_CENTER_Y - 0.5, 0);
  lampLight.castShadow = true;
  lampLight.shadow.mapSize.set(2048, 2048);
  lampLight.shadow.camera.near = 0.5;
  lampLight.shadow.camera.far = 16;
  lampLight.shadow.bias = -0.0015;
  scene.add(lampLight, lampLight.target);

  const windowFill = new THREE.DirectionalLight(0x89b4ff, 0.3);
  windowFill.position.set(BOARD_HALF_W + 3, BOARD_CENTER_Y + 2, -1.5);
  scene.add(windowFill);

  // -- room (table, chair, bookshelf, plant, rug, window, frame) ----------

  const room = buildRoom(scene, TABLE_TOP_Y);

  // -- camera framing -------------------------------------------------------

  let framing = computeFraming(camera);
  let headYaw = 0;
  let headPitch = 0;
  let targetMouseX = 0;
  let targetMouseY = 0;
  const breatheClock = new THREE.Clock();

  function placeCamera() {
    const tilt = THREE.MathUtils.degToRad(EYE_TILT_DEG);
    const dist = framing.dist;
    camera.position.set(
      0,
      BOARD_CENTER_Y - dist * Math.sin(tilt),
      dist * Math.cos(tilt)
    );
    camera.lookAt(0, BOARD_CENTER_Y, 0);
  }
  placeCamera();

  window.addEventListener("mousemove", (event) => {
    targetMouseX = (event.clientX / window.innerWidth) * 2 - 1;
    targetMouseY = (event.clientY / window.innerHeight) * 2 - 1;
  });

  function updateCamera(dt) {
    // Smoothly chase the target head-look angles (clamped so the board can
    // never be rotated out of frame -- see computeFraming).
    const followSpeed = 4.0;
    const lerpT = 1 - Math.exp(-followSpeed * dt);
    headYaw += (targetMouseX * framing.maxYaw - headYaw) * lerpT;
    headPitch += (-targetMouseY * framing.maxPitch - headPitch) * lerpT;

    const breathe = Math.sin(breatheClock.getElapsedTime() * 0.6) * 0.02;

    placeCamera();
    camera.position.y += breathe;
    camera.rotateY(headYaw);
    camera.rotateX(headPitch);
  }

  // -- post-processing: subtle bloom + correct tone-mapped output ---------

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.35,
    0.4,
    0.86
  );
  composer.addPass(bloomPass);
  composer.addPass(new OutputPass());

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    composer.setSize(window.innerWidth, window.innerHeight);
    framing = computeFraming(camera);
  });

  return { scene, camera, renderer, composer, updateCamera, room };
}
