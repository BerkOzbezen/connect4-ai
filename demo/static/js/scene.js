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
import { buildRoom, TABLE_HEIGHT, CEILING_LAMP_BULB_Y } from "./room.js";

export const TABLE_TOP_Y = 0;
export const BOARD_CENTER_Y = TABLE_TOP_Y + BOARD_STAND_DROP;

// A seated adult's eyes are roughly 1.15-1.2m above the floor; the table
// surface (TABLE_TOP_Y) sits TABLE_HEIGHT above the floor, so the eye is
// this far above the table top.
const EYE_HEIGHT_ABOVE_TABLE = 1.175 - TABLE_HEIGHT;

const FOV_DEG = 45;
const FILL_FRACTION = 0.46; // board occupies ~40-50% of the binding screen axis
const PADDING = 1.1; // extra margin so the frame/stand/bevel are never tight against the edge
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

  const camera = new THREE.PerspectiveCamera(FOV_DEG, window.innerWidth / window.innerHeight, 0.05, 50);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  // -- lights ---------------------------------------------------------
  //
  // Two environments, toggled by setEnvironment(): "day" (sun through the
  // window + sky/ground hemisphere fill, ceiling lamp off) and "evening"
  // (dim dusk hemisphere + warm ceiling lamp carrying the room). The room
  // must stay visibly a room in both -- evening is warm and moody, not
  // pitch black.

  const hemi = new THREE.HemisphereLight(0xbfdfff, 0xcdb896, 0.9);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff3dd, 3.0);
  sun.position.set(-(BOARD_HALF_W + 2.5), 2.6, 1.0);
  sun.target.position.set(0, BOARD_CENTER_Y - 0.3, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 0.2;
  sun.shadow.camera.far = 10;
  sun.shadow.camera.left = -2.2;
  sun.shadow.camera.right = 2.2;
  sun.shadow.camera.top = 2.2;
  sun.shadow.camera.bottom = -2.2;
  sun.shadow.bias = -0.0015;
  scene.add(sun, sun.target);

  const ceilingLamp = new THREE.PointLight(0xffd9a0, 0, 6, 2);
  ceilingLamp.position.set(0, TABLE_TOP_Y + CEILING_LAMP_BULB_Y, 0.2);
  ceilingLamp.castShadow = true;
  ceilingLamp.shadow.mapSize.set(1024, 1024);
  scene.add(ceilingLamp);

  // -- room (table, chair, sofa, bookshelf, plants, rug, window, art) -----

  const room = buildRoom(scene, TABLE_TOP_Y);

  function setEnvironment(mode) {
    room.setEnvironment(mode);
    if (mode === "evening") {
      scene.background = new THREE.Color(0x0e0d10);
      scene.fog = new THREE.FogExp2(0x0e0d10, 0.07);
      hemi.color.set(0xffb37a);
      hemi.groundColor.set(0x3a2a20);
      hemi.intensity = 0.22;
      sun.intensity = 0.3;
      sun.color.set(0xff9d52);
      ceilingLamp.intensity = 14;
    } else {
      scene.background = new THREE.Color(0xcfe3f2);
      scene.fog = new THREE.FogExp2(0xcfe3f2, 0.035);
      hemi.color.set(0xbfdfff);
      hemi.groundColor.set(0xcdb896);
      hemi.intensity = 0.9;
      sun.intensity = 3.0;
      sun.color.set(0xfff3dd);
      ceilingLamp.intensity = 0;
    }
  }
  setEnvironment("day");

  // -- camera framing -------------------------------------------------------

  let framing = computeFraming(camera);
  let headYaw = 0;
  let headPitch = 0;
  let targetMouseX = 0;
  let targetMouseY = 0;
  const breatheClock = new THREE.Clock();

  function placeCamera() {
    const eyeY = TABLE_TOP_Y + EYE_HEIGHT_ABOVE_TABLE;
    const dy = eyeY - BOARD_CENTER_Y;
    const z = Math.sqrt(Math.max(0, framing.dist * framing.dist - dy * dy));
    camera.position.set(0, eyeY, z);
    camera.lookAt(0, BOARD_CENTER_Y, 0);
  }
  placeCamera();

  window.addEventListener("mousemove", (event) => {
    targetMouseX = (event.clientX / window.innerWidth) * 2 - 1;
    targetMouseY = (event.clientY / window.innerHeight) * 2 - 1;
  });

  function updateCamera(dt) {
    // Smoothly chase the target head-look angles (clamped so the board can
    // never be rotated out of frame -- see computeFraming). Mouse right/up
    // must turn the view right/up: camera.rotateY(+angle) turns the view
    // LEFT and camera.rotateX(+angle) tilts the view DOWN (verified
    // empirically), so both need a sign flip relative to raw mouse position.
    const followSpeed = 4.0;
    const lerpT = 1 - Math.exp(-followSpeed * dt);
    headYaw += (-targetMouseX * framing.maxYaw - headYaw) * lerpT;
    headPitch += (-targetMouseY * framing.maxPitch - headPitch) * lerpT;

    const breathe = Math.sin(breatheClock.getElapsedTime() * 0.6) * 0.003;

    placeCamera();
    camera.position.y += breathe;
    camera.rotateY(headYaw);
    camera.rotateX(headPitch);
  }

  // -- post-processing: correct tone-mapped output + a high-threshold bloom
  // that only catches genuinely bright things (sun glints, the win glow),
  // never ordinary specular highlights on the board/furniture ------------

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.22,
    0.4,
    0.97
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

  return { scene, camera, renderer, composer, updateCamera, setEnvironment, room };
}
