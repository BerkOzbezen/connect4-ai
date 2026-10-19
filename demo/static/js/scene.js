// Renderer, camera, lights and the ground plane. Deliberately minimal for
// M8.1 -- the room, post-processing and camera "feel" are M8.2 work.

import * as THREE from "three";
import { BOARD_HALF_W, BOARD_HALF_H } from "./board.js";

export function createScene(canvas) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15151a);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(0, BOARD_HALF_H * 0.15, 7.5);
  camera.lookAt(0, 0, 0);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const ambient = new THREE.AmbientLight(0x6a6a80, 0.6);
  scene.add(ambient);

  const keyLight = new THREE.DirectionalLight(0xfff2e0, 2.2);
  keyLight.position.set(3, 6, 6);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 20;
  keyLight.shadow.camera.left = -BOARD_HALF_W - 2;
  keyLight.shadow.camera.right = BOARD_HALF_W + 2;
  keyLight.shadow.camera.top = BOARD_HALF_H + 2;
  keyLight.shadow.camera.bottom = -BOARD_HALF_H - 3;
  scene.add(keyLight);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(40, 40),
    new THREE.MeshStandardMaterial({ color: 0x0d0d11, roughness: 0.9 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -BOARD_HALF_H - 1.6 - 0.01;
  ground.receiveShadow = true;
  scene.add(ground);

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  return { scene, camera, renderer };
}
