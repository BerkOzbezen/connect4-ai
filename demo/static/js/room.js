// A small, dim, warm study: table, bookshelf, potted plant, rug, window
// with night-city lights + bokeh, a wall frame, and an empty chair across
// the table (reserved for the robot opponent in M8.3). Everything here is
// procedural geometry + canvas textures -- no external assets.

import * as THREE from "three";
import { BOARD_HALF_W } from "./board.js";

const TABLE_DEPTH = 2.6;
const TABLE_WIDTH = BOARD_HALF_W * 2 + 1.6;
const TABLE_THICK = 0.12;
const TABLE_LEG_HEIGHT = 1.0;
const TABLE_CENTER_Z = 0.9; // table extends towards the camera from the board

const FLOOR_Y = -TABLE_THICK - TABLE_LEG_HEIGHT;
const BACK_WALL_Z = -4.2;
const LEFT_WALL_X = -(BOARD_HALF_W + 4.5);

export const LAMP_POSITION = new THREE.Vector3(-(BOARD_HALF_W + 1.6), 0, TABLE_CENTER_Z - 0.3);
export const LAMP_BULB_HEIGHT = 0.9 - TABLE_THICK; // matches buildLamp()'s bulb offset below

function canvasTexture(size, draw) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  draw(canvas.getContext("2d"), size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function woodTexture() {
  return canvasTexture(256, (ctx, size) => {
    ctx.fillStyle = "#6b4226";
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 40; i++) {
      const y = Math.random() * size;
      const shade = 20 + Math.random() * 30;
      ctx.strokeStyle = `rgba(${40 + shade}, ${20 + shade * 0.6}, ${10 + shade * 0.3}, ${0.25 + Math.random() * 0.3})`;
      ctx.lineWidth = 1 + Math.random() * 2;
      ctx.beginPath();
      ctx.moveTo(0, y);
      for (let x = 0; x <= size; x += 16) {
        ctx.lineTo(x, y + Math.sin(x * 0.03 + i) * 4);
      }
      ctx.stroke();
    }
  });
}

function nightWindowTexture() {
  return canvasTexture(256, (ctx, size) => {
    const grad = ctx.createLinearGradient(0, 0, 0, size);
    grad.addColorStop(0, "#0a1230");
    grad.addColorStop(1, "#1c2a4a");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 90; i++) {
      const w = 3 + Math.random() * 6;
      const h = 4 + Math.random() * 8;
      const x = Math.random() * size;
      const y = size * 0.25 + Math.random() * size * 0.7;
      const lit = Math.random();
      ctx.fillStyle = lit > 0.35 ? `rgba(255, 221, 150, ${0.5 + lit * 0.5})` : "rgba(40,50,70,0.5)";
      ctx.fillRect(x, y, w, h);
    }
  });
}

function rugTexture() {
  return canvasTexture(256, (ctx, size) => {
    ctx.fillStyle = "#5a2a2a";
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = "#8a4a3a";
    for (let r = 20; r < size / 2; r += 20) {
      ctx.lineWidth = 3;
      ctx.strokeRect(size / 2 - r, size / 2 - r, r * 2, r * 2);
    }
  });
}

function buildTable(scene) {
  const top = new THREE.Mesh(
    new THREE.BoxGeometry(TABLE_WIDTH, TABLE_THICK, TABLE_DEPTH),
    new THREE.MeshStandardMaterial({ map: woodTexture(), roughness: 0.55, metalness: 0.05 })
  );
  top.position.set(0, -TABLE_THICK / 2, TABLE_CENTER_Z);
  top.castShadow = true;
  top.receiveShadow = true;
  scene.add(top);

  const legMaterial = new THREE.MeshStandardMaterial({ color: 0x3a2514, roughness: 0.7 });
  const legGeo = new THREE.CylinderGeometry(0.07, 0.09, TABLE_LEG_HEIGHT, 10);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, legMaterial);
      leg.position.set(
        sx * (TABLE_WIDTH / 2 - 0.25),
        -TABLE_THICK - TABLE_LEG_HEIGHT / 2,
        TABLE_CENTER_Z + sz * (TABLE_DEPTH / 2 - 0.25)
      );
      leg.castShadow = true;
      scene.add(leg);
    }
  }
}

function buildChair(scene, z) {
  const group = new THREE.Group();
  const material = new THREE.MeshStandardMaterial({ color: 0x4a3222, roughness: 0.65 });

  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.08, 0.55), material);
  seat.position.set(0, 0, 0);
  group.add(seat);

  const back = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.65, 0.08), material);
  back.position.set(0, 0.35, -0.24);
  group.add(back);

  const legGeo = new THREE.CylinderGeometry(0.03, 0.03, 0.45, 8);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, material);
      leg.position.set(sx * 0.23, -0.225, sz * 0.23);
      group.add(leg);
    }
  }
  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }

  group.position.set(0, FLOOR_Y + 0.45 + 0.04, z);
  scene.add(group);
}

function buildBookshelf(scene) {
  const group = new THREE.Group();
  const woodMat = new THREE.MeshStandardMaterial({ color: 0x2e1d12, roughness: 0.7 });
  const width = 1.6;
  const height = 2.2;
  const depth = 0.32;

  const back = new THREE.Mesh(new THREE.BoxGeometry(width, height, 0.04), woodMat);
  back.position.set(0, height / 2, -depth / 2);
  group.add(back);

  const sideGeo = new THREE.BoxGeometry(0.04, height, depth);
  for (const sx of [-1, 1]) {
    const side = new THREE.Mesh(sideGeo, woodMat);
    side.position.set(sx * (width / 2), height / 2, 0);
    group.add(side);
  }

  const shelfGeo = new THREE.BoxGeometry(width, 0.04, depth);
  const shelfYs = [0, height * 0.33, height * 0.66, height];
  for (const y of shelfYs) {
    const shelf = new THREE.Mesh(shelfGeo, woodMat);
    shelf.position.set(0, y, 0);
    group.add(shelf);
  }

  const bookColors = [0x7a2e2e, 0x2e5a4a, 0x3a3a6e, 0x6e5a2e, 0x4a2e5a, 0x2e4a5a];
  for (let shelf = 0; shelf < shelfYs.length - 1; shelf++) {
    const yBase = shelfYs[shelf] + 0.03;
    let x = -width / 2 + 0.08;
    while (x < width / 2 - 0.08) {
      const bw = 0.05 + Math.random() * 0.04;
      const bh = 0.22 + Math.random() * 0.1;
      if (x + bw > width / 2 - 0.05) break;
      const book = new THREE.Mesh(
        new THREE.BoxGeometry(bw, bh, depth * 0.85),
        new THREE.MeshStandardMaterial({
          color: bookColors[Math.floor(Math.random() * bookColors.length)],
          roughness: 0.6,
        })
      );
      book.position.set(x + bw / 2, yBase + bh / 2, 0);
      group.add(book);
      x += bw + 0.015;
    }
  }

  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }
  group.position.set(LEFT_WALL_X + 1.3, FLOOR_Y, BACK_WALL_Z + 0.5);
  scene.add(group);
}

function buildPlant(scene) {
  const group = new THREE.Group();
  const pot = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.28, 0.32, 14),
    new THREE.MeshStandardMaterial({ color: 0x8a4a2e, roughness: 0.8 })
  );
  pot.position.y = 0.16;
  group.add(pot);

  const leafMat = new THREE.MeshStandardMaterial({ color: 0x3a6b3a, roughness: 0.7 });
  for (let i = 0; i < 7; i++) {
    const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.55 + Math.random() * 0.3, 6), leafMat);
    const angle = (i / 7) * Math.PI * 2;
    leaf.position.set(Math.cos(angle) * 0.08, 0.6 + Math.random() * 0.15, Math.sin(angle) * 0.08);
    leaf.rotation.z = Math.cos(angle) * 0.35;
    leaf.rotation.x = -Math.sin(angle) * 0.35;
    group.add(leaf);
  }

  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }
  group.position.set(BOARD_HALF_W + 2.0, FLOOR_Y, TABLE_CENTER_Z - 0.2);
  scene.add(group);
}

function buildRug(scene) {
  const rug = new THREE.Mesh(
    new THREE.CircleGeometry(2.4, 32),
    new THREE.MeshStandardMaterial({ map: rugTexture(), roughness: 0.95 })
  );
  rug.rotation.x = -Math.PI / 2;
  rug.position.set(0, FLOOR_Y + 0.005, TABLE_CENTER_Z + 0.2);
  rug.receiveShadow = true;
  scene.add(rug);
}

function buildWindowAndFrame(scene) {
  const windowGroup = new THREE.Group();
  const glow = new THREE.Mesh(
    new THREE.PlaneGeometry(1.4, 1.9),
    new THREE.MeshStandardMaterial({
      map: nightWindowTexture(),
      emissiveMap: nightWindowTexture(),
      emissive: 0xffffff,
      emissiveIntensity: 0.9,
      roughness: 0.6,
    })
  );
  windowGroup.add(glow);

  const sillMat = new THREE.MeshStandardMaterial({ color: 0x241a12, roughness: 0.7 });
  const frameBorder = new THREE.Mesh(new THREE.BoxGeometry(1.55, 2.05, 0.06), sillMat);
  frameBorder.position.z = -0.04;
  windowGroup.add(frameBorder);

  windowGroup.position.set(LEFT_WALL_X + 0.03, 1.9, TABLE_CENTER_Z - 1.0);
  windowGroup.rotation.y = Math.PI / 2;
  scene.add(windowGroup);

  // Soft bokeh dots drifting in front of the window, gently flickering.
  const bokehCount = 14;
  const positions = new Float32Array(bokehCount * 3);
  for (let i = 0; i < bokehCount; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 1.1;
    positions[i * 3 + 1] = 1.1 + Math.random() * 1.6;
    positions[i * 3 + 2] = TABLE_CENTER_Z - 1.0 + (Math.random() - 0.5) * 0.3;
  }
  const bokehGeo = new THREE.BufferGeometry();
  bokehGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const bokehMat = new THREE.PointsMaterial({
    color: 0xffd9a0,
    size: 0.08,
    transparent: true,
    opacity: 0.5,
    sizeAttenuation: true,
    depthWrite: false,
  });
  const bokeh = new THREE.Points(bokehGeo, bokehMat);
  bokeh.position.x = LEFT_WALL_X + 0.1;
  scene.add(bokeh);

  const frameArt = new THREE.Mesh(
    new THREE.BoxGeometry(0.7, 0.9, 0.04),
    new THREE.MeshStandardMaterial({ color: 0x3a3a3a, roughness: 0.6 })
  );
  const art = new THREE.Mesh(
    new THREE.PlaneGeometry(0.55, 0.75),
    new THREE.MeshStandardMaterial({ color: 0x5a6a8a, roughness: 0.8 })
  );
  art.position.z = 0.03;
  frameArt.add(art);
  frameArt.position.set(1.6, 2.1, BACK_WALL_Z + 0.03);
  scene.add(frameArt);

  return { bokeh, bokehMat };
}

function buildEnclosure(scene) {
  const wallMat = new THREE.MeshStandardMaterial({ color: 0x1a1612, roughness: 0.95 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), wallMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = FLOOR_Y;
  floor.receiveShadow = true;
  scene.add(floor);

  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(30, 10), wallMat);
  backWall.position.set(0, FLOOR_Y + 5, BACK_WALL_Z);
  backWall.receiveShadow = true;
  scene.add(backWall);

  const leftWall = new THREE.Mesh(new THREE.PlaneGeometry(30, 10), wallMat);
  leftWall.rotation.y = Math.PI / 2;
  leftWall.position.set(LEFT_WALL_X, FLOOR_Y + 5, 0);
  leftWall.receiveShadow = true;
  scene.add(leftWall);
}

function buildLamp(scene) {
  const group = new THREE.Group();
  const baseMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.4, metalness: 0.6 });
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.14, 0.04, 16), baseMat);
  group.add(base);

  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.85, 8), baseMat);
  pole.position.y = 0.45;
  group.add(pole);

  const shade = new THREE.Mesh(
    new THREE.ConeGeometry(0.22, 0.28, 16, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x3a2e1e, roughness: 0.6, side: THREE.DoubleSide })
  );
  shade.position.y = 0.95;
  group.add(shade);

  const bulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.07, 12, 12),
    new THREE.MeshStandardMaterial({ color: 0xffdca0, emissive: 0xffc97a, emissiveIntensity: 2.0 })
  );
  bulb.position.y = 0.9;
  group.add(bulb);

  for (const child of group.children) child.castShadow = true;
  group.position.copy(LAMP_POSITION);
  group.position.y = -TABLE_THICK;
  scene.add(group);
}

export function buildRoom(scene, tableTopY) {
  // Every builder above positions its meshes relative to "table top = y 0";
  // a single root group shifts the whole room so that lines up with
  // whatever world Y the board's table surface actually sits at.
  const root = new THREE.Group();
  root.position.y = tableTopY;
  scene.add(root);

  buildEnclosure(root);
  buildTable(root);
  buildRug(root);
  buildChair(root, -1.6);
  buildBookshelf(root);
  buildPlant(root);
  buildLamp(root);
  const { bokeh, bokehMat } = buildWindowAndFrame(root);

  const clock = new THREE.Clock();
  function update() {
    const t = clock.getElapsedTime();
    bokehMat.opacity = 0.35 + 0.25 * Math.abs(Math.sin(t * 0.8));
    bokeh.rotation.y = Math.sin(t * 0.05) * 0.05;
  }

  return { update };
}
