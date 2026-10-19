// A small, bright living room at real-world scale (meters): table, sofa,
// bookshelf, potted plants, rug, a big window, wall art, a ceiling pendant
// lamp, and an empty chair across the table (reserved for the robot
// opponent in M8.3). Everything here is procedural geometry + canvas
// textures -- no external assets. Two environments ("day"/"evening") are
// supported via setEnvironment(); the room itself must stay visibly a room
// in both -- only demo/js/scene.js's lights decide how brightly it's lit.

import * as THREE from "three";
import { BOARD_HALF_W } from "./board.js";

export const TABLE_WIDTH = 1.4;
export const TABLE_DEPTH = 0.8;
export const TABLE_THICK = 0.03;
export const TABLE_LEG_HEIGHT = 0.72;
export const TABLE_HEIGHT = TABLE_THICK + TABLE_LEG_HEIGHT; // 0.75m, floor to table-top
export const TABLE_CENTER_Z = 0.15; // table extends towards the camera from the board

const FLOOR_Y = -TABLE_HEIGHT;
const CEILING_Y = FLOOR_Y + 2.6;
// Where the opponent character (character.js) sits, across the table from
// the camera -- close enough that its arm can plausibly reach the board.
export const CHAIR_Z = -0.42;
export const CHAIR_SEAT_Y = FLOOR_Y + 0.46;
// Table-top-relative Y of the ceiling pendant's bulb (see buildCeilingLamp)
// -- scene.js positions its matching PointLight here.
export const CEILING_LAMP_BULB_Y = CEILING_Y - 0.53;
const BACK_WALL_Z = -2.6;
const LEFT_WALL_X = -2.2;
const RIGHT_WALL_X = 2.2;

function canvasTexture(size, draw) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  draw(canvas.getContext("2d"), size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function woodTableTexture() {
  return canvasTexture(256, (ctx, size) => {
    ctx.fillStyle = "#8a5a35";
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 36; i++) {
      const y = Math.random() * size;
      const shade = 15 + Math.random() * 25;
      ctx.strokeStyle = `rgba(${60 + shade}, ${35 + shade * 0.6}, ${15 + shade * 0.3}, ${0.2 + Math.random() * 0.25})`;
      ctx.lineWidth = 1 + Math.random() * 2;
      ctx.beginPath();
      ctx.moveTo(0, y);
      for (let x = 0; x <= size; x += 16) ctx.lineTo(x, y + Math.sin(x * 0.03 + i) * 4);
      ctx.stroke();
    }
  });
}

function parquetFloorTexture() {
  return canvasTexture(256, (ctx, size) => {
    const plank = size / 8;
    for (let row = 0; row < 8; row++) {
      const offset = (row % 2) * (plank / 2);
      for (let col = -1; col < 9; col++) {
        const base = 150 + Math.floor(Math.random() * 25);
        ctx.fillStyle = `rgb(${base}, ${base - 35}, ${base - 65})`;
        ctx.fillRect(col * plank + offset, row * plank, plank, plank);
      }
    }
    // Thin, warm-toned seams (not black voids) between planks.
    ctx.strokeStyle = "rgba(90, 60, 40, 0.35)";
    ctx.lineWidth = 1;
    for (let row = 0; row <= 8; row++) {
      ctx.beginPath();
      ctx.moveTo(0, row * plank);
      ctx.lineTo(size, row * plank);
      ctx.stroke();
    }
    for (let row = 0; row < 8; row++) {
      const offset = (row % 2) * (plank / 2);
      for (let col = -1; col < 9; col++) {
        ctx.beginPath();
        ctx.moveTo(col * plank + offset, row * plank);
        ctx.lineTo(col * plank + offset, (row + 1) * plank);
        ctx.stroke();
      }
    }
  });
}

function rugTexture() {
  return canvasTexture(256, (ctx, size) => {
    ctx.fillStyle = "#8a3a3a";
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = "#c97a5a";
    for (let r = 20; r < size / 2; r += 20) {
      ctx.lineWidth = 3;
      ctx.strokeRect(size / 2 - r, size / 2 - r, r * 2, r * 2);
    }
  });
}

function skyTexture(mode) {
  return canvasTexture(256, (ctx, size) => {
    const horizon = size * 0.62;

    const grad = ctx.createLinearGradient(0, 0, 0, horizon);
    if (mode === "evening") {
      grad.addColorStop(0, "#2a2550");
      grad.addColorStop(0.5, "#aa5a6a");
      grad.addColorStop(1, "#e8945a");
    } else {
      grad.addColorStop(0, "#5fa8e8");
      grad.addColorStop(1, "#bfe0f5");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, horizon);

    // sun / sun glow, low enough to sit near the horizon in both modes
    const sunY = mode === "evening" ? horizon * 0.85 : horizon * 0.3;
    const sunX = size * 0.26;
    const sunColor = mode === "evening" ? "255,205,150" : "255,252,235";
    const glow = ctx.createRadialGradient(sunX, sunY, 2, sunX, sunY, size * 0.2);
    glow.addColorStop(0, `rgba(${sunColor},0.9)`);
    glow.addColorStop(1, `rgba(${sunColor},0)`);
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, size, horizon);

    // soft clouds (day only -- at dusk these would just muddy the gradient)
    if (mode !== "evening") {
      ctx.fillStyle = "rgba(255,255,255,0.75)";
      const clouds = [
        [0.62, 0.18, 0.1],
        [0.78, 0.24, 0.07],
        [0.15, 0.4, 0.08],
        [0.4, 0.12, 0.06],
      ];
      for (const [cx, cy, cr] of clouds) {
        for (let i = 0; i < 3; i++) {
          ctx.beginPath();
          ctx.ellipse(
            size * cx + i * size * cr * 0.7,
            size * cy,
            size * cr,
            size * cr * 0.55,
            0,
            0,
            Math.PI * 2
          );
          ctx.fill();
        }
      }
    }

    // faint distant buildings, then rounded tree/hill silhouettes in front
    ctx.fillStyle = mode === "evening" ? "#241522" : "#9fb3c8";
    let bx = 0;
    while (bx < size) {
      const bw = size * (0.05 + Math.random() * 0.05);
      const bh = size * (0.03 + Math.random() * 0.07);
      ctx.fillRect(bx, horizon - bh, bw, bh);
      bx += bw + size * 0.02;
    }

    ctx.fillStyle = mode === "evening" ? "#1c1220" : "#4f7a4f";
    ctx.fillRect(0, horizon, size, size - horizon);
    let tx = -size * 0.03;
    while (tx < size) {
      const r = size * (0.05 + Math.random() * 0.035);
      ctx.beginPath();
      ctx.arc(tx, horizon, r, Math.PI, 0);
      ctx.fill();
      tx += r * 1.3;
    }
  });
}

function buildTable(root) {
  const top = new THREE.Mesh(
    new THREE.BoxGeometry(TABLE_WIDTH, TABLE_THICK, TABLE_DEPTH),
    new THREE.MeshStandardMaterial({ map: woodTableTexture(), roughness: 0.5, metalness: 0.04 })
  );
  top.position.set(0, -TABLE_THICK / 2, TABLE_CENTER_Z);
  top.castShadow = true;
  top.receiveShadow = true;
  root.add(top);

  const legMaterial = new THREE.MeshStandardMaterial({ color: 0x4a3018, roughness: 0.6 });
  const legGeo = new THREE.CylinderGeometry(0.025, 0.03, TABLE_LEG_HEIGHT, 10);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, legMaterial);
      leg.position.set(
        sx * (TABLE_WIDTH / 2 - 0.08),
        -TABLE_THICK - TABLE_LEG_HEIGHT / 2,
        TABLE_CENTER_Z + sz * (TABLE_DEPTH / 2 - 0.08)
      );
      leg.castShadow = true;
      root.add(leg);
    }
  }
}

function buildChair(root, z) {
  const group = new THREE.Group();
  const material = new THREE.MeshStandardMaterial({ color: 0x5a3c24, roughness: 0.6 });

  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.04, 0.42), material);
  group.add(seat);

  const back = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.4, 0.04), material);
  back.position.set(0, 0.22, -0.19);
  group.add(back);

  const legGeo = new THREE.CylinderGeometry(0.018, 0.018, 0.42, 8);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, material);
      leg.position.set(sx * 0.17, -0.21, sz * 0.17);
      group.add(leg);
    }
  }
  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }

  group.position.set(0, FLOOR_Y + 0.42 + 0.02, z);
  root.add(group);
}

function buildSofa(root, x, rotationY) {
  const group = new THREE.Group();
  const fabric = new THREE.MeshStandardMaterial({ color: 0x7a8a9a, roughness: 0.85 });

  const seat = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.38, 0.7), fabric);
  seat.position.y = 0.19;
  group.add(seat);

  const back = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.4, 0.18), fabric);
  back.position.set(0, 0.56, -0.26);
  group.add(back);

  for (const sx of [-1, 1]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.3, 0.7), fabric);
    arm.position.set(sx * 0.77, 0.3, 0);
    group.add(arm);
  }

  const legMat = new THREE.MeshStandardMaterial({ color: 0x2a2018, roughness: 0.5 });
  const legGeo = new THREE.CylinderGeometry(0.02, 0.02, 0.1, 8);
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, legMat);
      leg.position.set(sx * 0.78, -0.05, sz * 0.3);
      group.add(leg);
    }
  }

  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }
  group.position.set(x, FLOOR_Y, TABLE_CENTER_Z + 0.1);
  group.rotation.y = rotationY;
  root.add(group);
}

function buildBookshelf(root) {
  const group = new THREE.Group();
  const woodMat = new THREE.MeshStandardMaterial({ color: 0x6a4a2e, roughness: 0.6 });
  const width = 0.9;
  const height = 1.9;
  const depth = 0.26;

  const back = new THREE.Mesh(new THREE.BoxGeometry(width, height, 0.02), woodMat);
  back.position.set(0, height / 2, -depth / 2);
  group.add(back);

  const sideGeo = new THREE.BoxGeometry(0.025, height, depth);
  for (const sx of [-1, 1]) {
    const side = new THREE.Mesh(sideGeo, woodMat);
    side.position.set(sx * (width / 2), height / 2, 0);
    group.add(side);
  }

  const shelfGeo = new THREE.BoxGeometry(width, 0.025, depth);
  const shelfYs = [0, height * 0.33, height * 0.66, height];
  for (const y of shelfYs) {
    const shelf = new THREE.Mesh(shelfGeo, woodMat);
    shelf.position.set(0, y, 0);
    group.add(shelf);
  }

  const bookColors = [0xa44a4a, 0x4a8a6a, 0x4a4a8a, 0x9a8a3a, 0x7a4a8a, 0x3a6a8a];
  for (let shelf = 0; shelf < shelfYs.length - 1; shelf++) {
    const yBase = shelfYs[shelf] + 0.015;
    let x = -width / 2 + 0.04;
    while (x < width / 2 - 0.04) {
      const bw = 0.025 + Math.random() * 0.02;
      const bh = 0.12 + Math.random() * 0.06;
      if (x + bw > width / 2 - 0.03) break;
      const book = new THREE.Mesh(
        new THREE.BoxGeometry(bw, bh, depth * 0.85),
        new THREE.MeshStandardMaterial({
          color: bookColors[Math.floor(Math.random() * bookColors.length)],
          roughness: 0.55,
        })
      );
      book.position.set(x + bw / 2, yBase + bh / 2, 0);
      group.add(book);
      x += bw + 0.008;
    }
  }

  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }
  group.position.set(LEFT_WALL_X + 0.65, FLOOR_Y, BACK_WALL_Z + 0.4);
  root.add(group);
}

function buildPlant(root, x, z, scale = 1) {
  const group = new THREE.Group();
  const pot = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11 * scale, 0.14 * scale, 0.16 * scale, 14),
    new THREE.MeshStandardMaterial({ color: 0xb2673a, roughness: 0.75 })
  );
  pot.position.y = 0.08 * scale;
  group.add(pot);

  // A bushy round plant: overlapping, slightly squashed leaf-cluster
  // spheres rather than pointy cones.
  const leafColors = [0x4a8a4a, 0x579657, 0x3f7a3f];
  const clusterCount = 9;
  for (let i = 0; i < clusterCount; i++) {
    const r = (0.08 + Math.random() * 0.05) * scale;
    const leaf = new THREE.Mesh(
      new THREE.SphereGeometry(r, 8, 6),
      new THREE.MeshStandardMaterial({
        color: leafColors[Math.floor(Math.random() * leafColors.length)],
        roughness: 0.7,
      })
    );
    const angle = (i / clusterCount) * Math.PI * 2 + Math.random() * 0.4;
    const radial = (0.03 + Math.random() * 0.07) * scale;
    leaf.position.set(
      Math.cos(angle) * radial,
      (0.32 + Math.random() * 0.14) * scale,
      Math.sin(angle) * radial
    );
    leaf.scale.y = 0.75;
    group.add(leaf);
  }
  // One taller central cluster so the plant has a clear top.
  const top = new THREE.Mesh(
    new THREE.SphereGeometry(0.09 * scale, 8, 6),
    new THREE.MeshStandardMaterial({ color: 0x4a8a4a, roughness: 0.7 })
  );
  top.position.y = 0.46 * scale;
  top.scale.y = 0.8;
  group.add(top);

  for (const child of group.children) {
    child.castShadow = true;
    child.receiveShadow = true;
  }
  group.position.set(x, FLOOR_Y, z);
  root.add(group);
}

function buildRug(root) {
  const rug = new THREE.Mesh(
    new THREE.CircleGeometry(1.0, 32),
    new THREE.MeshStandardMaterial({ map: rugTexture(), roughness: 0.95 })
  );
  rug.rotation.x = -Math.PI / 2;
  rug.position.set(0, FLOOR_Y + 0.003, TABLE_CENTER_Z + 0.1);
  rug.receiveShadow = true;
  root.add(rug);
}

function buildWindow(root) {
  const dayTex = skyTexture("day");
  const eveningTex = skyTexture("evening");

  // `map` alone (no emissiveMap) -- stacking the same bright-sky texture as
  // BOTH the lit diffuse color and an unlit emissive glow double-exposes
  // the sky, which bloom then smears into a washed-out white blob over the
  // silhouette. A flat, modest emissive keeps the pane looking sunlit
  // without re-adding the texture on top of itself.
  const glowMat = new THREE.MeshStandardMaterial({
    map: dayTex,
    emissive: 0xffffff,
    emissiveIntensity: 0.12,
    roughness: 0.6,
  });
  const glow = new THREE.Mesh(new THREE.PlaneGeometry(1.3, 1.5), glowMat);

  const sillMat = new THREE.MeshStandardMaterial({ color: 0xf0ece0, roughness: 0.7 });
  const border = new THREE.Mesh(new THREE.BoxGeometry(1.45, 1.65, 0.05), sillMat);
  border.position.z = -0.035;
  const mullionV = new THREE.Mesh(new THREE.BoxGeometry(0.03, 1.5, 0.03), sillMat);
  const mullionH = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.03, 0.03), sillMat);

  const group = new THREE.Group();
  group.add(border, glow, mullionV, mullionH);
  group.position.set(0.55, 1.35, BACK_WALL_Z + 0.03);
  for (const child of group.children) child.receiveShadow = true;
  root.add(group);

  return {
    setEnvironment(mode) {
      glowMat.map = mode === "evening" ? eveningTex : dayTex;
      glowMat.emissiveIntensity = mode === "evening" ? 0.25 : 0.12;
      glowMat.needsUpdate = true;
    },
  };
}

function buildWallArt(root, x, y, z, rotationY, tint) {
  const frame = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.55, 0.025),
    new THREE.MeshStandardMaterial({ color: 0x3a3028, roughness: 0.6 })
  );
  const art = new THREE.Mesh(
    new THREE.PlaneGeometry(0.33, 0.45),
    new THREE.MeshStandardMaterial({ color: tint, roughness: 0.85 })
  );
  art.position.z = 0.02;
  frame.add(art);
  frame.position.set(x, y, z);
  frame.rotation.y = rotationY;
  frame.receiveShadow = true;
  root.add(frame);
}

function buildEnclosure(root) {
  const wallMat = new THREE.MeshStandardMaterial({ color: 0xe9ddc8, roughness: 0.92 });
  const floorTex = parquetFloorTexture();
  floorTex.wrapS = THREE.RepeatWrapping;
  floorTex.wrapT = THREE.RepeatWrapping;
  floorTex.repeat.set(7, 32); // plank texture tiled, not stretched, across the whole floor
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(RIGHT_WALL_X - LEFT_WALL_X, 20),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.6 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = FLOOR_Y;
  floor.receiveShadow = true;
  root.add(floor);

  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(RIGHT_WALL_X - LEFT_WALL_X, 20), wallMat);
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.y = CEILING_Y;
  ceiling.receiveShadow = true;
  root.add(ceiling);

  const wallHeight = CEILING_Y - FLOOR_Y;
  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(RIGHT_WALL_X - LEFT_WALL_X, wallHeight), wallMat);
  backWall.position.set(0, FLOOR_Y + wallHeight / 2, BACK_WALL_Z);
  backWall.receiveShadow = true;
  root.add(backWall);

  const leftWall = new THREE.Mesh(new THREE.PlaneGeometry(8, wallHeight), wallMat);
  leftWall.rotation.y = Math.PI / 2;
  leftWall.position.set(LEFT_WALL_X, FLOOR_Y + wallHeight / 2, 0);
  leftWall.receiveShadow = true;
  root.add(leftWall);

  const rightWall = new THREE.Mesh(new THREE.PlaneGeometry(8, wallHeight), wallMat);
  rightWall.rotation.y = -Math.PI / 2;
  rightWall.position.set(RIGHT_WALL_X, FLOOR_Y + wallHeight / 2, 0);
  rightWall.receiveShadow = true;
  root.add(rightWall);
}

function buildCeilingLamp(root) {
  // group.position is the ceiling attachment point; everything below hangs
  // DOWN into the room (negative local Y) from there.
  const group = new THREE.Group();
  const cordMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.5 });
  const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.5, 6), cordMat);
  cord.position.y = -0.25;
  group.add(cord);

  const shade = new THREE.Mesh(
    new THREE.ConeGeometry(0.16, 0.14, 20, 1, true),
    new THREE.MeshStandardMaterial({ color: 0xf0e8d8, roughness: 0.6, side: THREE.DoubleSide })
  );
  shade.position.y = -0.5;
  group.add(shade);

  const bulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.035, 12, 12),
    new THREE.MeshStandardMaterial({ color: 0xffe9b0, emissive: 0xffc97a, emissiveIntensity: 0.6 })
  );
  bulb.position.y = -0.53;
  group.add(bulb);

  for (const child of group.children) child.castShadow = true;
  group.position.set(0, CEILING_Y, 0.2);
  root.add(group);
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
  buildChair(root, CHAIR_Z);
  buildBookshelf(root);
  buildSofa(root, RIGHT_WALL_X - 0.5, -Math.PI / 2);
  buildPlant(root, LEFT_WALL_X + 0.35, TABLE_CENTER_Z + 0.5, 1.1);
  buildPlant(root, RIGHT_WALL_X - 0.3, BACK_WALL_Z + 0.5, 0.9);
  buildPlant(root, BOARD_HALF_W + 1.0, TABLE_CENTER_Z - 0.3, 1.0);
  buildCeilingLamp(root);
  buildWallArt(root, RIGHT_WALL_X - 0.02, 1.5, TABLE_CENTER_Z - 0.5, -Math.PI / 2, 0x8a6a4a);
  buildWallArt(root, RIGHT_WALL_X - 0.02, 1.5, TABLE_CENTER_Z + 0.6, -Math.PI / 2, 0x4a6a8a);
  const window_ = buildWindow(root);

  return {
    update() {},
    setEnvironment(mode) {
      window_.setEnvironment(mode);
    },
  };
}
