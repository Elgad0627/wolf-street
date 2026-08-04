/**
 * WOLF STREET — command desk 3D scene.
 *
 * Replaces the old blocky animal office with role-based operator avatars:
 * clean procedural geometry, no external models, and motion tied to real bot
 * state. The scene stays offline and respects reduced-motion preferences.
 */
import * as THREE from './vendor/three.module.min.js';

const COLORS = {
  bg: 0x090d18,
  floor: 0x111827,
  floorAlt: 0x182235,
  wall: 0x0d1322,
  desk: 0x202a3a,
  deskDark: 0x121927,
  screen: 0x0b1220,
  ink: 0xe8eef8,
  muted: 0x7d8da8,
  cyan: 0x55c7f7,
  green: 0x48d597,
  gold: 0xe3b54f,
  red: 0xff665a,
  violet: 0xb695ff,
};

const ROLE = {
  direk: { name: 'DIRECTOR', role: 'CEO', animal: 'bear', color: COLORS.cyan, speed: 1.02, routeX: -2.38, bypass: -1, strong: true, patrol: [-2.38, -1.58], home: { pos: [-3.25, -1.72], face: 0, exit: [-2.72, -1.55] } },
  barri: { name: 'BARRY', role: 'RISK', animal: 'wolf', color: COLORS.red, speed: 0.94, routeX: 2.38, bypass: -1, patrol: [2.38, -1.58], home: { pos: [3.25, -1.72], face: 0, exit: [2.72, -1.55] } },
  igl: { name: 'EAGLE', role: 'TA', animal: 'eagle', color: COLORS.green, speed: 1.12, routeX: -2.92, bypass: -1, patrol: [-2.92, 0.28], home: { pos: [-3.72, -0.55], face: -Math.PI / 2, exit: [-3.05, -0.55] } },
  sovun: { name: 'OWL', role: 'NEWS', animal: 'owl', color: COLORS.violet, speed: 0.96, routeX: -2.68, bypass: 1, patrol: [-2.68, 1.95], home: { pos: [-3.72, 1.35], face: -Math.PI / 2, exit: [-3.05, 1.35] } },
  flash: { name: 'FLASH', role: 'EXEC', animal: 'cheetah', color: COLORS.gold, speed: 1.42, routeX: 2.92, bypass: -1, patrol: [2.92, 0.28], home: { pos: [3.72, -0.55], face: Math.PI / 2, exit: [3.05, -0.55] } },
  voron: { name: 'RAVEN', role: 'R&D', animal: 'raven', color: 0x8fa8ff, speed: 1.0, routeX: 2.68, bypass: 1, patrol: [2.68, 1.95], home: { pos: [3.72, 1.35], face: Math.PI / 2, exit: [3.05, 1.35] } },
  psikh: { name: 'PSYCHE', role: 'MOOD', animal: 'fox', color: 0xff8ccf, speed: 1.04, routeX: -2.05, bypass: 1, patrol: [-2.05, 2.32], home: { pos: [-3.2, 2.72], face: 0.45, exit: [-2.55, 2.3] } },
};

const HEAD_IMAGES = Object.fromEntries(
  ['bear', 'cheetah', 'eagle', 'fox', 'owl', 'raven', 'wolf']
    .map((name) => [name, new URL(`./assets/agents/${name}.png`, import.meta.url).href])
);
const BOARD_SLOTS = [[-0.9, -1.72], [0, -1.72], [0.9, -1.72]];
const BRIEFING_SLOT_BY_AGENT = {
  direk: { x: -1.72, z: -0.28 },
  barri: { x: 1.72, z: -0.28 },
  igl: { x: -1.18, z: -1.42 },
  sovun: { x: -1.18, z: 1.5 },
  flash: { x: 1.18, z: -1.42 },
  voron: { x: 1.18, z: 1.5 },
  psikh: { x: 0, z: 1.83 },
};
const LANE = { minX: -3.1, maxX: 3.1, minZ: -1.72, maxZ: 2.35 };
const OBSTACLES = {
  marketTable: { x: 0, z: 0.05, radius: 1.18, avoid: 1.58 },
};
const AGENT_RADIUS = 0.31;
const SAFE_GAP = AGENT_RADIUS * 2 + 0.08;
const PRIORITY = Object.keys(ROLE);
const REDUCED_MOTION = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

const matCache = new Map();
function material(color, emissive = 0, roughness = 0.72, metalness = 0.03) {
  const key = `${color}|${emissive}|${roughness}|${metalness}`;
  if (!matCache.has(key)) {
    matCache.set(key, new THREE.MeshStandardMaterial({
      color,
      emissive,
      roughness,
      metalness,
    }));
  }
  return matCache.get(key);
}

function mesh(geometry, color, emissive = 0) {
  const m = new THREE.Mesh(geometry, material(color, emissive));
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

function box(w, h, d, color, x = 0, y = 0, z = 0, emissive = 0) {
  const m = mesh(new THREE.BoxGeometry(w, h, d), color, emissive);
  m.position.set(x, y, z);
  return m;
}

function cyl(radiusTop, radiusBottom, height, color, x = 0, y = 0, z = 0, emissive = 0, segments = 18) {
  const m = mesh(new THREE.CylinderGeometry(radiusTop, radiusBottom, height, segments), color, emissive);
  m.position.set(x, y, z);
  return m;
}

function sphere(radius, color, x = 0, y = 0, z = 0, emissive = 0, segments = 24) {
  const m = mesh(new THREE.SphereGeometry(radius, segments, Math.max(12, Math.floor(segments / 2))), color, emissive);
  m.position.set(x, y, z);
  return m;
}

function segmentIntersectsCircle(a, b, circle) {
  const abx = b.x - a.x;
  const abz = b.z - a.z;
  const lenSq = abx * abx + abz * abz || 1;
  const t = THREE.MathUtils.clamp(((circle.x - a.x) * abx + (circle.z - a.z) * abz) / lenSq, 0, 1);
  const px = a.x + abx * t;
  const pz = a.z + abz * t;
  return Math.hypot(px - circle.x, pz - circle.z) < circle.radius;
}

function routeAroundMarketTable(a, b) {
  const table = OBSTACLES.marketTable;
  if (!segmentIntersectsCircle(a, b, table)) return [b];

  const sideX = Math.abs(a.x) > Math.abs(b.x)
    ? Math.sign(a.x || b.x || 1)
    : Math.sign(b.x || a.x || 1);
  const sideZ = Math.sign(((a.z + b.z) / 2) - table.z) || (a.z > table.z ? 1 : -1);
  const x = THREE.MathUtils.clamp(table.x + sideX * table.avoid, LANE.minX, LANE.maxX);
  const z = THREE.MathUtils.clamp(table.z + sideZ * table.avoid, LANE.minZ, LANE.maxZ);

  return [
    { x, z },
    b,
  ];
}

const headTextureCache = new Map();
function loadHeadTexture(def) {
  if (headTextureCache.has(def.animal)) return headTextureCache.get(def.animal);
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const accent = `#${def.color.toString(16).padStart(6, '0')}`;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;

  const paintFrame = () => {
    ctx.clearRect(0, 0, 256, 256);
    const glow = ctx.createRadialGradient(128, 112, 24, 128, 128, 126);
    glow.addColorStop(0, '#253246');
    glow.addColorStop(0.76, '#111827');
    glow.addColorStop(1, accent);
    ctx.beginPath();
    ctx.arc(128, 128, 124, 0, Math.PI * 2);
    ctx.fillStyle = glow;
    ctx.fill();
    ctx.lineWidth = 7;
    ctx.strokeStyle = accent;
    ctx.stroke();
  };
  paintFrame();

  const image = new Image();
  image.decoding = 'async';
  image.onload = () => {
    paintFrame();
    ctx.save();
    ctx.beginPath();
    ctx.arc(128, 128, 116, 0, Math.PI * 2);
    ctx.clip();
    if (def.animal === 'raven') {
      ctx.drawImage(image, -42, -38, 340, 340);
    } else {
      ctx.drawImage(image, 6, 6, 244, 244);
    }
    ctx.restore();
    texture.needsUpdate = true;
  };
  image.src = HEAD_IMAGES[def.animal];
  texture.needsUpdate = true;
  headTextureCache.set(def.animal, texture);
  return texture;
}

function buildOperator(def) {
  const g = new THREE.Group();
  const suit = def.strong ? 0x17243a : 0x1a2332;
  const suitDark = 0x0c1320;
  const shirt = 0xe8eef8;
  const skin = 0xb8c3d3;
  const accent = def.color;
  const strong = Boolean(def.strong);
  const shoulderX = strong ? 0.35 : 0.29;

  // Tailored human body: jacket, shirt, lapels and role-coloured tie.
  const body = cyl(strong ? 0.23 : 0.19, strong ? 0.31 : 0.255, strong ? 0.7 : 0.64, suit, 0, 0.69, 0, 0, 28);
  body.scale.z = 0.78;
  g.add(body);
  g.add(box(strong ? 0.66 : 0.55, 0.11, 0.25, suitDark, 0, 0.94, 0));
  const shirtFront = box(0.15, 0.34, 0.018, shirt, 0, 0.78, 0.195);
  shirtFront.rotation.z = 0.01;
  g.add(shirtFront);
  const tie = box(0.045, 0.27, 0.025, accent, 0, 0.77, 0.217, accent);
  tie.rotation.z = 0.01;
  g.add(tie);
  for (const side of [-1, 1]) {
    const lapel = box(0.18, 0.045, 0.022, suitDark, side * 0.105, 0.88, 0.215);
    lapel.rotation.z = side * 0.72;
    g.add(lapel);
  }

  const neck = cyl(0.075, 0.085, 0.1, skin, 0, 1.06, 0, 0, 18);
  g.add(neck);
  const head = new THREE.Group();
  head.position.set(0, 1.29, 0.015);
  const portrait = new THREE.Sprite(new THREE.SpriteMaterial({
    map: loadHeadTexture(def),
    transparent: true,
    depthWrite: false,
  }));
  portrait.scale.set(strong ? 0.58 : 0.53, strong ? 0.58 : 0.53, 1);
  portrait.position.z = 0.04;
  head.add(portrait);
  g.add(head);

  const arms = [];
  for (const side of [-1, 1]) {
    const arm = new THREE.Group();
    arm.position.set(side * shoulderX, 0.91, 0);
    arm.add(sphere(strong ? 0.09 : 0.075, suit, 0, 0, 0, 0, 16));
    const upper = cyl(0.052, 0.066, 0.35, suit, 0, -0.16, 0, 0, 16);
    upper.rotation.z = side * 0.16;
    arm.add(upper);
    const cuff = cyl(0.048, 0.05, 0.06, shirt, side * 0.025, -0.35, 0.01, 0, 14);
    cuff.rotation.z = side * 0.12;
    arm.add(cuff);
    arm.add(sphere(0.058, skin, side * 0.035, -0.42, 0.035, 0, 14));
    g.add(arm);
    arms.push(arm);
  }

  const legs = [];
  for (const side of [-1, 1]) {
    const leg = new THREE.Group();
    leg.position.set(side * 0.105, 0.38, 0);
    leg.add(cyl(0.058, 0.067, 0.43, suitDark, 0, -0.2, 0, 0, 14));
    const shoe = box(0.14, 0.065, 0.24, 0x060a11, side * 0.008, -0.445, 0.065);
    shoe.rotation.x = -0.04;
    leg.add(shoe);
    g.add(leg);
    legs.push(leg);
  }

  const halo = cyl(0.3, 0.3, 0.014, accent, 0, 0.035, 0, accent, 40);
  halo.material = new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0.16 });
  halo.receiveShadow = false;
  g.add(halo);
  const shadow = new THREE.Mesh(
    new THREE.CircleGeometry(0.31, 32),
    new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.24, depthWrite: false })
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.008;
  g.add(shadow);

  return { group: g, parts: { head, portrait, arms, legs, halo } };
}

function buildOffice(scene) {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(12.8, 8.6),
    new THREE.MeshStandardMaterial({ color: COLORS.floor, roughness: 0.68, metalness: 0.08 })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(12.8, 16, COLORS.floorAlt, 0x23304a);
  grid.position.y = 0.003;
  grid.material.transparent = true;
  grid.material.opacity = 0.34;
  scene.add(grid);

  // A subtle circulation loop keeps the centre visibly clear and makes the
  // office read like an intentional professional workspace.
  scene.add(buildCirculationLoop());

  const back = box(12.8, 2.8, 0.16, COLORS.wall, 0, 1.4, -4.18);
  back.receiveShadow = true;
  scene.add(back);
  for (const sx of [-6.35, 6.35]) {
    const side = box(0.16, 2.8, 8.6, COLORS.wall, sx, 1.4, 0);
    side.receiveShadow = true;
    scene.add(side);
  }

  scene.add(buildLightRail(0, -4.05, COLORS.cyan));
  scene.add(buildLightRail(0, 3.92, COLORS.violet));
  scene.add(buildMarketTable(0, 0.05));
  scene.add(buildServerRack(-5.35, -3.25, COLORS.green));
  scene.add(buildServerRack(5.35, -3.25, COLORS.red));
  scene.add(buildBriefingTable(0.1, 3.22));
  scene.add(buildMoodArc(-3.35, 2.86));
  scene.add(buildPlant(-5.62, 3.45));
  scene.add(buildPlant(5.62, 3.45));
  scene.add(buildWindowWall());

  const desks = [
    { x: -3.35, z: -2.35, ry: 0, w: 1.72, color: ROLE.direk.color },
    { x: 3.35, z: -2.35, ry: 0, w: 1.72, color: ROLE.barri.color },
    { x: -4.72, z: -0.55, ry: Math.PI / 2, w: 1.34, color: ROLE.igl.color },
    { x: -4.72, z: 1.35, ry: Math.PI / 2, w: 1.34, color: ROLE.sovun.color },
    { x: 4.72, z: -0.55, ry: -Math.PI / 2, w: 1.34, color: ROLE.flash.color },
    { x: 4.72, z: 1.35, ry: -Math.PI / 2, w: 1.34, color: ROLE.voron.color },
  ];
  for (const d of desks) scene.add(buildDesk(d));

  return buildBoard(scene);
}

function buildCirculationLoop() {
  const g = new THREE.Group();
  const laneMat = new THREE.MeshBasicMaterial({ color: COLORS.cyan, transparent: true, opacity: 0.055, depthWrite: false });
  const edgeMat = new THREE.MeshBasicMaterial({ color: COLORS.cyan, transparent: true, opacity: 0.18, depthWrite: false });
  const strips = [
    { w: 6.4, d: 0.46, x: 0, z: -1.62 },
    { w: 6.4, d: 0.46, x: 0, z: 2.18 },
    { w: 0.46, d: 3.8, x: -2.84, z: 0.28 },
    { w: 0.46, d: 3.8, x: 2.84, z: 0.28 },
  ];
  for (const strip of strips) {
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(strip.w, strip.d), laneMat);
    plate.rotation.x = -Math.PI / 2;
    plate.position.set(strip.x, 0.008, strip.z);
    g.add(plate);
  }
  for (const radius of [1.43, 1.55]) {
    const ring = new THREE.Mesh(new THREE.RingGeometry(radius, radius + 0.018, 80), edgeMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(0, 0.011, 0.05);
    g.add(ring);
  }
  return g;
}

function buildPlant(x, z) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.add(cyl(0.24, 0.18, 0.34, 0x263244, 0, 0.17, 0, 0, 22));
  for (let i = 0; i < 7; i += 1) {
    const angle = (i / 7) * Math.PI * 2;
    const leaf = sphere(0.18, i % 2 ? 0x2b6c57 : 0x338267, Math.cos(angle) * 0.18, 0.48 + (i % 3) * 0.09, Math.sin(angle) * 0.18, 0, 14);
    leaf.scale.set(0.72, 1.45, 0.48);
    leaf.rotation.z = Math.cos(angle) * 0.35;
    g.add(leaf);
  }
  return g;
}

function buildWindowWall() {
  const g = new THREE.Group();
  g.position.set(0, 0, -4.07);
  for (const x of [-4.9, -3.72, 3.72, 4.9]) {
    const pane = box(0.96, 1.72, 0.025, 0x10243a, x, 1.34, 0, 0x071421);
    pane.material = new THREE.MeshStandardMaterial({ color: 0x10243a, emissive: 0x06111c, roughness: 0.24, metalness: 0.26 });
    g.add(pane);
    for (let i = 0; i < 5; i += 1) {
      const light = box(0.055, 0.045 + (i % 2) * 0.04, 0.008, i % 3 === 0 ? COLORS.gold : COLORS.cyan, x - 0.32 + i * 0.16, 0.68 + (i % 4) * 0.22, 0.018, i % 3 === 0 ? COLORS.gold : COLORS.cyan);
      light.material = new THREE.MeshBasicMaterial({ color: light.material.color, transparent: true, opacity: 0.55 });
      g.add(light);
    }
  }
  return g;
}

function buildLightRail(x, z, color) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  const rail = box(11.4, 0.035, 0.035, color, 0, 2.18, 0, color);
  rail.material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.8 });
  g.add(rail);
  return g;
}

function makeTerminalTexture(color) {
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 160;
  const ctx = canvas.getContext('2d');
  const tone = `#${color.toString(16).padStart(6, '0')}`;
  ctx.fillStyle = '#07101b';
  ctx.fillRect(0, 0, 320, 160);
  ctx.strokeStyle = 'rgba(125, 150, 180, .15)';
  ctx.lineWidth = 1;
  for (let x = 0; x <= 320; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 160); ctx.stroke(); }
  for (let y = 0; y <= 160; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(320, y); ctx.stroke(); }
  ctx.strokeStyle = tone;
  ctx.shadowColor = tone;
  ctx.shadowBlur = 8;
  ctx.lineWidth = 4;
  ctx.beginPath();
  for (let i = 0; i < 18; i += 1) {
    const x = 12 + i * 17;
    const y = 96 - Math.sin(i * 0.82 + color * 0.00001) * 28 - i * 1.5;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.shadowBlur = 0;
  ctx.fillStyle = '#8ea0b8';
  ctx.font = '700 18px ui-monospace, monospace';
  ctx.fillText('LIVE / 15M', 14, 24);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function buildDesk({ x, z, ry, w, color }) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.rotation.y = ry;
  g.add(box(w, 0.08, 0.66, COLORS.desk, 0, 0.66, 0));
  g.add(box(w * 0.92, 0.04, 0.05, color, 0, 0.72, 0.31, color));
  for (const [lx, lz] of [[-w / 2 + 0.09, 0.23], [w / 2 - 0.09, 0.23], [-w / 2 + 0.09, -0.23], [w / 2 - 0.09, -0.23]]) {
    g.add(box(0.07, 0.62, 0.07, COLORS.deskDark, lx, 0.34, lz));
  }
  g.add(box(0.11, 0.10, 0.08, COLORS.screen, 0, 0.75, -0.13));
  g.add(box(0.72, 0.42, 0.04, 0x080d16, 0, 0.99, -0.15));
  const screen = new THREE.Mesh(
    new THREE.PlaneGeometry(0.65, 0.34),
    new THREE.MeshBasicMaterial({ map: makeTerminalTexture(color), toneMapped: false })
  );
  screen.position.set(0, 0.99, -0.124);
  g.add(screen);
  const keyboard = box(0.48, 0.025, 0.2, 0x0b111d, 0, 0.72, 0.08);
  keyboard.rotation.x = -0.1;
  g.add(keyboard);
  return g;
}

function buildMarketTable(x, z) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.add(cyl(0.92, 0.92, 0.07, 0x1c2637, 0, 0.54, 0, 0, 36));
  g.add(cyl(0.08, 0.12, 0.54, 0x111827, 0, 0.27, 0, 0, 20));
  const ring = cyl(1.08, 1.08, 0.015, COLORS.cyan, 0, 0.59, 0, COLORS.cyan, 48);
  ring.material = new THREE.MeshBasicMaterial({ color: COLORS.cyan, transparent: true, opacity: 0.38 });
  g.add(ring);
  for (let i = 0; i < 10; i += 1) {
    const angle = (i / 10) * Math.PI * 2;
    const h = 0.12 + (i % 4) * 0.065;
    const bar = box(0.055, h, 0.055, i % 3 === 0 ? COLORS.red : COLORS.green, Math.cos(angle) * 0.56, 0.64 + h / 2, Math.sin(angle) * 0.56);
    g.add(bar);
  }
  return g;
}

function buildBriefingTable(x, z) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.add(box(1.45, 0.08, 0.54, 0x1b2536, 0, 0.58, 0));
  g.add(box(1.2, 0.02, 0.035, COLORS.gold, 0, 0.64, 0.22, COLORS.gold));
  g.add(box(0.16, 0.46, 0.16, 0x111827, -0.52, 0.32, 0));
  g.add(box(0.16, 0.46, 0.16, 0x111827, 0.52, 0.32, 0));
  return g;
}

function buildServerRack(x, z, color) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  g.add(box(0.62, 1.16, 0.42, 0x141c2b, 0, 0.58, 0));
  for (let i = 0; i < 5; i += 1) {
    g.add(box(0.44, 0.045, 0.025, color, 0, 0.25 + i * 0.17, 0.225, color));
  }
  return g;
}

function buildMoodArc(x, z) {
  const g = new THREE.Group();
  g.position.set(x, 0, z);
  const disc = cyl(0.82, 0.82, 0.025, 0x1a2435, 0, 0.015, 0, 0, 36);
  disc.receiveShadow = true;
  g.add(disc);
  const dot = sphere(0.055, COLORS.violet, 0.48, 0.08, -0.18, COLORS.violet, 16);
  g.add(dot);
  return g;
}

function buildBoard(scene) {
  const canvas = document.createElement('canvas');
  canvas.width = 640;
  canvas.height = 360;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;

  scene.add(box(4.1, 2.3, 0.1, 0x070b13, 0, 1.62, -4.01));
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(3.86, 2.08), new THREE.MeshBasicMaterial({ map: texture }));
  screen.position.set(0, 1.62, -3.95);
  scene.add(screen);

  let latest = {};
  const spark = Array.from({ length: 42 }, (_, i) => 0.5 + Math.sin(i * 0.55) * 0.18 + Math.cos(i * 0.19) * 0.14);

  const trim = (value, max = 44) => {
    const text = String(value || '').trim();
    return text.length > max ? `${text.slice(0, max - 3)}...` : text;
  };

  const toneFor = (action) => {
    const a = String(action || 'hold').toLowerCase();
    if (a === 'buy' || a === 'long') return '#48d597';
    if (a === 'sell' || a === 'short') return '#ff665a';
    return '#e3b54f';
  };

  const drawSparkline = (ctx, x, y, w, h, tone, shift = 0) => {
    ctx.save();
    ctx.strokeStyle = 'rgba(125,141,168,0.22)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 4; i += 1) {
      const gy = y + (h / 3) * i;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = tone;
    ctx.lineWidth = 4;
    ctx.shadowColor = tone;
    ctx.shadowBlur = 12;
    ctx.beginPath();
    for (let i = 0; i < spark.length; i += 1) {
      const v = spark[(i + shift) % spark.length];
      const px = x + (w / (spark.length - 1)) * i;
      const py = y + h - THREE.MathUtils.clamp(v, 0.08, 0.92) * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  };

  const pill = (ctx, text, x, y, color) => {
    ctx.save();
    ctx.font = '800 18px ui-monospace, Consolas, monospace';
    const w = ctx.measureText(text).width + 26;
    ctx.fillStyle = 'rgba(11,18,32,0.92)';
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(x, y, w, 34, 16);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fillText(text, x + 13, y + 23);
    ctx.restore();
  };

  const render = () => {
    const b = latest;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const gradient = ctx.createLinearGradient(0, 0, 640, 360);
    gradient.addColorStop(0, '#07101f');
    gradient.addColorStop(0.55, '#0b1220');
    gradient.addColorStop(1, '#101827');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 640, 360);
    ctx.strokeStyle = 'rgba(85,199,247,0.28)';
    ctx.lineWidth = 2;
    ctx.strokeRect(12, 12, 616, 336);

    const now = Date.now();
    const panel = Math.floor(now / 2600) % 4;
    const action = String(b.action || 'hold').toUpperCase();
    const tone = toneFor(action);
    const symbol = b.symbol || 'BTC/USDT';
    const price = b.price || '-';
    const conf = b.confidence != null ? `${b.confidence}%` : '-';
    const shift = Math.floor(now / 180) % spark.length;

    ctx.fillStyle = '#7d8da8';
    ctx.font = '800 20px ui-monospace, Consolas, monospace';
    ctx.fillText('LIVE COMMAND BOARD', 34, 50);
    pill(ctx, b.scanning ? 'SCANNING' : 'STANDBY', 408, 26, b.scanning ? '#55c7f7' : '#7d8da8');

    ctx.fillStyle = '#e8eef8';
    ctx.font = '900 44px ui-monospace, Consolas, monospace';
    ctx.fillText(symbol, 34, 112);
    ctx.fillStyle = '#b6c3d6';
    ctx.font = '700 26px ui-monospace, Consolas, monospace';
    ctx.fillText(price, 36, 150);

    ctx.fillStyle = tone;
    ctx.font = '900 64px ui-monospace, Consolas, monospace';
    ctx.fillText(action, 36, 232);

    ctx.fillStyle = '#7d8da8';
    ctx.font = '700 18px ui-monospace, Consolas, monospace';
    ctx.fillText(`CONF ${conf}`, 410, 108);
    ctx.fillText(`OPEN ${b.openCount ?? 0}`, 410, 138);
    ctx.fillStyle = b.barriRisk ? '#ff665a' : '#48d597';
    ctx.fillText(b.barriRisk ? 'RISK CHECK' : 'RISK OK', 410, 168);

    drawSparkline(ctx, 330, 202, 260, 86, tone, shift);

    ctx.fillStyle = 'rgba(11,18,32,0.72)';
    ctx.fillRect(32, 260, 576, 58);
    ctx.strokeStyle = 'rgba(85,199,247,0.2)';
    ctx.strokeRect(32, 260, 576, 58);

    ctx.fillStyle = '#7d8da8';
    ctx.font = '800 16px ui-monospace, Consolas, monospace';
    ctx.fillText(['CANDIDATE', 'AGENT FEED', 'RISK / MOOD', 'MARKET PULSE'][panel], 48, 284);
    ctx.fillStyle = '#e8eef8';
    ctx.font = '700 20px ui-monospace, Consolas, monospace';
    const lines = b.lines || {};
    const text = panel === 0
      ? `${symbol} candidate: ${action} / confidence ${conf}`
      : panel === 1
        ? trim(lines.direk || lines.igl || 'Agents waiting for next closed candle.', 58)
        : panel === 2
          ? `Fear ${b.fearValue ?? 50} / news ${String(b.newsImpact || 'neutral').toUpperCase()}`
          : `Momentum map ${action} - scanner keeps watching structure.`;
    ctx.fillText(text, 48, 310);

    ctx.fillStyle = '#55c7f7';
    for (let i = 0; i < 4; i += 1) {
      ctx.globalAlpha = i === panel ? 1 : 0.25;
      ctx.fillRect(514 + i * 18, 46, 10, 4);
    }
    ctx.globalAlpha = 1;
    texture.needsUpdate = true;
  };

  const draw = (b = {}) => {
    latest = { ...latest, ...b };
    render();
  };
  draw();
  window.setInterval(render, 2600);
  return draw;
}

class Operator {
  constructor(id, def, scene, overlay) {
    this.id = id;
    this.def = def;
    const built = buildOperator(def);
    this.mesh = built.group;
    this.parts = built.parts;
    this.mesh.position.set(def.home.pos[0], 0, def.home.pos[1]);
    this.mesh.rotation.y = def.home.face;
    scene.add(this.mesh);

    this.state = 'idle';
    this.stateTimer = 4 + Math.random() * 8;
    this.path = [];
    this.arriveAction = null;
    this.phase = Math.random() * Math.PI * 2;
    this.facePartner = null;
    this.bubbleTimer = 0;
    this.waitTimer = 0;
    this.yielding = false;

    this.label = document.createElement('div');
    this.label.className = 'o3d-label';
    this.label.textContent = `${def.name} · ${def.role}`;
    const cssColor = `#${def.color.toString(16).padStart(6, '0')}`;
    this.label.style.setProperty('--agent-color', cssColor);
    overlay.appendChild(this.label);

    this.bubble = document.createElement('div');
    this.bubble.className = 'o3d-bubble';
    this.bubble.style.setProperty('--agent-color', cssColor);
    overlay.appendChild(this.bubble);
  }

  say(text, seconds = 5) {
    if (!text) return;
    this.bubble.textContent = text;
    this.bubble.classList.add('show');
    this.bubbleTimer = seconds;
  }

  atHome() {
    return Math.hypot(this.mesh.position.x - this.def.home.pos[0], this.mesh.position.z - this.def.home.pos[1]) < 0.2;
  }

  requestSidestep(blocker) {
    if (this.yielding || !this.path.length) return;
    const pos = this.mesh.position;
    const target = this.path[0];
    const dx = target.x - pos.x;
    const dz = target.z - pos.z;
    const length = Math.hypot(dx, dz) || 1;
    let sideX = (-dz / length) * 0.46 * this.def.bypass;
    let sideZ = (dx / length) * 0.46 * this.def.bypass;
    const candidate = {
      x: THREE.MathUtils.clamp(pos.x + sideX, LANE.minX, LANE.maxX),
      z: THREE.MathUtils.clamp(pos.z + sideZ, LANE.minZ, LANE.maxZ),
      yield: true,
    };
    const table = OBSTACLES.marketTable;
    if (Math.hypot(candidate.x - table.x, candidate.z - table.z) < table.radius) {
      sideX *= -1;
      sideZ *= -1;
      candidate.x = THREE.MathUtils.clamp(pos.x + sideX, LANE.minX, LANE.maxX);
      candidate.z = THREE.MathUtils.clamp(pos.z + sideZ, LANE.minZ, LANE.maxZ);
    }
    if (Math.hypot(candidate.x - blocker.mesh.position.x, candidate.z - blocker.mesh.position.z) > SAFE_GAP) {
      this.path.unshift(candidate);
      this.yielding = true;
    }
  }

  goTo(point, arriveAction = 'wander') {
    const from = { x: this.mesh.position.x, z: this.mesh.position.z };
    const clampLane = (p) => ({
      x: THREE.MathUtils.clamp(p.x, LANE.minX, LANE.maxX),
      z: THREE.MathUtils.clamp(p.z, LANE.minZ, LANE.maxZ),
    });
    const target = arriveAction === 'briefing'
      ? BRIEFING_SLOT_BY_AGENT[this.id] || point
      : point;
    const routeX = THREE.MathUtils.clamp(this.def.routeX || (from.x < 0 ? -2.35 : 2.35), LANE.minX, LANE.maxX);
    const anchors = [];
    if (this.atHome()) anchors.push(clampLane({ x: this.def.home.exit[0], z: this.def.home.exit[1] }));
    const start = anchors.length ? anchors[anchors.length - 1] : clampLane(from);
    anchors.push(clampLane({ x: routeX, z: start.z }));
    const changingSide = Math.sign(routeX) !== Math.sign(target.x) && Math.abs(target.x) > 0.35;
    if (changingSide) {
      const bypassZ = OBSTACLES.marketTable.z + this.def.bypass * OBSTACLES.marketTable.avoid;
      anchors.push(clampLane({ x: routeX, z: bypassZ }));
      anchors.push(clampLane({ x: Math.sign(target.x) * Math.max(OBSTACLES.marketTable.avoid, Math.abs(target.x)), z: bypassZ }));
    } else {
      anchors.push(clampLane({ x: routeX, z: target.z }));
    }
    anchors.push(clampLane(target));

    const routed = [];
    for (const anchor of anchors) {
      const previous = routed.length ? routed[routed.length - 1] : from;
      routed.push(...routeAroundMarketTable(previous, anchor));
    }
    this.path = routed.filter((p, i) => {
      const prev = i === 0 ? from : routed[i - 1];
      return Math.hypot(p.x - prev.x, p.z - prev.z) > 0.12;
    });
    this.state = 'walking';
    this.arriveAction = arriveAction;
    this.facePartner = null;
    for (const arm of this.parts.arms) arm.rotation.z = 0;
  }

  update(dt, world) {
    if (this.bubbleTimer > 0) {
      this.bubbleTimer -= dt;
      if (this.bubbleTimer <= 0) this.bubble.classList.remove('show');
    }
    if (this.state === 'walking') this.walk(dt, world);
    else this.idle(dt, world);
  }

  walk(dt, world) {
    const target = this.path[0];
    if (!target) return this.finishWalk();
    const pos = this.mesh.position;
    const dx = target.x - pos.x;
    const dz = target.z - pos.z;
    const dist = Math.hypot(dx, dz);
    if (dist < 0.18) {
      this.path.shift();
      if (target.yield) this.yielding = false;
      if (!this.path.length) this.finishWalk();
      return;
    }
    const heading = Math.atan2(dx, dz);
    let delta = heading - this.mesh.rotation.y;
    while (delta > Math.PI) delta -= Math.PI * 2;
    while (delta < -Math.PI) delta += Math.PI * 2;
    this.mesh.rotation.y += THREE.MathUtils.clamp(delta, -7 * dt, 7 * dt);

    const step = Math.min(this.def.speed * dt, dist);
    let nextX = pos.x + (dx / dist) * step;
    let nextZ = pos.z + (dz / dist) * step;

    const table = OBSTACLES.marketTable;
    const tableDist = Math.hypot(nextX - table.x, nextZ - table.z);
    if (tableDist < table.radius) {
      const away = Math.atan2(nextZ - table.z, nextX - table.x);
      nextX = table.x + Math.cos(away) * table.radius;
      nextZ = table.z + Math.sin(away) * table.radius;
    }

    if (!world.canAdvance(this, nextX, nextZ)) {
      this.waitTimer += dt;
      this.parts.legs[0].rotation.x *= 0.72;
      this.parts.legs[1].rotation.x *= 0.72;
      this.parts.arms[0].rotation.x *= 0.72;
      this.parts.arms[1].rotation.x *= 0.72;
      pos.y = 0;
      // Deadlock watchdog: after a brief courteous pause, back away along the
      // personal lane. This creates space for the reserved sidestep without a
      // teleport or two bodies walking through each other.
      if (this.waitTimer > 0.7) {
        const retreat = Math.min(this.def.speed * dt * 0.42, 0.018);
        const backX = THREE.MathUtils.clamp(pos.x - (dx / dist) * retreat, LANE.minX, LANE.maxX);
        const backZ = THREE.MathUtils.clamp(pos.z - (dz / dist) * retreat, LANE.minZ, LANE.maxZ);
        const table = OBSTACLES.marketTable;
        if (Math.hypot(backX - table.x, backZ - table.z) >= table.radius) {
          pos.x = backX;
          pos.z = backZ;
        }
      }
      return;
    }
    this.waitTimer = 0;
    pos.x = THREE.MathUtils.clamp(nextX, LANE.minX, LANE.maxX);
    pos.z = THREE.MathUtils.clamp(nextZ, LANE.minZ, LANE.maxZ);
    this.phase += dt * this.def.speed * 7.0;
    const swing = Math.sin(this.phase);
    this.parts.legs[0].rotation.x = swing * 0.42;
    this.parts.legs[1].rotation.x = -swing * 0.42;
    this.parts.arms[0].rotation.x = -swing * 0.24;
    this.parts.arms[1].rotation.x = swing * 0.24;
    pos.y = Math.abs(swing) * 0.025;
  }

  finishWalk() {
    this.state = 'idle';
    this.mesh.position.y = 0;
    for (const leg of this.parts.legs) leg.rotation.x = 0;
    for (const arm of this.parts.arms) {
      arm.rotation.x = 0;
      arm.rotation.z = 0;
    }
    this.stateTimer = this.arriveAction === 'briefing' ? 5 + Math.random() * 5 : 7 + Math.random() * 12;
    if (this.arriveAction === 'home') {
      this.mesh.position.set(this.def.home.pos[0], 0, this.def.home.pos[1]);
      this.mesh.rotation.y = this.def.home.face;
    }
    if (this.arriveAction === 'board') this.mesh.rotation.y = Math.PI;
  }

  idle(dt, world) {
    const t = world.time;
    this.mesh.scale.y = 1 + Math.sin(t * 1.8 + this.phase) * 0.012;
    this.parts.head.rotation.y = Math.sin(t * 0.55 + this.phase) * 0.16;
    this.parts.halo.rotation.y += dt * 0.35;
    this.parts.halo.material.opacity = 0.16 + Math.sin(t * 1.6 + this.phase) * 0.04;
    if (this.atHome()) {
      // Quiet keyboard work at the assigned terminal.
      this.parts.arms[0].rotation.x = -0.42 + Math.sin(t * 5.2 + this.phase) * 0.07;
      this.parts.arms[1].rotation.x = -0.42 + Math.sin(t * 5.2 + this.phase + Math.PI) * 0.07;
    } else if (this.arriveAction === 'briefing') {
      // Small, restrained hand gestures during a hypothesis discussion.
      this.parts.arms[0].rotation.z = Math.sin(t * 1.6 + this.phase) * 0.12;
      this.parts.arms[1].rotation.z = -Math.sin(t * 1.6 + this.phase) * 0.12;
    }
    if (this.facePartner) {
      const p = this.facePartner.mesh ? this.facePartner.mesh.position : this.facePartner;
      const heading = Math.atan2(p.x - this.mesh.position.x, p.z - this.mesh.position.z);
      let delta = heading - this.mesh.rotation.y;
      while (delta > Math.PI) delta -= Math.PI * 2;
      while (delta < -Math.PI) delta += Math.PI * 2;
      this.mesh.rotation.y += delta * Math.min(1, dt * 5);
    }
    this.stateTimer -= dt;
    if (this.stateTimer <= 0) {
      this.stateTimer = 6 + Math.random() * 10;
      world.decideNextMove(this);
    }
  }
}

class OfficeWorld {
  constructor(wrap) {
    this.wrap = wrap;
    this.canvas = wrap.querySelector('canvas');
    this.overlay = wrap.querySelector('.office3d-overlay');
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLORS.bg);
    this.scene.fog = new THREE.Fog(COLORS.bg, 13, 25);

    this.camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.1, 60);
    this.baseCam = new THREE.Vector3(0, 7.35, 9.35);
    this.camera.position.copy(this.baseCam);
    this.camera.lookAt(0, 0.45, -0.55);

    this.scene.add(new THREE.HemisphereLight(0xcfe5ff, 0x111827, 0.88));
    this.scene.add(new THREE.AmbientLight(0xb8c7dd, 0.36));
    const key = new THREE.DirectionalLight(0xf3f7ff, 1.35);
    key.position.set(4.8, 9.0, 4.5);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.left = -8;
    key.shadow.camera.right = 8;
    key.shadow.camera.top = 8;
    key.shadow.camera.bottom = -8;
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x55c7f7, 0.42);
    rim.position.set(-5.5, 4.4, -3.2);
    this.scene.add(rim);
    const warm = new THREE.PointLight(0xe3b54f, 0.48, 9, 2);
    warm.position.set(0, 3.2, 2.1);
    this.scene.add(warm);

    this.drawBoard = buildOffice(this.scene);
    this.operators = {};
    for (const [id, def] of Object.entries(ROLE)) {
      this.operators[id] = new Operator(id, def, this.scene, this.overlay);
    }

    this.time = 0;
    this.prev = {};
    this.snapshot = null;
    this.cooldowns = {};
    this.briefingTimer = 12;
    this.idleLineTimer = 10;
    this._box = new THREE.Box3();
    this._corners = Array.from({ length: 8 }, () => new THREE.Vector3());
    this._size = { w: 0, h: 0 };

    this.resize();
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => this.resize()).observe(this.wrap);
    this.running = false;
    this.lastFrame = 0;
    if (!REDUCED_MOTION) {
      this.start();
      document.addEventListener('visibilitychange', () => (document.hidden ? this.stop() : this.start()));
    } else {
      this.renderOnce();
    }
  }

  resize() {
    const w = Math.max(1, Math.floor(this.wrap.clientWidth || 900));
    const h = Math.max(1, Math.floor(this.wrap.clientHeight || 480));
    if (this._size.w === w && this._size.h === h) return;
    this._size = { w, h };
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (REDUCED_MOTION) this.renderOnce();
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastFrame = performance.now();
    const loop = (now) => {
      if (!this.running) return;
      const dt = Math.min((now - this.lastFrame) / 1000, 0.1);
      this.lastFrame = now;
      this.tick(dt);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() {
    this.running = false;
  }

  renderOnce() {
    this.renderer.render(this.scene, this.camera);
    this.projectOverlays();
  }

  tick(dt) {
    this.time += dt;
    this.camera.position.x = this.baseCam.x + Math.sin(this.time * 0.12) * 0.32;
    this.camera.position.y = this.baseCam.y + Math.sin(this.time * 0.08) * 0.08;
    this.camera.lookAt(0, 0.45, -0.55);

    for (const operator of Object.values(this.operators)) operator.update(dt, this);
    this.updateBriefings(dt);

    this.idleLineTimer -= dt;
    if (this.idleLineTimer <= 0 && this.snapshot?.lines) {
      this.idleLineTimer = 16 + Math.random() * 18;
      const ids = Object.keys(this.operators);
      const id = ids[Math.floor(Math.random() * ids.length)];
      const line = this.snapshot.lines[id];
      if (line && this.operators[id].bubbleTimer <= 0) this.operators[id].say(line, 4.4);
    }

    this.renderer.render(this.scene, this.camera);
    this.projectOverlays();
  }

  projectOverlays() {
    const w = this.wrap.clientWidth;
    const h = this.wrap.clientHeight;
    const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
    for (const operator of Object.values(this.operators)) {
      this._box.setFromObject(operator.mesh);
      const { min, max } = this._box;
      this._corners[0].set(min.x, min.y, min.z);
      this._corners[1].set(min.x, min.y, max.z);
      this._corners[2].set(min.x, max.y, min.z);
      this._corners[3].set(min.x, max.y, max.z);
      this._corners[4].set(max.x, min.y, min.z);
      this._corners[5].set(max.x, min.y, max.z);
      this._corners[6].set(max.x, max.y, min.z);
      this._corners[7].set(max.x, max.y, max.z);
      let left = Infinity;
      let right = -Infinity;
      let top = Infinity;
      let visible = false;
      for (const corner of this._corners) {
        corner.project(this.camera);
        if (corner.z > -1 && corner.z < 1) visible = true;
        const sx = (corner.x * 0.5 + 0.5) * w;
        const sy = (-corner.y * 0.5 + 0.5) * h;
        left = Math.min(left, sx);
        right = Math.max(right, sx);
        top = Math.min(top, sy);
      }
      const x = clamp((left + right) / 2, 26, w - 26);
      const y = clamp(top, 20, h - 12);
      operator.label.style.transform = `translate(${x.toFixed(1)}px, ${(y - 10).toFixed(1)}px) translate(-50%, -100%)`;
      operator.label.style.display = visible ? '' : 'none';
      operator.bubble.style.transform = `translate(${x.toFixed(1)}px, ${clamp(y - 34, 48, h - 18).toFixed(1)}px) translate(-50%, -100%)`;
      operator.bubble.style.display = visible ? '' : 'none';
    }
  }

  canAdvance(operator, nextX, nextZ) {
    const myPriority = PRIORITY.indexOf(operator.id);
    for (const other of Object.values(this.operators)) {
      if (other === operator) continue;
      const currentDistance = Math.hypot(
        operator.mesh.position.x - other.mesh.position.x,
        operator.mesh.position.z - other.mesh.position.z
      );
      const nextDistance = Math.hypot(nextX - other.mesh.position.x, nextZ - other.mesh.position.z);
      if (nextDistance >= SAFE_GAP || nextDistance >= currentDistance) continue;

      // A seated/working colleague owns their spot. Between two walkers, the
      // stable role order acts as a right-of-way rule and prevents deadlocks.
      if (other.state !== 'walking') {
        operator.requestSidestep(other);
        return false;
      }
      const otherPriority = PRIORITY.indexOf(other.id);
      if (myPriority > otherPriority) {
        operator.requestSidestep(other);
        return false;
      }
    }
    return true;
  }

  decideNextMove(operator) {
    if (!operator.atHome() && Math.random() < 0.72) {
      operator.goTo({ x: operator.def.home.pos[0], z: operator.def.home.pos[1] }, 'home');
      return;
    }
    const roll = Math.random();
    if (roll < 0.58) {
      operator.stateTimer = 7 + Math.random() * 12;
    } else if (roll < 0.8) {
      operator.goTo({ x: operator.def.patrol[0], z: operator.def.patrol[1] }, 'patrol');
    } else if (this.operatorsCommitted('briefing').length < 3) {
      operator.goTo(BRIEFING_SLOT_BY_AGENT[operator.id], 'briefing');
    } else {
      operator.goTo({ x: operator.def.home.pos[0], z: operator.def.home.pos[1] }, 'home');
    }
  }

  operatorsAt(action) {
    return Object.values(this.operators).filter((c) => c.arriveAction === action && c.state === 'idle');
  }

  operatorsCommitted(action) {
    return Object.values(this.operators).filter((c) => c.arriveAction === action);
  }

  updateBriefings(dt) {
    const here = this.operatorsAt('briefing');
    if (here.length >= 2) {
      for (const operator of here) operator.facePartner = { x: OBSTACLES.marketTable.x, z: OBSTACLES.marketTable.z };
      this.briefingTimer -= dt;
      if (this.briefingTimer <= 0) {
        this.briefingTimer = 14 + Math.random() * 10;
        here[0].say('Checking risk and setup.', 4);
        window.setTimeout(() => here[1]?.say('No entry without structure.', 4), 1200);
      }
    }
  }

  cooldownOk(key, seconds) {
    const now = this.time;
    if ((this.cooldowns[key] || -1e9) + seconds > now) return false;
    this.cooldowns[key] = now;
    return true;
  }

  update(snap) {
    this.snapshot = snap;
    this.drawBoard({
      ...(snap.board || {}),
      scanning: snap.scanning,
      barriRisk: snap.barriRisk,
      newsImpact: snap.newsImpact,
      fearValue: snap.fearValue,
      openCount: snap.openCount,
      lines: snap.lines,
    });
    if (REDUCED_MOTION) {
      this.renderOnce();
      this.prev = snap;
      return;
    }

    const prev = this.prev;
    const c = this.operators;
    if (snap.board?.action && snap.board.action !== 'hold'
        && snap.board.action !== prev.board?.action && this.cooldownOk('decision', 45)) {
      c.direk.goTo({ x: BOARD_SLOTS[1][0], z: BOARD_SLOTS[1][1] }, 'board');
      c.direk.say(snap.lines?.direk || `Decision: ${snap.board.action.toUpperCase()}`, 6);
    }

    if (snap.scanning && this.cooldownOk('scan', 70)) c.igl.say(snap.lines?.igl, 4.5);

    if (snap.barriRisk && !prev.barriRisk && this.cooldownOk('risk', 60)) {
      c.barri.goTo({ x: BOARD_SLOTS[2][0], z: BOARD_SLOTS[2][1] }, 'board');
      c.barri.say(snap.lines?.barri || 'Risk is close to its limit.', 6);
    }

    const impact = snap.newsImpact || 'neutral';
    if (impact !== 'neutral' && impact !== prev.newsImpact && this.cooldownOk('news', 90)) {
      c.sovun.goTo({ x: BOARD_SLOTS[0][0], z: BOARD_SLOTS[0][1] }, 'board');
      c.sovun.say(snap.lines?.sovun, 6);
    }

    if (snap.openCount > (prev.openCount ?? snap.openCount) && this.cooldownOk('open', 20)) {
      c.flash.goTo({ x: BOARD_SLOTS[1][0], z: BOARD_SLOTS[1][1] }, 'board');
      c.flash.say(snap.lines?.flash || 'Executing the trade.', 5);
    }

    if (prev.closedCount != null && snap.closedCount > prev.closedCount) {
      const pnl = Number(snap.lastClosedPnl || 0);
      if (pnl > 0) {
        c.direk.say(`Up $${pnl.toFixed(2)}. Good work.`, 6);
        c.flash.say('Execution closed.', 4);
      } else {
        c.barri.say(`Down $${Math.abs(pnl).toFixed(2)}. Risk was limited.`, 6);
      }
    }

    if ((snap.fearValue < 25 || snap.fearValue > 80) && this.cooldownOk('mood', 120)) {
      c.psikh.say(snap.lines?.psikh, 5);
    }

    this.prev = snap;
  }
}

const wrap = document.getElementById('office3d-wrap');
if (wrap) {
  const world = new OfficeWorld(wrap);
  window.Office3D = { update: (snap) => world.update(snap) };
}
