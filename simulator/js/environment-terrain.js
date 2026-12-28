/**
 * Il Grande Uccello (1505) — Monte Ceceri Taş Ocağı Yamacı, Ahşap Fırlatma İskelesi,
 * Toskana Servileri, Kayalık Uçurum & Derin Vadi Çevre Modülü (Three.js r187 · v2.1)
 *
 * Bilimsel Kısıt (ADR-004):
 * - Uçuş koridorunda (|wx| <= 16 m, xPhys >= -6 m) arazi yüksekliği physics-core.js
 *   terrainHeight(xPhys, env) fonksiyonuyla BİREBİR aynıdır (0.00 m sapma).
 * - Tüm doğal materyallerde (arazi, pietra serena kayaları, serviler, ahşap) düşük
 *   envMapIntensity ile parlama/beyazlama önlenir; sıcak Toskana kontrastı korunur.
 * - Kaya geometrisi tamamen deterministik 3B koordinat gürültüsüyle üretilir (0 yırtık üçgen).
 */

import * as THREE from 'three';
import { terrainHeight } from './physics-core.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-6)));
  return t * t * (3 - 2 * t);
}

// Çok oktavlı yumuşak organik arazi gürültüsü (çizgili sinüs bantlarını kırar)
function fbm2D(x, z) {
  const n1 = Math.sin(x * 0.0061 + z * 0.0037) * Math.cos(x * 0.0043 - z * 0.0052);
  const n2 = Math.sin(x * 0.0147 - z * 0.0119 + 1.4) * Math.cos(x * 0.0103 + z * 0.0131);
  const n3 = Math.sin(x * 0.031 + z * 0.027 + 2.7) * 0.5;
  return n1 * 0.58 + n2 * 0.30 + n3 * 0.12;
}

/**
 * Tek kaynaklı 3D dünya koordinatı -> arazi yüksekliği fonksiyonu.
 * Dünya koordinatları: wx (sağ/sol metre), wz (-xPhys: ileri uçuş yönü -Z).
 */
export function getTerrainHeightAtWorld(wx, wz, env) {
  const xPhys = -wz;
  const baseH = terrainHeight(xPhys, env);
  const absX = Math.abs(wx);

  // Uçuş koridoru (|wx| <= 16 m, xPhys >= -6 m): physics-core.js ile 0.00 m tam uyum
  if (absX <= 16.0 && xPhys >= -6.0) {
    return baseH;
  }

  const corridorBlend = smoothstep(16.0, 54.0, absX);
  const dh = Math.max(env.launch_height_rel_m, 40.0);

  // Taş ocağı arkası (xPhys < -6 m): Monte Ceceri sırt platosu ve sol/sağ taş ocağı duvarları
  let rearRise = 0.0;
  if (xPhys < -6.0) {
    const backDist = -6.0 - xPhys;
    const backFactor = smoothstep(0.0, 26.0, backDist);
    const sideWall = smoothstep(8.0, 30.0, absX);
    rearRise =
      backFactor * (1.0 + sideWall * 10.5) +
      sideWall * fbm2D(wx * 2.2, xPhys * 2.2) * 3.8;
  }

  // Taş ocağı kanat uçurumları (xPhys ∈ [-35, +160], |wx| > 16): sol kanatta yüksek kayalık yar,
  // sağ kanatta kamera görüşünü açık tutan alçak doğal yamaç
  const quarryZone =
    smoothstep(-45.0, -5.0, xPhys) * (1.0 - smoothstep(95.0, 290.0, xPhys));
  const leftCliffBias = wx < 0 ? 1.25 : 0.65;
  const cliffRidge =
    quarryZone *
    corridorBlend *
    leftCliffBias *
    (fbm2D(wx * 1.9, xPhys * 1.6) * 11.0 + smoothstep(26.0, 120.0, absX) * 14.5);

  const terraceRaw = Math.sin(baseH * 0.22 + absX * 0.025);
  const quarryStep =
    quarryZone * corridorBlend * Math.sign(terraceRaw) * Math.pow(Math.abs(terraceRaw), 0.72) * 1.8;

  // Geniş Toskana vadisi tepeleri (organik fbm ile doğal tepeler ve sırtlar)
  const valleyZone = smoothstep(55.0, 340.0, xPhys);
  const wideBlend = smoothstep(16.0, 150.0, absX);
  const tuscanHills =
    valleyZone *
    wideBlend *
    (fbm2D(wx, xPhys) * (dh * 0.24) + smoothstep(210.0, 680.0, absX) * (dh * 0.20));

  const farRim = smoothstep(340.0, 980.0, absX) * (dh * 0.26);

  const total = baseH + rearRise + cliffRidge + quarryStep + tuscanHills + farRim;
  return Math.max(-6.0, total);
}

/**
 * Sonlu farkla arazi yüzey normali (birim vektör, +Y yukarı).
 */
export function getTerrainNormalAtWorld(wx, wz, env, eps = 0.6) {
  const hL = getTerrainHeightAtWorld(wx - eps, wz, env);
  const hR = getTerrainHeightAtWorld(wx + eps, wz, env);
  const hD = getTerrainHeightAtWorld(wx, wz - eps, env);
  const hU = getTerrainHeightAtWorld(wx, wz + eps, env);
  return new THREE.Vector3(hL - hR, 2.0 * eps, hD - hU).normalize();
}

// ---------------------------------------------------------------------------
// Prosedürel PBR Canvas Dokuları (Harici ağ yok, zengin Toskana taş & toprak)
// ---------------------------------------------------------------------------

function createQuarryGroundTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(150501);

  ctx.fillStyle = '#aba08b';
  ctx.fillRect(0, 0, size, size);

  // Organik toprak lekeleri, kırmataş ve ot kümeleri
  for (let i = 0; i < 6500; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 2 + rand() * 14;
    const h = 1.5 + rand() * 6;
    const v = 138 + Math.floor((rand() - 0.5) * 68);
    const r = Math.min(255, v + 8);
    const g = Math.min(255, v + 4);
    const b = Math.max(0, v - 10);
    ctx.fillStyle = `rgba(${r},${g},${b},${0.18 + rand() * 0.25})`;
    ctx.fillRect(x, y, w, h);
  }

  // Küçük çakıl/taş dokusu
  for (let i = 0; i < 650; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const rad = 1 + rand() * 3.2;
    const dark = rand() < 0.55;
    ctx.fillStyle = dark ? 'rgba(64, 54, 42, 0.24)' : 'rgba(195, 184, 162, 0.20)';
    ctx.beginPath();
    ctx.ellipse(x, y, rad * 1.4, rad * 0.85, rand() * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }

  // Kireçtaşı kaya çatlak izleri
  ctx.strokeStyle = 'rgba(54, 44, 32, 0.16)';
  ctx.lineWidth = 1.3;
  for (let i = 0; i < 110; i++) {
    let x = rand() * size;
    let y = rand() * size;
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (let s = 0; s < 5; s++) {
      x += (rand() - 0.5) * 34;
      y += (rand() - 0.5) * 18;
      ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(44, 72);
  return tex;
}

function createTimberTexture() {
  const w = 512;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(150502);

  ctx.fillStyle = '#634426';
  ctx.fillRect(0, 0, w, h);

  for (let y = 0; y < h; y += 2) {
    const wave = Math.sin(y * 0.13) * 10;
    const shade = Math.floor((rand() - 0.5) * 26 + wave);
    ctx.fillStyle = `rgb(${Math.max(36, 98 + shade)},${Math.max(24, 68 + Math.floor(shade * 0.8))},${Math.max(15, 40 + Math.floor(shade * 0.5))})`;
    ctx.fillRect(0, y, w, 2);
  }

  ctx.fillStyle = 'rgba(22, 14, 7, 0.48)';
  for (let p = 1; p < 4; p++) {
    ctx.fillRect(0, p * (h / 4) - 1, w, 2.5);
  }
  for (let i = 0; i < 16; i++) {
    const x = 18 + rand() * (w - 36);
    const y = 16 + Math.floor(rand() * 4) * (h / 4) + (rand() - 0.5) * 18;
    ctx.fillStyle = 'rgba(28, 18, 10, 0.62)';
    ctx.beginPath();
    ctx.ellipse(x, y, 6 + rand() * 8, 2.5 + rand() * 2.5, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function createQuarryStoneTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(150503);

  ctx.fillStyle = '#736a5c';
  ctx.fillRect(0, 0, size, size);

  const rows = 8;
  const rowH = size / rows;
  for (let r = 0; r < rows; r++) {
    const y = r * rowH;
    let x = (r % 2) * -28;
    while (x < size) {
      const bw = 42 + Math.floor(rand() * 34);
      const tone = 104 + Math.floor((rand() - 0.5) * 32);
      ctx.fillStyle = `rgb(${tone + 9},${tone + 4},${tone - 5})`;
      ctx.fillRect(x + 1.5, y + 1.5, bw - 3, rowH - 3);
      ctx.strokeStyle = 'rgba(34, 28, 22, 0.58)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, bw - 2, rowH - 2);
      x += bw;
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 2);
  return tex;
}

function createRockTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(150511);

  ctx.fillStyle = '#8d8272';
  ctx.fillRect(0, 0, size, size);

  // Yatay pietra serena tortul tabakaları
  for (let y = 0; y < size; y += 3) {
    const band = Math.sin(y * 0.14) * 14 + (rand() - 0.5) * 18;
    const c = Math.max(68, Math.min(170, Math.floor(132 + band)));
    ctx.fillStyle = `rgba(${c + 6},${c + 2},${c - 6},0.45)`;
    ctx.fillRect(0, y, size, 3);
  }
  for (let i = 0; i < 900; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const w = 2 + rand() * 10;
    const h = 1 + rand() * 4;
    ctx.fillStyle = rand() < 0.5 ? 'rgba(48,42,35,0.2)' : 'rgba(176,166,148,0.18)';
    ctx.fillRect(x, y, w, h);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  return tex;
}

function createMistTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 4, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(248, 239, 222, 0.34)');
  grad.addColorStop(0.45, 'rgba(236, 225, 204, 0.14)');
  grad.addColorStop(1.0, 'rgba(236, 225, 204, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeSpriteLabel(text, bgColor, textColor, borderColor) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 72;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = bgColor;
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(6, 6, 244, 60, 14);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = textColor;
  ctx.font = '700 28px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 128, 37);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: true });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(16, 4.5, 1);
  return sprite;
}

// ---------------------------------------------------------------------------
// Prosedürel Gökyüzü Kubbesi (Toskana Altın Sabahı <-> AERTAS Blueprint)
// ---------------------------------------------------------------------------

export function createSkyDome() {
  const uniforms = {
    uTopColor: { value: new THREE.Color(0x3a6a9e) },
    uMidColor: { value: new THREE.Color(0xa6c4d8) },
    uHorizonColor: { value: new THREE.Color(0xe8d5b3) },
    uGroundColor: { value: new THREE.Color(0x746b54) },
    uSunDir: { value: new THREE.Vector3(0.42, 0.56, -0.71).normalize() },
    uSunColor: { value: new THREE.Color(0xfff0c4) },
    uSunStrength: { value: 1.0 },
  };

  const mat = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    vertexShader: `
      varying vec3 vWorldDir;
      void main() {
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uTopColor;
      uniform vec3 uMidColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uGroundColor;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uSunStrength;
      varying vec3 vWorldDir;

      void main() {
        vec3 dir = normalize(vWorldDir);
        float h = dir.y;
        vec3 col;
        if (h >= 0.0) {
          float t1 = smoothstep(0.0, 0.24, h);
          float t2 = smoothstep(0.20, 0.78, h);
          col = mix(uHorizonColor, uMidColor, t1);
          col = mix(col, uTopColor, t2);
        } else {
          col = mix(uHorizonColor, uGroundColor, smoothstep(0.0, -0.35, h));
        }

        float sunDot = max(dot(dir, normalize(uSunDir)), 0.0);
        float sunGlow = pow(sunDot, 10.0) * 0.25 + pow(sunDot, 160.0) * 0.80;
        col += uSunColor * sunGlow * uSunStrength;

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });

  const mesh = new THREE.Mesh(new THREE.SphereGeometry(7200, 32, 20), mat);
  mesh.name = 'SkyDome';
  mesh.renderOrder = -10;
  return { mesh, uniforms, mat };
}

// ---------------------------------------------------------------------------
// Odak Bölgeli Yüksek Çözünürlüklü Monte Ceceri Arazi Geometrisi
// ---------------------------------------------------------------------------

function buildFocalTerrainGeometry(env) {
  const xs = [];
  for (let i = -30; i <= 30; i++) {
    const u = i / 30;
    const sign = Math.sign(u);
    const a = Math.abs(u);
    const x = sign * (a * 66.0 + Math.pow(a, 2.75) * 920.0);
    xs.push(x);
  }

  const maxXPhys = Math.max(2900, env.launch_height_rel_m * 13.5);
  const xPhysList = [];
  for (let xp = -110; xp < -12; xp += 7) xPhysList.push(xp);
  for (let xp = -12; xp <= 64; xp += 1.5) xPhysList.push(xp);
  for (let xp = 68; xp <= 220; xp += 5) xPhysList.push(xp);
  for (let xp = 236; xp <= 700; xp += 16) xPhysList.push(xp);
  for (let xp = 745; xp <= maxXPhys; xp += 48) xPhysList.push(xp);
  if (xPhysList[xPhysList.length - 1] < maxXPhys) xPhysList.push(maxXPhys);

  const nx = xs.length;
  const nz = xPhysList.length;
  const vertCount = nx * nz;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const colors = new Float32Array(vertCount * 3);

  const isSussex = env.id === 'high_and_over_60m';
  // Krem-parşömen 1505 kanatla yüksek kontrast veren doygun, doğal Toskana yeryüzü renkleri
  const cQuarryStone = new THREE.Color().setHex(isSussex ? 0x9b9989 : 0x7d705c, THREE.SRGBColorSpace);
  const cOchreEarth = new THREE.Color().setHex(isSussex ? 0x6f7c4f : 0x876a46, THREE.SRGBColorSpace);
  const cOliveSlope = new THREE.Color().setHex(isSussex ? 0x456332 : 0x525e34, THREE.SRGBColorSpace);
  const cValleyGreen = new THREE.Color().setHex(isSussex ? 0x334d26 : 0x344626, THREE.SRGBColorSpace);
  const cScreeDark = new THREE.Color().setHex(0x635747, THREE.SRGBColorSpace);
  const tmpCol = new THREE.Color();

  const dh = Math.max(env.launch_height_rel_m, 1);

  for (let iz = 0; iz < nz; iz++) {
    const xPhys = xPhysList[iz];
    const wz = -xPhys;
    for (let ix = 0; ix < nx; ix++) {
      const wx = xs[ix];
      const idx = iz * nx + ix;
      const h = getTerrainHeightAtWorld(wx, wz, env);

      positions[idx * 3] = wx;
      positions[idx * 3 + 1] = h;
      positions[idx * 3 + 2] = wz;

      uvs[idx * 2] = wx * 0.015;
      uvs[idx * 2 + 1] = wz * 0.015;

      const hNorm = Math.max(0, Math.min(1.15, h / dh));
      const hNext = getTerrainHeightAtWorld(wx, wz - 2.0, env);
      const slopeSteepness = Math.min(1.0, Math.abs(h - hNext) / 1.4);

      if (hNorm > 0.64) {
        tmpCol.copy(cOliveSlope).lerp(cOchreEarth, Math.min(1, (hNorm - 0.64) / 0.36));
      } else {
        tmpCol.copy(cValleyGreen).lerp(cOliveSlope, hNorm / 0.64);
      }

      // Dik kayalık yüzlerde sıcak koyu pietra serena taş rengi
      const rockMix = smoothstep(0.28, 0.80, slopeSteepness) * 0.65;
      tmpCol.lerp(cQuarryStone, rockMix);

      // Taş ocağı kırmataş ve patika yamaları (organik çok-frekanslı lekeler)
      const patch = 0.5 + 0.5 * fbm2D(wx * 3.4, xPhys * 3.4);
      const quarryNear =
        (1.0 - smoothstep(14.0, 92.0, Math.abs(wx))) *
        smoothstep(-35.0, -4.0, xPhys) *
        (1.0 - smoothstep(32.0, 105.0, xPhys));
      tmpCol.lerp(cScreeDark, quarryNear * (0.22 + patch * 0.32));

      // Yamaçta doğal zeytin/çimen yamaları (monoton kum görünümünü kırar)
      const grassPatch = smoothstep(0.55, 0.85, 0.5 + 0.5 * fbm2D(wx * 2.1 + 31, xPhys * 2.1 - 17));
      tmpCol.lerp(cOliveSlope, grassPatch * 0.32);

      colors[idx * 3] = tmpCol.r;
      colors[idx * 3 + 1] = tmpCol.g;
      colors[idx * 3 + 2] = tmpCol.b;
    }
  }

  const indices = [];
  for (let iz = 0; iz < nz - 1; iz++) {
    for (let ix = 0; ix < nx - 1; ix++) {
      const a = iz * nx + ix;
      const b = a + 1;
      const c = (iz + 1) * nx + ix;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return { geom, maxXPhys };
}

// ---------------------------------------------------------------------------
// Kaba Ahşap Fırlatma İskelesi & Taş Ocağı İstinat Duvarı
// ---------------------------------------------------------------------------

function buildLaunchTrestle(env, timberTex, stoneTex) {
  const group = new THREE.Group();
  group.name = 'MonteCeceriLaunchTrestle';
  const h0 = env.launch_height_rel_m;

  const deckTopY = h0 + 2.46;
  const plankThick = 0.14;
  const deckCenterY = deckTopY - plankThick * 0.5;

  const timberDarkMat = new THREE.MeshStandardMaterial({
    map: timberTex,
    color: 0x7c5a37,
    roughness: 0.90,
    metalness: 0.02,
    envMapIntensity: 0.16,
  });
  const timberBeamMat = new THREE.MeshStandardMaterial({
    map: timberTex,
    color: 0x5c4024,
    roughness: 0.93,
    metalness: 0.03,
    envMapIntensity: 0.14,
  });
  const ironMat = new THREE.MeshStandardMaterial({
    color: 0x2c2a29,
    roughness: 0.52,
    metalness: 0.78,
    envMapIntensity: 0.55,
  });
  const ropeMat = new THREE.MeshStandardMaterial({
    color: 0xb09462,
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.12,
  });
  const stoneWallMat = new THREE.MeshStandardMaterial({
    map: stoneTex,
    color: 0x9b8e7a,
    roughness: 0.95,
    metalness: 0.02,
    envMapIntensity: 0.14,
  });

  // 1. Arka taş ocağı kesme taş istinat platformu (üst kot h0 + 1.72 -> kütük kirişler tam üstüne oturur)
  const stoneBase = new THREE.Mesh(new THREE.BoxGeometry(8.6, 5.2, 10.6), stoneWallMat);
  stoneBase.position.set(0, h0 - 0.88, 8.8);
  stoneBase.receiveShadow = true;
  stoneBase.castShadow = true;
  group.add(stoneBase);

  // Kademeli taş ocağı yan destek payandaları (doğal alçak payanda, baca gibi sırıtmaz)
  for (const sx of [-4.7, 4.7]) {
    const buttress = new THREE.Mesh(new THREE.BoxGeometry(1.3, 3.0, 3.2), stoneWallMat);
    buttress.position.set(sx, h0 + 0.15, 7.6);
    buttress.castShadow = true;
    buttress.receiveShadow = true;
    group.add(buttress);
  }

  // 2. Uzunlamasına ana taşıyıcı kütük kirişler
  const stringerXs = [-2.1, -0.75, 0.75, 2.1];
  const deckLen = 13.2;
  const deckMidZ = 5.9;
  for (const sx of stringerXs) {
    const stringer = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.34, deckLen),
      timberBeamMat
    );
    stringer.position.set(sx, deckCenterY - 0.24, deckMidZ);
    stringer.castShadow = true;
    stringer.receiveShadow = true;
    group.add(stringer);
  }

  // 3. Kaba yontulmuş tek tek döşenmiş ahşap kalaslar (InstancedMesh -> 1 draw call)
  const plankCount = 28;
  const plankGeo = new THREE.BoxGeometry(4.95, plankThick, 0.42);
  const planks = new THREE.InstancedMesh(plankGeo, timberDarkMat, plankCount);
  planks.castShadow = true;
  planks.receiveShadow = true;
  const dummy = new THREE.Object3D();
  const rand = mulberry32(150504);
  for (let i = 0; i < plankCount; i++) {
    const pz = -0.5 + i * (deckLen / plankCount);
    const jitterX = (rand() - 0.5) * 0.14;
    const jitterY = (rand() - 0.5) * 0.018;
    const jitterRotY = (rand() - 0.5) * 0.016;
    dummy.position.set(jitterX, deckCenterY + jitterY, pz);
    dummy.rotation.set(0, jitterRotY, 0);
    dummy.scale.set(0.96 + rand() * 0.08, 1.0, 0.92 + rand() * 0.14);
    dummy.updateMatrix();
    planks.setMatrixAt(i, dummy.matrix);
  }
  planks.instanceMatrix.needsUpdate = true;
  group.add(planks);

  // 4. Ön uç kılavuz kızak rayları
  for (const sx of [-1.85, 1.85]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.09, 6.2), timberBeamMat);
    rail.position.set(sx, deckTopY + 0.04, 2.5);
    rail.castShadow = true;
    rail.receiveShadow = true;
    group.add(rail);
  }

  // 5. Taş ocağı yamacına sağlam oturan çok katlı kütük dikmeler ve çapraz rüzgâr destekleri
  const bentZs = [-0.2, 2.8, 6.4, 10.6];
  const bentXs = [-2.25, 2.25];
  for (const bz of bentZs) {
    const capBeam = new THREE.Mesh(new THREE.BoxGeometry(5.3, 0.3, 0.3), timberBeamMat);
    capBeam.position.set(0, deckCenterY - 0.54, bz);
    capBeam.castShadow = true;
    group.add(capBeam);

    for (const bx of bentXs) {
      const bracket = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.42, 0.36), ironMat);
      bracket.position.set(bx, deckCenterY - 0.52, bz);
      group.add(bracket);

      const groundY = getTerrainHeightAtWorld(bx, bz, env);
      const topY = deckCenterY - 0.45;
      const botY = Math.min(groundY - 2.6, topY - 2.4);
      const postH = topY - botY;
      const post = new THREE.Mesh(
        new THREE.CylinderGeometry(0.16, 0.21, postH, 8),
        timberBeamMat
      );
      post.position.set(bx, (topY + botY) * 0.5, bz);
      post.castShadow = true;
      post.receiveShadow = true;
      group.add(post);
    }

    if (bz <= 6.5) {
      const gMid = getTerrainHeightAtWorld(0, bz, env);
      const topY = deckCenterY - 0.65;
      const braceBotY = Math.max(gMid - 0.3, topY - 3.6);
      const braceH = topY - braceBotY;
      if (braceH > 1.2) {
        const spanX = 4.4;
        const diagLen = Math.hypot(spanX, braceH);
        const angle = Math.atan2(spanX, braceH);
        for (const sgn of [-1, 1]) {
          const brace = new THREE.Mesh(
            new THREE.BoxGeometry(0.15, diagLen, 0.15),
            timberBeamMat
          );
          brace.position.set(0, (topY + braceBotY) * 0.5, bz);
          brace.rotation.z = sgn * angle;
          brace.castShadow = true;
          group.add(brace);
        }
      }
    }
  }

  for (const bx of bentXs) {
    const strut = new THREE.Mesh(new THREE.BoxGeometry(0.2, 3.6, 0.2), timberBeamMat);
    strut.position.set(bx, deckCenterY - 1.55, 1.15);
    strut.rotation.x = -0.62;
    strut.castShadow = true;
    group.add(strut);
  }

  // 6. Arka güvenlik halat direkleri (z >= 5.4 m -> tüm 5 model kanat/kuyruk açıklığından uzakta)
  for (const side of [-1, 1]) {
    const px = side * 2.45;
    for (const pz of [5.4, 8.6, 11.8]) {
      const railPost = new THREE.Mesh(
        new THREE.CylinderGeometry(0.08, 0.1, 1.35, 7),
        timberBeamMat
      );
      railPost.position.set(px, deckTopY + 0.62, pz);
      railPost.castShadow = true;
      group.add(railPost);
    }
    for (const ry of [deckTopY + 1.12, deckTopY + 0.62]) {
      const rope = new THREE.Mesh(
        new THREE.CylinderGeometry(0.032, 0.032, 6.45, 6),
        ropeMat
      );
      rope.rotation.x = Math.PI / 2;
      rope.position.set(px, ry, 8.6);
      group.add(rope);
    }
  }

  // 7. Taş ocağı atölye blokları & Floransa rüzgâr flaması (sol arka payanda üstünde)
  const crate = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.95, 1.1), timberDarkMat);
  const crateY = getTerrainHeightAtWorld(-6.8, 7.8, env);
  crate.position.set(-6.8, crateY + 0.45, 7.8);
  crate.rotation.y = 0.28;
  crate.castShadow = true;
  crate.receiveShadow = true;
  group.add(crate);

  const quarryBlock1 = new THREE.Mesh(new THREE.BoxGeometry(2.0, 1.1, 1.35), stoneWallMat);
  const qb1Y = getTerrainHeightAtWorld(-8.2, 5.2, env);
  quarryBlock1.position.set(-8.2, qb1Y + 0.45, 5.2);
  quarryBlock1.rotation.y = -0.22;
  quarryBlock1.castShadow = true;
  quarryBlock1.receiveShadow = true;
  group.add(quarryBlock1);

  const flagPole = new THREE.Mesh(
    new THREE.CylinderGeometry(0.05, 0.075, 4.6, 7),
    timberBeamMat
  );
  flagPole.position.set(-4.7, h0 + 3.85, 7.6);
  flagPole.castShadow = true;
  group.add(flagPole);

  // Kırlangıç kuyruklu Rönesans rüzgâr flaması
  const bannerShape = new THREE.Shape();
  bannerShape.moveTo(0, -0.30);
  bannerShape.lineTo(2.15, -0.18);
  bannerShape.lineTo(1.78, 0.0);
  bannerShape.lineTo(2.15, 0.18);
  bannerShape.lineTo(0, 0.30);
  bannerShape.closePath();
  const bannerGeo = new THREE.ShapeGeometry(bannerShape);
  const bannerMat = new THREE.MeshStandardMaterial({
    color: 0x9b2f24,
    roughness: 0.88,
    side: THREE.DoubleSide,
    envMapIntensity: 0.14,
  });
  const banner = new THREE.Mesh(bannerGeo, bannerMat);
  banner.position.set(-4.7, h0 + 5.75, 7.6);
  banner.rotation.y = -Math.PI / 2;
  banner.name = 'WindBanner';
  group.add(banner);

  return { group, banner, timberDarkMat, timberBeamMat, stoneWallMat };
}

// ---------------------------------------------------------------------------
// Toskana Servi Ağaçları, Su-Geçirmez Kayalıklar, Çalılar & Uzak Villalar
// ---------------------------------------------------------------------------

function createCypressCanopyGeometry() {
  // Gerçekçi organik katmanlı Toskana servisi (deterministik 3B koordinat kıvrımlı, 0 yırtık!)
  const pts = [
    new THREE.Vector2(0.01, 0.0),
    new THREE.Vector2(0.76, 0.09),
    new THREE.Vector2(1.06, 0.22),
    new THREE.Vector2(0.92, 0.34),
    new THREE.Vector2(1.02, 0.48),
    new THREE.Vector2(0.82, 0.62),
    new THREE.Vector2(0.68, 0.74),
    new THREE.Vector2(0.42, 0.86),
    new THREE.Vector2(0.18, 0.95),
    new THREE.Vector2(0.0, 1.0),
  ];
  const geom = new THREE.LatheGeometry(pts, 10);
  const pos = geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    if (vy > 0.04 && vy < 0.98) {
      const ang = Math.atan2(vz, vx);
      // Koordinata bağlı pürüzsüz dalga -> dikişlerde %100 su-geçirmez
      const ruffle = 1.0 + 0.12 * Math.sin(ang * 3.0 + vy * 14.0) + 0.07 * Math.cos(ang * 5.0 - vy * 22.0);
      pos.setX(i, vx * ruffle);
      pos.setZ(i, vz * ruffle);
    }
  }
  geom.computeVertexNormals();
  return geom;
}

function createRockGeometry() {
  // Su-geçirmez (paylaşımlı indeksli) organik pietra serena kireçtaşı kayası — 0 yırtık üçgen!
  const geom = new THREE.SphereGeometry(1.0, 10, 7);
  const pos = geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    // Saf (vx, vy, vz) fonksiyonu -> aynı konumdaki dikiş noktaları birebir aynı hareket eder!
    const n1 = Math.sin(vx * 2.9 + vy * 1.7) * Math.cos(vz * 2.6 - vx * 1.4);
    const n2 = Math.cos(vy * 4.3 + vz * 3.1) * 0.5;
    const strata = Math.sin(vy * 7.5) * 0.08;
    const r = 0.86 + n1 * 0.18 + n2 * 0.09 + strata;
    // Altını hafif düzleştirip kireçtaşı bloğu karakteri ver
    const flatY = vy < -0.3 ? vy * 0.58 - 0.12 : vy * 0.68;
    pos.setXYZ(i, vx * r * 1.28, flatY * r, vz * r * 1.12);
  }
  geom.computeVertexNormals();
  return geom;
}

function createBushGeometry() {
  const geom = new THREE.SphereGeometry(1.0, 9, 6);
  const pos = geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const lump = 0.88 + 0.16 * Math.sin(vx * 3.7 + vz * 2.9) * Math.cos(vy * 3.5);
    pos.setXYZ(i, vx * lump * 1.25, vy * lump * 0.66, vz * lump * 1.18);
  }
  geom.computeVertexNormals();
  return geom;
}

function buildTuscanProps(env, maxXPhys, rockTex) {
  const group = new THREE.Group();
  group.name = 'TuscanEnvironmentProps';
  const rand = mulberry32(150507);
  const dummy = new THREE.Object3D();
  const color = new THREE.Color();

  // 1. Servi Ağaçları (Koyu zümrüt-çam Toskana servisi — parlama/beyazlama yok!)
  const cypressSpots = [];
  const heroCypresses = [
    [-19, 10, 13.0], [-25, 2, 14.5], [-29, -9, 12.2], [-22, -24, 13.6],
    [-33, -44, 13.5], [-26, -68, 12.4], [-40, -96, 14.4], [-30, -134, 13.2],
    [28, 12, 13.6], [34, -4, 12.4], [32, -26, 14.2], [38, -54, 13.4],
    [35, -82, 12.8], [46, -112, 13.2], [34, -150, 12.2],
  ];
  for (const [wx, wz, h] of heroCypresses) {
    cypressSpots.push({ wx, wz, h });
  }
  for (let i = 0; i < 165; i++) {
    const xPhys = -55 + Math.pow(rand(), 1.55) * Math.min(1850, maxXPhys - 120);
    const side = rand() < 0.5 ? -1 : 1;
    // Sağ kamera şeridinde (xPhys < 85, wx > 0) servileri 28 m dışına al -> net kadraj!
    const minLat = side > 0 && xPhys < 85 ? 29 : xPhys < 90 ? 22 : 26;
    const maxLat = xPhys < 140 ? 155 : 490;
    const wx = side * (minLat + Math.pow(rand(), 1.25) * (maxLat - minLat));
    const h = 8.5 + rand() * 8.5;
    cypressSpots.push({ wx, wz: -xPhys, h });
  }

  const trunkGeo = new THREE.CylinderGeometry(0.15, 0.27, 1.0, 6);
  const canopyGeo = createCypressCanopyGeometry();
  const trunkMat = new THREE.MeshStandardMaterial({
    color: 0x3b2a1c,
    roughness: 0.95,
    envMapIntensity: 0.12,
  });
  const canopyMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.12,
    flatShading: true,
  });

  const trunks = new THREE.InstancedMesh(trunkGeo, trunkMat, cypressSpots.length);
  const canopies = new THREE.InstancedMesh(canopyGeo, canopyMat, cypressSpots.length);
  trunks.castShadow = true;
  canopies.castShadow = true;
  canopies.receiveShadow = true;

  const cypressPalette = [0x1c3118, 0x22381c, 0x284121, 0x1e351a, 0x2f4825];
  cypressSpots.forEach((s, i) => {
    const gy = getTerrainHeightAtWorld(s.wx, s.wz, env);
    const trunkH = s.h * 0.24;
    const canopyH = s.h * 0.88;
    const radiusScale = (s.h / 12.2) * (0.82 + rand() * 0.28);
    const leanX = (rand() - 0.5) * 0.05;
    const leanZ = (rand() - 0.5) * 0.05;

    dummy.position.set(s.wx, gy + trunkH * 0.42 - 0.35, s.wz);
    dummy.rotation.set(leanX, rand() * Math.PI * 2, leanZ);
    dummy.scale.set(radiusScale, trunkH + 0.7, radiusScale);
    dummy.updateMatrix();
    trunks.setMatrixAt(i, dummy.matrix);

    dummy.position.set(s.wx, gy + trunkH * 0.62, s.wz);
    dummy.scale.set(radiusScale * 1.12, canopyH, radiusScale * 1.12);
    dummy.updateMatrix();
    canopies.setMatrixAt(i, dummy.matrix);

    const hex = cypressPalette[Math.floor(rand() * cypressPalette.length)];
    color.setHex(hex, THREE.SRGBColorSpace);
    canopies.setColorAt(i, color);
  });
  trunks.instanceMatrix.needsUpdate = true;
  canopies.instanceMatrix.needsUpdate = true;
  canopies.instanceColor.needsUpdate = true;
  group.add(trunks, canopies);

  // 2. Monte Ceceri Pietra Serena Kayalık Uçurum Blokları (Su-geçirmez + sıcak koyu taş tonu)
  // NOT: Sağ sinema kamera koridoru (wx ∈ [+8, +26], xPhys ∈ [-12, +70]) yüksek ön-plan kayasından arındırılır!
  const rockSpots = [];
  const heroRocks = [
    // Sol kayalık uçurum duvarı (arka planda görkemli taş ocağı yarı!)
    [-12.5, 2.0, 3.6], [-15.0, -7.5, 4.8], [-13.5, -18.0, 4.2], [-17.5, -31.0, 5.4],
    [-14.0, -45.0, 3.9], [-20.5, 9.5, 5.2], [-22.0, -14.0, 5.8], [-19.0, -56.0, 4.6],
    // İskele tabanına gömülü alçak destek kayaları
    [-6.6, 2.4, 1.5], [6.6, 2.8, 1.3],
    // Sağ uzak yamaç kayalıkları (kameranın çok dışında, wx >= +29 m)
    [30.0, 6.0, 4.6], [33.0, -12.0, 5.0], [31.5, -30.0, 4.4], [35.0, -52.0, 5.2],
  ];
  for (const [wx, wz, sc] of heroRocks) {
    rockSpots.push({ wx, wz, sc });
  }
  for (let i = 0; i < 125; i++) {
    const xPhys = -35 + Math.pow(rand(), 1.65) * 440;
    const side = rand() < 0.58 ? -1 : 1; // Sol taş ocağı duvarına ağırlık
    const minLat = side > 0 && xPhys < 78 ? 29.0 : xPhys < 55 ? 11.5 : 16.0;
    const maxLat = xPhys < 85 ? 115 : 270;
    const wx = side * (minLat + Math.pow(rand(), 1.3) * (maxLat - minLat));
    const sc = 1.1 + Math.pow(rand(), 1.55) * 4.8;
    rockSpots.push({ wx, wz: -xPhys, sc });
  }

  const rockGeo = createRockGeometry();
  const rockMat = new THREE.MeshStandardMaterial({
    map: rockTex,
    color: 0xffffff,
    roughness: 0.95,
    metalness: 0.02,
    envMapIntensity: 0.14,
    flatShading: true,
  });
  const rocks = new THREE.InstancedMesh(rockGeo, rockMat, rockSpots.length);
  rocks.castShadow = true;
  rocks.receiveShadow = true;

  // Sıcak koyu pietra serena & aşınmış Toskana kireçtaşı tonları (0 beyazlama!)
  const rockPalette = [0x6d6150, 0x7b6d5a, 0x5f5446, 0x867863, 0x675c4d];
  rockSpots.forEach((r, i) => {
    const gy = getTerrainHeightAtWorld(r.wx, r.wz, env);
    dummy.position.set(r.wx, gy - r.sc * 0.14, r.wz);
    dummy.rotation.set((rand() - 0.5) * 0.35, rand() * Math.PI * 2, (rand() - 0.5) * 0.35);
    dummy.scale.set(
      r.sc * (0.85 + rand() * 0.45),
      r.sc * (0.62 + rand() * 0.38),
      r.sc * (0.85 + rand() * 0.45)
    );
    dummy.updateMatrix();
    rocks.setMatrixAt(i, dummy.matrix);

    const hex = rockPalette[Math.floor(rand() * rockPalette.length)];
    color.setHex(hex, THREE.SRGBColorSpace);
    rocks.setColorAt(i, color);
  });
  rocks.instanceMatrix.needsUpdate = true;
  rocks.instanceColor.needsUpdate = true;
  group.add(rocks);

  // 3. Akdeniz Zeytin & Maki Çalı Kümeleri (Koyu zeytin yeşili, parlama yok)
  const bushCount = 150;
  const bushGeo = createBushGeometry();
  const bushMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.95,
    metalness: 0.0,
    envMapIntensity: 0.12,
    flatShading: true,
  });
  const bushes = new THREE.InstancedMesh(bushGeo, bushMat, bushCount);
  bushes.receiveShadow = true;
  const bushPalette = [0x3b4d28, 0x485b31, 0x334422, 0x526238];
  for (let i = 0; i < bushCount; i++) {
    const xPhys = -30 + Math.pow(rand(), 1.4) * 700;
    const side = rand() < 0.5 ? -1 : 1;
    const minLat = side > 0 && xPhys < 65 ? 20.0 : xPhys < 50 ? 12.0 : 17.0;
    const wx = side * (minLat + rand() * 210);
    const wz = -xPhys;
    const gy = getTerrainHeightAtWorld(wx, wz, env);
    const sc = 0.8 + rand() * 1.7;
    dummy.position.set(wx, gy + sc * 0.18, wz);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    dummy.scale.set(sc * 1.25, sc * 0.65, sc * 1.15);
    dummy.updateMatrix();
    bushes.setMatrixAt(i, dummy.matrix);

    const hex = bushPalette[Math.floor(rand() * bushPalette.length)];
    color.setHex(hex, THREE.SRGBColorSpace);
    bushes.setColorAt(i, color);
  }
  bushes.instanceMatrix.needsUpdate = true;
  bushes.instanceColor.needsUpdate = true;
  group.add(bushes);

  // 4. Uzak Toskana Taş Villaları / Çiftlik Evleri (sadece Parşömen modunda görünür)
  const villaGroup = new THREE.Group();
  const villaSpots = [];
  for (let i = 0; i < 24; i++) {
    const xPhys = 320 + rand() * Math.min(1850, maxXPhys - 380);
    const side = rand() < 0.5 ? -1 : 1;
    const wx = side * (105 + rand() * 450);
    villaSpots.push({
      wx,
      wz: -xPhys,
      w: 11 + rand() * 8,
      h: 7 + rand() * 4.5,
      d: 9 + rand() * 6,
      rot: rand() * Math.PI,
    });
  }
  const villaWallGeo = new THREE.BoxGeometry(1, 1, 1);
  const villaRoofGeo = new THREE.ConeGeometry(0.84, 0.55, 4);
  villaRoofGeo.rotateY(Math.PI / 4);
  const villaWallMat = new THREE.MeshStandardMaterial({
    color: 0xc4b092,
    roughness: 0.94,
    envMapIntensity: 0.14,
  });
  const villaRoofMat = new THREE.MeshStandardMaterial({
    color: 0x8f462d,
    roughness: 0.90,
    envMapIntensity: 0.14,
  });

  const villaWalls = new THREE.InstancedMesh(villaWallGeo, villaWallMat, villaSpots.length);
  const villaRoofs = new THREE.InstancedMesh(villaRoofGeo, villaRoofMat, villaSpots.length);
  villaSpots.forEach((v, i) => {
    const gy = getTerrainHeightAtWorld(v.wx, v.wz, env);
    dummy.position.set(v.wx, gy + v.h * 0.42, v.wz);
    dummy.rotation.set(0, v.rot, 0);
    dummy.scale.set(v.w, v.h, v.d);
    dummy.updateMatrix();
    villaWalls.setMatrixAt(i, dummy.matrix);

    dummy.position.set(v.wx, gy + v.h * 0.92 + v.h * 0.18, v.wz);
    dummy.scale.set(v.w * 1.08, v.h * 0.65, v.d * 1.08);
    dummy.updateMatrix();
    villaRoofs.setMatrixAt(i, dummy.matrix);
  });
  villaWalls.instanceMatrix.needsUpdate = true;
  villaRoofs.instanceMatrix.needsUpdate = true;
  villaGroup.add(villaWalls, villaRoofs);
  group.add(villaGroup);

  // 5. Derin Arno Vadisi Sabah Sisi Katmanları
  const mistGroup = new THREE.Group();
  const mistTex = createMistTexture();
  const mistMat = new THREE.SpriteMaterial({
    map: mistTex,
    transparent: true,
    opacity: 0.36,
    depthWrite: false,
  });
  for (let i = 0; i < 16; i++) {
    const sp = new THREE.Sprite(mistMat);
    const xPhys = 320 + rand() * 1900;
    const wx = (rand() - 0.5) * 1100;
    const gy = getTerrainHeightAtWorld(wx, -xPhys, env);
    sp.position.set(wx, gy + 18 + rand() * 26, -xPhys);
    const sc = 220 + rand() * 240;
    sp.scale.set(sc * 1.8, sc * 0.40, 1);
    mistGroup.add(sp);
  }
  group.add(mistGroup);

  return { group, mistGroup, villaGroup, rocks, canopies, trunks, bushes };
}

// ---------------------------------------------------------------------------
// Ana Çevre Kurucusu (Terrain + Trestle + Props + Markers)
// ---------------------------------------------------------------------------

export function buildMonteCeceriEnvironment(env, theme = 'parchment', maxAnisotropy = 4) {
  const group = new THREE.Group();
  group.name = 'MonteCeceriEnvironment';

  const groundTex = createQuarryGroundTexture();
  const timberTex = createTimberTexture();
  const stoneTex = createQuarryStoneTexture();
  const rockTex = createRockTexture();
  for (const t of [groundTex, timberTex, stoneTex, rockTex]) {
    t.anisotropy = Math.min(8, maxAnisotropy || 4);
  }

  const { geom: terrainGeom, maxXPhys } = buildFocalTerrainGeometry(env);

  const terrainParchmentMat = new THREE.MeshStandardMaterial({
    map: groundTex,
    vertexColors: true,
    roughness: 0.96,
    metalness: 0.0,
    envMapIntensity: 0.14,
  });
  const terrainBlueprintMat = new THREE.MeshStandardMaterial({
    color: 0x110f26,
    roughness: 0.90,
    metalness: 0.06,
    envMapIntensity: 0.18,
  });

  const terrainMesh = new THREE.Mesh(
    terrainGeom,
    theme === 'blueprint' ? terrainBlueprintMat : terrainParchmentMat
  );
  terrainMesh.receiveShadow = true;
  group.add(terrainMesh);

  const terrainWireMat = new THREE.MeshBasicMaterial({
    color: 0x5b5ce6,
    wireframe: true,
    transparent: true,
    opacity: theme === 'blueprint' ? 0.28 : 0.0,
  });
  const wireMesh = new THREE.Mesh(terrainGeom, terrainWireMat);
  wireMesh.position.y = 0.22;
  wireMesh.visible = theme === 'blueprint';
  group.add(wireMesh);

  const trestle = buildLaunchTrestle(env, timberTex, stoneTex);
  group.add(trestle.group);

  const props = buildTuscanProps(env, maxXPhys, rockTex);
  group.add(props.group);

  const markersGroup = new THREE.Group();
  markersGroup.name = 'DistanceMarkers';

  const centerPts = [];
  for (let x = -20; x <= maxXPhys; x += 10) {
    centerPts.push(new THREE.Vector3(0, terrainHeight(x, env) + 0.35, -x));
  }
  const centerLineMat = new THREE.LineBasicMaterial({
    color: theme === 'blueprint' ? 0xb1abe1 : 0x8a3d2a,
    transparent: true,
    opacity: theme === 'blueprint' ? 0.72 : 0.42,
  });
  const centerLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(centerPts),
    centerLineMat
  );
  markersGroup.add(centerLine);

  const milestones = [100, 250, 500, 1000, 2000].filter((d) => d <= maxXPhys - 120);
  for (const dist of milestones) {
    const hy = terrainHeight(dist, env);
    const isLegend = dist === 1000;
    const pole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.25, isLegend ? 16 : 9, 8),
      new THREE.MeshStandardMaterial({
        color: isLegend ? 0xf5c400 : 0x8f88b8,
        emissive: isLegend ? 0x5c4600 : 0x161430,
      })
    );
    pole.position.set(15, hy + (isLegend ? 8 : 4.5), -dist);
    markersGroup.add(pole);

    const label = makeSpriteLabel(
      isLegend ? '1.000 m · ZOROASTRO' : `${dist} m`,
      isLegend ? '#0d0c1a' : 'rgba(13,12,26,0.85)',
      isLegend ? '#f5c400' : '#f6f5ff',
      isLegend ? '#f5c400' : '#5b5ce6'
    );
    label.position.set(15, hy + (isLegend ? 19.5 : 12.0), -dist);
    if (isLegend) label.scale.set(28, 6.2, 1);
    markersGroup.add(label);
  }
  group.add(markersGroup);

  function updateTheme(nextTheme) {
    const isBP = nextTheme === 'blueprint';
    terrainMesh.material = isBP ? terrainBlueprintMat : terrainParchmentMat;
    wireMesh.visible = isBP;
    terrainWireMat.opacity = isBP ? 0.28 : 0.0;
    centerLineMat.color.setHex(isBP ? 0xb1abe1 : 0x8a3d2a);
    centerLineMat.opacity = isBP ? 0.72 : 0.42;
    props.mistGroup.visible = !isBP;
    props.villaGroup.visible = !isBP;
    props.canopies.material.color.setHex(isBP ? 0x2c2e66 : 0xffffff);
    props.rocks.material.color.setHex(isBP ? 0x2a2954 : 0xffffff);
    props.bushes.material.color.setHex(isBP ? 0x242652 : 0xffffff);
  }

  function updateBanner(simTime, headwindMs) {
    if (!trestle.banner) return;
    const windFactor = 0.6 + Math.min(2.5, (headwindMs || 0) * 0.25);
    trestle.banner.rotation.y = -Math.PI / 2 + Math.sin(simTime * 5.2 * windFactor) * 0.14;
  }

  function dispose() {
    group.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats) {
          if (m.map) m.map.dispose();
          m.dispose();
        }
      }
    });
  }

  updateTheme(theme);

  return {
    group,
    markersGroup,
    updateTheme,
    updateBanner,
    setMarkersVisible(v) {
      markersGroup.visible = !!v;
    },
    dispose,
  };
}
