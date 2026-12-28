/**
 * Il Grande Uccello (1505) — 5-Alt Düğüm Parçalanma & Savrulma Fiziği Motoru
 *
 * Kanonik 5 alt düğüm (assets/3d/build-log.md §1):
 *   sol_kanat · sag_kanat · govde · kuyruk · manken
 *
 * Tasarım İlkeleri (ADR-004, ADR-019, ADR-020):
 * - js/physics-core.js bilimsel 3-DOF RK4 çekirdeğini KESİNLİKLE bozmaz;
 *   uçuş yörüngesi ve telemetri 0.0000% sapmayla korunur.
 * - Yapısal kanat kırılması (ör. 1505 t = 1.67 s) ve çarpışma anında alt düğümler
 *   kendi ağırlık merkezleri (CoM) etrafında bağımsız katı cisimlere dönüşür:
 *   yerçekimi, aerodinamik sürüklenme, açısal momentum, zemin sekmesi ve Coulomb sürtünmesi.
 * - Her alt düğümün gerçek üçgen tepe noktalarından çıkarılan 26-yönlü destek zarfı
 *   getTerrainHeightAtWorld() ile 240 Hz alt adımlarda çarpıştırılır ve sert taban
 *   kilidiyle SIFIR toprağa gömülme (minClearance >= 0.015 m) garanti edilir.
 */

import * as THREE from 'three';
import { G } from './physics-core.js';
import { getTerrainHeightAtWorld, getTerrainNormalAtWorld } from './environment-terrain.js';

export const CANONICAL_SUBNODES = ['sol_kanat', 'sag_kanat', 'govde', 'kuyruk', 'manken'];

// 26 yönlü uzay destek yönleri (6 ana eksen + 12 kenar + 8 köşe)
const SUPPORT_DIRS = (() => {
  const dirs = [];
  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        if (x === 0 && y === 0 && z === 0) continue;
        dirs.push(new THREE.Vector3(x, y, z).normalize());
      }
    }
  }
  return dirs;
})();

const _v0 = new THREE.Vector3();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _q0 = new THREE.Quaternion();
const _m0 = new THREE.Matrix4();

/**
 * Yüklü .glb kök düğümündeki 5 kanonik alt düğümü tarar, her birinin gerçek
 * mesh geometrisinden ağırlık merkezi (localCom), boyut ve ekstrem temas noktalarını çıkarır.
 */
export function extractSubnodeMetadata(glbRoot) {
  glbRoot.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(glbRoot.matrixWorld).invert();
  const subnodes = {};
  const overallBox = new THREE.Box3();

  for (const name of CANONICAL_SUBNODES) {
    const node = glbRoot.getObjectByName(name);
    if (!node) continue;

    const box = new THREE.Box3();
    const bestDots = new Float64Array(SUPPORT_DIRS.length).fill(-Infinity);
    const bestPts = SUPPORT_DIRS.map(() => new THREE.Vector3());
    let vertexCount = 0;

    node.traverse((child) => {
      if (!child.isMesh || !child.geometry || !child.geometry.attributes.position) return;
      const posAttr = child.geometry.attributes.position;
      _m0.multiplyMatrices(invRoot, child.matrixWorld);
      const stride = Math.max(1, Math.floor(posAttr.count / 1200));

      for (let i = 0; i < posAttr.count; i += stride) {
        _v0.fromBufferAttribute(posAttr, i).applyMatrix4(_m0);
        box.expandByPoint(_v0);
        vertexCount += 1;

        for (let d = 0; d < SUPPORT_DIRS.length; d++) {
          const dot = _v0.dot(SUPPORT_DIRS[d]);
          if (dot > bestDots[d]) {
            bestDots[d] = dot;
            bestPts[d].copy(_v0);
          }
        }
      }
    });

    if (vertexCount === 0 || box.isEmpty()) continue;

    overallBox.union(box);
    const localCom = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(localCom);
    box.getSize(size);

    // Tekil CoM-göreceli temas noktalarını topla (yakın noktaları ayıkla)
    const supportLocal = [];
    for (let d = 0; d < bestPts.length; d++) {
      if (!Number.isFinite(bestDots[d])) continue;
      const rel = bestPts[d].clone().sub(localCom);
      let dup = false;
      for (let k = 0; k < supportLocal.length; k++) {
        if (supportLocal[k].distanceToSquared(rel) < 0.0025) {
          dup = true;
          break;
        }
      }
      if (!dup) supportLocal.push(rel);
    }

    // Ek güvenlik: bounding box'ın en alt 4 köşesini de hafif içe çekerek ekle
    const minRel = box.min.clone().sub(localCom);
    const maxRel = box.max.clone().sub(localCom);
    const floorCorners = [
      new THREE.Vector3(minRel.x * 0.85, minRel.y, minRel.z * 0.85),
      new THREE.Vector3(maxRel.x * 0.85, minRel.y, minRel.z * 0.85),
      new THREE.Vector3(minRel.x * 0.85, minRel.y, maxRel.z * 0.85),
      new THREE.Vector3(maxRel.x * 0.85, minRel.y, maxRel.z * 0.85),
    ];
    for (const fc of floorCorners) supportLocal.push(fc);

    subnodes[name] = {
      name,
      localCom,
      size,
      boxMin: box.min.clone(),
      boxMax: box.max.clone(),
      supportLocal,
    };
  }

  return {
    subnodes,
    overallMinY: overallBox.isEmpty() ? -1.45 : overallBox.min.y,
    overallMaxY: overallBox.isEmpty() ? 1.1 : overallBox.max.y,
    overallMin: overallBox.min.clone(),
    overallMax: overallBox.max.clone(),
  };
}

/**
 * Her alt düğümü kendi CoM pivot grubuna sarar (dönüşler tam ağırlık merkezinden olsun).
 */
export function wrapModelSubnodes(glbRoot, meta) {
  const pivots = {};
  for (const [name, info] of Object.entries(meta.subnodes)) {
    const node = glbRoot.getObjectByName(name);
    if (!node || !node.parent) continue;

    // Zaten sarılıysa atla
    if (node.parent.userData && node.parent.userData.isDebrisPivot) {
      pivots[name] = { pivot: node.parent, node, info };
      continue;
    }

    const pivot = new THREE.Group();
    pivot.name = `Pivot_${name}`;
    pivot.userData.isDebrisPivot = true;
    pivot.userData.subnodeName = name;
    pivot.position.copy(info.localCom);

    node.parent.add(pivot);
    pivot.add(node);
    node.position.copy(info.localCom).negate();

    pivots[name] = { pivot, node, info };
  }
  return pivots;
}

// Parça tipine göre fiziksel malzeme & aerodinamik parametreleri
function getPiecePhysicsProfile(name, ac) {
  const totalM = (ac?.empty_mass_kg ?? 68) + (ac?.pilot_mass_kg ?? 68);
  const emptyM = ac?.empty_mass_kg ?? 68;
  const pilotM = ac?.pilot_mass_kg ?? 68;

  switch (name) {
    case 'sol_kanat':
    case 'sag_kanat':
      return {
        mass: Math.max(8, emptyM * 0.34),
        restitution: 0.19,
        friction: 0.86,
        linearDrag: 0.36,   // Geniş bez/karbon kanat havada yüksek sürüklenme & süzülme!
        angularDrag: 0.48,
        flutterLift: 2.3,   // Kopan kanadın havada hafif süzülme/yalpalama etkisi
      };
    case 'kuyruk':
      return {
        mass: Math.max(3, emptyM * 0.12),
        restitution: 0.24,
        friction: 0.80,
        linearDrag: 0.42,
        angularDrag: 0.52,
        flutterLift: 1.5,
      };
    case 'manken':
      return {
        mass: Math.max(55, pilotM),
        restitution: 0.17,
        friction: 0.94,     // Kırmataşlı taş ocağı yamacında 2-4 dramatik sekme sonrası yakın kadrajda durur
        linearDrag: 0.10,
        angularDrag: 0.42,
        flutterLift: 0.0,
      };
    case 'govde':
    default:
      return {
        mass: Math.max(12, totalM * 0.24),
        restitution: 0.16,
        friction: 0.92,
        linearDrag: 0.16,
        angularDrag: 0.42,
        flutterLift: 0.0,
      };
  }
}

// ---------------------------------------------------------------------------
// Ahşap Kıymık & Kireçtaşı Toz Bulutu Parçacık Sistemi (2 InstancedMesh)
// ---------------------------------------------------------------------------

class BreakupParticles {
  constructor(scene) {
    this.scene = scene;
    this.maxSplinters = 120;
    this.maxDust = 90;

    // Kıymıklar / parçalar (zarif ahşap çıta & kamış kırıkları)
    const splinterGeo = new THREE.BoxGeometry(0.32, 0.036, 0.055);
    this.splinterMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.16,
    });
    this.splinterMesh = new THREE.InstancedMesh(splinterGeo, this.splinterMat, this.maxSplinters);
    this.splinterMesh.frustumCulled = false;
    this.splinterMesh.castShadow = true;
    this.scene.add(this.splinterMesh);

    this.splinters = [];
    for (let i = 0; i < this.maxSplinters; i++) {
      this.splinters.push({
        active: false,
        life: 0,
        maxLife: 4.5,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        rot: new THREE.Euler(),
        angVel: new THREE.Vector3(),
        scale: new THREE.Vector3(1, 1, 1),
      });
    }

    // Yumuşak radyal sisli toz bulutları (opak top görünümü yerine hızla dağılan ince kireçtaşı tozu!)
    const dustCanvas = document.createElement('canvas');
    dustCanvas.width = 128;
    dustCanvas.height = 128;
    const dCtx = dustCanvas.getContext('2d');
    const dGrad = dCtx.createRadialGradient(64, 64, 4, 64, 64, 62);
    dGrad.addColorStop(0.0, 'rgba(218, 200, 168, 0.52)');
    dGrad.addColorStop(0.45, 'rgba(198, 178, 146, 0.22)');
    dGrad.addColorStop(1.0, 'rgba(198, 178, 146, 0.0)');
    dCtx.fillStyle = dGrad;
    dCtx.fillRect(0, 0, 128, 128);
    this.dustTex = new THREE.CanvasTexture(dustCanvas);
    this.dustTex.colorSpace = THREE.SRGBColorSpace;

    this.dustGroup = new THREE.Group();
    this.scene.add(this.dustGroup);
    this.dusts = [];
    for (let i = 0; i < this.maxDust; i++) {
      const mat = new THREE.SpriteMaterial({
        map: this.dustTex,
        color: 0xd8c6a6,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(mat);
      sprite.visible = false;
      this.dustGroup.add(sprite);
      this.dusts.push({
        active: false,
        sprite,
        mat,
        life: 0,
        maxLife: 1.5,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        startScale: 0.7,
        endScale: 3.4,
        baseOpacity: 0.48,
      });
    }

    this._dummy = new THREE.Object3D();
    this._color = new THREE.Color();
    this._seed = 150599;
    this.clear();
  }

  _rand() {
    this._seed = (Math.imul(this._seed, 1664525) + 1013904223) >>> 0;
    return this._seed / 4294967296;
  }

  clear() {
    this._dummy.scale.set(0, 0, 0);
    this._dummy.position.set(0, -9999, 0);
    this._dummy.updateMatrix();
    for (let i = 0; i < this.maxSplinters; i++) {
      this.splinters[i].active = false;
      this.splinterMesh.setMatrixAt(i, this._dummy.matrix);
    }
    for (let i = 0; i < this.maxDust; i++) {
      this.dusts[i].active = false;
      this.dusts[i].sprite.visible = false;
      this.dusts[i].mat.opacity = 0;
    }
    this.splinterMesh.instanceMatrix.needsUpdate = true;
  }

  emitSplinters(origin, baseVel, count, paletteHexList) {
    let spawned = 0;
    for (let i = 0; i < this.maxSplinters && spawned < count; i++) {
      const p = this.splinters[i];
      if (p.active) continue;
      p.active = true;
      p.life = 0;
      p.maxLife = 3.2 + this._rand() * 3.0;
      p.pos.copy(origin).add(
        new THREE.Vector3(
          (this._rand() - 0.5) * 0.9,
          (this._rand() - 0.5) * 0.6,
          (this._rand() - 0.5) * 0.9
        )
      );
      p.vel.copy(baseVel).add(
        new THREE.Vector3(
          (this._rand() - 0.5) * 8.5,
          1.8 + this._rand() * 5.8,
          (this._rand() - 0.5) * 8.5
        )
      );
      p.rot.set(this._rand() * 6, this._rand() * 6, this._rand() * 6);
      p.angVel.set(
        (this._rand() - 0.5) * 14,
        (this._rand() - 0.5) * 14,
        (this._rand() - 0.5) * 14
      );
      p.scale.set(
        0.45 + this._rand() * 1.4,
        0.5 + this._rand() * 0.9,
        0.5 + this._rand() * 1.1
      );

      const hex = paletteHexList[Math.floor(this._rand() * paletteHexList.length)];
      this._color.setHex(hex);
      this.splinterMesh.setColorAt(i, this._color);
      spawned += 1;
    }
    if (this.splinterMesh.instanceColor) {
      this.splinterMesh.instanceColor.needsUpdate = true;
    }
  }

  emitDust(origin, count, radiusSpread = 1.4, upSpeed = 2.2, maxScale = 3.2) {
    let spawned = 0;
    for (let i = 0; i < this.maxDust && spawned < count; i++) {
      const d = this.dusts[i];
      if (d.active) continue;
      d.active = true;
      d.life = 0;
      d.maxLife = 1.05 + this._rand() * 0.95;
      d.pos.copy(origin).add(
        new THREE.Vector3(
          (this._rand() - 0.5) * radiusSpread * 2,
          0.25 + this._rand() * 0.55,
          (this._rand() - 0.5) * radiusSpread * 2
        )
      );
      d.vel.set(
        (this._rand() - 0.5) * 3.6,
        upSpeed * (0.5 + this._rand() * 0.8),
        (this._rand() - 0.5) * 3.6
      );
      d.startScale = 0.9 + this._rand() * 0.7;
      d.endScale = maxScale * (0.8 + this._rand() * 0.6);
      d.baseOpacity = 0.36 + this._rand() * 0.16;
      d.sprite.visible = true;
      spawned += 1;
    }
  }

  step(dt, env) {
    let anySplinter = false;
    for (let i = 0; i < this.maxSplinters; i++) {
      const p = this.splinters[i];
      if (!p.active) continue;
      anySplinter = true;
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.active = false;
        this._dummy.scale.set(0, 0, 0);
        this._dummy.position.set(0, -9999, 0);
        this._dummy.updateMatrix();
        this.splinterMesh.setMatrixAt(i, this._dummy.matrix);
        continue;
      }

      p.vel.y -= G * dt;
      p.vel.multiplyScalar(Math.max(0, 1 - 0.35 * dt));
      p.pos.addScaledVector(p.vel, dt);
      p.rot.x += p.angVel.x * dt;
      p.rot.y += p.angVel.y * dt;
      p.rot.z += p.angVel.z * dt;

      if (env) {
        const gy = getTerrainHeightAtWorld(p.pos.x, p.pos.z, env) + 0.05;
        if (p.pos.y < gy) {
          p.pos.y = gy;
          if (p.vel.y < -0.5) {
            p.vel.y *= -0.28;
            p.vel.x *= 0.62;
            p.vel.z *= 0.62;
            p.angVel.multiplyScalar(0.55);
          } else {
            p.vel.set(0, 0, 0);
            p.angVel.set(0, 0, 0);
          }
        }
      }

      const fade = p.life > p.maxLife * 0.78 ? 1 - (p.life - p.maxLife * 0.78) / (p.maxLife * 0.22) : 1;
      this._dummy.position.copy(p.pos);
      this._dummy.rotation.copy(p.rot);
      this._dummy.scale.copy(p.scale).multiplyScalar(Math.max(0.01, fade));
      this._dummy.updateMatrix();
      this.splinterMesh.setMatrixAt(i, this._dummy.matrix);
    }
    if (anySplinter) this.splinterMesh.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < this.maxDust; i++) {
      const d = this.dusts[i];
      if (!d.active) continue;
      d.life += dt;
      if (d.life >= d.maxLife) {
        d.active = false;
        d.sprite.visible = false;
        d.mat.opacity = 0;
        continue;
      }

      const u = d.life / d.maxLife;
      d.vel.multiplyScalar(Math.max(0, 1 - 1.8 * dt));
      d.vel.y += 0.25 * dt;
      d.pos.addScaledVector(d.vel, dt);

      const sc = d.startScale + (d.endScale - d.startScale) * Math.pow(u, 0.55);
      const fadeIn = Math.min(1, u / 0.14);
      const fadeOut = Math.pow(Math.max(0, 1 - u), 1.35);
      d.sprite.position.copy(d.pos);
      d.sprite.scale.set(sc * 1.3, sc * 0.95, 1);
      d.mat.opacity = d.baseOpacity * fadeIn * fadeOut;
    }
  }

  setTheme(theme) {
    const hex = theme === 'blueprint' ? 0x6c6ee8 : 0xd8c6a6;
    for (const d of this.dusts) {
      d.mat.color.setHex(hex);
    }
  }
}

// ---------------------------------------------------------------------------
// 5-Alt Düğüm Katı Cisim Parçalanma Yöneticisi
// ---------------------------------------------------------------------------

export class DebrisPhysicsManager {
  constructor(scene) {
    this.scene = scene;
    this.container = new THREE.Group();
    this.container.name = 'DebrisWorldContainer';
    this.scene.add(this.container);

    this.particles = new BreakupParticles(scene);

    this.activeModelRoot = null;
    this.activePivots = {};
    this.activeMeta = null;
    this.activeScaleX = 1.0;

    this.bodies = new Map(); // subnodeName -> rigid body state
    this.wingSnappedMidAir = false;
    this.snappedWingName = null;
    this.impactBroken = false;
    this.elapsedAfterEvent = 0;
    this.minObservedClearance = Infinity;
  }

  bindModel(glbRoot, meta, pivots, scaleX = 1.0) {
    this.reset();
    this.activeModelRoot = glbRoot;
    this.activeMeta = meta;
    this.activePivots = pivots;
    this.activeScaleX = scaleX;
  }

  setScaleX(scaleX) {
    this.activeScaleX = scaleX;
  }

  setTheme(theme) {
    this.particles.setTheme(theme);
  }

  hasActiveDebris() {
    return this.bodies.size > 0;
  }

  allSettled() {
    if (this.bodies.size === 0) return true;
    for (const b of this.bodies.values()) {
      if (!b.asleep) return false;
    }
    return true;
  }

  /**
   * Tüm alt düğümleri orijinal .glb hiyerarşisine (modelRoot içine) kusursuz geri bağlar.
   */
  reset() {
    if (this.activeModelRoot && this.activePivots) {
      for (const { pivot, node, info } of Object.values(this.activePivots)) {
        if (pivot.parent !== this.activeModelRoot) {
          this.activeModelRoot.add(pivot);
        }
        pivot.position.copy(info.localCom);
        pivot.quaternion.identity();
        pivot.scale.set(1, 1, 1);
        pivot.visible = true;
        node.position.copy(info.localCom).negate();
        node.rotation.set(0, 0, 0);
      }
    }
    this.bodies.clear();
    this.particles.clear();
    this.wingSnappedMidAir = false;
    this.snappedWingName = null;
    this.impactBroken = false;
    this.elapsedAfterEvent = 0;
    this.minObservedClearance = Infinity;
  }

  _paletteForAircraft(ac) {
    if (ac?.material_key === 'carbon_fiber') {
      return [0x22232c, 0x353744, 0xf5c400, 0x5b5ce6];
    }
    if (ac?.is_ornithopter) {
      return [0x4c331d, 0x6f4a28, 0xb85a30, 0x3e3932];
    }
    return [0xc2985c, 0x8f6636, 0xede2c6, 0x6d4b29];
  }

  /**
   * Bir alt düğümü anlık dünya transformuyla sıfır sıçrama olmadan debris sistemine koparır.
   */
  _detachSubnode(name, initVel, initAngVel, ac, env, simTime) {
    if (this.bodies.has(name)) return null;
    const entry = this.activePivots?.[name];
    if (!entry) return null;

    const { pivot, info } = entry;
    pivot.updateWorldMatrix(true, false);

    const worldPos = new THREE.Vector3();
    const worldQuat = new THREE.Quaternion();
    const worldScale = new THREE.Vector3();
    pivot.matrixWorld.decompose(worldPos, worldQuat, worldScale);

    // Dünya konteynerına taşı — tam o milimetrede kesintisiz devam
    this.container.add(pivot);
    pivot.position.copy(worldPos);
    pivot.quaternion.copy(worldQuat);
    pivot.scale.copy(worldScale);

    const profile = getPiecePhysicsProfile(name, ac);
    const sx = info.size.x * Math.abs(worldScale.x);
    const sy = info.size.y * Math.abs(worldScale.y);
    const sz = info.size.z * Math.abs(worldScale.z);

    // Yaklaşık kutu atalet momenti (I_x, I_y, I_z)
    const m = profile.mass;
    const invInertia = new THREE.Vector3(
      1.0 / Math.max(0.25, (m * (sy * sy + sz * sz)) / 12.0),
      1.0 / Math.max(0.25, (m * (sx * sx + sz * sz)) / 12.0),
      1.0 / Math.max(0.25, (m * (sx * sx + sy * sy)) / 12.0)
    );

    // Ölçeklenmiş yerel destek zarfı noktaları (T * R * S sırasına tam uyumlu)
    const scaledSupport = info.supportLocal.map(
      (pt) => new THREE.Vector3(pt.x * worldScale.x, pt.y * worldScale.y, pt.z * worldScale.z)
    );

    const body = {
      name,
      pivot,
      pos: worldPos,
      quat: worldQuat,
      scale: worldScale,
      vel: initVel.clone(),
      angVel: initAngVel.clone(),
      profile,
      invMass: 1.0 / m,
      invInertia,
      supportPts: scaledSupport,
      detachedAtS: simTime,
      bounces: 0,
      asleep: false,
      stillTime: 0,
      minClearance: Infinity,
      lastBounceDustAt: -10,
    };

    // Kopma anında bile toprağa gömülü başlamasını engelle
    if (env) {
      this._enforceGroundClearance(body, env, 0.04);
      body.pivot.position.copy(body.pos);
    }

    this.bodies.set(name, body);
    return body;
  }

  /**
   * Havada yapısal direk kırılması (ör. 1505 t = 1.67 s): sağ kanat kökünden çatlayıp kopar!
   */
  triggerMidAirWingSnap(aircraftGroup, state, ac, env, simTime, wingName = 'sag_kanat') {
    if (this.wingSnappedMidAir || !this.activePivots?.[wingName]) return false;
    this.wingSnappedMidAir = true;
    this.snappedWingName = wingName;

    aircraftGroup.updateMatrixWorld(true);
    const [, , vxPhys, vzPhys, , qPhys] = state;
    // Fizik -> dünya hız eşlemesi: worldX = 0, worldY = vzPhys, worldZ = -vxPhys
    const baseVel = new THREE.Vector3(0, vzPhys, -vxPhys);
    const sideSign = wingName === 'sag_kanat' ? 1 : -1;

    // Aerodinamik kaldırma kuvveti kırılan kanadı yukarı ve dışa fırlatır
    const snapVel = baseVel.clone().add(new THREE.Vector3(sideSign * 3.8, 3.6, 1.9));
    const snapAngVel = new THREE.Vector3(qPhys - 1.5, sideSign * 1.25, sideSign * 3.1);

    const body = this._detachSubnode(wingName, snapVel, snapAngVel, ac, env, simTime);
    if (!body) return false;

    // Kırılma noktasında (kanat kökü) ahşap kıymık + toz patlaması
    const rootWorld = new THREE.Vector3(sideSign * 0.45, 0.25, 0).applyMatrix4(
      aircraftGroup.matrixWorld
    );
    this.particles.emitSplinters(rootWorld, baseVel, 32, this._paletteForAircraft(ac));
    this.particles.emitDust(rootWorld, 8, 0.7, 1.4, 2.2);
    return true;
  }

  /**
   * Yere şiddetli çarpışmada kalan tüm aktif alt düğümleri bağımsız parçalara ayırır.
   */
  triggerGroundImpactBreakup(aircraftGroup, state, ac, env, simTime, impactInfo) {
    if (this.impactBroken) return false;
    this.impactBroken = true;
    this.elapsedAfterEvent = 0;

    aircraftGroup.updateMatrixWorld(true);
    const [xPhys, , vxPhys, vzPhys, , qPhys] = state;
    const incomingVel = new THREE.Vector3(0, vzPhys, -vxPhys);
    const impactWorld = new THREE.Vector3(0, getTerrainHeightAtWorld(0, -xPhys, env), -xPhys);
    const slopeN = getTerrainNormalAtWorld(0, -xPhys, env);

    // Çarpışma şiddetine bağlı ölçek (37–70 km/s arası enerji)
    const speedMs = Math.max(8, impactInfo?.impact_speed_ms ?? incomingVel.length());
    const energy = Math.min(1.65, Math.max(0.65, speedMs / 13.5));

    // Yamaç normali boyunca yansıma + ileri eğim boyunca kontrollü kayma bileşeni
    const vn = Math.min(0, incomingVel.dot(slopeN));
    const tangentVel = incomingVel.clone().addScaledVector(slopeN, -vn);
    const bounceBase = tangentVel
      .clone()
      .multiplyScalar(0.38)
      .addScaledVector(slopeN, Math.max(1.8, -vn * 0.26));

    const scatterConfigs = {
      sol_kanat: {
        dv: new THREE.Vector3(-3.4 * energy, 2.4 * energy, -0.8 * energy),
        dw: new THREE.Vector3(-1.3 * energy, -1.9 * energy, -2.4 * energy),
      },
      sag_kanat: {
        dv: new THREE.Vector3(3.5 * energy, 2.6 * energy, -0.7 * energy),
        dw: new THREE.Vector3(-1.2 * energy, 2.0 * energy, 2.4 * energy),
      },
      govde: {
        dv: new THREE.Vector3(-0.7 * energy, 1.6 * energy, -1.2 * energy),
        dw: new THREE.Vector3(-2.1 * energy, 0.8 * energy, 1.1 * energy),
      },
      kuyruk: {
        dv: new THREE.Vector3(2.0 * energy, 3.1 * energy, 1.5 * energy),
        dw: new THREE.Vector3(2.4 * energy, -2.0 * energy, 1.7 * energy),
      },
      manken: {
        // Kale Muhafızı kırılan iskeletten öne-sağa savrulur, 2-4 sekme sonrası yakın yamaçta durur
        dv: new THREE.Vector3(1.85 * energy, 2.9 * energy, -1.9 * energy),
        dw: new THREE.Vector3(-3.6 * energy, 1.5 * energy, -1.8 * energy),
      },
    };

    for (const name of CANONICAL_SUBNODES) {
      if (this.bodies.has(name) || !this.activePivots?.[name]) continue;
      const cfg = scatterConfigs[name];
      const initVel = bounceBase.clone().add(cfg.dv);
      const initAngVel = new THREE.Vector3(qPhys * 0.40, 0, 0).add(cfg.dw);
      this._detachSubnode(name, initVel, initAngVel, ac, env, simTime);
    }

    // Çarpışma anında kısa ömürlü yumuşak kireçtaşı toz bulutu + ahşap/karbon kıymıkları
    const dustOrigin = impactWorld.clone().add(new THREE.Vector3(0, 0.35, 0));
    this.particles.emitDust(dustOrigin, 18, 2.0, 2.4, 3.8);
    this.particles.emitSplinters(
      dustOrigin.clone().add(new THREE.Vector3(0, 0.45, 0)),
      bounceBase,
      40,
      this._paletteForAircraft(ac)
    );
    return true;
  }

  /**
   * Sert taban kilidi: hiçbir gerçek destek noktasının arazi altına girmesine izin vermez.
   */
  _enforceGroundClearance(body, env, margin = 0.02) {
    let minClear = Infinity;
    for (let i = 0; i < body.supportPts.length; i++) {
      _v0.copy(body.supportPts[i]).applyQuaternion(body.quat).add(body.pos);
      const gy = getTerrainHeightAtWorld(_v0.x, _v0.z, env);
      const clear = _v0.y - gy;
      if (clear < minClear) minClear = clear;
    }
    if (minClear < margin) {
      body.pos.y += margin - minClear;
      minClear = margin;
    }
    body.minClearance = Math.min(body.minClearance, minClear);
    this.minObservedClearance = Math.min(this.minObservedClearance, minClear);
    return minClear;
  }

  /**
   * Sabit yüksek frekanslı (240 Hz) alt adımlarla tüm kopan parçaları ve parçacıkları ilerletir.
   */
  step(dt, env) {
    if (dt <= 0) return;
    this.particles.step(dt, env);
    if (this.bodies.size === 0 || !env) return;

    this.elapsedAfterEvent += dt;
    const subSteps = Math.max(1, Math.min(12, Math.ceil(dt * 240)));
    const subDt = dt / subSteps;

    for (const body of this.bodies.values()) {
      if (body.asleep) continue;

      for (let s = 0; s < subSteps; s++) {
        this._stepSingleBody(body, subDt, env);
        if (body.asleep) break;
      }

      body.pivot.position.copy(body.pos);
      body.pivot.quaternion.copy(body.quat);
    }
  }

  _stepSingleBody(body, dt, env) {
    const prof = body.profile;

    // 1. Yerçekimi + aerodinamik sürüklenme + kopan kanat hafif süzülme/yalpalaması
    body.vel.y -= G * dt;
    if (prof.flutterLift > 0) {
      // Kanat yüzeyi yataya yakınken havayı biraz tutar (gerçekçi kanat düşüşü)
      _v0.set(0, 1, 0).applyQuaternion(body.quat);
      const flatFactor = Math.abs(_v0.y);
      const fallSpeed = Math.max(0, -body.vel.y);
      body.vel.y += Math.min(6.2, flatFactor * prof.flutterLift * fallSpeed * 0.28) * dt;
      // Hafif yanal süzülme salınımı
      body.vel.x += _v0.x * fallSpeed * 0.16 * dt;
      body.vel.z += _v0.z * fallSpeed * 0.16 * dt;
    }

    const linDamp = Math.exp(-prof.linearDrag * dt);
    const angDamp = Math.exp(-prof.angularDrag * dt);
    body.vel.multiplyScalar(linDamp);
    body.angVel.multiplyScalar(angDamp);

    // 2. Konum ve dönüş entegrasyonu
    body.pos.addScaledVector(body.vel, dt);
    const wMag = body.angVel.length();
    if (wMag > 1e-6) {
      _v0.copy(body.angVel).divideScalar(wMag);
      _q0.setFromAxisAngle(_v0, wMag * dt);
      body.quat.premultiply(_q0).normalize();
    }

    // 3. Çok noktalı arazi temas çözümü (26+ gerçek geometri destek noktası)
    let contactCount = 0;
    let maxPen = 0;
    let avgX = 0;
    let avgY = 0;
    let avgZ = 0;
    const margin = 0.025;

    for (let i = 0; i < body.supportPts.length; i++) {
      _v0.copy(body.supportPts[i]).applyQuaternion(body.quat).add(body.pos);
      const gy = getTerrainHeightAtWorld(_v0.x, _v0.z, env);
      const pen = gy + margin - _v0.y;
      if (pen > 0) {
        contactCount += 1;
        avgX += _v0.x;
        avgY += gy;
        avgZ += _v0.z;
        if (pen > maxPen) maxPen = pen;
      }
    }

    if (contactCount > 0) {
      avgX /= contactCount;
      avgY /= contactCount;
      avgZ /= contactCount;

      const normal = getTerrainNormalAtWorld(avgX, avgZ, env);
      // Konumsal düzeltme (toprağa gömülme anında giderilir)
      body.pos.y += maxPen;

      // Temas kolu r = contactPt - pos
      const r = _v1.set(avgX - body.pos.x, avgY - body.pos.y, avgZ - body.pos.z);
      // Temas noktası hızı v_pt = vel + angVel × r
      const vPt = _v2.copy(body.angVel).cross(r).add(body.vel);
      const vn = vPt.dot(normal);

      if (vn < 0) {
        // Etkili kütle paydası: 1/m + ((I^-1 (r × n)) × r) · n
        const rCrossN = new THREE.Vector3().crossVectors(r, normal);
        const invI_rCrossN = rCrossN.clone().multiply(body.invInertia);
        const angDenom = new THREE.Vector3().crossVectors(invI_rCrossN, r).dot(normal);
        const denom = body.invMass + Math.max(0, angDenom);

        // Düşük dikey hızda titreşimsiz oturma için restitution kesimi
        const e = Math.abs(vn) > 1.35 ? prof.restitution : 0.0;
        const jn = (-(1.0 + e) * vn) / Math.max(denom, 1e-5);

        body.vel.addScaledVector(normal, jn * body.invMass);
        const torqueImp = rCrossN.multiplyScalar(jn).multiply(body.invInertia);
        body.angVel.add(torqueImp);

        if (Math.abs(vn) > 2.2) {
          body.bounces += 1;
          if (this.elapsedAfterEvent - body.lastBounceDustAt > 0.28) {
            body.lastBounceDustAt = this.elapsedAfterEvent;
            this.particles.emitDust(
              new THREE.Vector3(avgX, avgY + 0.15, avgZ),
              6,
              0.9,
              1.6,
              2.6
            );
          }
        }

        // Coulomb teğet sürtünme darbesi (yamaçta gerçekçi yuvarlanma & kayma yavaşlaması)
        const vPtAfter = new THREE.Vector3().crossVectors(body.angVel, r).add(body.vel);
        const vTan = vPtAfter.addScaledVector(normal, -vPtAfter.dot(normal));
        const vTanLen = vTan.length();
        if (vTanLen > 1e-4) {
          const tDir = vTan.divideScalar(vTanLen);
          const rCrossT = new THREE.Vector3().crossVectors(r, tDir);
          const invI_rCrossT = rCrossT.clone().multiply(body.invInertia);
          const tAngDenom = new THREE.Vector3().crossVectors(invI_rCrossT, r).dot(tDir);
          const tDenom = body.invMass + Math.max(0, tAngDenom);
          let jt = -vTanLen / Math.max(tDenom, 1e-5);
          const maxJt = prof.friction * jn;
          jt = Math.max(-maxJt, Math.min(maxJt, jt));

          body.vel.addScaledVector(tDir, jt * body.invMass);
          body.angVel.add(rCrossT.multiplyScalar(jt).multiply(body.invInertia));
        }
      }

      // Çoklu yüzey temasında taş ocağı kırmataş sürtünmesi ve doğal yamaç yatışı
      const groundAngDrag = contactCount >= 3 ? 4.8 : 2.6;
      const groundLinDrag = contactCount >= 2 ? 2.4 : 1.5;
      body.angVel.multiplyScalar(Math.exp(-groundAngDrag * dt));
      body.vel.multiplyScalar(Math.exp(-groundLinDrag * dt));

      // Durma / uyku kontrolü
      if (body.vel.length() < 0.28 && body.angVel.length() < 0.30) {
        body.stillTime += dt;
        if (body.stillTime > 0.42) {
          body.vel.set(0, 0, 0);
          body.angVel.set(0, 0, 0);
          body.asleep = true;
        }
      } else {
        body.stillTime = 0;
      }
    }

    // 4. Nihai sert taban kilidi: tek bir tepe noktası bile asla arazi altına düşemez
    this._enforceGroundClearance(body, env, 0.018);
  }

  /**
   * Aktif debris parçalarının ağırlıklı görsel odak merkezini döndürür (sinema kamerası için).
   */
  getFocusCentroid(fallbackPos) {
    if (this.bodies.size === 0) return fallbackPos.clone();
    const sum = new THREE.Vector3();
    let wSum = 0;
    for (const b of this.bodies.values()) {
      // Manken ve gövdeye daha yüksek odak ağırlığı (kırılan kanat uzağa uçsa bile ana kaza kadrajda)
      const w = b.name === 'manken' ? 2.6 : b.name === 'govde' ? 2.2 : 0.85;
      sum.addScaledVector(b.pos, w);
      wSum += w;
    }
    return wSum > 0 ? sum.divideScalar(wSum) : fallbackPos.clone();
  }

  getReport() {
    const pieces = {};
    for (const [name, b] of this.bodies.entries()) {
      pieces[name] = {
        pos: [
          Math.round(b.pos.x * 100) / 100,
          Math.round(b.pos.y * 100) / 100,
          Math.round(b.pos.z * 100) / 100,
        ],
        speed_ms: Math.round(b.vel.length() * 100) / 100,
        bounces: b.bounces,
        asleep: b.asleep,
        detached_at_s: Math.round(b.detachedAtS * 100) / 100,
        min_clearance_m: Number.isFinite(b.minClearance)
          ? Math.round(b.minClearance * 1000) / 1000
          : null,
      };
    }
    return {
      wingSnappedMidAir: this.wingSnappedMidAir,
      snappedWingName: this.snappedWingName,
      impactBroken: this.impactBroken,
      activeCount: this.bodies.size,
      allSettled: this.allSettled(),
      minObservedClearanceM: Number.isFinite(this.minObservedClearance)
        ? Math.round(this.minObservedClearance * 1000) / 1000
        : null,
      pieces,
    };
  }
}
