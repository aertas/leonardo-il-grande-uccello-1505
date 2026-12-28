/**
 * Il Grande Uccello (1505) — Three.js r187 Sahne, 5-Düğüm GLB, Parçalanma & Sinema Kamerası
 *
 * Eksen & Ölçek Sözleşmesi (assets/3d/build-log.md §1):
 * - 1 BU = 1.0 m (gerçek ölçek)
 * - Kanat açıklığı: X ∈ [-b/2, +b/2]
 * - İrtifa (physics z): Three.js +Y
 * - İleri uçuş (physics x): Three.js -Z (burun = -Z, kuyruk = +Z)
 * - Yunuslama (physics +theta burun yukarı): group.rotation.x = +theta
 *
 * Materyal & Winding Sözleşmesi (Faz 3B.1):
 * - Keten / Kanvas / Ripstop zarlar: THREE.DoubleSide
 * - Ahşap / Deri / Halat / Metal / Karbon / Kale Muhafızı: THREE.FrontSide
 * - KHR_materials_clearcoat + PMREMGenerator/RoomEnvironment + PCFSoftShadowMap
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { meanChordM, terrainHeight } from './physics-core.js';
import {
  buildMonteCeceriEnvironment,
  createSkyDome,
  getTerrainHeightAtWorld,
} from './environment-terrain.js';
import {
  DebrisPhysicsManager,
  extractSubnodeMetadata,
  wrapModelSubnodes,
} from './debris-physics.js';

export const MODEL_CATALOG = Object.freeze({
  ornithopter_1487: {
    url: './models/ornithopter-1487.glb',
    nativeSpan: 10.5,
    label: '1487 Ornitopter',
  },
  uccello_1505_7m: {
    url: './models/grande-uccello-1505-7m.glb',
    nativeSpan: 7.0,
    label: '1505 · 7m (12 braccia)',
  },
  uccello_1505_11_7m: {
    url: './models/grande-uccello-1505.glb',
    nativeSpan: 11.7,
    label: '1505 · 11.7m (~20 braccia)',
  },
  uccello_1505_14m: {
    url: './models/grande-uccello-1505-14m.glb',
    nativeSpan: 14.0,
    label: '1505 · 14m (24 braccia)',
  },
  modern_carbon_2026: {
    url: './models/uccello-modern-2026.glb',
    nativeSpan: 11.0,
    label: 'Modern Karbon 2026',
  },
});

export function selectModelKeyForAircraft(ac) {
  if (ac.is_ornithopter) return 'ornithopter_1487';
  if (ac.material_key === 'carbon_fiber' || (ac.tail_enabled && ac.camber_blend >= 0.5)) {
    return 'modern_carbon_2026';
  }
  if (ac.span_m <= 9.35) return 'uccello_1505_7m';
  if (ac.span_m >= 12.85) return 'uccello_1505_14m';
  return 'uccello_1505_11_7m';
}

const FABRIC_NAME_RE = /(fabric|linen|ripstop|membrane|sail|canvas)/i;
const Z_AXIS = new THREE.Vector3(0, 0, 1);

function applyWindingAndShadows(root, maxAnisotropy = 4) {
  let meshCount = 0;
  let triCount = 0;
  let doubleSidedCount = 0;
  let clearcoatCount = 0;

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    meshCount += 1;
    obj.castShadow = true;
    obj.receiveShadow = true;

    const geom = obj.geometry;
    if (geom) {
      if (geom.index) triCount += geom.index.count / 3;
      else if (geom.attributes.position) triCount += geom.attributes.position.count / 3;
    }

    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      const isFabric = FABRIC_NAME_RE.test(mat.name || '') || FABRIC_NAME_RE.test(obj.name || '');
      if (isFabric) {
        mat.side = THREE.DoubleSide;
        doubleSidedCount += 1;
      } else {
        mat.side = THREE.FrontSide;
      }
      if ('envMapIntensity' in mat) {
        mat.envMapIntensity = 0.92;
      }
      if (mat.isMeshPhysicalMaterial && mat.clearcoat > 0) {
        clearcoatCount += 1;
      }
      if (mat.map) {
        mat.map.anisotropy = Math.min(8, maxAnisotropy);
      }
      mat.needsUpdate = true;
    }
  });

  return { meshCount, triCount: Math.round(triCount), doubleSidedCount, clearcoatCount };
}

export class FlightScene3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.theme = 'parchment'; // 'parchment' | 'blueprint'
    this.cameraMode = 'chase'; // 'chase' | 'cinema' | 'side' | 'orbit' | 'overview'
    this.cinemaMode = false;
    this.showVectors = true;
    this.showTrail = true;
    this.showMarkers = true;

    this.loader = new GLTFLoader();
    this.modelCache = new Map(); // modelKey -> { root, meta, pivots }
    this.modelStats = {};
    this.loadingPromises = new Map();
    this.activeModelKey = null;
    this.activeModelBundle = null;

    this.trailPoints = [];
    this.maxTrailPoints = 2400;
    this.currentEnv = null;
    this.currentAircraft = null;
    this.simTime = 0;
    this.visualClock = 0;

    // Kırılma sonrası asimetrik yatış & kamera sarsıntı durumu
    this.asymmetricRollRad = 0;
    this.camShakeAmp = 0;
    this.camShakeTime = 0;
    this.postImpactClock = 0;
    this.flightCamBlend = 0;
    this.cinemaInitialized = false;

    this._initRendererAndScene();
    this._initLightingAndEnv();
    this._initAircraftRig();
    this._initVectorRig();
    this._initTrailRig();
    this._initWindAndThermalRig();

    this.debris = new DebrisPhysicsManager(this.scene);

    this.applyTheme('parchment');
    this.handleResize();
    window.addEventListener('resize', () => this.handleResize());
  }

  _initRendererAndScene() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    const isMobile = window.innerWidth <= 960;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.98;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.maxAnisotropy = this.renderer.capabilities.getMaxAnisotropy();

    this.scene = new THREE.Scene();
    this.skyDome = createSkyDome();
    this.scene.add(this.skyDome.mesh);

    this.camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.25, 12000);
    this.camera.position.set(16, 208, 16);

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 2400;
    this.controls.minDistance = 3.5;
    this.controls.target.set(0, 204, 0);
  }

  _initLightingAndEnv() {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRT = pmrem.fromScene(roomEnv, 0.04);
    this.scene.environment = this.envRT.texture;
    roomEnv.dispose();
    pmrem.dispose();

    this.hemiLight = new THREE.HemisphereLight(0xfff5e4, 0x6f5e42, 0.95);
    this.scene.add(this.hemiLight);

    // Toskana sabahı eğik altın güneş ışığı (kaya/ahşap/kanat rölyeflerini patlatır)
    this.sunLight = new THREE.DirectionalLight(0xffecc0, 2.05);
    this.sunLight.position.set(120, 175, -135);
    this.sunLight.castShadow = true;
    const shadowSize = window.innerWidth <= 960 ? 1024 : 2048;
    this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
    this.sunLight.shadow.camera.near = 15;
    this.sunLight.shadow.camera.far = 750;
    this.sunLight.shadow.camera.left = -48;
    this.sunLight.shadow.camera.right = 48;
    this.sunLight.shadow.camera.top = 48;
    this.sunLight.shadow.camera.bottom = -48;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.03;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    this.rimLight = new THREE.DirectionalLight(0xa9bce8, 0.65);
    this.rimLight.position.set(-110, 95, 140);
    this.scene.add(this.rimLight);
  }

  _initAircraftRig() {
    this.aircraftGroup = new THREE.Group();
    this.aircraftGroup.name = 'AircraftRoot';
    this.scene.add(this.aircraftGroup);

    this.modelHolder = new THREE.Group();
    this.modelHolder.name = 'ModelHolder';
    this.aircraftGroup.add(this.modelHolder);

    // Normal modda yapısal direk gerilme uyarısı (sinema modunda tamamen gizli)
    const ringGeo = new THREE.RingGeometry(1.1, 1.35, 32);
    ringGeo.rotateX(-Math.PI / 2);
    this.failRingMat = new THREE.MeshBasicMaterial({
      color: 0xff4040,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.0,
    });
    this.failRing = new THREE.Mesh(ringGeo, this.failRingMat);
    this.aircraftGroup.add(this.failRing);
  }

  _initVectorRig() {
    this.vectorGroup = new THREE.Group();
    this.vectorGroup.name = 'AeroVectors';
    this.aircraftGroup.add(this.vectorGroup);

    this.cogSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.24, 16, 16),
      new THREE.MeshStandardMaterial({
        color: 0xf5c400,
        emissive: 0x8a6b00,
        roughness: 0.3,
        metalness: 0.2,
      })
    );
    this.vectorGroup.add(this.cogSphere);

    this.weightArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, -1, 0),
      new THREE.Vector3(0, 0, 0),
      3.4,
      0xf5c400,
      0.7,
      0.42
    );
    this.vectorGroup.add(this.weightArrow);

    this.copSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.22, 16, 16),
      new THREE.MeshStandardMaterial({
        color: 0x5b5ce6,
        emissive: 0x2f3090,
        roughness: 0.3,
        metalness: 0.2,
      })
    );
    this.vectorGroup.add(this.copSphere);

    this.liftArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, 0, 0),
      3.4,
      0x5b5ce6,
      0.7,
      0.42
    );
    this.vectorGroup.add(this.liftArrow);

    this.dragArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(0, 0, 0),
      1.8,
      0xe05252,
      0.55,
      0.34
    );
    this.vectorGroup.add(this.dragArrow);

    const armGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0, 0.2),
    ]);
    this.momentArmLine = new THREE.Line(
      armGeo,
      new THREE.LineBasicMaterial({ color: 0xf5c400 })
    );
    this.vectorGroup.add(this.momentArmLine);
  }

  _initTrailRig() {
    const posArr = new Float32Array(this.maxTrailPoints * 3);
    const colArr = new Float32Array(this.maxTrailPoints * 3);
    this.trailGeo = new THREE.BufferGeometry();
    this.trailGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
    this.trailGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    this.trailGeo.setDrawRange(0, 0);

    this.trailMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
    });
    this.trailLine = new THREE.Line(this.trailGeo, this.trailMat);
    this.trailLine.frustumCulled = false;
    this.scene.add(this.trailLine);

    const curtainArr = new Float32Array(this.maxTrailPoints * 2 * 3);
    this.curtainGeo = new THREE.BufferGeometry();
    this.curtainGeo.setAttribute('position', new THREE.BufferAttribute(curtainArr, 3));
    this.curtainGeo.setDrawRange(0, 0);
    this.curtainMat = new THREE.LineBasicMaterial({
      color: 0xf5c400,
      transparent: true,
      opacity: 0.2,
    });
    this.curtainLines = new THREE.LineSegments(this.curtainGeo, this.curtainMat);
    this.curtainLines.frustumCulled = false;
    this.scene.add(this.curtainLines);
  }

  _initWindAndThermalRig() {
    this.windGroup = new THREE.Group();
    this.scene.add(this.windGroup);

    const streakCount = 54;
    const streakPositions = new Float32Array(streakCount * 2 * 3);
    this.windSeeds = [];
    for (let i = 0; i < streakCount; i++) {
      this.windSeeds.push({
        ox: (Math.sin(i * 12.9898) * 43758.5453 % 1) * 22,
        oy: (Math.sin(i * 78.233) * 19341.123 % 1) * 10,
        oz: (Math.sin(i * 39.425) * 91823.77 % 1) * 28,
        phase: (i / streakCount) * 55,
      });
    }
    this.windGeo = new THREE.BufferGeometry();
    this.windGeo.setAttribute('position', new THREE.BufferAttribute(streakPositions, 3));
    this.windMat = new THREE.LineBasicMaterial({
      color: 0xeaf1ff,
      transparent: true,
      opacity: 0.42,
    });
    this.windLines = new THREE.LineSegments(this.windGeo, this.windMat);
    this.windLines.frustumCulled = false;
    this.windGroup.add(this.windLines);

    this.thermalGroup = new THREE.Group();
    this.thermalRings = [];
    for (let i = 0; i < 6; i++) {
      const rGeo = new THREE.RingGeometry(42, 46, 48);
      rGeo.rotateX(-Math.PI / 2);
      const rMat = new THREE.MeshBasicMaterial({
        color: 0xf5c400,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.2,
      });
      const mesh = new THREE.Mesh(rGeo, rMat);
      mesh.userData.offset = i / 6;
      this.thermalRings.push(mesh);
      this.thermalGroup.add(mesh);
    }
    this.thermalGroup.visible = false;
    this.scene.add(this.thermalGroup);
  }

  buildTerrain(env) {
    this.currentEnv = env;
    if (this.envBundle) {
      this.scene.remove(this.envBundle.group);
      this.envBundle.dispose();
    }
    this.envBundle = buildMonteCeceriEnvironment(env, this.theme, this.maxAnisotropy);
    this.envBundle.setMarkersVisible(this.showMarkers);
    this.scene.add(this.envBundle.group);
  }

  setDisplayOptions({ cinemaMode, showVectors, showTrail, showMarkers } = {}) {
    if (typeof cinemaMode === 'boolean') this.cinemaMode = cinemaMode;
    if (typeof showVectors === 'boolean') this.showVectors = showVectors;
    if (typeof showTrail === 'boolean') this.showTrail = showTrail;
    if (typeof showMarkers === 'boolean') this.showMarkers = showMarkers;

    this.vectorGroup.visible = this.showVectors && !this.debris.impactBroken;
    this.trailLine.visible = this.showTrail;
    this.curtainLines.visible = this.showTrail;
    if (this.envBundle) {
      this.envBundle.setMarkersVisible(this.showMarkers);
    }
  }

  applyTheme(theme) {
    this.theme = theme;
    const isBP = theme === 'blueprint';
    const u = this.skyDome.uniforms;

    if (isBP) {
      this.scene.background = new THREE.Color(0x0d0c1a);
      this.scene.fog = new THREE.FogExp2(0x0d0c1a, 0.00046);
      u.uTopColor.value.setHex(0x080714);
      u.uMidColor.value.setHex(0x12102b);
      u.uHorizonColor.value.setHex(0x1f1d4a);
      u.uGroundColor.value.setHex(0x0b0a18);
      u.uSunStrength.value = 0.15;

      this.hemiLight.color.setHex(0xb1abe1);
      this.hemiLight.groundColor.setHex(0x1b1936);
      this.hemiLight.intensity = 1.05;
      this.sunLight.color.setHex(0xf6f5ff);
      this.sunLight.intensity = 1.95;
      this.rimLight.color.setHex(0x5b5ce6);
      this.rimLight.intensity = 1.15;
      this.windMat.color.setHex(0x7a89ff);
    } else {
      // Sıcak Toskana sabahı (Monte Ceceri taş ocağı & altın ışık)
      this.scene.background = new THREE.Color(0xd7e1e6);
      this.scene.fog = new THREE.FogExp2(0xe6dcc7, 0.00024);
      u.uTopColor.value.setHex(0x4573a8);
      u.uMidColor.value.setHex(0xb8d0df);
      u.uHorizonColor.value.setHex(0xefe0c3);
      u.uGroundColor.value.setHex(0x887d63);
      u.uSunStrength.value = 1.0;

      this.hemiLight.color.setHex(0xfff4e0);
      this.hemiLight.groundColor.setHex(0x5c4c34);
      this.hemiLight.intensity = 0.82;
      this.sunLight.color.setHex(0xffe9ba);
      this.sunLight.intensity = 2.05;
      this.rimLight.color.setHex(0x9ab5dc);
      this.rimLight.intensity = 0.52;
      this.windMat.color.setHex(0xffffff);
    }

    if (this.envBundle) {
      this.envBundle.updateTheme(theme);
    }
    if (this.debris) {
      this.debris.setTheme(theme);
    }
  }

  async loadModel(modelKey) {
    if (this.modelCache.has(modelKey)) {
      return this.modelCache.get(modelKey);
    }
    if (this.loadingPromises.has(modelKey)) {
      return this.loadingPromises.get(modelKey);
    }

    const entry = MODEL_CATALOG[modelKey] || MODEL_CATALOG.uccello_1505_11_7m;
    const promise = new Promise((resolve, reject) => {
      this.loader.load(
        entry.url,
        (gltf) => {
          const root = gltf.scene;
          root.name = `GLB_${modelKey}`;
          const stats = applyWindingAndShadows(root, this.maxAnisotropy);
          const meta = extractSubnodeMetadata(root);
          const pivots = wrapModelSubnodes(root, meta);

          const bundle = { root, meta, pivots };
          this.modelCache.set(modelKey, bundle);
          this.modelStats[modelKey] = {
            url: entry.url,
            nativeSpan: entry.nativeSpan,
            subnodes: Object.keys(meta.subnodes),
            ...stats,
          };
          resolve(bundle);
        },
        undefined,
        (err) => reject(err)
      );
    });

    this.loadingPromises.set(modelKey, promise);
    return promise;
  }

  async preloadAllModels() {
    const keys = Object.keys(MODEL_CATALOG);
    await Promise.all(keys.map((k) => this.loadModel(k)));
    return { ...this.modelStats };
  }

  async setAircraftModel(ac) {
    this.currentAircraft = ac;
    const key = selectModelKeyForAircraft(ac);
    const bundle = await this.loadModel(key);

    if (this.activeModelKey !== key) {
      this.debris.reset();
      if (this.activeModelBundle) {
        this.modelHolder.remove(this.activeModelBundle.root);
      }
      this.modelHolder.add(bundle.root);
      this.activeModelBundle = bundle;
      this.activeModelKey = key;
    }

    const nativeSpan = MODEL_CATALOG[key].nativeSpan;
    const scaleX = Math.max(0.65, Math.min(1.45, ac.span_m / nativeSpan));
    this.modelHolder.scale.set(scaleX, 1.0, 1.0);
    this.debris.bindModel(bundle.root, bundle.meta, bundle.pivots, scaleX);
    return this.modelStats[key];
  }

  resetBreakupAndFlightFX() {
    this.debris.reset();
    this.asymmetricRollRad = 0;
    this.camShakeAmp = 0;
    this.camShakeTime = 0;
    this.postImpactClock = 0;
    this.flightCamBlend = 0;
    this.cinemaInitialized = false;
    this.failRingMat.opacity = 0.0;
    this.modelHolder.rotation.set(0, 0, 0);
  }

  clearTrail() {
    this.trailPoints = [];
    this.trailGeo.setDrawRange(0, 0);
    this.curtainGeo.setDrawRange(0, 0);
    this.failRingMat.opacity = 0.0;
  }

  pushTrailPoint(xPhys, zPhys, status = 'normal') {
    if (!this.currentEnv) return;
    if (this.trailPoints.length >= this.maxTrailPoints) return;

    const last = this.trailPoints[this.trailPoints.length - 1];
    if (last && Math.hypot(xPhys - last.x, zPhys - last.z) < 0.75) return;

    const idx = this.trailPoints.length;
    this.trailPoints.push({ x: xPhys, z: zPhys });

    const posAttr = this.trailGeo.attributes.position;
    const colAttr = this.trailGeo.attributes.color;
    posAttr.setXYZ(idx, 0, zPhys, -xPhys);

    const col =
      status === 'failed'
        ? new THREE.Color(0xff4242)
        : status === 'warn'
        ? new THREE.Color(0xff9f2e)
        : new THREE.Color(0xf5c400);
    colAttr.setXYZ(idx, col.r, col.g, col.b);
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    this.trailGeo.setDrawRange(0, idx + 1);

    const cAttr = this.curtainGeo.attributes.position;
    const terrY = terrainHeight(xPhys, this.currentEnv);
    cAttr.setXYZ(idx * 2, 0, zPhys, -xPhys);
    cAttr.setXYZ(idx * 2 + 1, 0, terrY, -xPhys);
    cAttr.needsUpdate = true;
    this.curtainGeo.setDrawRange(0, (idx + 1) * 2);
  }

  /**
   * Kanat alt düğümünü kendi kök menteşesi etrafında gerçekçi açıyla eğip/çırpar.
   */
  _setAttachedWingAngle(name, angleRad) {
    if (this.debris.bodies.has(name)) return;
    const entry = this.activeModelBundle?.pivots?.[name];
    if (!entry) return;
    const { pivot, info } = entry;
    const sideSign = name === 'sag_kanat' ? 1 : -1;
    const rootX = sideSign * 0.28;
    const rootY = 0.35;
    const dx = info.localCom.x - rootX;
    const dy = info.localCom.y - rootY;
    const c = Math.cos(angleRad);
    const s = Math.sin(angleRad);
    pivot.position.set(rootX + dx * c - dy * s, rootY + dx * s + dy * c, info.localCom.z);
    pivot.quaternion.setFromAxisAngle(Z_AXIS, angleRad);
  }

  triggerMidAirWingSnap(state, ac, env, simTime) {
    const snapped = this.debris.triggerMidAirWingSnap(
      this.aircraftGroup,
      state,
      ac,
      env,
      simTime,
      'sag_kanat'
    );
    if (snapped) {
      this.camShakeAmp = Math.max(this.camShakeAmp, 0.52);
    }
    return snapped;
  }

  triggerGroundImpactBreakup(state, ac, env, simTime, impactInfo) {
    const broken = this.debris.triggerGroundImpactBreakup(
      this.aircraftGroup,
      state,
      ac,
      env,
      simTime,
      impactInfo
    );
    if (broken) {
      this.camShakeAmp = Math.max(this.camShakeAmp, 0.92);
      this.postImpactClock = 0;
    }
    return broken;
  }

  emitSafeTouchdownDust(state, env) {
    const [x] = state;
    const gy = getTerrainHeightAtWorld(0, -x, env);
    this.debris.particles.emitDust(new THREE.Vector3(0, gy + 0.12, -x), 10, 1.8, 1.2, 2.8);
  }

  stepDebrisAndFX(dtFrame, env) {
    this.visualClock += dtFrame;
    if (this.camShakeAmp > 0.002) {
      this.camShakeTime += dtFrame;
      this.camShakeAmp *= Math.exp(-5.4 * dtFrame);
    } else {
      this.camShakeAmp = 0;
    }
    if (this.debris.impactBroken) {
      this.postImpactClock += dtFrame;
    }
    this.debris.step(dtFrame, env);
    if (this.envBundle && env) {
      this.envBundle.updateBanner(this.visualClock, env.headwind_ms);
    }
  }

  updateAircraftPose(state, aero, ac, env, simStatus) {
    const [x, z, , , theta] = state;
    const dtFrame = simStatus.dtFrame || 0.016;
    this.simTime = simStatus.t || 0;

    // İniş/yaklaşma anında en alt gövde/çizme noktasının arazi altına gömülmesini engelle!
    let visualY = z;
    if (env && !this.debris.impactBroken) {
      const terrY = getTerrainHeightAtWorld(0, -x, env);
      const minLocalY = this.activeModelBundle?.meta?.overallMinY ?? -1.45;
      // Eğimli burun dalışında bile taban kotunu koru
      const lowestOffset = Math.min(minLocalY, -0.85) * Math.max(0.55, Math.cos(theta)) - 0.32 * Math.abs(Math.sin(theta));
      const minAllowedY = terrY - lowestOffset + 0.05;
      if (visualY < minAllowedY) {
        visualY = minAllowedY;
      }
    }

    // Sağ kanat havada koptuysa kalan gövde asimetrik kaldırmayla sağa yatarak yuvarlanır
    if (this.debris.wingSnappedMidAir && !simStatus.impacted) {
      this.asymmetricRollRad = Math.min(1.08, this.asymmetricRollRad + dtFrame * 1.45);
    } else if (!this.debris.wingSnappedMidAir) {
      this.asymmetricRollRad = 0;
    }

    this.aircraftGroup.position.set(0, visualY, -x);
    this.aircraftGroup.rotation.set(theta, 0, -this.asymmetricRollRad);

    // Kanatların dinamik hareketi (yalnızca gövdeye bağlıyken!)
    if (!this.debris.impactBroken) {
      if (ac.is_ornithopter && simStatus.running && !simStatus.impacted) {
        // 1487 Ornitopter: iki gerçek kanat alt düğümü kök menteşesinden simetrik çırpınır
        const flap = Math.sin(this.simTime * 10.5) * 0.21;
        this._setAttachedWingAngle('sag_kanat', flap);
        this._setAttachedWingAngle('sol_kanat', -flap);
      } else if (simStatus.running && !simStatus.impacted) {
        // Ahşap direkte yük altında elastik yukarı esneme (kırılma öncesi gerilimi gözle hissettirir!)
        const ratio = Math.min(1.35, simStatus.stressRatio || 0);
        const flexBase = ac.material_key === 'carbon_fiber' ? 0.025 : 0.095;
        const shudder = ratio > 0.85 ? Math.sin(this.visualClock * 42) * 0.018 : 0;
        const flexAngle = Math.max(0, ratio * flexBase + shudder);
        // Sağ kanat +Z yukarı, sol kanat -Z yukarı
        this._setAttachedWingAngle('sag_kanat', flexAngle);
        this._setAttachedWingAngle(
          'sol_kanat',
          -(flexAngle + (this.debris.wingSnappedMidAir ? 0.14 : 0))
        );
      } else {
        this._setAttachedWingAngle('sag_kanat', 0);
        this._setAttachedWingAngle('sol_kanat', 0);
      }
    }

    // Yapısal uyarı halkası (yalnızca normal UI modunda vektörler açıkken ve kopma öncesi)
    if (simStatus.structuralFailure && !this.cinemaMode && this.showVectors && !this.debris.impactBroken) {
      this.failRingMat.opacity = 0.45 + 0.3 * Math.sin(this.visualClock * 12);
    } else {
      this.failRingMat.opacity = 0.0;
    }

    // Gökyüzü kubbesini kamerayla birlikte taşı (sonsuz ufuk)
    this.skyDome.mesh.position.copy(this.camera.position);

    // Gölge kamerasını aktif aksiyon merkezine odaklı tut
    const focus = this.debris.impactBroken
      ? this.debris.getFocusCentroid(this.aircraftGroup.position)
      : this.aircraftGroup.position;
    this.sunLight.position.set(focus.x + 95, focus.y + 135, focus.z - 105);
    this.sunLight.target.position.copy(focus);
    this.sunLight.target.updateMatrixWorld();

    // CoG / CoP & kuvvet vektörleri
    const vectorsVisible = this.showVectors && !this.debris.impactBroken;
    this.vectorGroup.visible = vectorsVisible;
    if (vectorsVisible && aero) {
      const cBar = meanChordM(ac);
      const zCog = ac.x_cg_norm * cBar * 3.0;
      this.cogSphere.position.set(0, 0.25, zCog);
      this.copSphere.position.set(0, 0.25, 0);

      const armAttr = this.momentArmLine.geometry.attributes.position;
      armAttr.setXYZ(0, 0, 0.25, 0);
      armAttr.setXYZ(1, 0, 0.25, zCog);
      armAttr.needsUpdate = true;

      this.weightArrow.position.set(0, 0.25, zCog);
      this.weightArrow.setLength(3.2, 0.65, 0.38);

      const weightN = (ac.empty_mass_kg + ac.pilot_mass_kg) * 9.80665;
      const liftRatio = Math.max(0.15, Math.min(2.6, Math.abs(aero.lift) / Math.max(weightN, 1)));
      const liftDir = aero.lift >= 0 ? 1 : -1;
      this.liftArrow.position.set(0, 0.25, 0);
      this.liftArrow.setDirection(new THREE.Vector3(0, liftDir, 0));
      this.liftArrow.setLength(Math.max(0.8, liftRatio * 3.2), 0.65, 0.38);

      const dragRatio = Math.max(0.1, Math.min(2.0, aero.drag / Math.max(weightN, 1)));
      this.dragArrow.position.set(0, 0.25, 0);
      this.dragArrow.setDirection(new THREE.Vector3(0, 0, 1));
      this.dragArrow.setLength(Math.max(0.7, dragRatio * 4.5), 0.55, 0.32);
    }

    this._updateWindAndThermal(x, visualY, env, dtFrame);
  }

  _updateWindAndThermal(xPhys, zPhys, env, dtFrame) {
    if (!env) return;
    const hw = env.headwind_ms || 0;
    const ridge = env.ridge_lift_max_ms || 0;
    const thermal = env.thermal_w_ms || 0;

    const showWind = hw > 0.3 || ridge > 0.2;
    this.windLines.visible = showWind;
    if (showWind) {
      const pos = this.windGeo.attributes.position;
      const speed = Math.max(4, hw * 2.2);
      const len = Math.min(9, 2.2 + hw * 0.45);
      for (let i = 0; i < this.windSeeds.length; i++) {
        const s = this.windSeeds[i];
        s.phase = (s.phase + speed * dtFrame) % 55;
        const px = s.ox;
        const py = zPhys + s.oy + ridge * 0.35 * Math.sin(s.phase * 0.15);
        const pz = -xPhys - 28 + s.phase;
        pos.setXYZ(i * 2, px, py, pz);
        pos.setXYZ(i * 2 + 1, px, py - ridge * 0.4, pz - len);
      }
      pos.needsUpdate = true;
    }

    this.thermalGroup.visible = thermal > 0.1;
    if (thermal > 0.1) {
      const tx = env.thermal_center_x_m || 450;
      const baseTerr = terrainHeight(tx, env);
      this.thermalGroup.position.set(0, baseTerr, -tx);
      for (const ring of this.thermalRings) {
        const phase = (ring.userData.offset + this.visualClock * (0.14 + thermal * 0.05)) % 1.0;
        ring.position.y = phase * 220;
        const scale = 0.7 + phase * 0.85;
        ring.scale.set(scale, 1, scale);
        ring.material.opacity = Math.sin(phase * Math.PI) * Math.min(0.42, 0.12 + thermal * 0.07);
      }
    }
  }

  _clampCameraAboveTerrain(pos, minClearance = 2.6) {
    if (!this.currentEnv) return pos;
    const gy = getTerrainHeightAtWorld(pos.x, pos.z, this.currentEnv);
    if (pos.y < gy + minClearance) {
      pos.y = gy + minClearance;
    }
    return pos;
  }

  setCameraMode(mode, state, env) {
    this.cameraMode = mode;
    if (!state) return;
    const [x, z] = state;
    const target = this.debris.impactBroken
      ? this.debris.getFocusCentroid(new THREE.Vector3(0, z, -x))
      : new THREE.Vector3(0, z, -x);

    if (mode === 'cinema') {
      // İskele üstü dramatik 3/4 ön-yan açılış kadrajı (Kale Muhafızı + kanat + iskele + sol kayalık uçurum)
      const startPos = new THREE.Vector3(9.4, z + 1.65, -8.2);
      this._clampCameraAboveTerrain(startPos, 3.8);
      this.camera.position.copy(startPos);
      this.controls.target.set(0, z - 0.15, 0.5);
      this.cinemaInitialized = true;
    } else if (mode === 'chase') {
      const p = new THREE.Vector3(16.5, z + 5.8, -x + 14.5);
      this._clampCameraAboveTerrain(p, 2.6);
      this.camera.position.copy(p);
      this.controls.target.copy(target);
    } else if (mode === 'side') {
      const p = new THREE.Vector3(34, z + 2.5, -x - 2);
      this._clampCameraAboveTerrain(p, 2.6);
      this.camera.position.copy(p);
      this.controls.target.copy(target);
    } else if (mode === 'overview') {
      const dh = env ? env.launch_height_rel_m : 200;
      this.camera.position.set(145, dh + 75, 110);
      this.controls.target.set(0, dh * 0.68, -160);
    } else if (mode === 'orbit') {
      const p = new THREE.Vector3(12.5, z + 4.4, -x - 12.0);
      this._clampCameraAboveTerrain(p, 2.6);
      this.camera.position.copy(p);
      this.controls.target.copy(target);
    }
    this.controls.update();
  }

  updateCamera(state, simStatus, ac, env, dtFrame = 0.016) {
    if (!state) return;
    const [x, z] = state;
    const running = !!simStatus?.running;
    const impacted = !!simStatus?.impacted;
    const craftPos = this.aircraftGroup.position;
    const baseTarget = this.debris.impactBroken
      ? this.debris.getFocusCentroid(craftPos)
      : craftPos.clone();

    if (this.cameraMode === 'cinema') {
      this._updateCinemaCamera(x, z, baseTarget, running, impacted, ac, dtFrame);
    } else if (this.cameraMode === 'chase') {
      const desired = new THREE.Vector3(
        baseTarget.x + 16.5,
        baseTarget.y + 5.8,
        baseTarget.z + 14.5
      );
      this._clampCameraAboveTerrain(desired, 2.6);
      const alphaPos = 1 - Math.exp(-(running || this.debris.hasActiveDebris() ? 6.5 : 4.2) * dtFrame);
      const alphaTgt = 1 - Math.exp(-9.0 * dtFrame);
      this.camera.position.lerp(desired, alphaPos);
      this.controls.target.lerp(baseTarget, alphaTgt);
    } else if (this.cameraMode === 'side') {
      const desired = new THREE.Vector3(baseTarget.x + 34, baseTarget.y + 2.5, baseTarget.z - 3);
      this._clampCameraAboveTerrain(desired, 2.6);
      const alpha = 1 - Math.exp(-6.5 * dtFrame);
      this.camera.position.lerp(desired, alpha);
      this.controls.target.lerp(baseTarget, alpha);
    }

    // Damped çarpışma / kanat kırılma mikro kamera sarsıntısı
    if (this.camShakeAmp > 0.005) {
      const sx = Math.sin(this.camShakeTime * 47.0) * this.camShakeAmp;
      const sy = Math.cos(this.camShakeTime * 59.0) * this.camShakeAmp * 0.72;
      this.camera.position.x += sx;
      this.camera.position.y += sy;
    }

    this.controls.update();
    this.skyDome.mesh.position.copy(this.camera.position);
  }

  _updateCinemaCamera(xPhys, zPhys, baseTarget, running, impacted, ac, dtFrame) {
    const desiredPos = new THREE.Vector3();
    const desiredTgt = baseTarget.clone();
    const isLongGlide = !!(ac && (ac.pitch_autopilot_gain || 0) > 0);

    if (!running && !impacted && this.simTime === 0) {
      // Aşama 1: İskele üstü dramatik açılış planı — yumuşak vinç süzülmesi
      const drift = this.visualClock;
      desiredPos.set(
        9.4 + Math.sin(drift * 0.45) * 0.85,
        zPhys + 1.65 + Math.cos(drift * 0.35) * 0.28,
        -8.2 + Math.sin(drift * 0.3) * 0.7
      );
      desiredTgt.set(0, zPhys - 0.15, 0.5);
      this._clampCameraAboveTerrain(desiredPos, 3.8);
      if (!this.cinemaInitialized) {
        this.camera.position.copy(desiredPos);
        this.controls.target.copy(desiredTgt);
        this.cinemaInitialized = true;
      } else {
        const a = 1 - Math.exp(-4.5 * dtFrame);
        this.camera.position.lerp(desiredPos, a);
        this.controls.target.lerp(desiredTgt, a);
      }
      return;
    }

    if (!impacted) {
      this.flightCamBlend = Math.min(1.0, this.flightCamBlend + dtFrame * 0.72);
      const b = this.flightCamBlend * this.flightCamBlend * (3 - 2 * this.flightCamBlend);

      if (isLongGlide) {
        // Uzun süzülme (2026 Karbon / Zoroastro / 2002): görkemli geniş hava dronu yayı
        const orbitAngle = -0.62 + Math.min(1.85, this.simTime * 0.075);
        const radius = 15.5 + Math.min(4.5, this.simTime * 0.12);
        const elev = 3.2 + Math.min(3.0, this.simTime * 0.08);
        desiredPos.set(
          Math.cos(orbitAngle) * radius,
          baseTarget.y + elev,
          baseTarget.z + Math.sin(orbitAngle) * radius
        );
        desiredTgt.set(0, baseTarget.y - 0.25, baseTarget.z - 1.5);
      } else {
        // Kısa/dramatik çakılma testleri (1487 / 1505): uçurumdan fırlayışı ve kanat kırılmasını kristal netlikte yakala!
        const snapExtra = this.debris.wingSnappedMidAir ? 1.0 : 0.0;
        const ox = 11.0 + b * 4.5 + snapExtra * 3.5;
        const oy = 2.4 + b * 2.5 + snapExtra * 2.2;
        const oz = -7.2 + b * 12.8 + snapExtra * 2.6;
        desiredPos.set(ox, baseTarget.y + oy, baseTarget.z + oz);

        // Sağ kanat havada koptuysa hem kopan kanadı hem dalışa geçen gövdeyi kadrajda tut
        if (this.debris.wingSnappedMidAir) {
          const wingBody = this.debris.bodies.get(this.debris.snappedWingName);
          if (wingBody) {
            desiredTgt.lerp(wingBody.pos, 0.22);
          }
        }
      }

      this._clampCameraAboveTerrain(desiredPos, 4.2);
      const posAlpha = 1 - Math.exp(-4.8 * dtFrame);
      const tgtAlpha = 1 - Math.exp(-8.5 * dtFrame);
      this.camera.position.lerp(desiredPos, posAlpha);
      this.controls.target.lerp(desiredTgt, tgtAlpha);
      return;
    }

    // Aşama 3: Çarpışma sonrası parçalanma & enkaz takibi (veya 2026 yumuşak iniş final yayı)
    const pClock = this.postImpactClock;
    if (this.debris.impactBroken) {
      // Enkazın ağırlıklı merkezini (Kale Muhafızı + gövde + kanatlar) temiz yüksek sinematik yayla sar
      const az = 0.52 + Math.min(0.68, pClock * 0.11);
      const dist = 16.0 + Math.min(5.0, pClock * 0.75);
      const elev = 6.2 + Math.min(2.6, pClock * 0.4);
      desiredPos.set(
        baseTarget.x + Math.cos(az) * dist,
        baseTarget.y + elev,
        baseTarget.z + Math.sin(az) * dist
      );
      desiredTgt.copy(baseTarget).add(new THREE.Vector3(0, 0.3, 0));
    } else {
      // 2026 Karbon / 2002 sağlam yumuşak iniş sonrası sakin kahraman orbiti
      const az = 0.45 + pClock * 0.12;
      desiredPos.set(
        baseTarget.x + Math.cos(az) * 14.5,
        baseTarget.y + 4.0,
        baseTarget.z + Math.sin(az) * 14.5
      );
    }

    this._clampCameraAboveTerrain(desiredPos, 4.4);
    const posAlpha = 1 - Math.exp(-3.4 * dtFrame);
    const tgtAlpha = 1 - Math.exp(-5.5 * dtFrame);
    this.camera.position.lerp(desiredPos, posAlpha);
    this.controls.target.lerp(desiredTgt, tgtAlpha);
  }

  handleResize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}
