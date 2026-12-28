/**
 * Il Grande Uccello (1505) — İnteraktif Fizik & Hava Simülatörü Denetleyici (v2)
 *
 * physics-core.js (3-DOF RK4, dt = 1/120 s) ile scene-3d.js (Monte Ceceri çevresi,
 * 5-alt düğüm parçalanma fiziği & HUD'suz sinema modu) arasında tek kaynaklı akışı yönetir.
 *
 * URL Parametreleri:
 * - ?mode=cinema        : HUD'suz temiz video kayıt modu + sinematik takip kamerası
 * - ?preset=<key|alias> : 1487 | 1505 | 1505-7m | 1505-14m | 1505-17m | zoroastro | 2026 | 2002
 * - ?env=<env_key>      : il_regresso_200m | cave_di_maiano_124m | arno_plain_363m | high_and_over_60m
 * - ?theme=<t>          : parchment | blueprint
 * - ?cam=<m>            : cinema | chase | side | orbit | overview
 * - ?speed=<n>          : Zaman çarpanı (örn. 1, 2, 4, 8)
 * - ?autolaunch=<s|1>   : Otomatik fırlatma gecikmesi (sn, örn. 1.2)
 * - ?vectors=0|1 · ?trail=0|1 · ?markers=0|1 · ?snap=0|1
 */

import {
  BRACCIO_FI_M,
  DT_FIXED,
  G,
  LIBBRA_FI_KG,
  MATERIALS,
  aeroForcesAndMoment,
  aspectRatio,
  buildPresets,
  classifyImpact,
  computeCostAndCraft,
  computeStallSpeedKmh,
  createEnvironment,
  createInitialState,
  estimateParasiteCdsForSpan,
  estimateWingAreaForSpan,
  ornithopterPowerCheck,
  rk4Step,
  roundTo,
  solveTailIncidenceDeg,
  sparBendingMomentNm,
  sparBendingStressMpa,
  staticMarginEstimate,
  terrainHeight,
  totalMassKg,
  wrapPi,
} from './physics-core.js';
import { FlightScene3D, MODEL_CATALOG } from './scene-3d.js';

const MAX_SIM_TIME_S = 400.0;
const RAD2DEG = 180.0 / Math.PI;
const PRESETS = buildPresets();

const PRESET_ALIASES = Object.freeze({
  '1487': 'ornithopter_1487',
  ornithopter: 'ornithopter_1487',
  '1505': 'uccello_1505_original',
  '1505-7m': 'uccello_1505_7m',
  '1505-14m': 'uccello_1505_14m',
  '1505-17m': 'uccello_1505_17_5m_nibbio',
  nibbio: 'uccello_1505_17_5m_nibbio',
  zoroastro: 'zoroastro_1506_legend',
  '1506': 'zoroastro_1506_legend',
  '2026': 'modern_carbon_2026',
  modern: 'modern_carbon_2026',
  carbon: 'modern_carbon_2026',
  '2002': 'replica_2002_calibration',
  free: 'free',
});

const $ = (id) => document.getElementById(id);

function parseUrlConfig() {
  const params = new URLSearchParams(window.location.search);
  const mode = (params.get('mode') || '').toLowerCase();
  const cinemaMode = mode === 'cinema';

  const rawPreset = (params.get('preset') || '').toLowerCase().trim();
  const presetKey = PRESET_ALIASES[rawPreset] || (rawPreset && PRESETS[rawPreset] ? rawPreset : null);

  const envKey = params.get('env') || null;
  const theme = (params.get('theme') || '').toLowerCase();
  const cam = (params.get('cam') || '').toLowerCase();
  const speedRaw = parseFloat(params.get('speed'));
  const speed = Number.isFinite(speedRaw) && speedRaw > 0 && speedRaw <= 20 ? speedRaw : 1.0;

  let autoLaunchDelay = null;
  if (params.has('autolaunch')) {
    const raw = params.get('autolaunch');
    if (raw === '' || raw === 'true' || raw === '1') {
      autoLaunchDelay = 1.2;
    } else {
      const v = parseFloat(raw);
      if (Number.isFinite(v) && v >= 0) autoLaunchDelay = v;
    }
  }

  const parseBool = (key, fallback) => {
    if (!params.has(key)) return fallback;
    const v = (params.get(key) || '').toLowerCase();
    return v === '1' || v === 'true' || v === 'yes';
  };

  return {
    cinemaMode,
    presetKey,
    envKey,
    theme: theme === 'blueprint' || theme === 'parchment' ? theme : null,
    cam: ['cinema', 'chase', 'side', 'orbit', 'overview'].includes(cam)
      ? cam
      : cinemaMode
      ? 'cinema'
      : 'chase',
    speed,
    autoLaunchDelay,
    showVectors: parseBool('vectors', !cinemaMode),
    showTrail: parseBool('trail', !cinemaMode),
    showMarkers: parseBool('markers', !cinemaMode),
    forceSnap: parseBool('snap', false),
    deterministicCapture: parseBool('deterministic', false),
  };
}

class SimulatorApp {
  constructor() {
    this.urlCfg = parseUrlConfig();
    this.canvas = $('scene-canvas');
    this.scene3d = new FlightScene3D(this.canvas);
    this.ready = false;

    // Sinema modu CSS sınıfını en başta uygula (ilk karede bile HUD parlamasın)
    if (this.urlCfg.cinemaMode) {
      document.body.classList.add('mode-cinema');
    }

    this.activePresetKey = 'uccello_1505_original';
    this.ac = { ...PRESETS.uccello_1505_original };
    this.env = createEnvironment('il_regresso_200m');

    this.state = createInitialState(this.ac, this.env);
    this.lastAero = null;

    this.sim = {
      running: false,
      impacted: false,
      t: 0.0,
      acc: 0.0,
      timeScale: this.urlCfg.speed,
      maxN: 0.0,
      maxStressMpa: 0.0,
      maxMRootNm: 0.0,
      maxLd: 0.0,
      avgLdSum: 0.0,
      avgLdN: 0,
      maxAgl: 4.0,
      structuralFailure: false,
      failureTimeS: null,
      stressRatio: 0.0,
      impact: null,
    };

    this.autoLaunchRemaining = this.urlCfg.autoLaunchDelay;
    this.lastFrameMs = performance.now();
    this._frameCount = 0;
    this._fpsSamples = [];
    this._bindUI();
    this._initAsync();
  }

  async _initAsync() {
    this.scene3d.setDisplayOptions({
      cinemaMode: this.urlCfg.cinemaMode,
      showVectors: this.urlCfg.showVectors,
      showTrail: this.urlCfg.showTrail,
      showMarkers: this.urlCfg.showMarkers,
    });
    if ($('btn-vectors')) {
      $('btn-vectors').classList.toggle('active', this.urlCfg.showVectors);
    }

    if (this.urlCfg.presetKey && this.urlCfg.presetKey !== 'free') {
      const preset = PRESETS[this.urlCfg.presetKey];
      if (preset) {
        this.activePresetKey = this.urlCfg.presetKey;
        this.ac = { ...preset };
        if (preset.env_override) {
          const ov = preset.env_override;
          this.env = createEnvironment(ov.env || 'il_regresso_200m', {
            headwind_ms: ov.headwind_ms ?? 0.0,
            ridge_lift_max_ms: ov.ridge_lift_max_ms ?? 0.0,
            thermal_w_ms: ov.thermal_w_ms ?? 0.0,
          });
        }
      }
    }

    if (this.urlCfg.envKey) {
      this.env = createEnvironment(this.urlCfg.envKey, {
        headwind_ms: this.env.headwind_ms,
        ridge_lift_max_ms: this.env.ridge_lift_max_ms,
        thermal_w_ms: this.env.thermal_w_ms,
      });
    }

    if (this.urlCfg.theme) {
      this.setTheme(this.urlCfg.theme);
    }

    this.scene3d.buildTerrain(this.env);
    this._syncControlsFromState();
    await this.scene3d.setAircraftModel(this.ac);

    if (this.sim.timeScale !== 1.0 && $('btn-speed')) {
      $('btn-speed').textContent = `HIZ · ${this.sim.timeScale}×`;
    }

    this.resetFlight();
    this.setCameraMode(this.urlCfg.cam);
    this.scene3d.render();

    // Kalan .glb'leri arka planda önyükle
    this.scene3d.preloadAllModels().catch((err) => {
      console.warn('Model preload warning:', err);
    });

    const loadingEl = $('loading-overlay');
    if (loadingEl) loadingEl.classList.add('done');

    this.ready = true;

    // Otomatik QA, sinematik deterministik kayıt ve konsol inceleme kancası
    window.__SIM__ = {
      isReady: () => this.ready,
      selectPreset: (k) => this.selectPreset(PRESET_ALIASES[k] || k),
      launch: () => this.launch(),
      pause: () => this.pause(),
      reset: () => this.resetFlight(),
      stepSeconds: (sec) => this.stepDeterministic(sec),
      stepFrame: (dtSec) => this.stepCinemaFrame(dtSec),
      runToEnd: () => this.stepDeterministic(MAX_SIM_TIME_S),
      setCameraMode: (m) => this.setCameraMode(m),
      setTheme: (t) => this.setTheme(t),
      setCinemaMode: (en, opts) => this.setCinemaMode(en, opts),
      setSpeed: (s) => {
        this.sim.timeScale = s;
        if ($('btn-speed')) $('btn-speed').textContent = `HIZ · ${s}×`;
      },
      preloadAllModels: () => this.scene3d.preloadAllModels(),
      getSnapshot: () => this.getSnapshot(),
      getDebrisReport: () => this.scene3d.debris.getReport(),
      getPerformanceStats: () => this.getPerformanceStats(),
      setParam: (k, v) => this._setParamDirect(k, v),
    };

    if (!this.urlCfg.deterministicCapture) {
      this._animate();
    }
  }

  _bindUI() {
    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-preset');
        this.selectPreset(key);
      });
    });

    $('btn-theme').addEventListener('click', () => {
      const next = this.scene3d.theme === 'parchment' ? 'blueprint' : 'parchment';
      this.setTheme(next);
    });

    $('sel-env').addEventListener('change', (e) => {
      const key = e.target.value;
      const keep = {
        headwind_ms: this.env.headwind_ms,
        ridge_lift_max_ms: this.env.ridge_lift_max_ms,
        thermal_w_ms: this.env.thermal_w_ms,
        density_scale: this.env.density_scale,
      };
      this.env = createEnvironment(key, keep);
      this.scene3d.buildTerrain(this.env);
      this.resetFlight();
    });

    document.querySelectorAll('[data-span-tick]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const val = parseFloat(btn.getAttribute('data-span-tick'));
        $('rng-span').value = String(val);
        this._onSpanChange(val);
      });
    });

    $('rng-span').addEventListener('input', (e) => {
      this._onSpanChange(parseFloat(e.target.value));
    });

    $('rng-empty-mass').addEventListener('input', (e) => {
      this._markFreeMode();
      this.ac.empty_mass_kg = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('rng-pilot-mass').addEventListener('input', (e) => {
      this._markFreeMode();
      this.ac.pilot_mass_kg = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('sel-material').addEventListener('change', async (e) => {
      this._markFreeMode();
      this.ac.material_key = e.target.value;
      await this.scene3d.setAircraftModel(this.ac);
      this._refreshAndReset();
    });

    $('rng-camber').addEventListener('input', async (e) => {
      this._markFreeMode();
      this.ac.camber_blend = parseFloat(e.target.value);
      this._recalcTailIncidence();
      await this.scene3d.setAircraftModel(this.ac);
      this._refreshAndReset();
    });

    $('btn-tail-toggle').addEventListener('click', async () => {
      this._markFreeMode();
      this.ac.tail_enabled = !this.ac.tail_enabled;
      if (this.ac.tail_enabled) {
        if (!this.ac.tail_volume_vh || this.ac.tail_volume_vh <= 0) {
          this.ac.tail_volume_vh = 0.42;
        }
        if (this.ac.x_cg_norm > 0) {
          this.ac.x_cg_norm = -0.06;
        }
        this.ac.pitch_autopilot_gain = Math.max(this.ac.pitch_autopilot_gain || 0, 0.08);
        this._recalcTailIncidence();
      } else {
        this.ac.tail_volume_vh = 0.0;
        this.ac.tail_incidence_deg = 0.0;
      }
      await this.scene3d.setAircraftModel(this.ac);
      this._syncControlsFromState();
      this._refreshAndReset();
    });

    $('rng-xcg').addEventListener('input', (e) => {
      this._markFreeMode();
      this.ac.x_cg_norm = parseFloat(e.target.value);
      this._recalcTailIncidence();
      this._refreshAndReset();
    });

    $('rng-headwind').addEventListener('input', (e) => {
      this._markFreeMode();
      this.env.headwind_ms = parseFloat(e.target.value) / 3.6;
      this._refreshAndReset();
    });

    $('rng-thermal').addEventListener('input', (e) => {
      this._markFreeMode();
      this.env.thermal_w_ms = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('rng-ridge').addEventListener('input', (e) => {
      this._markFreeMode();
      this.env.ridge_lift_max_ms = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('rng-density').addEventListener('input', (e) => {
      this._markFreeMode();
      this.env.density_scale = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('rng-v0').addEventListener('input', (e) => {
      this._markFreeMode();
      this.ac.launch_speed_ms = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('rng-gamma0').addEventListener('input', (e) => {
      this._markFreeMode();
      this.ac.launch_gamma_deg = parseFloat(e.target.value);
      this._refreshAndReset();
    });

    $('btn-launch').addEventListener('click', () => {
      if (this.sim.impacted) {
        this.resetFlight();
        this.launch();
      } else if (this.sim.running) {
        this.pause();
      } else {
        this.launch();
      }
    });

    $('btn-reset').addEventListener('click', () => this.resetFlight());

    $('btn-speed').addEventListener('click', () => {
      const steps = [1, 2, 4, 8];
      const next = steps[(steps.indexOf(this.sim.timeScale) + 1) % steps.length];
      this.sim.timeScale = next;
      $('btn-speed').textContent = `HIZ · ${next}×`;
    });

    $('btn-cam').addEventListener('click', () => {
      const modes = ['chase', 'cinema', 'side', 'orbit', 'overview'];
      const next = modes[(modes.indexOf(this.scene3d.cameraMode) + 1) % modes.length];
      this.setCameraMode(next);
    });

    $('btn-vectors').addEventListener('click', () => {
      this.scene3d.setDisplayOptions({ showVectors: !this.scene3d.showVectors });
      $('btn-vectors').classList.toggle('active', this.scene3d.showVectors);
    });

    $('btn-panels-toggle').addEventListener('click', () => {
      const left = $('panel-controls');
      const right = $('panel-telemetry');
      const collapsed = !left.classList.contains('collapsed-desktop');
      left.classList.toggle('collapsed-desktop', collapsed);
      right.classList.toggle('collapsed-desktop', collapsed);
      $('btn-panels-toggle').classList.toggle('active', !collapsed);
    });

    $('btn-mobile-controls').addEventListener('click', () => {
      $('panel-telemetry').classList.remove('open-mobile');
      $('panel-controls').classList.toggle('open-mobile');
    });
    $('btn-mobile-telemetry').addEventListener('click', () => {
      $('panel-controls').classList.remove('open-mobile');
      $('panel-telemetry').classList.toggle('open-mobile');
    });
    $('btn-close-controls').addEventListener('click', () => {
      $('panel-controls').classList.remove('open-mobile');
    });
    $('btn-close-telemetry').addEventListener('click', () => {
      $('panel-telemetry').classList.remove('open-mobile');
    });

    window.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.code === 'Space') {
        e.preventDefault();
        $('btn-launch').click();
      } else if (e.key === 'r' || e.key === 'R') {
        this.resetFlight();
      } else if (e.key === 'c' || e.key === 'C') {
        $('btn-cam').click();
      } else if (e.key === 'h' || e.key === 'H') {
        document.body.classList.toggle('mode-cinema');
      }
    });
  }

  async _onSpanChange(spanVal) {
    this._markFreeMode();
    const isModern = this.ac.material_key === 'carbon_fiber';
    this.ac.span_m = spanVal;
    this.ac.wing_area_m2 = estimateWingAreaForSpan(spanVal, isModern);
    this.ac.parasite_cds_m2 = estimateParasiteCdsForSpan(
      spanVal,
      isModern,
      this.ac.is_ornithopter
    );
    this._recalcTailIncidence();
    await this.scene3d.setAircraftModel(this.ac);
    this._refreshAndReset();
  }

  _recalcTailIncidence() {
    if (this.ac.tail_enabled && this.ac.tail_volume_vh > 0) {
      this.ac.tail_incidence_deg = solveTailIncidenceDeg(
        this.ac,
        this.ac.target_trim_alpha_deg ?? 6.0
      );
    } else {
      this.ac.tail_incidence_deg = 0.0;
    }
  }

  _markFreeMode() {
    if (this.activePresetKey !== 'free') {
      this.activePresetKey = 'free';
      document.querySelectorAll('[data-preset]').forEach((btn) => {
        btn.classList.toggle('active', btn.getAttribute('data-preset') === 'free');
      });
      $('active-preset-badge').textContent = 'SERBEST MOD';
    }
  }

  _refreshAndReset() {
    this._syncControlLabels();
    this.resetFlight();
  }

  async _setParamDirect(key, value) {
    if (key in this.ac) {
      this.ac[key] = value;
      await this.scene3d.setAircraftModel(this.ac);
    } else if (key in this.env) {
      this.env[key] = value;
      this.scene3d.buildTerrain(this.env);
    }
    this._syncControlsFromState();
    this.resetFlight();
  }

  setCinemaMode(enabled, opts = {}) {
    document.body.classList.toggle('mode-cinema', !!enabled);
    this.scene3d.setDisplayOptions({
      cinemaMode: !!enabled,
      showVectors: opts.showVectors ?? !enabled,
      showTrail: opts.showTrail ?? !enabled,
      showMarkers: opts.showMarkers ?? !enabled,
    });
    if (enabled && (!opts.keepCamera)) {
      this.setCameraMode('cinema');
    }
  }

  async selectPreset(key) {
    this.activePresetKey = key;
    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-preset') === key);
    });

    if (key === 'free') {
      $('active-preset-badge').textContent = 'SERBEST MOD';
      return;
    }

    const preset = PRESETS[key] || PRESETS.uccello_1505_original;
    this.ac = { ...preset };

    if (preset.env_override) {
      const ov = preset.env_override;
      this.env = createEnvironment(ov.env || 'il_regresso_200m', {
        headwind_ms: ov.headwind_ms ?? 0.0,
        ridge_lift_max_ms: ov.ridge_lift_max_ms ?? 0.0,
        thermal_w_ms: ov.thermal_w_ms ?? 0.0,
      });
    } else {
      this.env = createEnvironment('il_regresso_200m');
    }

    this.scene3d.buildTerrain(this.env);
    await this.scene3d.setAircraftModel(this.ac);
    this._syncControlsFromState();
    this.resetFlight();
    this.scene3d.setCameraMode(this.scene3d.cameraMode, this.state, this.env);
  }

  setTheme(theme) {
    this.scene3d.applyTheme(theme);
    document.body.classList.toggle('theme-blueprint', theme === 'blueprint');
    const txt = theme === 'blueprint' ? 'MOD · BLUEPRINT' : 'MOD · PARŞÖMEN';
    $('btn-theme').textContent = txt;
    const desk = $('btn-theme-desktop');
    if (desk) desk.textContent = txt;
  }

  setCameraMode(mode) {
    this.scene3d.setCameraMode(mode, this.state, this.env);
    const labels = {
      chase: 'KAM · TAKİP',
      cinema: 'KAM · SİNEMA',
      side: 'KAM · YAN 2D',
      orbit: 'KAM · SERBEST',
      overview: 'KAM · TEPE',
    };
    if ($('btn-cam')) $('btn-cam').textContent = labels[mode] || 'KAM · TAKİP';
  }

  _syncControlsFromState() {
    $('sel-env').value = this.env.id;
    $('rng-span').value = String(this.ac.span_m);
    $('rng-empty-mass').value = String(Math.min(85, this.ac.empty_mass_kg));
    $('rng-pilot-mass').value = String(this.ac.pilot_mass_kg);
    $('sel-material').value = this.ac.material_key;
    $('rng-camber').value = String(this.ac.camber_blend);
    $('rng-xcg').value = String(this.ac.x_cg_norm);
    $('rng-headwind').value = String(Math.round((this.env.headwind_ms || 0) * 3.6));
    $('rng-thermal').value = String(roundTo(this.env.thermal_w_ms || 0, 1));
    $('rng-ridge').value = String(roundTo(this.env.ridge_lift_max_ms || 0, 1));
    $('rng-density').value = String(roundTo(this.env.density_scale ?? 1.0, 2));
    $('rng-v0').value = String(this.ac.launch_speed_ms);
    $('rng-gamma0').value = String(this.ac.launch_gamma_deg);

    const tailBtn = $('btn-tail-toggle');
    tailBtn.classList.toggle('on', !!this.ac.tail_enabled);
    tailBtn.textContent = this.ac.tail_enabled
      ? `AÇIK · i_t ${this.ac.tail_incidence_deg.toFixed(2)}°`
      : 'KAPALI (Kuyruksuz)';

    $('active-preset-badge').textContent =
      this.activePresetKey === 'free'
        ? 'SERBEST MOD'
        : (this.ac.short_label || this.ac.id).toUpperCase();

    this._syncControlLabels();
  }

  _syncControlLabels() {
    const braccia = (this.ac.span_m / BRACCIO_FI_M).toFixed(1);
    $('val-span').textContent = `${this.ac.span_m.toFixed(1)} m (${braccia} br.)`;

    document.querySelectorAll('[data-span-tick]').forEach((btn) => {
      const tv = parseFloat(btn.getAttribute('data-span-tick'));
      btn.classList.toggle('active', Math.abs(tv - this.ac.span_m) < 0.15);
    });

    const totalKg = totalMassKg(this.ac);
    const libbre = Math.round(totalKg / LIBBRA_FI_KG);
    $('val-empty-mass').textContent = `${Math.round(this.ac.empty_mass_kg)} kg`;
    $('val-pilot-mass').textContent = `${Math.round(this.ac.pilot_mass_kg)} kg (Σ ${Math.round(totalKg)} kg ≈ ${libbre} libbre)`;

    const cb = this.ac.camber_blend;
    const cbLabel = cb < 0.2 ? 'Düz Zar' : cb > 0.75 ? 'Damla Profil' : 'Karma Profil';
    $('val-camber').textContent = `${cb.toFixed(2)} · ${cbLabel}`;

    const xcg = this.ac.x_cg_norm;
    $('val-xcg').textContent = `${xcg >= 0 ? '+' : ''}${xcg.toFixed(2)} c (${xcg < 0 ? 'Önde' : 'Arkada'})`;

    const hwKmh = Math.round((this.env.headwind_ms || 0) * 3.6);
    $('val-headwind').textContent = `${hwKmh} km/s (${(this.env.headwind_ms || 0).toFixed(1)} m/s)`;
    $('val-thermal').textContent = `${(this.env.thermal_w_ms || 0).toFixed(1)} m/s`;
    $('val-ridge').textContent = `${(this.env.ridge_lift_max_ms || 0).toFixed(1)} m/s`;
    $('val-density').textContent = `${(this.env.density_scale ?? 1.0).toFixed(2)}×`;
    $('val-v0').textContent = `${this.ac.launch_speed_ms.toFixed(1)} m/s (${(this.ac.launch_speed_ms * 3.6).toFixed(0)} km/s)`;
    $('val-gamma0').textContent = `${this.ac.launch_gamma_deg.toFixed(1)}°`;

    $('val-env-info').textContent = `Zirve ${this.env.launch_elevation_asl_m} m ASL · Gerçek düşüş Δh = ${this.env.launch_height_rel_m} m`;
  }

  resetFlight() {
    this.sim.running = false;
    this.sim.impacted = false;
    this.sim.t = 0.0;
    this.sim.acc = 0.0;
    this.sim.maxN = 0.0;
    this.sim.maxStressMpa = 0.0;
    this.sim.maxMRootNm = 0.0;
    this.sim.maxLd = 0.0;
    this.sim.avgLdSum = 0.0;
    this.sim.avgLdN = 0;
    this.sim.maxAgl = 4.0;
    this.sim.structuralFailure = false;
    this.sim.failureTimeS = null;
    this.sim.stressRatio = 0.0;
    this.sim.impact = null;

    this.state = createInitialState(this.ac, this.env, 4.0);
    this.lastAero = aeroForcesAndMoment(
      this.state[2],
      this.state[3],
      this.state[4],
      this.state[5],
      this.state[0],
      this.state[1],
      this.ac,
      this.env
    );

    this.scene3d.resetBreakupAndFlightFX();
    this.scene3d.clearTrail();
    this.scene3d.pushTrailPoint(this.state[0], this.state[1], 'normal');
    this.scene3d.updateAircraftPose(this.state, this.lastAero, this.ac, this.env, {
      t: 0,
      running: false,
      impacted: false,
      structuralFailure: false,
      stressRatio: 0,
      dtFrame: 0.016,
    });
    this.scene3d.setCameraMode(this.scene3d.cameraMode, this.state, this.env);

    $('btn-launch').textContent = '▶ FIRLAT';
    this._updateTelemetryDOM();
  }

  launch() {
    if (this.sim.impacted) this.resetFlight();
    this.autoLaunchRemaining = null;
    this.sim.running = true;
    $('btn-launch').textContent = '⏸ DURAKLAT';
  }

  pause() {
    this.sim.running = false;
    $('btn-launch').textContent = '▶ DEVAM';
  }

  _shouldSnapWingMidAir() {
    // Uzun menzilli otopilot eşik süzülmelerinde (Zoroastro 1000m / 2002 kalibrasyon) kanat
    // havada kopup tek kanatlı 1000 m uçuş artefaktı yaratmaz (?snap=1 ile zorlanabilir).
    if (this.urlCfg.forceSnap) return true;
    return !(this.ac.pitch_autopilot_gain > 0);
  }

  _shouldBreakupOnImpact(impact) {
    if (!impact) return false;
    const lvl = impact.diagnosis?.level;
    if (lvl === 'FRACTURE' || lvl === 'SEVERE_LD50' || lvl === 'FATAL') return true;
    if (impact.vertical_speed_ms > 4.5) return true;
    // Yapısal olarak aşırı zorlanmış ahşap iskelet sert inişte (ör. Zoroastro) parçalanır
    if (lvl === 'HARD' && this.sim.structuralFailure) return true;
    return false;
  }

  _advanceSingleRK4Step() {
    const { state: nextState, aero } = rk4Step(this.state, this.ac, this.env, DT_FIXED);
    this.sim.t += DT_FIXED;
    this.state = nextState;
    this.lastAero = aero;

    const [x, z, vx, vz] = nextState;
    const terr = terrainHeight(x, this.env);
    const agl = z - terr;
    if (agl > this.sim.maxAgl) this.sim.maxAgl = agl;

    const mat = MATERIALS[this.ac.material_key] || MATERIALS.spruce_1505;
    const weightN = totalMassKg(this.ac) * G;
    const allowableMpa = mat.mor_mpa * mat.knockdown_factor;

    const nWing = aero.lift / weightN;
    const mRoot = sparBendingMomentNm(nWing, weightN, this.ac.span_m);
    const stressMpa = sparBendingStressMpa(nWing, weightN, this.ac.span_m, mat);
    this.sim.stressRatio = stressMpa / Math.max(allowableMpa, 1e-6);

    if (Math.abs(nWing) > this.sim.maxN) this.sim.maxN = Math.abs(nWing);
    if (mRoot > this.sim.maxMRootNm) this.sim.maxMRootNm = mRoot;
    if (stressMpa > this.sim.maxStressMpa) this.sim.maxStressMpa = stressMpa;

    if (stressMpa > allowableMpa && !this.sim.structuralFailure) {
      this.sim.structuralFailure = true;
      this.sim.failureTimeS = roundTo(this.sim.t, 2);

      // Havada yapısal kanat kırılması anında sahne pozunu güncelleyip sağ kanadı kopar!
      if (this._shouldSnapWingMidAir()) {
        this.scene3d.updateAircraftPose(this.state, this.lastAero, this.ac, this.env, {
          t: this.sim.t,
          running: true,
          impacted: false,
          structuralFailure: true,
          stressRatio: this.sim.stressRatio,
          dtFrame: DT_FIXED,
        });
        this.scene3d.triggerMidAirWingSnap(this.state, this.ac, this.env, this.sim.t);
      }
    }

    if (aero.drag > 1e-3 && aero.lift > 0) {
      const ld = aero.lift / aero.drag;
      if (ld > this.sim.maxLd) this.sim.maxLd = ld;
      if (this.sim.t > 1.0) {
        this.sim.avgLdSum += ld;
        this.sim.avgLdN += 1;
      }
    }

    const trailStatus = this.sim.structuralFailure
      ? 'failed'
      : stressMpa > allowableMpa * 0.8
      ? 'warn'
      : 'normal';
    this.scene3d.pushTrailPoint(x, z, trailStatus);

    if (z <= terr || this.sim.t >= MAX_SIM_TIME_S) {
      this.sim.impacted = true;
      this.sim.running = false;
      const vTot = Math.hypot(vx, vz);
      const vVert = Math.abs(vz);
      const vHoriz = Math.abs(vx);
      const diag = classifyImpact(vTot, vz);
      this.sim.impact = {
        impact_speed_ms: roundTo(vTot, 2),
        impact_speed_kmh: roundTo(vTot * 3.6, 1),
        vertical_speed_ms: roundTo(vVert, 2),
        vertical_speed_kmh: roundTo(vVert * 3.6, 1),
        horizontal_speed_ms: roundTo(vHoriz, 2),
        horizontal_speed_kmh: roundTo(vHoriz * 3.6, 1),
        diagnosis: diag,
        flaresiz_notu: vVert <= 1.5 && vTot > 8.0,
      };

      // Çarpışma anında poz güncelle -> şiddetli çarpışmada 5-alt düğüm parçalanmasını başlat
      this.scene3d.updateAircraftPose(this.state, this.lastAero, this.ac, this.env, {
        t: this.sim.t,
        running: false,
        impacted: true,
        structuralFailure: this.sim.structuralFailure,
        stressRatio: this.sim.stressRatio,
        dtFrame: DT_FIXED,
      });

      if (this._shouldBreakupOnImpact(this.sim.impact)) {
        this.scene3d.triggerGroundImpactBreakup(
          this.state,
          this.ac,
          this.env,
          this.sim.t,
          this.sim.impact
        );
      } else {
        this.scene3d.emitSafeTouchdownDust(this.state, this.env);
      }

      $('btn-launch').textContent = '↻ TEKRAR';
    }
  }

  /**
   * Deterministik olarak belirli saniye boyunca sabit DT_FIXED adımı koşar (QA ve anlık inceleme).
   */
  stepDeterministic(seconds) {
    if (this.sim.impacted) this.resetFlight();
    this.sim.running = true;
    const steps = Math.ceil(seconds / DT_FIXED);
    for (let i = 0; i < steps && !this.sim.impacted; i++) {
      this._advanceSingleRK4Step();
      if (this.scene3d.debris.hasActiveDebris()) {
        this.scene3d.stepDebrisAndFX(DT_FIXED, this.env);
      }
    }
    this.scene3d.updateAircraftPose(this.state, this.lastAero, this.ac, this.env, {
      t: this.sim.t,
      running: !this.sim.impacted,
      impacted: this.sim.impacted,
      structuralFailure: this.sim.structuralFailure,
      stressRatio: this.sim.stressRatio,
      dtFrame: 0.016,
    });
    this.scene3d.setCameraMode(this.scene3d.cameraMode, this.state, this.env);
    this._updateTelemetryDOM();
    this.scene3d.render();
    return this.getSnapshot();
  }

  /**
   * Sinematik video kaydı için tam deterministik kare ilerletici (dtSec: örn. 1/30 s).
   * Hem autolaunch beklemesini, hem RK4 uçuşunu, hem 5-alt düğüm parçalanma fiziğini,
   * hem de sinema kamerasını tek karede kayıpsız yürütür.
   */
  stepCinemaFrame(dtSec = 1 / 30) {
    const frameDt = Math.min(Math.max(dtSec, 1 / 240), 0.1);

    if (this.autoLaunchRemaining !== null && !this.sim.running && !this.sim.impacted) {
      this.autoLaunchRemaining -= frameDt;
      if (this.autoLaunchRemaining <= 0) {
        this.autoLaunchRemaining = null;
        this.launch();
      }
    }

    if (this.sim.running && !this.sim.impacted) {
      this.sim.acc += frameDt * this.sim.timeScale;
      let stepsThisFrame = 0;
      const maxStepsPerFrame = 240;
      while (this.sim.acc >= DT_FIXED && !this.sim.impacted && stepsThisFrame < maxStepsPerFrame) {
        this._advanceSingleRK4Step();
        if (this.scene3d.debris.hasActiveDebris()) {
          this.scene3d.stepDebrisAndFX(DT_FIXED, this.env);
        }
        this.sim.acc -= DT_FIXED;
        stepsThisFrame += 1;
      }
      if (!this.scene3d.debris.hasActiveDebris()) {
        this.scene3d.stepDebrisAndFX(frameDt, this.env);
      }
      this._updateTelemetryDOM();
    } else {
      // Çarpışma sonrası parçalanma/sekme/yuvarlanma ve rüzgâr bayrağı akıcı devam eder
      this.scene3d.stepDebrisAndFX(frameDt, this.env);
    }

    this.scene3d.updateAircraftPose(this.state, this.lastAero, this.ac, this.env, {
      t: this.sim.t,
      running: this.sim.running,
      impacted: this.sim.impacted,
      structuralFailure: this.sim.structuralFailure,
      stressRatio: this.sim.stressRatio,
      dtFrame: frameDt,
    });
    this.scene3d.updateCamera(
      this.state,
      { running: this.sim.running, impacted: this.sim.impacted },
      this.ac,
      this.env,
      frameDt
    );
    this.scene3d.render();
    return this.getSnapshot();
  }

  _updateTelemetryDOM() {
    const [x, z, vx, vz, theta] = this.state;
    const aero = this.lastAero;
    const mat = MATERIALS[this.ac.material_key] || MATERIALS.spruce_1505;
    const weightN = totalMassKg(this.ac) * G;
    const allowableMpa = mat.mor_mpa * mat.knockdown_factor;

    const lw = aero ? aero.lift / weightN : 0;
    const instLd = aero && aero.drag > 1e-3 ? aero.lift / aero.drag : 0;
    const avgLd = this.sim.avgLdN > 0 ? this.sim.avgLdSum / this.sim.avgLdN : 0;
    const terr = terrainHeight(x, this.env);
    const agl = Math.max(0, z - terr);
    const speedKmh = Math.hypot(vx, vz) * 3.6;
    const thetaDeg = wrapPi(theta) * RAD2DEG;
    const alphaDeg = aero ? aero.alpha_deg : 0;

    $('tel-lw').textContent = `${lw.toFixed(2)} g`;
    $('tel-ld').textContent = `${instLd.toFixed(2)}`;
    $('tel-ld-sub').textContent = `Ort ${avgLd.toFixed(2)} · Maks ${this.sim.maxLd.toFixed(2)}`;
    $('tel-time').textContent = `${this.sim.t.toFixed(2)} s`;
    $('tel-range').textContent = `${x.toFixed(1)} m`;
    $('tel-agl').textContent = `${agl.toFixed(1)} m`;
    $('tel-speed').textContent = `${speedKmh.toFixed(1)} km/s`;
    $('tel-angles').textContent = `θ ${thetaDeg.toFixed(1)}° · α ${alphaDeg.toFixed(1)}°`;

    $('mob-time').textContent = `${this.sim.t.toFixed(1)}s`;
    $('mob-range').textContent = `${x.toFixed(0)} m`;
    $('mob-ld').textContent = avgLd > 0 ? avgLd.toFixed(1) : instLd.toFixed(1);
    $('mob-status').textContent = this.sim.impact
      ? this.sim.impact.diagnosis.level
      : this.sim.structuralFailure
      ? 'KIRILDI'
      : this.sim.running || this.sim.t > 0
      ? 'UÇUŞTA'
      : 'HAZIR';

    const ws = weightN / this.ac.wing_area_m2;
    const vStall = computeStallSpeedKmh(this.ac, this.env);
    const kn = staticMarginEstimate(this.ac);

    $('tel-ws').textContent = `${ws.toFixed(1)} N/m² (AR ${aspectRatio(this.ac).toFixed(2)})`;
    $('tel-vstall').textContent = `${vStall.toFixed(1)} km/s`;

    const knEl = $('tel-kn');
    knEl.textContent = `${kn >= 0 ? '+' : ''}${kn.toFixed(3)} · ${kn > 0 ? 'KARARLI' : 'KARARSIZ'}`;
    knEl.className = `status-badge ${kn > 0 ? 'badge-ok' : 'badge-danger'}`;

    const mRoot1g = sparBendingMomentNm(1.0, weightN, this.ac.span_m);
    const stress1g = sparBendingStressMpa(1.0, weightN, this.ac.span_m, mat);
    const sf1g = allowableMpa / Math.max(stress1g, 1e-6);
    const sfPeak =
      this.sim.maxStressMpa > 0
        ? allowableMpa / Math.max(this.sim.maxStressMpa, 1e-6)
        : sf1g;

    $('tel-mroot').textContent = `${Math.round(mRoot1g)} Nm (1g)`;
    $('tel-sf').textContent = `1g: ${sf1g.toFixed(2)} · Pik: ${sfPeak.toFixed(2)}`;

    const structBadge = $('tel-struct-status');
    if (this.sim.structuralFailure) {
      structBadge.textContent = `YAPISAL KIRILMA (t = ${this.sim.failureTimeS} s)`;
      structBadge.className = 'status-badge badge-danger';
    } else if (sf1g < 1.0) {
      structBadge.textContent = `1g DİREK YETERSİZ (SF ${sf1g.toFixed(2)})`;
      structBadge.className = 'status-badge badge-warn';
    } else {
      structBadge.textContent = `SAĞLAM (${mat.short_label})`;
      structBadge.className = 'status-badge badge-ok';
    }

    const impactCard = $('card-impact');
    impactCard.className = 'tel-card impact-card';
    if (this.sim.impact) {
      const imp = this.sim.impact;
      impactCard.classList.add(`level-${imp.diagnosis.level}`);
      $('tel-imp-badge').textContent = imp.diagnosis.level;
      $('tel-imp-badge').className = `status-badge ${
        imp.diagnosis.level === 'SAFE'
          ? 'badge-ok'
          : imp.diagnosis.level === 'HARD'
          ? 'badge-warn'
          : 'badge-danger'
      }`;
      $('tel-imp-total').textContent = `${imp.impact_speed_kmh} km/s (${imp.impact_speed_ms} m/s)`;
      $('tel-imp-vert').textContent = `${imp.vertical_speed_ms} m/s (${imp.vertical_speed_kmh} km/s)`;
      $('tel-imp-horiz').textContent = `${imp.horizontal_speed_ms} m/s (${imp.horizontal_speed_kmh} km/s)`;
      $('tel-imp-label').textContent = imp.diagnosis.label_tr;

      const flareEl = $('tel-flare-note');
      if (imp.flaresiz_notu) {
        flareEl.classList.remove('hidden');
        flareEl.textContent =
          'Flaresiz temas notu: Dikey çöküş hızı yalnızca ' +
          `${imp.vertical_speed_ms} m/s — tam dengeli süzülme! Otomatik etiket, pilot son anda burun kaldırmadan (flare) yatay hızla yere dokunduğu için oluşur.`;
      } else {
        flareEl.classList.add('hidden');
      }
    } else {
      $('tel-imp-badge').textContent = this.sim.running ? 'UÇUŞTA' : 'RAMPADA';
      $('tel-imp-badge').className = 'status-badge badge-neutral';
      $('tel-imp-total').textContent = '—';
      $('tel-imp-vert').textContent = `${Math.abs(vz).toFixed(2)} m/s (anlık)`;
      $('tel-imp-horiz').textContent = `${Math.abs(vx).toFixed(2)} m/s (anlık)`;
      $('tel-imp-label').textContent = 'Yere temas bekleniyor (flaresiz ham hız ölçülür).';
      $('tel-flare-note').classList.add('hidden');
    }

    const ornCard = $('card-ornithopter');
    if (this.ac.is_ornithopter) {
      ornCard.classList.remove('hidden');
      const op = ornithopterPowerCheck(this.ac, this.env);
      $('tel-orn-pmuscle').textContent = `${op.required_muscle_power_w.toFixed(0)} W (aero ${op.required_aero_power_w.toFixed(0)} W)`;
      $('tel-orn-ratio').textContent = `${op.deficit_vs_300w_ratio}× (300 W) · ${op.deficit_vs_900w_peak_ratio}× (900 W pik)`;
      $('tel-orn-hover').textContent = `${op.hover_muscle_power_w.toFixed(0)} W (${op.hover_ratio_vs_300w}×)`;
    } else {
      ornCard.classList.add('hidden');
    }

    const cost = computeCostAndCraft(this.ac);
    $('tel-craft-hours').textContent = `~${cost.craft_hours_est} saat`;
    $('tel-rel-cost').textContent = `${cost.rel_cost_label} (Modern Karbon = 1x)`;
    $('tel-cost-anchor').textContent = cost.anchor_tr;
    $('cost-pill-modern').classList.toggle('highlight', cost.cost_scale_id === 'modern_carbon');
    $('cost-pill-1505').classList.toggle('highlight', cost.cost_scale_id === 'museum_1505');
  }

  getPerformanceStats() {
    const info = this.scene3d.renderer.info;
    const avgMs =
      this._fpsSamples.length > 0
        ? this._fpsSamples.reduce((a, b) => a + b, 0) / this._fpsSamples.length
        : 16.6;
    return {
      drawCalls: info.render.calls,
      triangles: info.render.triangles,
      geometries: info.memory.geometries,
      textures: info.memory.textures,
      avgFrameMs: roundTo(avgMs, 2),
      estFps: roundTo(1000 / Math.max(avgMs, 1), 1),
    };
  }

  getSnapshot() {
    const [x, z, vx, vz, theta] = this.state;
    return {
      preset: this.activePresetKey,
      cinemaMode: document.body.classList.contains('mode-cinema'),
      modelKey: this.scene3d.activeModelKey,
      loadedModels: Object.keys(this.scene3d.modelStats),
      modelStats: this.scene3d.modelStats,
      catalogCount: Object.keys(MODEL_CATALOG).length,
      theme: this.scene3d.theme,
      cameraMode: this.scene3d.cameraMode,
      t: roundTo(this.sim.t, 2),
      x: roundTo(x, 1),
      z: roundTo(z, 1),
      speed_kmh: roundTo(Math.hypot(vx, vz) * 3.6, 1),
      theta_deg: roundTo(wrapPi(theta) * RAD2DEG, 1),
      running: this.sim.running,
      impacted: this.sim.impacted,
      structuralFailure: this.sim.structuralFailure,
      failureTimeS: this.sim.failureTimeS,
      maxLd: roundTo(this.sim.maxLd, 2),
      avgLd: this.sim.avgLdN > 0 ? roundTo(this.sim.avgLdSum / this.sim.avgLdN, 2) : 0,
      staticMarginKn: staticMarginEstimate(this.ac),
      impact: this.sim.impact,
      debris: this.scene3d.debris.getReport(),
      cost: computeCostAndCraft(this.ac),
    };
  }

  _animate() {
    requestAnimationFrame(() => this._animate());

    const now = performance.now();
    const rawDtMs = now - this.lastFrameMs;
    const frameDt = Math.min(rawDtMs / 1000.0, 0.05);
    this.lastFrameMs = now;

    if (rawDtMs > 0 && rawDtMs < 500) {
      this._fpsSamples.push(rawDtMs);
      if (this._fpsSamples.length > 60) this._fpsSamples.shift();
    }

    this.stepCinemaFrame(frameDt);
    this._frameCount += 1;
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new SimulatorApp();
});
