#!/usr/bin/env node
/**
 * Deterministik Fizik Doğrulama & results.json Üretici (Node.js)
 *
 * Web simülatörüyle birebir aynı js/physics-core.js çekirdeğini çalıştırır,
 * physics-spec.md §5.1–§5.5 tablolarındaki 4 zorunlu deneme + 2002 kalibrasyonu +
 * post-stall / NaN / dt yakınsama testlerini üretir ve <= %0.5 uyumu doğrular.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  BRACCIO_FI_M,
  BRACCIO_MI_M,
  DT_FIXED,
  LIBBRA_FI_KG,
  airfoilSectionParams,
  buildPresets,
  createEnvironment,
  roundTo,
  simulate,
  solveTailIncidenceDeg,
  viternaCorriganClCd,
} from './js/physics-core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RESULTS_PATH = path.resolve(
  __dirname,
  '../../../content/il-grande-uccello/experiments/results.json'
);

const DEG2RAD = Math.PI / 180.0;

function runCalibration2002() {
  const calmSussex = createEnvironment('high_and_over_60m', {
    name: 'High and Over (Sakin hava, saf L/D ölçümü, Δh=60 m)',
  });
  const ridgeSussex = createEnvironment('high_and_over_60m', {
    name: 'High and Over (Sussex, kalibrasyon yamacı Δh=60 m)',
    headwind_ms: 6.5,
    ridge_lift_max_ms: 2.6,
  });

  const tailless = {
    id: 'replica_2002_tailless',
    label: '2002 Replika — (a) Kuyruksuz (burun dalışı / pitch instability)',
    span_m: 9.1,
    wing_area_m2: 18.5,
    empty_mass_kg: 35.0,
    pilot_mass_kg: 62.0,
    camber_blend: 0.22,
    tail_enabled: false,
    tail_volume_vh: 0.0,
    tail_incidence_deg: 0.0,
    x_cg_norm: 0.03,
    parasite_cds_m2: 0.52,
    material_key: 'poplar_bamboo_2002',
    launch_speed_ms: 7.0,
    launch_pitch_deg: 1.0,
    launch_gamma_deg: -4.0,
    pitch_autopilot_gain: 0.0,
    target_trim_alpha_deg: 6.2,
  };

  const tailed = {
    id: 'replica_2002_tailed',
    label: '2002 Replika — (b) Kuyruklu (kararlı süzülme, kara kavak/bambu/keten)',
    span_m: 9.1,
    wing_area_m2: 18.5,
    empty_mass_kg: 35.0,
    pilot_mass_kg: 62.0,
    camber_blend: 0.22,
    tail_enabled: true,
    tail_volume_vh: 0.35,
    tail_incidence_deg: 0.0,
    x_cg_norm: -0.06,
    parasite_cds_m2: 0.52,
    material_key: 'poplar_bamboo_2002',
    launch_speed_ms: 8.5,
    launch_pitch_deg: 1.5,
    launch_gamma_deg: -4.5,
    pitch_autopilot_gain: 0.06,
    target_trim_alpha_deg: 6.2,
  };
  tailed.tail_incidence_deg = solveTailIncidenceDeg(tailed, tailed.target_trim_alpha_deg);

  const tailedRect = {
    ...tailed,
    id: 'replica_2002_tailed_rect',
    wing_area_m2: 21.84,
  };

  return {
    note: 'Birincil kaynaklarda dogrulanmamis süre iddialari kalibrasyon hedefi degildir; bu test kuyruksuz burun dalisi ile kuyruk eklendikten sonraki kararli suzulmeyi dogrular.',
    tailed_analytical_i_t_deg: tailed.tail_incidence_deg,
    tailless_calm: simulate(tailless, calmSussex, { max_time_s: 400.0 }),
    tailed_calm: simulate(tailed, calmSussex, { max_time_s: 400.0 }),
    tailed_ridge_approx: simulate(tailed, ridgeSussex, { max_time_s: 400.0 }),
    tailed_rect_area_sensitivity: simulate(tailedRect, calmSussex, { max_time_s: 400.0 }),
  };
}

function runZoroastroThresholds(presets) {
  const acOrig = presets.uccello_1505_original;
  const acOpt = {
    ...acOrig,
    id: 'uccello_1505_11_7m_opt_trim',
    label: '1505 Orijinal (11.7 m, 136 kg, iyimser ağırlık kaydırma)',
    x_cg_norm: -0.05,
    pitch_autopilot_gain: 0.08,
    target_trim_alpha_deg: 6.5,
  };
  const acLightOpt = {
    ...acOpt,
    id: 'uccello_1505_11_7m_95kg',
    label: '1505 Hafifletilmiş (11.7 m, 95 kg, iyimser trim)',
    empty_mass_kg: 30.0,
    pilot_mass_kg: 65.0,
  };

  const envKeys = ['il_regresso_200m', 'cave_di_maiano_124m', 'arno_plain_363m'];
  const out = {};

  for (const ek of envKeys) {
    const baseEnv = createEnvironment(ek);
    const calmTailless = simulate(acOrig, baseEnv, { max_time_s: 400.0 });
    const calmTrimmed = simulate(acOpt, baseEnv, { max_time_s: 400.0 });

    let foundWithRidge = null;
    for (let tw10 = 0; tw10 <= 50; tw10 += 2) {
      const tw = tw10 / 10.0;
      const envTest = createEnvironment(ek, {
        headwind_ms: 5.0,
        ridge_lift_max_ms: 2.0,
        thermal_w_ms: tw,
      });
      const res = simulate(acOpt, envTest, { max_time_s: 400.0 });
      if (res.range_m >= 1000.0) {
        foundWithRidge = {
          headwind_ms: 5.0,
          headwind_kmh: 18.0,
          ridge_lift_max_ms: 2.0,
          thermal_w_ms: tw,
          result: res,
        };
        break;
      }
    }

    let foundThermalOnly = null;
    for (let tw10 = 0; tw10 <= 50; tw10 += 2) {
      const tw = tw10 / 10.0;
      const envTest = createEnvironment(ek, {
        thermal_w_ms: tw,
        thermal_center_x_m: 400.0,
        thermal_radius_m: 220.0,
      });
      const res = simulate(acOpt, envTest, { max_time_s: 400.0 });
      if (res.range_m >= 1000.0) {
        foundThermalOnly = {
          headwind_ms: 0.0,
          ridge_lift_max_ms: 0.0,
          thermal_w_ms: tw,
          result: res,
        };
        break;
      }
    }

    let foundLight = null;
    for (let tw10 = 0; tw10 <= 50; tw10 += 2) {
      const tw = tw10 / 10.0;
      const envTest = createEnvironment(ek, {
        headwind_ms: 5.0,
        ridge_lift_max_ms: 2.0,
        thermal_w_ms: tw,
      });
      const res = simulate(acLightOpt, envTest, { max_time_s: 400.0 });
      if (res.range_m >= 1000.0) {
        foundLight = {
          headwind_ms: 5.0,
          ridge_lift_max_ms: 2.0,
          thermal_w_ms: tw,
          result: res,
        };
        break;
      }
    }

    out[ek] = {
      delta_h_m: baseEnv.launch_height_rel_m,
      required_geometric_ld_for_1000m: roundTo(1000.0 / baseEnv.launch_height_rel_m, 2),
      calm_tailless_1505: calmTailless,
      calm_trimmed_1505: calmTrimmed,
      threshold_136kg_with_ridge: foundWithRidge,
      threshold_136kg_thermal_only: foundThermalOnly,
      threshold_95kg_with_ridge: foundLight,
    };
  }
  return out;
}

function runEdgeTests(presets) {
  let polarSamples = 0;
  let nanCount = 0;
  let maxAbsCl = 0.0;
  let maxCd = 0.0;

  for (const cb of [0.0, 0.5, 1.0]) {
    const p = airfoilSectionParams(cb);
    for (let deg = -90; deg <= 90; deg += 1) {
      const { cl, cd } = viternaCorriganClCd(deg * DEG2RAD, 6.0, p);
      polarSamples += 1;
      if (!Number.isFinite(cl) || !Number.isFinite(cd)) {
        nanCount += 1;
      } else {
        if (Math.abs(cl) > maxAbsCl) maxAbsCl = Math.abs(cl);
        if (cd > maxCd) maxCd = cd;
      }
    }
  }

  let fullCircleSamples = 0;
  let fullCircleNans = 0;
  for (const cb of [0.0, 1.0]) {
    const p = airfoilSectionParams(cb);
    for (let deg = -180; deg <= 180; deg += 2) {
      const { cl, cd } = viternaCorriganClCd(deg * DEG2RAD, 6.0, p);
      fullCircleSamples += 1;
      if (!Number.isFinite(cl) || !Number.isFinite(cd)) {
        fullCircleNans += 1;
      }
    }
  }

  let rk4Runs = 0;
  let rk4Nans = 0;
  const baseAc = presets.uccello_1505_original;
  for (const hwKmh of [0, 18, 36, 50]) {
    for (const twMs of [0.0, 2.5, 5.0]) {
      for (const spanM of [7.0, 11.7, 14.0]) {
        for (const tailOn of [false, true]) {
          const ac = {
            ...baseAc,
            span_m: spanM,
            wing_area_m2: spanM * 1.9,
            tail_enabled: tailOn,
            tail_volume_vh: tailOn ? 0.35 : 0.0,
            tail_incidence_deg: tailOn ? -3.0 : 0.0,
            x_cg_norm: tailOn ? -0.08 : 0.05,
          };
          const env = createEnvironment('il_regresso_200m', {
            name: 'edge',
            headwind_ms: hwKmh / 3.6,
            thermal_w_ms: twMs,
          });
          const res = simulate(ac, env, { max_time_s: 90.0 });
          rk4Runs += 1;
          if (res.non_finite) rk4Nans += 1;
        }
      }
    }
  }

  return {
    polar_samples_m90_p90: polarSamples,
    polar_nan_inf_count: nanCount,
    full_circle_samples: fullCircleSamples,
    full_circle_nan_inf_count: fullCircleNans,
    max_abs_cl: roundTo(maxAbsCl, 3),
    max_cd: roundTo(maxCd, 3),
    rk4_grid_runs: rk4Runs,
    rk4_grid_nan_inf_count: rk4Nans,
  };
}

function runDtConvergence(presets) {
  const ac = presets.modern_carbon_2026;
  const env = createEnvironment('il_regresso_200m');
  const runs = {};
  for (const denom of [60, 120, 240]) {
    const res = simulate(ac, env, { dt: 1.0 / denom, max_time_s: 400.0 });
    runs[`1/${denom}s`] = {
      flight_time_s: res.flight_time_s,
      range_m: res.range_m,
      avg_ld: res.avg_ld,
      impact_speed_ms: res.impact ? res.impact.impact_speed_ms : null,
      vertical_speed_ms: res.impact ? res.impact.vertical_speed_ms : null,
    };
  }
  return runs;
}

function checkSpecAgreement(payload) {
  // physics-spec.md §5.1–§5.5 referans değerleri (<= %0.5 eşik kontrolü)
  const checks = [
    ['1487 flight_time_s', payload.experiments_primary_200m.ornithopter_1487.flight_time_s, 1.58],
    ['1487 range_m', payload.experiments_primary_200m.ornithopter_1487.range_m, 7.8],
    ['1487 impact_kmh', payload.experiments_primary_200m.ornithopter_1487.impact.impact_speed_kmh, 37.4],
    ['1487 P_muscle', payload.experiments_primary_200m.ornithopter_1487.ornithopter_power.required_muscle_power_w, 3836.6],
    ['1487 deficit_300w', payload.experiments_primary_200m.ornithopter_1487.ornithopter_power.deficit_vs_300w_ratio, 12.79],

    ['1505_7m flight_time_s', payload.experiments_primary_200m.uccello_1505_7m.flight_time_s, 1.91],
    ['1505_7m range_m', payload.experiments_primary_200m.uccello_1505_7m.range_m, 14.2],
    ['1505_7m impact_kmh', payload.experiments_primary_200m.uccello_1505_7m.impact.impact_speed_kmh, 49.1],

    ['1505_11.7m flight_time_s', payload.experiments_primary_200m.uccello_1505_original.flight_time_s, 2.56],
    ['1505_11.7m range_m', payload.experiments_primary_200m.uccello_1505_original.range_m, 19.8],
    ['1505_11.7m failure_t', payload.experiments_primary_200m.uccello_1505_original.failure_time_s, 1.67],
    ['1505_11.7m impact_kmh', payload.experiments_primary_200m.uccello_1505_original.impact.impact_speed_kmh, 52.9],

    ['1505_14m flight_time_s', payload.experiments_primary_200m.uccello_1505_14m.flight_time_s, 3.48],
    ['1505_14m range_m', payload.experiments_primary_200m.uccello_1505_14m.range_m, 31.0],
    ['1505_14m failure_t', payload.experiments_primary_200m.uccello_1505_14m.failure_time_s, 0.97],

    ['1505_17.5m flight_time_s', payload.experiments_primary_200m.uccello_1505_17_5m_nibbio.flight_time_s, 4.85],
    ['1505_17.5m range_m', payload.experiments_primary_200m.uccello_1505_17_5m_nibbio.range_m, 48.8],
    ['1505_17.5m impact_kmh', payload.experiments_primary_200m.uccello_1505_17_5m_nibbio.impact.impact_speed_kmh, 70.5],

    ['2026_200m flight_time_s', payload.experiments_primary_200m.modern_carbon_2026.flight_time_s, 205.27],
    ['2026_200m range_m', payload.experiments_primary_200m.modern_carbon_2026.range_m, 2355.7],
    ['2026_200m avg_ld', payload.experiments_primary_200m.modern_carbon_2026.avg_ld, 11.68],
    ['2026_200m v_vert', payload.experiments_primary_200m.modern_carbon_2026.impact.vertical_speed_ms, 0.98],
    ['2026_124m range_m', payload.modern_by_env.cave_di_maiano_124m.range_m, 1466.5],
    ['2026_363m range_m', payload.modern_by_env.arno_plain_363m.range_m, 4262.9],

    ['Zoroastro_200m thermal', payload.zoroastro_thresholds.il_regresso_200m.threshold_136kg_with_ridge.thermal_w_ms, 2.4],
    ['Zoroastro_200m range', payload.zoroastro_thresholds.il_regresso_200m.threshold_136kg_with_ridge.result.range_m, 1021.2],
    ['Zoroastro_124m thermal', payload.zoroastro_thresholds.cave_di_maiano_124m.threshold_136kg_with_ridge.thermal_w_ms, 4.4],
    ['Zoroastro_124m range', payload.zoroastro_thresholds.cave_di_maiano_124m.threshold_136kg_with_ridge.result.range_m, 1012.4],

    ['2002_tailless range_m', payload.calibration_2002.tailless_calm.range_m, 13.8],
    ['2002_tailed_ridge range_m', payload.calibration_2002.tailed_ridge_approx.range_m, 263.6],
    ['2002_tailed_ridge max_agl', payload.calibration_2002.tailed_ridge_approx.max_agl_m, 22.3],
    ['2002_tailed_ridge time_s', payload.calibration_2002.tailed_ridge_approx.flight_time_s, 38.37],
  ];

  const report = [];
  let maxRelErrPct = 0.0;
  let allPass = true;
  for (const [name, actual, expected] of checks) {
    const absErr = Math.abs(actual - expected);
    const relErrPct = expected === 0 ? absErr * 100 : (absErr / Math.abs(expected)) * 100;
    const pass = relErrPct <= 0.5;
    if (!pass) allPass = false;
    if (relErrPct > maxRelErrPct) maxRelErrPct = relErrPct;
    report.push({ name, actual, expected, rel_err_pct: roundTo(relErrPct, 4), pass });
  }
  return { all_pass: allPass, max_rel_err_pct: roundTo(maxRelErrPct, 4), count: checks.length, checks: report };
}

function main() {
  const presets = buildPresets();
  const primaryEnv = createEnvironment('il_regresso_200m');

  const primaryKeys = [
    'ornithopter_1487',
    'uccello_1505_7m',
    'uccello_1505_original',
    'uccello_1505_14m',
    'uccello_1505_17_5m_nibbio',
    'uccello_1505_17_5m_scaled',
    'modern_carbon_2026',
  ];

  const experimentsPrimary200m = {};
  for (const k of primaryKeys) {
    experimentsPrimary200m[k] = simulate(presets[k], primaryEnv, { max_time_s: 400.0 });
  }

  // Zoroastro 1506 preset direct run (primary 200m + override winds)
  const zoroAc = presets.zoroastro_1506_legend;
  const zoroEnv = createEnvironment(zoroAc.env_override.env, {
    headwind_ms: zoroAc.env_override.headwind_ms,
    ridge_lift_max_ms: zoroAc.env_override.ridge_lift_max_ms,
    thermal_w_ms: zoroAc.env_override.thermal_w_ms,
  });
  const zoroastroPresetRun = simulate(zoroAc, zoroEnv, { max_time_s: 400.0 });

  // Modern carbon across all 3 Monte Ceceri profiles
  const modernByEnv = {};
  for (const ek of ['il_regresso_200m', 'cave_di_maiano_124m', 'arno_plain_363m']) {
    modernByEnv[ek] = simulate(presets.modern_carbon_2026, createEnvironment(ek), { max_time_s: 400.0 });
  }

  // Bamboo/reed spar check
  const bambooComp = {};
  for (const k of ['uccello_1505_original', 'uccello_1505_14m', 'uccello_1505_17_5m_nibbio']) {
    bambooComp[k] = simulate({ ...presets[k], material_key: 'bamboo_reed' }, primaryEnv, { max_time_s: 400.0 });
  }

  const calibration2002 = runCalibration2002();
  const zoroastroThresholds = runZoroastroThresholds(presets);
  const edgeTests = runEdgeTests(presets);
  const dtConvergence = runDtConvergence(presets);

  const mBase1g = experimentsPrimary200m.uccello_1505_original.m_root_1g_nm;
  const spanMomentRatios = {
    uccello_1505_7m: roundTo(experimentsPrimary200m.uccello_1505_7m.m_root_1g_nm / mBase1g, 2),
    uccello_1505_original: roundTo(experimentsPrimary200m.uccello_1505_original.m_root_1g_nm / mBase1g, 2),
    uccello_1505_14m: roundTo(experimentsPrimary200m.uccello_1505_14m.m_root_1g_nm / mBase1g, 2),
    uccello_1505_17_5m_nibbio: roundTo(experimentsPrimary200m.uccello_1505_17_5m_nibbio.m_root_1g_nm / mBase1g, 2),
    uccello_1505_17_5m_scaled: roundTo(experimentsPrimary200m.uccello_1505_17_5m_scaled.m_root_1g_nm / mBase1g, 2),
  };

  const payload = {
    schema_version: '1.0',
    generated_at: new Date().toISOString(),
    engine: 'aertas.com/experiments/1505/js/physics-core.js (3-DOF RK4, dt=1/120 s)',
    cost_scale_policy: 'Secenek B (1x = modern karbon replika: 1/400x maket, 1x modern, ~5-6x 1505 muze; sifir para birimi)',
    units: {
      braccio_fi_m: BRACCIO_FI_M,
      braccio_mi_m: BRACCIO_MI_M,
      libbra_fi_kg: LIBBRA_FI_KG,
      dt_fixed_s: DT_FIXED,
    },
    experiments_primary_200m: experimentsPrimary200m,
    zoroastro_preset_run: zoroastroPresetRun,
    modern_by_env: modernByEnv,
    bamboo_reed_comparison_200m: bambooComp,
    span_moment_ratios_1g_vs_11_7m: spanMomentRatios,
    calibration_2002: calibration2002,
    zoroastro_thresholds: zoroastroThresholds,
    edge_tests: edgeTests,
    dt_convergence: dtConvergence,
  };

  const specAgreement = checkSpecAgreement(payload);
  payload.spec_agreement = {
    all_pass: specAgreement.all_pass,
    threshold_pct: 0.5,
    max_rel_err_pct: specAgreement.max_rel_err_pct,
    verified_metrics_count: specAgreement.count,
  };

  // Kırmızı çizgi kontrolü: TL / USD / $ / ₺ / "17 sn" sızıntı taraması
  const serialized = JSON.stringify(payload, null, 2);
  const forbidden = [/\bTL\b/, /\bUSD\b/, /\$[0-9]/, /₺/, /17\s*sn/i, /17\s*saniye/i];
  for (const re of forbidden) {
    if (re.test(serialized)) {
      console.error(`HATA: Yasak ifade tespit edildi: ${re}`);
      process.exit(1);
    }
  }

  fs.mkdirSync(path.dirname(RESULTS_PATH), { recursive: true });
  fs.writeFileSync(RESULTS_PATH, serialized + '\n', 'utf8');

  console.log(`=== physics-core.js Node.js Doğrulama Özeti ===`);
  console.log(`Yazıldı: ${RESULTS_PATH}`);
  console.log(`Spec uyumu (<= %0.5): ${specAgreement.all_pass ? 'PASS' : 'FAIL'} (${specAgreement.count} metrik, maks bağıl fark: %${specAgreement.max_rel_err_pct})`);
  console.log(`Edge & NaN testleri: polar[-90..90]=${edgeTests.polar_nan_inf_count}/${edgeTests.polar_samples_m90_p90}, full[-180..180]=${edgeTests.full_circle_nan_inf_count}/${edgeTests.full_circle_samples}, rk4_grid=${edgeTests.rk4_grid_nan_inf_count}/${edgeTests.rk4_grid_runs}`);
  console.log(`dt yakınsama: 1/60=${dtConvergence['1/60s'].range_m} m, 1/120=${dtConvergence['1/120s'].range_m} m, 1/240=${dtConvergence['1/240s'].range_m} m`);

  if (!specAgreement.all_pass) {
    for (const c of specAgreement.checks.filter((x) => !x.pass)) {
      console.error(`  FAIL: ${c.name} actual=${c.actual} expected=${c.expected} err=${c.rel_err_pct}%`);
    }
    process.exit(1);
  }
  if (
    edgeTests.polar_nan_inf_count !== 0 ||
    edgeTests.full_circle_nan_inf_count !== 0 ||
    edgeTests.rk4_grid_nan_inf_count !== 0
  ) {
    console.error('HATA: NaN/Inf tespit edildi!');
    process.exit(1);
  }
}

main();
