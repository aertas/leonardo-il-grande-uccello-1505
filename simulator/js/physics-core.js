/**
 * Il Grande Uccello (1505) — Ortak 3-DOF Uçuş Fiziği Çekirdeği (Pure ES Module)
 *
 * Tek Kaynak Şartname: content/il-grande-uccello/sources/physics-spec.md (§1–§8)
 * Hem tarayıcı (Three.js aertas.com/experiments/1505/) hem Node.js (results.json)
 * birebir aynı sabit adımlı RK4 (dt = 1/120 s) çekirdeğini çalıştırır (ADR-004).
 *
 * Kırmızı çizgiler:
 * - Para birimi rakamı kesinlikle üretilmez (yalnızca Seçenek B göreli maliyet endeksi).
 * - 2002 replikasında doğrulanmamış süre hedefleri kullanılmaz.
 */

export const G = 9.80665;
export const RHO_SL = 1.225;          // ISA deniz seviyesi yoğunluğu (kg/m³)
export const DT_FIXED = 1.0 / 120.0;  // Sabit RK4 zaman adımı (s)

// Doğrulanmış tarihsel birimler (verified-facts.md §3)
export const BRACCIO_FI_M = 0.5836;   // Floransa braccio da panno
export const BRACCIO_MI_M = 0.5949;   // Milano braccio (Ms. B dönemi)
export const LIBBRA_FI_KG = 0.33954;  // Floransa libbra (400 lb ≈ 135.8 kg)

const DEG2RAD = Math.PI / 180.0;
const RAD2DEG = 180.0 / Math.PI;

export function roundTo(val, decimals = 2) {
  const f = 10 ** decimals;
  return Math.round((val + Number.EPSILON) * f) / f;
}

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Python tarzı matematiksel modülo ile [-π, +π) sarma.
 */
export function wrapPi(angleRad) {
  const twoPi = 2.0 * Math.PI;
  return ((((angleRad + Math.PI) % twoPi) + twoPi) % twoPi) - Math.PI;
}

// ---------------------------------------------------------------------------
// §4 Malzeme Katsayı Tablosu
// ---------------------------------------------------------------------------

export const MATERIALS = Object.freeze({
  spruce_1505: Object.freeze({
    key: 'spruce_1505',
    name: 'Köknar / Ladin (Picea abies, 1505)',
    short_label: 'Köknar (1505)',
    density_kg_m3: 430.0,
    modulus_e_gpa: 11.5,
    mor_mpa: 68.0,
    knockdown_factor: 0.65,
    spar_od_m: 0.068,
    spar_id_m: 0.0,
  }),
  bamboo_reed: Object.freeze({
    key: 'bamboo_reed',
    name: 'Doğal Kamış / Bambu Boru',
    short_label: 'Kamış / Bambu',
    density_kg_m3: 600.0,
    modulus_e_gpa: 17.0,
    mor_mpa: 95.0,
    knockdown_factor: 0.60,
    spar_od_m: 0.060,
    spar_id_m: 0.044,
  }),
  poplar_bamboo_2002: Object.freeze({
    key: 'poplar_bamboo_2002',
    name: 'Kara Kavak + Bambu (2002 Replika)',
    short_label: 'Kara Kavak + Bambu (2002)',
    density_kg_m3: 450.0,
    modulus_e_gpa: 10.0,
    mor_mpa: 62.0,
    knockdown_factor: 0.72,
    spar_od_m: 0.060,
    spar_id_m: 0.0,
  }),
  carbon_fiber: Object.freeze({
    key: 'carbon_fiber',
    name: 'Karbon Fiber Boru (Standart Modül)',
    short_label: 'Karbon Fiber',
    density_kg_m3: 1550.0,
    modulus_e_gpa: 85.0,
    mor_mpa: 1200.0,
    knockdown_factor: 0.75,
    spar_od_m: 0.052,
    spar_id_m: 0.047,
  }),
});

// ---------------------------------------------------------------------------
// §1.3 & §6 Monte Ceceri & High and Over Yamaç Profilleri
// ---------------------------------------------------------------------------

export function createEnvironment(key = 'il_regresso_200m', overrides = {}) {
  const baseMap = {
    il_regresso_200m: {
      id: 'il_regresso_200m',
      name: 'Maiano / Il Regresso (Birincil, Δh=200 m)',
      short_label: 'Il Regresso (200 m · Birincil)',
      launch_elevation_asl_m: 414.0,
      launch_height_rel_m: 200.0,
      slope_drop_length_m: 320.0,
      headwind_ms: 0.0,
      ridge_lift_max_ms: 0.0,
      ridge_zone_x_m: 350.0,
      ridge_decay_z_m: 80.0,
      thermal_w_ms: 0.0,
      thermal_center_x_m: 450.0,
      thermal_radius_m: 160.0,
      density_scale: 1.0,
    },
    cave_di_maiano_124m: {
      id: 'cave_di_maiano_124m',
      name: 'Cave di Maiano (Kısa Yamaç, Δh=124 m)',
      short_label: 'Cave di Maiano (124 m)',
      launch_elevation_asl_m: 414.0,
      launch_height_rel_m: 124.0,
      slope_drop_length_m: 220.0,
      headwind_ms: 0.0,
      ridge_lift_max_ms: 0.0,
      ridge_zone_x_m: 350.0,
      ridge_decay_z_m: 80.0,
      thermal_w_ms: 0.0,
      thermal_center_x_m: 450.0,
      thermal_radius_m: 160.0,
      density_scale: 1.0,
    },
    arno_plain_363m: {
      id: 'arno_plain_363m',
      name: 'Arno Ovası / Floransa (Max Teorik, Δh=363 m)',
      short_label: 'Arno Ovası (363 m · Max)',
      launch_elevation_asl_m: 414.0,
      launch_height_rel_m: 363.0,
      slope_drop_length_m: 480.0,
      headwind_ms: 0.0,
      ridge_lift_max_ms: 0.0,
      ridge_zone_x_m: 350.0,
      ridge_decay_z_m: 80.0,
      thermal_w_ms: 0.0,
      thermal_center_x_m: 450.0,
      thermal_radius_m: 160.0,
      density_scale: 1.0,
    },
    high_and_over_60m: {
      id: 'high_and_over_60m',
      name: 'High and Over (Sussex, 2002 Kalibrasyon, Δh=60 m)',
      short_label: 'High and Over (60 m · 2002)',
      launch_elevation_asl_m: 120.0,
      launch_height_rel_m: 60.0,
      slope_drop_length_m: 150.0,
      headwind_ms: 0.0,
      ridge_lift_max_ms: 0.0,
      ridge_zone_x_m: 180.0,
      ridge_decay_z_m: 45.0,
      thermal_w_ms: 0.0,
      thermal_center_x_m: 450.0,
      thermal_radius_m: 160.0,
      density_scale: 1.0,
    },
  };
  const base = baseMap[key] || baseMap.il_regresso_200m;
  return { ...base, ...overrides };
}

export const ENVIRONMENT_KEYS = [
  'il_regresso_200m',
  'cave_di_maiano_124m',
  'arno_plain_363m',
  'high_and_over_60m',
];

// ---------------------------------------------------------------------------
// Uçak Yardımcıları
// ---------------------------------------------------------------------------

export function totalMassKg(ac) {
  return ac.empty_mass_kg + ac.pilot_mass_kg;
}

export function aspectRatio(ac) {
  return (ac.span_m * ac.span_m) / ac.wing_area_m2;
}

export function meanChordM(ac) {
  return ac.wing_area_m2 / ac.span_m;
}

export function pitchInertiaIyy(ac) {
  if (ac.iyy_override_kgm2 != null) return ac.iyy_override_kgm2;
  const c = meanChordM(ac);
  let base = ac.pilot_mass_kg * 0.55 + ac.empty_mass_kg * (0.28 * c * c + 0.12);
  if (ac.tail_enabled) {
    base += ac.empty_mass_kg * 0.55;
  }
  return Math.max(base, 8.0);
}

// ---------------------------------------------------------------------------
// §2.3 Atmosfer, Arazi & Rüzgâr Alanı
// ---------------------------------------------------------------------------

export function airDensity(zRelM, env) {
  const altAsl = Math.max(
    0.0,
    env.launch_elevation_asl_m - env.launch_height_rel_m + zRelM
  );
  const rho = RHO_SL * ((1.0 - 2.25577e-5 * altAsl) ** 4.25588);
  return rho * (env.density_scale ?? 1.0);
}

export function terrainHeight(xM, env) {
  if (xM <= 0.0) return env.launch_height_rel_m;
  return env.launch_height_rel_m * Math.exp(-xM / env.slope_drop_length_m);
}

export function windVelocity(xM, zRelM, env) {
  const wx = -(env.headwind_ms || 0.0);
  let wz = 0.0;

  if ((env.ridge_lift_max_ms || 0.0) > 0.0 && xM >= -50.0) {
    const terr = terrainHeight(xM, env);
    const agl = Math.max(0.0, zRelM - terr);
    const horEnv = Math.exp(-((Math.max(0.0, xM) / env.ridge_zone_x_m) ** 2));
    const verEnv = Math.exp(-agl / env.ridge_decay_z_m);
    wz += env.ridge_lift_max_ms * horEnv * verEnv;
  }

  if ((env.thermal_w_ms || 0.0) > 0.0) {
    const dx = xM - env.thermal_center_x_m;
    wz += env.thermal_w_ms * Math.exp(-((dx / env.thermal_radius_m) ** 2));
  }

  return { wx, wz };
}

// ---------------------------------------------------------------------------
// §2.4 Aerodinamik Kuvvetler, Viterna-Corrigan Post-Stall & Kuyruk Trim'i
// ---------------------------------------------------------------------------

export function airfoilSectionParams(camberBlend) {
  const t = clamp(camberBlend, 0.0, 1.0);
  return {
    a0: lerp(5.40, 6.10, t),
    alpha0_deg: lerp(0.0, -3.2, t),
    alpha_stall_deg: lerp(8.5, 14.5, t),
    cl_max: lerp(0.86, 1.48, t),
    cd0: lerp(0.032, 0.011, t),
    oswald_e: lerp(0.62, 0.84, t),
    cm0: lerp(-0.010, -0.068, t),
  };
}

export function finiteWingSlope(a0, ar) {
  const k = a0 / (Math.PI * ar);
  return a0 / (Math.sqrt(1.0 + k * k) + k);
}

export function viternaCorriganClCd(alphaRad, ar, p) {
  const aWrap = wrapPi(alphaRad);
  const alpha0 = p.alpha0_deg * DEG2RAD;
  const alphaS = p.alpha_stall_deg * DEG2RAD;
  const aEff = aWrap - alpha0;

  let aAbs = Math.abs(aEff);
  let sign;
  if (aAbs > Math.PI / 2.0) {
    aAbs = Math.PI - aAbs;
    sign = aEff >= 0.0 ? -1.0 : 1.0;
  } else {
    sign = aEff >= 0.0 ? 1.0 : -1.0;
  }

  const aW = finiteWingSlope(p.a0, ar);
  const e = p.oswald_e;
  const cd0 = p.cd0;

  const clLinS = aW * alphaS;
  const clS = Math.min(p.cl_max, clLinS * 0.92);
  const cdS = cd0 + (clS * clS) / (Math.PI * ar * e) + 0.025;
  const cdMax = 1.11 + 0.018 * ar;

  let clMag;
  let cdMag;
  if (aAbs <= alphaS) {
    const ratio = aAbs / alphaS;
    clMag = Math.min(aW * aAbs * (1.0 - 0.08 * (ratio ** 3)), clS);
    cdMag = cd0 + (clMag * clMag) / (Math.PI * ar * e) + 0.025 * (ratio ** 4);
  } else {
    const aClamp = Math.max(aAbs, alphaS + 1e-6);
    const sinAs = Math.sin(alphaS);
    const cosAs = Math.cos(alphaS);
    const a1 = cdMax / 2.0;
    const a2 = (clS - cdMax * sinAs * cosAs) * (sinAs / (cosAs * cosAs));
    const b2 = (cdS - cdMax * sinAs * sinAs) / cosAs;

    const sinA = Math.sin(aClamp);
    const cosA = Math.cos(aClamp);
    clMag = a1 * Math.sin(2.0 * aClamp) + a2 * ((cosA * cosA) / sinA);
    cdMag = cdMax * (sinA * sinA) + b2 * cosA;
  }

  return {
    cl: sign * clMag,
    cd: Math.max(cd0, Math.abs(cdMag)),
  };
}

export function staticMarginEstimate(ac) {
  const p = airfoilSectionParams(ac.camber_blend);
  const ar = aspectRatio(ac);
  const aW = finiteWingSlope(p.a0, ar);
  const wingContrib = -ac.x_cg_norm;
  if (!ac.tail_enabled || ac.tail_volume_vh <= 0.0) {
    return roundTo(wingContrib, 3);
  }
  const pTail = airfoilSectionParams(0.0);
  const aT = finiteWingSlope(pTail.a0, 4.0);
  const depsDa = Math.min(0.55, (2.0 * aW) / (Math.PI * ar));
  const tailContrib = 0.90 * ac.tail_volume_vh * (aT / aW) * (1.0 - depsDa);
  return roundTo(wingContrib + tailContrib, 3);
}

export function solveTailIncidenceDeg(ac, alphaTrimDeg = ac.target_trim_alpha_deg ?? 6.0) {
  if (!ac.tail_enabled || ac.tail_volume_vh <= 0.0) return 0.0;
  const p = airfoilSectionParams(ac.camber_blend);
  const ar = aspectRatio(ac);
  const aW = finiteWingSlope(p.a0, ar);
  const depsDa = Math.min(0.55, (2.0 * aW) / (Math.PI * ar));
  const alphaR = alphaTrimDeg * DEG2RAD;
  const { cl: clW } = viternaCorriganClCd(alphaR, ar, p);
  const clTReq = (p.cm0 + clW * ac.x_cg_norm) / (0.90 * ac.tail_volume_vh);
  const pTail = airfoilSectionParams(0.0);
  const aT = finiteWingSlope(pTail.a0, 4.0);
  const alphaTReq = clTReq / aT;
  const iTRad = alphaTReq - alphaR * (1.0 - depsDa);
  return roundTo(iTRad * RAD2DEG, 2);
}

export function computeStallSpeedKmh(ac, env) {
  const rho = airDensity(env.launch_height_rel_m, env);
  const p = airfoilSectionParams(ac.camber_blend);
  const ar = aspectRatio(ac);
  const aW = finiteWingSlope(p.a0, ar);
  const alphaS = p.alpha_stall_deg * DEG2RAD;
  const clS = Math.min(p.cl_max, aW * alphaS * 0.92);
  const wingLoading = (totalMassKg(ac) * G) / ac.wing_area_m2;
  const vStallMs = Math.sqrt((2.0 * wingLoading) / Math.max(rho * clS, 1e-6));
  return roundTo(vStallMs * 3.6, 1);
}

export function aeroForcesAndMoment(vx, vz, theta, q, x, z, ac, env) {
  const { wx, wz } = windVelocity(x, z, env);
  const vAx = vx - wx;
  const vAz = vz - wz;
  const vAir = Math.max(Math.hypot(vAx, vAz), 0.1);
  const gammaAir = Math.atan2(vAz, vAx);
  const alpha = wrapPi(theta - gammaAir);

  const rho = airDensity(z, env);
  const qDyn = 0.5 * rho * vAir * vAir;
  const s = ac.wing_area_m2;
  const ar = aspectRatio(ac);
  const c = meanChordM(ac);

  const p = airfoilSectionParams(ac.camber_blend);
  const { cl: clW, cd: cdW } = viternaCorriganClCd(alpha, ar, p);
  const cdTotal = cdW + ac.parasite_cds_m2 / s;

  const liftW = qDyn * s * clW;
  const drag = qDyn * s * cdTotal;

  let cmTail = 0.0;
  if (ac.tail_enabled && ac.tail_volume_vh > 0.0) {
    const aW = finiteWingSlope(p.a0, ar);
    const depsDa = Math.min(0.55, (2.0 * aW) / (Math.PI * ar));
    const lT = 2.6 * c;
    const alphaT = wrapPi(
      alpha * (1.0 - depsDa) +
      ac.tail_incidence_deg * DEG2RAD +
      (q * lT) / vAir
    );
    const pTail = { ...airfoilSectionParams(0.0), cd0: 0.012 };
    const { cl: clT } = viternaCorriganClCd(alphaT, 4.0, pTail);
    cmTail = -0.90 * ac.tail_volume_vh * clT;
  }

  let cmCtrl = 0.0;
  if ((ac.pitch_autopilot_gain || 0.0) > 0.0) {
    const trimRad = (ac.target_trim_alpha_deg ?? 6.0) * DEG2RAD;
    const err = wrapPi(trimRad - alpha);
    cmCtrl = ac.pitch_autopilot_gain * (err - 0.55 * q);
    if (!ac.tail_enabled) {
      const { cl: clTrim } = viternaCorriganClCd(trimRad, ar, p);
      cmCtrl += -(p.cm0 + clTrim * ac.x_cg_norm);
    }
  }

  const cmQ = ac.tail_enabled ? -3.8 : -0.55;
  const cmDamp = cmQ * ((q * c) / (2.0 * vAir));

  let cmStallStab = 0.0;
  if (Math.abs(alpha) > p.alpha_stall_deg * DEG2RAD) {
    const cpShift = 0.25 * (Math.sin(alpha) ** 2);
    cmStallStab = -cpShift * clW;
  }

  const cm = p.cm0 + clW * ac.x_cg_norm + cmTail + cmDamp + cmStallStab + cmCtrl;
  const pitchMoment = qDyn * s * c * cm;

  const sinG = vAz / vAir;
  const cosG = vAx / vAir;
  const fx = -drag * cosG - liftW * sinG;
  const fz = -drag * sinG + liftW * cosG;

  return {
    fx,
    fz,
    m: pitchMoment,
    lift: liftW,
    drag,
    cl: clW,
    cd: cdTotal,
    cm,
    alpha_deg: alpha * RAD2DEG,
    v_air: vAir,
    gamma_air_deg: gammaAir * RAD2DEG,
    wx,
    wz,
    rho,
  };
}

// ---------------------------------------------------------------------------
// §2.5 Yapısal Direk Eğilmesi, İnsan Gücü & Biyomekanik Hasar
// ---------------------------------------------------------------------------

export function sparBendingMomentNm(loadFactorG, weightN, spanM) {
  return (Math.abs(loadFactorG) * weightN * spanM) / 8.0;
}

export function sparBendingStressMpa(loadFactorG, weightN, spanM, mat) {
  const mRoot = sparBendingMomentNm(loadFactorG, weightN, spanM);
  const c = mat.spar_od_m / 2.0;
  const iArea = (Math.PI / 64.0) * (mat.spar_od_m ** 4 - mat.spar_id_m ** 4);
  return ((mRoot * c) / iArea) / 1e6;
}

export function ornithopterPowerCheck(ac, env) {
  const w = totalMassKg(ac) * G;
  const rho = airDensity(env.launch_height_rel_m, env);
  const diskArea = Math.PI * ((ac.span_m / 2.0) ** 2) * 0.65;

  let bestPAero = Infinity;
  let bestV = 8.5;
  for (let v10 = 60; v10 <= 180; v10 += 5) {
    const v = v10 / 10.0;
    const pInd = (w * w) / (2.0 * rho * diskArea * v);
    const pProf = 0.5 * rho * (v ** 3) * (ac.wing_area_m2 * 0.032 + ac.parasite_cds_m2);
    const pTot = pInd + pProf;
    if (pTot < bestPAero) {
      bestPAero = pTot;
      bestV = v;
    }
  }

  const etaProp = ac.eta_prop ?? 0.70;
  const etaMech = ac.eta_mech ?? 0.78;
  const etaTotal = etaProp * etaMech;
  const pMuscleReq = bestPAero / etaTotal;

  const pHoverAero = (w ** 1.5) / Math.sqrt(2.0 * rho * diskArea);
  const pHoverMuscle = pHoverAero / etaTotal;

  const pReqLowEta = bestPAero / 0.45;
  const pReqHighEta = bestPAero / 0.65;

  return {
    best_cruise_speed_ms: bestV,
    required_aero_power_w: roundTo(bestPAero, 1),
    eta_prop: etaProp,
    eta_mech: etaMech,
    eta_total: roundTo(etaTotal, 3),
    required_muscle_power_w: roundTo(pMuscleReq, 1),
    required_muscle_band_w: [roundTo(pReqHighEta, 1), roundTo(pReqLowEta, 1)],
    hover_aero_power_w: roundTo(pHoverAero, 1),
    hover_muscle_power_w: roundTo(pHoverMuscle, 1),
    human_continuous_band_w: [200.0, 400.0],
    human_peak_band_w: [800.0, 1000.0],
    deficit_vs_300w_ratio: roundTo(pMuscleReq / 300.0, 2),
    deficit_vs_200_400w_range: [
      roundTo(pMuscleReq / 400.0, 2),
      roundTo(pMuscleReq / 200.0, 2),
    ],
    deficit_vs_900w_peak_ratio: roundTo(pMuscleReq / 900.0, 2),
    hover_ratio_vs_300w: roundTo(pHoverMuscle / 300.0, 2),
    pectoral_muscle_mass_pct: {
      flying_birds_pct: '15–25%',
      human_pct: '1–2%',
    },
    snowbird_2010_ref: {
      span_m: 32.0,
      empty_mass_kg: '42–44.7',
      launch: 'Otomobil çekişiyle kalkış (car tow launch)',
      free_flight: '19.3 sn / 145 m (FAI onaylı)',
    },
  };
}

export function classifyImpact(vTotalMs, vVertMs) {
  const vv = Math.abs(vVertMs);
  const vt = vTotalMs;
  if (vv <= 5.0 && vt <= 8.0) {
    return { level: 'SAFE', label_tr: 'Güvenli iniş (PLF ile hasarsız)' };
  }
  if (vv <= 7.0 && vt <= 11.5) {
    return { level: 'HARD', label_tr: 'Sert iniş (burkulma / yumuşak doku riski)' };
  }
  if (vv <= 12.0 && vt <= 17.5) {
    return { level: 'FRACTURE', label_tr: 'Bacak kırığı eşiği (kalkaneus / tibia riski yüksek)' };
  }
  if (vv <= 17.5 && vt <= 22.5) {
    return { level: 'SEVERE_LD50', label_tr: 'Ağır travma / LD50 bölgesi (~%50 ölümcül risk)' };
  }
  return { level: 'FATAL', label_tr: 'Ölümcül çarpışma (çoklu sistem travması)' };
}

// ---------------------------------------------------------------------------
// §7.3 Göreli Maliyet Endeksi & Zanaat Saati (Seçenek B · Zamansız)
// ---------------------------------------------------------------------------

export function computeCostAndCraft(ac) {
  const isCarbon = ac.material_key === 'carbon_fiber';
  const tailFlag = ac.tail_enabled ? 1 : 0;

  if (isCarbon) {
    const craftHours = 30.0 + 2.0 * ac.span_m + (tailFlag ? 8.0 : 0.0);
    const relCostB = 0.70 + 0.027 * ac.span_m + (tailFlag ? 0.08 : 0.0);
    return {
      cost_scale_id: 'modern_carbon',
      craft_hours_est: roundTo(craftHours, 0),
      rel_cost_index_b: roundTo(relCostB, 2),
      rel_cost_label: `${roundTo(relCostB, 2)}x`,
      anchor_tr: 'Giriş seviyesi motosiklet / yeni yelkenkanat mertebesi + kısa montaj',
      reference_strip: {
        maket_120cm: '1/400x',
        modern_carbon: '1x',
        museum_1505: '~5–6x',
      },
    };
  }

  const craftHours =
    220.0 +
    18.0 * ac.span_m +
    clamp(ac.camber_blend, 0, 1) * 40.0 +
    (tailFlag ? 35.0 : 0.0);
  const relCostB = 0.20 + 0.0135 * craftHours;
  return {
    cost_scale_id: 'museum_1505',
    craft_hours_est: roundTo(craftHours, 0),
    rel_cost_index_b: roundTo(relCostB, 2),
    rel_cost_label: `${roundTo(relCostB, 2)}x`,
    anchor_tr: 'Orta sınıf otomobil mertebesi (300–600 saat el işçiliği)',
    reference_strip: {
      maket_120cm: '1/400x',
      modern_carbon: '1x',
      museum_1505: '~5–6x',
    },
  };
}

// ---------------------------------------------------------------------------
// §3 Sabit Adımlı RK4 İntegratörü (dt = 1/120 s)
// ---------------------------------------------------------------------------

export function rk4Step(state, ac, env, dt = DT_FIXED) {
  const m = totalMassKg(ac);
  const iyy = pitchInertiaIyy(ac);

  const deriv = (s) => {
    const [x, z, vx, vz, theta, q] = s;
    const aero = aeroForcesAndMoment(vx, vz, theta, q, x, z, ac, env);
    return [vx, vz, aero.fx / m, aero.fz / m - G, q, aero.m / iyy];
  };

  const k1 = deriv(state);
  const s2 = state.map((v, i) => v + 0.5 * dt * k1[i]);
  const k2 = deriv(s2);
  const s3 = state.map((v, i) => v + 0.5 * dt * k2[i]);
  const k3 = deriv(s3);
  const s4 = state.map((v, i) => v + dt * k3[i]);
  const k4 = deriv(s4);

  const nextState = state.map(
    (v, i) => v + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
  );
  const aero = aeroForcesAndMoment(
    nextState[2],
    nextState[3],
    nextState[4],
    nextState[5],
    nextState[0],
    nextState[1],
    ac,
    env
  );
  return { state: nextState, aero };
}

export function createInitialState(ac, env, launchZOffsetM = 4.0) {
  const gamma0 = ac.launch_gamma_deg * DEG2RAD;
  const vx0 = ac.launch_speed_ms * Math.cos(gamma0);
  const vz0 = ac.launch_speed_ms * Math.sin(gamma0);
  const theta0 = ac.launch_pitch_deg * DEG2RAD;
  const z0 = env.launch_height_rel_m + launchZOffsetM;
  return [0.0, z0, vx0, vz0, theta0, 0.0];
}

export function simulate(ac, env, opts = {}) {
  const maxTimeS = opts.max_time_s ?? 400.0;
  const dt = opts.dt ?? DT_FIXED;
  const launchZOffsetM = opts.launch_z_offset_m ?? 4.0;
  const recordTrajectory = opts.record_trajectory ?? false;
  const sampleStride = opts.sample_stride ?? 12;

  let state = createInitialState(ac, env, launchZOffsetM);
  const mat = MATERIALS[ac.material_key] || MATERIALS.spruce_1505;
  const weightN = totalMassKg(ac) * G;
  const allowableMpa = mat.mor_mpa * mat.knockdown_factor;

  let t = 0.0;
  let step = 0;
  let maxN = 0.0;
  let maxStressMpa = 0.0;
  let maxMRootNm = 0.0;
  let maxLd = 0.0;
  let avgLdSum = 0.0;
  let avgLdN = 0;
  let maxAglM = launchZOffsetM;
  let minThetaDeg = ac.launch_pitch_deg;
  let maxThetaDeg = ac.launch_pitch_deg;
  let pitchDivergedT = null;
  let structuralFailure = false;
  let failureTimeS = null;
  let nonFiniteDetected = false;
  let impactInfo = null;

  const trajectory = recordTrajectory ? [{ t: 0, x: state[0], z: state[1], theta_deg: ac.launch_pitch_deg }] : null;
  const stepsMax = Math.floor(maxTimeS / dt);

  while (step < stepsMax) {
    const { state: nextState, aero } = rk4Step(state, ac, env, dt);
    t += dt;
    step += 1;

    if (
      nextState.some((v) => !Number.isFinite(v)) ||
      !Number.isFinite(aero.lift) ||
      !Number.isFinite(aero.drag)
    ) {
      nonFiniteDetected = true;
      break;
    }

    const [x, z, vx, vz, theta] = nextState;
    const terr = terrainHeight(x, env);
    const agl = z - terr;
    if (agl > maxAglM) maxAglM = agl;

    const thetaDeg = wrapPi(theta) * RAD2DEG;
    if (thetaDeg < minThetaDeg) minThetaDeg = thetaDeg;
    if (thetaDeg > maxThetaDeg) maxThetaDeg = thetaDeg;

    if (pitchDivergedT === null && (thetaDeg < -45.0 || thetaDeg > 60.0)) {
      pitchDivergedT = roundTo(t, 2);
    }

    const nWing = aero.lift / weightN;
    const mRoot = sparBendingMomentNm(nWing, weightN, ac.span_m);
    const stressMpa = sparBendingStressMpa(nWing, weightN, ac.span_m, mat);

    if (Math.abs(nWing) > maxN) maxN = Math.abs(nWing);
    if (mRoot > maxMRootNm) maxMRootNm = mRoot;
    if (stressMpa > maxStressMpa) maxStressMpa = stressMpa;
    if (stressMpa > allowableMpa && !structuralFailure) {
      structuralFailure = true;
      failureTimeS = roundTo(t, 2);
    }

    if (aero.drag > 1e-3 && aero.lift > 0.0) {
      const ld = aero.lift / aero.drag;
      if (ld > maxLd) maxLd = ld;
      if (t > 1.0) {
        avgLdSum += ld;
        avgLdN += 1;
      }
    }

    if (recordTrajectory && step % sampleStride === 0) {
      trajectory.push({ t: roundTo(t, 2), x: roundTo(x, 2), z: roundTo(z, 2), theta_deg: roundTo(thetaDeg, 1) });
    }

    if (z <= terr) {
      const vTot = Math.hypot(vx, vz);
      const vVert = Math.abs(vz);
      const vHoriz = Math.abs(vx);
      const diagnosis = classifyImpact(vTot, vz);
      const flareNoteNeeded = vVert <= 1.5 && vTot > 8.0;
      impactInfo = {
        impact_speed_ms: roundTo(vTot, 2),
        impact_speed_kmh: roundTo(vTot * 3.6, 1),
        vertical_speed_ms: roundTo(vVert, 2),
        vertical_speed_kmh: roundTo(vVert * 3.6, 1),
        horizontal_speed_ms: roundTo(vHoriz, 2),
        horizontal_speed_kmh: roundTo(vHoriz * 3.6, 1),
        diagnosis,
        unflared_touchdown_note: flareNoteNeeded
          ? 'Flaresiz temas artefaktı: dikey çöküş güvenli (≤1.5 m/s), ham yatay süzülme hızı iniş flare manevrası olmadan ölçüldü.'
          : null,
      };
      state = nextState;
      if (recordTrajectory) {
        trajectory.push({ t: roundTo(t, 2), x: roundTo(x, 2), z: roundTo(z, 2), theta_deg: roundTo(thetaDeg, 1) });
      }
      break;
    }

    state = nextState;
  }

  const wingLoading = weightN / ac.wing_area_m2;
  const avgLd = avgLdN > 0 ? avgLdSum / avgLdN : 0.0;
  const mRoot1gNm = sparBendingMomentNm(1.0, weightN, ac.span_m);
  const stress1gMpa = sparBendingStressMpa(1.0, weightN, ac.span_m, mat);
  const cost = computeCostAndCraft(ac);

  const result = {
    aircraft: ac.id,
    label: ac.label,
    env: env.name,
    env_id: env.id,
    delta_h_m: env.launch_height_rel_m,
    mass_empty_kg: ac.empty_mass_kg,
    mass_pilot_kg: ac.pilot_mass_kg,
    mass_total_kg: roundTo(totalMassKg(ac), 1),
    span_m: ac.span_m,
    wing_area_m2: ac.wing_area_m2,
    aspect_ratio: roundTo(aspectRatio(ac), 2),
    wing_loading_n_m2: roundTo(wingLoading, 1),
    stall_speed_kmh: computeStallSpeedKmh(ac, env),
    static_margin_kn: staticMarginEstimate(ac),
    flight_time_s: roundTo(t, 2),
    range_m: roundTo(state[0], 1),
    max_agl_m: roundTo(maxAglM, 1),
    final_z_m: roundTo(state[1], 1),
    max_ld: roundTo(maxLd, 2),
    avg_ld: roundTo(avgLd, 2),
    min_theta_deg: roundTo(minThetaDeg, 1),
    max_theta_deg: roundTo(maxThetaDeg, 1),
    pitch_diverged_t_s: pitchDivergedT,
    peak_load_factor_g: roundTo(maxN, 2),
    m_root_1g_nm: Math.round(mRoot1gNm),
    stress_1g_mpa: roundTo(stress1gMpa, 2),
    peak_m_root_nm: Math.round(maxMRootNm),
    peak_stress_mpa: roundTo(maxStressMpa, 2),
    allowable_stress_mpa: roundTo(allowableMpa, 2),
    safety_factor_1g: roundTo(allowableMpa / Math.max(stress1gMpa, 1e-6), 2),
    safety_factor_peak: roundTo(allowableMpa / Math.max(maxStressMpa, 1e-6), 2),
    structural_failure: structuralFailure,
    failure_time_s: failureTimeS,
    impact: impactInfo,
    non_finite: nonFiniteDetected,
    cost_craft: cost,
  };

  if (ac.is_ornithopter) {
    result.ornithopter_power = ornithopterPowerCheck(ac, env);
  }
  if (recordTrajectory) {
    result.trajectory = trajectory;
  }
  return result;
}

// ---------------------------------------------------------------------------
// §6 Kanonik Presetler (ADR-004 + ADR-005 + physics-spec.md §6)
// ---------------------------------------------------------------------------

export function buildPresets() {
  const modern = {
    id: 'modern_carbon_2026',
    label: 'Modern Karbon + Damla Profil & Kuyruk',
    short_label: 'Modern Karbon 2026',
    span_m: 11.0,
    wing_area_m2: 17.5,
    empty_mass_kg: 26.0,
    pilot_mass_kg: 70.0,
    camber_blend: 0.92,
    tail_enabled: true,
    tail_volume_vh: 0.42,
    tail_incidence_deg: -8.39,
    x_cg_norm: -0.08,
    parasite_cds_m2: 0.28,
    material_key: 'carbon_fiber',
    launch_speed_ms: 9.5,
    launch_pitch_deg: 1.0,
    launch_gamma_deg: -4.5,
    is_ornithopter: false,
    pitch_autopilot_gain: 0.10,
    target_trim_alpha_deg: 5.8,
  };
  modern.tail_incidence_deg = solveTailIncidenceDeg(modern, modern.target_trim_alpha_deg);

  const replica2002 = {
    id: 'replica_2002_calibration',
    label: '2002 Replika (Kara Kavak + Bambu + Keten)',
    short_label: '2002 Kalibrasyon',
    span_m: 9.1,
    wing_area_m2: 18.5,
    empty_mass_kg: 35.0,
    pilot_mass_kg: 62.0,
    camber_blend: 0.22,
    tail_enabled: true,
    tail_volume_vh: 0.35,
    tail_incidence_deg: -5.39,
    x_cg_norm: -0.06,
    parasite_cds_m2: 0.52,
    material_key: 'poplar_bamboo_2002',
    launch_speed_ms: 8.5,
    launch_pitch_deg: 1.5,
    launch_gamma_deg: -4.5,
    is_ornithopter: false,
    pitch_autopilot_gain: 0.06,
    target_trim_alpha_deg: 6.2,
    env_override: {
      env: 'high_and_over_60m',
      headwind_ms: 6.5,
      ridge_lift_max_ms: 2.6,
      thermal_w_ms: 0.0,
    },
  };
  replica2002.tail_incidence_deg = solveTailIncidenceDeg(replica2002, replica2002.target_trim_alpha_deg);

  return {
    ornithopter_1487: {
      id: 'ornithopter_1487',
      label: '1487 Ornitopter (Kas Gücü)',
      short_label: '1487 Ornitopter',
      span_m: 10.5,
      wing_area_m2: 18.0,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.0,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.05,
      parasite_cds_m2: 0.85,
      material_key: 'spruce_1505',
      launch_speed_ms: 5.0,
      launch_pitch_deg: 4.0,
      launch_gamma_deg: -5.0,
      is_ornithopter: true,
      pilot_power_w: 300.0,
      eta_prop: 0.70,
      eta_mech: 0.78,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    uccello_1505_original: {
      id: 'uccello_1505_original',
      label: '1505 Il Grande Uccello (Orijinal · ~20 braccia)',
      short_label: '1505 Orijinal',
      span_m: 11.7,
      wing_area_m2: 22.8,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.04,
      parasite_cds_m2: 0.75,
      material_key: 'spruce_1505',
      launch_speed_ms: 7.0,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    uccello_1505_7m: {
      id: 'uccello_1505_7m',
      label: '1505 Il Grande Uccello — A (7.0 m = 12 braccia)',
      short_label: '1505 · 7m (12 br.)',
      span_m: 7.0,
      wing_area_m2: 13.0,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.04,
      parasite_cds_m2: 0.72,
      material_key: 'spruce_1505',
      launch_speed_ms: 7.5,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    uccello_1505_14m: {
      id: 'uccello_1505_14m',
      label: '1505 Il Grande Uccello — C (14.0 m = 24 braccia)',
      short_label: '1505 · 14m (24 br.)',
      span_m: 14.0,
      wing_area_m2: 28.0,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.04,
      parasite_cds_m2: 0.78,
      material_key: 'spruce_1505',
      launch_speed_ms: 6.8,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    uccello_1505_17_5m_nibbio: {
      id: 'uccello_1505_17_5m_nibbio',
      label: '1505 Grande Nibbio — Bonus (17.5 m = 30 braccia, 136 kg)',
      short_label: 'Grande Nibbio 17.5m',
      span_m: 17.5,
      wing_area_m2: 35.0,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.04,
      parasite_cds_m2: 0.84,
      material_key: 'spruce_1505',
      launch_speed_ms: 6.5,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    uccello_1505_17_5m_scaled: {
      id: 'uccello_1505_17_5m_scaled',
      label: '1505 Grande Nibbio — Bonus (17.5 m, 168 kg yapısal ölçek)',
      short_label: 'Grande Nibbio 17.5m (168 kg)',
      span_m: 17.5,
      wing_area_m2: 35.0,
      empty_mass_kg: 100.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: 0.04,
      parasite_cds_m2: 0.84,
      material_key: 'spruce_1505',
      launch_speed_ms: 6.5,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.0,
      target_trim_alpha_deg: 6.0,
    },
    zoroastro_1506_legend: {
      id: 'zoroastro_1506_legend',
      label: 'Zoroastro 1506 Efsanesi (1.000 m Eşik Testi)',
      short_label: 'Zoroastro 1506',
      span_m: 11.7,
      wing_area_m2: 22.8,
      empty_mass_kg: 68.0,
      pilot_mass_kg: 68.0,
      camber_blend: 0.08,
      tail_enabled: false,
      tail_volume_vh: 0.0,
      tail_incidence_deg: 0.0,
      x_cg_norm: -0.05,
      parasite_cds_m2: 0.75,
      material_key: 'spruce_1505',
      launch_speed_ms: 7.0,
      launch_pitch_deg: 2.0,
      launch_gamma_deg: -6.0,
      is_ornithopter: false,
      pitch_autopilot_gain: 0.08,
      target_trim_alpha_deg: 6.5,
      env_override: {
        env: 'il_regresso_200m',
        headwind_ms: 5.0,
        ridge_lift_max_ms: 2.0,
        thermal_w_ms: 2.4,
      },
    },
    modern_carbon_2026: modern,
    replica_2002_calibration: replica2002,
  };
}

/**
 * Kanat açıklığı değiştiğinde uygun planform alanını ve parazit sürüklemeyi hesaplar (Serbest mod için).
 */
export function estimateWingAreaForSpan(spanM, isModern = false) {
  if (isModern) {
    return roundTo(spanM * (17.5 / 11.0), 1);
  }
  // 1505 kanonik noktalar: 7.0->13.0, 11.7->22.8, 14.0->28.0, 17.5->35.0
  if (spanM <= 11.7) {
    const t = clamp((spanM - 7.0) / (11.7 - 7.0), 0, 1);
    return roundTo(lerp(13.0, 22.8, t), 1);
  }
  if (spanM <= 14.0) {
    const t = clamp((spanM - 11.7) / (14.0 - 11.7), 0, 1);
    return roundTo(lerp(22.8, 28.0, t), 1);
  }
  const t = clamp((spanM - 14.0) / (17.5 - 14.0), 0, 1);
  return roundTo(lerp(28.0, 35.0, t), 1);
}

export function estimateParasiteCdsForSpan(spanM, isModern = false, isOrnithopter = false) {
  if (isOrnithopter) return 0.85;
  if (isModern) return 0.28;
  if (spanM <= 11.7) {
    const t = clamp((spanM - 7.0) / (11.7 - 7.0), 0, 1);
    return roundTo(lerp(0.72, 0.75, t), 2);
  }
  if (spanM <= 14.0) {
    const t = clamp((spanM - 11.7) / (14.0 - 11.7), 0, 1);
    return roundTo(lerp(0.75, 0.78, t), 2);
  }
  const t = clamp((spanM - 14.0) / (17.5 - 14.0), 0, 1);
  return roundTo(lerp(0.78, 0.84, t), 2);
}
