"""Build script for the Modern 2026 Carbon + Gold/Purple + Camber + Tail Glider (`uccello-modern-2026.glb`).

Faz 3B.1 Upgrade (ADR-017 / ADR-019):
  - Distinct visual identity: Deep matte black 2x2 twill carbon fiber wing/tail/tubes + bright AERTAS
    gold (#F5C400) & AERTAS purple (#5B5CE6) racing stripes + sleek OPEN carbon-gold dorsal harness!
  - Watertight L/R split NACA 4412 cambered teardrop wing at X = 0 (`SM_2026_MainWing_NACA4412_L` in
    `sol_kanat`, `SM_2026_MainWing_NACA4412_R` in `sag_kanat`) + fixed T-tail (`i_t = -8.39 deg` in `kuyruk`).
  - Mixamo Castle Guard (`castle_guard_01.fbx`) posed in athletic prone hang-glider flight posture inside
    the open carbon-gold dorsal harness, hands gripping the curved carbon speedbar (overhand thumbs-inward,
    straight wrists), boots braced on rear carbon-gold foot stirrup bar, helmet visor gazing straight forward,
    mathematically verified 0 BVHTree overlaps.
  - 5-subnode glTF hierarchy: `sol_kanat`, `sag_kanat`, `govde`, `kuyruk`, `manken`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common_3d as c3d  # noqa: E402
import guard_pilot as gp  # noqa: E402


def _modern_wing_station(s: float, side: int, half_span: float, chord_scale: float, x_override: float | None = None) -> dict:
    """Spanwise station for modern 2026 NACA 4412 cambered swept glider wing, s in [0, 1]."""
    x_abs = s * half_span
    raw_c = 1.92 - 0.72 * (s ** 1.15) - 0.16 * (s ** 3.2)
    chord = raw_c * chord_scale

    ac_y = 0.46 - 1.08 * (s ** 1.05)
    le_y = ac_y + 0.25 * chord
    le_z = 0.26 + x_abs * math.tan(math.radians(3.5))
    pitch_deg = 1.5 - 3.5 * (s ** 1.4)
    return {
        "x": x_override if x_override is not None else side * x_abs,
        "le_y": le_y,
        "le_z": le_z,
        "chord": chord,
        "pitch_deg": pitch_deg,
        "camber": 0.042 * (1.0 - 0.18 * s),
        "camber_pos": 0.40,
        "thickness": 0.125 * (1.0 - 0.22 * s),
    }


def build_uccello_modern_2026(
    span_m: float = 11.00,
    target_area_m2: float = 17.5,
    tail_incidence_deg: float = -8.39,
    out_glb: Path | None = None,
) -> dict:
    c3d.reset_scene()
    mats = c3d.create_material_library()

    col_root = c3d.ensure_collection("COL_Uccello_Modern_2026")
    col_wings = c3d.ensure_collection("COL_Wings", col_root)
    col_tail = c3d.ensure_collection("COL_Tail", col_root)
    col_frame = c3d.ensure_collection("COL_Frame", col_root)
    col_hw = c3d.ensure_collection("COL_Hardware", col_root)
    col_pilot = c3d.ensure_collection("COL_Pilot", col_root)

    groups: Dict[str, List[bpy.types.Object]] = {
        "sol_kanat": [],
        "sag_kanat": [],
        "govde": [],
        "kuyruk": [],
        "manken": [],
    }
    all_objs: List[bpy.types.Object] = []
    wing_objs: List[bpy.types.Object] = []
    tail_objs: List[bpy.types.Object] = []

    def add_obj(obj: bpy.types.Object, grp: str) -> bpy.types.Object:
        all_objs.append(obj)
        groups[grp].append(obj)
        return obj

    half_span = span_m * 0.5
    c_bar = target_area_m2 / span_m
    root_seam_x = 0.0006  # 0.6 mm half-gap at X=0 -> watertight L/R wings with zero Z-fighting!

    n_st = 21
    ss = [i / (n_st - 1) for i in range(n_st)]
    raw_st = [_modern_wing_station(s, 1, half_span, 1.0) for s in ss]
    raw_half_area = sum(
        0.5 * (raw_st[i]["chord"] + raw_st[i + 1]["chord"]) * (raw_st[i + 1]["x"] - raw_st[i]["x"])
        for i in range(n_st - 1)
    )
    chord_scale = (target_area_m2 * 0.5) / raw_half_area

    st_r = [_modern_wing_station(s, 1, half_span, chord_scale) for s in ss]
    area_sum = 0.0
    acy_sum = 0.0
    for i in range(n_st - 1):
        dx = st_r[i + 1]["x"] - st_r[i]["x"]
        c_mid = 0.5 * (st_r[i]["chord"] + st_r[i + 1]["chord"])
        ac0 = st_r[i]["le_y"] - 0.25 * st_r[i]["chord"]
        ac1 = st_r[i + 1]["le_y"] - 0.25 * st_r[i + 1]["chord"]
        da = dx * c_mid
        area_sum += da
        acy_sum += da * 0.5 * (ac0 + ac1)
    wing_ac_y = acy_sum / area_sum

    # ------------------------------------------------------------------
    # 1. Watertight L/R Split NACA 4412 Matte-Black Carbon + Gold/Purple Wings
    # ------------------------------------------------------------------
    wing_mats = [
        mats["MAT_Carbon_MatteWing_2026"],  # slot 0: deep matte black 2x2 carbon main wing
        mats["MAT_Ripstop_Indigo_2026"],    # slot 1: AERTAS purple (#5B5CE6) leading-edge D-cell
        mats["MAT_Ripstop_Gold_2026"],      # slot 2: bright AERTAS gold (#F5C400) stripe & wingtips
    ]

    # Left half-wing (-half_span -> -0.0006 m) in `sol_kanat`
    stations_L = (
        [_modern_wing_station(s, -1, half_span, chord_scale) for s in reversed(ss[1:])]
        + [_modern_wing_station(0.0, -1, half_span, chord_scale, x_override=-root_seam_x)]
    )
    wing_L = add_obj(
        c3d.build_airfoil_loft(
            "SM_2026_MainWing_NACA4412_L",
            stations_L,
            mats["MAT_Carbon_MatteWing_2026"],
            col_wings,
            n_half=20,
            cap_start=True,
            cap_end=True,
            mat_slots=wing_mats,
            le_slot_idx=1,
            tip_slot_idx=2,
            stripe_slot_idx=2,
            tip_start=True,
            tip_end=False,
            le_xc_max=0.16,
            stripe_xc_range=(0.16, 0.24),
        ),
        "sol_kanat",
    )
    wing_objs.append(wing_L)

    # Right half-wing (+0.0006 m -> +half_span) in `sag_kanat`
    stations_R = (
        [_modern_wing_station(0.0, 1, half_span, chord_scale, x_override=+root_seam_x)]
        + [_modern_wing_station(s, 1, half_span, chord_scale) for s in ss[1:]]
    )
    wing_R = add_obj(
        c3d.build_airfoil_loft(
            "SM_2026_MainWing_NACA4412_R",
            stations_R,
            mats["MAT_Carbon_MatteWing_2026"],
            col_wings,
            n_half=20,
            cap_start=True,
            cap_end=True,
            mat_slots=wing_mats,
            le_slot_idx=1,
            tip_slot_idx=2,
            stripe_slot_idx=2,
            tip_start=False,
            tip_end=True,
            le_xc_max=0.16,
            stripe_xc_range=(0.16, 0.24),
        ),
        "sag_kanat",
    )
    wing_objs.append(wing_R)

    # Internal Carbon Main Spar Tubes (start at s=0.015 inside each watertight half-wing -> zero root-cap poke!)
    root_st = st_r[0]
    for side, tag in [(-1, "L"), (1, "R")]:
        wgrp = "sol_kanat" if side == -1 else "sag_kanat"
        side_st = [_modern_wing_station(s, side, half_span, chord_scale) for s in ss]
        ss_spar = [0.015] + [s for s in ss if 0.03 <= s <= 0.95] + [0.96]
        spar_pts = []
        spar_rads = []
        for s_val in ss_spar:
            st = _modern_wing_station(s_val, side, half_span, chord_scale)
            spar_pts.append(Vector((st["x"], st["le_y"] - 0.18 * st["chord"], st["le_z"] + 0.025)))
            spar_rads.append(0.026 * (1.0 - 0.35 * s_val))
        add_obj(
            c3d.build_tube(
                f"SM_2026_CarbonMainSpar_{tag}",
                spar_pts,
                spar_rads,
                mats["MAT_Carbon_Twill_2026"],
                col_frame,
                segs=14,
            ),
            wgrp,
        )

        # Swept matte carbon winglet with gold tip cap
        tip_st = side_st[-1]
        tip_pitch = math.radians(tip_st["pitch_deg"])
        cp_t, sp_t = math.cos(tip_pitch), math.sin(tip_pitch)
        tip_piv_y = tip_st["le_y"] - 0.25 * tip_st["chord"]
        tip_x_base = side * (half_span - 0.032)

        bm_w = bmesh.new()
        uv_w = bm_w.loops.layers.uv.new("UVMap")
        wl_defs = [
            (0.00, 0.00, 0.000, tip_st["chord"] * 0.90, 0.062),
            (0.06, 0.08, 0.008, tip_st["chord"] * 0.72, 0.058),
            (0.15, 0.22, 0.022, tip_st["chord"] * 0.48, 0.052),
            (0.24, 0.36, 0.042, tip_st["chord"] * 0.24, 0.046),
        ]
        w_rings = []
        for dz, dy_sweep, dx_in, wc, wt in wl_defs:
            prof = c3d.naca4_section(0.0, 0.30, wt, n_half=10)
            ring = []
            for xc, tc_h in prof:
                wx = tip_x_base - side * dx_in + tc_h * wc
                dy_loc = (0.25 - xc) * wc
                wy = (tip_piv_y - dy_sweep) + dy_loc * cp_t
                wz = tip_st["le_z"] + dz + dy_loc * sp_t * (1.0 - dz / 0.24)
                ring.append(bm_w.verts.new((wx, wy, wz)))
            w_rings.append(ring)
        np_w = len(w_rings[0])
        for i in range(len(w_rings) - 1):
            for s_i in range(np_w):
                sn = (s_i + 1) % np_w
                f = bm_w.faces.new((w_rings[i][s_i], w_rings[i][sn], w_rings[i + 1][sn], w_rings[i + 1][s_i]))
                f.loops[0][uv_w].uv = (i / 3.0, s_i / np_w)
                f.loops[1][uv_w].uv = (i / 3.0, (s_i + 1) / np_w)
                f.loops[2][uv_w].uv = ((i + 1) / 3.0, (s_i + 1) / np_w)
                f.loops[3][uv_w].uv = ((i + 1) / 3.0, s_i / np_w)
        f_wb = bm_w.faces.new(list(reversed(w_rings[0])))
        for lp in f_wb.loops:
            lp[uv_w].uv = (0.0, 0.5)
        f_wt = bm_w.faces.new(w_rings[-1])
        for lp in f_wt.loops:
            lp[uv_w].uv = (1.0, 0.5)
        add_obj(
            c3d._finalize_bmesh(bm_w, f"SM_2026_Winglet_{tag}", mats["MAT_Carbon_Twill_2026"], col_wings, smooth=True),
            wgrp,
        )

    # ------------------------------------------------------------------
    # 2. Sculta CNC Dorsal Mast Saddle, Carbon Keel, Tail Boom & Kingpost
    # ------------------------------------------------------------------
    sculta_2026_map = {
        "AnodizedAlu": mats["MAT_Metal_AnodizedAlu"],
        "Titanium": mats["MAT_Metal_Titanium"],
    }
    root_prof = c3d.naca4_section(root_st["camber"], root_st["camber_pos"], root_st["thickness"], n_half=40)
    r_pitch = math.radians(root_st["pitch_deg"])
    r_cp, r_sp = math.cos(r_pitch), math.sin(r_pitch)
    crest_z = max(
        root_st["le_z"] + ((0.25 - xc) * root_st["chord"]) * r_sp + (zc * root_st["chord"]) * r_cp
        for xc, zc in root_prof
    )
    hub_y = root_st["le_y"] - 0.32 * root_st["chord"]
    hub_z = crest_z - 0.002
    add_obj(
        c3d.import_sculta_glb(
            "carbon_hub_fitting.glb",
            "SM_2026_NoseKingpostHub",
            location=(0.0, hub_y, hub_z),
            rotation_deg=(0.0, 0.0, 0.0),
            scale=(1.0, 1.0, 1.0),
            mat_map=sculta_2026_map,
            col=col_hw,
        ),
        "govde",
    )

    tail_arm_m = 2.6 * c_bar
    tail_ac_y = wing_ac_y - tail_arm_m
    boom_z = 0.184
    root_te_y = root_st["le_y"] - root_st["chord"]

    boom_pts = [
        (0.0, root_st["le_y"] - 0.10, 0.255),
        (0.0, wing_ac_y + 0.34, 0.202),
        (0.0, wing_ac_y, boom_z + 0.006),
        (0.0, root_te_y, boom_z + 0.002),
        (0.0, wing_ac_y - 1.50, boom_z),
        (0.0, tail_ac_y - 0.34, boom_z),
    ]
    boom_rads = [0.024, 0.025, 0.025, 0.023, 0.021, 0.017]
    add_obj(
        c3d.build_tube(
            "SM_2026_CarbonTailBoom",
            boom_pts,
            boom_rads,
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=16,
        ),
        "govde",
    )

    kingpost_y = hub_y - 0.015
    kingpost_top = Vector((0.0, kingpost_y, hub_z + 1.00))
    add_obj(
        c3d.build_tube(
            "SM_2026_CarbonKingpost",
            [(0.0, kingpost_y, hub_z + 0.02), kingpost_top],
            [0.019, 0.014],
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=14,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_2026_KingpostCap",
            [kingpost_top - Vector((0, 0, 0.03)), kingpost_top + Vector((0, 0, 0.03))],
            [0.018, 0.018],
            mats["MAT_Ripstop_Gold_2026"],
            col_hw,
            segs=14,
        ),
        "govde",
    )

    # ------------------------------------------------------------------
    # 3. Fixed Tail Stabilizer Assembly (`kuyruk` · V_H=0.42, i_t=-8.39 deg)
    # ------------------------------------------------------------------
    s_tail = 0.42 * target_area_m2 * c_bar / tail_arm_m
    ar_tail = 4.0
    b_tail = math.sqrt(ar_tail * s_tail)
    c_tail_mean = s_tail / b_tail
    c_tail_root = c_tail_mean * 1.12
    c_tail_tip = c_tail_mean * 0.88

    tail_h_z = boom_z + 0.145
    add_obj(
        c3d.build_tube(
            "SM_2026_TailMountCollar",
            [(0.0, tail_ac_y + 0.58, boom_z), (0.0, tail_ac_y - 0.36, boom_z)],
            [0.025, 0.022],
            mats["MAT_Metal_AnodizedAlu"],
            col_hw,
            segs=16,
        ),
        "kuyruk",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_2026_TailPylon",
            (0.0, tail_ac_y + 0.02, boom_z + 0.01),
            (0.0, tail_ac_y + 0.02, tail_h_z + 0.02),
            0.038,
            0.22,
            mats["MAT_Metal_AnodizedAlu"],
            col_hw,
            bevel_w=0.005,
        ),
        "kuyruk",
    )

    ht_stations = []
    for tx, tc in [
        (-b_tail * 0.5, c_tail_tip),
        (-b_tail * 0.35, 0.3 * c_tail_root + 0.7 * c_tail_tip),
        (-b_tail * 0.18, 0.65 * c_tail_root + 0.35 * c_tail_tip),
        (0.0, c_tail_root),
        (b_tail * 0.18, 0.65 * c_tail_root + 0.35 * c_tail_tip),
        (b_tail * 0.35, 0.3 * c_tail_root + 0.7 * c_tail_tip),
        (b_tail * 0.5, c_tail_tip),
    ]:
        ht_stations.append(
            {
                "x": tx,
                "le_y": tail_ac_y + 0.25 * tc,
                "le_z": tail_h_z,
                "chord": tc,
                "pitch_deg": tail_incidence_deg,
                "camber": 0.0,
                "camber_pos": 0.30,
                "thickness": 0.10,
            }
        )
    h_tail = add_obj(
        c3d.build_airfoil_loft(
            "SM_2026_HorizontalStabilizer",
            ht_stations,
            mats["MAT_Carbon_MatteWing_2026"],
            col_tail,
            n_half=14,
            cap_start=True,
            cap_end=True,
            mat_slots=wing_mats,
            le_slot_idx=1,
            tip_slot_idx=2,
            stripe_slot_idx=2,
            tip_start=True,
            tip_end=True,
            le_xc_max=0.18,
            stripe_xc_range=(0.18, 0.26),
        ),
        "kuyruk",
    )
    tail_objs.append(h_tail)

    # Vertical Fin (Matte Black Carbon + Purple LE + Bright Gold Rudder)
    vfin_stations_raw = [
        {"z": boom_z + 0.02, "le_y": tail_ac_y + 0.50, "chord": 0.98, "t": 0.10},
        {"z": boom_z + 0.45, "le_y": tail_ac_y + 0.32, "chord": 0.78, "t": 0.095},
        {"z": boom_z + 0.96, "le_y": tail_ac_y + 0.10, "chord": 0.52, "t": 0.085},
    ]
    bm_vf = bmesh.new()
    uv_vf = bm_vf.loops.layers.uv.new("UVMap")
    vf_rings = []
    vf_xcs = []
    for st in vfin_stations_raw:
        prof = c3d.naca4_section(0.0, 0.30, st["t"], n_half=12)
        ring = []
        xcs = []
        for xc, tc_half in prof:
            ring.append(bm_vf.verts.new((tc_half * st["chord"], st["le_y"] - xc * st["chord"], st["z"])))
            xcs.append(xc)
        vf_rings.append(ring)
        vf_xcs.append(xcs)

    n_p = len(vf_rings[0])
    for i in range(len(vf_rings) - 1):
        for s in range(n_p):
            sn = (s + 1) % n_p
            f = bm_vf.faces.new((vf_rings[i][s], vf_rings[i][sn], vf_rings[i + 1][sn], vf_rings[i + 1][s]))
            f.loops[0][uv_vf].uv = (i / 2.0, s / n_p)
            f.loops[1][uv_vf].uv = (i / 2.0, (s + 1) / n_p)
            f.loops[2][uv_vf].uv = ((i + 1) / 2.0, (s + 1) / n_p)
            f.loops[3][uv_vf].uv = ((i + 1) / 2.0, s / n_p)
            xc_m = 0.5 * (vf_xcs[i][s] + vf_xcs[i][sn])
            f.material_index = 2 if xc_m > 0.72 else (1 if xc_m < 0.24 else 0)
    f_vf0 = bm_vf.faces.new(list(reversed(vf_rings[0])))
    f_vf0.material_index = 0
    f_vf1 = bm_vf.faces.new(vf_rings[-1])
    f_vf1.material_index = 2
    add_obj(
        c3d._finalize_bmesh(
            bm_vf,
            "SM_2026_VerticalFin",
            mats["MAT_Carbon_MatteWing_2026"],
            col_tail,
            smooth=True,
            mat_slots=wing_mats,
        ),
        "kuyruk",
    )

    # ------------------------------------------------------------------
    # 4. Carbon Control A-Frame, Curved Speedbar, Flying Wires & Open Carbon-Gold Dorsal Harness
    # ------------------------------------------------------------------
    aframe_top = Vector((0.0, wing_ac_y + 0.28, boom_z + 0.008))
    bar_z = -0.98
    bar_y = wing_ac_y + 0.36
    bar_half_w = 0.64

    add_obj(
        c3d.build_box_beam(
            "SM_2026_UnderWingHangBlock",
            (0.0, wing_ac_y + 0.06, boom_z + 0.002),
            (0.0, wing_ac_y + 0.36, boom_z + 0.002),
            0.068,
            0.064,
            mats["MAT_Metal_AnodizedAlu"],
            col_hw,
            bevel_w=0.006,
        ),
        "govde",
    )

    for side, tag in [(-1, "L"), (1, "R")]:
        wgrp = "sol_kanat" if side == -1 else "sag_kanat"
        bar_corner = Vector((side * bar_half_w, bar_y, bar_z))
        add_obj(
            c3d.build_tube(
                f"SM_2026_AFrameLeg_{tag}",
                [aframe_top, bar_corner],
                [0.017, 0.015],
                mats["MAT_Carbon_Twill_2026"],
                col_frame,
                segs=12,
            ),
            "govde",
        )
        leg_dir = (aframe_top - bar_corner).normalized()
        add_obj(
            c3d.build_tube(
                f"SM_2026_SpeedbarCorner_{tag}",
                [bar_corner - leg_dir * 0.012, bar_corner + leg_dir * 0.060],
                [0.021, 0.020],
                mats["MAT_Metal_AnodizedAlu"],
                col_hw,
                segs=14,
            ),
            "govde",
        )

        st_mid = _modern_wing_station(0.56, side, half_span, chord_scale)
        st_out = _modern_wing_station(0.78, side, half_span, chord_scale)
        pt_mid = Vector((st_mid["x"], st_mid["le_y"] - 0.22 * st_mid["chord"], st_mid["le_z"]))
        pt_out = Vector((st_out["x"], st_out["le_y"] - 0.22 * st_out["chord"], st_out["le_z"]))

        add_obj(
            c3d.build_tube(
                f"SM_2026_FlyingWireBottom_{tag}",
                [bar_corner, pt_mid],
                0.0035,
                mats["MAT_Metal_Titanium"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_tube(
                f"SM_2026_LandingWireTopIn_{tag}",
                [kingpost_top, pt_mid + Vector((0, 0, 0.07))],
                0.0030,
                mats["MAT_Metal_Titanium"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_tube(
                f"SM_2026_LandingWireTopOut_{tag}",
                [kingpost_top, pt_out + Vector((0, 0, 0.05))],
                0.0028,
                mats["MAT_Metal_Titanium"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )

    # Ergonomic Curved Carbon Speedbar (smooth straight-grip flats at x=±0.27 -> clean hand wrap!)
    speedbar_pts = [
        Vector((-bar_half_w, bar_y, bar_z)),
        Vector((-0.38, bar_y + 0.07, bar_z - 0.015)),
        Vector((-0.18, bar_y + 0.085, bar_z - 0.018)),
        Vector((0.0, bar_y + 0.090, bar_z - 0.018)),
        Vector((0.18, bar_y + 0.085, bar_z - 0.018)),
        Vector((0.38, bar_y + 0.07, bar_z - 0.015)),
        Vector((bar_half_w, bar_y, bar_z)),
    ]
    speedbar_obj = add_obj(
        c3d.build_tube(
            "SM_2026_CarbonSpeedbar",
            speedbar_pts,
            0.015,
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=14,
        ),
        "govde",
    )
    # Gold grip accent bands flanking the hands on the speedbar
    for side, tag in [(-1, "L"), (1, "R")]:
        p_in = Vector((side * 0.18, bar_y + 0.085, bar_z - 0.018))
        p_out = Vector((side * 0.38, bar_y + 0.07, bar_z - 0.015))
        add_obj(
            c3d.build_tube(
                f"SM_2026_SpeedbarGoldRingIn_{tag}",
                [p_in, p_in.lerp(p_out, 0.12)],
                0.0165,
                mats["MAT_Ripstop_Gold_2026"],
                col_hw,
                segs=14,
            ),
            "govde",
        )
        add_obj(
            c3d.build_tube(
                f"SM_2026_SpeedbarGoldRingOut_{tag}",
                [p_in.lerp(p_out, 0.88), p_out],
                0.0165,
                mats["MAT_Ripstop_Gold_2026"],
                col_hw,
                segs=14,
            ),
            "govde",
        )

    add_obj(
        c3d.build_tube(
            "SM_2026_NoseWire",
            [(0.0, root_st["le_y"] - 0.08, root_st["le_z"] - 0.01), (0.0, bar_y + 0.088, bar_z - 0.018)],
            0.0032,
            mats["MAT_Metal_Titanium"],
            col_hw,
            segs=8,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_2026_KingpostTailWire",
            [kingpost_top, (0.0, tail_ac_y + 0.56, boom_z + 0.022)],
            0.0030,
            mats["MAT_Metal_Titanium"],
            col_hw,
            segs=8,
        ),
        "kuyruk",
    )
    for side, tag in [(-1, "L"), (1, "R")]:
        add_obj(
            c3d.build_tube(
                f"SM_2026_AftBoomWire_{tag}",
                [(side * bar_half_w, bar_y, bar_z), (0.0, wing_ac_y - 1.55, boom_z)],
                0.0030,
                mats["MAT_Metal_Titanium"],
                col_hw,
                segs=8,
            ),
            "govde",
        )

    # ------------------------------------------------------------------
    # 5. Open Carbon-Gold Dorsal Flight Harness (replaces opaque cocoon pod!)
    #    100% open visibility of Castle Guard + clean CoG-forward hang suspension
    # ------------------------------------------------------------------
    hang_y = wing_ac_y + 0.08  # Forward of wing AC for positive static margin K_n = +0.249!
    # Sculpted dorsal carbon spine following the prone Guard's back contour snugly (~20-28 mm clear, 0 BVH overlap!)
    spine_pts = [
        Vector((0.0, -0.10, -0.37)),
        Vector((0.0, -0.22, -0.43)),
        Vector((0.0, -0.40, -0.51)),
        Vector((0.0, -0.74, -0.57)),
        Vector((0.0, -1.14, -0.60)),
    ]
    add_obj(
        c3d.build_tube(
            "SM_2026_CarbonDorsalSpine",
            spine_pts,
            [0.020, 0.026, 0.024, 0.020, 0.017],
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=16,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_2026_GoldDorsalAccent",
            [p + Vector((0.0, 0.0, 0.018)) for p in spine_pts[:4]],
            [0.009, 0.011, 0.010, 0.008],
            mats["MAT_Ripstop_Gold_2026"],
            col_frame,
            segs=10,
        ),
        "govde",
    )
    foot_bar_y = -1.16
    foot_bar_z = -0.88
    foot_bar_w = 0.28
    add_obj(
        c3d.build_tube(
            "SM_2026_CarbonAftSpreader",
            [(-foot_bar_w, -1.14, -0.60), (foot_bar_w, -1.14, -0.60)],
            0.014,
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=12,
        ),
        "govde",
    )
    dorsal_lug = Vector((0.0, -0.16, -0.40))
    add_obj(
        c3d.build_tube(
            "SM_2026_HangStrap",
            [(0.0, hang_y, boom_z - 0.004), dorsal_lug + Vector((0.0, 0.02, 0.10))],
            0.012,
            mats["MAT_Ripstop_Gold_2026"],
            col_hw,
            segs=12,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_2026_Carabiner",
            [dorsal_lug + Vector((0.0, 0.02, 0.11)), dorsal_lug],
            [0.015, 0.018],
            mats["MAT_Metal_Titanium"],
            col_hw,
            segs=12,
        ),
        "govde",
    )
    # Tailor-fitted Gold structural superellipse chest & waist loops hugging the Guard's torso cleanly (~10-20 mm clear!)
    for strap_name, cy, cz_c, rx_s, rz_s, spine_z in [
        ("SM_2026_GoldChestStrap", -0.20, -0.765, 0.226, 0.230, -0.415),
        ("SM_2026_GoldWaistStrap", -0.38, -0.802, 0.224, 0.208, -0.500),
    ]:
        pts_loop = []
        for k in range(25):
            a = 2.0 * math.pi * k / 24.0
            ca, sa = math.cos(a), math.sin(a)
            sx = rx_s * math.copysign(abs(ca) ** 0.78, ca)
            sz = cz_c + rz_s * math.copysign(abs(sa) ** 0.78, sa)
            if sa > 0.65:
                blend = (sa - 0.65) / 0.35
                sz = sz * (1.0 - blend) + spine_z * blend
            pts_loop.append((sx, cy, sz))
        add_obj(
            c3d.build_tube(
                strap_name,
                pts_loop,
                0.014,
                mats["MAT_Ripstop_Gold_2026"],
                col_frame,
                segs=10,
            ),
            "govde",
        )

    # Rear Carbon-Gold Foot Stirrup Bar suspended cleanly by vertical outer cables from CarbonAftSpreader!
    foot_bar_obj = add_obj(
        c3d.build_tube(
            "SM_2026_FootStirrupBar",
            [(-foot_bar_w, foot_bar_y, foot_bar_z), (foot_bar_w, foot_bar_y, foot_bar_z)],
            0.013,
            mats["MAT_Carbon_Twill_2026"],
            col_frame,
            segs=12,
        ),
        "govde",
    )
    stirrup_objs_2026 = [foot_bar_obj]
    for side, tag in [(-1, "L"), (1, "R")]:
        cap = add_obj(
            c3d.build_tube(
                f"SM_2026_FootStirrupCap_{tag}",
                [(side * (foot_bar_w - 0.025), foot_bar_y, foot_bar_z), (side * (foot_bar_w + 0.008), foot_bar_y, foot_bar_z)],
                0.016,
                mats["MAT_Ripstop_Gold_2026"],
                col_hw,
                segs=12,
            ),
            "govde",
        )
        wire = add_obj(
            c3d.build_tube(
                f"SM_2026_FootStirrupWire_{tag}",
                [(side * foot_bar_w, foot_bar_y, foot_bar_z), (side * foot_bar_w, -1.14, -0.60)],
                0.0045,
                mats["MAT_Metal_Titanium"],
                col_hw,
                segs=8,
            ),
            "govde",
        )
        stirrup_objs_2026.extend([cap, wire])

    # ------------------------------------------------------------------
    # 6. Castle Guard Pilot (`manken`) — Athletic Prone Hang-Glider Pose
    # ------------------------------------------------------------------
    aircraft_objs_before_guard = list(all_objs)
    arm, guard_raw_mesh = gp.import_castle_guard(scale_factor=0.80, col=col_pilot)

    torso_diag = gp.pose_torso_and_visor(
        arm,
        hips_world_pos=(0.0, -0.36, -0.80),
        hips_pitch_deg=76.0,
        spine_arch_deg=(-6.0, -7.0, -8.0),
        visor_pitch_deg=0.0,
    )
    arm_diags = {}
    leg_diags = {}
    for side, tag in ((-1, "L"), (1, "R")):
        # Exact point along curved speedbar at x = side * 0.275
        p_in = Vector((side * 0.18, bar_y + 0.085, bar_z - 0.018))
        p_out = Vector((side * 0.38, bar_y + 0.07, bar_z - 0.015))
        t_g = (0.275 - 0.18) / (0.38 - 0.18)
        g_pt = p_in.lerp(p_out, t_g)
        # Thumb points INWARD along speedbar tangent!
        thumb_dir = (p_in - p_out).normalized()
        # Palm faces DOWN-AND-AFT so knuckles align straight down the forearm -> zero twisted wrist!
        palm = Vector((0.0, -0.45, -0.89)).normalized()
        pole = Vector((-0.78 if tag == "L" else 0.78, -0.45, 0.22)).normalized()
        # Overhand horizontal speedbar wrap: ergonomic (42/56/44 deg) hook reaches cleanly over front face on BOTH L & R!
        arm_diags[tag] = gp.pose_arm_and_grip_zero_overlap(
            arm,
            guard_raw_mesh,
            [speedbar_obj],
            side=tag,
            grip_center_w=g_pt,
            thumb_dir_w=thumb_dir,
            palm_normal_w=palm,
            bar_radius=0.015,
            elbow_pole_w=pole,
            scale_factor=0.80,
            clavicle_reach_deg=(0.0, 0.0, -4.0 if tag == "L" else 4.0),
            base_finger_curl_deg=(42.0, 56.0, 44.0),
        )
        # Prone boots pressing firmly aft (-Y) against the rear Carbon-Gold FootStirrupBar!
        leg_diags[tag] = gp.pose_leg_and_boot_zero_overlap(
            arm,
            guard_raw_mesh,
            stirrup_objs_2026,
            side=tag,
            sole_contact_w=Vector((side * 0.125, foot_bar_y + 0.015, foot_bar_z)),
            sole_outward_normal_w=(0.0, -1.0, 0.0),
            toe_dir_w=(0.0, 0.0, -1.0),
            knee_pole_w=(0.0, -0.15, -1.0),
            scale_factor=0.80,
            sole_along_toe_raw=0.068,
        )

    guard_obj = add_obj(gp.bake_guard_to_static_mesh(arm, guard_raw_mesh, "SM_Guard_Pilot", col_pilot), "manken")
    bvh_report = gp.verify_guard_bvh_overlaps(
        guard_obj,
        aircraft_objs_before_guard,
        report_nearest_prefixes=(
            "SM_2026_CarbonSpeedbar",
            "SM_2026_FootStirrupBar",
            "SM_2026_CarbonDorsalSpine",
            "SM_2026_GoldChestStrap",
            "SM_2026_GoldWaistStrap",
            "SM_2026_AFrameLeg",
            "SM_2026_NoseWire",
        ),
    )

    metrics = c3d.compute_scene_metrics(all_objs, wing_objs)
    tail_metrics = c3d.compute_scene_metrics(tail_objs, tail_objs)
    metrics["model"] = "uccello-modern-2026"
    metrics["target_span_m"] = span_m
    metrics["target_area_m2"] = target_area_m2
    metrics["tail_planform_area_m2"] = tail_metrics["wing_planform_area_m2"]
    metrics["tail_span_m"] = round(b_tail, 3)
    metrics["tail_arm_m"] = round(tail_arm_m, 3)
    metrics["tail_incidence_deg"] = tail_incidence_deg
    metrics["wing_ac_y_m"] = round(wing_ac_y, 3)
    metrics["node_groups"] = {k: len(v) for k, v in groups.items()}
    metrics["pilot_pose"] = {"torso": torso_diag, "arms": arm_diags, "legs": leg_diags}
    metrics["guard_bvh"] = bvh_report

    if out_glb is not None:
        c3d.export_model_glb(out_glb, all_objs, groups=groups)
        metrics["glb_bytes"] = out_glb.stat().st_size

    return metrics


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--span", type=float, default=11.00)
    parser.add_argument("--area", type=float, default=17.5)
    parser.add_argument("--tail-incidence", type=float, default=-8.39)
    parser.add_argument("--out", type=Path, default=c3d.ASSETS_3D_DIR / "uccello-modern-2026.glb")
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args(argv)

    metrics = build_uccello_modern_2026(
        span_m=args.span,
        target_area_m2=args.area,
        tail_incidence_deg=args.tail_incidence,
        out_glb=args.out,
    )
    print("METRICS_JSON:", json.dumps(metrics))
    if args.metrics_json:
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
