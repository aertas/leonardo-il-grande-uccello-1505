"""Build script for Leonardo da Vinci's 1487 Prone Flapping Ornithopter (Paris Ms. B f. 74v-75r).

Faz 3B.1 Upgrade (ADR-017 / ADR-019):
  - Distinct visual identity: Deep dark walnut / forged iron + dark oiled tent canvas bat-wing +
    gleaming red-copper flapping pulleys, levers & crimson-copper braided flapping ropes.
  - Mixamo Castle Guard (`castle_guard_01.fbx`) posed ergonomically prone on the leather cradle,
    gripping twin copper-banded walnut hand levers, boots braced squarely on wrought-iron foot stirrups,
    helmet visor gazing straight horizontally forward, mathematically verified 0 BVHTree overlaps.
  - 5-subnode glTF hierarchy: `sol_kanat`, `sag_kanat`, `govde`, `kuyruk` (empty), `manken`.
  - Physics-spec §6 contract: b = 10.50 m, S = 18.0 m^2, flat membrane, tailless.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common_3d as c3d  # noqa: E402
import guard_pilot as gp  # noqa: E402


def _wing_le_point(s: float, side: int, half_span: float, root_x: float) -> Vector:
    """Leading-edge curve for articulated 1487 bat-wing, s in [0, 1]."""
    x_abs = root_x + s * (half_span - root_x)
    knuckle_s = 0.44
    if s <= knuckle_s:
        u = s / knuckle_s
        y = 0.56 + 0.34 * math.sin(u * math.pi * 0.5)
        z = 0.42 + 0.24 * u
    else:
        u = (s - knuckle_s) / (1.0 - knuckle_s)
        y = 0.90 - 0.92 * (u ** 1.35)
        z = 0.66 + 0.10 * math.sin(u * math.pi) - 0.14 * (u ** 1.6)
    return Vector((side * x_abs, y, z))


def _raw_chord(s: float) -> float:
    """Bat-wing chord profile with subtle scalloped trailing edge between 5 finger bays."""
    env = 1.0 - 0.10 * math.exp(-((s / 0.14) ** 2)) - 0.68 * (s ** 2.15)
    env = max(0.24, env)
    n_bays = 5.0
    bay_phase = (s * n_bays) % 1.0
    scallop = 1.0 - 0.12 * math.sin(math.pi * bay_phase)
    return env * scallop


def _membrane_z_1487(le_z: float, v: float) -> float:
    """Exact centerline Z height of the flat 1487 bat-wing oiled-canvas membrane for v in [0, 1]."""
    vc = max(0.0, min(1.0, v))
    return le_z + 0.012 * math.sin(math.pi * vc) - 0.035 * vc


def _buoyancy_bag_radius(by: float) -> float:
    """Exact cross-sectional radius of the Ms. B f. 74v leather buoyancy bag at Y coordinate by."""
    t = max(0.0, min(1.0, (by - (-0.78)) / 1.48))
    return 0.04 + 0.135 * (math.sin(math.pi * t) ** 0.72)


def build_ornithopter_1487(
    span_m: float = 10.50,
    target_area_m2: float = 18.0,
    out_glb: Path | None = None,
) -> dict:
    c3d.reset_scene()
    mats = c3d.create_material_library()

    col_root = c3d.ensure_collection("COL_Ornithopter_1487")
    col_frame = c3d.ensure_collection("COL_Frame", col_root)
    col_wings = c3d.ensure_collection("COL_Wings", col_root)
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
    wing_membranes: List[bpy.types.Object] = []

    def add_obj(obj: bpy.types.Object, grp: str) -> bpy.types.Object:
        all_objs.append(obj)
        groups[grp].append(obj)
        return obj

    half_span = span_m * 0.5
    curve_root_x = 0.38
    mem_root_x = 0.760

    n_span = 45
    ss_mem = [i / (n_span - 1) for i in range(n_span)]
    s_curve_0 = (mem_root_x - curve_root_x) / (half_span - curve_root_x)
    ss_curve = [s_curve_0 + u * (1.0 - s_curve_0) for u in ss_mem]
    xs_abs = [curve_root_x + s * (half_span - curve_root_x) for s in ss_curve]
    raw_chords = [_raw_chord(u) for u in ss_mem]
    raw_half_area = sum(
        0.5 * (raw_chords[i] + raw_chords[i + 1]) * (xs_abs[i + 1] - xs_abs[i])
        for i in range(n_span - 1)
    )
    chord_scale = (target_area_m2 * 0.5) / raw_half_area

    # ------------------------------------------------------------------
    # 1. Prone Dark-Walnut Cradle, Steep Clear-Shoulder Gantry & Buoyancy Bag
    # ------------------------------------------------------------------
    rail_x = 0.25
    rail_z = -0.32
    for side, tag in [(-1, "L"), (1, "R")]:
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_Rail_{tag}",
                (side * rail_x, -1.22, rail_z),
                (side * rail_x, 0.96, rail_z),
                0.055,
                0.070,
                mats["MAT_Wood_Walnut_Frame"],
                col_frame,
            ),
            "govde",
        )
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_ProwStrut_{tag}",
                (side * rail_x, 0.94, rail_z),
                (0.0, 1.30, rail_z + 0.155),
                0.045,
                0.055,
                mats["MAT_Wood_Walnut_Frame"],
                col_frame,
            ),
            "govde",
        )
    add_obj(
        c3d.build_box_beam(
            "SM_Orn_NoseBowCollar",
            (0.0, 1.22, rail_z + 0.142),
            (0.0, 1.33, rail_z + 0.164),
            0.088,
            0.072,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.005,
        ),
        "govde",
    )

    # Cross-beams tying the prone cradle together (Crossbeam_03 at y=0.28 anchors aft gantry brace cleanly!)
    for idx, cy in enumerate([-1.18, -0.72, -0.20, 0.28, 0.88]):
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_Crossbeam_{idx:02d}",
                (-rail_x - 0.03, cy, rail_z),
                (rail_x + 0.03, cy, rail_z),
                0.048,
                0.054,
                mats["MAT_Wood_Walnut_Frame"],
                col_frame,
            ),
            "govde",
        )

    # Prone pilot chest/torso leather-padded cradle board (seated 1 mm into Crossbeam_02 & _03)
    add_obj(
        c3d.build_box_beam(
            "SM_Orn_PilotBed_Wood",
            (0.0, -0.68, rail_z + 0.040),
            (0.0, 0.42, rail_z + 0.040),
            0.40,
            0.028,
            mats["MAT_Wood_DarkSpruce_1487"],
            col_frame,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_Orn_PilotBed_LeatherPad",
            (0.0, -0.58, rail_z + 0.066),
            (0.0, 0.36, rail_z + 0.066),
            0.35,
            0.026,
            mats["MAT_Leather_Rawhide"],
            col_frame,
            bevel_w=0.008,
        ),
        "govde",
    )
    # Snug contour-fitted leather torso straps hugging cleanly over the prone armored Guard's back (0 BVH overlap!)
    for idx, (sy, rx_s, z_peak) in enumerate([(-0.30, 0.258, 0.278), (-0.04, 0.264, 0.294)]):
        arch_pts = []
        for k in range(19):
            a = math.pi * k / 18.0
            ax = -rx_s * math.cos(a)
            az = (rail_z + 0.028) + (z_peak - (rail_z + 0.028)) * (math.sin(a) ** 0.62)
            arch_pts.append((ax, sy, az))
        add_obj(
            c3d.build_tube(
                f"SM_Orn_HarnessStrap_{idx:02d}",
                arch_pts,
                0.013,
                mats["MAT_Leather_Rawhide"],
                col_frame,
                segs=10,
            ),
            "govde",
        )

    # Overhead Flapping Gantry — Symmetric steep A-frame ahead of pilot's shoulders (y=0.28..0.82)
    # Gives generous clear shoulder/arm & helmet room while maintaining rock-solid triangulation!
    gantry_y = 0.56
    shoulder_z = 0.42
    arch_z = 0.78
    for side, tag in [(-1, "L"), (1, "R")]:
        # Front gantry mast
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_GantryMast_{tag}",
                (side * rail_x, gantry_y + 0.24, rail_z),
                (side * 0.25, gantry_y + 0.008, 0.368),
                0.044,
                0.046,
                mats["MAT_Wood_DarkSpruce_1487"],
                col_frame,
            ),
            "govde",
        )
        # Steep aft gantry leg (anchored on Crossbeam_03 at y=0.28 -> clears pilot shoulders & arms cleanly!)
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_GantryBrace_{tag}",
                (side * rail_x, 0.28, rail_z),
                (side * 0.25, gantry_y - 0.008, 0.366),
                0.046,
                0.046,
                mats["MAT_Wood_DarkSpruce_1487"],
                col_frame,
            ),
            "govde",
        )
        # Forward nose brace
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_GantryNoseBrace_{tag}",
                (0.0, 1.26, rail_z + 0.150),
                (side * 0.246, gantry_y + 0.012, 0.354),
                0.036,
                0.036,
                mats["MAT_Wood_DarkSpruce_1487"],
                col_frame,
            ),
            "govde",
        )
        # Forged wrought-iron shoulder node clamp + gusset + gleaming RED-COPPER bolts
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_GantryNodeCollar_{tag}",
                (side * 0.204, gantry_y, shoulder_z - 0.002),
                (side * 0.296, gantry_y, shoulder_z - 0.002),
                0.086,
                0.088,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                bevel_w=0.005,
            ),
            "govde",
        )
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_GantryNodeGusset_{tag}",
                (side * 0.25, gantry_y, 0.300),
                (side * 0.25, gantry_y, 0.384),
                0.078,
                0.120,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                bevel_w=0.004,
            ),
            "govde",
        )
        for b_idx, (bx_off, bz_off) in enumerate([(-0.028, 0.024), (0.028, 0.024), (-0.028, -0.024), (0.028, -0.024)]):
            add_obj(
                c3d.build_tube(
                    f"SM_Orn_GantryNodeBolt_{tag}_{b_idx:02d}",
                    [
                        (side * 0.25 + bx_off, gantry_y - 0.050, shoulder_z - 0.002 + bz_off),
                        (side * 0.25 + bx_off, gantry_y + 0.050, shoulder_z - 0.002 + bz_off),
                    ],
                    0.008,
                    mats["MAT_Metal_Copper_1487"],
                    col_hw,
                    segs=10,
                ),
                "govde",
            )

    add_obj(
        c3d.build_box_beam(
            "SM_Orn_ShoulderBeam",
            (-0.32, gantry_y, shoulder_z),
            (0.32, gantry_y, shoulder_z),
            0.070,
            0.070,
            mats["MAT_Wood_Walnut_Frame"],
            col_frame,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_Orn_PulleyArchBeam",
            (-0.52, gantry_y + 0.14, arch_z),
            (0.52, gantry_y + 0.14, arch_z),
            0.054,
            0.054,
            mats["MAT_Wood_Walnut_Frame"],
            col_frame,
        ),
        "govde",
    )
    for side, tag in [(-1, "L"), (1, "R")]:
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_PulleyPost_{tag}",
                (side * 0.25, gantry_y, 0.454),
                (side * 0.25, gantry_y + 0.14, arch_z - 0.004),
                0.042,
                0.042,
                mats["MAT_Wood_Walnut_Frame"],
                col_frame,
            ),
            "govde",
        )
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_PulleyPostCap_{tag}",
                (side * 0.218, gantry_y + 0.14, arch_z),
                (side * 0.282, gantry_y + 0.14, arch_z),
                0.064,
                0.066,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                bevel_w=0.004,
            ),
            "govde",
        )

    # Paris Ms. B f. 74v Inflatable Leather Buoyancy Bag ("otro lungo") slung cleanly beneath Crossbeams
    bag_z = rail_z - 0.215
    bag_pts = []
    bag_rads = []
    for i in range(17):
        t = i / 16.0
        by = -0.78 + 1.48 * t
        r = _buoyancy_bag_radius(by)
        bag_pts.append((0.0, by, bag_z))
        bag_rads.append(r)
    add_obj(
        c3d.build_tube(
            "SM_Orn_BuoyancyBag_OtroLungo",
            bag_pts,
            bag_rads,
            mats["MAT_Leather_BuoyancyBag"],
            col_frame,
            segs=20,
        ),
        "govde",
    )
    for idx, sy in enumerate([-0.42, 0.02, 0.42]):
        r_loc = _buoyancy_bag_radius(sy)
        add_obj(
            c3d.build_tube(
                f"SM_Orn_BagStrap_{idx:02d}",
                [(0.0, sy - 0.022, bag_z), (0.0, sy + 0.022, bag_z)],
                r_loc + 0.006,
                mats["MAT_Leather_Rawhide"],
                col_frame,
                segs=20,
            ),
            "govde",
        )
        for side, tag in [(-1, "L"), (1, "R")]:
            add_obj(
                c3d.build_tube(
                    f"SM_Orn_BagSling_{idx:02d}_{tag}",
                    [
                        (side * (r_loc * 0.96), sy, bag_z),
                        (side * rail_x, sy, rail_z - 0.01),
                    ],
                    0.011,
                    mats["MAT_Leather_Rawhide"],
                    col_frame,
                    segs=8,
                ),
                "govde",
            )

    # ------------------------------------------------------------------
    # 2. Articulated Bat-Wings (L -> sol_kanat, R -> sag_kanat)
    # ------------------------------------------------------------------
    knuckle_s = 0.44
    # Gleaming red-copper pulley sheaves & hinge pins vs charred forged iron straps!
    sculta_hw_map = {
        "Pulley": mats["MAT_Metal_Copper_1487"],
        "WroughtIron": mats["MAT_Metal_WroughtIron"],
        "Brass": mats["MAT_Metal_Copper_1487"],
    }

    lever_grip_info = {}
    lever_objs: Dict[str, List[bpy.types.Object]] = {"L": [], "R": []}
    stirrup_objs: Dict[str, List[bpy.types.Object]] = {"L": [], "R": []}
    stirrup_contact_info = {}

    for side, tag in [(-1, "L"), (1, "R")]:
        wgrp = "sol_kanat" if side == -1 else "sag_kanat"

        p_sh_mouth = Vector((side * 0.332, gantry_y, shoulder_z))
        p_sh_target = _wing_le_point(0.080, side, half_span, curve_root_x)
        ex_sh_dir = (p_sh_target - p_sh_mouth).normalized()
        sh_pin_pos = p_sh_mouth + ex_sh_dir * 0.215
        sh_orig, sh_rot, _, sh_sock = c3d.align_knuckle_hinge(sh_pin_pos, ex_sh_dir, scale=1.0)

        add_obj(
            c3d.build_tube(
                f"SM_Orn_ShoulderTenon_{tag}",
                [
                    (side * 0.300, gantry_y, shoulder_z),
                    (side * 0.320, gantry_y, shoulder_z),
                    sh_sock["in_mouth"],
                    sh_sock["in_stop"],
                ],
                0.0315,
                mats["MAT_Wood_Walnut_Frame"],
                col_frame,
                segs=16,
            ),
            "govde",
        )
        add_obj(
            c3d.import_sculta_glb(
                "knuckle_hinge.glb",
                f"SM_Orn_ShoulderHinge_{tag}",
                location=(sh_orig.x, sh_orig.y, sh_orig.z),
                rotation_deg=sh_rot,
                scale=(1.0, 1.0, 1.0),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            wgrp,
        )

        knuckle_pt = _wing_le_point(knuckle_s, side, half_span, curve_root_x)
        ex_kn_dir = (
            _wing_le_point(knuckle_s + 0.035, side, half_span, curve_root_x)
            - _wing_le_point(knuckle_s - 0.035, side, half_span, curve_root_x)
        ).normalized()
        kn_scale = 0.95
        kn_orig, kn_rot, (ex_kn, _, ez_kn), kn_sock = c3d.align_knuckle_hinge(knuckle_pt, ex_kn_dir, scale=kn_scale)
        add_obj(
            c3d.import_sculta_glb(
                "knuckle_hinge.glb",
                f"SM_Orn_KnuckleHinge_{tag}",
                location=(kn_orig.x, kn_orig.y, kn_orig.z),
                rotation_deg=kn_rot,
                scale=(kn_scale, kn_scale, kn_scale),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            wgrp,
        )

        def _spar_rad_1487(s_val: float) -> float:
            return 0.034 * (1.0 - 0.48 * (s_val ** 1.25))

        sh_out_x = abs(sh_sock["out_mouth"].x)
        kn_in_x = abs(kn_sock["in_mouth"].x)
        kn_out_x = abs(kn_sock["out_mouth"].x)
        r_kn = _spar_rad_1487(knuckle_s)

        in_pts = [sh_sock["out_stop"], sh_sock["out_mouth"]]
        in_rads = [0.0315, 0.0318]
        for k in range(20):
            s_val = (sh_out_x - curve_root_x + 0.035 + (kn_in_x - sh_out_x - 0.070) * (k / 19.0)) / (
                half_span - curve_root_x
            )
            in_pts.append(_wing_le_point(s_val, side, half_span, curve_root_x))
            in_rads.append(_spar_rad_1487(s_val))
        in_pts.extend([kn_sock["in_mouth"], kn_sock["in_stop"]])
        in_rads.extend([r_kn, r_kn])
        add_obj(
            c3d.build_tube(
                f"SM_Orn_MainSparInboard_{tag}",
                in_pts,
                in_rads,
                mats["MAT_Wood_DarkSpruce_1487"],
                col_wings,
                segs=16,
            ),
            wgrp,
        )

        out_pts = [kn_sock["out_stop"], kn_sock["out_mouth"]]
        out_rads = [r_kn, r_kn]
        for k in range(24):
            s_val = (kn_out_x - curve_root_x + 0.035 + (half_span - kn_out_x - 0.035) * (k / 23.0)) / (
                half_span - curve_root_x
            )
            out_pts.append(_wing_le_point(s_val, side, half_span, curve_root_x))
            out_rads.append(_spar_rad_1487(s_val))
        add_obj(
            c3d.build_tube(
                f"SM_Orn_MainSparOutboard_{tag}",
                out_pts,
                out_rads,
                mats["MAT_Wood_DarkSpruce_1487"],
                col_wings,
                segs=16,
            ),
            wgrp,
        )

        # Dark oiled tent-canvas flat bat-wing membrane
        le_pts = [_wing_le_point(s_c, side, half_span, curve_root_x) for s_c in ss_curve]
        n_chord = 9
        grid: List[List[Tuple[float, float, float]]] = []
        te_pts: List[Vector] = []
        for idx_s, (u_m, s_c) in enumerate(zip(ss_mem, ss_curve)):
            le = le_pts[idx_s]
            ch = raw_chords[idx_s] * chord_scale
            kn_dist = (le - knuckle_pt).length
            kn_recess = 0.056 * math.exp(-((kn_dist / 0.26) ** 4))
            le_y_eff = le.y - kn_recess
            row = []
            for j in range(n_chord):
                v = j / (n_chord - 1)
                y_pt = le_y_eff - v * (ch - kn_recess)
                z_pt = _membrane_z_1487(le.z, v)
                row.append((le.x, y_pt, z_pt))
            grid.append(row)
            te_pts.append(Vector(row[-1]))

        mem = add_obj(
            c3d.build_membrane_sheet(
                f"SM_Orn_LinenMembrane_{tag}",
                grid,
                mats["MAT_Fabric_OiledCanvas_1487"],
                col_wings,
                thickness=0.005,
            ),
            wgrp,
        )
        wing_membranes.append(mem)

        # 6 Smoked dark bamboo bat-finger ribs
        rib_s_targets = [0.05, 0.22, 0.38, 0.60, 0.80, 0.96]
        s_in_max = (kn_in_x - 0.10 - curve_root_x) / (half_span - curve_root_x)
        s_out_min = (kn_out_x + 0.10 - curve_root_x) / (half_span - curve_root_x)
        for r_idx, rs in enumerate(rib_s_targets):
            si = min(n_span - 1, int(round(rs * (n_span - 1))))
            te_target = te_pts[si]
            s_c_target = ss_curve[si]
            if r_idx < 2:
                s_anc = s_c_target
            elif r_idx == 2:
                s_anc = min(s_c_target, s_in_max)
            else:
                frac = 0.0 if r_idx == 3 else (0.30 if r_idx == 4 else 0.52)
                s_anc = s_out_min + (s_c_target - s_out_min) * frac
            anchor = _wing_le_point(s_anc, side, half_span, curve_root_x)
            rib_pts = []
            rib_rads = []
            for k in range(11):
                t = k / 10.0
                p = anchor.lerp(te_target, t)
                s_c_loc = max(0.0, min(1.0, (abs(p.x) - curve_root_x) / (half_span - curve_root_x)))
                u_m_loc = max(0.0, min(1.0, (abs(p.x) - mem_root_x) / (half_span - mem_root_x)))
                le_loc = _wing_le_point(s_c_loc, side, half_span, curve_root_x)
                ch_loc = _raw_chord(u_m_loc) * chord_scale
                v_loc = max(0.0, min(1.0, (le_loc.y - p.y) / max(ch_loc, 1e-4)))
                rad_k = 0.016 * (1.0 - 0.45 * t)
                p.z = _membrane_z_1487(le_loc.z, v_loc) - (rad_k + 0.008)
                rib_pts.append(p)
                rib_rads.append(rad_k)
            add_obj(
                c3d.build_tube(
                    f"SM_Orn_Rib_{tag}_{r_idx:02d}",
                    rib_pts,
                    rib_rads,
                    mats["MAT_Wood_DarkBamboo_1487"],
                    col_wings,
                    segs=10,
                ),
                wgrp,
            )
            t_dir = (rib_pts[1] - rib_pts[0]).normalized()
            add_obj(
                c3d.build_lashing_collar(
                    f"SM_Orn_RibLash_{tag}_{r_idx:02d}",
                    rib_pts[0] + t_dir * 0.01,
                    rib_pts[0] + t_dir * 0.085,
                    0.0185,
                    mats["MAT_Leather_Rawhide"],
                    col_wings,
                    wraps=3,
                    steps_per_wrap=6,
                    segs=14,
                ),
                wgrp,
            )

        # Crimson-copper trailing bolt rope
        te_rope_pts = [Vector((p.x, p.y, p.z - 0.004)) for p in te_pts]
        add_obj(
            c3d.build_tube(
                f"SM_Orn_TrailingRope_{tag}",
                te_rope_pts,
                0.007,
                mats["MAT_Rope_CopperRed_1487"],
                col_wings,
                segs=8,
            ),
            wgrp,
        )

        # ------------------------------------------------------------------
        # 3. Ergonomic Copper-Accented Hand Levers, Prone Foot Stirrups & Copper Pulleys
        # ------------------------------------------------------------------
        # Pivoted on walnut rail at y=0.44, angled naturally outboard of steep A-frame into ergonomic forward reach!
        lever_pivot = Vector((side * rail_x, 0.44, rail_z + 0.03))
        lever_top = Vector((side * 0.35, 0.56, 0.15))
        lever_dir = (lever_top - lever_pivot).normalized()
        grip_c = lever_pivot.lerp(lever_top, 0.72)  # (~±0.322, 0.526, +0.027) -> straight natural wrists!
        lever_grip_info[tag] = (grip_c, lever_dir, 0.0155)

        add_obj(
            c3d.build_tube(
                f"SM_Orn_HandLeverPivot_{tag}",
                [(side * (rail_x - 0.04), 0.44, rail_z + 0.03), (side * (rail_x + 0.04), 0.44, rail_z + 0.03)],
                0.022,
                mats["MAT_Metal_Copper_1487"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        hl_obj = add_obj(
            c3d.build_tube(
                f"SM_Orn_HandLever_{tag}",
                [lever_pivot, lever_top],
                [0.018, 0.0145],
                mats["MAT_Wood_Walnut_Frame"],
                col_hw,
                segs=12,
            ),
            "govde",
        )
        # Gleaming red-copper grip ferrule sleeve on the hand lever (visible above & below fist!)
        hl_cu = add_obj(
            c3d.build_tube(
                f"SM_Orn_HandLeverCopperGrip_{tag}",
                [lever_pivot.lerp(lever_top, 0.48), lever_top],
                [0.0165, 0.0155],
                mats["MAT_Metal_Copper_1487"],
                col_hw,
                segs=14,
            ),
            "govde",
        )
        lever_objs[tag] = [hl_obj, hl_cu]

        # Prone pedal Foot Stirrup (y=-0.96, boot sole presses aft against copper pedal bar at z=+0.01!)
        # Outer stirrup frame x in [±0.058, ±0.198] clears inner rail face (±0.2225) by >12 mm!
        st_y = -1.04
        st_pedal_z = -0.02
        st_bot_z = rail_z - 0.105  # -0.425 (pull attachment for RopeDownstroke)
        stirrup_pull = Vector((side * 0.198, st_y, st_bot_z))
        stirrup_pts = [
            (side * 0.128, st_y, st_pedal_z + 0.12),
            (side * 0.058, st_y, st_pedal_z + 0.04),
            (side * 0.058, st_y, st_bot_z),
            (side * 0.198, st_y, st_bot_z),
            (side * 0.198, st_y, st_pedal_z + 0.04),
            (side * 0.128, st_y, st_pedal_z + 0.12),
        ]
        st_frame = add_obj(
            c3d.build_tube(
                f"SM_Orn_FootStirrup_{tag}",
                stirrup_pts,
                0.010,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                segs=8,
            ),
            "govde",
        )
        # Dedicated copper-banded horizontal pedal tread bar spanning inside the stirrup frame right at boot arch!
        st_bar = add_obj(
            c3d.build_tube(
                f"SM_Orn_FootStirrupPedal_{tag}",
                [(side * 0.058, st_y, st_pedal_z), (side * 0.198, st_y, st_pedal_z)],
                0.012,
                mats["MAT_Metal_Copper_1487"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        stirrup_objs[tag] = [st_frame, st_bar]
        stirrup_contact_info[tag] = Vector((side * 0.128, st_y + 0.014, st_pedal_z))

        # Outrigger bracket holding lower copper flapping pulley
        add_obj(
            c3d.build_box_beam(
                f"SM_Orn_PulleyBracket_{tag}",
                (side * rail_x, 0.20, rail_z),
                (side * 0.44, 0.20, rail_z),
                0.056,
                0.050,
                mats["MAT_Wood_Walnut_Frame"],
                col_hw,
            ),
            "govde",
        )

        eye_up = Vector((side * 0.43, gantry_y + 0.14, arch_z - 0.055))
        eye_lo = Vector((side * 0.41, 0.20, rail_z - 0.072))
        add_obj(
            c3d.build_tube(
                f"SM_Orn_PulleyPinUpper_{tag}",
                [(side * 0.43, gantry_y + 0.14, arch_z - 0.024), eye_up],
                0.008,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        add_obj(
            c3d.build_tube(
                f"SM_Orn_PulleyPinLower_{tag}",
                [(side * 0.41, 0.20, rail_z - 0.022), eye_lo],
                0.008,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                segs=10,
            ),
            "govde",
        )

        mid_spar_anchor = _wing_le_point(0.34, side, half_span, curve_root_x) + Vector((0.0, 0.0, -0.028))
        kn_eye_obj, kn_eye_c = c3d.build_rigging_eye(
            f"SM_Orn_KnuckleEye_{tag}",
            kn_sock["pin_top"] - ez_kn * 0.002,
            ez_kn,
            ex_kn,
            mats["MAT_Metal_Copper_1487"],
            col_hw,
            ring_radius=0.013,
            wire_radius=0.0042,
        )
        add_obj(kn_eye_obj, wgrp)
        knuckle_anchor = kn_eye_c + ez_kn * 0.004

        p_up, rot_up, arc_up = c3d.solve_pulley_frame_and_arc(
            lever_top, eye_up, knuckle_anchor, scale=1.0, rope_radius=0.0075, prefer_vertical_z=True, n_arc=13
        )
        p_lo, rot_lo, arc_lo = c3d.solve_pulley_frame_and_arc(
            stirrup_pull, eye_lo, mid_spar_anchor, scale=0.90, rope_radius=0.0085, prefer_vertical_z=True, n_arc=13
        )

        add_obj(
            c3d.import_sculta_glb(
                "renaissance_pulley.glb",
                f"SM_Orn_PulleyUpper_{tag}",
                location=(p_up.x, p_up.y, p_up.z),
                rotation_deg=rot_up,
                scale=(1.0, 1.0, 1.0),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            "govde",
        )
        add_obj(
            c3d.import_sculta_glb(
                "renaissance_pulley.glb",
                f"SM_Orn_PulleyLower_{tag}",
                location=(p_lo.x, p_lo.y, p_lo.z),
                rotation_deg=rot_lo,
                scale=(0.90, 0.90, 0.90),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            "govde",
        )

        add_obj(
            c3d.build_tube(
                f"SM_Orn_RopeDownstroke_{tag}",
                [stirrup_pull, *arc_lo, mid_spar_anchor],
                0.0085,
                mats["MAT_Rope_CopperRed_1487"],
                col_hw,
                segs=8,
            ),
            "govde",
        )
        add_obj(
            c3d.build_tube(
                f"SM_Orn_RopeUpstroke_{tag}",
                [lever_top, *arc_up, knuckle_anchor],
                0.0075,
                mats["MAT_Rope_CopperRed_1487"],
                col_hw,
                segs=8,
            ),
            "govde",
        )

    # ------------------------------------------------------------------
    # 4. Castle Guard Pilot (`manken`) — Prone Cockpit Pose & 0-BVH Lock
    # ------------------------------------------------------------------
    aircraft_objs_before_guard = list(all_objs)
    arm, guard_raw_mesh = gp.import_castle_guard(scale_factor=0.80, col=col_pilot)

    # Flat prone torso resting snugly atop PilotBed_LeatherPad (z_top=-0.241) with extended athletic legs!
    torso_diag = gp.pose_torso_and_visor(
        arm,
        hips_world_pos=(0.0, -0.26, 0.034),
        hips_pitch_deg=89.0,
        spine_arch_deg=(-2.0, -3.0, -4.0),
        visor_pitch_deg=0.0,
    )
    arm_diags = {}
    leg_diags = {}
    for side, tag in ((-1, "L"), (1, "R")):
        g_pt, g_axis, g_rad = lever_grip_info[tag]
        # Forearm reaches smoothly forward-outward; palm presses inward-aft onto copper lever with straight wrist!
        palm = Vector((0.94 if tag == "L" else -0.94, -0.32, -0.10)).normalized()
        pole = Vector((-0.88 if tag == "L" else 0.88, -0.25, -0.40)).normalized()
        arm_diags[tag] = gp.pose_arm_and_grip_zero_overlap(
            arm,
            guard_raw_mesh,
            lever_objs[tag],
            side=tag,
            grip_center_w=g_pt,
            thumb_dir_w=g_axis,
            palm_normal_w=palm,
            bar_radius=g_rad,
            elbow_pole_w=pole,
            scale_factor=0.80,
            clavicle_reach_deg=(0.0, 0.0, -5.0 if tag == "L" else 5.0),
            base_finger_curl_deg=(58.0, 76.0, 60.0),
        )
        # Extended prone legs pressing boot soles squarely backward (-Y) onto FootStirrupPedal!
        leg_diags[tag] = gp.pose_leg_and_boot_zero_overlap(
            arm,
            guard_raw_mesh,
            stirrup_objs[tag],
            side=tag,
            sole_contact_w=stirrup_contact_info[tag],
            sole_outward_normal_w=(0.0, -1.0, 0.0),
            toe_dir_w=(0.0, 0.0, -1.0),
            knee_pole_w=(0.0, -0.25, -0.97),
            scale_factor=0.80,
            sole_along_toe_raw=0.070,
        )

    guard_obj = add_obj(gp.bake_guard_to_static_mesh(arm, guard_raw_mesh, "SM_Guard_Pilot", col_pilot), "manken")
    bvh_report = gp.verify_guard_bvh_overlaps(
        guard_obj,
        aircraft_objs_before_guard,
        report_nearest_prefixes=(
            "SM_Orn_HandLever",
            "SM_Orn_FootStirrup",
            "SM_Orn_PilotBed_LeatherPad",
            "SM_Orn_ShoulderBeam",
            "SM_Orn_GantryBrace",
            "SM_Orn_GantryMast",
            "SM_Orn_HarnessStrap",
        ),
    )

    metrics = c3d.compute_scene_metrics(all_objs, wing_membranes)
    metrics["model"] = "ornithopter-1487"
    metrics["target_span_m"] = span_m
    metrics["target_area_m2"] = target_area_m2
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
    parser.add_argument("--span", type=float, default=10.50)
    parser.add_argument("--area", type=float, default=18.0)
    parser.add_argument("--out", type=Path, default=c3d.ASSETS_3D_DIR / "ornithopter-1487.glb")
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args(argv)

    metrics = build_ornithopter_1487(span_m=args.span, target_area_m2=args.area, out_glb=args.out)
    print("METRICS_JSON:", json.dumps(metrics))
    if args.metrics_json:
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
