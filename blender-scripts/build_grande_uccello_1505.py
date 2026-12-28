"""Build script for Leonardo da Vinci's 1505 Il Grande Uccello (Codice sul volo / CA f. 846v).

Faz 3B.1 Upgrade (ADR-017 / ADR-019):
  - Distinct visual identity: Luminous warm cream-parchment bat-wing membrane + light honey spruce
    spars/A-frame & golden bamboo ribs (tailless) + inflatable cognac leather wineskin strapped around
    the Castle Guard's waist!
  - Mixamo Castle Guard (`castle_guard_01.fbx`) posed semi-prone in the suspended harness, gripping
    ergonomic side control levers, boots standing squarely on hemp foot stirrup bars, helmet visor
    gazing straight horizontally forward beneath keel, mathematically verified 0 BVHTree overlaps.
  - 5-subnode glTF hierarchy: `sol_kanat`, `sag_kanat`, `govde`, `kuyruk` (empty), `manken`.
  - Parametric A/B/C span variants (7.0m / 11.7m / 14.0m) with fixed human-scale cockpit & pilot.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import common_3d as c3d  # noqa: E402
import guard_pilot as gp  # noqa: E402


VARIANT_DEFAULTS = {
    7.0: 13.0,
    11.7: 22.8,
    14.0: 28.0,
}


def _wing_le_point_1505(s: float, side: int, half_span: float, root_x: float) -> Vector:
    """Swept gull-arch bat-wing leading edge for 1505 Il Grande Uccello, s in [0, 1]."""
    x_abs = root_x + s * (half_span - root_x)
    span_scale = half_span / 5.85
    knuckle_s = 0.42
    if s <= knuckle_s:
        u = s / knuckle_s
        y = 0.88 - 0.16 * u + 0.18 * math.sin(u * math.pi * 0.5)
        z = 0.24 + 0.36 * math.sin(u * math.pi * 0.5) * math.sqrt(span_scale)
    else:
        u = (s - knuckle_s) / (1.0 - knuckle_s)
        y = 0.90 - (1.08 * span_scale) * (u ** 1.28)
        z = 0.24 + (0.36 * math.sqrt(span_scale)) * (1.0 - 0.58 * (u ** 1.55))
    return Vector((side * x_abs, y, z))


def _raw_chord_1505(s: float) -> float:
    """Authentic Leonardo bat-wing planform chord with 6 scalloped membrane bays."""
    env = 0.86 + 0.24 * math.sin(math.pi * min(1.0, s * 1.15)) - 0.72 * (s ** 2.05)
    env = max(0.26, env)
    n_bays = 6.0
    bay_phase = (s * n_bays) % 1.0
    scallop = 1.0 - 0.13 * math.sin(math.pi * bay_phase)
    return env * scallop


def _membrane_z_1505(s: float, le_z: float, ch: float, v: float) -> float:
    """Exact centerline Z height of the 1505 slightly cambered cream-parchment membrane."""
    vc = max(0.0, min(1.0, v))
    bay_billow = 0.012 * math.sin(math.pi * ((s * 6.0) % 1.0)) if s > 0.0 else 0.0
    camber_z = (0.026 * ch + bay_billow) * math.sin(math.pi * vc) * (1.0 - 0.25 * vc)
    return le_z + 0.018 * (1.0 - vc) + camber_z - 0.03 * vc


def _build_waist_wineskin(
    center_w: Vector,
    pitch_deg: float,
    mats: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> List[bpy.types.Object]:
    """Build an authentic plump inflatable cognac-leather waist wineskin (buoyancy ring) around the guard's waist.

    Inner void clears guard waist (rx=0.225, ry=0.215) comfortably so 0 BVHTree overlap with guard armor/belt!
    """
    rot_m = Matrix.Rotation(math.radians(-pitch_deg), 4, "X")
    xf = Matrix.Translation(center_w) @ rot_m

    # Snug plump stitched elliptical torus bladder (outer rx=0.316, ry=0.304 -> clears Guard waist AND AFrameAftBrace!)
    n_major = 28
    n_minor = 16
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    for i in range(n_major):
        th = 2.0 * math.pi * i / n_major
        ct, st = math.cos(th), math.sin(th)
        rx_maj, ry_maj = 0.280, 0.280
        cx, cy = rx_maj * ct, ry_maj * st
        nx, ny = ct / rx_maj, st / ry_maj
        nl = math.hypot(nx, ny)
        nx, ny = nx / nl, ny / nl
        pouch_swell = 0.048 * (0.90 + 0.12 * (ct * ct) + 0.05 * math.cos(6.0 * th))
        ring = []
        for j in range(n_minor):
            ph = 2.0 * math.pi * j / n_minor
            cp, sp = math.cos(ph), math.sin(ph)
            p_loc = Vector((cx + nx * pouch_swell * cp, cy + ny * pouch_swell * cp, pouch_swell * 1.12 * sp))
            ring.append(bm.verts.new(xf @ p_loc))
        rings.append(ring)

    for i in range(n_major):
        inext = (i + 1) % n_major
        for j in range(n_minor):
            jnext = (j + 1) % n_minor
            f = bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]))
            f.loops[0][uv_layer].uv = (i / n_major, j / n_minor)
            f.loops[1][uv_layer].uv = ((i + 1) / n_major, j / n_minor)
            f.loops[2][uv_layer].uv = ((i + 1) / n_major, (j + 1) / n_minor)
            f.loops[3][uv_layer].uv = (i / n_major, (j + 1) / n_minor)
    wineskin_body = c3d._finalize_bmesh(bm, "SM_1505_GuardWaistWineskin", mats["MAT_Leather_Wineskin_1505"], col, smooth=True)

    cinch_pts = []
    for k in range(29):
        th = 2.0 * math.pi * k / 28.0
        ct, st = math.cos(th), math.sin(th)
        rx_c, ry_c = 0.280 + 0.050, 0.280 + 0.048
        cinch_pts.append(xf @ Vector((rx_c * ct, ry_c * st, 0.0)))
    cinch_belt = c3d.build_tube(
        "SM_1505_GuardWineskinBelt",
        cinch_pts,
        0.009,
        mats["MAT_Leather_Rawhide"],
        col,
        segs=10,
    )

    n_p0 = xf @ Vector((0.21, 0.21, 0.02))
    n_p1 = xf @ Vector((0.28, 0.28, 0.05))
    nozzle = c3d.build_tube(
        "SM_1505_GuardWineskinNozzle",
        [n_p0, n_p0.lerp(n_p1, 0.65), n_p1],
        [0.018, 0.013, 0.016],
        mats["MAT_Wood_HoneyKeel_1505"],
        col,
        segs=12,
    )
    return [wineskin_body, cinch_belt, nozzle]


def build_grande_uccello_1505(
    span_m: float = 11.70,
    target_area_m2: float | None = None,
    out_glb: Path | None = None,
) -> dict:
    if target_area_m2 is None:
        if round(span_m, 1) in VARIANT_DEFAULTS:
            target_area_m2 = VARIANT_DEFAULTS[round(span_m, 1)]
        else:
            target_area_m2 = 1.95 * span_m

    c3d.reset_scene()
    mats = c3d.create_material_library()

    col_root = c3d.ensure_collection("COL_GrandeUccello_1505")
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
    root_x = 0.16

    n_span = 49
    ss = [i / (n_span - 1) for i in range(n_span)]
    xs_abs = [root_x + s * (half_span - root_x) for s in ss]
    raw_chords = [_raw_chord_1505(s) for s in ss]
    raw_half_area = sum(
        0.5 * (raw_chords[i] + raw_chords[i + 1]) * (xs_abs[i + 1] - xs_abs[i])
        for i in range(n_span - 1)
    )
    center_chord = raw_chords[0]
    chord_scale = target_area_m2 / (2.0 * raw_half_area + 2.0 * root_x * center_chord)
    root_chord_m = raw_chords[0] * chord_scale

    # ------------------------------------------------------------------
    # 1. Central Honey-Wood Keel, Kingpost & Suspended Pilot A-Frame
    # ------------------------------------------------------------------
    keel_front_y = 1.04
    keel_aft_y = 0.88 - root_chord_m - 0.09
    keel_z = 0.182

    def _keel_z_at(y_val: float) -> float:
        t_k = (y_val - keel_aft_y) / max(keel_front_y - keel_aft_y, 1e-4)
        return (keel_z - 0.02) + 0.036 * t_k

    add_obj(
        c3d.build_box_beam(
            "SM_1505_CentralKeel",
            (0.0, keel_aft_y, keel_z - 0.02),
            (0.0, keel_front_y, keel_z + 0.016),
            0.072,
            0.084,
            mats["MAT_Wood_HoneyKeel_1505"],
            col_frame,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_NoseYokeCollar",
            (0.0, 0.80, _keel_z_at(0.80)),
            (0.0, 0.96, _keel_z_at(0.96)),
            0.094,
            0.098,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.005,
        ),
        "govde",
    )
    for b_idx, by_bolt in enumerate([0.825, 0.935]):
        add_obj(
            c3d.build_tube(
                f"SM_1505_NoseYokeBolt_{b_idx:02d}",
                [(-0.054, by_bolt, _keel_z_at(by_bolt) - 0.022), (0.054, by_bolt, _keel_z_at(by_bolt) - 0.022)],
                0.0075,
                mats["MAT_Metal_AgedBrass"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_NoseProwFerrule",
            (0.0, 1.00, _keel_z_at(1.00)),
            (0.0, 1.055, _keel_z_at(1.055)),
            0.086,
            0.096,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.004,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_1505_NoseProw",
            [(0.0, 1.03, _keel_z_at(1.03)), (0.0, keel_front_y + 0.28, keel_z + 0.045)],
            [0.036, 0.012],
            mats["MAT_Wood_HoneyKeel_1505"],
            col_frame,
            segs=14,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_PulleyCrossbeam",
            (-0.18, 0.72, keel_z - 0.048),
            (0.18, 0.72, keel_z - 0.048),
            0.048,
            0.044,
            mats["MAT_Wood_HoneyKeel_1505"],
            col_frame,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_AFrameApexCollar",
            (0.0, 0.51, _keel_z_at(0.51)),
            (0.0, 0.61, _keel_z_at(0.61)),
            0.090,
            0.096,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.005,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_1505_AFrameApexBolt",
            [(-0.052, 0.56, _keel_z_at(0.56) - 0.020), (0.052, 0.56, _keel_z_at(0.56) - 0.020)],
            0.0075,
            mats["MAT_Metal_AgedBrass"],
            col_hw,
            segs=10,
        ),
        "govde",
    )

    kingpost_top = Vector((0.0, 0.36, keel_z + 0.90))
    add_obj(
        c3d.build_tube(
            "SM_1505_Kingpost",
            [(0.0, 0.36, _keel_z_at(0.36)), kingpost_top],
            [0.028, 0.018],
            mats["MAT_Wood_Spruce_1505"],
            col_frame,
            segs=12,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_KingpostBaseCollar",
            (0.0, 0.315, _keel_z_at(0.315)),
            (0.0, 0.405, _keel_z_at(0.405)),
            0.088,
            0.094,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.004,
        ),
        "govde",
    )
    v_kp = max(0.0, min(1.0, (0.88 - 0.36) / max(root_chord_m, 1e-4)))
    z_mem_kp = _membrane_z_1505(0.0, 0.24, root_chord_m, v_kp)
    add_obj(
        c3d.build_lashing_collar(
            "SM_1505_KingpostGrommet",
            (0.0, 0.36, z_mem_kp - 0.004),
            (0.0, 0.36, z_mem_kp + 0.034),
            0.0315,
            mats["MAT_Leather_Rawhide"],
            col_wings,
            wraps=2,
            steps_per_wrap=6,
            segs=16,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_HarnessKeelCollar",
            (0.0, -0.24, _keel_z_at(-0.24)),
            (0.0, -0.16, _keel_z_at(-0.16)),
            0.088,
            0.094,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.004,
        ),
        "govde",
    )
    add_obj(
        c3d.build_box_beam(
            "SM_1505_AftBraceKeelCollar",
            (0.0, -1.665, _keel_z_at(-1.665)),
            (0.0, -1.575, _keel_z_at(-1.575)),
            0.088,
            0.094,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            bevel_w=0.004,
        ),
        "govde",
    )

    # Suspended pilot control A-frame & leather harness (generous clearance for Castle Guard + waist wineskin!)
    bar_y = 0.28
    bar_z = -1.12
    bar_half_w = 0.50
    aframe_top_pts = {}
    aframe_bot_pts = {}
    lever_rope_pts = {}
    lever_grip_info = {}
    lever_objs: Dict[str, List[bpy.types.Object]] = {"L": [], "R": []}
    stirrup_objs: Dict[str, List[bpy.types.Object]] = {"L": [], "R": []}
    stirrup_contact_info = {}

    for side, tag in [(-1, "L"), (1, "R")]:
        p_top = Vector((side * 0.020, 0.56, _keel_z_at(0.56) - 0.022))
        p_bot = Vector((side * bar_half_w, bar_y, bar_z))
        aframe_top_pts[side] = p_top
        aframe_bot_pts[side] = p_bot

        add_obj(
            c3d.build_tube(
                f"SM_1505_AFrameLeg_{tag}",
                [p_top, p_bot],
                [0.024, 0.021],
                mats["MAT_Wood_Spruce_1505"],
                col_frame,
                segs=12,
            ),
            "govde",
        )
        add_obj(
            c3d.build_tube(
                f"SM_1505_AFrameAftBrace_{tag}",
                [(side * 0.022, -1.62, _keel_z_at(-1.62) - 0.014), p_top.lerp(p_bot, 0.92)],
                [0.020, 0.018],
                mats["MAT_Wood_Spruce_1505"],
                col_frame,
                segs=10,
            ),
            "govde",
        )
        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_AftBraceLash_{tag}",
                p_top.lerp(p_bot, 0.895),
                p_top.lerp(p_bot, 0.945),
                0.0265,
                mats["MAT_Leather_Rawhide"],
                col_hw,
                wraps=3,
                steps_per_wrap=6,
                segs=16,
            ),
            "govde",
        )
        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_ControlBarLash_{tag}",
                p_top.lerp(p_bot, 0.955),
                p_bot,
                0.0265,
                mats["MAT_Leather_Rawhide"],
                col_hw,
                wraps=2,
                steps_per_wrap=6,
                segs=16,
            ),
            "govde",
        )
        # Ergonomic side hand-control lever anchored on A-frame leg (t=0.60), canted cleanly aft-outboard
        # away from AFrameLeg so 5 wrapped fingers clear the diagonal strut with >35 mm room!
        leg_pivot = p_top.lerp(p_bot, 0.60)
        leg_tip = leg_pivot + Vector((side * 0.058, -0.065, 0.285))
        leg_dir = (leg_tip - leg_pivot).normalized()
        grip_c = leg_pivot.lerp(leg_tip, 0.60)
        # Lower seesaw actuation tail extending below lever pivot (z=-0.96, 10 cm below PulleyLegBracket) -> clean 90 deg pulley redirect!
        horn_tip = leg_pivot + Vector((side * 0.055, -0.02, -0.35))
        lever_rope_pts[side] = horn_tip
        lever_grip_info[tag] = (grip_c, leg_dir, 0.0155)

        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_LeverPivotCollar_{tag}",
                p_top.lerp(p_bot, 0.57),
                p_top.lerp(p_bot, 0.63),
                0.029,
                mats["MAT_Leather_Rawhide"],
                col_hw,
                wraps=3,
            ),
            "govde",
        )
        lv_obj = add_obj(
            c3d.build_tube(
                f"SM_1505_ControlLever_{tag}",
                [leg_pivot, leg_tip],
                [0.017, 0.015],
                mats["MAT_Wood_HoneyKeel_1505"],
                col_hw,
                segs=12,
            ),
            "govde",
        )
        add_obj(
            c3d.build_tube(
                f"SM_1505_ControlLeverHorn_{tag}",
                [leg_pivot, horn_tip],
                [0.014, 0.011],
                mats["MAT_Wood_HoneyKeel_1505"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        lever_objs[tag] = [lv_obj]

        # Leather harness suspension straps descending cleanly outside AFrameAftBrace into PilotHarnessSling!
        add_obj(
            c3d.build_tube(
                f"SM_1505_HarnessHangStrap_{tag}",
                [
                    (side * 0.016, -0.20, _keel_z_at(-0.20) - 0.032),
                    (side * 0.024, -0.21, _keel_z_at(-0.20) - 0.068),
                    (side * 0.325, -0.26, -0.28),
                    (side * 0.405, -0.28, -0.56),
                    (side * 0.405, -0.28, -0.74),
                    (side * 0.315, -0.28, -0.82),
                ],
                0.015,
                mats["MAT_Leather_Rawhide"],
                col_frame,
                segs=10,
            ),
            "govde",
        )

    add_obj(
        c3d.build_tube(
            "SM_1505_ControlBar",
            [(-bar_half_w - 0.06, bar_y, bar_z), (bar_half_w + 0.06, bar_y, bar_z)],
            0.020,
            mats["MAT_Wood_HoneyKeel_1505"],
            col_frame,
            segs=12,
        ),
        "govde",
    )

    # Wide stitched leather pilot saddle sling cradling UNDER the Guard's hips/thighs cleanly (0 BVH overlap!)
    sling_pts = []
    for k in range(19):
        a = math.pi * k / 18.0
        sx = -0.315 * math.cos(a)
        sy = -0.28 - 0.04 * math.sin(a)
        sz = -0.80 - 0.24 * (math.sin(a) ** 0.72)
        sling_pts.append((sx, sy, sz))
    add_obj(
        c3d.build_tube(
            "SM_1505_PilotHarnessSling",
            sling_pts,
            0.026,
            mats["MAT_Leather_Rawhide"],
            col_frame,
            segs=12,
        ),
        "govde",
    )
    # Snug leather dorsal cross-strap tying twin hang straps neatly behind the Guard's upper back (clear above wineskin!)
    add_obj(
        c3d.build_tube(
            "SM_1505_HarnessBelt_00",
            [
                (-0.362, -0.27, -0.40),
                (-0.18, -0.34, -0.40),
                (0.0, -0.355, -0.40),
                (0.18, -0.34, -0.40),
                (0.362, -0.27, -0.40),
            ],
            0.015,
            mats["MAT_Leather_Rawhide"],
            col_frame,
            segs=10,
        ),
        "govde",
    )

    # Wide U-shaped Foot Stirrup loops at natural athletic stance (knee bend ~55 deg, boots standing squarely on wood bars!)
    st_foot_y = -0.16
    st_foot_z = -1.44
    for side, tag in [(-1, "L"), (1, "R")]:
        sx_in = side * 0.022
        sx_out = side * 0.285
        st_rope = add_obj(
            c3d.build_tube(
                f"SM_1505_FootStirrup_{tag}",
                [
                    (side * 0.240, -0.305, -0.975),
                    (sx_out, st_foot_y - 0.04, st_foot_z + 0.28),
                    (sx_out, st_foot_y, st_foot_z),
                    (sx_in, st_foot_y, st_foot_z),
                    (sx_in, st_foot_y - 0.04, st_foot_z + 0.28),
                    (side * 0.080, -0.318, -1.036),
                ],
                0.009,
                mats["MAT_Rope_Hemp"],
                col_hw,
                segs=8,
            ),
            "govde",
        )
        st_tread = add_obj(
            c3d.build_tube(
                f"SM_1505_FootStirrupBar_{tag}",
                [(sx_in, st_foot_y, st_foot_z), (sx_out, st_foot_y, st_foot_z)],
                0.012,
                mats["MAT_Wood_HoneyKeel_1505"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        stirrup_objs[tag] = [st_rope, st_tread]
        stirrup_contact_info[tag] = Vector((side * 0.152, st_foot_y, st_foot_z + 0.013))

    # ------------------------------------------------------------------
    # 2. Split Central Root Cream-Parchment Bridge + Dual Swept Bat-Wings
    # ------------------------------------------------------------------
    sculta_hw_map = {
        "Pulley": mats["MAT_Wood_Pulley_Hardwood"],
        "WroughtIron": mats["MAT_Metal_WroughtIron"],
        "Brass": mats["MAT_Metal_AgedBrass"],
    }

    knuckle_s = 0.42
    n_chord = 11
    root_le_recess = 0.052
    c_le_l = _wing_le_point_1505(0.0, -1, half_span, root_x)
    c_le_r = _wing_le_point_1505(0.0, 1, half_span, root_x)
    c_le_mid = (c_le_l + c_le_r) * 0.5

    # Split center bridge cleanly at X=0 (±0.0006 m) into sol_kanat & sag_kanat!
    for side, tag, p_a, p_b in [
        (-1, "L", c_le_l, Vector((-0.0006, c_le_mid.y, c_le_mid.z))),
        (1, "R", Vector((0.0006, c_le_mid.y, c_le_mid.z)), c_le_r),
    ]:
        wgrp = "sol_kanat" if side == -1 else "sag_kanat"
        c_grid: List[List[Tuple[float, float, float]]] = []
        for k_x in range(3):
            tx = k_x / 2.0
            le_p = p_a.lerp(p_b, tx)
            le_y_eff = le_p.y - root_le_recess
            row = []
            for j in range(n_chord):
                v = j / (n_chord - 1)
                camber_z = 0.026 * root_chord_m * math.sin(math.pi * v) * (1.0 - 0.25 * v)
                row.append((le_p.x, le_y_eff - v * (root_chord_m - root_le_recess), le_p.z + 0.018 * (1.0 - v) + camber_z - 0.03 * v))
            c_grid.append(row)
        cmem = add_obj(
            c3d.build_membrane_sheet(
                f"SM_1505_LinenCenter_{tag}",
                c_grid,
                mats["MAT_Fabric_Linen_Starched"],
                col_wings,
                thickness=0.005,
            ),
            wgrp,
        )
        wing_membranes.append(cmem)

    for side, tag in [(-1, "L"), (1, "R")]:
        wgrp = "sol_kanat" if side == -1 else "sag_kanat"
        le_pts = [_wing_le_point_1505(s, side, half_span, root_x) for s in ss]

        def _spar_rad_1505(s_val: float) -> float:
            return 0.034 * (1.0 - 0.56 * (s_val ** 1.15))

        knuckle_pt = _wing_le_point_1505(knuckle_s, side, half_span, root_x)
        ex_kn_dir = (
            _wing_le_point_1505(knuckle_s + 0.035, side, half_span, root_x)
            - _wing_le_point_1505(knuckle_s - 0.035, side, half_span, root_x)
        ).normalized()
        kn_scale = 0.90
        kn_orig, kn_rot, (ex_kn, _, ez_kn), kn_sock = c3d.align_knuckle_hinge(knuckle_pt, ex_kn_dir, scale=kn_scale)
        add_obj(
            c3d.import_sculta_glb(
                "knuckle_hinge.glb",
                f"SM_1505_KnuckleHinge_{tag}",
                location=(kn_orig.x, kn_orig.y, kn_orig.z),
                rotation_deg=kn_rot,
                scale=(kn_scale, kn_scale, kn_scale),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            wgrp,
        )

        p_stub_0 = Vector((0.0, 0.876, _keel_z_at(0.88) + 0.008))
        p_stub_1 = le_pts[0]
        add_obj(
            c3d.build_tube(
                f"SM_1505_RootSparStub_{tag}",
                [p_stub_0, p_stub_0.lerp(p_stub_1, 0.90)],
                [0.034, 0.034],
                mats["MAT_Wood_Spruce_1505"],
                col_wings,
                segs=16,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_RootLashing_{tag}",
                p_stub_0.lerp(p_stub_1, 0.29),
                p_stub_0.lerp(p_stub_1, 1.00),
                0.0395,
                mats["MAT_Leather_Rawhide"],
                col_wings,
                wraps=4,
                steps_per_wrap=8,
                segs=18,
            ),
            wgrp,
        )

        kn_in_x = abs(kn_sock["in_mouth"].x)
        kn_out_x = abs(kn_sock["out_mouth"].x)
        r_kn = _spar_rad_1505(knuckle_s)

        in_pts = [p_stub_0.lerp(p_stub_1, 0.78)]
        in_rads = [0.034]
        for s_val, pt in zip(ss, le_pts):
            if abs(pt.x) < kn_in_x - 0.025:
                in_pts.append(pt)
                in_rads.append(_spar_rad_1505(s_val))
        in_pts.extend([kn_sock["in_mouth"], kn_sock["in_stop"]])
        in_rads.extend([r_kn, r_kn])
        add_obj(
            c3d.build_tube(
                f"SM_1505_MainSparInboard_{tag}",
                in_pts,
                in_rads,
                mats["MAT_Wood_Spruce_1505"],
                col_wings,
                segs=16,
            ),
            wgrp,
        )

        out_pts = [kn_sock["out_stop"], kn_sock["out_mouth"]]
        out_rads = [r_kn, r_kn]
        for s_val, pt in zip(ss, le_pts):
            if abs(pt.x) > kn_out_x + 0.025:
                out_pts.append(pt)
                out_rads.append(_spar_rad_1505(s_val))
        add_obj(
            c3d.build_tube(
                f"SM_1505_MainSparOutboard_{tag}",
                out_pts,
                out_rads,
                mats["MAT_Wood_Spruce_1505"],
                col_wings,
                segs=16,
            ),
            wgrp,
        )

        thumb_base = kn_sock["out_mouth"] + ex_kn * 0.055
        thumb_tip = thumb_base + Vector((side * 0.14, 0.34, 0.08))
        add_obj(
            c3d.build_tube(
                f"SM_1505_BatThumb_{tag}",
                [thumb_base, thumb_tip],
                [0.020, 0.009],
                mats["MAT_Wood_Spruce_1505"],
                col_wings,
                segs=10,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_BatThumbLash_{tag}",
                thumb_base - ex_kn * 0.028,
                thumb_base + ex_kn * 0.028,
                r_kn + 0.0045,
                mats["MAT_Leather_Rawhide"],
                col_wings,
                wraps=2,
                steps_per_wrap=6,
                segs=16,
            ),
            wgrp,
        )

        grid: List[List[Tuple[float, float, float]]] = []
        te_pts: List[Vector] = []
        for idx_s, s in enumerate(ss):
            le = le_pts[idx_s]
            ch = raw_chords[idx_s] * chord_scale
            root_rec = root_le_recess * math.exp(-((s / 0.032) ** 2))
            kn_dist = (le - knuckle_pt).length
            kn_recess = 0.060 * math.exp(-((kn_dist / 0.28) ** 4))
            le_rec = max(root_rec, kn_recess)
            le_y_eff = le.y - le_rec
            row = []
            for j in range(n_chord):
                v = j / (n_chord - 1)
                y_pt = le_y_eff - v * (ch - le_rec)
                z_pt = _membrane_z_1505(s, le.z, ch, v)
                row.append((le.x, y_pt, z_pt))
            grid.append(row)
            te_pts.append(Vector(row[-1]))

        mem = add_obj(
            c3d.build_membrane_sheet(
                f"SM_1505_LinenMembrane_{tag}",
                grid,
                mats["MAT_Fabric_Linen_Starched"],
                col_wings,
                thickness=0.005,
            ),
            wgrp,
        )
        wing_membranes.append(mem)

        rib_s_targets = [0.04, 0.17, 0.31, 0.49, 0.65, 0.80, 0.96]
        s_in_max = max(0.22, (abs(kn_sock["in_mouth"].x) - 0.13 - root_x) / (half_span - root_x))
        s_out_min = min(0.68, (abs(kn_sock["out_mouth"].x) + 0.17 - root_x) / (half_span - root_x))
        for r_idx, rs in enumerate(rib_s_targets):
            si = min(n_span - 1, int(round(rs * (n_span - 1))))
            te_target = te_pts[si]
            if r_idx < 2:
                s_anc = rs
            elif r_idx == 2:
                s_anc = min(rs, s_in_max)
            else:
                s_anc = min(0.95, max(s_out_min + 0.08 * (r_idx - 3), s_out_min + (rs - s_out_min) * 0.45))
            anchor = _wing_le_point_1505(s_anc, side, half_span, root_x)
            rib_pts = []
            rib_rads = []
            for k in range(11):
                t = k / 10.0
                p = anchor.lerp(te_target, t)
                s_loc = max(0.0, min(1.0, (abs(p.x) - root_x) / (half_span - root_x)))
                le_loc = _wing_le_point_1505(s_loc, side, half_span, root_x)
                ch_loc = _raw_chord_1505(s_loc) * chord_scale
                v_loc = max(0.0, min(1.0, (le_loc.y - p.y) / max(ch_loc, 1e-4)))
                rad_k = 0.019 * (1.0 - 0.50 * t)
                p.z = _membrane_z_1505(s_loc, le_loc.z, ch_loc, v_loc) - (rad_k + 0.012)
                rib_pts.append(p)
                rib_rads.append(rad_k)
            add_obj(
                c3d.build_tube(
                    f"SM_1505_BambooRib_{tag}_{r_idx:02d}",
                    rib_pts,
                    rib_rads,
                    mats["MAT_Wood_Bamboo_Reed"],
                    col_wings,
                    segs=10,
                ),
                wgrp,
            )
            t_dir = (rib_pts[1] - rib_pts[0]).normalized()
            add_obj(
                c3d.build_lashing_collar(
                    f"SM_1505_RibLash_{tag}_{r_idx:02d}",
                    rib_pts[0] + t_dir * 0.015,
                    rib_pts[0] + t_dir * 0.090,
                    0.0215,
                    mats["MAT_Leather_Rawhide"],
                    col_wings,
                    wraps=2,
                    steps_per_wrap=6,
                    segs=12,
                ),
                wgrp,
            )

        te_rope_pts = [Vector((p.x, p.y, p.z - 0.005)) for p in te_pts]
        add_obj(
            c3d.build_tube(
                f"SM_1505_TrailingRope_{tag}",
                te_rope_pts,
                0.007,
                mats["MAT_Rope_Hemp"],
                col_wings,
                segs=8,
            ),
            wgrp,
        )

        # ------------------------------------------------------------------
        # 3. Pulley & Warp Rope Rigging (clear of pilot arms & A-frame!)
        # ------------------------------------------------------------------
        eye_up = Vector((side * 0.13, 0.72, keel_z - 0.100))
        add_obj(
            c3d.build_tube(
                f"SM_1505_PulleyKeelPin_{tag}",
                [(side * 0.13, 0.72, keel_z - 0.068), eye_up],
                0.007,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        p_ctrl_mount = aframe_top_pts[side].lerp(aframe_bot_pts[side], 0.78)
        add_obj(
            c3d.build_lashing_collar(
                f"SM_1505_PulleyLegCollar_{tag}",
                aframe_top_pts[side].lerp(aframe_bot_pts[side], 0.755),
                aframe_top_pts[side].lerp(aframe_bot_pts[side], 0.805),
                0.029,
                mats["MAT_Leather_Rawhide"],
                col_hw,
                wraps=3,
            ),
            "govde",
        )
        p_ctrl_tip = p_ctrl_mount + Vector((side * 0.04, 0.22, 0.0))
        add_obj(
            c3d.build_box_beam(
                f"SM_1505_PulleyLegBracket_{tag}",
                p_ctrl_mount,
                p_ctrl_tip,
                0.036,
                0.040,
                mats["MAT_Wood_HoneyKeel_1505"],
                col_hw,
            ),
            "govde",
        )
        eye_ctrl = p_ctrl_tip + Vector((0.0, -0.015, -0.056))
        add_obj(
            c3d.build_tube(
                f"SM_1505_PulleyFramePin_{tag}",
                [p_ctrl_tip + Vector((0.0, -0.015, -0.018)), eye_ctrl],
                0.007,
                mats["MAT_Metal_WroughtIron"],
                col_hw,
                segs=10,
            ),
            "govde",
        )
        warp_pt = _wing_le_point_1505(0.78, side, half_span, root_x) + Vector((0.0, -0.45, -0.02))

        p_up_est = eye_up - Vector((0.0, 0.0, 0.112 * 0.88))
        p_ctrl, rot_ctrl, arc_ctrl = c3d.solve_pulley_frame_and_arc(
            lever_rope_pts[side], eye_ctrl, p_up_est, scale=0.82, rope_radius=0.006, prefer_vertical_z=True, n_arc=13
        )
        p_up, rot_up, arc_up = c3d.solve_pulley_frame_and_arc(
            arc_ctrl[-1], eye_up, warp_pt, scale=0.88, rope_radius=0.006, prefer_vertical_z=True, n_arc=13
        )
        p_ctrl, rot_ctrl, arc_ctrl = c3d.solve_pulley_frame_and_arc(
            lever_rope_pts[side], eye_ctrl, arc_up[0], scale=0.82, rope_radius=0.006, prefer_vertical_z=True, n_arc=13
        )
        p_up, rot_up, arc_up = c3d.solve_pulley_frame_and_arc(
            arc_ctrl[-1], eye_up, warp_pt, scale=0.88, rope_radius=0.006, prefer_vertical_z=True, n_arc=13
        )

        add_obj(
            c3d.import_sculta_glb(
                "renaissance_pulley.glb",
                f"SM_1505_PulleyKeel_{tag}",
                location=(p_up.x, p_up.y, p_up.z),
                rotation_deg=rot_up,
                scale=(0.88, 0.88, 0.88),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            "govde",
        )
        add_obj(
            c3d.import_sculta_glb(
                "renaissance_pulley.glb",
                f"SM_1505_PulleyFrame_{tag}",
                location=(p_ctrl.x, p_ctrl.y, p_ctrl.z),
                rotation_deg=rot_ctrl,
                scale=(0.82, 0.82, 0.82),
                mat_map=sculta_hw_map,
                col=col_hw,
            ),
            "govde",
        )

        eye_top_obj, eye_top_c = c3d.build_rigging_eye(
            f"SM_1505_KnuckleEyeTop_{tag}",
            kn_sock["pin_top"] - ez_kn * 0.002,
            ez_kn,
            ex_kn,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            ring_radius=0.013,
            wire_radius=0.0042,
        )
        eye_bot_obj, eye_bot_c = c3d.build_rigging_eye(
            f"SM_1505_KnuckleEyeBot_{tag}",
            kn_sock["pin_bot"] + ez_kn * 0.002,
            -ez_kn,
            ex_kn,
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            ring_radius=0.013,
            wire_radius=0.0042,
        )
        add_obj(eye_top_obj, wgrp)
        add_obj(eye_bot_obj, wgrp)

        outer_stay_pt = _wing_le_point_1505(0.75, side, half_span, root_x)
        r_out_stay = _spar_rad_1505(0.75)
        outer_eye_obj, outer_eye_c = c3d.build_rigging_eye(
            f"SM_1505_OuterStayEye_{tag}",
            outer_stay_pt + Vector((0.0, 0.0, r_out_stay - 0.002)),
            (0.0, 0.0, 1.0),
            (side, 0.0, 0.0),
            mats["MAT_Metal_WroughtIron"],
            col_hw,
            ring_radius=0.011,
            wire_radius=0.0038,
            ring_segs=10,
            tube_segs=6,
        )
        add_obj(outer_eye_obj, wgrp)
        add_obj(
            c3d.build_tube(
                f"SM_1505_UpperStayIn_{tag}",
                [kingpost_top, eye_top_c + ez_kn * 0.004],
                0.0065,
                mats["MAT_Rope_Hemp"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_tube(
                f"SM_1505_UpperStayOut_{tag}",
                [kingpost_top, outer_eye_c + Vector((0.0, 0.0, 0.004))],
                0.0055,
                mats["MAT_Rope_Hemp"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )
        bar_stay_pt = Vector((side * (bar_half_w + 0.048), bar_y, bar_z))
        add_obj(
            c3d.build_tube(
                f"SM_1505_LowerStayIn_{tag}",
                [bar_stay_pt, eye_bot_c - ez_kn * 0.004],
                0.007,
                mats["MAT_Rope_Hemp"],
                col_hw,
                segs=8,
            ),
            wgrp,
        )
        add_obj(
            c3d.build_tube(
                f"SM_1505_WarpControlRope_{tag}",
                [lever_rope_pts[side], *arc_ctrl, *arc_up, warp_pt],
                0.006,
                mats["MAT_Rope_Hemp"],
                col_hw,
                segs=8,
            ),
            "govde",
        )

    add_obj(
        c3d.build_tube(
            "SM_1505_KingpostForeStay",
            [kingpost_top, (0.0, keel_front_y + 0.08, keel_z + 0.04)],
            0.006,
            mats["MAT_Rope_Hemp"],
            col_hw,
            segs=8,
        ),
        "govde",
    )
    add_obj(
        c3d.build_tube(
            "SM_1505_KingpostAftStay",
            [kingpost_top, (0.0, keel_aft_y + 0.03, _keel_z_at(keel_aft_y + 0.03) + 0.036)],
            0.006,
            mats["MAT_Rope_Hemp"],
            col_hw,
            segs=8,
        ),
        "govde",
    )

    # ------------------------------------------------------------------
    # 4. Castle Guard Pilot + Inflatable Leather Waist Wineskin (`manken`)
    # ------------------------------------------------------------------
    aircraft_objs_before_guard = list(all_objs)
    arm, guard_raw_mesh = gp.import_castle_guard(scale_factor=0.80, col=col_pilot)

    hips_1505 = Vector((0.0, -0.18, -0.76))
    torso_diag = gp.pose_torso_and_visor(
        arm,
        hips_world_pos=hips_1505,
        hips_pitch_deg=34.0,
        spine_arch_deg=(-4.0, -5.0, -5.0),
        visor_pitch_deg=0.0,
    )
    arm_diags = {}
    leg_diags = {}
    for side, tag in ((-1, "L"), (1, "R")):
        g_pt, g_axis, g_rad = lever_grip_info[tag]
        palm = Vector((0.94 if tag == "L" else -0.94, -0.32, 0.0)).normalized()
        pole = Vector((-0.88 if tag == "L" else 0.88, -0.35, -0.55)).normalized()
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
            clavicle_reach_deg=(0.0, 0.0, -4.0 if tag == "L" else 4.0),
            base_finger_curl_deg=(58.0, 76.0, 60.0),
        )
        leg_diags[tag] = gp.pose_leg_and_boot_zero_overlap(
            arm,
            guard_raw_mesh,
            stirrup_objs[tag],
            side=tag,
            sole_contact_w=stirrup_contact_info[tag],
            sole_outward_normal_w=(0.0, 0.0, -1.0),
            toe_dir_w=(0.0, 1.0, 0.0),
            knee_pole_w=(0.0, 1.0, 0.25),
            scale_factor=0.80,
            sole_along_toe_raw=0.072,
        )

    # Inflatable leather wineskin around the Guard's waist belt (`manken` group — clear of Guard AND ALL aircraft struts!)
    waist_center = gp.bone_head_world(arm, "mixamorig:Spine") + Vector((0.0, +0.010, +0.015))
    wineskin_objs = _build_waist_wineskin(waist_center, pitch_deg=18.0, mats=mats, col=col_pilot)
    for wo in wineskin_objs:
        add_obj(wo, "manken")

    guard_obj = add_obj(gp.bake_guard_to_static_mesh(arm, guard_raw_mesh, "SM_Guard_Pilot", col_pilot), "manken")

    # Verify BOTH Guard vs (Aircraft + Wineskin) AND every Wineskin mesh vs Aircraft (0/0 across ALL `manken` meshes!)
    bvh_report = gp.verify_guard_bvh_overlaps(
        guard_obj,
        aircraft_objs_before_guard + wineskin_objs,
        report_nearest_prefixes=(
            "SM_1505_ControlLever",
            "SM_1505_FootStirrup",
            "SM_1505_CentralKeel",
            "SM_1505_AFrameLeg",
            "SM_1505_AFrameAftBrace",
            "SM_1505_PilotHarnessSling",
            "SM_1505_HarnessBelt",
            "SM_1505_GuardWaistWineskin",
        ),
    )
    wineskin_overlaps = {}
    for wo in wineskin_objs:
        w_rep = gp.verify_guard_bvh_overlaps(wo, aircraft_objs_before_guard)
        for k, v in w_rep["overlaps"].items():
            wineskin_overlaps[f"{wo.name} x {k}"] = v
    bvh_report["wineskin_aircraft_overlaps"] = wineskin_overlaps
    bvh_report["total_overlapping_meshes"] += len(wineskin_overlaps)
    bvh_report["total_overlapping_tri_pairs"] += sum(wineskin_overlaps.values())

    metrics = c3d.compute_scene_metrics(all_objs, wing_membranes)
    metrics["model"] = f"grande-uccello-1505-{span_m:.1f}m"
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
    parser.add_argument("--span", type=float, default=11.70, help="Wingspan in meters (7.0, 11.7, 14.0)")
    parser.add_argument("--area", type=float, default=None, help="Target wing area in m^2")
    parser.add_argument("--out", type=Path, default=c3d.ASSETS_3D_DIR / "grande-uccello-1505.glb")
    parser.add_argument("--metrics-json", type=Path, default=None)
    args = parser.parse_args(argv)

    metrics = build_grande_uccello_1505(span_m=args.span, target_area_m2=args.area, out_glb=args.out)
    print("METRICS_JSON:", json.dumps(metrics))
    if args.metrics_json:
        args.metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
