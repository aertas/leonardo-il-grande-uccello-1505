"""Re-applicable Multi-Shot Camera Staging, Shallow DOF, Camera Shakify & Pinhole Framing Audit (Faz 3B.2).

Follows `three-d-mise-en-scene` & `three-d-staging`:
  - Creates all cameras in dedicated `STAGING_CAMERAS` collection (never touches geometry/materials).
  - Binds exact frame-grid timeline markers for clean cuts.
  - Animates physical DOF focus target per shot.
  - Applies & bakes subtle `camera_shakify` CC0 presets (`INVESTIGATION` / `THE_CLOSEUP`) to plain keyframes
    so the delivered .blend works with `--disable-autoexec` and has organic micro-motion without dizzying jitter.
  - Runs Pinhole Projection Framing Check on first/mid/last frames of every shot and outputs `framing_report.json`.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

sys.dont_write_bytecode = True

EXPLODED_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(EXPLODED_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLODED_SCRIPTS_DIR))

import lookdev_blueprint as lb


@dataclass
class ShotSpec:
    shot_id: str
    f_start: int
    f_end: int
    lens: float
    fstop: float
    loc_keys: List[Tuple[int, Tuple[float, float, float]]]
    tgt_keys: List[Tuple[int, Tuple[float, float, float]]]
    effect: str
    prediction: str
    shake_preset: str = "INVESTIGATION"
    shake_influence: float = 0.075
    shake_speed: float = 0.70
    framing_check_mode: str = "subject_center"  # "full_aircraft" | "macro_target" | "guard_full" | "guard_bust"


def _ease_in_out(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _sample_polyline(keys: List[Tuple[int, Tuple[float, float, float]]], frame: int) -> Vector:
    if frame <= keys[0][0]:
        return Vector(keys[0][1])
    if frame >= keys[-1][0]:
        return Vector(keys[-1][1])
    for i in range(len(keys) - 1):
        f0, p0 = keys[i]
        f1, p1 = keys[i + 1]
        if f0 <= frame <= f1:
            u = (frame - f0) / max(1, f1 - f0)
            return Vector(p0).lerp(Vector(p1), _ease_in_out(u))
    return Vector(keys[-1][1])


def _apply_and_bake_camera_shake(cam_obj: bpy.types.Object, shot: ShotSpec) -> bool:
    """Apply Camera Shakify CC0 preset and bake directly to plain F-curves (zero leftover drivers)."""
    if shot.shake_influence <= 0.001:
        return False
    try:
        if "camera_shakify" not in bpy.context.preferences.addons:
            bpy.ops.preferences.addon_enable(module="camera_shakify")
    except Exception:
        return False

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = cam_obj
    cam_obj.select_set(True)
    bpy.ops.object.camera_shake_add()
    shake = cam_obj.camera_shakes[-1]
    shake.shake_type = shot.shake_preset
    shake.influence = shot.shake_influence
    shake.scale = 1.0
    shake.speed = shot.shake_speed
    shake.offset = float(shot.f_start) * 0.13

    bpy.ops.nla.bake(
        frame_start=shot.f_start,
        frame_end=shot.f_end,
        step=1,
        only_selected=True,
        visual_keying=True,
        clear_constraints=True,
        clear_parents=False,
        use_current_action=True,
        bake_types={"OBJECT"},
    )
    # Remove shakify items & any leftover drivers so scene is 100% script-free
    while len(cam_obj.camera_shakes) > 0:
        bpy.ops.object.camera_shake_remove()
    if cam_obj.animation_data and cam_obj.animation_data.drivers:
        for drv in list(cam_obj.animation_data.drivers):
            cam_obj.animation_data.drivers.remove(drv)
    return True


def build_shots_and_markers(
    shots: Sequence[ShotSpec],
    use_camera_shakify: bool = True,
) -> Dict[str, bpy.types.Object]:
    """Create cameras + DOF focus empties + timeline markers for a multi-shot EDL."""
    sc = bpy.context.scene
    cam_col = lb.get_or_create_collection("STAGING_CAMERAS")

    # Eski kameraları ve marker'ları temizle (idempotent staging script sözleşmesi!)
    for mk in list(sc.timeline_markers):
        sc.timeline_markers.remove(mk)
    for o in list(cam_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    cameras: Dict[str, bpy.types.Object] = {}
    for shot in shots:
        cam_data = bpy.data.cameras.new(f"CAM_{shot.shot_id}")
        cam_data.type = "PERSP"
        cam_data.lens = shot.lens
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.05
        cam_data.clip_end = 150.0
        cam_data.dof.use_dof = True
        cam_data.dof.aperture_fstop = shot.fstop

        cam_obj = bpy.data.objects.new(f"CAM_{shot.shot_id}", cam_data)
        cam_col.objects.link(cam_obj)

        tgt_empty = bpy.data.objects.new(f"DOF_{shot.shot_id}", None)
        tgt_empty.empty_display_size = 0.15
        cam_col.objects.link(tgt_empty)
        cam_data.dof.focus_object = tgt_empty

        # Her karede pürüzsüz spline yönelimi (keskin hedef kilitli + sıfır gimbal sapma)
        for f in range(shot.f_start, shot.f_end + 1):
            loc = _sample_polyline(shot.loc_keys, f)
            tgt = _sample_polyline(shot.tgt_keys, f)
            cam_obj.location = loc
            cam_obj.rotation_mode = "XYZ"
            cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
            cam_obj.keyframe_insert("location", frame=f)
            cam_obj.keyframe_insert("rotation_euler", frame=f)

            tgt_empty.location = tgt
            tgt_empty.keyframe_insert("location", frame=f)

        if use_camera_shakify:
            _apply_and_bake_camera_shake(cam_obj, shot)

        mk = sc.timeline_markers.new(f"M_{shot.shot_id}", frame=shot.f_start)
        mk.camera = cam_obj
        cameras[shot.shot_id] = cam_obj

    sc.camera = cameras[shots[0].shot_id]
    return cameras


# ---------------------------------------------------------------------------
# EDL SHOT DEFINITIONS FOR ALL 4 CLIPS
# ---------------------------------------------------------------------------

def get_shots_1505() -> List[ShotSpec]:
    """Clip 2 (Pilot): 1505 Il Grande Uccello — 4 intentional shots, 285 frames (9.50s @ 30fps)."""
    return [
        ShotSpec(
            shot_id="S01_1505_Core",
            f_start=1,
            f_end=55,
            lens=42.0,
            fstop=4.5,
            loc_keys=[
                (1, (3.65, 3.85, 1.35)),
                (55, (2.60, 3.15, 0.92)),
            ],
            tgt_keys=[
                (1, (0.0, 0.05, -0.18)),
                (55, (0.0, 0.25, -0.10)),
            ],
            effect="Establish AERTAS Blueprint space and central spruce keel + A-frame structural core.",
            prediction="Viewer immediately identifies the central keel spine, kingpost and triangular A-frame cockpit forming from zero.",
            shake_preset="INVESTIGATION",
            shake_influence=0.06,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S02_1505_BoltsMacro",
            f_start=56,
            f_end=101,
            lens=82.0,
            fstop=2.8,
            loc_keys=[
                (56, (1.18, 1.62, 0.52)),
                (101, (0.98, 1.48, 0.42)),
            ],
            tgt_keys=[
                (56, (0.02, 0.78, 0.19)),
                (101, (0.02, 0.74, 0.19)),
            ],
            effect="Shallow-DOF mechanical macro emphasizing wrought-iron collars and coaxially-driven brass bolts.",
            prediction="Viewer clearly watches wrought-iron collars slide on and brass bolts spin coaxially into the nose yoke and apex.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.045,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S03_1505_KnuckleMacro",
            f_start=102,
            f_end=152,
            lens=72.0,
            fstop=3.0,
            loc_keys=[
                (102, (2.35, 2.75, 1.12)),
                (128, (3.15, 2.45, 1.05)),
                (152, (3.65, 2.55, 1.12)),
            ],
            tgt_keys=[
                (102, (1.85, 0.90, 0.52)),
                (128, (2.55, 0.90, 0.60)),
                (152, (2.78, 0.80, 0.58)),
            ],
            effect="Coaxial precision tracking on the Sculta knuckle hinge as inboard and outboard spruce spars lock home.",
            prediction="Viewer sees MainSparInboard, Sculta KnuckleHinge, and MainSparOutboard slide coaxially into the forged socket.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.045,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S04_1505_RippleHero",
            f_start=153,
            f_end=285,
            lens=35.0,
            fstop=5.0,
            loc_keys=[
                (153, (8.60, 7.60, 4.10)),
                (210, (9.40, 10.40, 3.65)),
                (252, (8.20, 11.80, 2.75)),
                (285, (6.80, 12.60, 2.35)),
            ],
            tgt_keys=[
                (153, (0.25, -0.10, 0.12)),
                (210, (-0.10, -0.15, -0.02)),
                (252, (-0.25, -0.15, -0.14)),
                (285, (-0.30, -0.15, -0.14)),
            ],
            effect="Continuous elevated pull-back hero sweep unifying 14-rib fan ripple, linen unfurl and Castle Guard + wineskin reveal.",
            prediction="Viewer sees all 14 bamboo ribs fan outward, parchment linen unfurl onto ribs, and Kale Muhafizi + wineskin lock into the full 11.7m wing silhouette.",
            shake_preset="INVESTIGATION",
            shake_influence=0.055,
            framing_check_mode="full_aircraft",
        ),
    ]


def get_shots_1487() -> List[ShotSpec]:
    """Clip 1: 1487 Ornithopter — 4 intentional shots, 240 frames (8.00s @ 30fps)."""
    return [
        ShotSpec(
            shot_id="S01_1487_Chassis",
            f_start=1,
            f_end=49,
            lens=42.0,
            fstop=4.5,
            loc_keys=[
                (1, (3.20, 3.40, 1.35)),
                (49, (2.45, 2.85, 0.95)),
            ],
            tgt_keys=[
                (1, (0.0, 0.05, -0.05)),
                (49, (0.0, 0.22, 0.05)),
            ],
            effect="Establish dark walnut skid chassis, crossbeams, buoyancy bag and gantry tower.",
            prediction="Viewer reads the heavy walnut bed-frame, buoyancy bag and dual gantry masts assembling on Blueprint space.",
            shake_preset="INVESTIGATION",
            shake_influence=0.06,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S02_1487_CopperBoltsMacro",
            f_start=50,
            f_end=88,
            lens=80.0,
            fstop=2.8,
            loc_keys=[
                (50, (1.28, 1.72, 0.64)),
                (88, (1.12, 1.56, 0.52)),
            ],
            tgt_keys=[
                (50, (0.24, 0.56, 0.34)),
                (88, (0.26, 0.54, 0.22)),
            ],
            effect="Tight macro on wrought-iron gantry node collar, 4 coaxial copper bolts and copper hand lever grip.",
            prediction="Viewer sees forged collars seat and four copper gantry bolts drive coaxially with bright metallic glints.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.045,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S03_1487_HingesMacro",
            f_start=89,
            f_end=128,
            lens=68.0,
            fstop=3.0,
            loc_keys=[
                (89, (1.65, 2.55, 1.05)),
                (128, (3.25, 2.48, 1.08)),
            ],
            tgt_keys=[
                (89, (1.15, 0.72, 0.50)),
                (128, (2.52, 0.88, 0.65)),
            ],
            effect="Track from forged shoulder hinge out to starboard Sculta knuckle hinge as dark spruce spars lock home.",
            prediction="Viewer follows coaxial spar insertion through both shoulder and knuckle sockets.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.045,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S04_1487_FlapHero",
            f_start=129,
            f_end=240,
            lens=35.0,
            fstop=5.0,
            loc_keys=[
                (129, (7.60, 6.80, 3.50)),
                (185, (8.60, 9.40, 3.20)),
                (240, (6.60, 11.20, 2.45)),
            ],
            tgt_keys=[
                (129, (0.20, -0.08, 0.20)),
                (185, (-0.15, -0.08, 0.12)),
                (240, (-0.25, -0.08, 0.08)),
            ],
            effect="Continuous elevated pull-back hero arc capturing 12-rib fan wave, copper-red cables, dark oiled canvas & prone Guard.",
            prediction="Viewer sees dark oiled canvas seat over ribs and prone Castle Guard lock onto the copper hand levers and foot pedals.",
            shake_preset="INVESTIGATION",
            shake_influence=0.055,
            framing_check_mode="full_aircraft",
        ),
    ]


def get_shots_morph() -> List[ShotSpec]:
    """Clip 3: 1505 -> 2026 Disassembly & Carbon Re-Weave — 4 dramatic shots, 285 frames (9.50s @ 30fps)."""
    return [
        ShotSpec(
            shot_id="S01_Morph_1505Strip",
            f_start=1,
            f_end=112,
            lens=35.0,
            fstop=4.8,
            loc_keys=[
                (1, (8.20, 12.20, 2.95)),
                (55, (9.40, 8.80, 3.45)),
                (112, (8.20, 5.60, 2.95)),
            ],
            tgt_keys=[
                (1, (-0.25, -0.15, -0.05)),
                (55, (-0.15, -0.20, 0.05)),
                (112, (0.0, -0.35, 0.02)),
            ],
            effect="Golden Caliper-Laser sweep initiates leaf-by-leaf disassembly of 1505 from warm parchment into Blueprint space.",
            prediction="Viewer clearly sees 1505 peel back membrane, ribs outer-to-inner, spars and frame cleanly rather than abruptly vanishing.",
            shake_preset="INVESTIGATION",
            shake_influence=0.055,
            framing_check_mode="full_aircraft",
        ),
        ShotSpec(
            shot_id="S02_Morph_CarbonCore",
            f_start=113,
            f_end=172,
            lens=48.0,
            fstop=3.5,
            loc_keys=[
                (113, (3.85, 2.65, 1.05)),
                (172, (3.25, 2.15, 0.25)),
            ],
            tgt_keys=[
                (113, (0.0, -0.25, -0.08)),
                (172, (0.0, -0.35, -0.45)),
            ],
            effect="Medium close-up showcasing 2026 carbon tail boom drive-in, Sculta CNC hub, carbon speedbar & open gold dorsal harness.",
            prediction="Viewer reads the modern twill carbon tubes, CNC aluminum hub and open gold/carbon dorsal harness assembling.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.05,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S03_Morph_TTailAndNACA",
            f_start=173,
            f_end=218,
            lens=48.0,
            fstop=3.6,
            loc_keys=[
                (173, (6.20, -8.20, 2.40)),
                (218, (7.40, -6.80, 2.75)),
            ],
            tgt_keys=[
                (173, (0.0, -3.15, 0.42)),
                (218, (0.35, -1.95, 0.45)),
            ],
            effect="Dedicated rear-3/4 payoff angle highlighting the TWO MISSING PARTS: fixed T-tail (-8.39 deg) and thick split NACA 4412 wings.",
            prediction="Viewer unmistakably sees the fixed T-tail lock onto the long carbon boom and thick matte-carbon + gold/indigo NACA wings seat.",
            shake_preset="THE_CLOSEUP",
            shake_influence=0.05,
            framing_check_mode="macro_target",
        ),
        ShotSpec(
            shot_id="S04_Morph_2026Hero",
            f_start=219,
            f_end=285,
            lens=34.0,
            fstop=5.0,
            loc_keys=[
                (219, (10.40, 9.80, 3.40)),
                (256, (9.40, 11.40, 2.85)),
                (285, (8.20, 12.60, 2.55)),
            ],
            tgt_keys=[
                (219, (-0.15, -1.25, 0.05)),
                (256, (-0.25, -1.35, 0.02)),
                (285, (-0.30, -1.35, 0.02)),
            ],
            effect="Grand full-span & full-tail 3/4 hero orbit as titanium wires tighten and Castle Guard glides into the open carbon harness.",
            prediction="Viewer sees the complete 11m matte-carbon NACA wing, 5.8m T-tail and prone Castle Guard framed wingtip-to-tailtip.",
            shake_preset="INVESTIGATION",
            shake_influence=0.05,
            framing_check_mode="full_aircraft",
        ),
    ]


def get_shots_guard() -> List[ShotSpec]:
    """Clip 4: Kale Muhafizi Clean 360-deg Full-Body Turntable Only (180 frames = 6.00s @ 30fps, ADR-017)."""
    return [
        ShotSpec(
            shot_id="S01_Guard_Turntable360",
            f_start=1,
            f_end=180,
            lens=58.0,
            fstop=5.0,
            loc_keys=[
                (1, (0.0, 6.90, 0.96)),
                (180, (0.0, 6.90, 0.96)),
            ],
            tgt_keys=[
                (1, (0.0, 0.0, 0.80)),
                (180, (0.0, 0.0, 0.80)),
            ],
            effect="Clean seamless 360-degree full-body studio turntable on Blueprint brass plinth (no face zoom, ideal for Flow / NB3 reference).",
            prediction="Viewer inspects the AERTAS-crested Castle Guard full silhouette, armor, indigo/gold tabard and boots across a clean 360 deg loop.",
            shake_preset="INVESTIGATION",
            shake_influence=0.0,  # Turntable sabit müze kamerası!
            framing_check_mode="guard_full",
        ),
    ]


# ---------------------------------------------------------------------------
# PINHOLE PROJECTION FRAMING CHECK (`three-d-mise-en-scene` §4)
# ---------------------------------------------------------------------------

def audit_shot_framing(
    shots: Sequence[ShotSpec],
    cameras: Dict[str, bpy.types.Object],
    subject_objs: Sequence[bpy.types.Object],
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Project subject bounding points into each shot camera on first/mid/last frames."""
    sc = bpy.context.scene
    report: Dict[str, object] = {"shots": [], "warnings": []}

    for shot in shots:
        cam = cameras[shot.shot_id]
        sample_frames = sorted(set([shot.f_start, (shot.f_start + shot.f_end) // 2, shot.f_end]))
        s_entry = {
            "shot_id": shot.shot_id,
            "range": [shot.f_start, shot.f_end],
            "duration_s": round((shot.f_end - shot.f_start + 1) / sc.render.fps, 2),
            "lens_mm": shot.lens,
            "fstop": shot.fstop,
            "effect": shot.effect,
            "prediction": shot.prediction,
            "checks": [],
        }

        for f in sample_frames:
            sc.frame_set(f)
            bpy.context.view_layer.update()

            vis_objs = [o for o in subject_objs if o.type == "MESH" and not o.hide_render]
            if not vis_objs:
                s_entry["checks"].append({"frame": f, "visible_meshes": 0})
                continue

            xs, ys, zs = [], [], []
            for o in vis_objs:
                for corner in o.bound_box:
                    w = o.matrix_world @ Vector(corner)
                    ndc = world_to_camera_view(sc, cam, w)
                    xs.append(ndc.x)
                    ys.append(ndc.y)
                    zs.append(ndc.z)

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            cov_w = max(0.0, min(1.0, max_x) - max(0.0, min_x))
            cov_h = max(0.0, min(1.0, max_y) - max(0.0, min_y))
            clipped = (min_x < 0.01 or max_x > 0.99 or min_y < 0.01 or max_y > 0.99)

            chk = {
                "frame": f,
                "visible_meshes": len(vis_objs),
                "ndc_x": [round(min_x, 3), round(max_x, 3)],
                "ndc_y": [round(min_y, 3), round(max_y, 3)],
                "frame_coverage_w": round(cov_w, 3),
                "frame_coverage_h": round(cov_h, 3),
                "any_corner_outside": clipped,
            }
            s_entry["checks"].append(chk)

            # Tam uçak hero veya tam gövde turntable karelerinde taşma uyarısı ver
            if shot.framing_check_mode in ("full_aircraft", "guard_full") and f == shot.f_end and clipped:
                report["warnings"].append(
                    f"{shot.shot_id} f={f}: subject slightly outside frame ndc_x={chk['ndc_x']} ndc_y={chk['ndc_y']}"
                )
            if shot.framing_check_mode in ("full_aircraft", "guard_full") and f == shot.f_end and cov_w < 0.30 and cov_h < 0.30:
                report["warnings"].append(
                    f"{shot.shot_id} f={f}: subject coverage too small ({cov_w:.2f}x{cov_h:.2f})"
                )

        report["shots"].append(s_entry)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
