"""Faz 3B.1 Cycles CUDA Diagnostic Renderer:
  1. 3-Aircraft Color & Silhouette Comparison Card (1487 vs 1505 vs 2026 side-by-side)
  2. 8-Angle Macro Diagnostic Sheet PER AIRCRAFT:
     [1] Sol El Tutuş Makro        [2] Sağ El Tutuş Makro
     [3] Ayak-Üzengi Makro         [4] Miğfer Vizör Bakışı
     [5] Tam Yan Profil            [6] Üst Omuz-Kiriş Açıklığı
     [7] Ön Görünüm                [8] 3/4 Hero

Imports the ACTUAL exported .glb files (end-to-end glTF round-trip verification).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True


def setup_cycles(samples: int = 40, res_x: int = 720, res_y: int = 720) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    gpu_found = False
    for dev in prefs.devices:
        use_dev = dev.type == "CUDA"
        dev.use = use_dev
        if use_dev:
            gpu_found = True
    sc.cycles.device = "GPU" if gpu_found else "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    sc.view_settings.exposure = 0.20


def setup_studio(center: Vector, radius: float, min_z: float) -> bpy.types.Object:
    sc = bpy.context.scene
    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    # Mid-neutral cool architectural studio gray (makes dark 1487, bright 1505 AND matte black 2026 ALL pop!)
    bg.inputs["Color"].default_value = (0.64, 0.66, 0.70, 1.0)
    bg.inputs["Strength"].default_value = 0.92
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=radius * 12.0, location=(center.x, center.y, min_z - 0.14))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    fmat = bpy.data.materials.new("MAT_StudioFloor")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.73, 0.75, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.98
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.04
    floor.data.materials.append(fmat)
    floor.hide_render = True

    def add_area(name: str, loc: Tuple[float, float, float], energy: float, size: float, color: Tuple[float, float, float], tgt: Vector = center):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        sc.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (tgt - lobj.location).to_track_quat("-Z", "Y").to_euler()
        return lobj

    r = max(radius, 3.0)
    add_area("LGT_Key", (center.x + 1.4 * r, center.y + 1.5 * r, center.z + 1.6 * r), 460.0 * (r / 4.0) ** 2, r * 0.9, (1.0, 0.97, 0.92))
    add_area("LGT_Fill", (center.x - 1.6 * r, center.y + 1.0 * r, center.z + 0.9 * r), 240.0 * (r / 4.0) ** 2, r * 1.3, (0.88, 0.93, 1.0))
    add_area("LGT_Rim", (center.x - 0.7 * r, center.y - 1.8 * r, center.z + 1.3 * r), 300.0 * (r / 4.0) ** 2, r * 0.8, (1.0, 0.98, 0.95))
    add_area("LGT_UnderFill", (center.x, center.y + 0.6 * r, center.z - 1.5 * r), 190.0 * (r / 4.0) ** 2, r * 1.5, (0.95, 0.96, 1.0))
    # Dedicated local cockpit fill so under-wing Castle Guard macro shots are crystal clear!
    add_area("LGT_CockpitFront", (0.8, 1.6, 0.2), 65.0, 1.4, (1.0, 0.98, 0.94), tgt=Vector((0.0, 0.0, -0.35)))
    add_area("LGT_CockpitSide", (-1.4, 0.6, -0.2), 45.0, 1.4, (0.92, 0.96, 1.0), tgt=Vector((0.0, 0.0, -0.35)))
    return floor


def get_bounds(meshes: List[bpy.types.Object]) -> Tuple[Vector, Vector, int]:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    tris = 0
    bpy.context.view_layer.update()
    for o in meshes:
        o.data.calc_loop_triangles()
        tris += len(o.data.loop_triangles)
        for v in o.data.vertices:
            w = o.matrix_world @ v.co
            for k in range(3):
                mins[k] = min(mins[k], w[k])
                maxs[k] = max(maxs[k], w[k])
    return mins, maxs, tris


def aim(cam_obj: bpy.types.Object, loc: Sequence[float], target: Sequence[float], up_axis: str = "Y") -> None:
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", up_axis).to_euler()


def _label_tile(src: Path, dst: Path, text: str, w: int, h: int, badge_color: str = "#F5C400") -> None:
    subprocess.run(
        [
            "convert",
            str(src),
            "-stroke", "#2A2942", "-strokewidth", "2", "-fill", "none",
            "-draw", f"rectangle 0,0 {w - 1},{h - 1}",
            "-stroke", "none", "-fill", "rgba(13,12,26,0.86)",
            "-draw", f"rectangle 0,0 {w - 1},46",
            "-fill", badge_color,
            "-draw", "rectangle 0,0 8,46",
            "-fill", "#F6F5FF", "-pointsize", "18", "-gravity", "NorthWest",
            "-annotate", "+18+13", text,
            str(dst),
        ],
        check=True,
    )


def render_8view_macro_sheet(
    glb_path: Path,
    metrics_json: Path,
    out_png: Path,
    model_key: str,
    title: str,
    samples: int = 40,
) -> Dict[str, Path]:
    """Render all 8 required macro & full-view diagnostic angles for one aircraft and composite a 4x2 sheet."""
    meta = json.loads(metrics_json.read_text(encoding="utf-8"))
    pose = meta["pilot_pose"]
    bvh = meta["guard_bvh"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(samples=samples, res_x=720, res_y=720)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    mins, maxs, tris = get_bounds(meshes)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    radius = size.length * 0.5

    floor = setup_studio(center, radius, mins.z)
    cam_d = bpy.data.cameras.new("DiagCam")
    cam = bpy.data.objects.new("DiagCam", cam_d)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    # Derive exact macro focus points from exported pilot pose!
    # Note: Blender glTF importer maps glTF Y-up back to Blender Z-up identically (+X right, +Y nose, +Z up)!
    w_L = Vector(pose["arms"]["L"]["wrist_world"])
    w_R = Vector(pose["arms"]["R"]["wrist_world"])
    h_head = Vector(pose["torso"]["head_world"])
    hips = Vector(pose["torso"]["hips_world"])
    toe_L = Vector(pose["legs"]["L"]["toe_world"])
    toe_R = Vector(pose["legs"]["R"]["toe_world"])
    sh_L = Vector(pose["torso"]["shoulders_L_world"])

    # Compute tight handle grip focus points directly from exported metrics (`grip_center_world`)!
    grip_L = Vector(pose["arms"]["L"].get("grip_center_world", [-0.32, 0.45, 0.0]))
    grip_R = Vector(pose["arms"]["R"].get("grip_center_world", [0.32, 0.45, 0.0]))
    if model_key == "1487":
        foot_tgt = Vector((0.0, -1.00, -0.04))
        foot_cam = Vector((0.76, -1.42, 0.14))
        visor_tgt = h_head + Vector((0.0, 0.06, 0.12))
        visor_cam = visor_tgt + Vector((0.04, 0.44, -0.02))
        side_tgt = Vector((0.0, -0.18, 0.02))
        side_cam = Vector((2.65, -0.18, 0.02))
        side_scale = 2.65
        top_tgt = Vector((0.0, 0.16, 0.14))
        top_cam = Vector((0.0, 0.16, 2.60))
        top_scale = 1.65
        l_cam = grip_L + Vector((-0.30, 0.38, 0.14))
        r_cam = grip_R + Vector((0.30, 0.38, 0.14))
    elif model_key == "1505":
        foot_tgt = Vector((0.0, -0.16, -1.40))
        foot_cam = Vector((0.78, 0.36, -1.44))
        visor_tgt = h_head + Vector((0.0, 0.04, 0.12))
        visor_cam = visor_tgt + Vector((0.52, 0.88, -0.02))
        side_tgt = Vector((0.0, -0.06, -0.64))
        side_cam = Vector((2.85, -0.06, -0.64))
        side_scale = 2.55
        top_tgt = Vector((0.0, 0.04, -0.35))
        top_cam = Vector((0.0, -0.82, 0.08))
        top_scale = 1.55
        l_cam = grip_L + Vector((-0.30, 0.38, 0.12))
        r_cam = grip_R + Vector((0.30, 0.38, 0.12))
    else:  # 2026
        foot_tgt = Vector((0.0, -1.12, -0.88))
        foot_cam = Vector((0.78, -1.52, -0.76))
        visor_tgt = h_head + Vector((0.0, 0.06, 0.12))
        visor_cam = visor_tgt + Vector((0.46, 0.88, 0.06))
        side_tgt = Vector((0.0, -0.30, -0.72))
        side_cam = Vector((2.65, -0.30, -0.72))
        side_scale = 2.45
        top_tgt = Vector((0.0, -0.12, -0.60))
        top_cam = Vector((0.0, -0.95, -0.10))
        top_scale = 1.65
        l_cam = grip_L + Vector((-0.24, 0.38, 0.16))
        r_cam = grip_R + Vector((0.24, 0.38, 0.16))

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"faz3b1_{model_key}_"))
    saved_hero = out_png.with_name(f"faz3b1-{model_key}-hero.png")
    saved_cockpit = out_png.with_name(f"faz3b1-{model_key}-cockpit-side.png")

    try:
        tiles: List[Tuple[str, Path]] = []

        def snap_persp(name: str, label: str, loc, tgt, lens: float = 65.0, show_floor: bool = False) -> Path:
            cam_d.type = "PERSP"
            cam_d.lens = lens
            floor.hide_render = not show_floor
            for l_name in ("LGT_CockpitFront", "LGT_CockpitSide"):
                l_obj = bpy.data.objects.get(l_name)
                if l_obj is not None:
                    l_obj.hide_render = show_floor
            aim(cam, loc, tgt)
            p = tmp_dir / f"{name}.png"
            bpy.context.scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            tiles.append((label, p))
            return p

        def snap_ortho(name: str, label: str, loc, tgt, ortho_scale: float, rot_euler=None) -> Path:
            cam_d.type = "ORTHO"
            cam_d.ortho_scale = ortho_scale
            floor.hide_render = True
            if rot_euler is not None:
                cam.location = Vector(loc)
                cam.rotation_euler = rot_euler
            else:
                aim(cam, loc, tgt)
            p = tmp_dir / f"{name}.png"
            bpy.context.scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            tiles.append((label, p))
            return p

        # 1. Sol El Tutuş Makro
        snap_persp("01_hand_L", "1 · SOL EL TUTUS MAKRO", l_cam, grip_L, lens=64.0)
        # 2. Sağ El Tutuş Makro
        snap_persp("02_hand_R", "2 · SAG EL TUTUS MAKRO", r_cam, grip_R, lens=64.0)
        # 3. Ayak-Üzengi Makro
        snap_persp("03_foot", "3 · AYAK-UZENGI MAKRO", foot_cam, foot_tgt, lens=65.0)
        # 4. Miğfer Vizör Bakışı
        snap_persp("04_visor", "4 · MIGFER VIZOR BAKISI", visor_cam, visor_tgt, lens=46.0 if model_key == "1487" else 62.0)
        # 5. Tam Yan Profil (Cockpit + Pilot)
        p_side = snap_ortho("05_side", "5 · TAM YAN PROFIL (KOKPIT)", side_cam, side_tgt, ortho_scale=side_scale)
        shutil.copy2(p_side, saved_cockpit)

        # 6. Üst Omuz-Kiriş Açıklığı (temporarily hide wing membranes ONLY on 1505/2026 so overhead shoulder-keel-Aframe clearance is 100% unobstructed!)
        hidden_for_top = []
        if model_key in ("1505", "2026"):
            for o in meshes:
                if any(k in o.name for k in ("LinenMembrane", "LinenCenter", "MainWing_NACA4412", "CarbonMainSpar")):
                    o.hide_render = True
                    hidden_for_top.append(o)
            snap_ortho("06_top_clear", "6 · UST OMUZ-KIRIS ACIKLIGI (ZAR GIZLI)", (0.0, top_tgt.y, 2.8), top_tgt, ortho_scale=1.55, rot_euler=(0.0, 0.0, 0.0))
            for o in hidden_for_top:
                o.hide_render = False
        else:
            snap_ortho("06_top_clear", "6 · UST OMUZ-KIRIS ACIKLIGI", (0.0, top_tgt.y, 2.8), top_tgt, ortho_scale=1.55, rot_euler=(0.0, 0.0, 0.0))

        # 7. Ön Görünüm (Full Front Span + Cockpit Symmetry)
        snap_ortho("07_front", "7 · ON GORUNUM (SIMETRI)", (center.x, maxs.y + radius * 3.0, center.z), center, ortho_scale=max(size.x, size.z) * 1.15)

        # 8. 3/4 Hero (Full Wingtip-to-Wingtip Beauty Shot with Studio Floor)
        dist = max(size.x, size.y) * 1.38
        hero_loc = Vector((center.x + dist * 0.56, center.y + dist * 0.72, center.z + dist * 0.34))
        p_hero = snap_persp("08_hero", "8 · 3/4 STUDIO HERO", hero_loc, center + Vector((0, 0, -0.05 * size.z)), lens=42.0, show_floor=True)
        shutil.copy2(p_hero, saved_hero)

        # Label all 8 tiles and assemble 4x2 diagnostic sheet
        labeled = []
        for idx, (lbl, p_img) in enumerate(tiles):
            out_l = tmp_dir / f"lbl_{idx:02d}.png"
            _label_tile(p_img, out_l, lbl, 720, 720)
            labeled.append(str(out_l))

        grid_img = tmp_dir / "grid_4x2.png"
        subprocess.run(
            ["montage", *labeled, "-tile", "4x2", "-geometry", "720x720+0+0", str(grid_img)],
            check=True,
        )

        ov_meshes = bvh["total_overlapping_meshes"]
        ov_tris = bvh["total_overlapping_tri_pairs"]
        visor_p = pose["torso"]["visor_pitch_deg_actual"]
        banner = (
            f"{title}   |   BVHTree Overlap: {ov_meshes} mesh / {ov_tris} tri   |   "
            f"Visor Pitch: {visor_p:+.1f} deg   |   Span {size.x:.2f}m   Tris {tris:,}"
        )
        out_png.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "convert",
                "-size", "2880x74", "xc:#0D0C1A",
                "-fill", "#F5C400", "-draw", "rectangle 0,70 2880,74",
                "-fill", "#F6F5FF", "-pointsize", "26", "-gravity", "West",
                "-annotate", "+28+0", banner,
                str(grid_img),
                "-append",
                str(out_png),
            ],
            check=True,
        )
        print(f"RENDERED 8-VIEW MACRO SHEET: {out_png} ({out_png.stat().st_size // 1024} KB)")
        return {"sheet": out_png, "hero": saved_hero, "cockpit": saved_cockpit}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_color_comparison_card(hero_map: Dict[str, Dict[str, Path]], out_png: Path) -> None:
    """Assemble 3-aircraft side-by-side color & silhouette comparison card (Hero row + Cockpit profile row)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="faz3b1_cmp_"))
    try:
        cols = [
            ("1487", "1487 ORNITOPTER · Koyu Ceviz + Yagli Cadir Bezi + Kirmizi-Bakir", "#D94E28"),
            ("1505", "1505 BUYUK KUS · Krem-Parsomen + Bal Koknar/Bambu + Deri Tulum", "#E8C87E"),
            ("2026", "2026 MODERN KARBON · Mat Siyah Karbon + Altin/Mor + Sabit Kuyruk", "#5B5CE6"),
        ]
        row1 = []
        row2 = []
        for key, label, accent in cols:
            h_lbl = tmp_dir / f"h_{key}.png"
            c_lbl = tmp_dir / f"c_{key}.png"
            _label_tile(hero_map[key]["hero"], h_lbl, label, 720, 720, badge_color=accent)
            _label_tile(hero_map[key]["cockpit"], c_lbl, f"{key} · KOKPIT YAN PROFIL & KALE MUHAFIZI", 720, 720, badge_color=accent)
            row1.append(str(h_lbl))
            row2.append(str(c_lbl))

        grid = tmp_dir / "cmp_grid.png"
        subprocess.run(
            ["montage", *row1, *row2, "-tile", "3x2", "-geometry", "720x720+0+0", str(grid)],
            check=True,
        )
        subprocess.run(
            [
                "convert",
                "-size", "2160x76", "xc:#0D0C1A",
                "-fill", "#F5C400", "-draw", "rectangle 0,72 2160,76",
                "-fill", "#F6F5FF", "-pointsize", "27", "-gravity", "West",
                "-annotate", "+28+0", "FAZ 3B.1 · 3 UCAK RENK / MALZEME / SILUET KARSILASTIRMA KARTI (1487 vs 1505 vs 2026)",
                str(grid),
                "-append",
                str(out_png),
            ],
            check=True,
        )
        print(f"RENDERED COLOR COMPARISON CARD: {out_png} ({out_png.stat().st_size // 1024} KB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_grip_axial_qa_sheet(
    in_dir: Path,
    metrics_dir: Path,
    out_png: Path,
    samples: int = 36,
) -> None:
    """Render permanent 4x3 axial bar cross-section + 3/4 macro QA sheet proving 360-deg wrap across all 3 aircraft."""
    specs = [
        ("1487", "ornithopter-1487.glb", "metrics-1487.json", "#D94E28"),
        ("1505", "grande-uccello-1505.glb", "metrics-1505.json", "#E8C87E"),
        ("2026", "uccello-modern-2026.glb", "metrics-2026.json", "#5B5CE6"),
    ]
    tmp_dir = Path(tempfile.mkdtemp(prefix="faz3b1_axial_"))
    try:
        tiles: List[str] = []
        for key, glb_name, met_name, accent in specs:
            meta = json.loads((metrics_dir / met_name).read_text(encoding="utf-8"))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            setup_cycles(samples=samples, res_x=540, res_y=540)
            bpy.ops.import_scene.gltf(filepath=str(in_dir / glb_name))
            meshes = [o for o in bpy.data.objects if o.type == "MESH"]
            mins, maxs, _ = get_bounds(meshes)
            center = (mins + maxs) * 0.5
            radius = (maxs - mins).length * 0.5
            setup_studio(center, radius, mins.z)
            cam_d = bpy.data.cameras.new("AxialCam")
            cam_d.type = "PERSP"
            cam_d.lens = 68.0
            cam = bpy.data.objects.new("AxialCam", cam_d)
            bpy.context.scene.collection.objects.link(cam)
            bpy.context.scene.camera = cam

            for side in ("L", "R"):
                ad = meta["pilot_pose"]["arms"][side]
                g_c = Vector(ad["grip_center_world"])
                t_dir = Vector(ad["thumb_dir_world"]).normalized()
                wrap_deg = ad.get("wrap_coverage_deg", 0)
                c_off = ad.get("centroid_offset_mm", 0.0)
                sign = -1 if side == "L" else 1
                if key == "2026":
                    loc_34 = g_c + Vector((sign * 0.22, 0.36, 0.14))
                    loc_ax = g_c - t_dir * 0.34 + Vector((0.0, 0.04, -0.02))
                else:
                    loc_34 = g_c + Vector((sign * 0.28, 0.36, 0.12))
                    loc_ax = g_c + t_dir * 0.34 + Vector((sign * 0.02, 0.03, 0.0))

                for vtag, loc, lbl in (
                    (f"{key}_{side}_34", loc_34, f"{key} {side} · 3/4 MAKRO & KOLCAK"),
                    (f"{key}_{side}_ax", loc_ax, f"{key} {side} · EKSENEL KESIT ({wrap_deg} deg · {c_off:.1f}mm)"),
                ):
                    aim(cam, loc, g_c)
                    raw_p = tmp_dir / f"{vtag}.png"
                    lbl_p = tmp_dir / f"{vtag}_lbl.png"
                    bpy.context.scene.render.filepath = str(raw_p)
                    bpy.ops.render.render(write_still=True)
                    _label_tile(raw_p, lbl_p, lbl, 540, 540, badge_color=accent)
                    tiles.append(str(lbl_p))

        grid = tmp_dir / "axial_grid.png"
        subprocess.run(
            ["montage", *tiles, "-tile", "4x3", "-geometry", "540x540+0+0", str(grid)],
            check=True,
        )
        subprocess.run(
            [
                "convert",
                "-size", "2160x74", "xc:#0D0C1A",
                "-fill", "#F5C400", "-draw", "rectangle 0,70 2160,74",
                "-fill", "#F6F5FF", "-pointsize", "24", "-gravity", "West",
                "-annotate", "+28+0",
                "FAZ 3B.1 · BAR EKSENEL KESIT & 360-DERECE 5-PARMAK ELDIVEN KAVRAMA QA (1487 / 1505 / 2026)",
                str(grid),
                "-append",
                str(out_png),
            ],
            check=True,
        )
        print(f"RENDERED GRIP AXIAL QA SHEET: {out_png} ({out_png.stat().st_size // 1024} KB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--only", type=str, default="", help="Optional single model key: 1487, 1505, or 2026")
    args = parser.parse_args(argv)
    metrics_dir = args.metrics_dir or args.in_dir

    specs = [
        ("1487", "ornithopter-1487.glb", "metrics-1487.json", "1487 ORNITOPTER · 8-ACILI MAKRO TESHIS"),
        ("1505", "grande-uccello-1505.glb", "metrics-1505.json", "1505 IL GRANDE UCCELLO · 8-ACILI MAKRO TESHIS"),
        ("2026", "uccello-modern-2026.glb", "metrics-2026.json", "2026 MODERN KARBON · 8-ACILI MAKRO TESHIS"),
    ]
    results: Dict[str, Dict[str, Path]] = {}
    for key, glb_name, met_name, title in specs:
        if args.only and key != args.only:
            continue
        results[key] = render_8view_macro_sheet(
            glb_path=args.in_dir / glb_name,
            metrics_json=metrics_dir / met_name,
            out_png=args.out_dir / f"faz3b1-{key}-8view-macro.png",
            model_key=key,
            title=title,
            samples=args.samples,
        )
    if not args.only:
        build_color_comparison_card(results, args.out_dir / "faz3b1-color-comparison.png")
        build_grip_axial_qa_sheet(args.in_dir, metrics_dir, args.out_dir / "faz3b1-grip-axial-qa.png", samples=args.samples)


if __name__ == "__main__":
    main()
