"""4-view Studio Cycles CUDA Renderer for exported GLB models.

Imports the ACTUAL exported .glb file (serving as an end-to-end glTF round-trip smoke test),
renders 4 orthographic/perspective views (FRONT, SIDE, TOP, PERSPECTIVE) + optional detail close-up,
and composites a clean labeled 2x2 studio sheet via ImageMagick.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_3D_DIR = SCRIPT_DIR.parent
PREVIEWS_DIR = ASSETS_3D_DIR / "previews"


def setup_cycles_cuda(samples: int = 48, res_x: int = 1200, res_y: int = 800) -> None:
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
    sc.view_settings.exposure = 0.15


def setup_studio_world_and_lights(center: Vector, radius: float, min_z: float) -> None:
    sc = bpy.context.scene
    # Soft bright architectural studio backdrop (highlights both parchment linen AND dark carbon)
    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.76, 0.77, 0.80, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Soft shadow-catcher matte studio floor below model
    bpy.ops.mesh.primitive_plane_add(size=radius * 12.0, location=(center.x, center.y, min_z - 0.12))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    fmat = bpy.data.materials.new("MAT_StudioFloor")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.80, 0.79, 0.77, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.98
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.04
    floor.data.materials.append(fmat)
    # Hide floor from orthographic side/top/front? No, keep clean light studio floor ONLY in perspective!
    floor.hide_render = True

    def add_area(name: str, loc: Tuple[float, float, float], energy: float, size: float, color: Tuple[float, float, float]):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        sc.collection.objects.link(lobj)
        lobj.location = loc
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    # 3-point gallery lighting scaled to aircraft bounding radius
    r = max(radius, 3.0)
    add_area("LGT_Key", (center.x + 1.4 * r, center.y + 1.5 * r, center.z + 1.6 * r), 420.0 * (r / 4.0) ** 2, r * 0.9, (1.0, 0.96, 0.90))
    add_area("LGT_Fill", (center.x - 1.6 * r, center.y + 0.9 * r, center.z + 0.9 * r), 210.0 * (r / 4.0) ** 2, r * 1.3, (0.86, 0.92, 1.0))
    add_area("LGT_Rim", (center.x - 0.8 * r, center.y - 1.8 * r, center.z + 1.2 * r), 260.0 * (r / 4.0) ** 2, r * 0.8, (1.0, 0.98, 0.94))
    add_area("LGT_UnderFill", (center.x, center.y + 0.4 * r, center.z - 1.5 * r), 110.0 * (r / 4.0) ** 2, r * 1.4, (0.94, 0.95, 0.98))


def get_mesh_bounds(meshes: List[bpy.types.Object]) -> Tuple[Vector, Vector, int]:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    tris = 0
    bpy.context.view_layer.update()
    for o in meshes:
        o.data.calc_loop_triangles()
        tris += len(o.data.loop_triangles)
        for v in o.data.vertices:
            w = o.matrix_world @ v.co
            mins.x = min(mins.x, w.x)
            mins.y = min(mins.y, w.y)
            mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x)
            maxs.y = max(maxs.y, w.y)
            maxs.z = max(maxs.z, w.z)
    return mins, maxs, tris


def aim_camera(cam_obj: bpy.types.Object, loc: Vector, target: Vector, up_axis: str = "Y") -> None:
    cam_obj.location = loc
    direction = target - loc
    cam_obj.rotation_euler = direction.to_track_quat("-Z", up_axis).to_euler()


def render_4view_sheet(glb_path: Path, out_png: Path, title: str, subtitle: str, samples: int = 44, closeup: bool = False) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles_cuda(samples=samples, res_x=1200, res_y=800)

    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes imported from {glb_path}")

    mins, maxs, tris = get_mesh_bounds(meshes)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    radius = size.length * 0.5

    setup_studio_world_and_lights(center, radius, mins.z)
    floor = bpy.data.objects.get("StudioFloor")

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    aspect = 1200.0 / 800.0  # 1.5
    pad = 1.18

    tmp_dir = Path(tempfile.mkdtemp(prefix="preview_4view_"))
    try:
        views = []

        # 1. FRONT (Ortho facing Nose -> Span along X, Height along glTF +Y)
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(size.x * pad, size.z * pad * aspect)
        aim_camera(cam_obj, Vector((center.x, maxs.y + radius * 3.0, center.z)), center, up_axis="Y")
        floor.hide_render = True
        p_front = tmp_dir / "front.png"
        bpy.context.scene.render.filepath = str(p_front)
        bpy.ops.render.render(write_still=True)
        views.append(("FRONT (Nose View / Span X)", p_front))

        # 2. SIDE (Ortho from Starboard -> Nose pointing RIGHT, Camber & Tail)
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(size.y * pad, size.z * pad * aspect)
        aim_camera(cam_obj, Vector((maxs.x + radius * 3.0, center.y, center.z)), center, up_axis="Y")
        floor.hide_render = True
        p_side = tmp_dir / "side.png"
        bpy.context.scene.render.filepath = str(p_side)
        bpy.ops.render.render(write_still=True)
        views.append(("SIDE (Starboard Profile / Camber & Tail)", p_side))

        # 3. TOP (Ortho looking down -> Nose pointing UP)
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(size.x * pad, size.y * pad * aspect)
        cam_obj.location = Vector((center.x, center.y, maxs.z + radius * 3.0))
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)  # Looking straight down -Z with +Y up!
        floor.hide_render = True
        p_top = tmp_dir / "top.png"
        bpy.context.scene.render.filepath = str(p_top)
        bpy.ops.render.render(write_still=True)
        views.append(("TOP (Planform / Wingspan & Sweep)", p_top))

        # 4. PERSPECTIVE (3/4 Hero view with soft studio floor shadow — framed wingtip-to-wingtip!)
        cam_data.type = "PERSP"
        cam_data.lens = 40.0
        dist = max(size.x, size.y) * 1.46
        persp_loc = Vector((center.x + dist * 0.58, center.y + dist * 0.72, center.z + dist * 0.36))
        aim_camera(cam_obj, persp_loc, center + Vector((0.0, 0.0, -0.04 * size.z)), up_axis="Y")
        floor.hide_render = False
        p_persp = tmp_dir / "persp.png"
        bpy.context.scene.render.filepath = str(p_persp)
        bpy.ops.render.render(write_still=True)
        views.append(("PERSPECTIVE (3/4 Studio Hero)", p_persp))

        # Optional detail close-up for visual QA (frame/pulley/knuckle/hub + dedicated joint macros + tail pylon)
        if closeup:
            cam_data.type = "PERSP"
            cam_data.lens = 55.0
            floor.hide_render = True
            focus_c = Vector((0.35, 0.15, -0.05))
            aim_camera(cam_obj, focus_c + Vector((2.2, 2.0, 0.85)), focus_c, up_axis="Y")
            p_close = out_png.with_name(out_png.stem.replace("-4view", "-detail-qa") + ".png")
            bpy.context.scene.render.filepath = str(p_close)
            bpy.ops.render.render(write_still=True)

            # High-magnification structural joint macro QA shots (matching Phase 2 close-up review zones)
            if glb_path.stem == "ornithopter-1487":
                cam_data.lens = 52.0
                j_focus = Vector((0.02, 0.58, 0.50))
                aim_camera(cam_obj, j_focus + Vector((0.92, 1.48, 0.16)), j_focus, up_axis="Y")
                p_joints = out_png.with_name(out_png.stem.replace("-4view", "-joints-qa") + ".png")
                bpy.context.scene.render.filepath = str(p_joints)
                bpy.ops.render.render(write_still=True)
            elif glb_path.stem == "grande-uccello-1505":
                cam_data.lens = 68.0
                j_focus = Vector((0.04, 0.78, 0.14))
                aim_camera(cam_obj, j_focus + Vector((0.68, 0.90, -0.06)), j_focus, up_axis="Y")
                p_joints = out_png.with_name(out_png.stem.replace("-4view", "-joints-qa") + ".png")
                bpy.context.scene.render.filepath = str(p_joints)
                bpy.ops.render.render(write_still=True)

            # If long tail exists (Modern 2026), also render dedicated tail pylon / incidence QA closeup
            if mins.y < -3.0:
                cam_data.lens = 55.0
                tail_c = Vector((0.0, mins.y + 0.55, 0.45))
                aim_camera(cam_obj, tail_c + Vector((2.6, 1.3, 0.55)), tail_c, up_axis="Y")
                p_tail = out_png.with_name(out_png.stem.replace("-4view", "-tail-qa") + ".png")
                bpy.context.scene.render.filepath = str(p_tail)
                bpy.ops.render.render(write_still=True)

        # Label each quadrant and assemble 2x2 studio sheet with header banner via ImageMagick
        labeled = []
        for label, p_img in views:
            out_l = tmp_dir / f"lbl_{p_img.name}"
            subprocess.run(
                [
                    "convert",
                    str(p_img),
                    "-stroke", "#B8BCC6", "-strokewidth", "2", "-fill", "none",
                    "-draw", "rectangle 0,0 1199,799",
                    "-stroke", "none", "-fill", "rgba(13,12,26,0.78)",
                    "-draw", "rectangle 16,16 490,58",
                    "-fill", "#F6F5FF", "-pointsize", "22", "-gravity", "NorthWest",
                    "-annotate", "+28+24", label,
                    str(out_l),
                ],
                check=True,
            )
            labeled.append(str(out_l))

        out_png.parent.mkdir(parents=True, exist_ok=True)
        grid_img = tmp_dir / "grid.png"
        subprocess.run(
            [
                "montage",
                labeled[0], labeled[1], labeled[2], labeled[3],
                "-tile", "2x2",
                "-geometry", "1200x800+0+0",
                str(grid_img),
            ],
            check=True,
        )

        banner_text = f"{title}   |   {subtitle}   |   Span {size.x:.2f}m  Len {size.y:.2f}m  H {size.z:.2f}m  Tris {tris:,}"
        subprocess.run(
            [
                "convert",
                "-size", "2400x76", "xc:#0D0C1A",
                "-fill", "#F5C400", "-draw", "rectangle 0,72 2400,76",
                "-fill", "#F6F5FF", "-pointsize", "28", "-gravity", "West",
                "-annotate", "+32+0", banner_text,
                str(grid_img),
                "-append",
                str(out_png),
            ],
            check=True,
        )
        print(f"RENDERED: {out_png} ({out_png.stat().st_size // 1024} KB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", type=str, required=True)
    parser.add_argument("--subtitle", type=str, default="")
    parser.add_argument("--samples", type=int, default=44)
    parser.add_argument("--closeup", action="store_true")
    args = parser.parse_args(argv)

    render_4view_sheet(args.glb, args.out, args.title, args.subtitle, samples=args.samples, closeup=args.closeup)


if __name__ == "__main__":
    main()
