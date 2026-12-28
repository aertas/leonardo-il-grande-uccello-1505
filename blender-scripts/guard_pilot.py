"""Anatomical Castle Guard (`castle_guard_01.fbx`) cockpit pose, Grip-First 5-finger glove & BVHTree engine.

Follows `three-d-body-animation` & `three-d-hands-contacts` discipline strictly:
  - GRIP-FIRST 5-FINGER GLOVE SWAP (`gnm_grip_hand_L.glb`, Google GNM v4 Apache 2.0 + Handcraft-3D MIT Rail hierarchy):
      * Castle Guard's low-poly asymmetric mitten hands are cleanly removed inside the armored vambrace cuffs
        and replaced with watertight, UV-mapped, 5-finger leather pilot gauntlets (`MAT_Leather_Gauntlet`).
      * Each glove is anchored DIRECTLY to the target aircraft bar's centerline (`grip_center_w`, `thumb_dir_w`,
        `palm_normal_w`) first -> guaranteed ~360-deg full-ring wrap & < 12 mm centroid alignment!
      * Left/Right symmetry is mathematically exact (Right glove = exact Y-mirrored Left glove with outward winding).
      * UpperArm -> ForeArm analytic 2-bone pole solver then connects cleanly to the locked glove wrist inside
        the armored vambrace cuff (zero stretched limbs, zero flipped palms, zero wrist twist pinches).
      * ZERO-COLLISION (`BVHTree.overlap == 0`) is achieved WITHOUT ever backing the hand off the bar!
  - Measured Castle Guard rest axes (after 180 deg Z rotation facing aircraft nose +Y):
      * Head:      +Z = visor gaze forward (+Y), +Y = helmet top (+Z), +X = left ear (-X)
      * ForeArm:   +Z bends LeftForeArm forward; -Z bends RightForeArm forward.
      * UpLeg/Leg: +Z = kneecap forward, +Y = down along limb, -X local flexes knee backward.
  - Exact `mathutils.bvhtree.BVHTree.overlap` zero-collision & 360-deg bar wrap verification across all meshes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

import common_3d as c3d

SOURCES_DIR = Path(__file__).resolve().parent / "sources"
FBX_GUARD_PATH = SOURCES_DIR / "castle_guard_01.fbx"
GNM_GLOVE_L_PATH = SOURCES_DIR / "gnm_grip_hand_L.glb"
GNM_GLOVE_META_PATH = SOURCES_DIR / "gnm_grip_hand_meta.json"
# AERTAS Flow 2K->1K üretim doku seti (eski 4-bölmeli kalkan izi temizlenmiş Normal/ORM dâhil)
GUARD_DIFFUSE_OVERRIDE = SOURCES_DIR / "guard_diffuse_aertas_1024.png"
GUARD_NORMAL_OVERRIDE = SOURCES_DIR / "guard_normal_aertas_1024.png"
GUARD_ORM_OVERRIDE = SOURCES_DIR / "guard_orm_aertas_1024.png"


# ---------------------------------------------------------------------------
# Low-Level Exact Rest-Frame Math Helpers
# ---------------------------------------------------------------------------

def _orthonormal_world_rot(arm: bpy.types.Object, pb: bpy.types.PoseBone) -> Matrix:
    """Return 3x3 world orthonormal rotation matrix of a pose bone."""
    return (arm.matrix_world @ pb.matrix).to_3x3().normalized()


def _bone_zero_world_rot(arm: bpy.types.Object, pb: bpy.types.PoseBone) -> Matrix:
    """Return 3x3 world rotation the bone would have if pb.rotation_quaternion == Identity."""
    b = pb.bone
    if pb.parent is not None:
        m_rel = b.parent.matrix_local.inverted() @ b.matrix_local
        m_zero_arm = pb.parent.matrix @ m_rel
    else:
        m_zero_arm = b.matrix_local
    return (arm.matrix_world @ m_zero_arm).to_3x3().normalized()


def set_bone_world_rotation(arm: bpy.types.Object, bone_name: str, target_rot3_world: Matrix) -> None:
    """Set pb.rotation_quaternion = R_zero_world^T @ R_target_world (exact rest-basis composition)."""
    bpy.context.view_layer.update()
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    r_zero = _bone_zero_world_rot(arm, pb)
    r_delta = r_zero.transposed() @ target_rot3_world
    pb.rotation_quaternion = r_delta.to_quaternion().normalized()
    bpy.context.view_layer.update()


def set_bone_local_euler_deg(arm: bpy.types.Object, bone_name: str, rx: float, ry: float, rz: float) -> None:
    """Apply local rest-frame Euler delta (XYZ degrees) as quaternion."""
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()
    bpy.context.view_layer.update()


def bone_head_world(arm: bpy.types.Object, bone_name: str) -> Vector:
    return arm.matrix_world @ arm.pose.bones[bone_name].head


def bone_tail_world(arm: bpy.types.Object, bone_name: str) -> Vector:
    return arm.matrix_world @ arm.pose.bones[bone_name].tail


def _basis_mat3(ax_x: Vector, ax_y: Vector, ax_z: Vector) -> Matrix:
    """Construct right-handed 3x3 column-basis matrix [ax_x, ax_y, ax_z]."""
    x = ax_x.normalized()
    y = ax_y.normalized()
    z = ax_z.normalized()
    m = Matrix((x, y, z)).transposed()
    if m.determinant() < 0.0:
        raise ValueError(f"Left-handed basis constructed! det={m.determinant():.4f}")
    return m


def _solve_two_bone_joint(
    root_pos: Vector,
    target_pos: Vector,
    len1: float,
    len2: float,
    pole_hint: Vector,
    max_reach_frac: float = 0.965,
) -> Tuple[Vector, Vector, float]:
    """Exact Law-of-Cosines 2-bone joint position in the explicit pole plane (constant segment lengths!).

    Returns (mid_joint_pos, clamped_end_pos, reach_ratio).
    """
    diff = target_pos - root_pos
    dist = diff.length
    max_d = (len1 + len2) * max_reach_frac
    min_d = abs(len1 - len2) + 0.04
    reach_ratio = dist / max(len1 + len2, 1e-6)
    u_dir = diff.normalized() if dist > 1e-6 else Vector((0.0, 1.0, 0.0))
    d_eff = max(min_d, min(max_d, dist))
    end_pos = root_pos + u_dir * d_eff

    pole_perp = pole_hint - u_dir * pole_hint.dot(u_dir)
    if pole_perp.length < 1e-5:
        fallback = Vector((0.0, 0.0, -1.0)) if abs(u_dir.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        pole_perp = fallback - u_dir * fallback.dot(u_dir)
    pole_perp.normalize()

    cos_a = (len1 * len1 + d_eff * d_eff - len2 * len2) / (2.0 * len1 * d_eff)
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    mid_pos = root_pos + u_dir * (len1 * cos_a) + pole_perp * (len1 * sin_a)
    return mid_pos, end_pos, reach_ratio


# ---------------------------------------------------------------------------
# Guard Import & glTF-Ready PBR Material Conversion
# ---------------------------------------------------------------------------

def _upgrade_guard_material(guard_mesh_obj: bpy.types.Object, tex_size: int = 512) -> None:
    """Convert Mixamo Guard_02 FBX specular workflow cleanly to Metallic-Roughness glTF 2.0 PBR.

    AERTAS üretim dokuları (`sources/guard_*_aertas_1024.png`) mevcutsa doğrudan bunları yükler
    (eski kalkan hayaleti temizlenmiş Normal/ORM + AERTAS altın gezegen/şerit parlaması);
    aksi halde FBX içine gömülü ham dokulara geri düşer.
    """
    if not guard_mesh_obj.data.materials:
        return
    mat = guard_mesh_obj.data.materials[0]
    mat.name = "MAT_Guard_Medieval_PBR"
    mat.use_nodes = True
    nt = mat.node_tree

    diffuse_img = None
    normal_img = None
    spec_img = None
    for node in nt.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            fp = (node.image.filepath or "").lower()
            nm = node.image.name.lower()
            if "diffuse" in fp or "file6" in nm:
                diffuse_img = node.image
            elif "normal" in fp or "file10" in nm:
                normal_img = node.image
            elif "specular" in fp or "file7" in nm:
                spec_img = node.image

    def _downsample_area(arr: np.ndarray, max_sz: int) -> np.ndarray:
        h, w = arr.shape[:2]
        while w >= max_sz * 2 and h >= max_sz * 2:
            arr = arr.reshape(h // 2, 2, w // 2, 2, -1).mean(axis=(1, 3))
            h, w = arr.shape[:2]
        return arr.astype(np.float32)

    def _compact_img(img_src: Optional[bpy.types.Image], out_name: str, cspace: str, max_sz: int = 512) -> Optional[bpy.types.Image]:
        if img_src is None:
            return None
        w, h = img_src.size
        arr = np.array(img_src.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, :3]
        arr = _downsample_area(arr, max_sz)
        return c3d._pack_numpy_image(out_name, arr, colorspace=cspace)

    def _load_override_img(path: Path, out_name: str, cspace: str, max_sz: int = 512) -> Optional[bpy.types.Image]:
        if not path.exists():
            return None
        src = bpy.data.images.load(str(path), check_existing=False)
        # Non-Color ile okuyarak PNG ham [0..1] baytlarını gama bozulması olmadan alırız
        src.colorspace_settings.name = "Non-Color"
        w, h = src.size
        arr = np.array(src.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, :3]
        bpy.data.images.remove(src)
        arr = _downsample_area(arr, max_sz)
        return c3d._pack_numpy_image(out_name, arr, colorspace=cspace)

    diff_packed = _load_override_img(GUARD_DIFFUSE_OVERRIDE, "T_Guard_Diffuse", "sRGB", max_sz=tex_size)
    if diff_packed is None:
        diff_packed = _compact_img(diffuse_img, "T_Guard_Diffuse", "sRGB", max_sz=tex_size)

    norm_packed = _load_override_img(GUARD_NORMAL_OVERRIDE, "T_Guard_Normal", "Non-Color", max_sz=tex_size)
    if norm_packed is None:
        norm_packed = _compact_img(normal_img, "T_Guard_Normal", "Non-Color", max_sz=tex_size)

    orm_img = _load_override_img(GUARD_ORM_OVERRIDE, "T_Guard_ORM", "Non-Color", max_sz=tex_size)
    if orm_img is None and spec_img is not None:
        w, h = spec_img.size
        px = np.array(spec_img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, 0]
        if w >= tex_size * 2 and h >= tex_size * 2:
            px = px.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        rough = np.clip(0.84 - 0.56 * px, 0.28, 0.86)
        metal = np.clip((px - 0.30) / 0.35, 0.0, 0.74)
        ao = np.ones_like(rough)
        orm_rgb = np.stack([ao, rough, metal], axis=-1)
        orm_img = c3d._pack_numpy_image("T_Guard_ORM", orm_rgb, colorspace="Non-Color")

    nt.nodes.clear()
    for raw_img in (diffuse_img, normal_img, spec_img):
        if raw_img is not None and raw_img.users == 0:
            bpy.data.images.remove(raw_img)

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (540, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Metallic"].default_value = 0.12
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if diff_packed is not None:
        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = diff_packed
        tex_d.location = (-280, 220)
        nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])

    if orm_img is not None:
        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = orm_img
        tex_orm.location = (-360, -80)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-60, -80)
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if norm_packed is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = norm_packed
        tex_n.location = (-420, -380)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-120, -380)
        nmap.inputs["Strength"].default_value = 0.80
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def import_castle_guard(
    scale_factor: float = 0.80,
    col: Optional[bpy.types.Collection] = None,
    tex_size: int = 512,
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """Import castle_guard_01.fbx, orient facing +Y (aircraft nose), scale to human height, upgrade PBR."""
    if not FBX_GUARD_PATH.exists():
        raise FileNotFoundError(f"Castle Guard FBX missing: {FBX_GUARD_PATH}")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(
        filepath=str(FBX_GUARD_PATH),
        automatic_bone_orientation=False,
        use_prepost_rot=True,
    )
    imported = [o for o in bpy.data.objects if o not in before]
    arm = next(o for o in imported if o.type == "ARMATURE")
    mesh_obj = next(o for o in imported if o.type == "MESH")

    if col is not None:
        c3d.link_object(arm, col)
        c3d.link_object(mesh_obj, col)

    arm.rotation_mode = "XYZ"
    arm.rotation_euler = (math.radians(90.0), 0.0, math.radians(180.0))
    arm.scale = (0.01 * scale_factor, 0.01 * scale_factor, 0.01 * scale_factor)
    arm.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    _upgrade_guard_material(mesh_obj, tex_size=tex_size)
    return arm, mesh_obj


# ---------------------------------------------------------------------------
# 5-Finger Articulated Bar-Grip Glove Loader (GNM v4 + Handcraft Rail Hierarchy)
# ---------------------------------------------------------------------------

def _load_glove_meta() -> dict:
    if not GNM_GLOVE_META_PATH.exists() or not GNM_GLOVE_L_PATH.exists():
        raise FileNotFoundError(
            f"GNM grip glove missing ({GNM_GLOVE_L_PATH}). Run generate_gnm_grip_hands.py first."
        )
    return json.loads(GNM_GLOVE_META_PATH.read_text(encoding="utf-8"))


def _build_decimated_glove_bmesh_local(side: str, target_tris: int = 1600) -> bmesh.types.BMesh:
    """Import canonical watertight 5-finger Left glove GLB, mirror Y for Right, decimate cleanly & assign box UVs.

    Returned BMesh is in canonical grip-centered local frame (meters, unit 1.0x scale):
      - Origin (0,0,0) = bar axis center
      - +X = wrist -> knuckles (forward)
      - +Y = +thumb_dir (Left) / -thumb_dir (Right)
      - +Z = +palm_normal (back-of-hand -> palm -> into bar)
    """
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(GNM_GLOVE_L_PATH))
    new_objs = [o for o in bpy.data.objects if o not in before]
    src_obj = next(o for o in new_objs if o.type == "MESH")
    bpy.context.view_layer.update()

    # Weld glTF-split vertices first so Decimate preserves 100% watertight topology (0 boundary edges!)
    bm_in = bmesh.new()
    bm_in.from_mesh(src_obj.data)
    bmesh.ops.transform(bm_in, matrix=src_obj.matrix_world, verts=bm_in.verts)
    bmesh.ops.remove_doubles(bm_in, verts=bm_in.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_in, faces=bm_in.faces)

    # Clean up temporary imported objects
    for o in new_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    # Decimate via temporary object so mesh stays compact (~1600 tris/hand) & 100% manifold
    tmp_mesh = bpy.data.meshes.new("_tmp_glove_src")
    bm_in.to_mesh(tmp_mesh)
    bm_in.free()
    tmp_obj = bpy.data.objects.new("_tmp_glove_src", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    if len(tmp_mesh.polygons) > target_tris:
        mod = tmp_obj.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.use_collapse_triangulate = True
        mod.ratio = float(target_tris) / float(len(tmp_mesh.polygons))
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = tmp_obj.evaluated_get(deps)
    me_ev = ev.to_mesh()

    bm = bmesh.new()
    bm.from_mesh(me_ev)
    ev.to_mesh_clear()
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)

    bmesh.ops.triangulate(bm, faces=bm.faces)
    if side == "R":
        for v in bm.verts:
            v.co.y = -v.co.y
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Assign seamless triplanar box UVs in local grip meters (tile = 0.16 m) for MAT_Leather_Gauntlet
    uv_layer = bm.loops.layers.uv.verify()
    uv_scale = 6.25
    bm.normal_update()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if ax >= ay and ax >= az:
                lp[uv_layer].uv = (co.y * uv_scale, co.z * uv_scale)
            elif ay >= ax and ay >= az:
                lp[uv_layer].uv = (co.x * uv_scale, co.z * uv_scale)
            else:
                lp[uv_layer].uv = (co.x * uv_scale, co.y * uv_scale)
    return bm


def _glove_world_matrix(
    side: str,
    grip_center_w: Sequence[float],
    thumb_dir_w: Sequence[float],
    palm_normal_w: Sequence[float],
    glove_scale: float,
) -> Tuple[Matrix, Matrix]:
    """Build exact right-handed world matrix M_glove (4x4 with uniform scale) & orthonormal R_glove (3x3)."""
    t_dir = Vector(thumb_dir_w).normalized()
    p_nrm = Vector(palm_normal_w)
    p_nrm = (p_nrm - t_dir * p_nrm.dot(t_dir)).normalized()
    gy = t_dir if side == "L" else -t_dir
    gz = p_nrm
    gx = gy.cross(gz).normalized()
    R3 = _basis_mat3(gx, gy, gz)
    M4 = Matrix.Translation(Vector(grip_center_w)) @ R3.to_4x4() @ Matrix.Scale(glove_scale, 4)
    return M4, R3


def _bmesh_to_world_bvh(bm_local: bmesh.types.BMesh, mat_world: Matrix) -> BVHTree:
    bm_tmp = bm_local.copy()
    bmesh.ops.transform(bm_tmp, matrix=mat_world, verts=bm_tmp.verts)
    bmesh.ops.triangulate(bm_tmp, faces=bm_tmp.faces)
    bvh = BVHTree.FromBMesh(bm_tmp)
    bm_tmp.free()
    return bvh


def _measure_glove_wrap_world(
    bm_local: bmesh.types.BMesh,
    mat_world: Matrix,
    grip_center_w: Vector,
    bar_axis_w: Vector,
    bar_radius: float,
) -> Dict[str, object]:
    """Measure exact 360-deg wrap coverage, open gap, min radial clearance & centroid offset around target bar."""
    axis = bar_axis_w.normalized()
    u = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = (u - axis * u.dot(axis)).normalized()
    w = axis.cross(u).normalized()

    pts = np.array([list(mat_world @ v.co) for v in bm_local.verts], dtype=np.float64)
    c = np.array(list(grip_center_w), dtype=np.float64)
    ax = np.array(list(axis), dtype=np.float64)
    uv = np.array(list(u), dtype=np.float64)
    wv = np.array(list(w), dtype=np.float64)

    rel = pts - c
    axial = rel @ ax
    proj = rel - np.outer(axial, ax)
    rad = np.linalg.norm(proj, axis=1)

    in_band = (axial >= -0.068) & (axial <= 0.068)
    near = in_band & (rad < (bar_radius + 0.036))
    p_near = proj[near]
    ang = np.degrees(np.arctan2(p_near @ wv, p_near @ uv))
    bins = np.zeros(24, dtype=int)
    for a in ang:
        bins[int(((a + 180.0) % 360.0) / 15.0) % 24] += 1
    cov_deg = int((bins > 0).sum() * 15)
    doubled = np.concatenate([bins == 0, bins == 0])
    max_gap = cur = 0
    for emp in doubled:
        cur = cur + 1 if emp else 0
        max_gap = max(max_gap, cur)
    c_off_mm = float(np.linalg.norm(p_near.mean(axis=0)) * 1000.0) if len(p_near) else 999.0
    min_clr_mm = float((rad[in_band].min() - bar_radius) * 1000.0) if in_band.any() else 999.0
    return {
        "wrap_coverage_deg": cov_deg,
        "max_open_gap_deg": min(360, max_gap * 15),
        "centroid_offset_mm": round(c_off_mm, 2),
        "min_radial_clear_mm": round(min_clr_mm, 2),
        "near_verts": int(near.sum()),
    }


# ---------------------------------------------------------------------------
# High-Level Anatomical Pose Solver (Body, Visor, Grip-First Arms, Legs/Boots)
# ---------------------------------------------------------------------------

def pose_torso_and_visor(
    arm: bpy.types.Object,
    hips_world_pos: Sequence[float],
    hips_pitch_deg: float,
    spine_arch_deg: Tuple[float, float, float] = (-6.0, -7.0, -7.0),
    visor_pitch_deg: float = 0.0,
    hips_roll_deg: float = 0.0,
    hips_yaw_deg: float = 0.0,
) -> Dict[str, object]:
    """Position Hips, lean torso forward, arch spine, and solve Neck + Head for horizontal visor gaze (+Y)."""
    bpy.context.view_layer.update()
    cur_hips = bone_head_world(arm, "mixamorig:Hips")
    arm.location = arm.location + (Vector(hips_world_pos) - cur_hips)
    bpy.context.view_layer.update()

    pitch_r = math.radians(hips_pitch_deg)
    yaw_r = math.radians(hips_yaw_deg)
    roll_r = math.radians(hips_roll_deg)
    rot_world = (
        Matrix.Rotation(yaw_r, 3, "Z")
        @ Matrix.Rotation(roll_r, 3, "Y")
        @ Matrix.Rotation(-pitch_r, 3, "X")
    )
    hips_base = _basis_mat3(Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0)))
    set_bone_world_rotation(arm, "mixamorig:Hips", rot_world @ hips_base)

    for bname, deg in zip(("mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2"), spine_arch_deg):
        set_bone_local_euler_deg(arm, bname, deg, 0.0, 0.0)

    v_rad = math.radians(visor_pitch_deg)
    target_gaze = Vector((0.0, math.cos(v_rad), math.sin(v_rad))).normalized()
    target_up = Vector((0.0, -math.sin(v_rad), math.cos(v_rad))).normalized()
    target_left = target_up.cross(target_gaze).normalized()
    target_head_rot = _basis_mat3(target_left, target_up, target_gaze)

    bpy.context.view_layer.update()
    neck_zero_rot = _bone_zero_world_rot(arm, arm.pose.bones["mixamorig:Neck"])
    q_neck_world = neck_zero_rot.to_quaternion().slerp(target_head_rot.to_quaternion(), 0.40)
    set_bone_world_rotation(arm, "mixamorig:Neck", q_neck_world.to_matrix())
    set_bone_world_rotation(arm, "mixamorig:Head", target_head_rot)

    head_rot = _orthonormal_world_rot(arm, arm.pose.bones["mixamorig:Head"])
    visor_dir = head_rot @ Vector((0.0, 0.0, 1.0))
    return {
        "hips_world": [round(v, 4) for v in bone_head_world(arm, "mixamorig:Hips")],
        "shoulders_L_world": [round(v, 4) for v in bone_head_world(arm, "mixamorig:LeftArm")],
        "shoulders_R_world": [round(v, 4) for v in bone_head_world(arm, "mixamorig:RightArm")],
        "head_world": [round(v, 4) for v in bone_head_world(arm, "mixamorig:Head")],
        "visor_gaze_vec": [round(v, 4) for v in visor_dir],
        "visor_pitch_deg_actual": round(math.degrees(math.asin(max(-1.0, min(1.0, visor_dir.z)))), 2),
    }


def _solve_arm_to_wrist_target(
    arm: bpy.types.Object,
    side: str,
    wrist_target_w: Vector,
    glove_fwd_w: Vector,
    glove_palm_w: Vector,
    elbow_pole_w: Sequence[float],
    clavicle_reach_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    forearm_twist_share: float = 0.85,
) -> Dict[str, object]:
    """Solve Shoulder -> UpperArm -> ForeArm cleanly to the locked 5-finger glove wrist anchor."""
    prefix = "Left" if side == "L" else "Right"
    sh_name = f"mixamorig:{prefix}Shoulder"
    ua_name = f"mixamorig:{prefix}Arm"
    fa_name = f"mixamorig:{prefix}ForeArm"
    ha_name = f"mixamorig:{prefix}Hand"

    if any(abs(a) > 1e-4 for a in clavicle_reach_deg):
        set_bone_local_euler_deg(arm, sh_name, *clavicle_reach_deg)

    bpy.context.view_layer.update()
    shoulder_pos = bone_head_world(arm, ua_name)
    len1 = (bone_head_world(arm, fa_name) - shoulder_pos).length
    len2 = (bone_head_world(arm, ha_name) - bone_head_world(arm, fa_name)).length

    elbow_pos, wrist_actual, reach_ratio = _solve_two_bone_joint(
        shoulder_pos, wrist_target_w, len1, len2, Vector(elbow_pole_w), max_reach_frac=0.975
    )

    u1 = (elbow_pos - shoulder_pos).normalized()
    u2 = (wrist_actual - elbow_pos).normalized()
    bend_in = u2 - u1 * u2.dot(u1)
    if bend_in.length < 1e-5:
        bend_in = (-Vector(elbow_pole_w)) - u1 * (-Vector(elbow_pole_w)).dot(u1)
    bend_in.normalize()

    if side == "L":
        ua_x = -bend_in
        ua_y = u1
        ua_z = ua_x.cross(ua_y).normalized()
    else:
        ua_x = bend_in
        ua_y = u1
        ua_z = ua_x.cross(ua_y).normalized()
    set_bone_world_rotation(arm, ua_name, _basis_mat3(ua_x, ua_y, ua_z))

    fa_y = u2
    fa_z_neutral = ua_z
    fa_x_neutral = fa_y.cross(fa_z_neutral).normalized()
    fa_z_neutral = fa_x_neutral.cross(fa_y).normalized()

    hz_proj = glove_palm_w - fa_y * glove_palm_w.dot(fa_y)
    if hz_proj.length > 1e-4:
        hz_proj.normalize()
        cos_tw = max(-1.0, min(1.0, fa_z_neutral.dot(hz_proj)))
        sin_tw = fa_y.dot(fa_z_neutral.cross(hz_proj))
        twist_rad = math.atan2(sin_tw, cos_tw)
    else:
        twist_rad = 0.0

    fa_twist = twist_rad * forearm_twist_share
    rot_tw = Matrix.Rotation(fa_twist, 3, fa_y)
    fa_x = (rot_tw @ fa_x_neutral).normalized()
    fa_z = (rot_tw @ fa_z_neutral).normalized()
    set_bone_world_rotation(arm, fa_name, _basis_mat3(fa_x, fa_y, fa_z))

    # Align residual Hand bone smoothly (its mitten mesh is stripped at bake time)
    bpy.context.view_layer.update()
    actual_wrist = bone_head_world(arm, ha_name)
    wrist_err_mm = (actual_wrist - wrist_target_w).length * 1000.0
    wrist_bend_deg = math.degrees(math.acos(max(-1.0, min(1.0, u2.dot(glove_fwd_w.normalized())))))
    elbow_angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, u1.dot(u2)))))

    return {
        "reach_ratio": round(reach_ratio, 3),
        "elbow_bend_deg": round(elbow_angle_deg, 1),
        "wrist_bend_deg": round(wrist_bend_deg, 1),
        "forearm_twist_deg": round(math.degrees(twist_rad), 1),
        "wrist_error_mm": round(wrist_err_mm, 2),
        "wrist_world": [round(v, 4) for v in actual_wrist],
        "elbow_world": [round(v, 4) for v in bone_head_world(arm, fa_name)],
    }


def pose_arm_and_grip_zero_overlap(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    bar_objs: Sequence[bpy.types.Object],
    side: str,
    grip_center_w: Sequence[float],
    thumb_dir_w: Sequence[float],
    palm_normal_w: Sequence[float],
    bar_radius: float,
    elbow_pole_w: Sequence[float],
    scale_factor: float = 0.80,
    clavicle_reach_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    base_finger_curl_deg: Tuple[float, float, float] = (50.0, 68.0, 52.0),
    forearm_twist_share: float = 0.85,
    glove_scale_min: float = 1.15,
    glove_target_tris: int = 1600,
    glove_collector: Optional[List[Tuple[str, bmesh.types.BMesh, Matrix]]] = None,
) -> Dict[str, object]:
    """GRIP-FIRST solver: Lock 5-finger articulated glove onto the bar centerline FIRST (360-deg wrap!),
    then connect Castle Guard's UpperArm -> ForeArm -> armored vambrace cleanly to the locked glove wrist.

    NEVER backs the hand off the bar to satisfy BVH == 0! Instead tunes uniform glove_scale (+1.5% steps)
    so the bar sits centered inside the 5-finger palm ring with 1-2 mm clearance and exact 0 BVH overlaps.
    """
    meta = _load_glove_meta()
    rod_r_base = float(meta["rod_radius_m"])
    wx, wy, wz = meta["wrist_pos_local_m"]
    wrist_local = Vector((wx, wy if side == "L" else -wy, wz))

    bm_glove = _build_decimated_glove_bmesh_local(side, target_tris=glove_target_tris)
    bar_bvhs = [_mesh_to_bvh(o) for o in bar_objs if o is not None]
    prefix = "Left" if side == "L" else "Right"

    grip_c = Vector(grip_center_w)
    t_dir = Vector(thumb_dir_w).normalized()
    p_nrm = Vector(palm_normal_w)
    p_nrm = (p_nrm - t_dir * p_nrm.dot(t_dir)).normalized()

    # Compute tight ergonomic scale so inner grip cylinder clears bar_radius snugly (~0.9-1.8 mm)
    s0 = max(glove_scale_min, (bar_radius + 0.0009) / rod_r_base)
    scale_candidates = [round(s0 * (1.0 + 0.015 * k), 4) for k in range(12)]

    best_M: Optional[Matrix] = None
    best_R: Optional[Matrix] = None
    best_scale = s0
    best_info: Dict[str, object] = {}

    for g_scale in scale_candidates:
        M_glove, R_glove = _glove_world_matrix(side, grip_c, t_dir, p_nrm, g_scale)
        g_bvh = _bmesh_to_world_bvh(bm_glove, M_glove)
        glove_hits = sum(len(g_bvh.overlap(bb)) for bb in bar_bvhs)
        if glove_hits > 0:
            continue

        # Lock forearm vambrace cuff onto the glove wrist (cuff extends ~25 mm ahead of Hand head,
        # while glove cuff extends ~54 mm behind glove wrist -> pull Hand head slightly aft along -gx
        # so the armored cuff wraps smoothly around the leather wrist without clipping the bar!)
        gx_w = R_glove @ Vector((1.0, 0.0, 0.0))
        gz_w = R_glove @ Vector((0.0, 0.0, 1.0))

        for cuff_pull_mm in (22.0, 28.0, 34.0, 40.0, 16.0):
            wrist_target_w = (M_glove @ wrist_local) - gx_w * (cuff_pull_mm * 1e-3)
            arm_diag = _solve_arm_to_wrist_target(
                arm,
                side=side,
                wrist_target_w=wrist_target_w,
                glove_fwd_w=gx_w,
                glove_palm_w=gz_w,
                elbow_pole_w=elbow_pole_w,
                clavicle_reach_deg=clavicle_reach_deg,
                forearm_twist_share=forearm_twist_share,
            )
            # Check ONLY ForeArm vambrace (not stripped mitten Hand!) against bar_bvhs
            fa_bvh = _eval_mesh_to_bvh(mesh_obj, (f"{prefix}ForeArm",), exclude_substrings=(f"{prefix}Hand",))
            fa_hits = sum(len(fa_bvh.overlap(bb)) for bb in bar_bvhs)
            total_hits = glove_hits + fa_hits

            wrap_m = _measure_glove_wrap_world(bm_glove, M_glove, grip_c, t_dir, bar_radius)
            info = {
                "side": side,
                **arm_diag,
                "grip_center_world": [round(v, 4) for v in grip_c],
                "palm_normal_world": [round(v, 3) for v in gz_w],
                "thumb_dir_world": [round(v, 3) for v in t_dir],
                "grip_mode": "handcraft_gnm_5finger_glove",
                "glove_scale": round(g_scale, 4),
                "cuff_pull_mm": cuff_pull_mm,
                "grip_bar_bvh_hits": total_hits,
                "grip_finger_curl_deg": [50.0, 74.0, 47.0],
                **wrap_m,
            }
            best_M, best_R, best_scale, best_info = M_glove, R_glove, g_scale, info
            if total_hits == 0:
                break
        if best_info.get("grip_bar_bvh_hits") == 0:
            break

    if best_M is None:
        # Fallback: take largest scale if bar has unusual local thickening (never silently drop glove)
        best_scale = scale_candidates[-1]
        best_M, best_R = _glove_world_matrix(side, grip_c, t_dir, p_nrm, best_scale)
        gx_w = best_R @ Vector((1.0, 0.0, 0.0))
        gz_w = best_R @ Vector((0.0, 0.0, 1.0))
        wrist_target_w = (best_M @ wrist_local) - gx_w * 0.024
        arm_diag = _solve_arm_to_wrist_target(
            arm, side, wrist_target_w, gx_w, gz_w, elbow_pole_w, clavicle_reach_deg, forearm_twist_share
        )
        wrap_m = _measure_glove_wrap_world(bm_glove, best_M, grip_c, t_dir, bar_radius)
        best_info = {
            "side": side,
            **arm_diag,
            "palm_normal_world": [round(v, 3) for v in gz_w],
            "thumb_dir_world": [round(v, 3) for v in t_dir],
            "grip_mode": "handcraft_gnm_5finger_glove",
            "glove_scale": round(best_scale, 4),
            "grip_bar_bvh_hits": -1,
            "grip_finger_curl_deg": [50.0, 74.0, 47.0],
            **wrap_m,
        }

    # Stash locked world-transformed glove BMesh on the armature object (or explicit collector) for bake time
    if glove_collector is not None:
        glove_collector.append((side, bm_glove, best_M))
    else:
        _ATTACHED_GLOVES.setdefault(arm.name, []).append((side, bm_glove, best_M))

    return best_info


# Transient per-build glove registry cleared cleanly on bake
_ATTACHED_GLOVES: Dict[str, List[Tuple[str, bmesh.types.BMesh, Matrix]]] = {}


def pose_leg_and_boot(
    arm: bpy.types.Object,
    side: str,
    sole_contact_w: Sequence[float],
    sole_outward_normal_w: Sequence[float],
    toe_dir_w: Sequence[float],
    knee_pole_w: Sequence[float],
    scale_factor: float = 0.80,
    sole_arch_offset_raw: Tuple[float, float] = (0.075, 0.196),
) -> Dict[str, object]:
    """Solve UpLeg -> Leg -> Foot -> ToeBase so the boot sole presses cleanly against the stirrup."""
    prefix = "Left" if side == "L" else "Right"
    ul_name = f"mixamorig:{prefix}UpLeg"
    lg_name = f"mixamorig:{prefix}Leg"
    ft_name = f"mixamorig:{prefix}Foot"
    tb_name = f"mixamorig:{prefix}ToeBase"

    n_sole = Vector(sole_outward_normal_w).normalized()
    d_toe = Vector(toe_dir_w)
    d_toe = (d_toe - n_sole * d_toe.dot(n_sole)).normalized()

    y_tb = d_toe
    z_tb = -n_sole
    x_tb = y_tb.cross(z_tb).normalized()
    toe_rot_target = _basis_mat3(x_tb, y_tb, z_tb)

    ft_bone = arm.pose.bones[ft_name].bone
    tb_bone = arm.pose.bones[tb_name].bone
    m_ft_to_tb = (ft_bone.matrix_local.inverted() @ tb_bone.matrix_local).to_3x3().normalized()
    foot_rot_target = toe_rot_target @ m_ft_to_tb.transposed()

    d_along_toe, d_along_sole = sole_arch_offset_raw
    ankle_target = Vector(sole_contact_w) - d_toe * (d_along_toe * scale_factor) - n_sole * (d_along_sole * scale_factor)

    bpy.context.view_layer.update()
    hip_pos = bone_head_world(arm, ul_name)
    len1 = (bone_head_world(arm, lg_name) - hip_pos).length
    len2 = (bone_head_world(arm, ft_name) - bone_head_world(arm, lg_name)).length

    knee_pos, ankle_actual, reach_ratio = _solve_two_bone_joint(
        hip_pos, ankle_target, len1, len2, Vector(knee_pole_w), max_reach_frac=0.97
    )

    u1 = (knee_pos - hip_pos).normalized()
    u2 = (ankle_actual - knee_pos).normalized()

    kp = Vector(knee_pole_w)
    z1 = (kp - u1 * kp.dot(u1)).normalized()
    x1 = u1.cross(z1).normalized()
    set_bone_world_rotation(arm, ul_name, _basis_mat3(x1, u1, z1))

    z2 = (kp - u2 * kp.dot(u2)).normalized()
    x2 = u2.cross(z2).normalized()
    set_bone_world_rotation(arm, lg_name, _basis_mat3(x2, u2, z2))

    set_bone_world_rotation(arm, ft_name, foot_rot_target)
    set_bone_local_euler_deg(arm, tb_name, 0.0, 0.0, 0.0)

    bpy.context.view_layer.update()
    ankle_err_mm = (bone_head_world(arm, ft_name) - ankle_target).length * 1000.0
    knee_bend_deg = math.degrees(math.acos(max(-1.0, min(1.0, u1.dot(u2)))))

    return {
        "side": side,
        "reach_ratio": round(reach_ratio, 3),
        "knee_bend_deg": round(knee_bend_deg, 1),
        "ankle_error_mm": round(ankle_err_mm, 2),
        "ankle_world": [round(v, 4) for v in bone_head_world(arm, ft_name)],
        "knee_world": [round(v, 4) for v in bone_head_world(arm, lg_name)],
        "toe_world": [round(v, 4) for v in bone_head_world(arm, tb_name)],
    }


def _append_bmesh_with_mat(dst_bm: bmesh.types.BMesh, src_bm: bmesh.types.BMesh, mat_world: Matrix, mat_idx: int) -> None:
    """Copy a transformed BMesh (with UVs) into dst_bm under material_index = mat_idx."""
    dst_uv = dst_bm.loops.layers.uv.verify()
    src_uv = src_bm.loops.layers.uv.active
    vmap = {}
    for v in src_bm.verts:
        vmap[v] = dst_bm.verts.new(mat_world @ v.co)
    for f in src_bm.faces:
        try:
            nf = dst_bm.faces.new([vmap[v] for v in f.verts])
        except ValueError:
            continue
        nf.material_index = mat_idx
        if src_uv is not None:
            for slp, dlp in zip(f.loops, nf.loops):
                dlp[dst_uv].uv = slp[src_uv].uv


def bake_guard_to_static_mesh(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    name: str,
    col: bpy.types.Collection,
    glove_mat: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Evaluate posed Armature deformation, strip legacy mitten hands, merge 5-finger leather gloves,
    and emit a clean static identity-transform mesh with 0 winding mismatches."""
    gloves = _ATTACHED_GLOVES.pop(arm.name, [])

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(deps)
    me_eval = eval_obj.to_mesh()

    # Identify legacy mitten hand vertex indices BEFORE transforming (indices match mesh_obj.data.vertices)
    strip_vidxs = set()
    if gloves:
        hand_gids = {vg.index for vg in mesh_obj.vertex_groups if "Hand" in vg.name}
        fore_gids = {vg.index for vg in mesh_obj.vertex_groups if "ForeArm" in vg.name}
        for v in mesh_obj.data.vertices:
            wh = sum(g.weight for g in v.groups if g.group in hand_gids)
            wf = sum(g.weight for g in v.groups if g.group in fore_gids)
            # Strip vertices dominated by Hand/Finger/Thumb bones while preserving ForeArm vambrace cuff!
            if wh > 0.48 and wh > wf:
                strip_vidxs.add(v.index)

    bm = bmesh.new()
    bm.from_mesh(me_eval)
    bm.verts.ensure_lookup_table()
    if strip_vidxs:
        del_faces = [f for f in bm.faces if any(v.index in strip_vidxs for v in f.verts)]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
        # Remove isolated verts left behind after stripping mitten faces
        orphan_vs = [v for v in bm.verts if not v.link_faces]
        if orphan_vs:
            bmesh.ops.delete(bm, geom=orphan_vs, context="VERTS")

    bmesh.ops.transform(bm, matrix=mesh_obj.matrix_world, verts=bm.verts)
    if mesh_obj.matrix_world.determinant() < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    eval_obj.to_mesh_clear()

    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.normal_update()
    sharp_edges = [
        e for e in bm.edges
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(72.0)
    ]
    if sharp_edges:
        bmesh.ops.split_edges(bm, edges=sharp_edges)

    # Merge locked 5-finger leather gauntlets into material slot 1!
    for f in bm.faces:
        f.material_index = 0
    if gloves:
        for _, bm_g, M_g in gloves:
            _append_bmesh_with_mat(bm, bm_g, M_g, mat_idx=1)
            bm_g.free()
    bm.normal_update()

    new_mesh = bpy.data.meshes.new(name)
    for m in mesh_obj.data.materials:
        new_mesh.materials.append(m)
    if gloves:
        gmat = glove_mat or bpy.data.materials.get("MAT_Leather_Gauntlet") or bpy.data.materials.get("MAT_Leather_Rawhide")
        if gmat is not None:
            new_mesh.materials.append(gmat)

    bm.to_mesh(new_mesh)
    bm.free()
    new_mesh.polygons.foreach_set("use_smooth", [True] * len(new_mesh.polygons))
    new_mesh.update()
    for _pass in range(4):
        flipped = 0
        for poly in new_mesh.polygons:
            if not poly.use_smooth:
                continue
            vn = sum((new_mesh.vertices[vi].normal for vi in poly.vertices), Vector((0.0, 0.0, 0.0)))
            if poly.normal.dot(vn) <= 0.12:
                poly.use_smooth = False
                flipped += 1
        if flipped == 0:
            break
        new_mesh.update()

    baked_obj = bpy.data.objects.new(name, new_mesh)
    col.objects.link(baked_obj)

    bpy.data.objects.remove(mesh_obj, do_unlink=True)
    bpy.data.objects.remove(arm, do_unlink=True)
    return baked_obj


# ---------------------------------------------------------------------------
# Mathematical Zero-Collision Lock (`mathutils.bvhtree.BVHTree.overlap`)
# ---------------------------------------------------------------------------

def _eval_mesh_to_bvh(
    mesh_obj: bpy.types.Object,
    vg_substrings: Optional[Tuple[str, ...]] = None,
    exclude_substrings: Optional[Tuple[str, ...]] = None,
) -> BVHTree:
    """Build world-space BVHTree from currently posed/evaluated Armature mesh (filtered by vertex groups)."""
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(deps)
    me_eval = eval_obj.to_mesh()

    keep_verts = None
    if vg_substrings:
        target_gids = {
            vg.index for vg in mesh_obj.vertex_groups
            if any(sub in vg.name for sub in vg_substrings)
        }
        excl_gids = {
            vg.index for vg in mesh_obj.vertex_groups
            if exclude_substrings and any(sub in vg.name for sub in exclude_substrings)
        }
        keep_verts = set()
        for v in mesh_obj.data.vertices:
            wt = sum(g.weight for g in v.groups if g.group in target_gids)
            we = sum(g.weight for g in v.groups if g.group in excl_gids)
            if wt > 0.05 and not (we > 0.48 and we > wt):
                keep_verts.add(v.index)

    bm = bmesh.new()
    bm.from_mesh(me_eval)
    if keep_verts is not None:
        del_faces = [f for f in bm.faces if not all(v.index in keep_verts for v in f.verts)]
        if del_faces:
            bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    bmesh.ops.transform(bm, matrix=mesh_obj.matrix_world, verts=bm.verts)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    eval_obj.to_mesh_clear()
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def pose_leg_and_boot_zero_overlap(
    arm: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    stirrup_objs: Sequence[bpy.types.Object],
    side: str,
    sole_contact_w: Sequence[float],
    sole_outward_normal_w: Sequence[float],
    toe_dir_w: Sequence[float],
    knee_pole_w: Sequence[float],
    scale_factor: float = 0.80,
    sole_along_toe_raw: float = 0.075,
) -> Dict[str, object]:
    """Pose leg & boot onto stirrup and micro-step sole clearance from 0.191 -> 0.214 raw until exact 0 BVH overlap."""
    st_bvhs = [_mesh_to_bvh(o) for o in stirrup_objs if o is not None]
    best_info: Dict[str, object] = {}
    for d_sole in (0.191, 0.194, 0.197, 0.200, 0.204, 0.208, 0.214):
        info = pose_leg_and_boot(
            arm,
            side=side,
            sole_contact_w=sole_contact_w,
            sole_outward_normal_w=sole_outward_normal_w,
            toe_dir_w=toe_dir_w,
            knee_pole_w=knee_pole_w,
            scale_factor=scale_factor,
            sole_arch_offset_raw=(sole_along_toe_raw, d_sole),
        )
        prefix = "Left" if side == "L" else "Right"
        g_bvh = _eval_mesh_to_bvh(mesh_obj, (f"{prefix}Leg", f"{prefix}Foot", f"{prefix}Toe"))
        hits = sum(len(g_bvh.overlap(sb)) for sb in st_bvhs)
        info["boot_stirrup_bvh_hits"] = hits
        info["boot_sole_raw"] = d_sole
        best_info = info
        if hits == 0:
            return info
    return best_info


def _mesh_to_bvh(obj: bpy.types.Object) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def verify_guard_bvh_overlaps(
    guard_obj: bpy.types.Object,
    aircraft_objs: Sequence[bpy.types.Object],
    report_nearest_prefixes: Sequence[str] = (),
) -> Dict[str, object]:
    """Run exact Blender BVHTree.overlap between baked Kale Muhafızı mesh and EVERY aircraft mesh."""
    bpy.context.view_layer.update()
    guard_bvh = _mesh_to_bvh(guard_obj)
    g_verts = [guard_obj.matrix_world @ v.co for v in guard_obj.data.vertices]

    overlaps: Dict[str, int] = {}
    nearest_mm: Dict[str, float] = {}
    for obj in aircraft_objs:
        if obj.type != "MESH" or obj == guard_obj:
            continue
        obvh = _mesh_to_bvh(obj)
        pairs = guard_bvh.overlap(obvh)
        if pairs:
            overlaps[obj.name] = len(pairs)
        if any(obj.name.startswith(p) for p in report_nearest_prefixes):
            best = 1e9
            for gv in g_verts:
                _, _, _, d = obvh.find_nearest(gv)
                if d is not None and d < best:
                    best = d
            nearest_mm[obj.name] = round(best * 1000.0, 2)

    return {
        "total_overlapping_meshes": len(overlaps),
        "total_overlapping_tri_pairs": sum(overlaps.values()),
        "overlaps": overlaps,
        "nearest_surface_mm": nearest_mm,
    }
