#!/home/ahmet/.cache/skill-runtimes/gnm-3.0.0/venv/bin/python
"""Generate commercial-safe (Apache 2.0) 5-finger articulated bar-grip hand mesh from Google GNM v4 Body
calibrated to Handcraft-3D (MIT) Rail power-grip finger flexion hierarchy.

Outputs in `scripts/sources/`:
  - `gnm_grip_hand_L.glb`  : Watertight, UV-mapped, 5-finger left hand in canonical grip-centered frame:
                               Origin (0, 0, 0) = grip cylinder axis center
                               +X = forward (wrist -> knuckles)
                               +Y = bar axis (pinky -> thumb, i.e. +thumb_dir for Left hand)
                               +Z = palm normal (back-of-hand -> palm -> INTO bar)
                               (Right hand is built cleanly by mirroring Y -> -Y with reversed face winding.)
  - `gnm_grip_hand_meta.json`: Exact measured rod radius, wrist joint anchor, forearm direction & 360-deg wrap metrics.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("GNM_CACHE_DIR", "/home/ahmet/.cache/skill-runtimes/gnm-3.0.0/models")

import numpy as np
import trimesh
from gnm.shape import gnm_numpy

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCES_DIR = SCRIPT_DIR / "sources"
OUT_GLB = SOURCES_DIR / "gnm_grip_hand_L.glb"
OUT_META = SOURCES_DIR / "gnm_grip_hand_meta.json"


def _measure_wrap(pts_xyz_m: np.ndarray, rod_r_m: float) -> dict:
    """Measure 360-deg angular wrap around canonical Y bar axis (X-Z cross-section)."""
    # Restrict to grip axial zone (Y in [-0.045, +0.048])
    g = pts_xyz_m[(pts_xyz_m[:, 1] >= -0.048) & (pts_xyz_m[:, 1] <= 0.052)]
    rad = np.sqrt(g[:, 0] ** 2 + g[:, 2] ** 2)
    near = rad < (rod_r_m + 0.028)
    gn = g[near]
    ang = np.degrees(np.arctan2(gn[:, 2], gn[:, 0]))
    bins = np.zeros(24, dtype=int)
    for a in ang:
        bins[int(((a + 180.0) % 360.0) / 15.0) % 24] += 1
    cov_deg = int((bins > 0).sum() * 15)
    doubled = np.concatenate([bins == 0, bins == 0])
    max_gap = cur = 0
    for emp in doubled:
        cur = cur + 1 if emp else 0
        max_gap = max(max_gap, cur)
    c_off_mm = float(np.linalg.norm(gn[:, [0, 2]].mean(axis=0)) * 1000.0) if len(gn) else 999.0
    return {
        "min_clear_mm": round(float((rad.min() - rod_r_m) * 1000.0), 2),
        "wrap_coverage_deg": cov_deg,
        "max_open_gap_deg": min(360, max_gap * 15),
        "centroid_offset_mm": round(c_off_mm, 2),
        "near_verts": int(near.sum()),
    }


def _close_wrist_boundary(verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close the single open wrist cuff boundary loop with a clean fan cap so the hand mesh is 100% watertight."""
    # Find directed boundary half-edges (edge (a,b) whose reverse (b,a) does not exist)
    edge_set = set()
    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        edge_set.add((i0, i1))
        edge_set.add((i1, i2))
        edge_set.add((i2, i0))
    boundary = [(a, b) for (a, b) in edge_set if (b, a) not in edge_set]
    if not boundary:
        return verts, faces, uvs

    # Group boundary edges into closed loops (normally 1 wrist loop)
    nxt = {}
    for a, b in boundary:
        nxt.setdefault(a, []).append(b)

    new_verts = list(verts)
    new_uvs = list(uvs)
    new_faces = list(faces)

    visited = set()
    for a, b in boundary:
        if (a, b) in visited:
            continue
        loop = [a]
        cur = b
        visited.add((a, b))
        while cur != a and len(loop) < len(boundary) + 2:
            loop.append(cur)
            cands = [nb for nb in nxt.get(cur, []) if (cur, nb) not in visited]
            if not cands:
                break
            nx = cands[0]
            visited.add((cur, nx))
            cur = nx
        if len(loop) < 3:
            continue
        c_idx = len(new_verts)
        c_pos = np.mean(verts[loop], axis=0)
        c_uv = np.mean(uvs[loop], axis=0)
        new_verts.append(c_pos)
        new_uvs.append(c_uv)
        # Boundary half-edge goes a -> b, so closing cap needs reversed edge b -> a -> center!
        for k in range(len(loop)):
            va = loop[k]
            vb = loop[(k + 1) % len(loop)]
            new_faces.append(np.array([vb, va, c_idx], dtype=np.int32))

    return np.asarray(new_verts, dtype=np.float32), np.asarray(new_faces, dtype=np.int32), np.asarray(new_uvs, dtype=np.float32)


def build_gnm_grip_hand() -> dict:
    body = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.BODY,
    )
    jnames = list(body.joint_names)
    ident = np.zeros(body.identity_dim, dtype=np.float32)
    trans = np.zeros(3, dtype=np.float32)
    sw = body.skinning_weights.T  # (V, J)

    # 1. Neutral canonical left-hand frame: X=fwd, Y=thumb_side (pinky->index), Z=palm (into bar)
    T0 = body.get_posed_joint_transforms(ident, np.zeros((body.num_joints, 3), dtype=np.float32), trans)
    w_p = T0[jnames.index("left_hand"), :3, 3]
    e_p = T0[jnames.index("left_elbow"), :3, 3]
    i1_p = T0[jnames.index("left_hand_index_1"), :3, 3]
    m1_p = T0[jnames.index("left_hand_middle_1"), :3, 3]
    p1_p = T0[jnames.index("left_hand_pinky_1"), :3, 3]

    fwd = m1_p - w_p
    fwd /= np.linalg.norm(fwd)
    thumb_side = i1_p - p1_p
    thumb_side = thumb_side - fwd * np.dot(thumb_side, fwd)
    thumb_side /= np.linalg.norm(thumb_side)
    palm = np.cross(fwd, thumb_side)
    palm /= np.linalg.norm(palm)
    # Right-handed basis [X=fwd, Y=thumb_side, Z=palm] (det = +1)
    R_hf = np.column_stack([fwd, thumb_side, palm])
    assert np.linalg.det(R_hf) > 0.99

    # Target rod in neutral hand frame [X=fwd, Y=thumb_side, Z=palm] (mm):
    # Centered cleanly in palm pocket so all 4 fingers + opposed thumb close a full 360-deg ring!
    cx_mm, cz_mm, r_rod_mm = 80.5, 35.0, 14.0
    cy_mid_mm = -4.0  # Midline between index (+21mm) and pinky (-36mm)

    pose = np.zeros((body.num_joints, 3), dtype=np.float32)

    # 2. Calibrate all 4 fingers around (cx_mm, cz_mm, r_rod_mm) following Handcraft Rail_l hierarchy
    #    Note: Pinky MCP sits ~18 mm further aft than middle MCP, so allow deeper PIP/DIP curl so pinky
    #    hooks cleanly around the underside of the bar alongside ring/middle/index!
    finger_specs = {
        "index":  (32.0, 78.0, 50.0, -2.5, (18.0, 58.0), (0.65, 1.25)),
        "middle": (38.0, 82.0, 52.0,  0.0, (20.0, 58.0), (0.65, 1.25)),
        "ring":   (34.0, 80.0, 50.0,  2.0, (14.0, 56.0), (0.65, 1.30)),
        "pinky":  (28.0, 82.0, 58.0,  4.0, ( 6.0, 52.0), (0.75, 1.45)),
    }
    finger_report = {}
    for fn, (b1, b2, b3, splay_z, a1_rng, k_rng) in finger_specs.items():
        f_jidx = [jnames.index(f"left_hand_{fn}_{k}") for k in (1, 2, 3, 4)]
        fm = sw[:, f_jidx].sum(axis=1) > 0.45
        best_cfg = None
        for a1 in np.linspace(a1_rng[0], a1_rng[1], 18):
            for k_pip in np.linspace(k_rng[0], k_rng[1], 15):
                a2, a3 = min(108.0, b2 * k_pip), min(82.0, b3 * k_pip)
                p = pose.copy()
                p[jnames.index(f"left_hand_{fn}_1")] = np.radians((0.0, a1, splay_z))
                p[jnames.index(f"left_hand_{fn}_2")] = np.radians((0.0, a2, 0.0))
                p[jnames.index(f"left_hand_{fn}_3")] = np.radians((0.0, a3, 0.0))
                # Fast joint-bone prefilter before full skinning evaluation
                T = body.get_posed_joint_transforms(ident, p, trans)
                j2 = (R_hf.T @ (T[jnames.index(f"left_hand_{fn}_2"), :3, 3] - w_p)) * 1000.0
                j3 = (R_hf.T @ (T[jnames.index(f"left_hand_{fn}_3"), :3, 3] - w_p)) * 1000.0
                tip = (R_hf.T @ (T[jnames.index(f"left_hand_{fn}_4"), :3, 3] - w_p)) * 1000.0
                min_bone_pad = 1.5 if fn == "pinky" else 4.0
                if min(
                    math.hypot(j2[0] - cx_mm, j2[2] - cz_mm),
                    math.hypot(j3[0] - cx_mm, j3[2] - cz_mm),
                    math.hypot(tip[0] - cx_mm, tip[2] - cz_mm),
                ) < r_rod_mm + min_bone_pad:
                    continue
                vs = body(identity=ident, rotations=p, translation=trans)
                ph = ((vs[fm] - w_p) @ R_hf) * 1000.0  # [X=fwd, Y=thumb, Z=palm]
                d = np.sqrt((ph[:, 0] - cx_mm) ** 2 + (ph[:, 2] - cz_mm) ** 2) - r_rod_mm
                md = float(d.min())
                min_md = -1.6 if fn == "pinky" else 0.25
                if md < min_md:
                    continue
                tang = math.degrees(math.atan2(tip[2] - cz_mm, tip[0] - cx_mm))
                # Reward full wrap (tang ~ 95..155 deg) & tight clearance (~0.6mm)
                score = min(tang, 155.0) - abs(md - 0.6) * (2.0 if fn == "pinky" else 5.0) - abs(a1 - b1) * 0.12
                if best_cfg is None or score > best_cfg[0]:
                    best_cfg = (score, a1, a2, a3, md, tang, tip)
        assert best_cfg is not None, f"Failed to find wrap for {fn}"
        _, a1, a2, a3, md, tang, tip = best_cfg
        pose[jnames.index(f"left_hand_{fn}_1")] = np.radians((0.0, a1, splay_z))
        pose[jnames.index(f"left_hand_{fn}_2")] = np.radians((0.0, a2, 0.0))
        pose[jnames.index(f"left_hand_{fn}_3")] = np.radians((0.0, a3, 0.0))
        finger_report[fn] = {
            "curl_deg": [round(float(a1), 1), round(float(a2), 1), round(float(a3), 1)],
            "clear_mm": round(float(md), 2),
            "tip_angle_deg": round(float(tang), 1),
        }
        print(f"  {fn:7s}: curl=({a1:4.1f},{a2:4.1f},{a3:4.1f}) clear={md:4.2f}mm tip_ang={tang:5.1f} deg")

    # 3. Calibrate opposed Thumb wrapping cleanly over the top/front (+Z/+X) of the rod
    #    and locking securely across the index/middle side without piercing the rod or fingers!
    th_jidx = [jnames.index(f"left_hand_thumb_{k}") for k in (1, 2, 3, 4)]
    th_m = sw[:, th_jidx].sum(axis=1) > 0.35
    best_th = (-1e9, None)
    for rx in np.linspace(-30.0, 20.0, 6):
        for ry in np.linspace(-10.0, 45.0, 6):
            for rz in np.linspace(-60.0, -10.0, 6):
                for t2 in (30.0, 44.0, 56.0):
                    p = pose.copy()
                    p[jnames.index("left_hand_thumb_1")] = np.radians((rx, ry, rz))
                    p[jnames.index("left_hand_thumb_2")] = np.radians((0.0, t2, 0.0))
                    p[jnames.index("left_hand_thumb_3")] = np.radians((0.0, 42.0, 0.0))
                    T = body.get_posed_joint_transforms(ident, p, trans)
                    j2 = (R_hf.T @ (T[jnames.index("left_hand_thumb_2"), :3, 3] - w_p)) * 1000.0
                    j3 = (R_hf.T @ (T[jnames.index("left_hand_thumb_3"), :3, 3] - w_p)) * 1000.0
                    j4 = (R_hf.T @ (T[jnames.index("left_hand_thumb_4"), :3, 3] - w_p)) * 1000.0
                    # [X=fwd, Y=thumb, Z=palm]: want thumb arcing over +Z (palm front) & locking across X ~ cx..cx+14
                    if j4[2] < cz_mm + 12.0 or j4[0] < cx_mm - 16.0 or j4[0] > cx_mm + 28.0:
                        continue
                    if j4[1] < -5.0 or j4[1] > 38.0:
                        continue
                    if min(
                        math.hypot(j2[0] - cx_mm, j2[2] - cz_mm),
                        math.hypot(j3[0] - cx_mm, j3[2] - cz_mm),
                        math.hypot(j4[0] - cx_mm, j4[2] - cz_mm),
                    ) < r_rod_mm + 5.6:
                        continue
                    vs = body(identity=ident, rotations=p, translation=trans)
                    pth = ((vs[th_m] - w_p) @ R_hf) * 1000.0
                    dth = np.sqrt((pth[:, 0] - cx_mm) ** 2 + (pth[:, 2] - cz_mm) ** 2) - r_rod_mm
                    mth = float(dth.min())
                    if mth < 0.45:
                        continue
                    score = (
                        -abs(j4[0] - (cx_mm + 8.0)) * 1.3
                        - abs(j4[2] - (cz_mm + 21.0)) * 1.4
                        - abs(j4[1] - 12.0) * 0.8
                        - abs(mth - 0.85) * 5.0
                    )
                    if score > best_th[0]:
                        best_th = (score, (rx, ry, rz, t2, mth, j3, j4))

    assert best_th[1] is not None, "Failed to find opposed thumb grip pose"
    rx, ry, rz, t2, mth, j3, j4 = best_th[1]
    pose[jnames.index("left_hand_thumb_1")] = np.radians((rx, ry, rz))
    pose[jnames.index("left_hand_thumb_2")] = np.radians((0.0, t2, 0.0))
    pose[jnames.index("left_hand_thumb_3")] = np.radians((0.0, 42.0, 0.0))
    print(f"  thumb  : t1=({rx:.1f},{ry:.1f},{rz:.1f}) t2={t2:.1f} clear={mth:.2f}mm tip={np.round(j4, 1)}")

    # 4. Evaluate final posed hand + soft-tissue palm imprint around r_rod + 0.8mm so 0 penetration is guaranteed!
    verts_w = body(identity=ident, rotations=pose, translation=trans)
    T_final = body.get_posed_joint_transforms(ident, pose, trans)

    # Extract hand + 42 mm forearm cuff stub cleanly
    arm_dir = w_p - e_p
    arm_dir /= np.linalg.norm(arm_dir)
    lh_idx = [i for i, n in enumerate(jnames) if n.startswith("left_hand")]
    lw_sum = sw[:, lh_idx].sum(axis=1)
    proj_w = (body.template_vertex_positions - w_p) @ arm_dir
    near_w = np.linalg.norm(body.template_vertex_positions - w_p, axis=1) < 0.24
    v_mask = (lw_sum > 0.05) | ((sw[:, jnames.index("left_elbow")] + lw_sum > 0.5) & (proj_w > -0.044) & near_w)

    tris_all = body.triangles
    tri_keep = v_mask[tris_all].all(axis=1)
    kept_tris_orig = tris_all[tri_keep]
    used_vidx = np.unique(kept_tris_orig)
    remap = np.full(body.num_vertices, -1, dtype=np.int32)
    remap[used_vidx] = np.arange(len(used_vidx), dtype=np.int32)
    faces_sub = remap[kept_tris_orig]

    # Transform to canonical grip-centered frame:
    #   Origin = rod center (cx, cy_mid, cz) in hand frame; +X=fwd, +Y=thumb_side, +Z=palm
    rod_center_hf = np.array([cx_mm, cy_mid_mm, cz_mm], dtype=np.float64) * 1e-3
    verts_hf = (verts_w[used_vidx] - w_p) @ R_hf
    verts_grip = (verts_hf - rod_center_hf).astype(np.float32)

    # Apply subtle physiological soft-tissue palm compression for any palm pad vertices within r_rod + 0.8 mm
    # (just like real leather/palm flesh flattening smoothly against the gripped cylinder, NEVER pushing the hand away!)
    r_rod_m = r_rod_mm * 1e-3
    r_clear_m = r_rod_m + 0.0008
    in_grip_band = (verts_grip[:, 1] >= -0.055) & (verts_grip[:, 1] <= 0.055)
    rad_xz = np.sqrt(verts_grip[:, 0] ** 2 + verts_grip[:, 2] ** 2)
    compress_mask = in_grip_band & (rad_xz < r_clear_m) & (rad_xz > 1e-5)
    n_compressed = int(compress_mask.sum())
    if n_compressed > 0:
        scale_r = r_clear_m / rad_xz[compress_mask]
        verts_grip[compress_mask, 0] *= scale_r
        verts_grip[compress_mask, 2] *= scale_r

    # Subtle wrist cuff taper (x_hf < -0.010 -> tucks cleanly INSIDE Castle Guard's armored vambrace!)
    x_hf_sub = verts_hf[:, 0]
    wrist_local = -rod_center_hf  # position of left_hand wrist in canonical grip frame
    cuff_mask = x_hf_sub < -0.008
    if cuff_mask.any():
        t_cuff = np.clip((-0.008 - x_hf_sub[cuff_mask]) / 0.036, 0.0, 1.0)
        shrink = 1.0 - 0.14 * (t_cuff ** 1.2)
        dy = verts_grip[cuff_mask, 1] - wrist_local[1]
        dz = verts_grip[cuff_mask, 2] - wrist_local[2]
        verts_grip[cuff_mask, 1] = wrist_local[1] + dy * shrink
        verts_grip[cuff_mask, 2] = wrist_local[2] + dz * shrink

    # Build clean UVs (use GNM vertex UVs if available, else triplanar cylindrical)
    if hasattr(body, "vertex_uvs") and body.vertex_uvs is not None and len(body.vertex_uvs) == body.num_vertices:
        uvs_sub = np.asarray(body.vertex_uvs[used_vidx], dtype=np.float32)
    else:
        u = (np.arctan2(verts_grip[:, 2], verts_grip[:, 0]) / (2.0 * math.pi)) + 0.5
        v = (verts_grip[:, 1] - verts_grip[:, 1].min()) / max(1e-5, float(verts_grip[:, 1].max() - verts_grip[:, 1].min()))
        uvs_sub = np.column_stack([u, v]).astype(np.float32)

    # Close open wrist cuff boundary loop -> 100% watertight solid!
    verts_wt, faces_wt, uvs_wt = _close_wrist_boundary(verts_grip, faces_sub, uvs_sub)

    # Verify outward winding via signed volume
    v0 = verts_wt[faces_wt[:, 0]]
    v1 = verts_wt[faces_wt[:, 1]]
    v2 = verts_wt[faces_wt[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        faces_wt = faces_wt[:, [0, 2, 1]]
        signed_vol = -signed_vol

    mesh = trimesh.Trimesh(
        vertices=verts_wt,
        faces=faces_wt,
        visual=trimesh.visual.TextureVisuals(uv=uvs_wt),
        process=False,
    )
    assert mesh.is_watertight, "GNM grip hand mesh is NOT watertight!"

    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    # Note: trimesh exports GLB raw coordinates without Y-up axis swap!
    # Wait: Blender glTF importer ALWAYS maps glTF (X, Y, Z) [Y-up] -> Blender (X, -Z, Y) [Z-up].
    # So we store GLB in standard glTF Y-up: (x_gl, y_gl, z_gl) = (x_b, z_b, -y_b)
    # so that Blender's glTF importer restores our EXACT canonical grip frame (X=fwd, Y=thumb, Z=palm)!
    verts_gltf_yup = np.column_stack([verts_wt[:, 0], verts_wt[:, 2], -verts_wt[:, 1]]).astype(np.float32)
    mesh_exp = trimesh.Trimesh(
        vertices=verts_gltf_yup,
        faces=faces_wt,
        visual=trimesh.visual.TextureVisuals(uv=uvs_wt),
        process=False,
    )
    mesh_exp.export(str(OUT_GLB))

    wrap_stats = _measure_wrap(verts_wt, r_rod_m)
    forearm_dir_hf = (R_hf.T @ ((e_p - w_p) / np.linalg.norm(e_p - w_p)))
    meta = {
        "source": "Google GNM v4 Body (Apache 2.0) + Handcraft-3D Rail grip flexion hierarchy (MIT)",
        "canonical_frame_blender": {
            "origin": "grip cylinder centerline center (0, 0, 0)",
            "+X": "forward (wrist -> knuckles)",
            "+Y": "bar axis (+thumb_dir for Left hand; mirror Y -> -Y for Right hand)",
            "+Z": "palm normal (back-of-hand -> palm -> into bar)",
        },
        "rod_radius_m": round(r_rod_m, 5),
        "wrist_pos_local_m": [round(float(v), 5) for v in wrist_local],
        "forearm_dir_local": [round(float(v), 5) for v in forearm_dir_hf],
        "verts": int(len(verts_wt)),
        "tris": int(len(faces_wt)),
        "watertight": bool(mesh.is_watertight),
        "signed_vol_cm3": round(signed_vol * 1e6, 2),
        "soft_tissue_compressed_verts": n_compressed,
        "fingers": finger_report,
        "thumb": {
            "t1_deg": [round(float(rx), 1), round(float(ry), 1), round(float(rz), 1)],
            "t2_deg": round(float(t2), 1),
            "t3_deg": 42.0,
            "clear_mm": round(float(mth), 2),
        },
        "wrap_metrics": wrap_stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nEXPORTED: {OUT_GLB} ({OUT_GLB.stat().st_size // 1024} KB)")
    print(f"META:     {json.dumps(meta['wrap_metrics'])} | watertight={meta['watertight']} | tris={meta['tris']} | compressed={n_compressed}")
    return meta


if __name__ == "__main__":
    build_gnm_grip_hand()
