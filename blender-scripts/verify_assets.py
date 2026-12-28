"""Automated deep verification suite for Faz 2 3D GLB assets & 4-view preview PNGs.

Checks:
  1. glTF 2.0 binary header, JSON chunk, BIN chunk & full scene-graph world-space bounds on all 5 GLBs.
  2. Exact Three.js Y-up coordinate, span, projected wing planform area & dimension tolerances against physics-spec.md §6.
  3. Zero NaN/Inf vertices, zero non-identity/non-unit-scale nodes, zero missing normals/UVs.
  4. REAL embedded PNG decompression & pixel statistics (proves every texture is non-black & non-flat!).
  5. Multi-material slot preservation on Sculta mechanical hardware & Modern 2026 wing/tail meshes.
  6. Direct glTF vertex verification of uccello-modern-2026 tail incidence (i_t = -8.39 deg),
     tail span (b_t = 3.36 m), and horizontal stabilizer clearance above tail boom.
  7. Closed-mesh topology & winding lock across EVERY mesh in EVERY GLB:
     - Divergence-theorem axis surface flux balance (`max_imb <= 0.02`) & outward signed volume (`vol > 0`).
     - Position-welded directed half-edge consistency (`same_dir_edges == 0`, `boundary_edges == 0`).
     - Triangle geometric normal vs world-transformed exported vertex `NORMAL` winding agreement (`winding_mismatch == 0`).
     - Non-degenerate box-projected UVs on all Sculta hardware meshes (zero zero-area UV triangles).
  8. Exact 3D segment-triangle clearance locks on pulley/rope/frame assemblies (`1487`, `1505` all spans),
     structural coplanar same-normal Z-fighting locks across timber/frame beams (`dist < 0.2 mm`, `[NOTE 7]`),
     structural contact & connected-component locks (zero floating/disconnected parts, `[NOTE 8]`/`[NOTE 9]`),
     and full-chord under-wing & under-TE tail-boom clearance on `uccello-modern-2026.glb`.
  9. All expected 4-view (2400x1676) & detail QA (1200x800) studio PNGs exist with valid headers.
 10. Zero unintended .stl / .3mf Part 2 maker files created in Faz 2.
"""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path
from typing import List, Tuple

sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_3D_DIR = SCRIPT_DIR.parent
PREVIEWS_DIR = ASSETS_3D_DIR / "previews"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inspect_glb import (  # noqa: E402
    _transform_point,
    inspect_glb,
    iter_scene_mesh_instances,
    load_glb,
    read_accessor_indices,
    read_accessor_vec2,
    read_accessor_vec3,
)


EXPECTED_MODELS = {
    "ornithopter-1487.glb": {
        "span_x_m": (10.45, 10.58),
        "length_z_m": (2.5, 3.6),
        "height_y_m": (1.0, 2.0),
        "wing_area_m2": (17.6, 18.4),
        "wing_mesh_prefixes": ("SM_Orn_LinenMembrane",),
        "multimat_prefixes": ("SM_Orn_PulleyUpper_", "SM_Orn_PulleyLower_", "SM_Orn_ShoulderHinge_", "SM_Orn_KnuckleHinge_"),
        "sculta_prefixes": ("SM_Orn_PulleyUpper_", "SM_Orn_PulleyLower_", "SM_Orn_ShoulderHinge_", "SM_Orn_KnuckleHinge_"),
        "expect_tail_meshes": False,
        "max_kb": 4000.0,
        "max_tris": 42000,
        "min_images": 10,
    },
    "grande-uccello-1505.glb": {
        "span_x_m": (11.65, 11.78),
        "length_z_m": (2.6, 3.8),
        "height_y_m": (2.2, 2.8),
        "wing_area_m2": (22.3, 23.3),
        "wing_mesh_prefixes": ("SM_1505_LinenMembrane", "SM_1505_LinenCenter"),
        "multimat_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "sculta_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "expect_tail_meshes": False,
        "max_kb": 4200.0,
        "max_tris": 48000,
        "min_images": 10,
    },
    "grande-uccello-1505-7m.glb": {
        "span_x_m": (6.95, 7.08),
        "length_z_m": (2.4, 3.6),
        "height_y_m": (2.2, 2.8),
        "wing_area_m2": (12.7, 13.3),
        "wing_mesh_prefixes": ("SM_1505_LinenMembrane", "SM_1505_LinenCenter"),
        "multimat_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "sculta_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "expect_tail_meshes": False,
        "max_kb": 4200.0,
        "max_tris": 48000,
        "min_images": 10,
    },
    "grande-uccello-1505-14m.glb": {
        "span_x_m": (13.95, 14.08),
        "length_z_m": (2.7, 3.9),
        "height_y_m": (2.2, 2.8),
        "wing_area_m2": (27.4, 28.6),
        "wing_mesh_prefixes": ("SM_1505_LinenMembrane", "SM_1505_LinenCenter"),
        "multimat_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "sculta_prefixes": ("SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_", "SM_1505_KnuckleHinge_"),
        "expect_tail_meshes": False,
        "max_kb": 4200.0,
        "max_tris": 48000,
        "min_images": 10,
    },
    "uccello-modern-2026.glb": {
        "span_x_m": (10.98, 11.02),  # Strict: zero spar poke-through past 11.00 m!
        "length_z_m": (5.4, 6.2),    # includes l_t = 4.136 m tail arm!
        "height_y_m": (2.2, 3.0),
        "wing_area_m2": (17.1, 17.9),
        "wing_mesh_prefixes": ("SM_2026_MainWing_NACA4412_L", "SM_2026_MainWing_NACA4412_R"),
        "multimat_prefixes": (
            "SM_2026_MainWing_NACA4412_L",
            "SM_2026_MainWing_NACA4412_R",
            "SM_2026_HorizontalStabilizer",
            "SM_2026_VerticalFin",
            "SM_2026_NoseKingpostHub",
        ),
        "sculta_prefixes": ("SM_2026_NoseKingpostHub",),
        "expect_tail_meshes": True,
        "max_kb": 2400.0,
        "max_tris": 18000,
        "min_images": 7,
    },
}

CANONICAL_SUBNODES = ("sol_kanat", "sag_kanat", "govde", "kuyruk", "manken")

EXPECTED_PREVIEWS = [
    ("ornithopter-1487-4view.png", (2400, 1676)),
    ("ornithopter-1487-detail-qa.png", (1200, 800)),
    ("ornithopter-1487-joints-qa.png", (1200, 800)),
    ("grande-uccello-1505-4view.png", (2400, 1676)),
    ("grande-uccello-1505-detail-qa.png", (1200, 800)),
    ("grande-uccello-1505-joints-qa.png", (1200, 800)),
    ("grande-uccello-1505-7m-4view.png", (2400, 1676)),
    ("grande-uccello-1505-14m-4view.png", (2400, 1676)),
    ("uccello-modern-2026-4view.png", (2400, 1676)),
    ("uccello-modern-2026-detail-qa.png", (1200, 800)),
    ("uccello-modern-2026-tail-qa.png", (1200, 800)),
    ("faz3b1/faz3b1-color-comparison.png", (2160, 1516)),
    ("faz3b1/faz3b1-grip-axial-qa.png", (2160, 1694)),
    ("faz3b1/faz3b1-1487-8view-macro.png", (2880, 1514)),
    ("faz3b1/faz3b1-1505-8view-macro.png", (2880, 1514)),
    ("faz3b1/faz3b1-2026-8view-macro.png", (2880, 1514)),
]


def _decode_png_stats(png_bytes: bytes) -> Tuple[int, int, float, float]:
    """Decode an 8-bit RGB/RGBA PNG (filter-reconstructed) and return (w, h, mean, std)."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG magic")
    w, h, bit_depth, color_type = struct.unpack_from(">IIBB", png_bytes, 16)
    bpp = {2: 3, 6: 4, 0: 1, 4: 2}.get(color_type, 3)
    assert bit_depth == 8, f"Unsupported bit_depth={bit_depth}"

    pos = 8
    idats = []
    while pos < len(png_bytes):
        clen, ctype = struct.unpack_from(">I4s", png_bytes, pos)
        if ctype == b"IDAT":
            idats.append(png_bytes[pos + 8 : pos + 8 + clen])
        pos += 12 + clen
    raw = zlib.decompress(b"".join(idats))
    stride = w * bpp

    # Reconstruct scanlines (PNG filters 0..4) using prime sampling strides to avoid periodic-tile aliasing
    prev = bytearray(stride)
    samples: List[int] = []
    row_step = 7
    col_step_px = 7
    for y in range(h):
        row_start = y * (stride + 1)
        flt = raw[row_start]
        cur = bytearray(raw[row_start + 1 : row_start + 1 + stride])
        if flt == 1:  # Sub
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif flt == 2:  # Up
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif flt == 3:  # Average
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        if y % row_step == 0:
            # Sample RGB channels (exclude alpha if RGBA)
            for x in range(0, stride, bpp * col_step_px):
                samples.extend(cur[x : x + min(3, bpp)])
        prev = cur

    mean = sum(samples) / max(1, len(samples))
    var = sum((v - mean) ** 2 for v in samples) / max(1, len(samples))
    return w, h, mean, math.sqrt(var)


def verify_embedded_textures(path: Path) -> List[str]:
    gltf, bin_data, _ = load_glb(path)
    errs: List[str] = []
    for idx, img in enumerate(gltf.get("images", [])):
        bv = gltf["bufferViews"][img["bufferView"]]
        png_bytes = bin_data[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        w, h, mean, std = _decode_png_stats(png_bytes)
        if w < 128 or h < 128:
            errs.append(f"{path.name}: image[{idx}] {img.get('name')} too small ({w}x{h})")
        if mean < 8.0:
            errs.append(f"{path.name}: image[{idx}] {img.get('name')} appears ALL-BLACK (mean={mean:.2f})")
        if std < 1.0:
            errs.append(f"{path.name}: image[{idx}] {img.get('name')} appears FLAT/SOLID (std={std:.2f})")
    return errs


def compute_wing_planform_area_glb(path: Path, prefixes: Tuple[str, ...]) -> float:
    """Compute top-projected XZ planform area (m^2) in glTF Y-up space from exported GLB triangles."""
    gltf, bin_data, _ = load_glb(path)
    meshes = gltf.get("meshes", [])
    total_area = 0.0
    for _, mesh_idx, world_m in iter_scene_mesh_instances(gltf):
        m = meshes[mesh_idx]
        mname = m.get("name", "")
        if not any(mname.startswith(pref) for pref in prefixes):
            continue
        for prim in m.get("primitives", []):
            pts = [_transform_point(world_m, p) for p in read_accessor_vec3(gltf, bin_data, prim["attributes"]["POSITION"])]
            if "indices" in prim:
                idxs = read_accessor_indices(gltf, bin_data, prim["indices"])
            else:
                idxs = list(range(len(pts)))
            for k in range(0, len(idxs), 3):
                p0, p1, p2 = pts[idxs[k]], pts[idxs[k + 1]], pts[idxs[k + 2]]
                # Cross product (p1-p0) x (p2-p0), Y component > 0 means upward-facing top surface in glTF Y-up
                ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                ny = uz * vx - ux * vz
                if ny > 0.0:
                    total_area += 0.5 * ny
    return total_area


def verify_multimat_meshes(path: Path, prefixes: Tuple[str, ...]) -> List[str]:
    gltf, _, _ = load_glb(path)
    errs: List[str] = []
    matched = 0
    for m in gltf.get("meshes", []):
        mname = m.get("name", "")
        if any(mname.startswith(pref) for pref in prefixes):
            matched += 1
            if len(m.get("primitives", [])) < 2:
                errs.append(f"{path.name}: multi-material mesh {mname} collapsed to {len(m.get('primitives', []))} primitive(s)!")
    if matched == 0:
        errs.append(f"{path.name}: no multi-material meshes found matching {prefixes}")
    return errs


def _normal_mat3_from_mat4(m: List[float]) -> Tuple[float, ...]:
    """Compute row-major 3x3 inverse-transpose (cofactor) matrix for transforming vertex normals by column-major mat4."""
    a00, a10, a20 = m[0], m[1], m[2]
    a01, a11, a21 = m[4], m[5], m[6]
    a02, a12, a22 = m[8], m[9], m[10]
    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-12:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    inv_d = 1.0 / det
    return (
        c00 * inv_d, c01 * inv_d, c02 * inv_d,
        c10 * inv_d, c11 * inv_d, c12 * inv_d,
        c20 * inv_d, c21 * inv_d, c22 * inv_d,
    )


def _transform_normal(nm3: Tuple[float, ...], n: Tuple[float, float, float]) -> Tuple[float, float, float]:
    nx, ny, nz = n
    return (
        nm3[0] * nx + nm3[1] * ny + nm3[2] * nz,
        nm3[3] * nx + nm3[4] * ny + nm3[5] * nz,
        nm3[6] * nx + nm3[7] * ny + nm3[8] * nz,
    )


def _seg_tri_intersect(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
) -> bool:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1e-12:
        return False
    inv = 1.0 / det
    tx, ty, tz = p0[0] - v0[0], p0[1] - v0[1], p0[2] - v0[2]
    u = (tx * px + ty * py + tz * pz) * inv
    if u < -1e-6 or u > 1.0 + 1e-6:
        return False
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if v < -1e-6 or u + v > 1.0 + 1e-6:
        return False
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    return 0.0 <= t <= 1.0


def _count_mesh_edge_hits(
    pts_a: List[Tuple[float, float, float]],
    tris_a: List[Tuple[int, int, int]],
    pts_b: List[Tuple[float, float, float]],
    tris_b: List[Tuple[int, int, int]],
) -> int:
    if not pts_a or not pts_b:
        return 0
    mn_a = [min(p[i] for p in pts_a) for i in range(3)]
    mx_a = [max(p[i] for p in pts_a) for i in range(3)]
    mn_b = [min(p[i] for p in pts_b) for i in range(3)]
    mx_b = [max(p[i] for p in pts_b) for i in range(3)]
    for i in range(3):
        if mx_a[i] < mn_b[i] or mx_b[i] < mn_a[i]:
            return 0
    cand_b = []
    for i0, i1, i2 in tris_b:
        p0, p1, p2 = pts_b[i0], pts_b[i1], pts_b[i2]
        if (
            max(p0[0], p1[0], p2[0]) < mn_a[0] or min(p0[0], p1[0], p2[0]) > mx_a[0]
            or max(p0[1], p1[1], p2[1]) < mn_a[1] or min(p0[1], p1[1], p2[1]) > mx_a[1]
            or max(p0[2], p1[2], p2[2]) < mn_a[2] or min(p0[2], p1[2], p2[2]) > mx_a[2]
        ):
            continue
        cand_b.append((p0, p1, p2))
    if not cand_b:
        return 0
    edges_a = set()
    for i0, i1, i2 in tris_a:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            edges_a.add((a, b) if a < b else (b, a))
    hits = 0
    for a, b in edges_a:
        pa, pb = pts_a[a], pts_a[b]
        if (
            max(pa[0], pb[0]) < mn_b[0] or min(pa[0], pb[0]) > mx_b[0]
            or max(pa[1], pb[1]) < mn_b[1] or min(pa[1], pb[1]) > mx_b[1]
            or max(pa[2], pb[2]) < mn_b[2] or min(pa[2], pb[2]) > mx_b[2]
        ):
            continue
        for p0, p1, p2 in cand_b:
            if _seg_tri_intersect(pa, pb, p0, p1, p2):
                hits += 1
                break
    return hits


def _extract_world_meshes(path: Path) -> dict:
    gltf, bin_data, _ = load_glb(path)
    meshes = gltf.get("meshes", [])
    out = {}
    for _, m_idx, wm in iter_scene_mesh_instances(gltf):
        m = meshes[m_idx]
        mname = m.get("name", f"mesh_{m_idx}")
        pts: List[Tuple[float, float, float]] = []
        tris: List[Tuple[int, int, int]] = []
        for prim in m.get("primitives", []):
            p_list = [_transform_point(wm, p) for p in read_accessor_vec3(gltf, bin_data, prim["attributes"]["POSITION"])]
            idxs = read_accessor_indices(gltf, bin_data, prim["indices"]) if "indices" in prim else list(range(len(p_list)))
            off = len(pts)
            pts.extend(p_list)
            for k in range(0, len(idxs), 3):
                tris.append((off + idxs[k], off + idxs[k + 1], off + idxs[k + 2]))
        out[mname] = (pts, tris)
    return out


def verify_pulley_and_frame_clearances(path: Path) -> List[str]:
    """Enforce zero unintended collisions between pulleys, ropes, sheaves, cheeks, brackets, and structural frames."""
    wmeshes = _extract_world_meshes(path)
    errs: List[str] = []
    fname = path.name

    def check_pairs(src_prefixes: Tuple[str, ...], dst_prefixes: Tuple[str, ...]) -> None:
        srcs = [k for k in sorted(wmeshes) if any(k.startswith(p) for p in src_prefixes)]
        dsts = [k for k in sorted(wmeshes) if any(k.startswith(p) for p in dst_prefixes)]
        for s in srcs:
            for d in dsts:
                if s == d:
                    continue
                hits = _count_mesh_edge_hits(wmeshes[s][0], wmeshes[s][1], wmeshes[d][0], wmeshes[d][1])
                if hits > 0:
                    errs.append(f"{fname}: unintended collision {s} x {d} ({hits} intersecting edges)")

    if fname == "ornithopter-1487.glb":
        check_pairs(
            ("SM_Orn_RopeDownstroke_", "SM_Orn_RopeUpstroke_"),
            (
                "SM_Orn_PulleyUpper_", "SM_Orn_PulleyLower_",
                "SM_Orn_Rail_", "SM_Orn_PulleyBracket_", "SM_Orn_GantryMast_",
                "SM_Orn_GantryNodeCollar_", "SM_Orn_GantryNodeGusset_",
                "SM_Orn_PulleyPost_", "SM_Orn_PulleyArchBeam", "SM_Orn_ShoulderBeam",
                "SM_Orn_LinenMembrane_", "SM_Orn_ShoulderHinge_", "SM_Orn_KnuckleHinge_",
            ),
        )
        check_pairs(
            ("SM_Orn_PulleyUpper_", "SM_Orn_PulleyLower_"),
            (
                "SM_Orn_Rail_", "SM_Orn_PulleyBracket_", "SM_Orn_PulleyArchBeam",
                "SM_Orn_PulleyPost_", "SM_Orn_GantryMast_", "SM_Orn_ShoulderBeam",
                "SM_Orn_GantryNodeCollar_", "SM_Orn_GantryNodeGusset_", "SM_Orn_ShoulderHinge_",
            ),
        )
        check_pairs(
            ("SM_Orn_ShoulderHinge_", "SM_Orn_KnuckleHinge_"),
            (
                "SM_Orn_ShoulderBeam", "SM_Orn_ShoulderTenon_",
                "SM_Orn_MainSparInboard_", "SM_Orn_MainSparOutboard_",
                "SM_Orn_LinenMembrane_", "SM_Orn_GantryNodeCollar_",
                "SM_Orn_Rib_", "SM_Orn_RibLash_",
            ),
        )
        check_pairs(
            ("SM_Orn_BuoyancyBag_OtroLungo",),
            ("SM_Orn_Crossbeam_", "SM_Orn_Rail_"),
        )
        check_pairs(
            ("SM_Orn_FootStirrup_",),
            ("SM_Orn_Rail_", "SM_Orn_Crossbeam_"),
        )
        check_pairs(
            ("SM_Orn_GantryNodeBolt_",),
            ("SM_Orn_PulleyPost_", "SM_Orn_GantryMast_", "SM_Orn_GantryBrace_", "SM_Orn_GantryNoseBrace_"),
        )
        check_pairs(
            ("SM_Orn_Rib_", "SM_Orn_RibLash_"),
            ("SM_Orn_LinenMembrane_",),
        )
    elif fname.startswith("grande-uccello-1505"):
        check_pairs(
            ("SM_1505_WarpControlRope_",),
            (
                "SM_1505_PulleyKeel_", "SM_1505_PulleyFrame_",
                "SM_1505_AFrameLeg_", "SM_1505_AFrameAftBrace_",
                "SM_1505_CentralKeel", "SM_1505_PulleyCrossbeam",
                "SM_1505_NoseYokeCollar", "SM_1505_AFrameApexCollar",
                "SM_1505_PulleyLegBracket_", "SM_1505_LinenMembrane_",
                "SM_1505_LinenCenter", "SM_1505_ControlBar",
            ),
        )
        check_pairs(
            ("SM_1505_PulleyFrame_", "SM_1505_PulleyKeel_"),
            (
                "SM_1505_AFrameLeg_", "SM_1505_AFrameAftBrace_",
                "SM_1505_PulleyCrossbeam", "SM_1505_CentralKeel",
                "SM_1505_NoseYokeCollar", "SM_1505_AFrameApexCollar",
                "SM_1505_ControlBar", "SM_1505_PulleyLegBracket_",
                "SM_1505_ControlLever_",
            ),
        )
        check_pairs(
            ("SM_1505_KnuckleHinge_",),
            (
                "SM_1505_MainSparInboard_", "SM_1505_MainSparOutboard_",
                "SM_1505_BatThumb_", "SM_1505_BatThumbLash_", "SM_1505_LinenMembrane_",
                "SM_1505_BambooRib_", "SM_1505_RibLash_",
                "SM_1505_UpperStayIn_", "SM_1505_LowerStayIn_",
            ),
        )
        check_pairs(
            ("SM_1505_BambooRib_", "SM_1505_RibLash_"),
            ("SM_1505_LinenMembrane_", "SM_1505_LinenCenter", "SM_1505_BatThumb_", "SM_1505_BatThumbLash_"),
        )
        check_pairs(
            ("SM_1505_UpperStayOut_", "SM_1505_UpperStayIn_", "SM_1505_KingpostAftStay"),
            ("SM_1505_LinenMembrane_", "SM_1505_LinenCenter", "SM_1505_BambooRib_"),
        )
        check_pairs(
            ("SM_1505_AFrameAftBrace_",),
            ("SM_1505_PilotHarnessSling", "SM_1505_HarnessBelt_"),
        )
        check_pairs(
            ("SM_1505_LowerStayIn_",),
            ("SM_1505_AFrameLeg_", "SM_1505_AFrameAftBrace_"),
        )
        check_pairs(
            ("SM_1505_RootLashing_",),
            ("SM_1505_LinenCenter",),
        )
        check_pairs(
            ("SM_1505_HarnessHangStrap_", "SM_1505_HarnessKeelCollar"),
            ("SM_1505_LinenCenter", "SM_1505_LinenMembrane_", "SM_1505_AFrameAftBrace_", "SM_1505_AFrameLeg_"),
        )
        check_pairs(
            ("SM_1505_FootStirrup_",),
            ("SM_1505_HarnessBelt_", "SM_1505_ControlBar", "SM_1505_AFrameLeg_", "SM_1505_AFrameAftBrace_"),
        )
        # Coaxial radial clearance check on 1505 RootLashing vs RootSparStub (ZERO wood poking through leather!)
        for tag in ("L", "R"):
            lash_name = f"SM_1505_RootLashing_{tag}"
            stub_name = f"SM_1505_RootSparStub_{tag}"
            if lash_name in wmeshes and stub_name in wmeshes:
                l_pts = wmeshes[lash_name][0]
                s_pts = wmeshes[stub_name][0]
                # Deduplicate welded ring vertices of the 2-ring cylindrical stub to get exact end-cap centroids
                uniq_s = sorted(
                    {(round(p[0], 5), round(p[1], 5), round(p[2], 5)) for p in s_pts},
                    key=lambda p: abs(p[0]),
                )
                half_n = len(uniq_s) // 2
                in_ring = uniq_s[:half_n]
                out_ring = uniq_s[half_n:]
                c0 = tuple(sum(p[i] for p in in_ring) / len(in_ring) for i in range(3))
                c1 = tuple(sum(p[i] for p in out_ring) / len(out_ring) for i in range(3))
                ax = (c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2])
                al = math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2)
                u = (ax[0] / al, ax[1] / al, ax[2] / al)

                def _rad_dist(pt: Tuple[float, float, float]) -> Tuple[float, float]:
                    dx, dy, dz = pt[0] - c0[0], pt[1] - c0[1], pt[2] - c0[2]
                    t = dx * u[0] + dy * u[1] + dz * u[2]
                    rx, ry, rz = dx - t * u[0], dy - t * u[1], dz - t * u[2]
                    return t, math.sqrt(rx * rx + ry * ry + rz * rz)

                l_rads = [_rad_dist(p)[1] for p in l_pts]
                s_rads = [_rad_dist(p)[1] for p in s_pts]
                min_lash_r = min(l_rads)
                max_stub_r = max(s_rads)
                if min_lash_r - max_stub_r < 0.003:
                    errs.append(
                        f"{fname}: {lash_name} radial clearance too tight vs {stub_name} "
                        f"(min_lash_r={min_lash_r:.4f} vs max_stub_r={max_stub_r:.4f})"
                    )
    elif fname == "uccello-modern-2026.glb":
        check_pairs(
            ("SM_2026_KingpostTailWire",),
            ("SM_2026_VerticalFin", "SM_2026_HorizontalStabilizer", "SM_2026_MainWing_NACA4412"),
        )
        check_pairs(
            ("SM_2026_HorizontalStabilizer",),
            ("SM_2026_CarbonTailBoom", "SM_2026_TailMountCollar"),
        )
        # Ensure CarbonTailBoom stays strictly enclosed inside UnderWingHangBlock bottom face (no underside poke-through!)
        if "SM_2026_UnderWingHangBlock" in wmeshes and "SM_2026_CarbonTailBoom" in wmeshes:
            hb_pts = wmeshes["SM_2026_UnderWingHangBlock"][0]
            tb_pts = wmeshes["SM_2026_CarbonTailBoom"][0]
            hb_z_min, hb_z_max = min(p[2] for p in hb_pts), max(p[2] for p in hb_pts)
            hb_y_min = min(p[1] for p in hb_pts)
            tb_in_hb = [p for p in tb_pts if hb_z_min + 0.005 <= p[2] <= hb_z_max - 0.005]
            if tb_in_hb:
                tb_min_y = min(p[1] for p in tb_in_hb)
                if tb_min_y < hb_y_min + 0.004:
                    errs.append(
                        f"{fname}: CarbonTailBoom pokes through UnderWingHangBlock bottom "
                        f"(boom_y={tb_min_y:.4f} vs hangblock_bottom_y={hb_y_min:.4f})"
                    )
    return errs


def _tri_plane(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
) -> Tuple[float, float, float, float] | None:
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln < 2e-7:
        return None
    nx, ny, nz = nx / ln, ny / ln, nz / ln
    d = -(nx * p0[0] + ny * p0[1] + nz * p0[2])
    return (nx, ny, nz, d)


def _coplanar_tris_overlap_2d(
    t1: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    t2: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    n: Tuple[float, float, float],
) -> bool:
    """2D Separating Axis Theorem test for strictly positive overlap between coplanar triangles."""
    an = (abs(n[0]), abs(n[1]), abs(n[2]))
    drop = an.index(max(an))
    axes = [i for i in range(3) if i != drop]
    a = [(p[axes[0]], p[axes[1]]) for p in t1]
    b = [(p[axes[0]], p[axes[1]]) for p in t2]
    if max(p[0] for p in a) <= min(p[0] for p in b) + 1e-5:
        return False
    if max(p[0] for p in b) <= min(p[0] for p in a) + 1e-5:
        return False
    if max(p[1] for p in a) <= min(p[1] for p in b) + 1e-5:
        return False
    if max(p[1] for p in b) <= min(p[1] for p in a) + 1e-5:
        return False
    for poly in (a, b):
        for i in range(3):
            p0, p1 = poly[i], poly[(i + 1) % 3]
            ex, ey = p1[0] - p0[0], p1[1] - p0[1]
            ln = math.hypot(ex, ey)
            if ln < 1e-9:
                continue
            nx, ny = -ey / ln, ex / ln
            p1s = [p[0] * nx + p[1] * ny for p in a]
            p2s = [p[0] * nx + p[1] * ny for p in b]
            if max(p1s) <= min(p2s) + 1e-5 or max(p2s) <= min(p1s) + 1e-5:
                return False
    return True


def verify_coplanar_beam_zfighting(path: Path) -> List[str]:
    """Detect coplanar same-normal overlapping faces (<0.2 mm) on structural beams/blocks (Cycles Z-fighting lock)."""
    wmeshes = _extract_world_meshes(path)
    fname = path.name
    if fname == "ornithopter-1487.glb":
        prefixes = (
            "SM_Orn_Rail_", "SM_Orn_Crossbeam_", "SM_Orn_ProwStrut_", "SM_Orn_NoseBowCollar",
            "SM_Orn_PilotBed_", "SM_Orn_GantryMast_", "SM_Orn_GantryBrace_",
            "SM_Orn_GantryNoseBrace_", "SM_Orn_GantryNodeCollar_", "SM_Orn_GantryNodeGusset_",
            "SM_Orn_ShoulderBeam", "SM_Orn_PulleyArchBeam",
            "SM_Orn_PulleyPost_", "SM_Orn_PulleyPostCap_", "SM_Orn_PulleyBracket_",
        )
    elif fname.startswith("grande-uccello-1505"):
        prefixes = (
            "SM_1505_CentralKeel", "SM_1505_NoseYokeCollar", "SM_1505_NoseProwFerrule",
            "SM_1505_AFrameApexCollar", "SM_1505_KingpostBaseCollar", "SM_1505_HarnessKeelCollar",
            "SM_1505_AftBraceKeelCollar", "SM_1505_NoseProw", "SM_1505_PulleyCrossbeam",
            "SM_1505_PulleyLegBracket_", "SM_1505_AFrameLeg_", "SM_1505_AFrameAftBrace_",
        )
    elif fname == "uccello-modern-2026.glb":
        prefixes = (
            "SM_2026_TailPylon", "SM_2026_TailMountCollar",
            "SM_2026_UnderWingHangBlock", "SM_2026_NoseKingpostHub",
        )
    else:
        return []

    target_names = [k for k in sorted(wmeshes) if any(k.startswith(p) for p in prefixes)]
    mesh_data = {}
    for name in target_names:
        pts, tris = wmeshes[name]
        if not pts:
            continue
        mn = [min(p[i] for p in pts) for i in range(3)]
        mx = [max(p[i] for p in pts) for i in range(3)]
        tinfo = []
        for i0, i1, i2 in tris:
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            pl = _tri_plane(p0, p1, p2)
            if pl is not None:
                tinfo.append(((p0, p1, p2), pl))
        mesh_data[name] = (mn, mx, tinfo)

    errs: List[str] = []
    names = sorted(mesh_data)
    for i in range(len(names)):
        na = names[i]
        mna, mxa, tia = mesh_data[na]
        for j in range(i + 1, len(names)):
            nb = names[j]
            mnb, mxb, tib = mesh_data[nb]
            if any(mxa[k] < mnb[k] - 2e-4 or mxb[k] < mna[k] - 2e-4 for k in range(3)):
                continue
            overlap_tris = 0
            for ta, pla in tia:
                for tb, plb in tib:
                    dot = pla[0] * plb[0] + pla[1] * plb[1] + pla[2] * plb[2]
                    if dot < 0.9995:
                        continue
                    if abs(pla[3] - plb[3]) < 2e-4 and _coplanar_tris_overlap_2d(ta, tb, pla[:3]):
                        overlap_tris += 1
            if overlap_tris > 0:
                errs.append(
                    f"{fname}: coplanar Z-fighting detected between {na} x {nb} ({overlap_tris} overlapping tri pairs, dist < 0.2 mm)"
                )
    return errs


def verify_mesh_topology_and_winding(path: Path, sculta_prefixes: Tuple[str, ...]) -> List[str]:
    """Verify watertight outward winding, half-edge consistency, normal agreement & Sculta box UVs on every mesh."""
    gltf, bin_data, _ = load_glb(path)
    meshes = gltf.get("meshes", [])
    errs: List[str] = []

    for _, mesh_idx, wm in iter_scene_mesh_instances(gltf):
        m = meshes[mesh_idx]
        mname = m.get("name", f"mesh_{mesh_idx}")
        is_sculta = any(mname.startswith(pref) for pref in sculta_prefixes)
        nm3 = _normal_mat3_from_mat4(wm)

        edge_counts = {}
        flux = [0.0, 0.0, 0.0]
        area_abs = [0.0, 0.0, 0.0]
        signed_vol = 0.0
        winding_mismatch = 0
        degenerate_uv_tris = 0
        valid_tris = 0

        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            pts = [_transform_point(wm, p) for p in read_accessor_vec3(gltf, bin_data, attrs["POSITION"])]
            nrms = (
                [_transform_normal(nm3, n) for n in read_accessor_vec3(gltf, bin_data, attrs["NORMAL"])]
                if "NORMAL" in attrs
                else None
            )
            uvs = read_accessor_vec2(gltf, bin_data, attrs["TEXCOORD_0"]) if (is_sculta and "TEXCOORD_0" in attrs) else None
            idxs = read_accessor_indices(gltf, bin_data, prim["indices"]) if "indices" in prim else list(range(len(pts)))

            for k in range(0, len(idxs), 3):
                i0, i1, i2 = idxs[k], idxs[k + 1], idxs[k + 2]
                p0, p1, p2 = pts[i0], pts[i1], pts[i2]
                ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                cx = uy * vz - uz * vy
                cy = uz * vx - ux * vz
                cz = ux * vy - uy * vx
                cn = math.sqrt(cx * cx + cy * cy + cz * cz)
                if cn < 1e-12:
                    continue
                valid_tris += 1
                flux[0] += 0.5 * cx
                flux[1] += 0.5 * cy
                flux[2] += 0.5 * cz
                area_abs[0] += 0.5 * abs(cx)
                area_abs[1] += 0.5 * abs(cy)
                area_abs[2] += 0.5 * abs(cz)
                signed_vol += (p0[0] * cx + p0[1] * cy + p0[2] * cz) / 6.0

                if nrms is not None:
                    n0, n1, n2 = nrms[i0], nrms[i1], nrms[i2]
                    nx, ny, nz = n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]
                    if cx * nx + cy * ny + cz * nz < 0.0:
                        winding_mismatch += 1

                if uvs is not None:
                    uv0, uv1, uv2 = uvs[i0], uvs[i1], uvs[i2]
                    uv_area = 0.5 * abs((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]))
                    if uv_area < 1e-10:
                        degenerate_uv_tris += 1

                q0 = (round(p0[0] * 1e5), round(p0[1] * 1e5), round(p0[2] * 1e5))
                q1 = (round(p1[0] * 1e5), round(p1[1] * 1e5), round(p1[2] * 1e5))
                q2 = (round(p2[0] * 1e5), round(p2[1] * 1e5), round(p2[2] * 1e5))
                for a, b in ((q0, q1), (q1, q2), (q2, q0)):
                    if a != b:
                        edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1

        if valid_tris == 0:
            errs.append(f"{path.name}: {mname} has 0 valid triangles")
            continue

        same_dir_edges = sum(cnt - 1 for cnt in edge_counts.values() if cnt > 1)
        boundary_edges = sum(1 for (a, b) in edge_counts if (b, a) not in edge_counts)
        max_imb = max((abs(flux[ax]) / area_abs[ax] for ax in range(3) if area_abs[ax] > 1e-12), default=0.0)

        if mname == "SM_Guard_Pilot":
            # Mixamo Castle Guard has intentional open garment hem edges (tunic/gauntlets/collar = 263),
            # but must STILL obey zero reversed half-edges and zero triangle/normal winding mismatches!
            if valid_tris < 4000:
                errs.append(f"{path.name}: {mname} unexpectedly low triangle count ({valid_tris})")
            if same_dir_edges > 0:
                errs.append(f"{path.name}: {mname} has {same_dir_edges} reversed/same-direction welded half-edges")
            if boundary_edges > 300:
                errs.append(f"{path.name}: {mname} excessive boundary edges ({boundary_edges} > 300)")
            if winding_mismatch > 0:
                errs.append(f"{path.name}: {mname} has {winding_mismatch}/{valid_tris} triangle/vertex-normal winding mismatches")
            continue

        if max_imb > 0.02:
            errs.append(f"{path.name}: {mname} closed-mesh flux imbalance max_imb={max_imb:.4f} > 0.02")
        if signed_vol <= 0.0:
            errs.append(f"{path.name}: {mname} inverted closed shell (signed_vol={signed_vol:.4e} <= 0)")
        if same_dir_edges > 0:
            errs.append(f"{path.name}: {mname} has {same_dir_edges} reversed/same-direction welded half-edges")
        if boundary_edges > 0:
            errs.append(f"{path.name}: {mname} has {boundary_edges} unmatched boundary half-edges")
        if winding_mismatch > 0:
            errs.append(f"{path.name}: {mname} has {winding_mismatch}/{valid_tris} triangle/vertex-normal winding mismatches")
        if is_sculta and degenerate_uv_tris > 0:
            errs.append(f"{path.name}: {mname} has {degenerate_uv_tris}/{valid_tris} zero-area UV triangles")

    return errs


def verify_canonical_5_subnodes(path: Path, expect_tail_meshes: bool) -> List[str]:
    """Verify Faz 3B.1 canonical 5-subnode glTF root hierarchy (sol_kanat, sag_kanat, govde, kuyruk, manken)."""
    gltf, _, _ = load_glb(path)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = gltf.get("scene", 0)
    root_indices = scenes[scene_idx].get("nodes", []) if scenes else []
    root_map = {nodes[idx].get("name", ""): nodes[idx] for idx in root_indices}

    errs: List[str] = []
    for req in CANONICAL_SUBNODES:
        if req not in root_map:
            errs.append(f"{path.name}: missing canonical root node '{req}'")

    def _collect_mesh_names(n_obj: dict) -> List[str]:
        out: List[str] = []
        if "mesh" in n_obj:
            out.append(meshes[n_obj["mesh"]].get("name", ""))
        for ch_idx in n_obj.get("children", []):
            out.extend(_collect_mesh_names(nodes[ch_idx]))
        return out

    if not errs:
        sol = _collect_mesh_names(root_map["sol_kanat"])
        sag = _collect_mesh_names(root_map["sag_kanat"])
        gov = _collect_mesh_names(root_map["govde"])
        kuy = _collect_mesh_names(root_map["kuyruk"])
        man = _collect_mesh_names(root_map["manken"])

        if len(sol) == 0 or len(sag) == 0:
            errs.append(f"{path.name}: empty wing subnode sol_kanat={len(sol)} sag_kanat={len(sag)}")
        if len(sol) != len(sag):
            errs.append(f"{path.name}: asymmetric wing subnode counts sol_kanat={len(sol)} vs sag_kanat={len(sag)}")
        if len(gov) == 0:
            errs.append(f"{path.name}: empty 'govde' subnode")
        if "SM_Guard_Pilot" not in man:
            errs.append(f"{path.name}: 'manken' subnode missing SM_Guard_Pilot (found {man})")
        if expect_tail_meshes and len(kuy) == 0:
            errs.append(f"{path.name}: expected tail meshes in 'kuyruk' subnode but got 0")
        if not expect_tail_meshes and len(kuy) != 0:
            errs.append(f"{path.name}: tailless aircraft should have 0 meshes in 'kuyruk' (found {kuy})")
    return errs


def verify_guard_zero_overlap_and_contacts(path: Path) -> List[str]:
    """Enforce exact 0-collision between EVERY mesh in `manken` (Guard + Wineskin) and ALL aircraft meshes + contacts."""
    gltf, _, _ = load_glb(path)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = gltf.get("scene", 0)
    root_indices = scenes[scene_idx].get("nodes", []) if scenes else []
    root_map = {nodes[idx].get("name", ""): nodes[idx] for idx in root_indices}

    def _collect_mesh_names(n_obj: dict) -> List[str]:
        out: List[str] = []
        if "mesh" in n_obj:
            out.append(meshes[n_obj["mesh"]].get("name", ""))
        for ch_idx in n_obj.get("children", []):
            out.extend(_collect_mesh_names(nodes[ch_idx]))
        return out

    manken_meshes = set(_collect_mesh_names(root_map["manken"])) if "manken" in root_map else {"SM_Guard_Pilot"}

    wmeshes = _extract_world_meshes(path)
    fname = path.name
    errs: List[str] = []
    if "SM_Guard_Pilot" not in wmeshes:
        return [f"{fname}: missing SM_Guard_Pilot mesh"]

    g_pts, g_tris = wmeshes["SM_Guard_Pilot"]
    # 1. SM_Guard_Pilot must have 0 collisions with EVERY other mesh (aircraft + wineskin)
    for name, (o_pts, o_tris) in sorted(wmeshes.items()):
        if name == "SM_Guard_Pilot":
            continue
        hits = _count_mesh_edge_hits(g_pts, g_tris, o_pts, o_tris)
        if hits == 0:
            hits = _count_mesh_edge_hits(o_pts, o_tris, g_pts, g_tris)
        if hits > 0:
            errs.append(f"{fname}: SM_Guard_Pilot unintended collision with {name} ({hits} intersecting edges)")

    # 2. EVERY OTHER `manken` accessory mesh (e.g. 1505 Waist Wineskin, Belt, Nozzle) must have 0 collisions with ALL aircraft meshes!
    for m_name in sorted(manken_meshes):
        if m_name == "SM_Guard_Pilot" or m_name not in wmeshes:
            continue
        m_pts, m_tris = wmeshes[m_name]
        for o_name, (o_pts, o_tris) in sorted(wmeshes.items()):
            if o_name in manken_meshes:
                continue
            hits = _count_mesh_edge_hits(m_pts, m_tris, o_pts, o_tris)
            if hits == 0:
                hits = _count_mesh_edge_hits(o_pts, o_tris, m_pts, m_tris)
            if hits > 0:
                errs.append(f"{fname}: manken mesh {m_name} unintended collision with {o_name} ({hits} intersecting edges)")

    def require_close(target: str, max_mm: float) -> None:
        if target not in wmeshes:
            errs.append(f"{fname}: missing expected Guard contact target '{target}'")
            return
        d_mm = _min_surface_dist_3d(g_pts, g_tris, wmeshes[target][0], wmeshes[target][1]) * 1000.0
        if d_mm > max_mm:
            errs.append(f"{fname}: SM_Guard_Pilot <-> {target} gap {d_mm:.2f} mm > {max_mm:.1f} mm")

    def require_bar_wrap_360(bar_name: str, side: str, x_band: Tuple[float, float] | None = None) -> Tuple[int, float]:
        """Enforce genuine 360-deg cylindrical bar grip wrap (>=300 deg coverage, <=60 deg gap, centered!)."""
        if bar_name not in wmeshes:
            errs.append(f"{fname}: missing grip wrap bar '{bar_name}'")
            return 0, 999.0
        b_pts = wmeshes[bar_name][0]
        if x_band is not None:
            lo_x, hi_x = x_band
            bv = [p for p in b_pts if lo_x <= p[0] <= hi_x]
        else:
            bv = b_pts
        if len(bv) < 6:
            errs.append(f"{fname}: too few bar vertices for {bar_name} ({side})")
            return 0, 999.0
        # Compute bar centerline & dominant axis via covariance power iteration (pure Python, zero deps)
        cx = sum(p[0] for p in bv) / len(bv)
        cy = sum(p[1] for p in bv) / len(bv)
        cz = sum(p[2] for p in bv) / len(bv)
        # Power iteration on 3x3 scatter matrix
        sxx = syy = szz = sxy = sxz = syz = 0.0
        for p in bv:
            dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
            sxx += dx * dx; syy += dy * dy; szz += dz * dz
            sxy += dx * dy; sxz += dx * dz; syz += dy * dz
        vx, vy, vz = 0.31, 0.71, 0.63
        for _ in range(25):
            nx = sxx * vx + sxy * vy + sxz * vz
            ny = sxy * vx + syy * vy + syz * vz
            nz = sxz * vx + syz * vy + szz * vz
            ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            vx, vy, vz = nx / ln, ny / ln, nz / ln
        # Orthonormal frame (u, w) perpendicular to bar axis v
        rx, ry, rz = (0.0, 1.0, 0.0) if abs(vy) < 0.9 else (1.0, 0.0, 0.0)
        dot_rv = rx * vx + ry * vy + rz * vz
        ux, uy, uz = rx - dot_rv * vx, ry - dot_rv * vy, rz - dot_rv * vz
        ul = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        wx, wy, wz = vy * uz - vz * uy, vz * ux - vx * uz, vx * uy - vy * ux

        b_ax = [(p[0] - cx) * vx + (p[1] - cy) * vy + (p[2] - cz) * vz for p in bv]
        ax_min, ax_max = min(b_ax) - 0.015, max(b_ax) + 0.015
        b_rad = max(
            math.sqrt(((p[0] - cx) - a * vx) ** 2 + ((p[1] - cy) - a * vy) ** 2 + ((p[2] - cz) - a * vz) ** 2)
            for p, a in zip(bv, b_ax)
        )
        bins = [0] * 24
        px_sum = py_sum = 0.0
        n_near = 0
        for p in g_pts:
            if x_band is not None and not (x_band[0] - 0.04 <= p[0] <= x_band[1] + 0.04):
                continue
            dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
            a = dx * vx + dy * vy + dz * vz
            if a < ax_min or a > ax_max:
                continue
            px = dx - a * vx; py = dy - a * vy; pz = dz - a * vz
            r = math.sqrt(px * px + py * py + pz * pz)
            if r < b_rad + 0.040:
                pu = px * ux + py * uy + pz * uz
                pw = px * wx + py * wy + pz * wz
                ang = math.degrees(math.atan2(pw, pu))
                bi = int(((ang + 180.0) % 360.0) / 15.0) % 24
                bins[bi] += 1
                px_sum += pu; py_sum += pw
                n_near += 1
        cov_deg = sum(1 for c in bins if c > 0) * 15
        doubled = [c == 0 for c in bins] * 2
        max_gap = cur = 0
        for emp in doubled:
            cur = cur + 1 if emp else 0
            if cur > max_gap:
                max_gap = cur
        max_gap_deg = min(360, max_gap * 15)
        c_off_mm = (math.hypot(px_sum / n_near, py_sum / n_near) * 1000.0) if n_near else 999.0
        max_c_off_mm = b_rad * 1000.0 + 12.0
        if cov_deg < 300:
            errs.append(f"{fname}: {side} hand wrap around {bar_name} = {cov_deg}/360 deg < 300 deg (not genuinely gripping bar!)")
        if max_gap_deg > 60:
            errs.append(f"{fname}: {side} hand wrap around {bar_name} open_gap = {max_gap_deg} deg > 60 deg")
        if c_off_mm > max_c_off_mm:
            errs.append(f"{fname}: {side} hand centroid offset from {bar_name} = {c_off_mm:.1f} mm > {max_c_off_mm:.1f} mm")
        return cov_deg, c_off_mm

    if fname == "ornithopter-1487.glb":
        for t, m in (
            ("SM_Orn_HandLeverCopperGrip_L", 15.0),
            ("SM_Orn_HandLeverCopperGrip_R", 15.0),
            ("SM_Orn_FootStirrup_L", 15.0),
            ("SM_Orn_FootStirrup_R", 15.0),
            ("SM_Orn_PilotBed_LeatherPad", 10.0),
        ):
            require_close(t, m)
        wL, cL = require_bar_wrap_360("SM_Orn_HandLeverCopperGrip_L", "L")
        wR, cR = require_bar_wrap_360("SM_Orn_HandLeverCopperGrip_R", "R")
        if abs(wL - wR) > 30 or abs(cL - cR) > 4.0:
            errs.append(f"{fname}: L/R grip asymmetry wrap={wL}/{wR} deg centroid={cL:.1f}/{cR:.1f} mm")
    elif fname.startswith("grande-uccello-1505"):
        for t, m in (
            ("SM_1505_ControlLever_L", 15.0),
            ("SM_1505_ControlLever_R", 15.0),
            ("SM_1505_FootStirrupBar_L", 15.0),
            ("SM_1505_FootStirrupBar_R", 15.0),
            ("SM_1505_GuardWaistWineskin", 45.0),
        ):
            require_close(t, m)
        wL, cL = require_bar_wrap_360("SM_1505_ControlLever_L", "L")
        wR, cR = require_bar_wrap_360("SM_1505_ControlLever_R", "R")
        if abs(wL - wR) > 30 or abs(cL - cR) > 4.0:
            errs.append(f"{fname}: L/R grip asymmetry wrap={wL}/{wR} deg centroid={cL:.1f}/{cR:.1f} mm")
    elif fname == "uccello-modern-2026.glb":
        for t, m in (
            ("SM_2026_CarbonSpeedbar", 15.0),
            ("SM_2026_FootStirrupBar", 15.0),
            ("SM_2026_GoldChestStrap", 15.0),
        ):
            require_close(t, m)
        wL, cL = require_bar_wrap_360("SM_2026_CarbonSpeedbar", "L", x_band=(-0.40, -0.16))
        wR, cR = require_bar_wrap_360("SM_2026_CarbonSpeedbar", "R", x_band=(0.16, 0.40))
        if abs(wL - wR) > 30 or abs(cL - cR) > 4.0:
            errs.append(f"{fname}: L/R grip asymmetry wrap={wL}/{wR} deg centroid={cL:.1f}/{cR:.1f} mm")
    return errs


def _pt_tri_dist2(
    p: Tuple[float, float, float],
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    c: Tuple[float, float, float],
) -> float:
    """Exact squared Euclidean distance from point p to triangle abc (Ericson RTCD)."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = p[0] - b[0], p[1] - b[1], p[2] - b[2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        qx, qy, qz = a[0] + v * abx - p[0], a[1] + v * aby - p[1], a[2] + v * abz - p[2]
        return qx * qx + qy * qy + qz * qz
    cpx, cpy, cpz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        qx, qy, qz = a[0] + w * acx - p[0], a[1] + w * acy - p[1], a[2] + w * acz - p[2]
        return qx * qx + qy * qy + qz * qz
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        qx = b[0] + w * (c[0] - b[0]) - p[0]
        qy = b[1] + w * (c[1] - b[1]) - p[1]
        qz = b[2] + w * (c[2] - b[2]) - p[2]
        return qx * qx + qy * qy + qz * qz
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    qx = a[0] + abx * v + acx * w - p[0]
    qy = a[1] + aby * v + acy * w - p[1]
    qz = a[2] + abz * v + acz * w - p[2]
    return qx * qx + qy * qy + qz * qz


def _min_surface_dist_3d(
    pts_a: List[Tuple[float, float, float]],
    tris_a: List[Tuple[int, int, int]],
    pts_b: List[Tuple[float, float, float]],
    tris_b: List[Tuple[int, int, int]],
) -> float:
    """Exact symmetric vertex-to-triangle minimum 3D surface distance between two meshes."""
    if not pts_a or not pts_b:
        return 1e9
    mna = [min(p[i] for p in pts_a) for i in range(3)]
    mxa = [max(p[i] for p in pts_a) for i in range(3)]
    mnb = [min(p[i] for p in pts_b) for i in range(3)]
    mxb = [max(p[i] for p in pts_b) for i in range(3)]

    def _one_way(
        src_pts: List[Tuple[float, float, float]],
        dst_pts: List[Tuple[float, float, float]],
        dst_tris: List[Tuple[int, int, int]],
        dst_mn: List[float],
        dst_mx: List[float],
        best2: float,
    ) -> float:
        tri_boxes = []
        for i0, i1, i2 in dst_tris:
            p0, p1, p2 = dst_pts[i0], dst_pts[i1], dst_pts[i2]
            tri_boxes.append((
                p0, p1, p2,
                min(p0[0], p1[0], p2[0]), max(p0[0], p1[0], p2[0]),
                min(p0[1], p1[1], p2[1]), max(p0[1], p1[1], p2[1]),
                min(p0[2], p1[2], p2[2]), max(p0[2], p1[2], p2[2]),
            ))
        for p in src_pts:
            px, py, pz = p
            dx = dst_mn[0] - px if px < dst_mn[0] else (px - dst_mx[0] if px > dst_mx[0] else 0.0)
            dy = dst_mn[1] - py if py < dst_mn[1] else (py - dst_mx[1] if py > dst_mx[1] else 0.0)
            dz = dst_mn[2] - pz if pz < dst_mn[2] else (pz - dst_mx[2] if pz > dst_mx[2] else 0.0)
            if dx * dx + dy * dy + dz * dz >= best2:
                continue
            for p0, p1, p2, x0, x1, y0, y1, z0, z1 in tri_boxes:
                tx = x0 - px if px < x0 else (px - x1 if px > x1 else 0.0)
                ty = y0 - py if py < y0 else (py - y1 if py > y1 else 0.0)
                tz = z0 - pz if pz < z0 else (pz - z1 if pz > z1 else 0.0)
                if tx * tx + ty * ty + tz * tz >= best2:
                    continue
                d2 = _pt_tri_dist2(p, p0, p1, p2)
                if d2 < best2:
                    best2 = d2
        return best2

    best2 = _one_way(pts_a, pts_b, tris_b, mnb, mxb, 1e18)
    best2 = _one_way(pts_b, pts_a, tris_a, mna, mxa, best2)
    return math.sqrt(best2)


def _point_in_closed_mesh(
    pt: Tuple[float, float, float],
    pts: List[Tuple[float, float, float]],
    tris: List[Tuple[int, int, int]],
) -> bool:
    """Robust 3-ray majority-vote parity test for strict interior membership in a closed watertight mesh."""
    rays = (
        (0.3713906763541037, 0.7427813527082074, 0.5570860145311556),
        (-0.8017837257372732, 0.2672612419124244, 0.5345224838248488),
        (0.24253562503633297, -0.9701425001453319, 0.0),
    )
    inside_votes = 0
    ox, oy, oz = pt
    for dx, dy, dz in rays:
        hits = 0
        for i0, i1, i2 in tris:
            v0, v1, v2 = pts[i0], pts[i1], pts[i2]
            e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
            e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
            px = dy * e2z - dz * e2y
            py = dz * e2x - dx * e2z
            pz = dx * e2y - dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-12:
                continue
            inv = 1.0 / det
            tx, ty, tz = ox - v0[0], oy - v0[1], oz - v0[2]
            u = (tx * px + ty * py + tz * pz) * inv
            if u < 0.0 or u > 1.0:
                continue
            qx = ty * e1z - tz * e1y
            qy = tz * e1x - tx * e1z
            qz = tx * e1y - ty * e1x
            v = (dx * qx + dy * qy + dz * qz) * inv
            if v < 0.0 or u + v > 1.0:
                continue
            t = (e2x * qx + e2y * qy + e2z * qz) * inv
            if t > 1e-7:
                hits += 1
        if hits % 2 == 1:
            inside_votes += 1
    return inside_votes >= 2


def verify_structural_contacts(path: Path) -> List[str]:
    """Enforce zero floating/disconnected parts across all 5 GLBs ([NOTE 8] & [NOTE 9] lock)."""
    wmeshes = _extract_world_meshes(path)
    fname = path.name
    errs: List[str] = []

    def require_contact(a: str, b: str) -> None:
        if a not in wmeshes or b not in wmeshes:
            errs.append(f"{fname}: missing expected contact mesh ({a} or {b})")
            return
        hits = _count_mesh_edge_hits(wmeshes[a][0], wmeshes[a][1], wmeshes[b][0], wmeshes[b][1])
        if hits == 0:
            hits = _count_mesh_edge_hits(wmeshes[b][0], wmeshes[b][1], wmeshes[a][0], wmeshes[a][1])
        if hits == 0:
            errs.append(f"{fname}: disconnected/floating joint {a} <-> {b} (0 intersecting edges)")

    if fname.startswith("grande-uccello-1505"):
        collar_pts = wmeshes["SM_1505_HarnessKeelCollar"][0]
        collar_min_y = min(p[1] for p in collar_pts)
        collar_max_x = max(abs(p[0]) for p in collar_pts)
        sling_pts, sling_tris = wmeshes["SM_1505_PilotHarnessSling"]
        for tag in ("L", "R"):
            strap_name = f"SM_1505_HarnessHangStrap_{tag}"
            stirrup_name = f"SM_1505_FootStirrup_{tag}"
            require_contact(strap_name, "SM_1505_CentralKeel")
            require_contact(strap_name, "SM_1505_HarnessKeelCollar")
            require_contact(strap_name, "SM_1505_PilotHarnessSling")
            require_contact(stirrup_name, "SM_1505_PilotHarnessSling")
            # Ensure HarnessHangStrap exits cleanly through the BOTTOM of HarnessKeelCollar (never slices side walls!)
            strap_pts, strap_tris = wmeshes[strap_name]
            in_collar_xs = [abs(p[0]) for p in strap_pts if p[1] >= collar_min_y]
            for i0, i1, i2 in strap_tris:
                for a_i, b_i in ((i0, i1), (i1, i2), (i2, i0)):
                    pa, pb = strap_pts[a_i], strap_pts[b_i]
                    if (pa[1] - collar_min_y) * (pb[1] - collar_min_y) <= 0.0 and abs(pb[1] - pa[1]) > 1e-9:
                        t_c = (collar_min_y - pa[1]) / (pb[1] - pa[1])
                        if 0.0 <= t_c <= 1.0:
                            in_collar_xs.append(abs(pa[0] + t_c * (pb[0] - pa[0])))
            if not in_collar_xs:
                errs.append(f"{fname}: {strap_name} has no geometry inside HarnessKeelCollar height")
            else:
                max_strap_x = max(in_collar_xs)
                if max_strap_x > collar_max_x - 0.002:
                    errs.append(
                        f"{fname}: {strap_name} clips HarnessKeelCollar side wall "
                        f"(|x|={max_strap_x:.4f} > collar_half_w-2mm={collar_max_x - 0.002:.4f})"
                    )
            # Ensure HarnessHangStrap lower end-cap terminates INSIDE PilotHarnessSling (zero dangling tail!)
            strap_min_y = min(p[1] for p in strap_pts)
            bot_ring = [p for p in strap_pts if p[1] <= strap_min_y + 0.005]
            bot_c = tuple(sum(p[i] for p in bot_ring) / len(bot_ring) for i in range(3))
            if not _point_in_closed_mesh(bot_c, sling_pts, sling_tris):
                errs.append(f"{fname}: {strap_name} bottom end {tuple(round(v, 4) for v in bot_c)} dangles outside PilotHarnessSling")
            for idx in range(7):
                spar = f"SM_1505_MainSparInboard_{tag}" if idx < 3 else f"SM_1505_MainSparOutboard_{tag}"
                require_contact(f"SM_1505_BambooRib_{tag}_{idx:02d}", spar)
                require_contact(f"SM_1505_RibLash_{tag}_{idx:02d}", spar)
    elif fname == "ornithopter-1487.glb":
        require_contact("SM_Orn_PilotBed_Wood", "SM_Orn_Crossbeam_02")
        require_contact("SM_Orn_PilotBed_Wood", "SM_Orn_Crossbeam_03")
        for tag in ("L", "R"):
            for idx in range(6):
                spar = f"SM_Orn_MainSparInboard_{tag}" if idx < 3 else f"SM_Orn_MainSparOutboard_{tag}"
                require_contact(f"SM_Orn_Rib_{tag}_{idx:02d}", spar)
                require_contact(f"SM_Orn_RibLash_{tag}_{idx:02d}", spar)

    # Full connected-component connectivity check across ALL meshes in the GLB
    names = sorted(wmeshes)
    bboxes = {}
    for k in names:
        pts = wmeshes[k][0]
        bboxes[k] = ([min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)])

    adj = {k: set() for k in names}
    for i in range(len(names)):
        na = names[i]
        mna, mxa = bboxes[na]
        for j in range(i + 1, len(names)):
            nb = names[j]
            mnb, mxb = bboxes[nb]
            if any(mxa[c] < mnb[c] - 1e-4 or mxb[c] < mna[c] - 1e-4 for c in range(3)):
                continue
            hits = _count_mesh_edge_hits(wmeshes[na][0], wmeshes[na][1], wmeshes[nb][0], wmeshes[nb][1])
            if hits == 0:
                hits = _count_mesh_edge_hits(wmeshes[nb][0], wmeshes[nb][1], wmeshes[na][0], wmeshes[na][1])
            if hits > 0:
                adj[na].add(nb)
                adj[nb].add(na)

    # Intentional zero-collision mechanical clearance couplings (strictly verified by exact 3D surface distance
    # or exact 3D ray-cast containment inside watertight wing shell — NEVER coarse AABB checks!)
    def link_clearance(a: str, b: str, max_gap_m: float) -> None:
        if a in wmeshes and b in wmeshes:
            sdist = _min_surface_dist_3d(wmeshes[a][0], wmeshes[a][1], wmeshes[b][0], wmeshes[b][1])
            if sdist <= max_gap_m:
                adj[a].add(b)
                adj[b].add(a)
            else:
                errs.append(
                    f"{fname}: clearance link {a} <-> {b} exact 3D surface dist "
                    f"{sdist*1000:.2f} mm > {max_gap_m*1000:.2f} mm"
                )

    if fname == "ornithopter-1487.glb":
        for a, b, max_gap_m in [
            ("SM_Orn_PulleyLower_L", "SM_Orn_PulleyPinLower_L", 0.0020),
            ("SM_Orn_PulleyLower_R", "SM_Orn_PulleyPinLower_R", 0.0020),
            ("SM_Orn_ShoulderHinge_L", "SM_Orn_ShoulderTenon_L", 0.0020),
            ("SM_Orn_ShoulderHinge_L", "SM_Orn_MainSparInboard_L", 0.0030),
            ("SM_Orn_ShoulderHinge_R", "SM_Orn_ShoulderTenon_R", 0.0020),
            ("SM_Orn_ShoulderHinge_R", "SM_Orn_MainSparInboard_R", 0.0030),
            ("SM_Guard_Pilot", "SM_Orn_PilotBed_LeatherPad", 0.0100),
        ]:
            link_clearance(a, b, max_gap_m)
    elif fname.startswith("grande-uccello-1505"):
        for a, b, max_gap_m in [
            ("SM_1505_LinenCenter_L", "SM_1505_LinenCenter_R", 0.0025),
            ("SM_Guard_Pilot", "SM_1505_FootStirrupBar_L", 0.0150),
            ("SM_Guard_Pilot", "SM_1505_GuardWaistWineskin", 0.0450),
        ]:
            link_clearance(a, b, max_gap_m)
    elif fname == "uccello-modern-2026.glb":
        link_clearance("SM_2026_MainWing_NACA4412_L", "SM_2026_MainWing_NACA4412_R", 0.0025)
        link_clearance("SM_Guard_Pilot", "SM_2026_CarbonSpeedbar", 0.0150)
        # Internal carbon spars must sit strictly INSIDE their watertight L/R NACA 4412 wing half with ZERO poke-through!
        for tag in ("L", "R"):
            wing_name = f"SM_2026_MainWing_NACA4412_{tag}"
            sp = f"SM_2026_CarbonMainSpar_{tag}"
            if wing_name in wmeshes and sp in wmeshes:
                w_pts, w_tris = wmeshes[wing_name]
                s_pts, s_tris = wmeshes[sp]
                poke_hits = _count_mesh_edge_hits(s_pts, s_tris, w_pts, w_tris)
                if poke_hits > 0:
                    errs.append(f"{fname}: {sp} pierces {wing_name} skin ({poke_hits} intersecting edges)")
                xs = sorted(p[0] for p in s_pts)
                x_lo, x_hi = xs[0], xs[-1]
                all_inside = True
                for frac in (0.10, 0.30, 0.50, 0.70, 0.90):
                    tx = x_lo + (x_hi - x_lo) * frac
                    band = [p for p in s_pts if abs(p[0] - tx) <= 0.18]
                    if not band:
                        band = [min(s_pts, key=lambda p: abs(p[0] - tx))]
                    c = tuple(sum(p[i] for p in band) / len(band) for i in range(3))
                    if not _point_in_closed_mesh(c, w_pts, w_tris):
                        errs.append(f"{fname}: {sp} sample point {tuple(round(v, 4) for v in c)} is OUTSIDE {wing_name}")
                        all_inside = False
                        break
                if all_inside and poke_hits == 0:
                    adj[sp].add(wing_name)
                    adj[wing_name].add(sp)

    seen = set()
    comps = []
    for k in names:
        if k in seen:
            continue
        comp = []
        stack = [k]
        seen.add(k)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(comp))
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        detached = comps[1:]
        errs.append(f"{fname}: {len(detached)} detached/floating component(s) found: {detached}")

    return errs


def verify_modern_2026_aero_geometry(path: Path) -> List[str]:
    """Verify exact tail incidence i_t = -8.39 deg, tail span ~3.36 m, H-tail clearance & boom under-TE exit."""
    gltf, bin_data, _ = load_glb(path)
    meshes = gltf.get("meshes", [])
    errs: List[str] = []

    def get_world_verts(name: str) -> List[Tuple[float, float, float]]:
        out: List[Tuple[float, float, float]] = []
        for _, m_idx, wm in iter_scene_mesh_instances(gltf):
            m = meshes[m_idx]
            if m.get("name") == name:
                for prim in m.get("primitives", []):
                    for p in read_accessor_vec3(gltf, bin_data, prim["attributes"]["POSITION"]):
                        out.append(_transform_point(wm, p))
        return out

    ht = get_world_verts("SM_2026_HorizontalStabilizer")
    tb = get_world_verts("SM_2026_CarbonTailBoom")
    tc = get_world_verts("SM_2026_TailMountCollar")
    wing_l = get_world_verts("SM_2026_MainWing_NACA4412_L")
    wing_r = get_world_verts("SM_2026_MainWing_NACA4412_R")
    wing = wing_l + wing_r
    if not ht or not tb or not wing_l or not wing_r:
        return [f"{path.name}: missing horizontal stabilizer, tail boom, or split L/R main wing mesh"]

    # Tail span check
    ht_span = max(v[0] for v in ht) - min(v[0] for v in ht)
    if not (3.30 <= ht_span <= 3.42):
        errs.append(f"{path.name}: horizontal stabilizer span {ht_span:.3f}m outside [3.30, 3.42]")

    # Tail incidence angle i_t check at center rib (glTF: +Y up, -Z forward, +Z aft)
    center_ht = [v for v in ht if abs(v[0]) < 0.05]
    le = min(center_ht, key=lambda v: v[2])
    te = max(center_ht, key=lambda v: v[2])
    inc_deg = math.degrees(math.atan2(le[1] - te[1], te[2] - le[2]))
    if abs(inc_deg - (-8.39)) > 0.15:
        errs.append(f"{path.name}: measured tail incidence i_t={inc_deg:.2f} deg != -8.39 deg")

    # Vertical clearance between H-tail underside and tail boom/collar top (strict > 3.5 cm!)
    collar_top_y = max(v[1] for v in tc) if tc else max(v[1] for v in tb if v[2] > 3.5)
    ht_min_y = min(v[1] for v in center_ht)
    clearance_m = ht_min_y - collar_top_y
    if clearance_m < 0.035:
        errs.append(
            f"{path.name}: H-tail clearance below 3.5 cm (ht_min_y={ht_min_y:.4f} vs collar_top_y={collar_top_y:.4f}, clearance={clearance_m:.4f}m)"
        )

    # Tail boom must stay strictly below wing upper surface across ENTIRE root chord AND exit cleanly BELOW TE!
    center_wing = [v for v in wing if abs(v[0]) < 0.05]
    wing_te = max(center_wing, key=lambda v: v[2])
    wing_le = min(center_wing, key=lambda v: v[2])
    boom_aft = [v for v in tb if v[2] >= wing_te[2] - 0.25]
    if not boom_aft:
        errs.append(f"{path.name}: no tail boom vertices found near/aft of wing TE (z >= {wing_te[2] - 0.25:.3f})")
    else:
        boom_aft_max_y = max(v[1] for v in boom_aft)
        te_clearance = wing_te[1] - boom_aft_max_y
        if te_clearance < 0.005:
            errs.append(
                f"{path.name}: CarbonTailBoom protrudes into/above wing root TE "
                f"(boom_aft_max_y={boom_aft_max_y:.4f} vs wing_te_y={wing_te[1]:.4f}, clearance={te_clearance:.4f}m)"
            )
    # Full-chord upper-surface containment check along wing root (evaluate at x=+0.002 on right wing half)
    w_pts, w_tris = _extract_world_meshes(path)["SM_2026_MainWing_NACA4412_R"]
    probe_x = 0.002
    root_tris = [
        (w_pts[i0], w_pts[i1], w_pts[i2])
        for i0, i1, i2 in w_tris
        if min(w_pts[i0][0], w_pts[i1][0], w_pts[i2][0]) <= probe_x + 0.001
        and max(w_pts[i0][0], w_pts[i1][0], w_pts[i2][0]) >= probe_x - 0.001
    ]
    for bp in tb:
        if wing_le[2] <= bp[2] <= wing_te[2]:
            ys_hit = []
            for p0, p1, p2 in root_tris:
                if min(p0[2], p1[2], p2[2]) > bp[2] or max(p0[2], p1[2], p2[2]) < bp[2]:
                    continue
                x0, z0 = p0[0], p0[2]
                x1, z1 = p1[0], p1[2]
                x2, z2 = p2[0], p2[2]
                den = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2)
                if abs(den) < 1e-12:
                    continue
                l0 = ((z1 - z2) * (probe_x - x2) + (x2 - x1) * (bp[2] - z2)) / den
                l1 = ((z2 - z0) * (probe_x - x2) + (x0 - x2) * (bp[2] - z2)) / den
                l2 = 1.0 - l0 - l1
                if l0 >= -1e-4 and l1 >= -1e-4 and l2 >= -1e-4:
                    ys_hit.append(l0 * p0[1] + l1 * p1[1] + l2 * p2[1])
            if ys_hit and bp[1] > max(ys_hit) - 0.015:
                errs.append(
                    f"{path.name}: CarbonTailBoom approaches/pierces wing upper surface at z={bp[2]:.3f} "
                    f"(boom_y={bp[1]:.4f} vs wing_upper_y={max(ys_hit):.4f})"
                )
                break
    return errs


def check_png_header(path: Path) -> Tuple[int, int]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name}: Invalid PNG magic"
    w, h = struct.unpack_from(">II", raw, 16)
    return w, h


def main() -> None:
    failures: List[str] = []

    # 1. Ensure NO .stl / .3mf Part 2 files exist in assets/3d
    part2_files = list(ASSETS_3D_DIR.rglob("*.stl")) + list(ASSETS_3D_DIR.rglob("*.3mf"))
    if part2_files:
        failures.append(f"Part 2 files found in Faz 2: {part2_files}")

    # 2. Verify every GLB deeply
    for fname, spec in EXPECTED_MODELS.items():
        p = ASSETS_3D_DIR / fname
        if not p.exists():
            failures.append(f"Missing GLB: {p}")
            continue
        info = inspect_glb(p)
        wing_area = compute_wing_planform_area_glb(p, spec["wing_mesh_prefixes"])

        if info["non_finite_verts"] > 0:
            failures.append(f"{fname}: non-finite vertices = {info['non_finite_verts']}")
        if info["non_identity_nodes"]:
            failures.append(f"{fname}: non-identity nodes: {info['non_identity_nodes']}")
        if info["non_unit_scale_nodes"]:
            failures.append(f"{fname}: non-unit scale nodes: {info['non_unit_scale_nodes']}")
        if info["missing_normals"] > 0 or info["missing_uvs"] > 0:
            failures.append(f"{fname}: missing normals={info['missing_normals']} uvs={info['missing_uvs']}")

        lo, hi = spec["span_x_m"]
        if not (lo <= info["span_x_m"] <= hi):
            failures.append(f"{fname}: span_x_m={info['span_x_m']} outside [{lo}, {hi}]")
        lo, hi = spec["length_z_m"]
        if not (lo <= info["length_z_m"] <= hi):
            failures.append(f"{fname}: length_z_m={info['length_z_m']} outside [{lo}, {hi}]")
        lo, hi = spec["height_y_m"]
        if not (lo <= info["height_y_m"] <= hi):
            failures.append(f"{fname}: height_y_m={info['height_y_m']} outside [{lo}, {hi}]")
        lo, hi = spec["wing_area_m2"]
        if not (lo <= wing_area <= hi):
            failures.append(f"{fname}: glb projected wing_area={wing_area:.3f}m2 outside [{lo}, {hi}]")
        if info["kb"] > spec["max_kb"]:
            failures.append(f"{fname}: size {info['kb']} KB > {spec['max_kb']} KB")
        if info["triangles"] > spec["max_tris"]:
            failures.append(f"{fname}: tris {info['triangles']} > {spec['max_tris']}")
        if info["embedded_images"] < spec["min_images"]:
            failures.append(f"{fname}: embedded_images {info['embedded_images']} < {spec['min_images']}")

        # Symmetry check on X bounds (aircraft centered at X=0)
        if abs(info["gltf_min_xyz_m"][0] + info["gltf_max_xyz_m"][0]) > 0.01:
            failures.append(f"{fname}: X asymmetry min={info['gltf_min_xyz_m'][0]} max={info['gltf_max_xyz_m'][0]}")
        # Nose must point -Z (gltf_min_z < 0) and tail/aft toward +Z (gltf_max_z > 0)
        if not (info["gltf_min_xyz_m"][2] < -0.5 and info["gltf_max_xyz_m"][2] > 1.0):
            failures.append(f"{fname}: Unexpected Z forward/aft orientation: {info['gltf_min_xyz_m'][2]}..{info['gltf_max_xyz_m'][2]}")

        failures.extend(verify_canonical_5_subnodes(p, spec["expect_tail_meshes"]))
        failures.extend(verify_embedded_textures(p))
        failures.extend(verify_multimat_meshes(p, spec["multimat_prefixes"]))
        failures.extend(verify_mesh_topology_and_winding(p, spec["sculta_prefixes"]))
        failures.extend(verify_guard_zero_overlap_and_contacts(p))
        failures.extend(verify_pulley_and_frame_clearances(p))
        failures.extend(verify_coplanar_beam_zfighting(p))
        failures.extend(verify_structural_contacts(p))
        if fname == "uccello-modern-2026.glb":
            failures.extend(verify_modern_2026_aero_geometry(p))

        print(
            f"PASS {fname:28s} | Span {info['span_x_m']:5.2f}m | Area {wing_area:5.2f}m2 | "
            f"Len {info['length_z_m']:4.2f}m | H {info['height_y_m']:4.2f}m | "
            f"Tris {info['triangles']:6,d} | Imgs {info['embedded_images']} | {info['kb']:6.1f} KB"
        )

    # 3. Verify all 4-view & detail QA studio PNGs
    for pname, expected_res in EXPECTED_PREVIEWS:
        p = PREVIEWS_DIR / pname
        if not p.exists():
            failures.append(f"Missing preview PNG: {p}")
            continue
        w, h = check_png_header(p)
        if (w, h) != expected_res:
            failures.append(f"{pname}: unexpected resolution {w}x{h} (expected {expected_res[0]}x{expected_res[1]})")
        print(f"PASS {pname:38s} | {w}x{h} | {p.stat().st_size // 1024} KB")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)

    print("\nALL FAZ 3B.1 3D ASSET CHECKS PASSED (0 errors).")


if __name__ == "__main__":
    main()
