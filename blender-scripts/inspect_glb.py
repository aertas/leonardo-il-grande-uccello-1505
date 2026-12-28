"""Pure-Python GLB 2.0 binary & Three.js Y-up geometry verifier (zero Blender dependency).

Traverses the full glTF 2.0 scene graph (applying node matrix / TRS transforms), computes true
world-space Y-up bounding boxes, checks non-identity / non-unit-scale nodes, inspects materials
and embedded images, and can extract transformed vertex positions for downstream verification.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True


def _mat4_identity() -> List[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: List[float], b: List[float]) -> List[float]:
    """Column-major 4x4 matrix multiply (glTF convention)."""
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return out


def _node_local_matrix(node: Dict[str, Any]) -> List[float]:
    if "matrix" in node:
        return [float(v) for v in node["matrix"]]
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])

    # Quaternion to rotation matrix (column-major) * scale + translation
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _transform_point(m: List[float], p: Tuple[float, float, float]) -> Tuple[float, float, float]:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _is_identity(m: List[float], tol: float = 1e-4) -> bool:
    ident = _mat4_identity()
    return all(abs(a - b) <= tol for a, b in zip(m, ident))


def load_glb(path: Path) -> Tuple[Dict[str, Any], bytes, int]:
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: Not a valid glTF 2.0 GLB (magic={magic!r}, version={version})")
    if length != len(raw):
        raise ValueError(f"{path}: Declared length {length} != actual {len(raw)}")

    chunk_len, chunk_type = struct.unpack_from("<I4s", raw, 12)
    if chunk_type != b"JSON":
        raise ValueError(f"{path}: First chunk is not JSON")
    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))

    bin_off = 20 + chunk_len
    bin_len, bin_tag = struct.unpack_from("<I4s", raw, bin_off)
    if bin_tag != b"BIN\x00":
        raise ValueError(f"{path}: Missing BIN chunk")
    bin_data = raw[bin_off + 8 : bin_off + 8 + bin_len]
    return gltf, bin_data, len(raw)


def iter_scene_mesh_instances(gltf: Dict[str, Any]) -> List[Tuple[int, int, List[float]]]:
    """Return list of (node_idx, mesh_idx, world_mat4) traversing the default glTF scene."""
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = gltf.get("scene", 0)
    root_indices = scenes[scene_idx].get("nodes", []) if scenes else list(range(len(nodes)))

    out: List[Tuple[int, int, List[float]]] = []

    def walk(n_idx: int, parent_m: List[float]) -> None:
        node = nodes[n_idx]
        world_m = _mat4_mul(parent_m, _node_local_matrix(node))
        if "mesh" in node:
            out.append((n_idx, node["mesh"], world_m))
        for ch in node.get("children", []):
            walk(ch, world_m)

    ident = _mat4_identity()
    for r in root_indices:
        walk(r, ident)
    return out


def read_accessor_vec2(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> List[Tuple[float, float]]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 8)
    return [struct.unpack_from("<ff", bin_data, offset + i * stride) for i in range(acc["count"])]


def read_accessor_vec3(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> List[Tuple[float, float, float]]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 12)
    return [struct.unpack_from("<fff", bin_data, offset + i * stride) for i in range(acc["count"])]


def read_accessor_indices(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> List[int]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = acc["componentType"]
    fmt = {5121: "<B", 5123: "<H", 5125: "<I"}[ctype]
    elem_sz = struct.calcsize(fmt)
    stride = bv.get("byteStride", elem_sz)
    return [struct.unpack_from(fmt, bin_data, offset + i * stride)[0] for i in range(acc["count"])]


def inspect_glb(path: Path) -> Dict[str, Any]:
    gltf, bin_data, byte_len = load_glb(path)

    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])

    non_unit_scale_nodes = []
    non_identity_nodes = []
    for n in nodes:
        sc = n.get("scale")
        if sc and any(abs(v - 1.0) > 1e-4 for v in sc):
            non_unit_scale_nodes.append((n.get("name", "?"), sc))
        lm = _node_local_matrix(n)
        if not _is_identity(lm):
            non_identity_nodes.append(n.get("name", "?"))

    # True scene-graph world-space Y-up bounding box across all mesh instances
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    total_verts = 0
    total_tris = 0
    missing_normals = 0
    missing_uvs = 0
    non_finite_verts = 0

    for _, mesh_idx, world_m in iter_scene_mesh_instances(gltf):
        m = meshes[mesh_idx]
        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "NORMAL" not in attrs:
                missing_normals += 1
            if "TEXCOORD_0" not in attrs:
                missing_uvs += 1
            pos_idx = attrs.get("POSITION")
            if pos_idx is not None:
                pts = read_accessor_vec3(gltf, bin_data, pos_idx)
                total_verts += len(pts)
                is_id = _is_identity(world_m)
                for p in pts:
                    wp = p if is_id else _transform_point(world_m, p)
                    if not (math.isfinite(wp[0]) and math.isfinite(wp[1]) and math.isfinite(wp[2])):
                        non_finite_verts += 1
                        continue
                    for k in range(3):
                        if wp[k] < mins[k]:
                            mins[k] = wp[k]
                        if wp[k] > maxs[k]:
                            maxs[k] = wp[k]
            if "indices" in prim:
                total_tris += accessors[prim["indices"]]["count"] // 3
            elif pos_idx is not None:
                total_tris += accessors[pos_idx]["count"] // 3

    size_gltf = [round(maxs[k] - mins[k], 4) for k in range(3)]
    return {
        "file": path.name,
        "bytes": byte_len,
        "kb": round(byte_len / 1024.0, 1),
        "meshes": len(meshes),
        "nodes": len(nodes),
        "materials": [m.get("name", "?") for m in materials],
        "embedded_images": len(images),
        "vertices": total_verts,
        "triangles": total_tris,
        "gltf_min_xyz_m": [round(v, 4) for v in mins],
        "gltf_max_xyz_m": [round(v, 4) for v in maxs],
        "gltf_size_xyz_m": size_gltf,  # [Span X, Height Y, Length Z]
        "span_x_m": size_gltf[0],
        "height_y_m": size_gltf[1],
        "length_z_m": size_gltf[2],
        "non_unit_scale_nodes": non_unit_scale_nodes,
        "non_identity_nodes": non_identity_nodes,
        "non_finite_verts": non_finite_verts,
        "missing_normals": missing_normals,
        "missing_uvs": missing_uvs,
    }


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = sorted((Path(__file__).resolve().parent.parent).glob("*.glb"))
    results = [inspect_glb(p) for p in paths]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
