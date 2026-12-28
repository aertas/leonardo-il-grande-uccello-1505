"""Shared 3D modeling, procedural-to-image PBR material, Sculta import, and GLB export helpers.

Coordinate contract (Blender Z-up -> glTF/Three.js Y-up via export_yup=True):
  - Blender +X -> glTF +X (Right / Starboard wingtip, symmetric span in [-b/2, +b/2])
  - Blender +Y -> glTF -Z (Forward / Nose flight direction)
  - Blender +Z -> glTF +Y (Up)
  - Pivot (0, 0, 0): Aircraft CoG / quarter-chord centerline reference.
  - Units: 1 BU = 1.0 meter.
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_3D_DIR = SCRIPT_DIR.parent
SCULTA_BUILD_DIR = SCRIPT_DIR / "sculta" / "build"
TEX_CACHE_DIR = Path(tempfile.gettempdir()) / "il_grande_uccello_tex_cache"


def reset_scene() -> None:
    """Clear all objects, meshes, materials, and images for a clean deterministic build."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def ensure_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_object(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)


# ---------------------------------------------------------------------------
# Deterministic Tileable Image Textures (Three.js / glTF 2.0 100% Portable)
# ---------------------------------------------------------------------------

def _periodic_value_noise(shape: Tuple[int, int], freq_x: int, freq_y: int, seed: int) -> np.ndarray:
    """Fast seamless periodic 2D value noise using bilinear cosine interpolation."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    h, w = shape
    ys = np.linspace(0, freq_y, h, endpoint=False)
    xs = np.linspace(0, freq_x, w, endpoint=False)
    y0 = np.floor(ys).astype(np.int32) % freq_y
    x0 = np.floor(xs).astype(np.int32) % freq_x
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    ty = 0.5 * (1.0 - np.cos(np.pi * (ys - np.floor(ys))))[:, None]
    tx = 0.5 * (1.0 - np.cos(np.pi * (xs - np.floor(xs))))[None, :]
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


def _fbm(shape: Tuple[int, int], base_fx: int, base_fy: int, octaves: int, seed: int) -> np.ndarray:
    acc = np.zeros(shape, dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for i in range(octaves):
        acc += amp * _periodic_value_noise(shape, base_fx * (2**i), base_fy * (2**i), seed + i * 37)
        norm += amp
        amp *= 0.5
    return acc / norm


def _write_png_rgb(filepath: Path, rgb_float: np.ndarray) -> None:
    """Write a standard 8-bit RGB PNG directly via zlib/struct (100% deterministic, zero PIL/Blender save quirks)."""
    h, w, _ = rgb_float.shape
    # Flip vertically because Blender/glTF UV origin v=0 is bottom-left while PNG scanline 0 is top
    arr = np.flipud(np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8))
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + chunk(b"IEND", b"")
    )
    filepath.write_bytes(png_bytes)


def _pack_numpy_image(name: str, rgb: np.ndarray, colorspace: str = "sRGB", jpeg_quality: int = 90) -> bpy.types.Image:
    """Write deterministic RGB PNG to cache, load into Blender, and pack cleanly for glTF 2.0 export."""
    TEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TEX_CACHE_DIR / f"{name}.png"
    _write_png_rgb(out_path, rgb)
    img = bpy.data.images.load(str(out_path), check_existing=False)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _make_wood_rgb(base_a: Tuple[float, float, float], base_b: Tuple[float, float, float], seed: int, size: int = 512) -> np.ndarray:
    u = np.linspace(0, 1, size, endpoint=False)[None, :]
    v = np.linspace(0, 1, size, endpoint=False)[:, None]
    warp = _fbm((size, size), 4, 2, 3, seed)
    rings = 0.5 + 0.5 * np.sin(2.0 * np.pi * (8.0 * u + 1.4 * warp))
    fibers = _fbm((size, size), 48, 4, 3, seed + 101)
    t = np.clip(0.55 * rings + 0.45 * fibers, 0.0, 1.0)
    ca = np.array(base_a, dtype=np.float32)
    cb = np.array(base_b, dtype=np.float32)
    return ca * (1.0 - t[:, :, None]) + cb * t[:, :, None]


def _make_bamboo_rgb(seed: int = 21, size: int = 512) -> np.ndarray:
    u = np.linspace(0, 1, size, endpoint=False)[None, :]
    v = np.linspace(0, 1, size, endpoint=False)[:, None]
    fibers = _fbm((size, size), 32, 4, 3, seed)
    # Periodic horizontal bamboo node bands along V (length axis)
    node_dist = np.abs(((v * 3.0) % 1.0) - 0.5)
    node_ring = np.exp(-((node_dist / 0.032) ** 2))
    base = np.array([0.66, 0.50, 0.25], dtype=np.float32)
    light = np.array([0.78, 0.64, 0.36], dtype=np.float32)
    dark = np.array([0.36, 0.24, 0.11], dtype=np.float32)
    col = base * (1.0 - fibers[:, :, None]) + light * fibers[:, :, None]
    col = col * (1.0 - 0.68 * node_ring[:, :, None]) + dark * (0.68 * node_ring[:, :, None])
    return col


def _make_linen_rgb(
    c_light_rgb=(0.93, 0.87, 0.74),
    c_dark_rgb=(0.84, 0.76, 0.61),
    seed: int = 33,
    size: int = 512,
    weave_freq: float = 96.0,
) -> np.ndarray:
    u = np.linspace(0, 1, size, endpoint=False)[None, :]
    v = np.linspace(0, 1, size, endpoint=False)[:, None]
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * weave_freq * u)
    weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * weave_freq * v)
    weave = 0.5 * (warp + weft)
    # Fine subtle starch/fiber variation (avoids artificial macro zebra banding on scalloped wings)
    fine_grain = _fbm((size, size), 16, 16, 4, seed)
    soft_tone = _fbm((size, size), 4, 4, 2, seed + 17)
    c_light = np.array(c_light_rgb, dtype=np.float32)
    c_dark = np.array(c_dark_rgb, dtype=np.float32)
    t = np.clip(0.42 * weave + 0.38 * fine_grain + 0.20 * soft_tone, 0.0, 1.0)
    return c_dark * (1.0 - t[:, :, None]) + c_light * t[:, :, None]


def _make_oiled_canvas_rgb(seed: int = 39, size: int = 512) -> np.ndarray:
    """Heavy dark oiled/tarred tent canvas for 1487 Ornithopter (high contrast vs 1505 cream parchment)."""
    u = np.linspace(0, 1, size, endpoint=False)[None, :]
    v = np.linspace(0, 1, size, endpoint=False)[:, None]
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * 72.0 * u)
    weft = 0.5 + 0.5 * np.sin(2.0 * np.pi * 72.0 * v)
    weave = 0.5 * (warp + weft)
    oil_mottle = _fbm((size, size), 6, 6, 4, seed)
    fine = _fbm((size, size), 24, 24, 3, seed + 29)
    # Dark oiled brown-olive canvas (#3B2C1E -> #5C4631)
    c_dark = np.array([0.21, 0.15, 0.10], dtype=np.float32)
    c_light = np.array([0.37, 0.28, 0.19], dtype=np.float32)
    t = np.clip(0.35 * weave + 0.40 * oil_mottle + 0.25 * fine, 0.0, 1.0)
    return c_dark * (1.0 - t[:, :, None]) + c_light * t[:, :, None]


def _make_leather_rgb(base_dark=(0.20, 0.10, 0.05), base_light=(0.38, 0.20, 0.10), seed: int = 44, size: int = 512) -> np.ndarray:
    pebble = _fbm((size, size), 24, 24, 4, seed)
    wear = _fbm((size, size), 4, 4, 3, seed + 55)
    t = np.clip(0.55 * pebble + 0.45 * wear, 0.0, 1.0)
    cd = np.array(base_dark, dtype=np.float32)
    cl = np.array(base_light, dtype=np.float32)
    return cd * (1.0 - t[:, :, None]) + cl * t[:, :, None]


def _make_hemp_rope_rgb(
    c0_rgb=(0.48, 0.38, 0.23),
    c1_rgb=(0.76, 0.64, 0.44),
    seed: int = 55,
    size: int = 256,
) -> np.ndarray:
    u = np.linspace(0, 1, size, endpoint=False)[None, :]
    v = np.linspace(0, 1, size, endpoint=False)[:, None]
    braid = 0.5 + 0.5 * np.sin(2.0 * np.pi * (8.0 * u + 16.0 * v))
    grain = _fbm((size, size), 16, 16, 3, seed)
    t = np.clip(0.65 * braid + 0.35 * grain, 0.0, 1.0)
    c0 = np.array(c0_rgb, dtype=np.float32)
    c1 = np.array(c1_rgb, dtype=np.float32)
    return c0 * (1.0 - t[:, :, None]) + c1 * t[:, :, None]


def _make_carbon_twill_rgb(size: int = 512, matte_wing: bool = False) -> np.ndarray:
    """2x2 diagonal twill weave carbon fiber texture."""
    y = np.arange(size)[:, None]
    x = np.arange(size)[None, :]
    cell = 8
    gx = (x // cell) % 4
    gy = (y // cell) % 4
    phase = (gx + gy) % 4
    is_warp = (phase < 2).astype(np.float32)
    lx = (x % cell) / float(cell)
    ly = (y % cell) / float(cell)
    if matte_wing:
        # Deep stealth matte black carbon weave (high contrast vs gold #F5C400 & purple #5B5CE6)
        shade_warp = 0.045 + 0.055 * np.sin(np.pi * lx)
        shade_weft = 0.030 + 0.038 * np.sin(np.pi * ly)
    else:
        shade_warp = 0.06 + 0.07 * np.sin(np.pi * lx)
        shade_weft = 0.04 + 0.05 * np.sin(np.pi * ly)
    val = is_warp * shade_warp + (1.0 - is_warp) * shade_weft
    rgb = np.stack([val * 0.96, val * 0.97, val * 1.06], axis=-1)
    return np.clip(rgb, 0.02, 0.22)


def _make_ripstop_rgb(base_color=(0.89, 0.91, 0.95), grid_color=(0.76, 0.79, 0.86), size: int = 512) -> np.ndarray:
    """Aerospace ripstop nylon micro-grid texture."""
    y = np.arange(size)[:, None]
    x = np.arange(size)[None, :]
    step = 16
    line = ((x % step == 0) | (y % step == 0)).astype(np.float32)
    sub = _fbm((size, size), 8, 8, 3, 77) * 0.03
    cb = np.array(base_color, dtype=np.float32)
    cg = np.array(grid_color, dtype=np.float32)
    col = cb * (1.0 - 0.55 * line[:, :, None]) + cg * (0.55 * line[:, :, None])
    return np.clip(col + sub[:, :, None] - 0.015, 0.0, 1.0)


def create_material_library() -> Dict[str, bpy.types.Material]:
    """Build reusable, glTF-compliant Principled BSDF PBR materials with packed textures."""
    mats: Dict[str, bpy.types.Material] = {}

    def make_mat(
        name: str,
        base_color: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        roughness: float = 0.5,
        metallic: float = 0.0,
        tex_rgb: Optional[np.ndarray] = None,
        uv_scale: Tuple[float, float] = (1.0, 1.0),
        double_sided: bool = False,
        coat: float = 0.0,
    ) -> bpy.types.Material:
        if name in bpy.data.materials:
            return bpy.data.materials[name]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.use_backface_culling = not double_sided
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (400, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (100, 0)
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if "Coat Weight" in bsdf.inputs and coat > 0:
            bsdf.inputs["Coat Weight"].default_value = coat
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        if tex_rgb is not None:
            img = _pack_numpy_image(f"T_{name}_BC", tex_rgb, colorspace="sRGB")
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.location = (-260, 100)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            if uv_scale != (1.0, 1.0):
                tc = nt.nodes.new("ShaderNodeTexCoord")
                tc.location = (-680, 100)
                mp = nt.nodes.new("ShaderNodeMapping")
                mp.location = (-480, 100)
                mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
                nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
                nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])

        mats[name] = mat
        return mat

    # ------------------------------------------------------------------
    # 1487 Ornithopter Identity: Dark Walnut / Forged Iron + Dark Oiled
    # Canvas + Gleaming Red-Copper Flapping Pulleys, Levers & Ropes
    # ------------------------------------------------------------------
    make_mat(
        "MAT_Wood_Walnut_Frame",
        base_color=(0.18, 0.10, 0.05),
        roughness=0.50,
        tex_rgb=_make_wood_rgb((0.11, 0.06, 0.03), (0.25, 0.14, 0.07), seed=17),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Wood_DarkSpruce_1487",
        base_color=(0.24, 0.14, 0.07),
        roughness=0.52,
        tex_rgb=_make_wood_rgb((0.16, 0.09, 0.04), (0.32, 0.19, 0.10), seed=13),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Wood_DarkBamboo_1487",
        base_color=(0.30, 0.20, 0.10),
        roughness=0.46,
        tex_rgb=_make_wood_rgb((0.20, 0.12, 0.06), (0.36, 0.24, 0.12), seed=23),
        uv_scale=(1.0, 3.0),
    )
    make_mat(
        "MAT_Fabric_OiledCanvas_1487",
        base_color=(0.28, 0.21, 0.14),
        roughness=0.58,
        tex_rgb=_make_oiled_canvas_rgb(seed=39),
        uv_scale=(4.0, 4.0),
        double_sided=True,
        coat=0.16,
    )
    make_mat(
        "MAT_Metal_Copper_1487",
        base_color=(0.86, 0.28, 0.12),
        roughness=0.22,
        metallic=0.94,
        coat=0.22,
    )
    make_mat(
        "MAT_Rope_CopperRed_1487",
        base_color=(0.72, 0.22, 0.11),
        roughness=0.68,
        tex_rgb=_make_hemp_rope_rgb((0.52, 0.13, 0.07), (0.86, 0.30, 0.14), seed=59),
        uv_scale=(1.0, 6.0),
    )
    make_mat(
        "MAT_Metal_WroughtIron",
        base_color=(0.10, 0.10, 0.11),
        roughness=0.48,
        metallic=0.86,
    )

    # ------------------------------------------------------------------
    # 1505 Il Grande Uccello Identity: Luminous Warm Cream-Parchment Bat
    # Wing + Light Honey Spruce & Golden Bamboo + Waist Wineskin Leather
    # ------------------------------------------------------------------
    make_mat(
        "MAT_Wood_Spruce_1505",
        base_color=(0.76, 0.58, 0.33),
        roughness=0.50,
        tex_rgb=_make_wood_rgb((0.64, 0.45, 0.23), (0.86, 0.69, 0.42), seed=11),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Wood_HoneyKeel_1505",
        base_color=(0.58, 0.39, 0.20),
        roughness=0.50,
        tex_rgb=_make_wood_rgb((0.46, 0.30, 0.14), (0.68, 0.49, 0.27), seed=15),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Wood_Pulley_Hardwood",
        base_color=(0.48, 0.30, 0.15),
        roughness=0.54,
        tex_rgb=_make_wood_rgb((0.34, 0.20, 0.09), (0.58, 0.38, 0.20), seed=19),
    )
    make_mat(
        "MAT_Wood_Bamboo_Reed",
        base_color=(0.80, 0.66, 0.36),
        roughness=0.38,
        tex_rgb=_make_bamboo_rgb(seed=21),
        uv_scale=(1.0, 3.0),
    )
    make_mat(
        "MAT_Fabric_Linen_Starched",
        base_color=(0.91, 0.85, 0.72),
        roughness=0.72,
        tex_rgb=_make_linen_rgb((0.94, 0.88, 0.75), (0.85, 0.78, 0.63), seed=33),
        uv_scale=(4.0, 4.0),
        double_sided=True,
    )
    make_mat(
        "MAT_Leather_Rawhide",
        base_color=(0.34, 0.18, 0.08),
        roughness=0.50,
        tex_rgb=_make_leather_rgb((0.22, 0.11, 0.05), (0.42, 0.22, 0.10), seed=44),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Leather_Gauntlet",
        base_color=(0.27, 0.15, 0.08),
        roughness=0.68,
        tex_rgb=_make_leather_rgb((0.18, 0.095, 0.050), (0.35, 0.20, 0.11), seed=46),
        uv_scale=(3.5, 3.5),
        coat=0.0,
    )
    make_mat(
        "MAT_Leather_BuoyancyBag",
        base_color=(0.32, 0.19, 0.10),
        roughness=0.44,
        tex_rgb=_make_leather_rgb((0.20, 0.11, 0.06), (0.40, 0.24, 0.13), seed=48),
        uv_scale=(2.0, 2.0),
    )
    make_mat(
        "MAT_Leather_Wineskin_1505",
        base_color=(0.64, 0.38, 0.17),
        roughness=0.42,
        tex_rgb=_make_leather_rgb((0.50, 0.27, 0.11), (0.76, 0.48, 0.24), seed=52),
        uv_scale=(2.0, 2.0),
        coat=0.14,
    )
    make_mat(
        "MAT_Rope_Hemp",
        base_color=(0.66, 0.55, 0.36),
        roughness=0.84,
        tex_rgb=_make_hemp_rope_rgb((0.50, 0.40, 0.25), (0.78, 0.66, 0.46), seed=55),
        uv_scale=(1.0, 6.0),
    )
    make_mat(
        "MAT_Metal_AgedBrass",
        base_color=(0.76, 0.58, 0.24),
        roughness=0.32,
        metallic=0.88,
    )

    # ------------------------------------------------------------------
    # 2026 Modern Carbon Identity: Deep Matte Black Carbon + Bright Gold
    # (#F5C400) & AERTAS Purple (#5B5CE6) Stripes + Open Carbon-Gold Harness
    # ------------------------------------------------------------------
    make_mat(
        "MAT_Carbon_Twill_2026",
        base_color=(0.05, 0.05, 0.06),
        roughness=0.34,
        metallic=0.10,
        tex_rgb=_make_carbon_twill_rgb(matte_wing=False),
        uv_scale=(4.0, 12.0),
        coat=0.22,
    )
    make_mat(
        "MAT_Carbon_MatteWing_2026",
        base_color=(0.04, 0.04, 0.05),
        roughness=0.44,
        metallic=0.06,
        tex_rgb=_make_carbon_twill_rgb(matte_wing=True),
        uv_scale=(10.0, 6.0),
        double_sided=True,
        coat=0.10,
    )
    make_mat(
        "MAT_Ripstop_Indigo_2026",
        base_color=(0.357, 0.361, 0.902),
        roughness=0.32,
        tex_rgb=_make_ripstop_rgb((0.357, 0.361, 0.902), (0.255, 0.260, 0.780)),
        uv_scale=(5.0, 5.0),
        double_sided=True,
    )
    make_mat(
        "MAT_Ripstop_Gold_2026",
        base_color=(0.961, 0.769, 0.000),
        roughness=0.28,
        metallic=0.12,
        tex_rgb=_make_ripstop_rgb((0.961, 0.769, 0.000), (0.820, 0.620, 0.000)),
        uv_scale=(5.0, 5.0),
        double_sided=True,
        coat=0.18,
    )
    make_mat(
        "MAT_Metal_AnodizedAlu",
        base_color=(0.14, 0.16, 0.22),
        roughness=0.26,
        metallic=0.88,
    )
    make_mat(
        "MAT_Metal_Titanium",
        base_color=(0.76, 0.79, 0.84),
        roughness=0.20,
        metallic=0.92,
    )
    make_mat(
        "MAT_Harness_Nylon_2026",
        base_color=(0.08, 0.09, 0.12),
        roughness=0.60,
        tex_rgb=_make_ripstop_rgb((0.10, 0.11, 0.15), (0.06, 0.07, 0.10)),
        uv_scale=(3.0, 3.0),
    )

    return mats


# ---------------------------------------------------------------------------
# Clean BMesh Geometry Builders (Watertight, Smooth, Outward Normals, UVs)
# ---------------------------------------------------------------------------

def _finalize_bmesh(
    bm: bmesh.types.BMesh,
    name: str,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    smooth: bool = True,
    mat_slots: Optional[Sequence[bpy.types.Material]] = None,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    # CRITICAL: append material slots BEFORE bm.to_mesh(mesh) so per-face material_index is preserved!
    if mat_slots is not None:
        for m in mat_slots:
            mesh.materials.append(m)
    else:
        mesh.materials.append(mat)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def _frame_along_points(pts: Sequence[Vector]) -> List[Tuple[Vector, Vector, Vector]]:
    """Compute parallel-transport (tangent, normal, binormal) frames along polyline."""
    n = len(pts)
    tangents: List[Vector] = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        if t.length < 1e-8:
            t = Vector((1.0, 0.0, 0.0))
        else:
            t = t.normalized()
        tangents.append(t)

    ref = Vector((0.0, 0.0, 1.0))
    if abs(tangents[0].dot(ref)) > 0.92:
        ref = Vector((0.0, 1.0, 0.0))
    normal = (ref - tangents[0] * tangents[0].dot(ref)).normalized()
    binormal = tangents[0].cross(normal).normalized()
    frames = [(tangents[0], normal, binormal)]

    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = t_prev.cross(t_curr)
        if axis.length > 1e-6:
            angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_curr))))
            rot = Matrix.Rotation(angle, 3, axis.normalized())
            normal = (rot @ normal).normalized()
        normal = (normal - t_curr * t_curr.dot(normal)).normalized()
        binormal = t_curr.cross(normal).normalized()
        frames.append((t_curr, normal, binormal))
    return frames


def build_tube(
    name: str,
    points: Sequence[Sequence[float]],
    radii: float | Sequence[float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    segs: int = 16,
    cap_ends: bool = True,
) -> bpy.types.Object:
    """Sweep a smooth, watertight circular tube along 3D points with cylindrical UVs."""
    pts = [Vector(p) for p in points]
    if isinstance(radii, (int, float)):
        rad_list = [float(radii)] * len(pts)
    else:
        rad_list = [float(r) for r in radii]
    assert len(pts) >= 2 and len(pts) == len(rad_list)

    frames = _frame_along_points(pts)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    cum_len = [0.0]
    for i in range(1, len(pts)):
        cum_len.append(cum_len[-1] + (pts[i] - pts[i - 1]).length)

    rings: List[List[bmesh.types.BMVert]] = []
    for i, (pt, rad, (_, nrm, brm)) in enumerate(zip(pts, rad_list, frames)):
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            pos = pt + (nrm * math.cos(ang) + brm * math.sin(ang)) * rad
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    for i in range(len(rings) - 1):
        v0 = cum_len[i]
        v1 = cum_len[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = s / segs
            u1 = (s + 1) / segs
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    if cap_ends:
        f_start = bm.faces.new(list(reversed(rings[0])))
        for lp in f_start.loops:
            lp[uv_layer].uv = (0.5, 0.0)
        f_end = bm.faces.new(rings[-1])
        for lp in f_end.loops:
            lp[uv_layer].uv = (0.5, 1.0)

    return _finalize_bmesh(bm, name, mat, col, smooth=True)


def build_box_beam(
    name: str,
    p0: Sequence[float],
    p1: Sequence[float],
    width: float,
    height: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    bevel_w: float = 0.004,
) -> bpy.types.Object:
    """Build a beveled rectangular timber beam between p0 and p1."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    diff = v1 - v0
    length = diff.length
    mid = (v0 + v1) * 0.5
    t = diff.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.92 else Vector((0.0, 1.0, 0.0))
    side = t.cross(ref).normalized()
    up = side.cross(t).normalized()
    rot = Matrix((side, t, up)).transposed().to_4x4()

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(width, length, height), verts=bm.verts)
    if bevel_w > 0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel_w, min(width, height) * 0.2),
            segments=2,
            affect="EDGES",
        )
    # Assign simple box UVs before world transform
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        n = f.normal
        for lp in f.loops:
            co = lp.vert.co
            if abs(n.x) > 0.6:
                lp[uv_layer].uv = (co.z, co.y)
            elif abs(n.z) > 0.6:
                lp[uv_layer].uv = (co.x, co.y)
            else:
                lp[uv_layer].uv = (co.x, co.z)

    mat_world = Matrix.Translation(mid) @ rot
    bmesh.ops.transform(bm, matrix=mat_world, verts=bm.verts)
    return _finalize_bmesh(bm, name, mat, col, smooth=False)


def build_lashing_collar(
    name: str,
    p0: Sequence[float],
    p1: Sequence[float],
    radius: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    wraps: int = 4,
    steps_per_wrap: int = 8,
    segs: int = 18,
) -> bpy.types.Object:
    """Create a smooth multi-ribbed leather/rope lashing collar between p0 and p1.

    Guaranteed minimum valley radius = `radius * 1.00` (never dips below nominal radius).
    """
    v0 = Vector(p0)
    v1 = Vector(p1)
    pts = []
    rads = []
    steps = wraps * steps_per_wrap
    for i in range(steps + 1):
        t = i / steps
        pts.append(v0.lerp(v1, t))
        wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * wraps * t))
        rads.append(radius * (1.00 + 0.14 * wave))
    return build_tube(name, pts, rads, mat, col, segs=segs, cap_ends=True)


def build_rigging_eye(
    name: str,
    base_pt: Sequence[float],
    up_dir: Sequence[float],
    plane_dir: Sequence[float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    ring_radius: float = 0.012,
    wire_radius: float = 0.0042,
    ring_segs: int = 12,
    tube_segs: int = 8,
) -> Tuple[bpy.types.Object, Vector]:
    """Build a watertight forged-iron rigging eye-ring (closed torus loop) seated onto a hinge pin cap.

    Returns (object, ring_center) so ropes terminate squarely inside the eye with zero floating gap.
    """
    u = Vector(up_dir).normalized()
    p = Vector(plane_dir)
    p = (p - u * p.dot(u))
    if p.length < 1e-6:
        p = Vector((1.0, 0.0, 0.0)) if abs(u.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        p = (p - u * p.dot(u))
    p.normalize()
    q = u.cross(p).normalized()

    center = Vector(base_pt) + u * (ring_radius + wire_radius * 0.35)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings: List[List[bmesh.types.BMVert]] = []
    for i in range(ring_segs):
        th = 2.0 * math.pi * i / ring_segs
        radial = p * math.cos(th) + u * math.sin(th)
        c_pt = center + radial * ring_radius
        ring = []
        for j in range(tube_segs):
            ph = 2.0 * math.pi * j / tube_segs
            pos = c_pt + (radial * math.cos(ph) + q * math.sin(ph)) * wire_radius
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    for i in range(ring_segs):
        inext = (i + 1) % ring_segs
        for j in range(tube_segs):
            jnext = (j + 1) % tube_segs
            f = bm.faces.new((rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext]))
            f.loops[0][uv_layer].uv = (i / ring_segs, j / tube_segs)
            f.loops[1][uv_layer].uv = ((i + 1) / ring_segs, j / tube_segs)
            f.loops[2][uv_layer].uv = ((i + 1) / ring_segs, (j + 1) / tube_segs)
            f.loops[3][uv_layer].uv = (i / ring_segs, (j + 1) / tube_segs)

    obj = _finalize_bmesh(bm, name, mat, col, smooth=True)
    return obj, center


def build_membrane_sheet(
    name: str,
    grid: Sequence[Sequence[Sequence[float]]],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    thickness: float = 0.005,
) -> bpy.types.Object:
    """Build a smooth, watertight, double-surfaced membrane from an MxN grid of 3D points."""
    m = len(grid)
    n = len(grid[0])
    pts = [[Vector(grid[i][j]) for j in range(n)] for i in range(m)]

    # Compute approximate per-vertex surface normals for clean extrusion
    nrms = [[Vector((0.0, 0.0, 1.0)) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            i0, i1 = max(0, i - 1), min(m - 1, i + 1)
            j0, j1 = max(0, j - 1), min(n - 1, j + 1)
            du = pts[i1][j] - pts[i0][j]
            dv = pts[i][j1] - pts[i][j0]
            c = du.cross(dv)
            if c.length > 1e-8:
                c.normalize()
                if c.z < 0:
                    c = -c
                nrms[i][j] = c

    half_t = thickness * 0.5
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    top_v = [[bm.verts.new(pts[i][j] + nrms[i][j] * half_t) for j in range(n)] for i in range(m)]
    bot_v = [[bm.verts.new(pts[i][j] - nrms[i][j] * half_t) for j in range(n)] for i in range(m)]

    # Top and bottom surfaces
    for i in range(m - 1):
        u0, u1 = i / (m - 1), (i + 1) / (m - 1)
        for j in range(n - 1):
            v0, v1 = j / (n - 1), (j + 1) / (n - 1)
            ft = bm.faces.new((top_v[i][j], top_v[i + 1][j], top_v[i + 1][j + 1], top_v[i][j + 1]))
            ft.loops[0][uv_layer].uv = (u0, v0)
            ft.loops[1][uv_layer].uv = (u1, v0)
            ft.loops[2][uv_layer].uv = (u1, v1)
            ft.loops[3][uv_layer].uv = (u0, v1)

            fb = bm.faces.new((bot_v[i][j], bot_v[i][j + 1], bot_v[i + 1][j + 1], bot_v[i + 1][j]))
            fb.loops[0][uv_layer].uv = (u0, v0)
            fb.loops[1][uv_layer].uv = (u0, v1)
            fb.loops[2][uv_layer].uv = (u1, v1)
            fb.loops[3][uv_layer].uv = (u1, v0)

    # Stitch all 4 perimeter edges for watertight closure
    for i in range(m - 1):
        for j_edge, rev in [(0, False), (n - 1, True)]:
            quad = (
                (top_v[i][j_edge], bot_v[i][j_edge], bot_v[i + 1][j_edge], top_v[i + 1][j_edge])
                if not rev
                else (top_v[i][j_edge], top_v[i + 1][j_edge], bot_v[i + 1][j_edge], bot_v[i][j_edge])
            )
            f = bm.faces.new(quad)
            for lp in f.loops:
                lp[uv_layer].uv = (i / (m - 1), 0.0 if not rev else 1.0)

    for j in range(n - 1):
        for i_edge, rev in [(0, True), (m - 1, False)]:
            quad = (
                (top_v[i_edge][j], bot_v[i_edge][j], bot_v[i_edge][j + 1], top_v[i_edge][j + 1])
                if not rev
                else (top_v[i_edge][j], top_v[i_edge][j + 1], bot_v[i_edge][j + 1], bot_v[i_edge][j])
            )
            f = bm.faces.new(quad)
            for lp in f.loops:
                lp[uv_layer].uv = (0.0 if rev else 1.0, j / (n - 1))

    return _finalize_bmesh(bm, name, mat, col, smooth=True)


# ---------------------------------------------------------------------------
# NACA 4-Digit Cambered Airfoil Loft Builder (Modern 2026 Wing & Tailplane)
# ---------------------------------------------------------------------------

def naca4_section(m_camber: float, p_pos: float, t_thick: float, n_half: int = 18) -> List[Tuple[float, float]]:
    """Return closed loop of (x_c, z_c) coordinates in [0, 1] from TE -> upper -> LE -> lower -> TE."""
    # Cosine spacing for smooth leading edge resolution
    betas = [math.pi * i / n_half for i in range(n_half + 1)]
    xs = [0.5 * (1.0 - math.cos(b)) for b in betas]  # 0 (LE) -> 1 (TE)

    upper: List[Tuple[float, float]] = []
    lower: List[Tuple[float, float]] = []
    for xc in xs:
        yt = 5.0 * t_thick * (
            0.2969 * math.sqrt(max(xc, 0.0))
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1036 * xc**4  # Closed trailing edge
        )
        if m_camber > 1e-6 and p_pos > 1e-6:
            if xc < p_pos:
                yc = (m_camber / (p_pos**2)) * (2.0 * p_pos * xc - xc**2)
                dyc = (2.0 * m_camber / (p_pos**2)) * (p_pos - xc)
            else:
                yc = (m_camber / ((1.0 - p_pos) ** 2)) * ((1.0 - 2.0 * p_pos) + 2.0 * p_pos * xc - xc**2)
                dyc = (2.0 * m_camber / ((1.0 - p_pos) ** 2)) * (p_pos - xc)
            th = math.atan(dyc)
        else:
            yc = 0.0
            th = 0.0
        upper.append((xc - yt * math.sin(th), yc + yt * math.cos(th)))
        lower.append((xc + yt * math.sin(th), yc - yt * math.cos(th)))

    # Loop: TE(upper) -> LE -> TE(lower), avoiding duplicate LE and TE points
    loop = list(reversed(upper[1:])) + [upper[0]] + lower[1:-1]
    return loop


def build_airfoil_loft(
    name: str,
    stations: Sequence[dict],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    n_half: int = 18,
    cap_start: bool = True,
    cap_end: bool = True,
    mat_slots: Optional[List[bpy.types.Material]] = None,
    le_slot_idx: int = 0,
    tip_slot_idx: int = 0,
    stripe_slot_idx: Optional[int] = None,
    tip_start: bool = True,
    tip_end: bool = True,
    stripe_xc_range: Tuple[float, float] = (0.17, 0.24),
    le_xc_max: float = 0.17,
) -> bpy.types.Object:
    """Loft a smooth watertight NACA 4-digit wing/tail across spanwise stations.

    Each station dict:
      x: span coordinate (m)
      le_y: leading-edge Y coordinate (m, forward is +Y)
      le_z: leading-edge Z coordinate (m, up is +Z)
      chord: local chord (m)
      pitch_deg: nose-up local pitch/incidence/twist in degrees (+ = LE up, - = LE down)
      camber: NACA max camber fraction (e.g. 0.04 for NACA 4412, 0.0 for symmetric)
      camber_pos: max camber chordwise position (e.g. 0.40)
      thickness: max thickness fraction (e.g. 0.12)
    """
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings: List[List[bmesh.types.BMVert]] = []
    ring_xcs: List[List[float]] = []

    for st in stations:
        prof = naca4_section(st["camber"], st["camber_pos"], st["thickness"], n_half=n_half)
        chord = st["chord"]
        x = st["x"]
        le_y = st["le_y"]
        le_z = st["le_z"]
        pitch = math.radians(st.get("pitch_deg", 0.0))
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Pivot around quarter-chord (xc = 0.25) so pitch tilts LE up (+) or down (-) cleanly
        pivot_y = le_y - 0.25 * chord
        pivot_z = le_z

        ring = []
        xcs = []
        for xc, zc in prof:
            # Local coords relative to quarter-chord: +dy is forward (toward LE), +dz is up
            dy = (0.25 - xc) * chord
            dz = zc * chord
            # Positive pitch (+theta): LE (+dy) moves UP (+dz)
            ry = dy * cp - dz * sp
            rz = dy * sp + dz * cp
            ring.append(bm.verts.new((x, pivot_y + ry, pivot_z + rz)))
            xcs.append(xc)
        rings.append(ring)
        ring_xcs.append(xcs)

    n_prof = len(rings[0])
    n_st = len(rings)

    for i in range(n_st - 1):
        u0 = i / max(1, n_st - 1)
        u1 = (i + 1) / max(1, n_st - 1)
        for s in range(n_prof):
            sn = (s + 1) % n_prof
            v0 = s / n_prof
            v1 = (s + 1) / n_prof
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u0, v1)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u1, v0)
            if mat_slots is not None:
                xc_mid = 0.5 * (ring_xcs[i][s] + ring_xcs[i][sn])
                is_tip_bay = (tip_start and i <= 1) or (tip_end and i >= n_st - 3)
                if is_tip_bay:
                    f.material_index = tip_slot_idx
                elif xc_mid < le_xc_max:
                    f.material_index = le_slot_idx
                elif stripe_slot_idx is not None and stripe_xc_range[0] <= xc_mid <= stripe_xc_range[1]:
                    f.material_index = stripe_slot_idx
                else:
                    f.material_index = 0

    if cap_start:
        f0 = bm.faces.new(list(reversed(rings[0])))
        if mat_slots is not None:
            f0.material_index = tip_slot_idx if tip_start else 0
        for lp in f0.loops:
            lp[uv_layer].uv = (0.0, 0.5)
    if cap_end:
        fe = bm.faces.new(rings[-1])
        if mat_slots is not None:
            fe.material_index = tip_slot_idx if tip_end else 0
        for lp in fe.loops:
            lp[uv_layer].uv = (1.0, 0.5)

    return _finalize_bmesh(bm, name, mat, col, smooth=True, mat_slots=mat_slots)


# ---------------------------------------------------------------------------
# Sculta Hardware Importer
# ---------------------------------------------------------------------------

def import_sculta_glb(
    part_filename: str,
    instance_name: str,
    location: Sequence[float],
    rotation_deg: Sequence[float],
    scale: Sequence[float],
    mat_map: Dict[str, bpy.types.Material],
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Import a Sculta-generated .glb part, remap materials, join to a single clean mesh, and place."""
    glb_path = SCULTA_BUILD_DIR / part_filename
    if not glb_path.exists():
        raise FileNotFoundError(f"Sculta part missing: {glb_path}")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before]

    meshes = [o for o in imported if o.type == "MESH"]
    empties = [o for o in imported if o.type != "MESH"]

    # Bake world transforms of imported glTF hierarchy into mesh vertices, then join
    bm_all = bmesh.new()
    used_mats: List[bpy.types.Material] = []

    bpy.context.view_layer.update()
    for m_obj in meshes:
        mesh_data = m_obj.data
        world_m = m_obj.matrix_world.copy()
        # Map imported material slots to our unified PBR library
        local_slot_to_global: Dict[int, int] = {}
        for idx, m_orig in enumerate(mesh_data.materials):
            target = None
            if m_orig is not None:
                for key, val in mat_map.items():
                    if key in m_orig.name:
                        target = val
                        break
            if target is None:
                target = next(iter(mat_map.values()))
            if target not in used_mats:
                used_mats.append(target)
            local_slot_to_global[idx] = used_mats.index(target)

        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(mesh_data)
        bmesh.ops.transform(bm_tmp, matrix=world_m, verts=bm_tmp.verts)
        if world_m.determinant() < 0.0:
            bmesh.ops.reverse_faces(bm_tmp, faces=bm_tmp.faces)
        for f in bm_tmp.faces:
            f.material_index = local_slot_to_global.get(f.material_index, 0)
        # Copy into bm_all (preserving Sculta's exact watertight outward winding)
        vert_map = {}
        for v in bm_tmp.verts:
            vert_map[v.index] = bm_all.verts.new(v.co)
        for f in bm_tmp.faces:
            try:
                nf = bm_all.faces.new([vert_map[v.index] for v in f.verts])
                nf.material_index = f.material_index
            except ValueError:
                pass
        bm_tmp.free()

    # Clean up raw imported objects
    for o in meshes + empties:
        bpy.data.objects.remove(o, do_unlink=True)

    # Box-projected UVs by dominant local face normal (eliminates zero-area UV streaking on vertical walls)
    bm_all.normal_update()
    uv_layer = bm_all.loops.layers.uv.verify()
    for f in bm_all.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if ax >= ay and ax >= az:
                lp[uv_layer].uv = (co.y, co.z)
            elif ay >= ax and ay >= az:
                lp[uv_layer].uv = (co.x, co.z)
            else:
                lp[uv_layer].uv = (co.x, co.y)

    # Apply target placement transform directly into vertices (keeps object transform identity!)
    tr = (
        Matrix.Translation(Vector(location))
        @ Euler(tuple(math.radians(a) for a in rotation_deg), "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
    )
    bmesh.ops.transform(bm_all, matrix=tr, verts=bm_all.verts)
    # Preserve Sculta's watertight outward face winding (do NOT run recalc_face_normals on split-vertex meshes!)
    if tr.determinant() < 0.0:
        bmesh.ops.reverse_faces(bm_all, faces=bm_all.faces)

    mesh = bpy.data.meshes.new(instance_name)
    # Append material slots BEFORE bm_all.to_mesh(mesh) for strict Blender 4.5 multi-material preservation
    for m in used_mats:
        mesh.materials.append(m)
    bm_all.to_mesh(mesh)
    bm_all.free()
    mesh.update()

    obj = bpy.data.objects.new(instance_name, mesh)
    col.objects.link(obj)
    return obj


def solve_pulley_frame_and_arc(
    pt_in: Sequence[float],
    eye_anchor: Sequence[float],
    pt_out: Sequence[float],
    scale: float,
    rope_radius: float,
    *,
    prefer_vertical_z: bool = True,
    n_arc: int = 13,
    groove_radius: float = 0.039,
    groove_clearance: float = 0.0018,
    eye_offset_z: float = 0.112,
) -> Tuple[Vector, Tuple[float, float, float], List[Vector]]:
    """Orient a Sculta `renaissance_pulley` into the exact 3D rope plane and compute tangent groove arc.

    Returns (axle_center, euler_xyz_deg, arc_world_pts) where:
      - Mounting eye (local z = +eye_offset_z) sits at `eye_anchor`.
      - Local Y (axle) is perpendicular to the 3D rope plane (0 deg fleet angle -> clears iron cheeks).
      - `arc_world_pts` runs C1-tangentially from entry to exit along the hardwood sheave groove.
    """
    A = Vector(pt_in)
    eye = Vector(eye_anchor)
    B = Vector(pt_out)

    P = eye - Vector((0.0, 0.0, eye_offset_z * scale))
    ex = Vector((1.0, 0.0, 0.0))
    ey = Vector((0.0, 1.0, 0.0))
    ez = Vector((0.0, 0.0, 1.0))

    for _ in range(12):
        u1 = (A - P).normalized()
        u2 = (B - P).normalized()
        ey = u1.cross(u2)
        if ey.length < 1e-6:
            ey = Vector((0.0, 1.0, 0.0))
        else:
            ey.normalize()
        bis = u1 + u2
        if bis.length < 1e-6:
            bis = Vector((0.0, 0.0, 1.0))
        else:
            bis.normalize()
        if prefer_vertical_z:
            zp = Vector((0.0, 0.0, 1.0)) - ey * ey.z
            ez = zp.normalized() if zp.length > 0.25 else (bis if bis.z >= 0.0 else -bis)
        else:
            ez = bis if bis.z >= 0.0 else -bis
        ex = ey.cross(ez).normalized()
        if ex.cross(ey).dot(ez) < 0.0:
            ex = -ex
        P = eye - ez * (eye_offset_z * scale)

    def to_local(pt: Vector) -> Tuple[float, float, float]:
        d = pt - P
        return (d.dot(ex) / scale, d.dot(ey) / scale, d.dot(ez) / scale)

    def to_world(lx: float, ly: float, lz: float) -> Vector:
        return P + (ex * lx + ey * ly + ez * lz) * scale

    ax, _, az = to_local(A)
    bx, _, bz = to_local(B)
    rad = groove_radius + rope_radius / scale + groove_clearance
    da = math.hypot(ax, az)
    db = math.hypot(bx, bz)
    ang_a = math.atan2(az, ax)
    ang_b = math.atan2(bz, bx)
    off_a = math.acos(max(-1.0, min(1.0, rad / max(da, rad * 1.001))))
    off_b = math.acos(max(-1.0, min(1.0, rad / max(db, rad * 1.001))))
    bis_xz = (ax / da + bx / db, az / da + bz / db)

    best = None
    for sa in (-1.0, 1.0):
        ta = ang_a + sa * off_a
        txa, tza = rad * math.cos(ta), rad * math.sin(ta)
        din_x, din_z = txa - ax, tza - az
        lin = math.hypot(din_x, din_z)
        din_x, din_z = din_x / lin, din_z / lin
        for sb in (-1.0, 1.0):
            tb = ang_b + sb * off_b
            dth = (tb - ta + math.pi) % (2.0 * math.pi) - math.pi
            sgn = 1.0 if dth >= 0.0 else -1.0
            da_arc_x, da_arc_z = -math.sin(ta) * sgn, math.cos(ta) * sgn
            txb, tzb = rad * math.cos(tb), rad * math.sin(tb)
            dout_x, dout_z = bx - txb, bz - tzb
            lout = math.hypot(dout_x, dout_z)
            dout_x, dout_z = dout_x / lout, dout_z / lout
            db_arc_x, db_arc_z = -math.sin(tb) * sgn, math.cos(tb) * sgn
            c1 = (din_x * da_arc_x + din_z * da_arc_z) + (dout_x * db_arc_x + dout_z * db_arc_z)
            if c1 > 1.85:
                mid = ta + 0.5 * dth
                wrap_opp = -(math.cos(mid) * bis_xz[0] + math.sin(mid) * bis_xz[1])
                score = c1 + 0.5 * wrap_opp
                if best is None or score > best[0]:
                    best = (score, ta, dth)

    assert best is not None, f"Failed to find C1 tangent wrap for pulley at {P}"
    _, ta, dth = best
    arc_world = [
        to_world(rad * math.cos(ta + dth * (k / (n_arc - 1))), 0.0, rad * math.sin(ta + dth * (k / (n_arc - 1))))
        for k in range(n_arc)
    ]

    rot_mat = Matrix((ex, ey, ez)).transposed()
    eul = rot_mat.to_euler("XYZ")
    euler_deg = (math.degrees(eul.x), math.degrees(eul.y), math.degrees(eul.z))
    return P, euler_deg, arc_world


def align_knuckle_hinge(
    pin_pos: Sequence[float],
    tangent_outboard: Sequence[float],
    scale: float = 1.0,
) -> Tuple[Vector, Tuple[float, float, float], Tuple[Vector, Vector, Vector], Dict[str, Vector]]:
    """Compute exact world placement and unobstructed socket stops for Sculta `knuckle_hinge.glb`.

    In `knuckle_hinge.sculta`:
      - Local +X runs inboard -> outboard along the spar tangent.
      - Local +Z is the vertical hinge pin axis.
      - Hinge pin center is at local (+0.030, 0, 0).
      - Unobstructed hollow cylindrical socket bores (r_in = 0.033 m):
          * _collar_in:  x_local in [-0.180, -0.080] (clevis ears begin at -0.080)
          * _collar_out: x_local in [+0.130, +0.240] (central tang ends at +0.130)
    """
    p_pin = Vector(pin_pos)
    ex = Vector(tangent_outboard).normalized()
    up_ref = Vector((0.0, 0.0, 1.0))
    if abs(ex.dot(up_ref)) > 0.95:
        up_ref = Vector((0.0, 1.0, 0.0))
    ey = up_ref.cross(ex).normalized()
    ez = ex.cross(ey).normalized()

    rot_mat = Matrix((ex, ey, ez)).transposed()
    eul = rot_mat.to_euler("XYZ")
    euler_deg = (math.degrees(eul.x), math.degrees(eul.y), math.degrees(eul.z))
    origin = p_pin - ex * (0.030 * scale)

    sockets = {
        "in_mouth": origin + ex * (-0.185 * scale),
        "in_stop": origin + ex * (-0.088 * scale),
        "out_stop": origin + ex * (0.138 * scale),
        "out_mouth": origin + ex * (0.245 * scale),
        "pin_top": p_pin + ez * (0.050 * scale),
        "pin_bot": p_pin - ez * (0.050 * scale),
    }
    return origin, euler_deg, (ex, ey, ez), sockets


# ---------------------------------------------------------------------------
# Validation & GLB Export
# ---------------------------------------------------------------------------

def compute_scene_metrics(objs: Sequence[bpy.types.Object], wing_objs: Sequence[bpy.types.Object]) -> dict:
    """Compute bounding box, triangle count, and projected XY wing planform area (Blender Z-up)."""
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    total_tris = 0
    total_verts = 0

    for obj in objs:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        total_tris += len(mesh.loop_triangles)
        total_verts += len(mesh.vertices)
        for v in mesh.vertices:
            co = obj.matrix_world @ v.co
            mins.x = min(mins.x, co.x)
            mins.y = min(mins.y, co.y)
            mins.z = min(mins.z, co.z)
            maxs.x = max(maxs.x, co.x)
            maxs.y = max(maxs.y, co.y)
            maxs.z = max(maxs.z, co.z)

    # Projected planform area (top-facing triangles only, so double-sided membrane counts once)
    proj_area = 0.0
    for obj in wing_objs:
        mesh = obj.data
        mesh.calc_loop_triangles()
        verts = mesh.vertices
        for tri in mesh.loop_triangles:
            if tri.normal.z > 0.05:
                v0 = obj.matrix_world @ verts[tri.vertices[0]].co
                v1 = obj.matrix_world @ verts[tri.vertices[1]].co
                v2 = obj.matrix_world @ verts[tri.vertices[2]].co
                # 2D XY triangle area
                a = 0.5 * abs((v1.x - v0.x) * (v2.y - v0.y) - (v2.x - v0.x) * (v1.y - v0.y))
                proj_area += a

    size = maxs - mins
    return {
        "objects": len(objs),
        "vertices": total_verts,
        "triangles": total_tris,
        "blender_bbox_min": [round(mins.x, 4), round(mins.y, 4), round(mins.z, 4)],
        "blender_bbox_max": [round(maxs.x, 4), round(maxs.y, 4), round(maxs.z, 4)],
        "gltf_bbox_min": [round(mins.x, 4), round(mins.z, 4), round(-maxs.y, 4)],
        "gltf_bbox_max": [round(maxs.x, 4), round(maxs.z, 4), round(-mins.y, 4)],
        "span_x_m": round(size.x, 4),
        "length_y_m": round(size.y, 4),
        "height_z_m": round(size.z, 4),
        "wing_planform_area_m2": round(proj_area, 3),
    }


CANONICAL_NODE_GROUPS = ("sol_kanat", "sag_kanat", "govde", "kuyruk", "manken")


def export_model_glb(
    filepath: Path,
    objs: Sequence[bpy.types.Object],
    groups: Optional[Dict[str, Sequence[bpy.types.Object]]] = None,
) -> None:
    """Apply transforms cleanly and export selected meshes (optionally under 5 canonical group nodes) to Three.js Y-up GLB."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")

    # Apply rotation & scale cleanly on all mesh objects first (world transforms remain identity!)
    mesh_objs = [o for o in objs if o.type == "MESH"]
    for obj in mesh_objs:
        obj.select_set(True)
    if mesh_objs:
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    export_list: List[bpy.types.Object] = []
    if groups is not None:
        # Ensure all 5 canonical groups exist as clean identity Empty nodes (even empty `kuyruk` on tailless models)
        col_groups = ensure_collection("COL_ExportGroups")
        assigned = set()
        for gname in CANONICAL_NODE_GROUPS:
            g_empty = bpy.data.objects.new(gname, None)
            g_empty.empty_display_type = "PLAIN_AXES"
            g_empty.empty_display_size = 0.25
            g_empty.location = (0.0, 0.0, 0.0)
            g_empty.rotation_euler = (0.0, 0.0, 0.0)
            g_empty.scale = (1.0, 1.0, 1.0)
            col_groups.objects.link(g_empty)
            export_list.append(g_empty)
            for child in groups.get(gname, []):
                if child in assigned:
                    raise ValueError(f"Object {child.name} assigned to multiple export groups!")
                child.parent = g_empty
                child.matrix_parent_inverse = Matrix.Identity(4)
                export_list.append(child)
                assigned.add(child)
        missing = [o.name for o in mesh_objs if o not in assigned]
        if missing:
            raise ValueError(f"Unassigned mesh objects missing from 5-node groups: {missing}")
    else:
        export_list = list(objs)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_list:
        obj.select_set(True)
    if export_list:
        bpy.context.view_layer.objects.active = export_list[0]

    bpy.ops.export_scene.gltf(
        filepath=str(filepath),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_lights=False,
        export_cameras=False,
    )
