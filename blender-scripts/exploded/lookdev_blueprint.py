"""AERTAS Blueprint Dark Studio + Warm Parchment Accent Lookdev & FX Library (Faz 3B.2).

Blender 4.5.18 LTS · Cycles CUDA (GTX 1080 Ti) · AgX - Medium High Contrast.
Provides:
  - Cycles CUDA GPU configuration with persistent data & measured adaptive sampling
  - Deep AERTAS Blueprint obsidian (#0D0C1A) studio cyclorama with procedural engineering grid
  - Multi-mood 3-point + cockpit bounce lighting (Warm Parchment <-> AERTAS Indigo/Gold)
  - Non-destructive Object-Color shader wrapper (`Object Info` -> Alpha / spatial unfurl / gold edge)
  - Thin golden coaxial engineering guide lines, lock-in socket rings & Blueprint Caliper-Laser scan plane
"""

from __future__ import annotations

import math
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bpy
from mathutils import Euler, Matrix, Vector

sys.dont_write_bytecode = True

# AERTAS Brand Palette (sRGB -> approximate scene-linear helpers)
def srgb_to_linear(hex_str: str) -> Tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    out = []
    for c in vals:
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


COL_OBSIDIAN = srgb_to_linear("#0D0C1A")
COL_SLATE = srgb_to_linear("#1A1936")
COL_VIOLET = srgb_to_linear("#5B5CE6")
COL_LILAC = srgb_to_linear("#B1ABE1")
COL_GOLD = srgb_to_linear("#F5C400")
COL_PARCHMENT = srgb_to_linear("#F2E6CE")
COL_PAPER = srgb_to_linear("#F6F5FF")


def get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(col)
    return col


def link_exclusively(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def setup_cycles_cuda(
    samples: int = 36,
    res_x: int = 1920,
    res_y: int = 1080,
    fps: int = 30,
    adaptive_threshold: float = 0.025,
    exposure: float = 0.12,
    use_motion_blur: bool = True,
    shutter: float = 0.28,
) -> bool:
    """Configure Blender 4.5 Cycles CUDA on GTX 1080 Ti with AgX & clean temporal settings."""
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
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = adaptive_threshold
    sc.cycles.adaptive_min_samples = max(8, samples // 3)
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(sc.cycles, "denoising_prefilter"):
        sc.cycles.denoising_prefilter = "FAST"
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = True
    # Sabit olmayan ama tekrarlanabilir tohum; ince detaylarda tutarlı gürültü azaltımı
    sc.cycles.use_animated_seed = True

    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 12
    sc.cycles.sample_clamp_direct = 10.0
    sc.cycles.sample_clamp_indirect = 5.0

    sc.render.use_persistent_data = True
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.fps = fps
    sc.render.fps_base = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.use_motion_blur = use_motion_blur
    sc.render.motion_blur_shutter = shutter

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    sc.view_settings.exposure = exposure
    sc.view_settings.gamma = 1.0
    return gpu_found


def setup_blueprint_world(
    bg_strength: float = 0.28,
    warm_tint: float = 0.0,
) -> Dict[str, bpy.types.Node]:
    """Deep AERTAS Blueprint dark obsidian world with subtle vertical dome gradient.

    Returns key shader nodes (`bg_color_node`, `bg_node`) so lighting mood can animate smoothly
    (e.g. Warm Parchment amber ambient <-> Blueprint Obsidian/Indigo in Clip 3).
    """
    sc = bpy.context.scene
    world = bpy.data.worlds.new("AERTAS_BlueprintWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (620, 0)

    # Kamera için koyu Blueprint gökyüzü, diffüz/yansıma için yumuşak stüdyo çevresi
    lp = nt.nodes.new("ShaderNodeLightPath")
    lp.location = (120, 260)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-700, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-500, 0)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Z yüksekliğine göre derin uzaydan hafif gece arduvazına yumuşak geçiş
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-280, 60)
    ramp.color_ramp.elements[0].position = 0.15
    ramp.color_ramp.elements[0].color = (*COL_OBSIDIAN, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    # Üst kubbede çok hafif lacivert-arduvaz nefes alanı (zifiri siyah değil)
    ramp.color_ramp.elements[1].color = (0.014, 0.015, 0.036, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])

    # Sıcak parşömen vurgu geçişi için karıştırıcı (warm_tint: 0.0 Blueprint -> 1.0 Sıcak Parşömen vurgulu)
    mix_cam = nt.nodes.new("ShaderNodeMix")
    mix_cam.data_type = "RGBA"
    mix_cam.location = (-20, 60)
    mix_cam.inputs["Factor"].default_value = warm_tint
    nt.links.new(ramp.outputs["Color"], mix_cam.inputs["A"])
    # Sıcak parşömen vurgusunda bile derin stüdyo karanlığı korunur (koyu sıcak kahve-gece tonu)
    mix_cam.inputs["B"].default_value = (0.032, 0.022, 0.016, 1.0)

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.location = (220, 80)
    bg_cam.inputs["Strength"].default_value = 0.88
    nt.links.new(mix_cam.outputs["Result"], bg_cam.inputs["Color"])

    # Nesneleri saran yumuşak çevre dolgu (metaller ve karbon dokusu siyah delik olmasın)
    mix_env = nt.nodes.new("ShaderNodeMix")
    mix_env.data_type = "RGBA"
    mix_env.location = (-20, -140)
    mix_env.inputs["Factor"].default_value = warm_tint
    mix_env.inputs["A"].default_value = (0.085, 0.095, 0.18, 1.0)  # Blueprint indigo ambient
    mix_env.inputs["B"].default_value = (0.16, 0.13, 0.095, 1.0)   # Warm parchment studio ambient

    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.location = (220, -140)
    bg_env.inputs["Strength"].default_value = bg_strength
    nt.links.new(mix_env.outputs["Result"], bg_env.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (430, 0)
    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return {
        "world": world,
        "mix_cam": mix_cam,
        "mix_env": mix_env,
        "bg_env": bg_env,
        "bg_cam": bg_cam,
    }


def build_blueprint_floor(
    z_level: float = -1.68,
    size: float = 54.0,
    grid_minor: float = 0.50,
    grid_major: float = 2.00,
    fade_radius: float = 11.5,
    col: Optional[bpy.types.Collection] = None,
) -> Tuple[bpy.types.Object, bpy.types.Material]:
    """Create sleek dark obsidian studio floor with subtle procedural AERTAS Blueprint grid & compass rings."""
    stage_col = col or get_or_create_collection("LOOKDEV_STAGE")
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, z_level))
    floor = bpy.context.active_object
    floor.name = "AERTAS_BlueprintFloor"
    link_exclusively(floor, stage_col)

    mat = bpy.data.materials.new("MAT_AERTAS_BlueprintFloor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (1180, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (820, 0)
    bsdf.inputs["Base Color"].default_value = (0.010, 0.010, 0.022, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.58
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Dünya uzayı koordinatları ile keskin 0.5m / 2.0m teknik ızgara + radyal pusula halkaları
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1080, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-880, 0)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Merkeze uzaklık r = sqrt(x^2 + y^2) (smooth radial fade -> kenarlarda sonsuz karanlık)
    x2 = nt.nodes.new("ShaderNodeMath")
    x2.operation = "MULTIPLY"
    nt.links.new(sep.outputs["X"], x2.inputs[0])
    nt.links.new(sep.outputs["X"], x2.inputs[1])

    y2 = nt.nodes.new("ShaderNodeMath")
    y2.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Y"], y2.inputs[0])
    nt.links.new(sep.outputs["Y"], y2.inputs[1])

    r2 = nt.nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    nt.links.new(x2.outputs["Value"], r2.inputs[0])
    nt.links.new(y2.outputs["Value"], r2.inputs[1])

    r_dist = nt.nodes.new("ShaderNodeMath")
    r_dist.operation = "SQRT"
    nt.links.new(r2.outputs["Value"], r_dist.inputs[0])

    fade_map = nt.nodes.new("ShaderNodeMapRange")
    fade_map.clamp = True
    fade_map.interpolation_type = "SMOOTHSTEP"
    fade_map.inputs["From Min"].default_value = fade_radius * 0.25
    fade_map.inputs["From Max"].default_value = fade_radius
    fade_map.inputs["To Min"].default_value = 1.0
    fade_map.inputs["To Max"].default_value = 0.0
    nt.links.new(r_dist.outputs["Value"], fade_map.inputs["Value"])

    def _grid_mask(spacing: float, half_width: float) -> bpy.types.NodeSocket:
        def _axis_line(src_sock):
            div = nt.nodes.new("ShaderNodeMath")
            div.operation = "DIVIDE"
            nt.links.new(src_sock, div.inputs[0])
            div.inputs[1].default_value = spacing

            rnd = nt.nodes.new("ShaderNodeMath")
            rnd.operation = "ROUND"
            nt.links.new(div.outputs["Value"], rnd.inputs[0])

            diff = nt.nodes.new("ShaderNodeMath")
            diff.operation = "SUBTRACT"
            nt.links.new(div.outputs["Value"], diff.inputs[0])
            nt.links.new(rnd.outputs["Value"], diff.inputs[1])

            ab = nt.nodes.new("ShaderNodeMath")
            ab.operation = "ABSOLUTE"
            nt.links.new(diff.outputs["Value"], ab.inputs[0])

            m = nt.nodes.new("ShaderNodeMapRange")
            m.clamp = True
            m.inputs["From Min"].default_value = 0.0
            m.inputs["From Max"].default_value = half_width / spacing
            m.inputs["To Min"].default_value = 1.0
            m.inputs["To Max"].default_value = 0.0
            nt.links.new(ab.outputs["Value"], m.inputs["Value"])
            return m.outputs["Result"]

        mx = _axis_line(sep.outputs["X"])
        my = _axis_line(sep.outputs["Y"])
        comb = nt.nodes.new("ShaderNodeMath")
        comb.operation = "MAXIMUM"
        nt.links.new(mx, comb.inputs[0])
        nt.links.new(my, comb.inputs[1])
        return comb.outputs["Value"]

    minor_m = _grid_mask(grid_minor, 0.008)
    major_m = _grid_mask(grid_major, 0.015)

    # Merkez X=0 / Y=0 altın kumpas eksen çizgileri (ince ve saygın)
    def _zero_axis(src_sock, width: float):
        ab = nt.nodes.new("ShaderNodeMath")
        ab.operation = "ABSOLUTE"
        nt.links.new(src_sock, ab.inputs[0])
        m = nt.nodes.new("ShaderNodeMapRange")
        m.clamp = True
        m.inputs["From Min"].default_value = 0.0
        m.inputs["From Max"].default_value = width
        m.inputs["To Min"].default_value = 1.0
        m.inputs["To Max"].default_value = 0.0
        nt.links.new(ab.outputs["Value"], m.inputs["Value"])
        return m.outputs["Result"]

    axis_x = _zero_axis(sep.outputs["X"], 0.014)
    axis_y = _zero_axis(sep.outputs["Y"], 0.014)
    axis_cross = nt.nodes.new("ShaderNodeMath")
    axis_cross.operation = "MAXIMUM"
    nt.links.new(axis_x, axis_cross.inputs[0])
    nt.links.new(axis_y, axis_cross.inputs[1])

    # Konsantrik Blueprint yörünge halkaları (r = 3.0m, 6.0m)
    def _ring_mask(rad: float, width: float):
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        nt.links.new(r_dist.outputs["Value"], sub.inputs[0])
        sub.inputs[1].default_value = rad
        ab = nt.nodes.new("ShaderNodeMath")
        ab.operation = "ABSOLUTE"
        nt.links.new(sub.outputs["Value"], ab.inputs[0])
        m = nt.nodes.new("ShaderNodeMapRange")
        m.clamp = True
        m.inputs["From Min"].default_value = 0.0
        m.inputs["From Max"].default_value = width
        m.inputs["To Min"].default_value = 1.0
        m.inputs["To Max"].default_value = 0.0
        nt.links.new(ab.outputs["Value"], m.inputs["Value"])
        return m.outputs["Result"]

    ring_1 = _ring_mask(3.0, 0.014)
    ring_2 = _ring_mask(6.0, 0.018)
    rings = nt.nodes.new("ShaderNodeMath")
    rings.operation = "MAXIMUM"
    nt.links.new(ring_1, rings.inputs[0])
    nt.links.new(ring_2, rings.inputs[1])

    # Altın kumpas maskesi (eksen + halkalar) vs Mor/Leylak teknik ızgara
    gold_mask = nt.nodes.new("ShaderNodeMath")
    gold_mask.operation = "MAXIMUM"
    nt.links.new(axis_cross.outputs["Value"], gold_mask.inputs[0])
    nt.links.new(rings.outputs["Value"], gold_mask.inputs[1])

    # Ağırlıklandırılmış ızgara yoğunluğu
    minor_scaled = nt.nodes.new("ShaderNodeMath")
    minor_scaled.operation = "MULTIPLY"
    nt.links.new(minor_m, minor_scaled.inputs[0])
    minor_scaled.inputs[1].default_value = 0.16

    major_scaled = nt.nodes.new("ShaderNodeMath")
    major_scaled.operation = "MULTIPLY"
    nt.links.new(major_m, major_scaled.inputs[0])
    major_scaled.inputs[1].default_value = 0.48

    grid_sum = nt.nodes.new("ShaderNodeMath")
    grid_sum.operation = "MAXIMUM"
    nt.links.new(minor_scaled.outputs["Value"], grid_sum.inputs[0])
    nt.links.new(major_scaled.outputs["Value"], grid_sum.inputs[1])

    # Çizgi rengi: Mor/Leylak ızgara + Altın merkez eksen/halkalar
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    nt.links.new(gold_mask.outputs["Value"], col_mix.inputs["Factor"])
    col_mix.inputs["A"].default_value = (*COL_VIOLET, 1.0)
    col_mix.inputs["B"].default_value = (*COL_GOLD, 1.0)

    total_mask = nt.nodes.new("ShaderNodeMath")
    total_mask.operation = "MAXIMUM"
    nt.links.new(grid_sum.outputs["Value"], total_mask.inputs[0])
    nt.links.new(gold_mask.outputs["Value"], total_mask.inputs[1])

    faded_mask = nt.nodes.new("ShaderNodeMath")
    faded_mask.operation = "MULTIPLY"
    nt.links.new(total_mask.outputs["Value"], faded_mask.inputs[0])
    nt.links.new(fade_map.outputs["Result"], faded_mask.inputs[1])

    em_strength = nt.nodes.new("ShaderNodeMath")
    em_strength.operation = "MULTIPLY"
    nt.links.new(faded_mask.outputs["Value"], em_strength.inputs[0])
    em_strength.inputs[1].default_value = 0.72

    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Emission Color"])
    nt.links.new(em_strength.outputs["Value"], bsdf.inputs["Emission Strength"])

    # Dış kenarda ufuk çizgisini tamamen silmek için yumuşak şeffaf radyal solma
    floor_alpha = nt.nodes.new("ShaderNodeMapRange")
    floor_alpha.clamp = True
    floor_alpha.interpolation_type = "SMOOTHSTEP"
    floor_alpha.inputs["From Min"].default_value = fade_radius * 0.85
    floor_alpha.inputs["From Max"].default_value = fade_radius * 1.45
    floor_alpha.inputs["To Min"].default_value = 1.0
    floor_alpha.inputs["To Max"].default_value = 0.0
    nt.links.new(r_dist.outputs["Value"], floor_alpha.inputs["Value"])

    tr_floor = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr_floor.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix_floor = nt.nodes.new("ShaderNodeMixShader")
    mix_floor.location = (1010, 0)
    nt.links.new(floor_alpha.outputs["Result"], mix_floor.inputs["Fac"])
    nt.links.new(tr_floor.outputs["BSDF"], mix_floor.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_floor.inputs[2])
    nt.links.new(mix_floor.outputs["Shader"], out.inputs["Surface"])

    floor.data.materials.append(mat)
    return floor, mat


def setup_cinema_lights(
    center: Vector = Vector((0.0, 0.0, 0.0)),
    radius: float = 5.5,
    mood: str = "parchment_blueprint",
    col: Optional[bpy.types.Collection] = None,
) -> Dict[str, bpy.types.Object]:
    """Build disciplined 5-light cinema rig (Key, Blueprint Fill, Gold Rim, Back Rim, Cockpit Bounce).

    Fill and under-bounce lights are invisible to camera & glossy rays (`three-d-lookdev` pitfall guard)
    so glossy copper/carbon surfaces never reflect fake colored discs.
    """
    lcol = col or get_or_create_collection("LOOKDEV_LIGHTS")
    r = max(radius, 3.0)
    scale_e = (r / 4.2) ** 2

    def _add_area(
        name: str,
        loc: Tuple[float, float, float],
        target: Vector,
        energy: float,
        size: float,
        color: Tuple[float, float, float],
        glossy_vis: bool = True,
        shape: str = "RECTANGLE",
        size_y: Optional[float] = None,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.shape = shape
        ldata.size = size
        if shape == "RECTANGLE" and size_y is not None:
            ldata.size_y = size_y
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lcol.objects.link(lobj)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (target - lobj.location).to_track_quat("-Z", "Y").to_euler()
        lobj.visible_camera = False
        lobj.visible_glossy = glossy_vis
        return lobj

    if mood == "parchment_blueprint":
        key_col = (1.00, 0.91, 0.76)
        fill_col = (0.58, 0.65, 1.00)
        rim_col = (1.00, 0.84, 0.48)
        back_col = (0.64, 0.68, 1.00)
        key_e, fill_e, rim_e, back_e, bounce_e = 540.0, 210.0, 340.0, 220.0, 145.0
    elif mood == "walnut_copper":
        # 1487 koyu ceviz ve kızıl bakır için sıcak vurgu + belirgin kenar ayrımı
        key_col = (1.00, 0.92, 0.80)
        fill_col = (0.62, 0.68, 1.00)
        rim_col = (1.00, 0.76, 0.45)
        back_col = (0.70, 0.74, 1.00)
        key_e, fill_e, rim_e, back_e, bounce_e = 620.0, 250.0, 390.0, 260.0, 185.0
    elif mood == "carbon_blueprint":
        # 2026 mat siyah karbon + altın/mor şerit için yüksek kontrastlı stüdyo kenar ışığı
        key_col = (0.96, 0.96, 1.00)
        fill_col = (0.48, 0.54, 1.00)
        rim_col = (1.00, 0.86, 0.36)
        back_col = (0.55, 0.60, 1.00)
        key_e, fill_e, rim_e, back_e, bounce_e = 590.0, 240.0, 420.0, 320.0, 190.0
    elif mood == "guard_portrait":
        # Klip 4 Kale Muhafızı: Flow/NB3 için nötr-sıcak yüksek doğruluklu müze portre ışığı
        key_col = (1.00, 0.95, 0.88)
        fill_col = (0.80, 0.86, 1.00)
        rim_col = (1.00, 0.88, 0.62)
        back_col = (0.68, 0.72, 1.00)
        key_e, fill_e, rim_e, back_e, bounce_e = 260.0, 130.0, 210.0, 140.0, 70.0
    else:
        raise ValueError(f"Unknown mood: {mood}")

    lights = {
        "key": _add_area(
            "LGT_HeroKey",
            (center.x + 1.35 * r, center.y + 1.40 * r, center.z + 1.45 * r),
            center,
            key_e * scale_e,
            r * 0.95,
            key_col,
            glossy_vis=True,
            size_y=r * 0.65,
        ),
        "fill": _add_area(
            "LGT_BlueprintFill",
            (center.x - 1.55 * r, center.y + 0.85 * r, center.z + 0.85 * r),
            center,
            fill_e * scale_e,
            r * 1.45,
            fill_col,
            glossy_vis=False,
            size_y=r * 0.95,
        ),
        "rim": _add_area(
            "LGT_GoldRim",
            (center.x - 0.85 * r, center.y - 1.75 * r, center.z + 1.25 * r),
            center,
            rim_e * scale_e,
            r * 1.10,
            rim_col,
            glossy_vis=True,
            size_y=r * 0.45,
        ),
        "back": _add_area(
            "LGT_IndigoBackRim",
            (center.x + 0.95 * r, center.y - 1.65 * r, center.z + 1.05 * r),
            center,
            back_e * scale_e,
            r * 1.15,
            back_col,
            glossy_vis=True,
            size_y=r * 0.50,
        ),
        "bounce": _add_area(
            "LGT_CockpitBounce",
            (center.x + 0.25 * r, center.y + 0.65 * r, center.z - 1.10 * r),
            center + Vector((0.0, 0.0, -0.35)),
            bounce_e * scale_e,
            r * 1.30,
            (0.95, 0.94, 0.98),
            glossy_vis=False,
            size_y=r * 1.10,
        ),
    }
    if mood != "guard_portrait":
        # Kanat altındaki Kale Muhafızı, deri eldiven ve tulum için yumuşak ön-alt kokpit dolgu ışığı
        lights["cockpit_front"] = _add_area(
            "LGT_CockpitFrontFill",
            (center.x + 1.55, center.y + 2.85, center.z - 0.35),
            center + Vector((0.0, -0.10, -0.55)),
            135.0,
            1.8,
            (1.00, 0.96, 0.90),
            glossy_vis=False,
            size_y=1.4,
        )
    return lights


def wrap_materials_for_fx(
    objs: Iterable[bpy.types.Object],
    max_span_x: float = 5.9,
) -> int:
    """Non-destructively wrap every material used by `objs` with Object-Color FX controls.

    Uses Blender Cycles native `ShaderNodeObjectInfo`:
      - `obj.color[3]` (Alpha): master opacity [0..1] (default 1.0 -> pure untouched PBR)
      - `obj.color[0]` (R): spatial unfurl/peel front u in [0..1], mapped along |world.X| / max_span_x
      - `obj.color[1]` (G): subtle gold highlight strength [0..1] (default 0.0)
      - `obj.color[2]` (B): mode (<0.25 solid alpha; 0.25..0.75 root->tip unfurl; >0.75 tip->root peel)

    When `obj.color == (1.0, 0.0, 0.0, 1.0)` (resting state), output is mathematically 100% original BSDF!
    """
    seen_mats = set()
    wrapped = 0
    for obj in objs:
        if obj.type != "MESH":
            continue
        # Başlangıçta temiz dinlenme durumu (tam opak, sıfır parıltı)
        obj.color = (1.0, 0.0, 0.0, 1.0)
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat in seen_mats:
                continue
            seen_mats.add(mat)
            if not mat.use_nodes or mat.node_tree is None:
                continue
            nt = mat.node_tree
            if nt.nodes.get("AERTAS_FX_WRAPPER") is not None:
                continue
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
            if out is None:
                out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out is None or not out.inputs["Surface"].is_linked:
                continue

            orig_link = out.inputs["Surface"].links[0]
            orig_sock = orig_link.from_socket
            nt.links.remove(orig_link)

            # Object Info -> Color (R=front, G=gold_pulse, B=mode) & Alpha (opacity)
            oi = nt.nodes.new("ShaderNodeObjectInfo")
            oi.name = "AERTAS_FX_WRAPPER"
            oi.location = (out.location.x - 900, out.location.y - 360)

            sep_c = nt.nodes.new("ShaderNodeSeparateColor")
            sep_c.location = (out.location.x - 700, out.location.y - 320)
            nt.links.new(oi.outputs["Color"], sep_c.inputs["Color"])

            # Dünya |X| / max_span_x normalli kanat açıklık koordinatı
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            geom.location = (out.location.x - 900, out.location.y - 560)
            sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
            sep_p.location = (out.location.x - 700, out.location.y - 560)
            nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])

            abs_x = nt.nodes.new("ShaderNodeMath")
            abs_x.operation = "ABSOLUTE"
            abs_x.location = (out.location.x - 520, out.location.y - 560)
            nt.links.new(sep_p.outputs["X"], abs_x.inputs[0])

            norm_x = nt.nodes.new("ShaderNodeMath")
            norm_x.operation = "DIVIDE"
            norm_x.location = (out.location.x - 360, out.location.y - 560)
            nt.links.new(abs_x.outputs["Value"], norm_x.inputs[0])
            norm_x.inputs[1].default_value = max(max_span_x, 0.5)

            # Spatial mask for root->tip unfurl (mode ~ 0.5): visible where norm_x <= R
            # diff_in = R - norm_x; smooth over 0.045 band
            diff_in = nt.nodes.new("ShaderNodeMath")
            diff_in.operation = "SUBTRACT"
            nt.links.new(sep_c.outputs["Red"], diff_in.inputs[0])
            nt.links.new(norm_x.outputs["Value"], diff_in.inputs[1])

            mask_unfurl = nt.nodes.new("ShaderNodeMapRange")
            mask_unfurl.clamp = True
            mask_unfurl.inputs["From Min"].default_value = -0.025
            mask_unfurl.inputs["From Max"].default_value = 0.035
            mask_unfurl.inputs["To Min"].default_value = 0.0
            mask_unfurl.inputs["To Max"].default_value = 1.0
            nt.links.new(diff_in.outputs["Value"], mask_unfurl.inputs["Value"])

            # Spatial mask for tip->root peel (mode ~ 1.0): visible where norm_x <= R (as R drops 1.05 -> -0.05!)
            # Same mathematical formula! When R moves 0->1.05 it unfurls root->tip; when R moves 1.05->-0.05 it peels tip->root!
            # Select between solid (1.0) when B < 0.25 vs spatial mask when B >= 0.25
            use_spatial = nt.nodes.new("ShaderNodeMath")
            use_spatial.operation = "GREATER_THAN"
            nt.links.new(sep_c.outputs["Blue"], use_spatial.inputs[0])
            use_spatial.inputs[1].default_value = 0.25

            spatial_sel = nt.nodes.new("ShaderNodeMix")
            spatial_sel.data_type = "FLOAT"
            nt.links.new(use_spatial.outputs["Value"], spatial_sel.inputs["Factor"])
            spatial_sel.inputs["A"].default_value = 1.0
            nt.links.new(mask_unfurl.outputs["Result"], spatial_sel.inputs["B"])

            # Final opacity = Alpha * spatial_sel
            final_alpha = nt.nodes.new("ShaderNodeMath")
            final_alpha.operation = "MULTIPLY"
            final_alpha.use_clamp = True
            nt.links.new(oi.outputs["Alpha"], final_alpha.inputs[0])
            nt.links.new(spatial_sel.outputs["Result"], final_alpha.inputs[1])

            # İnce altın kenar parıltısı: sadece spatial aktifken kenarda veya G > 0 iken!
            abs_edge = nt.nodes.new("ShaderNodeMath")
            abs_edge.operation = "ABSOLUTE"
            nt.links.new(diff_in.outputs["Value"], abs_edge.inputs[0])

            edge_band = nt.nodes.new("ShaderNodeMapRange")
            edge_band.clamp = True
            edge_band.inputs["From Min"].default_value = 0.0
            edge_band.inputs["From Max"].default_value = 0.032
            edge_band.inputs["To Min"].default_value = 1.0
            edge_band.inputs["To Max"].default_value = 0.0
            nt.links.new(abs_edge.outputs["Value"], edge_band.inputs["Value"])

            edge_active = nt.nodes.new("ShaderNodeMath")
            edge_active.operation = "MULTIPLY"
            nt.links.new(edge_band.outputs["Result"], edge_active.inputs[0])
            nt.links.new(use_spatial.outputs["Value"], edge_active.inputs[1])

            # Kenar parıltısı sadece R in (0.01, 0.99) iken görünür; 1.05 dinlenmede sıfırdır!
            glow_amt = nt.nodes.new("ShaderNodeMath")
            glow_amt.operation = "ADD"
            glow_amt.use_clamp = True
            nt.links.new(edge_active.outputs["Value"], glow_amt.inputs[0])
            nt.links.new(sep_c.outputs["Green"], glow_amt.inputs[1])

            glow_scaled = nt.nodes.new("ShaderNodeMath")
            glow_scaled.operation = "MULTIPLY"
            nt.links.new(glow_amt.outputs["Value"], glow_scaled.inputs[0])
            glow_scaled.inputs[1].default_value = 0.65

            gold_em = nt.nodes.new("ShaderNodeEmission")
            gold_em.inputs["Color"].default_value = (*COL_GOLD, 1.0)
            gold_em.inputs["Strength"].default_value = 3.2

            add_glow = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(glow_scaled.outputs["Value"], add_glow.inputs["Fac"])
            nt.links.new(orig_sock, add_glow.inputs[1])
            nt.links.new(gold_em.outputs["Emission"], add_glow.inputs[2])

            transp = nt.nodes.new("ShaderNodeBsdfTransparent")
            transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

            mix_alpha = nt.nodes.new("ShaderNodeMixShader")
            mix_alpha.location = (out.location.x - 160, out.location.y)
            nt.links.new(final_alpha.outputs["Value"], mix_alpha.inputs["Fac"])
            nt.links.new(transp.outputs["BSDF"], mix_alpha.inputs[1])
            nt.links.new(add_glow.outputs["Shader"], mix_alpha.inputs[2])

            nt.links.new(mix_alpha.outputs["Shader"], out.inputs["Surface"])
            wrapped += 1
    return wrapped


def _get_or_create_guide_material(name: str, color_lin: Tuple[float, float, float], strength: float = 3.4) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color_lin, 1.0)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(oi.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _set_visibility_range(obj: bpy.types.Object, f_on: int, f_off: int) -> None:
    """Keyframe hide_render and hide_viewport cleanly with CONSTANT interpolation."""
    obj.hide_render = True
    obj.hide_viewport = True
    obj.keyframe_insert("hide_render", frame=max(0, f_on - 1))
    obj.keyframe_insert("hide_viewport", frame=max(0, f_on - 1))
    obj.hide_render = False
    obj.hide_viewport = False
    obj.keyframe_insert("hide_render", frame=f_on)
    obj.keyframe_insert("hide_viewport", frame=f_on)
    obj.hide_render = True
    obj.hide_viewport = True
    obj.keyframe_insert("hide_render", frame=f_off + 1)
    obj.keyframe_insert("hide_viewport", frame=f_off + 1)
    if obj.animation_data and obj.animation_data.action:
        for fc in obj.animation_data.action.fcurves:
            if fc.data_path in ("hide_render", "hide_viewport"):
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"


def create_guide_line(
    name: str,
    p_start: Vector,
    p_target: Vector,
    f_start: int,
    f_end: int,
    radius: float = 0.0018,
    color_lin: Tuple[float, float, float] = COL_GOLD,
    strength: float = 2.8,
    col: Optional[bpy.types.Collection] = None,
) -> Optional[bpy.types.Object]:
    """Create thin golden engineering axis guide line connecting exploded start -> target socket.

    Shrinks coaxially into `p_target` as the part closes distance, then vanishes cleanly on lock-in.
    """
    vec = p_start - p_target
    length = vec.length
    if length < 0.04:
        return None
    gcol = col or get_or_create_collection("FX_GUIDES")

    # Birim uzunluklu silindir (z in [0, 1]), pivotu p_target noktasında!
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=radius, depth=1.0, location=(0.0, 0.0, 0.5))
    rod = bpy.context.active_object
    rod.name = name
    # Vertex'leri Z in [0, 1] aralığına kaydır, pivot tam p_target'ta kalsın
    for v in rod.data.vertices:
        v.co.z += 0.5
    rod.data.update()
    link_exclusively(rod, gcol)
    rod.visible_shadow = False

    mat = _get_or_create_guide_material("MAT_FX_GoldGuide", color_lin, strength=strength)
    rod.data.materials.append(mat)

    rod.location = p_target.copy()
    rod.rotation_mode = "QUATERNION"
    rod.rotation_quaternion = vec.normalized().to_track_quat("Z", "Y")
    rod.color = (1.0, 0.0, 0.0, 0.0)

    f_appear = max(1, f_start - 3)
    f_peak = min(f_end - 2, f_start + 3)

    _set_visibility_range(rod, f_appear, f_end + 3)

    # Kılavuz çizgisi parça gelirken hedefe doğru büzülür
    rod.scale = (1.0, 1.0, length)
    rod.keyframe_insert("scale", frame=f_appear)
    rod.keyframe_insert("scale", frame=f_start)
    rod.scale = (1.0, 1.0, length * 0.42)
    rod.keyframe_insert("scale", frame=int((f_start + f_end) * 0.52))
    rod.scale = (1.0, 1.0, 0.005)
    rod.keyframe_insert("scale", frame=f_end)

    rod.color = (1.0, 0.0, 0.0, 0.0)
    rod.keyframe_insert("color", index=3, frame=f_appear)
    rod.color = (1.0, 0.0, 0.0, 0.62)
    rod.keyframe_insert("color", index=3, frame=f_peak)
    rod.color = (1.0, 0.0, 0.0, 0.48)
    rod.keyframe_insert("color", index=3, frame=max(f_peak + 1, f_end - 4))
    rod.color = (1.0, 0.0, 0.0, 0.0)
    rod.keyframe_insert("color", index=3, frame=f_end + 2)
    return rod


def create_lock_ring(
    name: str,
    center: Vector,
    axis: Vector,
    f_lock: int,
    major_radius: float = 0.095,
    minor_radius: float = 0.0018,
    duration: int = 10,
    color_lin: Tuple[float, float, float] = COL_GOLD,
    col: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    """Subtle precision golden ring pulse at exact mechanical socket/bolt lock-in frame."""
    gcol = col or get_or_create_collection("FX_GUIDES")
    bpy.ops.mesh.primitive_torus_add(
        major_segments=32,
        minor_segments=10,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=center,
    )
    ring = bpy.context.active_object
    ring.name = name
    link_exclusively(ring, gcol)
    ring.visible_shadow = False

    mat = _get_or_create_guide_material("MAT_FX_GoldLockRing", color_lin, strength=3.0)
    ring.data.materials.append(mat)

    ring.rotation_mode = "QUATERNION"
    ring.rotation_quaternion = axis.normalized().to_track_quat("Z", "Y")
    ring.color = (1.0, 0.0, 0.0, 0.0)

    _set_visibility_range(ring, f_lock, f_lock + duration)

    ring.scale = (0.76, 0.76, 0.76)
    ring.keyframe_insert("scale", frame=f_lock)
    ring.scale = (1.32, 1.32, 1.32)
    ring.keyframe_insert("scale", frame=f_lock + duration)

    ring.color = (1.0, 0.0, 0.0, 0.0)
    ring.keyframe_insert("color", index=3, frame=f_lock)
    ring.color = (1.0, 0.0, 0.0, 0.74)
    ring.keyframe_insert("color", index=3, frame=f_lock + 2)
    ring.color = (1.0, 0.0, 0.0, 0.0)
    ring.keyframe_insert("color", index=3, frame=f_lock + duration)
    return ring


def create_blueprint_scan_plane(
    f_start: int,
    f_end: int,
    y_from: float = 2.0,
    y_to: float = -5.2,
    width: float = 13.5,
    height: float = 0.65,
    col: Optional[bpy.types.Collection] = None,
) -> bpy.types.Object:
    """Signature AERTAS Golden Caliper-Laser Scan Bar (ADR-006) sweeping across 1505 -> 2026."""
    gcol = col or get_or_create_collection("FX_GUIDES")
    # İnce yatay altın lazer çerçevesi (opak duvar değil, zarif optik tarama bandı)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, y_from, 0.0))
    plane = bpy.context.active_object
    plane.name = "FX_BlueprintScanPlane"
    plane.scale = (width, height, 1.0)
    plane.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    link_exclusively(plane, gcol)
    plane.visible_shadow = False

    mat = bpy.data.materials.new("MAT_FX_BlueprintScan")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])

    # Kenarlarda yumuşak sönen dikey altın çizgi + çok hafif enerji perdesi
    dy = nt.nodes.new("ShaderNodeMath")
    dy.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Y"], dy.inputs[0])
    dy.inputs[1].default_value = 0.5
    ady = nt.nodes.new("ShaderNodeMath")
    ady.operation = "ABSOLUTE"
    nt.links.new(dy.outputs["Value"], ady.inputs[0])

    band = nt.nodes.new("ShaderNodeMapRange")
    band.clamp = True
    band.inputs["From Min"].default_value = 0.0
    band.inputs["From Max"].default_value = 0.48
    band.inputs["To Min"].default_value = 1.0
    band.inputs["To Max"].default_value = 0.0
    nt.links.new(ady.outputs["Value"], band.inputs["Value"])

    # Yatay X kenarlarda da yumuşak sönümleme
    dx = nt.nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    nt.links.new(sep.outputs["X"], dx.inputs[0])
    dx.inputs[1].default_value = 0.5
    adx = nt.nodes.new("ShaderNodeMath")
    adx.operation = "ABSOLUTE"
    nt.links.new(dx.outputs["Value"], adx.inputs[0])
    x_fade = nt.nodes.new("ShaderNodeMapRange")
    x_fade.clamp = True
    x_fade.inputs["From Min"].default_value = 0.35
    x_fade.inputs["From Max"].default_value = 0.50
    x_fade.inputs["To Min"].default_value = 1.0
    x_fade.inputs["To Max"].default_value = 0.0
    nt.links.new(adx.outputs["Value"], x_fade.inputs["Value"])

    # İnce parlak merkez lazer hattı (jilet inceliğinde kumpas-lazer)
    core = nt.nodes.new("ShaderNodeMapRange")
    core.clamp = True
    core.inputs["From Min"].default_value = 0.0
    core.inputs["From Max"].default_value = 0.022
    core.inputs["To Min"].default_value = 1.0
    core.inputs["To Max"].default_value = 0.0
    nt.links.new(ady.outputs["Value"], core.inputs["Value"])

    # Toplam maske = (0.018 * band + 0.98 * core) * x_fade * ObjectAlpha
    b_low = nt.nodes.new("ShaderNodeMath")
    b_low.operation = "MULTIPLY"
    nt.links.new(band.outputs["Result"], b_low.inputs[0])
    b_low.inputs[1].default_value = 0.018

    c_hi = nt.nodes.new("ShaderNodeMath")
    c_hi.operation = "MULTIPLY"
    nt.links.new(core.outputs["Result"], c_hi.inputs[0])
    c_hi.inputs[1].default_value = 0.98

    sum_m = nt.nodes.new("ShaderNodeMath")
    sum_m.operation = "ADD"
    nt.links.new(b_low.outputs["Value"], sum_m.inputs[0])
    nt.links.new(c_hi.outputs["Value"], sum_m.inputs[1])

    mul_x = nt.nodes.new("ShaderNodeMath")
    mul_x.operation = "MULTIPLY"
    nt.links.new(sum_m.outputs["Value"], mul_x.inputs[0])
    nt.links.new(x_fade.outputs["Result"], mul_x.inputs[1])

    mul_a = nt.nodes.new("ShaderNodeMath")
    mul_a.operation = "MULTIPLY"
    mul_a.use_clamp = True
    nt.links.new(mul_x.outputs["Value"], mul_a.inputs[0])
    nt.links.new(oi.outputs["Alpha"], mul_a.inputs[1])

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*COL_GOLD, 1.0)
    em.inputs["Strength"].default_value = 4.5

    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_a.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    plane.data.materials.append(mat)
    plane.color = (1.0, 0.0, 0.0, 0.0)
    _set_visibility_range(plane, f_start, f_end)

    plane.location = (0.0, y_from, 0.05)
    plane.keyframe_insert("location", frame=f_start)
    plane.location = (0.0, y_to, 0.05)
    plane.keyframe_insert("location", frame=f_end)

    plane.color = (1.0, 0.0, 0.0, 0.0)
    plane.keyframe_insert("color", index=3, frame=f_start)
    plane.color = (1.0, 0.0, 0.0, 0.85)
    plane.keyframe_insert("color", index=3, frame=f_start + 5)
    plane.color = (1.0, 0.0, 0.0, 0.78)
    plane.keyframe_insert("color", index=3, frame=max(f_start + 6, f_end - 8))
    plane.color = (1.0, 0.0, 0.0, 0.0)
    plane.keyframe_insert("color", index=3, frame=f_end)
    return plane


def build_guard_plinth(z_top: float = 0.0, col: Optional[bpy.types.Collection] = None) -> List[bpy.types.Object]:
    """Sleek dark obsidian + brushed brass AERTAS Blueprint turntable pedestal for Clip 4."""
    pcol = col or get_or_create_collection("LOOKDEV_STAGE")
    created = []

    # Ana koyu obsidyen silindir kaide (üst yüzeyi tam z_top)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.68, depth=0.10, location=(0.0, 0.0, z_top - 0.05))
    base = bpy.context.active_object
    base.name = "AERTAS_GuardPlinthBase"
    link_exclusively(base, pcol)
    m_base = bpy.data.materials.new("MAT_GuardPlinthObsidian")
    m_base.use_nodes = True
    bsdf = m_base.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.018, 0.018, 0.036, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Metallic"].default_value = 0.15
    base.data.materials.append(m_base)
    created.append(base)

    # Üst çevrede ince pirinç/altın yörünge halkası
    bpy.ops.mesh.primitive_torus_add(
        major_segments=64,
        minor_segments=16,
        major_radius=0.675,
        minor_radius=0.0085,
        location=(0.0, 0.0, z_top - 0.003),
    )
    rim = bpy.context.active_object
    rim.name = "AERTAS_GuardPlinthGoldRim"
    link_exclusively(rim, pcol)
    m_rim = bpy.data.materials.new("MAT_GuardPlinthBrass")
    m_rim.use_nodes = True
    b2 = m_rim.node_tree.nodes.get("Principled BSDF")
    b2.inputs["Base Color"].default_value = (*COL_GOLD, 1.0)
    b2.inputs["Metallic"].default_value = 0.88
    b2.inputs["Roughness"].default_value = 0.28
    rim.data.materials.append(m_rim)
    created.append(rim)

    # Alt kademe halka (mimari gölge kesimi)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.78, depth=0.04, location=(0.0, 0.0, z_top - 0.12))
    step = bpy.context.active_object
    step.name = "AERTAS_GuardPlinthStep"
    link_exclusively(step, pcol)
    step.data.materials.append(m_base)
    created.append(step)

    return created
