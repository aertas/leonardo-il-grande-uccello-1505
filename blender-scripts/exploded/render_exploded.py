"""Faz 3B.2 Master Scene Builder, Storyboard Strip Renderer, Lookdev Sample Bench & 1080p30 MP4 Encoder.

Usage examples (via blender_wsl.sh):
  # 1) Lookdev sample benchmark (16 vs 32 vs 48 samples + 1:1 crops + timing):
  blender_wsl.sh -b --factory-startup --python-exit-code 3 --python render_exploded.py -- --mode lookdev_bench

  # 2) Storyboard keyframe strips for ALL 4 clips + framing audit:
  blender_wsl.sh -b --factory-startup --python-exit-code 3 --python render_exploded.py -- --mode storyboard --clip all

  # 3) Full 1080p 30fps Pilot Clip (1505 assembly):
  blender_wsl.sh -b --factory-startup --python-exit-code 3 --python render_exploded.py -- --mode pilot --samples 32

  # 4) Final 1080p 30fps Clips (after user approval):
  blender_wsl.sh -b --factory-startup --python-exit-code 3 --python render_exploded.py -- --mode final --clip 1487 --samples 32
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True

EXPLODED_SCRIPTS_DIR = Path(__file__).resolve().parent
SCRIPTS_3D_DIR = EXPLODED_SCRIPTS_DIR.parent
ASSETS_3D_DIR = SCRIPTS_3D_DIR.parent
OUT_ROOT = ASSETS_3D_DIR / "exploded"

if str(EXPLODED_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLODED_SCRIPTS_DIR))

import choreography_engine as ce
import lookdev_blueprint as lb
import staging_cameras as sc_cam


CLIP_CONFIGS = {
    "1487": {
        "slug": "clip-01-1487-assembly",
        "title": "KLIP 1 · 1487 ORNITOPTER MONTAJI (113 Gercek Parca · 8.0 sn)",
        "frame_end": 240,
        "storyboard_frames": [
            (22, "A · Ceviz Kizak & Gantry"),
            (66, "B · Kelepce & 8 Bakir Civata"),
            (116, "C · Sculta Mentese & Direkler"),
            (148, "D · 12 Bambu Kaburga Dalgasi"),
            (194, "E · Makara, Halat & Yagli Bez"),
            (234, "F · Yatay Kale Muhafizi Hero"),
        ],
    },
    "1505": {
        "slug": "clip-02-1505-assembly",
        "title": "KLIP 2 (PILOT) · 1505 IL GRANDE UCCELLO MONTAJI (117 Gercek Parca · 9.5 sn)",
        "frame_end": 285,
        "storyboard_frames": [
            (38, "A · Bal Koknar Omurga & A-Cerceve"),
            (84, "B · Demir Kelepce & Pirinc Civata"),
            (132, "C · Sculta Mentese Koaksiyel Kilit"),
            (176, "D · 14 Bambu Kaburga Yelpaze Dalgasi"),
            (228, "E · Makara, Halat & Keten Zar Serilme"),
            (278, "F · Kale Muhafizi + Sisme Tulum Hero"),
        ],
    },
    "morph": {
        "slug": "clip-03-1505-to-2026-morph",
        "title": "KLIP 3 · 1505 -> 2026 SOKUM & KARBON ORULME (117 -> 47 Parca · 9.5 sn)",
        "frame_end": 285,
        "storyboard_frames": [
            (10, "A · 1505 Sicak Parsomen Baslangic"),
            (58, "B · Altin Lazer & Yaprak Yaprak Sokum"),
            (164, "C · Karbon Bom, CNC Gobek & Acik Sirt Kosumu"),
            (194, "D · Sabit T-Kuyruk & NACA 4412 Kanat"),
            (238, "E · Titanyum Teller & Muhafiz Girisi"),
            (278, "F · Tam 2026 Karbon + T-Kuyruk Hero"),
        ],
    },
    "guard": {
        "slug": "clip-04-guard-turntable",
        "title": "KLIP 4 · KALE MUHAFIZI 360° TAM BOY TURNTABLE (AERTAS Zirh · 6.0 sn)",
        "frame_end": 180,
        "storyboard_frames": [
            (1, "0° · Tam On (AERTAS Armasi)"),
            (23, "44° · Klasik 3/4 On-Sol"),
            (51, "100° · Sol Profil"),
            (91, "180° · Tam Arka Tabard"),
            (131, "260° · Sag Profil"),
            (159, "316° · 3/4 On-Sag"),
        ],
    },
}


def build_clip_scene(
    clip_key: str,
    samples: int = 32,
    res_x: int = 1920,
    res_y: int = 1080,
    use_motion_blur: bool = True,
    use_camera_shakify: bool = True,
) -> Dict[str, object]:
    """Construct complete deterministic Blender scene from scratch for the requested clip."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gpu_ok = lb.setup_cycles_cuda(
        samples=samples,
        res_x=res_x,
        res_y=res_y,
        fps=30,
        exposure=0.14,
        use_motion_blur=use_motion_blur,
    )

    sc = bpy.context.scene
    sc.frame_start = 1
    sc.frame_end = CLIP_CONFIGS[clip_key]["frame_end"]
    guide_col = lb.get_or_create_collection("FX_GUIDES")

    subject_objs: List[bpy.types.Object] = []
    meta: Dict[str, object] = {"clip_key": clip_key, "gpu_cuda": gpu_ok}

    if clip_key == "1505":
        lb.setup_blueprint_world(bg_strength=0.30, warm_tint=0.45)
        lb.build_blueprint_floor(z_level=-1.68, fade_radius=12.5)
        lb.setup_cinema_lights(center=Vector((0.0, 0.0, 0.0)), radius=5.8, mood="parchment_blueprint")

        parts = ce.import_glb_and_recenter(ASSETS_3D_DIR / "grande-uccello-1505.glb", "COL_1505")
        subject_objs = [p.obj for p in parts.values()]
        lb.wrap_materials_for_fx(subject_objs, max_span_x=5.86)
        meta["choreography"] = ce.choreograph_1505(parts, guide_col=guide_col)

        shots = sc_cam.get_shots_1505()
        cams = sc_cam.build_shots_and_markers(shots, use_camera_shakify=use_camera_shakify)

    elif clip_key == "1487":
        lb.setup_blueprint_world(bg_strength=0.34, warm_tint=0.30)
        lb.build_blueprint_floor(z_level=-1.12, fade_radius=11.5)
        lb.setup_cinema_lights(center=Vector((0.0, 0.0, 0.10)), radius=5.4, mood="walnut_copper")

        parts = ce.import_glb_and_recenter(ASSETS_3D_DIR / "ornithopter-1487.glb", "COL_1487")
        subject_objs = [p.obj for p in parts.values()]
        lb.wrap_materials_for_fx(subject_objs, max_span_x=5.26)
        meta["choreography"] = ce.choreograph_1487(parts, guide_col=guide_col)

        shots = sc_cam.get_shots_1487()
        cams = sc_cam.build_shots_and_markers(shots, use_camera_shakify=use_camera_shakify)

    elif clip_key == "morph":
        w_nodes = lb.setup_blueprint_world(bg_strength=0.32, warm_tint=0.65)
        lb.build_blueprint_floor(z_level=-1.68, fade_radius=13.5)
        lights = lb.setup_cinema_lights(center=Vector((0.0, -0.8, 0.0)), radius=6.0, mood="parchment_blueprint")

        # Işık atmosferi dönüşümü: 1505 sıcak parşömen (f 1..40) -> 2026 AERTAS Blueprint indigo/altın (f 115..285)
        w_nodes["mix_cam"].inputs["Factor"].default_value = 0.65
        w_nodes["mix_cam"].inputs["Factor"].keyframe_insert("default_value", frame=15)
        w_nodes["mix_cam"].inputs["Factor"].default_value = 0.0
        w_nodes["mix_cam"].inputs["Factor"].keyframe_insert("default_value", frame=115)

        w_nodes["mix_env"].inputs["Factor"].default_value = 0.65
        w_nodes["mix_env"].inputs["Factor"].keyframe_insert("default_value", frame=15)
        w_nodes["mix_env"].inputs["Factor"].default_value = 0.0
        w_nodes["mix_env"].inputs["Factor"].keyframe_insert("default_value", frame=115)

        # Key ve Rim ışık renklerini 1505 sıcak altın -> 2026 temiz beyaz/altın + canlı indigo geçişiyle kaydır
        lights["key"].data.color = (1.00, 0.90, 0.74)
        lights["key"].data.keyframe_insert("color", frame=20)
        lights["key"].data.color = (0.96, 0.96, 1.00)
        lights["key"].data.keyframe_insert("color", frame=120)

        lights["rim"].data.color = (1.00, 0.84, 0.50)
        lights["rim"].data.keyframe_insert("color", frame=20)
        lights["rim"].data.color = (1.00, 0.86, 0.34)
        lights["rim"].data.keyframe_insert("color", frame=120)

        lights["back"].data.color = (0.64, 0.68, 1.00)
        lights["back"].data.energy = 260.0 * (6.0 / 4.2) ** 2
        lights["back"].data.keyframe_insert("energy", frame=20)
        lights["back"].data.energy = 420.0 * (6.0 / 4.2) ** 2
        lights["back"].data.keyframe_insert("energy", frame=130)

        parts_1505 = ce.import_glb_and_recenter(ASSETS_3D_DIR / "grande-uccello-1505.glb", "COL_1505_OUT", name_prefix="M1505_")
        parts_2026 = ce.import_glb_and_recenter(ASSETS_3D_DIR / "uccello-modern-2026.glb", "COL_2026_IN", name_prefix="M2026_")
        objs_1505 = [p.obj for p in parts_1505.values()]
        objs_2026 = [p.obj for p in parts_2026.values()]
        lb.wrap_materials_for_fx(objs_1505, max_span_x=5.86)
        lb.wrap_materials_for_fx(objs_2026, max_span_x=5.50)
        subject_objs = objs_1505 + objs_2026
        meta["choreography"] = ce.choreograph_1505_to_2026(parts_1505, parts_2026, guide_col=guide_col)

        shots = sc_cam.get_shots_morph()
        cams = sc_cam.build_shots_and_markers(shots, use_camera_shakify=use_camera_shakify)

    elif clip_key == "guard":
        lb.setup_blueprint_world(bg_strength=0.45, warm_tint=0.20)
        lb.build_blueprint_floor(z_level=-0.14, size=24.0, grid_minor=0.25, grid_major=1.0, fade_radius=6.0)
        lb.setup_cinema_lights(center=Vector((0.0, 0.0, 0.85)), radius=2.6, mood="guard_portrait")

        meta["choreography"] = ce.build_guard_turntable(frame_end=180)
        gobj = bpy.data.objects[meta["choreography"]["guard_obj_name"]]
        subject_objs = [gobj]

        shots = sc_cam.get_shots_guard()
        cams = sc_cam.build_shots_and_markers(shots, use_camera_shakify=use_camera_shakify)
    else:
        raise ValueError(f"Unknown clip key: {clip_key}")

    # Pinhole framing audit
    framing_json = OUT_ROOT / "manifests" / f"framing-{CLIP_CONFIGS[clip_key]['slug']}.json"
    meta["framing"] = sc_cam.audit_shot_framing(shots, cams, subject_objs, out_json=framing_json)
    meta["shots"] = shots
    meta["cams"] = cams
    return meta


def _activate_camera_for_frame(frame: int) -> None:
    """Explicitly sync scene.camera to active timeline marker (guarantees correct camera on single-frame renders)."""
    sc = bpy.context.scene
    active_cam = None
    best_f = -10**9
    for mk in sc.timeline_markers:
        if mk.camera is not None and mk.frame <= frame and mk.frame >= best_f:
            best_f = mk.frame
            active_cam = mk.camera
    if active_cam is not None:
        sc.camera = active_cam
    sc.frame_set(frame)
    bpy.context.view_layer.update()


def render_lookdev_bench() -> None:
    """Measure Cycles CUDA timing & 1:1 visual quality across 16 / 32 / 48 samples (`three-d-finishing` §6)."""
    bench_dir = OUT_ROOT / "storyboards" / "lookdev_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    meta = build_clip_scene("1505", samples=32, res_x=1920, res_y=1080, use_motion_blur=False, use_camera_shakify=False)

    sc = bpy.context.scene
    results = []
    test_frames = [(132, "macro_knuckle"), (278, "hero_full")]
    sample_counts = [16, 32, 48]

    for f, tag in test_frames:
        _activate_camera_for_frame(f)
        crops = []
        for s in sample_counts:
            sc.cycles.samples = s
            sc.cycles.adaptive_min_samples = max(8, s // 3)
            out_full = bench_dir / f"bench_{tag}_s{s:02d}.png"
            t0 = time.perf_counter()
            sc.render.filepath = str(out_full)
            bpy.ops.render.render(write_still=True)
            dt = time.perf_counter() - t0
            results.append({"tag": tag, "frame": f, "samples": s, "sec": round(dt, 2), "file": out_full.name})
            print(f"[BENCH] {tag} f={f} samples={s} -> {dt:.2f}s ({out_full.stat().st_size // 1024} KB)")

            # 1:1 merkez 640x640 kesit (sıkıştırmasız kalite kıyaslaması!)
            crop_p = bench_dir / f"crop_{tag}_s{s:02d}.png"
            subprocess.run(
                [
                    "convert",
                    str(out_full),
                    "-crop", "640x640+640+220", "+repage",
                    "-fill", "rgba(13,12,26,0.82)", "-draw", "rectangle 0,0 640,42",
                    "-fill", "#F5C400", "-pointsize", "22", "-gravity", "NorthWest",
                    "-annotate", "+14+10", f"{tag} | {s} spp | {dt:.2f}s/frame (1:1 crop)",
                    str(crop_p),
                ],
                check=True,
            )
            crops.append(str(crop_p))

        sheet_p = OUT_ROOT / "storyboards" / f"lookdev-bench-{tag}.png"
        subprocess.run(["montage", *crops, "-tile", "3x1", "-geometry", "640x640+4+0", "-background", "#0D0C1A", str(sheet_p)], check=True)

    (OUT_ROOT / "manifests" / "lookdev-bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[BENCH] Done. Report saved to {OUT_ROOT / 'manifests' / 'lookdev-bench.json'}")


def render_storyboard(clip_key: str, samples: int = 24) -> Path:
    """Render 6 key narrative frames per clip and assemble a crisp labeled 3x2 storyboard contact strip."""
    cfg = CLIP_CONFIGS[clip_key]
    sb_dir = OUT_ROOT / "storyboards"
    raw_dir = sb_dir / f"raw_{clip_key}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    meta = build_clip_scene(clip_key, samples=samples, res_x=960, res_y=540, use_motion_blur=False, use_camera_shakify=True)

    # Not: Storyboard 960x540 ayarlıdır; final 1080p blends/*.blend dosyasının üzerine YAZMAZ!

    labeled = []
    sc = bpy.context.scene
    for idx, (f, cap) in enumerate(cfg["storyboard_frames"], start=1):
        _activate_camera_for_frame(f)
        p_raw = raw_dir / f"sb_{idx:02d}_f{f:03d}.png"
        t0 = time.perf_counter()
        sc.render.filepath = str(p_raw)
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        print(f"[STORYBOARD:{clip_key}] #{idx} f={f:03d} ({cap}) -> {dt:.2f}s")

        p_lbl = raw_dir / f"lbl_{idx:02d}_f{f:03d}.png"
        t_sec = (f - 1) / 30.0
        subprocess.run(
            [
                "convert",
                str(p_raw),
                "-stroke", "#5B5CE6", "-strokewidth", "2", "-fill", "none",
                "-draw", "rectangle 0,0 959,539",
                "-stroke", "none", "-fill", "rgba(13,12,26,0.84)",
                "-draw", "rectangle 0,492 960,540",
                "-fill", "#F5C400", "-pointsize", "20", "-gravity", "SouthWest",
                "-annotate", "+14+13", f"[{idx}/6 · f{f:03d} · {t_sec:04.1f}s]  {cap}",
                str(p_lbl),
            ],
            check=True,
        )
        labeled.append(str(p_lbl))

    grid_p = raw_dir / "grid.png"
    subprocess.run(["montage", *labeled, "-tile", "3x2", "-geometry", "960x540+4+4", "-background", "#0D0C1A", str(grid_p)], check=True)

    out_strip = sb_dir / f"storyboard-{cfg['slug']}.png"
    subprocess.run(
        [
            "convert",
            "-size", "2904x68", "xc:#0D0C1A",
            "-fill", "#F5C400", "-draw", "rectangle 0,64 2904,68",
            "-fill", "#F6F5FF", "-pointsize", "26", "-gravity", "West",
            "-annotate", "+24+0", cfg["title"],
            str(grid_p),
            "-append",
            str(out_strip),
        ],
        check=True,
    )
    print(f"[STORYBOARD:{clip_key}] Saved strip: {out_strip} ({out_strip.stat().st_size // 1024} KB)")
    if meta["framing"]["warnings"]:
        print(f"[FRAMING WARNINGS:{clip_key}]", meta["framing"]["warnings"])
    return out_strip


def _parse_frame_ranges(ranges_str: Optional[str], f_start: int, f_end: int) -> List[int]:
    if not ranges_str:
        return list(range(f_start, f_end + 1))
    out: List[int] = []
    for part in ranges_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def render_clip_mp4(
    clip_key: str,
    samples: int = 32,
    res_x: int = 1920,
    res_y: int = 1080,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    ranges: Optional[str] = None,
    resume: bool = True,
    out_subdir: str = "",
) -> Path:
    """Resumably render PNG frame sequence at 1080p 30fps Cycles CUDA, verify integrity & encode clean MP4."""
    cfg = CLIP_CONFIGS[clip_key]
    slug = cfg["slug"]
    f_end_total = cfg["frame_end"]
    f0 = start_frame if start_frame is not None else 1
    f1 = end_frame if end_frame is not None else f_end_total
    target_frames = _parse_frame_ranges(ranges, f0, f1)

    frames_dir = OUT_ROOT / "frames" / slug
    frames_dir.mkdir(parents=True, exist_ok=True)
    mp4_dir = OUT_ROOT / out_subdir if out_subdir else OUT_ROOT
    mp4_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = mp4_dir / f"{slug}.mp4"

    meta = build_clip_scene(clip_key, samples=samples, res_x=res_x, res_y=res_y, use_motion_blur=True, use_camera_shakify=True)

    # Teslim öncesi self-contained .blend kaydet (Cycles ayarları kilitli)
    blend_dir = OUT_ROOT / "blends"
    blend_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_dir / f"{slug}.blend"), copy=True, compress=True)

    sc = bpy.context.scene
    t_all = time.perf_counter()
    rendered_now = 0
    for f in target_frames:
        fp = frames_dir / f"frame_{f:04d}.png"
        if resume and fp.exists() and fp.stat().st_size > 12_000:
            continue
        _activate_camera_for_frame(f)
        t0 = time.perf_counter()
        sc.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        rendered_now += 1
        if rendered_now == 1 or rendered_now % 15 == 0 or f == target_frames[-1]:
            print(f"[RENDER:{clip_key}] frame {f:03d}/{f_end_total} ({dt:.2f}s) size={fp.stat().st_size // 1024}KB", flush=True)

    # Klip 4 için yüksek çözünürlüklü 3 temiz tam-boy PNG referans karesi (ADR-017 Flow & NB3 uyumlu!)
    if clip_key == "guard" and 1 in target_frames and f_end_total in target_frames:
        for src_f, dst_name in ((1, "guard-ref-fullbody-front.png"), (23, "guard-ref-fullbody-45deg.png"), (91, "guard-ref-fullbody-back.png")):
            src_p = frames_dir / f"frame_{src_f:04d}.png"
            if src_p.exists():
                shutil.copy2(src_p, OUT_ROOT / dst_name)

    # Tüm karelerin eksiksiz olduğunu doğrula
    missing = [f for f in range(1, f_end_total + 1) if not (frames_dir / f"frame_{f:04d}.png").exists() or (frames_dir / f"frame_{f:04d}.png").stat().st_size < 10_000]
    if missing:
        raise RuntimeError(f"{slug}: missing/corrupt frames ({len(missing)}): {missing[:10]}")

    # H.264 1080p 30fps master encode (+faststart web playback, yuv420p)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "30",
            "-start_number", "1",
            "-i", str(frames_dir / "frame_%04d.png"),
            "-frames:v", str(f_end_total),
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )

    # FFprobe meta doğrulaması
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames,codec_name,pix_fmt,duration",
            "-of", "json",
            str(out_mp4),
        ],
        text=True,
    )
    p_info = json.loads(probe)["streams"][0]
    elapsed = time.perf_counter() - t_all
    manifest = {
        "clip": clip_key,
        "slug": slug,
        "mp4": str(out_mp4),
        "size_bytes": out_mp4.stat().st_size,
        "samples": samples,
        "frames_expected": f_end_total,
        "rendered_this_run": rendered_now,
        "elapsed_s": round(elapsed, 1),
        "ffprobe": p_info,
        "choreography": meta["choreography"],
        "framing_warnings": meta["framing"]["warnings"],
    }
    m_path = OUT_ROOT / "manifests" / f"render-{slug}.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ENCODE:{clip_key}] OK -> {out_mp4} ({out_mp4.stat().st_size // 1024} KB, {p_info['nb_frames']} frames, {elapsed:.1f}s)")
    return out_mp4


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lookdev_bench", "storyboard", "pilot", "final"], required=True)
    parser.add_argument("--clip", choices=["1487", "1505", "morph", "guard", "all"], default="1505")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--res-x", type=int, default=1920)
    parser.add_argument("--res-y", type=int, default=1080)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--ranges", type=str, default=None, help="Comma-separated frame ranges, e.g. 1-46,228-285")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.mode == "lookdev_bench":
        render_lookdev_bench()
        return

    clips = ["1487", "1505", "morph", "guard"] if args.clip == "all" else [args.clip]

    if args.mode == "storyboard":
        for ck in clips:
            render_storyboard(ck, samples=args.samples)
    elif args.mode == "pilot":
        render_clip_mp4(
            "1505",
            samples=args.samples,
            res_x=args.res_x,
            res_y=args.res_y,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            resume=not args.no_resume,
            out_subdir="pilot",
        )
    elif args.mode == "final":
        for ck in clips:
            render_clip_mp4(
                ck,
                samples=args.samples,
                res_x=args.res_x,
                res_y=args.res_y,
                start_frame=args.start_frame,
                end_frame=args.end_frame,
                ranges=args.ranges,
                resume=not args.no_resume,
                out_subdir="",
            )


if __name__ == "__main__":
    main()
