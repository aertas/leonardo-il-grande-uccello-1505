#!/usr/bin/env bash
# Reproducible Faz 3B.1 3D Build & Studio Preview Pipeline — Il Grande Uccello (1505)
# Regenerates all Sculta mechanical hardware, 5-node Blender 4.5 GLBs with Castle Guard pilot (0 BVH overlap),
# 4-view studio previews, 8-angle Faz 3B.1 macro diagnostic sheets, and deep binary verification.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(dirname "$SCRIPTS_DIR")"
PREV_DIR="$OUT_DIR/previews"
DIAG_DIR="$PREV_DIR/faz3b1"
SCULTA_DIR="$SCRIPTS_DIR/sculta"
SCULTA_BUILD="$SCULTA_DIR/build"
SCULTA_BIN="${SCULTA_BIN:-$HOME/.local/bin/sculta}"
BLENDER_SH="${BLENDER_SH:-$HOME/.gemini/config/skills/blender-wsl-toolkit/scripts/blender_wsl.sh}"
BLENDER_CMD=(bash "$BLENDER_SH" -b --factory-startup --python-exit-code 3)

mkdir -p "$SCULTA_BUILD" "$PREV_DIR" "$DIAG_DIR"

echo "=== [1/6] Building Sculta Watertight Mechanical Parts & 5-Finger Grip Glove ==="
for part in renaissance_pulley knuckle_hinge carbon_hub_fitting; do
  "$SCULTA_BIN" eval --strict --scene \
    --out "$SCULTA_BUILD/${part}.glb" \
    < "$SCULTA_DIR/${part}.sculta"
done
if [ ! -f "$SCRIPTS_DIR/sources/gnm_grip_hand_L.glb" ] || [ ! -f "$SCRIPTS_DIR/sources/gnm_grip_hand_meta.json" ]; then
  /home/ahmet/.cache/skill-runtimes/gnm-3.0.0/venv/bin/python "$SCRIPTS_DIR/generate_gnm_grip_hands.py"
fi

echo "=== [2/6] Building 5-Subnode Blender 4.5 GLB Aircraft Models + Castle Guard Pilot ==="
"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/build_ornithopter_1487.py" -- \
  --span 10.5 --area 18.0 \
  --out "$OUT_DIR/ornithopter-1487.glb" \
  --metrics-json "$DIAG_DIR/metrics-1487.json" | grep METRICS_JSON

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/build_grande_uccello_1505.py" -- \
  --span 11.7 --area 22.8 \
  --out "$OUT_DIR/grande-uccello-1505.glb" \
  --metrics-json "$DIAG_DIR/metrics-1505.json" | grep METRICS_JSON

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/build_grande_uccello_1505.py" -- \
  --span 7.0 --area 13.0 \
  --out "$OUT_DIR/grande-uccello-1505-7m.glb" \
  --metrics-json "$DIAG_DIR/metrics-1505-7m.json" | grep METRICS_JSON

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/build_grande_uccello_1505.py" -- \
  --span 14.0 --area 28.0 \
  --out "$OUT_DIR/grande-uccello-1505-14m.glb" \
  --metrics-json "$DIAG_DIR/metrics-1505-14m.json" | grep METRICS_JSON

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/build_uccello_modern_2026.py" -- \
  --span 11.0 --area 17.5 --tail-incidence -8.39 \
  --out "$OUT_DIR/uccello-modern-2026.glb" \
  --metrics-json "$DIAG_DIR/metrics-2026.json" | grep METRICS_JSON

echo "=== [3/6] Running Pure-Python GLB 2.0 Inspection ==="
python3 -B "$SCRIPTS_DIR/inspect_glb.py"

echo "=== [4/6] Rendering 4-View Studio Cycles CUDA Previews ==="
"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_previews.py" -- \
  --glb "$OUT_DIR/ornithopter-1487.glb" \
  --out "$PREV_DIR/ornithopter-1487-4view.png" \
  --title "1487 ORNITHOPTER (Paris Ms. B f. 74v-75r)" \
  --subtitle "b=10.5m  S=18.0m2  Oiled Canvas / Copper  Castle Guard" \
  --closeup

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_previews.py" -- \
  --glb "$OUT_DIR/grande-uccello-1505.glb" \
  --out "$PREV_DIR/grande-uccello-1505-4view.png" \
  --title "1505 IL GRANDE UCCELLO (20 braccia Default)" \
  --subtitle "b=11.7m  S=22.8m2  Cream Parchment / Honey Spruce  Wineskin" \
  --closeup

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_previews.py" -- \
  --glb "$OUT_DIR/grande-uccello-1505-7m.glb" \
  --out "$PREV_DIR/grande-uccello-1505-7m-4view.png" \
  --title "1505 IL GRANDE UCCELLO — VARIANT A (12 braccia)" \
  --subtitle "b=7.0m  S=13.0m2  Compact Span Variant  Castle Guard"

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_previews.py" -- \
  --glb "$OUT_DIR/grande-uccello-1505-14m.glb" \
  --out "$PREV_DIR/grande-uccello-1505-14m-4view.png" \
  --title "1505 IL GRANDE UCCELLO — VARIANT C (24 braccia)" \
  --subtitle "b=14.0m  S=28.0m2  Extended Span Variant  Castle Guard"

"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_previews.py" -- \
  --glb "$OUT_DIR/uccello-modern-2026.glb" \
  --out "$PREV_DIR/uccello-modern-2026-4view.png" \
  --title "2026 MODERN CARBON VARIANT" \
  --subtitle "b=11.0m  S=17.5m2  Matte Carbon + Gold/Purple  Open Harness" \
  --closeup

echo "=== [5/6] Rendering Faz 3B.1 8-Angle Macro & Color Comparison Sheets ==="
"${BLENDER_CMD[@]}" --python "$SCRIPTS_DIR/render_faz3b1_diag.py" -- \
  --in-dir "$OUT_DIR" \
  --metrics-dir "$DIAG_DIR" \
  --out-dir "$DIAG_DIR" \
  --samples 40

echo "=== [6/6] Running Deep GLB & Preview Verification Suite ==="
python3 -B "$SCRIPTS_DIR/verify_assets.py"

echo "=== ALL DONE ==="
ls -lh "$OUT_DIR"/*.glb "$PREV_DIR"/*.png "$DIAG_DIR"/faz3b1-*.png
