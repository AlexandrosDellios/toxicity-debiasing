#!/usr/bin/env bash
# Rebuild every figure and animation in docs/figures (and, with a folder argument, the site
# versions there). Run from anywhere; uses results/summary.json and results/examples.json.
#
#   scripts/figures/make_all.sh                 # README copies only
#   scripts/figures/make_all.sh site/media      # + MP4 / WebM / SVG / posters for the site
#
# Fonts: set FIG_FONT_DIR to a folder with the Geist .ttf files (see README.md here).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
py="${PYTHON:-python3}"
args=(--summary "$repo/results/summary.json" --out-dir "$repo/docs/figures")
[ -n "${FIG_FONT_DIR:-}" ] && args+=(--font-dir "$FIG_FONT_DIR")
[ $# -ge 1 ] && args+=(--site-dir "$1")
ex=(--examples "$repo/results/examples.json")
"$py" "$here/hero.py" "${args[@]}" "${ex[@]}"
"$py" "$here/pipeline.py" "${args[@]}"
"$py" "$here/explainer.py" "${args[@]}" "${ex[@]}"
"$py" "$here/shap_shift.py" "${args[@]}"
"$py" "$here/f1_class.py" "${args[@]}"
"$py" "$here/f1_word.py" "${args[@]}"
"$py" "$here/dataset.py" "${args[@]}" "${ex[@]}"
"$py" "$here/methods.py" "${args[@]}" "${ex[@]}"
