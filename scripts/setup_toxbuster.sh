#!/usr/bin/env bash
# Fetch ToxBuster (unmodified, pinned commit) into third_party/toxbuster and prepare the CONDA
# files in data/. Both folders are gitignored: ToxBuster's code (CC BY-NC-ND 4.0) and the CONDA
# data are not redistributed by this repository.
#
#   bash scripts/setup_toxbuster.sh            # uses `python` from the active environment
#   PYTHON=.venv/bin/python bash scripts/setup_toxbuster.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="${TOXBUSTER_URL:-https://github.com/ubisoft/ubisoft-laforge-toxbuster.git}"
COMMIT="cf9857ef1a831a493071bfb60ec8035359411ec0"
DEST="$ROOT/third_party/toxbuster"
PYTHON="${PYTHON:-python}"

if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$ROOT/third_party"
  git clone --quiet "$URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$COMMIT"

# Refuse to run on a modified copy.
if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
  echo "third_party/toxbuster has local changes; this project needs the unmodified upstream code." >&2
  exit 1
fi
echo "ToxBuster at $(git -C "$DEST" rev-parse HEAD)"

cd "$ROOT"
"$PYTHON" -m debias.data prepare
"$PYTHON" - <<'EOF'
# The files must be the ones the published numbers were measured on: same bytes as the
# original project's copies (apart from Windows line endings).
import hashlib, pathlib, sys
expected = {
    "CONDA_full.csv": "2605d4ce832a0ce198bfd25027d4c0db5174ede15ad40189b403bb685664ffaa",
    "CONDA_full_separated.csv": "49ad74404e7e247a2534e24626e08ae450baca7f1d4eadb62b95910a1a83fba8",
    "CONDA_test_20.csv": "ba536430db7264f0c64e412ca6268342b491c01c511a1562520908b0d0d03c14",
}
ok = True
for name, sha in expected.items():
    same = hashlib.sha256((pathlib.Path("data") / name).read_bytes()).hexdigest() == sha
    ok &= same
    print(f"data/{name}: {'same as the original split' if same else 'DIFFERENT from the original split'}")
sys.exit(0 if ok else 1)
EOF
