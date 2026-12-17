#!/usr/bin/env bash
# Run in a patched repository with cf-af3 built, using a fresh output directory.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 TRUSTED_CKPT WEIGHTS_DIR NEW_OUTPUT_DIR" >&2
  exit 2
fi
ckpt=$1
cache=$2
out=$3
mkdir "$out"
python af3/affinity/export.py "$ckpt" "$out/head.bin"
run() {
  ./cf-af3 --model=boltz2 --weights-dir="$cache" --exact --seed=42 "$@"
}
run --job=fixtures/af3-jobs/streptavidin_biotin_smiles.json --structure-steps=12 --samples=2 --steps=12 \
  --out="$out/test.cif" --affinity="$out/head.bin" --affinity-dump > "$out/fold.log"
test -s "$out/test.cif"
python af3/affinity/compare_crop.py fixtures/af3-jobs/streptavidin_biotin_smiles.json "$out/test.cif"
python af3/affinity/compare.py "$ckpt" "$out/test.cif.affinity.json"
python - "$out" <<'PY'
import json
import re
import sys
from pathlib import Path

folder = Path(sys.argv[1])
pred = json.loads((folder / "test.cif.affinity.json").read_text())
pairs = re.findall(r"sample (\d+):.*?ipTM ([\d.]+)", (folder / "fold.log").read_text())
scores = {int(i): float(score) for i, score in pairs}
assert set(scores) == {0, 1}, scores
assert scores[pred["sample"]] == max(scores.values()), scores
assert abs(pred["iptm"] - max(scores.values())) <= 0.000051, scores
PY
seq=MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
if run --sequence="$seq" --steps=2 --out="$out/invalid.cif" --affinity="$out/head.bin" > "$out/rejection.log" 2>&1; then
  echo "Unexpected acceptance of input without a ligand" >&2
  exit 1
fi
grep -F "unsupported or empty option --sequence" "$out/rejection.log"
run --sequence="$seq" --steps=2 --out="$out/control.cif"
test -s "$out/control.cif"
test ! -e "$out/control.cif.affinity.json"
