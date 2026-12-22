#!/usr/bin/env bash
# Build the anonymized supplementary code archive for double-blind review.
# Usage: bash experiments/publication/build_supplement.sh <results-mirror> <analysis-dir> <out.zip>
#   <results-mirror>  directory holding mmirage-pub/experiments/... and mmirage-pub-recovery/
#                     (metrics, energy logs and metadata copied from the run machines)
#   <analysis-dir>    output of analyze.py: results.json, results_macros.tex, figures/
# The archive holds the committed tree (no git metadata), the result summaries, and no
# dataset rows or generated records. Identifying names and paths are replaced, and the
# script fails if any remain.
set -euo pipefail
MIRROR="$(realpath "$1")"; ANALYSIS="$(realpath "$2")"; OUT="$(realpath -m "$3")"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
D="$STAGE/mmirage"; mkdir -p "$D"

git -C "$REPO" archive HEAD docker docs experiments scripts src tests configs REPRODUCE.md \
  .gitignore .pre-commit-config.yaml docker-compose.yml LICENSE \
  mmirage_logo_with_text.png mmirage_logo_with_text.svg pyproject.toml README.md | tar x -C "$D"
# Site-specific files with no role in the experiments.
rm -f "$D/docker/Dockerfile.cscs" "$D/experiments/publication/build_supplement.sh"
sed -i '/requirements-cscs-lock.txt/d' "$D/pyproject.toml"

# Result summaries: metrics, energy logs and workload metadata only.
# Only the experiment directories that exist in the repository; the mirror also holds older ones.
( cd "$MIRROR/mmirage-pub" && find experiments/{sglang_overhead,scaling,recovery,text_shortening,vlm_enrichment} -type f \
    \( -path '*/results*' -o -path '*/workload*/metadata.json' -o -name publication_manifest.json -o -name model_revisions.json \) \
    \( -name '*.csv' -o -name '*.json' -o -name '*.yaml' -o -name '*.tex' \) -print0 \
  | xargs -0 cp --parents -t "$D" )
mkdir -p "$D/experiments/recovery/publication_root"
( cd "$MIRROR/mmirage-pub-recovery" && find . -type f \( -name '*.csv' -o -name '*.json' -o -name '*.yaml' \) -print0 \
  | xargs -0 cp --parents -t "$D/experiments/recovery/publication_root" )
mkdir -p "$D/experiments/publication/results"
mkdir -p "$D/experiments/publication/results/figures"
cp "$ANALYSIS"/results.json "$ANALYSIS"/results_macros.tex "$D/experiments/publication/results/"
cp "$ANALYSIS"/figures/*.pdf "$D/experiments/publication/results/figures/"
# The tracked s1K prompts (MIT) and test mock data may ship; MedTrinity rows and any
# generated records may not.
if find "$D" \( -path '*vlm*' -o -path '*/results*' -o -path '*publication_root*' \) \
     \( -name '*.jsonl' -o -name '*.arrow' -o -name '*.parquet' -o -name '*.png' -o -name '*.jpg' \) | grep -q .; then
  echo "refusing: dataset or generated-record files in the archive" >&2; exit 1
fi

# The output audit keeps short excerpts of the spot-checked rows; MedTrinity-derived ones may
# not be redistributed, so keep only their ids.
python3 - "$D/experiments/publication/checks/out_audit.json" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for wl, rows in d["spot_checks_seed_20261216"].items():
    if "MedTrinity" in wl:
        for rid in rows:
            rows[rid] = {path: "<withheld: MedTrinity-derived output>" for path in rows[rid]}
json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
PY

# Anonymize text files.
find "$D" -type f \( -name '*.png' -o -name '*.pdf' \) -prune -o -type f -print0 | xargs -0 sed -i -E \
  -e 's#/lightscratch/users/[a-z0-9]+/utilities/test_ground/mmirage-pub-recovery#<recovery-root>#g' \
  -e 's#/lightscratch/users/[a-z0-9]+/utilities/test_ground/mmirage-pub#<repo>#g' \
  -e 's#/lightscratch/users/[a-z0-9]+/utilities/test_ground#<workdir>#g' \
  -e 's#/lightscratch/users/[a-z0-9]+/hf#<hf-home>#g' \
  -e 's#/lightscratch/users/[a-z0-9]+#<home>#g' \
  -e 's#/lightscratch#<shared-storage>#g' \
  -e 's#/capstor/store/cscs/swissai/a127/homes/\$\{USER\}/hf#${HOME}/.cache/huggingface#g' \
  -e 's#meditron-fab-[a-z0-9-]+#gpu-node#g' \
  -e 's#Meditron team#Anonymous authors#g' \
  -e 's#(EPFLiGHT|LiGHTers-playground|lighters-playground|fabnemEPFL)#anonymous#g' \
  -e 's#Run:ai pod#container#g' -e 's#Run:ai#container#g' \
  -e 's#[Cc]lariden#cluster#g' -e 's#CSCS#HPC site#g' -e 's#/capstor#/store#g' -e 's#/iopsstor#/scratch#g'

# Commit hashes of this repository (full or abbreviated) would lead to the public repository,
# and GPU UUIDs identify the machines. Model and dataset revisions are kept: they are not
# commits of this repository.
git -C "$REPO" rev-list --all > "$STAGE/commits.txt"
cat > "$STAGE/ids.py" <<'PY'
import re
HEX = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{7,40}(?![0-9A-Fa-f])")
UUID = re.compile(r"GPU-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}")
BINARY = {".png", ".pdf", ".svg", ".ico"}
def load(path):
    by7 = {}
    for c in open(path).read().split():
        by7.setdefault(c[:7], []).append(c)
    return lambda h: any(c.startswith(h.lower()) for c in by7.get(h[:7].lower(), []))
PY
# An all-digit token is far more likely a number than an abbreviated commit, so it is never
# replaced; the check below lists any that match a commit for a human to look at.
python3 - "$D" "$STAGE/commits.txt" "$STAGE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[3]); from ids import HEX, UUID, BINARY, load
root, is_commit = Path(sys.argv[1]), load(sys.argv[2])
for p in root.rglob("*"):
    if not p.is_file() or p.suffix in BINARY:
        continue
    try:
        s = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    t = HEX.sub(lambda m: "<commit>" if is_commit(m.group()) and not m.group().isdigit() else m.group(), s)
    t = UUID.sub("GPU-<uuid>", t)
    if t != s:
        p.write_text(t, encoding="utf-8")
PY
LEFT="$(python3 - "$D" "$STAGE/commits.txt" "$STAGE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[3]); from ids import HEX, UUID, load
root, is_commit = Path(sys.argv[1]), load(sys.argv[2])
for p in root.rglob("*"):
    rel = str(p.relative_to(root))
    text = rel + "\n" + (p.read_bytes().decode("latin-1") if p.is_file() else "")
    hits = {h for h in HEX.findall(text) if is_commit(h)}
    if UUID.search(text) or any(not h.isdigit() for h in hits):
        print(rel)
    for h in sorted(h for h in hits if h.isdigit()):
        print(f"note: {rel} contains {h}, a number that is also a commit prefix; left as is", file=sys.stderr)
PY
)"
if [[ -n "$LEFT" ]]; then echo "commit hashes or GPU UUIDs remain in:" >&2; echo "$LEFT" >&2; exit 1; fi


LEFT="$(grep -rIilE 'lightscratch|fabnem|epfl|meditron|lighters|cscs|clariden|capstor|swissai|/users/nemo|run:ai' "$D" || true)"
if [[ -n "$LEFT" ]]; then echo "identifying strings remain in:" >&2; echo "$LEFT" >&2; exit 1; fi
rm -f "$OUT"; (cd "$STAGE" && zip -qrX "$OUT" mmirage)
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
