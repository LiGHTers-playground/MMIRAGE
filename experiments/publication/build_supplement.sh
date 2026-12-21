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
( cd "$MIRROR/mmirage-pub" && find experiments -type f \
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
json.dump(d, open(p, "w"), indent=2, ensure_ascii=False)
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
  -e 's#[Cc]lariden#cluster#g' -e 's#CSCS#HPC site#g' -e 's#/capstor#/store#g' -e 's#/iopsstor#/scratch#g'


LEFT="$(grep -rIilE 'lightscratch|fabnem|epfl|meditron|lighters|cscs|clariden|capstor|swissai|/users/nemo' "$D" || true)"
if [[ -n "$LEFT" ]]; then echo "identifying strings remain in:" >&2; echo "$LEFT" >&2; exit 1; fi
rm -f "$OUT"; (cd "$STAGE" && zip -qrX "$OUT" mmirage)
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
