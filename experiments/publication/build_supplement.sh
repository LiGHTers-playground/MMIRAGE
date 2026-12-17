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

git -C "$REPO" archive HEAD docker docs experiments scripts src tests configs \
  .gitignore .pre-commit-config.yaml docker-compose.yml LICENSE \
  mmirage_logo_with_text.png mmirage_logo_with_text.svg pyproject.toml README.md | tar x -C "$D"
# Site-specific files with no role in the experiments.
rm -f "$D/docker/Dockerfile.cscs" "$D/experiments/smoke/AGENT_PROMPT.md" "$D/experiments/publication/build_supplement.sh"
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

cat > "$D/REPRODUCE.md" <<'EOF'
# Reproducing the paper's measurements

This archive is the MMIRAGE revision that was measured (library code unchanged since the
measured commit), the benchmark harness in `experiments/`, and the result summaries the
paper's numbers and figures are generated from.

- `experiments/publication/README.md`, `PROTOCOL.md`, `ENVIRONMENTS.md`: protocol, pinned
  environments (one uv venv per framework) and model/dataset revisions.
- `experiments/publication/run_h100.sh`: scaling (1/2/4 GPUs), text shortening, VLM
  enrichment, endpoint overhead (250/500/1,000 prompts) and shard recovery on four H100.
- `experiments/publication/run_a100.sh`: the same matrix except recovery on four A100,
  reusing the H100-prepared workloads.
- `experiments/sglang_overhead/scripts/run.py --frameworks raw_sglang,mmirage_sglang,data_designer
  --rotate-order --data-designer-python <venv with data-designer==1.2.0 and transformers>`:
  the three-client endpoint comparison.
- `experiments/publication/analyze.py`: rebuilds `results.json`, the LaTeX macros and the
  figures from the result summaries
  (`--recovery-root experiments/recovery/publication_root`).
- `experiments/publication/checks/`: output audit, cross-path agreement and VLM input checks.

Data: all datasets and models are downloaded from the Hugging Face Hub at the pinned
revisions by the workload-preparation scripts. MedTrinity-25M is gated: accept its terms on
the Hub and set `HF_TOKEN`. The archive redistributes no dataset rows, images, captions or
generated records; result folders contain metrics, energy logs and metadata only. Paths in
the metadata are replaced by placeholders such as `<repo>`.
EOF

LEFT="$(grep -rIilE 'lightscratch|fabnem|epfl|meditron|lighters|cscs|clariden|capstor|swissai|/users/nemo' "$D" || true)"
if [[ -n "$LEFT" ]]; then echo "identifying strings remain in:" >&2; echo "$LEFT" >&2; exit 1; fi
rm -f "$OUT"; (cd "$STAGE" && zip -qrX "$OUT" mmirage)
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
