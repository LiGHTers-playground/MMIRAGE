#!/bin/bash
# Example SLURM job running the mock config on 4 shards. Submit with your
# account (and reservation, if any) given on the command line:
#   MMIRAGE_ACCOUNT=<account> sbatch -A <account> examples/slurm/mock_data.sh
# `mmirage run` with execution_params.mode: slurm generates such jobs for you.
#SBATCH --job-name=mmirage-vision-test
#SBATCH --output=R-%x.%A_%a.out
#SBATCH --error=R-%x.%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --time=11:59:59
#SBATCH --array=0-3

# --- outputs & config ---
export ROOT=$SCRATCH/mmirage_vision_test
export SHARDS_ROOT="$ROOT/shards"
export MERGED_DIR="$ROOT/merged"
export CFG=$MMIRAGE_PATH/configs/config_mock_vision.yaml

# HF cache/home
export HF_HOME=$SCRATCH/hf

mkdir -p "$SHARDS_ROOT"
mkdir -p "$MERGED_DIR"

export CMD="python -m mmirage.shard_process --config $CFG --shard-id $SLURM_ARRAY_TASK_ID"

SRUN_ARGS=" \
  --cpus-per-task $SLURM_CPUS_PER_TASK \
  --jobid $SLURM_JOB_ID \
  --wait 60 \
  -A ${MMIRAGE_ACCOUNT:?set MMIRAGE_ACCOUNT to your SLURM account} \
  ${MMIRAGE_RESERVATION:+--reservation $MMIRAGE_RESERVATION} \
  --environment /users/$USER/.edf/mmirage.toml
  "
# bash -c is needed for the delayed interpolation of env vars to work
srun $SRUN_ARGS bash -c "$CMD"
echo "END TIME: $(date)"
