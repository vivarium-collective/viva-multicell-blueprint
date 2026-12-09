#!/bin/bash
# Sego 2022 baseline: paper-scale replica ensembles as a SLURM job array.
# One array task = one replica (serial, single core). Output npz files land in
# workspace/studies/sego-*/results/runs/<tag>/repNNN.npz; finished replicas are skipped
# on resubmit, so the array is safe to rerun.
#
#   cd <workspace checkout>
#   N=$(python scripts/sego2022_baseline.py batch workspace/investigations/sego2022-baseline/plans/paper_scale.json --count)
#   sbatch --array=0-$((N-1))%100 workspace/investigations/sego2022-baseline/hpc/sego2022_array.sbatch
#
# Indices 0-230 are the 1 mm (500x500) runs (hours each); 231-280 are Fig 3 (175x175, minutes).
# Site-specific lines are marked EDIT.
#SBATCH --job-name=sego2022
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=logs/sego2022_%A_%a.out
##SBATCH --partition=EDIT
##SBATCH --account=EDIT

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SEGO_PROGRESS_MCS=720            # progress line every half simulated day
PLAN=${PLAN:-workspace/investigations/sego2022-baseline/plans/paper_scale.json}

# EDIT: activate an environment that has this workspace's deps, the simulator
# (viva-multicell-blueprint-sim, branch tasnif_working) and viva-cpm installed.
source .venv/bin/activate

python scripts/sego2022_baseline.py batch "$PLAN" --index "$SLURM_ARRAY_TASK_ID"
