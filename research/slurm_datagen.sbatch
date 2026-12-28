#!/usr/bin/env bash
#SBATCH --job-name=ddz-datagen
#SBATCH --account=qmei0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY=${PYTHON:-.venv/bin/python}

echo "Host: $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-1}, Date: $(date)"
exec "$PY" research/gen_selfplay_data.py "$@" --procs "${SLURM_CPUS_PER_TASK:-1}"
