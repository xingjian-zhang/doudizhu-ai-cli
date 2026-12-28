#!/usr/bin/env bash
#SBATCH --job-name=ddz-eval
#SBATCH --account=qmei0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=36
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY=${PYTHON:-.venv/bin/python}

echo "Host: $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-1}, Date: $(date)"
if [[ "${1:-}" == eval ]]; then
    set -- "$@" --procs "${SLURM_CPUS_PER_TASK:-1}"
fi
exec "$PY" research/eval_suite.py "$@"
