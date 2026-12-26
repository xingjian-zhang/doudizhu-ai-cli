#!/usr/bin/env bash
#SBATCH --job-name=ddz-datagen
#SBATCH --account=qmei0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/logs/%x_%j.out
#SBATCH --error=/scratch/qmei_root/qmei0/jimmyzxj/doudizhu_research/logs/%x_%j.err

set -euo pipefail
REPO=/home/jimmyzxj/projects/doudizhu-ai-cli
PY=$REPO/.venv/bin/python
cd "$REPO"

echo "Host: $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-36}, Date: $(date)"
exec "$PY" research/gen_selfplay_data.py "$@"
