#!/bin/bash
#SBATCH --job-name=zMassInputs
#SBATCH --partition=submit
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --array=0-6%4
set -euo pipefail
samples=(z otherdy ewk top w qcd data)
hostname
date -u
tag=${samples[$SLURM_ARRAY_TASK_ID]}
echo "Producing $tag with $SLURM_CPUS_PER_TASK threads"
bash scripts/studies/insitu_mass/produce.sh "$tag" "$SLURM_CPUS_PER_TASK" "${1:-grid}"
date -u
