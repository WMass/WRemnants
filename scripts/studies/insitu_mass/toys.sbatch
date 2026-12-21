#!/usr/bin/env bash
#SBATCH --partition=submit
#SBATCH --job-name=zmlltoys
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --array=0-11%6

set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export toy_stage=toys
case ${1:-} in
    pooling|merged|pt_validation|transfer_toys|enriched|flexibility)
        export toy_stage="$1"
        shift
        ;;
esac
exec singularity exec --bind /tmp,/home/submit,/work/submit,/ceph/submit,/scratch/submit,/cvmfs \
    /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:v72 \
    bash -c 'source setup.sh && python3 -u "scripts/studies/insitu_mass/$toy_stage.py" --slot "$SLURM_ARRAY_TASK_ID" "$@"' bash "$@"
