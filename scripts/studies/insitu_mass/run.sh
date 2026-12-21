#!/usr/bin/env bash
# Entry point for the WRemnants v72 environment. Run from the repository root.
set -eo pipefail
here=scripts/studies/insitu_mass
base=${MASS_BASE:-/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass}
export MASS_BASE="$base"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=2 CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
if [[ -z ${SINGULARITY_CONTAINER:-}${APPTAINER_CONTAINER:-} ]]; then
    exec singularity exec --bind /tmp,/home/submit,/work/submit,/ceph/submit,/scratch/submit,/cvmfs \
        /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:v72 \
        bash "$0" "$@"
fi
source setup.sh
if [[ ${1:-} == response ]]; then
    shift
    exec bash "$here/response.sh" "$@"
fi
cd "$here"
mkdir -p "$base/logs"
stage=${1:?Stage is required}
shift
case "$stage" in
    test) python3 -m unittest -v test_massfit test_rabbit_model ;;
    reference) python3 -u prepare.py --base "$base" --reference ;;
    prepare) python3 -u prepare.py --base "$base" "$@" ;;
    response_fits) python3 -u response.py --base "$base" "$@" ;;
    scan|closure|occupancy|toys|pooling|merged|differential|by_pt|pt_validation|components|support|projection|rabbit_study|tags|partition|vp_check|turnon|transfer_fit|transfer_toys|enriched|flexibility)
        python3 -u "$stage.py" --base "$base" "$@" ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
