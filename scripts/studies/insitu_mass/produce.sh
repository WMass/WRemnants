#!/usr/bin/env bash
# Run on a compute host from the WRemnants root. Unscaled histograms keep ST
# and semileptonic ttbar distinct and allow an independent luminosity check.
set -euo pipefail
base=${MASS_BASE:-/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass}
eff=/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/260721_inSituEfficiencies
central=/work/submit/david_w/engaging_stage/sf/insitu_effSF_iter2.pkl.lz4
out="$base/hist"
mode=${3:-grid}
case "$mode" in
    grid) ;;
    tags) out="$base/tags/hist" ;;
    *) echo "Unknown histogram projection $mode" >&2; exit 2 ;;
esac
tag=${1:?choose smoke, data, z, ewk, otherdy, w, top or qcd}
threads=${2:-${SLURM_CPUS_PER_TASK:-8}}
max=-1
case "$tag" in
    smoke) samples=(SingleMuon Zmumu TTSemileptonic QCDmuEnrichPt15); max=1 ;;
    data) samples=(SingleMuon) ;;
    z) samples=(Zmumu) ;;
    otherdy) samples=(Zmumu0p2to2 Zmumu2to10 Zmumu10to50 Ztautau Ztautau10to50) ;;
    ewk) samples=(GGToMuMuMass5to50 GGToLL QGToDYQTo2Mu QGToWQToMuNu
                  WWTo2L2Nu WWTo1L1Nu2Q WZTo3LNu WZTo2Q2L WZTo1L1Nu2Q ZZTo2L2Nu ZZTo2Q2L) ;;
    top) samples=(TTLeptonic TTSemileptonic SingleTschanLepDecays SingleTtWAntitop
                  SingleTtWTop SingleTtchanAntitop SingleTtchanTop) ;;
    w) samples=(Wplusmunu Wminusmunu Wplustaunu Wminustaunu) ;;
    qcd) samples=(QCDmuEnrichPt15) ;;
    *) echo "Unknown sample group $tag" >&2; exit 2 ;;
esac
if [[ -z ${SINGULARITY_CONTAINER:-}${APPTAINER_CONTAINER:-} ]]; then
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    exec singularity exec --bind /tmp,/work/submit,/home/submit,/ceph/submit,/scratch/submit,/cvmfs \
        /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:v72 \
        bash "$0" "$tag" "$threads" "$mode"
fi
set +u
source setup.sh
set -u
mkdir -p "$out"
source_data=/scratch/submit/cms/wmass/NanoAOD
if [[ $tag == otherdy ]]; then
    python3 -u scripts/studies/insitu_mass/prepare.py --base "$base" --freeze-dy
    source_data="$base/dy_snapshot"
fi
python3 -u scripts/histmakers/mz_dilepton.py -o "$out" -p "$tag" --forceDefaultName \
    --insituMassStudy "$mode" --pt 39 26 65 --mll 60 120 --mllBinWidth 0.5 --axes ptll yll \
    --insituEffMCFile "$eff/insitu_effMC_Zmumu.pkl.lz4" \
    --utQuantileFile "$eff/mz_dilepton_maxFiles_m1_effMC.hdf5" --insituSFFile "$central" \
    --dataPath "$source_data" --excludeProcs DYlowMass Quarkonia --filterProcs "${samples[@]/%/_2016PostVFP}" \
    --noScaleToData --maxFiles "$max" -j "$threads"
test -s "$out/mz_dilepton_$tag.hdf5"
