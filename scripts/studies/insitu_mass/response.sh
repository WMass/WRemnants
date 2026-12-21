#!/usr/bin/env bash
# Run the targeted diagnostic in the v72 container from the repository root.
set -euo pipefail
base=${MASS_BASE:-/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass}
eff=/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/260721_inSituEfficiencies
central=/work/submit/david_w/engaging_stage/sf/insitu_effSF_iter2.pkl.lz4
tag=response
if [[ ${2:--1} != -1 ]]; then tag=response_test; fi
python3 -u scripts/histmakers/mz_dilepton.py -o "$base/hist" -p "$tag" --forceDefaultName \
    --insituMassStudy response --pt 39 26 65 --mll 60 120 --mllBinWidth 0.5 --axes ptll yll \
    --insituEffMCFile "$eff/insitu_effMC_Zmumu.pkl.lz4" \
    --utQuantileFile "$eff/mz_dilepton_maxFiles_m1_effMC.hdf5" --insituSFFile "$central" \
    --dataPath /scratch/submit/cms/wmass/NanoAOD --excludeProcs DYlowMass Quarkonia \
    --filterProcs SingleMuon_2016PostVFP Zmumu_2016PostVFP \
    --noScaleToData --maxFiles "${2:--1}" -j "${1:-8}"
test -s "$base/hist/mz_dilepton_$tag.hdf5"
