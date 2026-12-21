#!/usr/bin/env bash
# One explicit stage per invocation. From the WRemnants root inside v72,
# after source setup.sh. Use --nv for the fit stages on a GPU worker.
set -eo pipefail
stage=${1:?choose hist, setup-ss, setup-mass, fit-ss or fit-mass}
shift
base=${INSITU_BASE:-/ceph/submit/data/user/d/david_w/WMassAnalysis}
h=$base/histmaker_results
out=${INSITU_OUT:-$base/261221_inSitu_WZ}
nano=${INSITU_NANO:-$base/261221_rabbitVerusJax/wz8/nano}
eff=$h/260721_inSituEfficiencies
zeff=${INSITU_ZEFF:-$eff/insitu_effMC_Zmumu.pkl.lz4}
utq=${INSITU_UTQ:-$eff/mz_dilepton_maxFiles_m1_effMC.hdf5}
weff=${INSITU_WEFF:-$h/260818_inSituEfficiencies/insitu_effMC_Wmunu.pkl.lz4}
sf=${INSITU_SF:-/work/submit/david_w/engaging_stage/sf/insitu_effSF_iter2.pkl.lz4}
z=$out/hist/mz_dilepton_OS_SS.hdf5
w=${INSITU_W:-$h/261214_inSitu_topTheorySysts/mw_with_mu_eta_pt_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_topSysts_W.hdf5}

case "$stage" in
    hist)
        # Optional further arguments are physical mll bin edges in GeV.
        python3 -u scripts/histmakers/mz_dilepton.py \
            -o "$out/hist" -p OS_SS --forceDefaultName --maxFiles -1 \
            -j "${SLURM_CPUS_PER_TASK:-8}" --nanoVersion v9 --dataPath "$nano" \
            --pt 39 26 65 --axes ptll yll --csVarsHist --muonScaleVariation onnxReweight \
            --insituEffMCFile "$zeff" --utQuantileFile "$utq" \
            --insituSFFile "$sf" --insituMassBins "$@" --sequentialEventLoops \
            --noAuxiliaryHistograms --excludeProcs DYlowMass QCD Quarkonia
        ;;
    setup-ss|setup-mass)
        method=${stage#setup-}
        if [[ $method == ss ]]; then
            extra=(--insituSSFile "$z")
            mass=
        else
            extra=(--insituMassFit)
            mass=-mll
        fi
        python3 -u scripts/rabbit/setupRabbit.py -i "$z" "$z" "$z" "$z" "$w" \
            --baseName nominal failIso failHLT failID nominal \
            --fitvar ptll-yll-cosThetaStarll_quantile-phiStarll_quantile \
                "eta-pt-recoUT_quantile$mass" "eta-pt-recoUT_quantile-charge$mass" \
                "eta-pt-charge$mass" eta-pt-charge-relIso-mt \
            --muonInsituEfficiency --fakeEstimation none --insituEffMCFile "$zeff" "$weff" \
            --insituSFFile "$sf" --decorrelateMuonCalibration --massConstraintModeZ constrained \
            --realData "${extra[@]}" -o "$out/cards/$method" "$@"
        ;;
    fit-ss|fit-mass)
        method=${stage#fit-}
        card=$out/cards/$method/Combination_ZMassDileptonWMass/Combination.hdf5
        if [[ $method == ss ]]; then
            group=eta:abs:0:1.2:2.4
            models=(
                --paramModel wremnants.postprocessing.insitu_axes.InsituProbeModel ss_failIso,ch1 Fake@failIso pt,recoUT_quantile eta 1,2:2 none
                --paramModel wremnants.postprocessing.insitu_axes.InsituProbeModel ss_failHLT,ch2 Fake@failHLT pt,recoUT_quantile eta 3,4
                    "$group" "$group" "$group" "$group" "$group" none
                --paramModel wremnants.postprocessing.insitu_axes.InsituProbeModel ss_failID,ch3 Fake@failID pt eta 1 none
            )
        else
            model=wremnants.postprocessing.insitu_mass.InsituMassModel
            models=(--paramModel "$model" ch1 failIso --paramModel "$model" ch2 failHLT
                    --paramModel "$model" ch3 failID)
        fi
        python3 -u rabbit/bin/rabbit_fit.py "$card" -o "$out/fit/$method" -t 0 \
            --paramModel SmoothExtendedABCDIsoMT Fake ch4 "${models[@]}" "$@"
        ;;
    *)
        echo "Unknown stage $stage" >&2
        exit 2
        ;;
esac
