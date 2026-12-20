import copy

from wremnants.utilities import common

lumicsv = f"{common.data_dir}/bylsoutput.csv"
lumijson = (
    f"{common.data_dir}/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt"
)

dataDict = {
    "SingleMuon_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/SingleMuon/Nano{NANO_VERSION}Run2016FDataPostVFP_{NANO_PROD_TAG}",
            "{BASE_PATH}/SingleMuon/Nano{NANO_VERSION}Run2016GDataPostVFP_{NANO_PROD_TAG}",
            "{BASE_PATH}/SingleMuon/Nano{NANO_VERSION}Run2016HDataPostVFP_{NANO_PROD_TAG}",
        ],
        "group": "Data",
        "lumicsv": lumicsv,
        "lumijson": lumijson,
    },
    "MuOnia_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/MuOnia/Run2016F-UL2016_MiniAODv2_NanoAODv9-v1",
            "{BASE_PATH}/MuOnia/Run2016G-UL2016_MiniAODv2_NanoAODv9-v1",
            "{BASE_PATH}/MuOnia/Run2016H-UL2016_MiniAODv2_NanoAODv9-v1",
        ],
        "group": "Data",
        "lumicsv": lumicsv,
        "lumijson": lumijson,
        "auxiliary": True,
    },
    "Charmonium_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/Charmonium/Run2016F-UL2016_MiniAODv2_NanoAODv9-v1",
            "{BASE_PATH}/Charmonium/Run2016G-UL2016_MiniAODv2_NanoAODv9-v1",
            "{BASE_PATH}/Charmonium/Run2016H-UL2016_MiniAODv2_NanoAODv9-v1",
        ],
        "group": "Data",
        "lumicsv": lumicsv,
        "lumijson": lumijson,
        "auxiliary": True,
    },
    "Zmumu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/DYJetsToMuMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_DYJetsToLL,
        "group": "Zmumu",
    },
    "Zmumu10to50_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/DYJetsToMuMu_M-10to50_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_DYJetsToLLMass10to50,
        "group": "Zmumu",
    },
    # private production (2026) with the custom NanoAOD; the generator cut Born pT(ll) > 10 GeV
    # limits the low-pT coverage of the 2-10 GeV mass slice.
    # The PDF weights are in other LHE weight groups (theory_utils.pdfMap_private2026).
    # Generated with largeptscales 1 (scales ~ pT(ll) at large pT(ll)) as nominal, see
    # theory_utils.datasets_largeptscales_nominal. NanoAOD merged to 250 jobs per file.
    "Zmumu2to10_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/DYJetsToMuMu_M-2to10_BornPt-10_largePtScales_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_DYJetsToMuMuMass2to10BornPt10,
        "group": "Zmumu",
    },
    # private production (2026) below 2 GeV, 2 m_mu < m < 2 GeV (generated from 0.2115 GeV),
    # same generator setup and weights as the 2-10 GeV sample (largeptscales nominal, Born
    # pT > 10 GeV), plus an LHE pre-selection on the kinematics the shower can reach and a GEN
    # filter on a muon with pT > 20 GeV, |eta| < 2.5 (no events without such a muon). The
    # cross section is that of the filtered sample, from event counts (the analysis uses only
    # the sign of the event weight). Massless muons in the matrix element: corrected with the
    # threshold factor (theory_utils.datasets_lepton_mass_threshold)
    "Zmumu0p2to2_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/DYJetsToMuMu_M-0p2to2_BornPt-10_largePtScales_H2ErratumFix_LHEPresel_MuFilterPt20_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_DYJetsToMuMuMass0p2to2BornPt10MuFilterPt20,
        "group": "Zmumu",
    },
    # the first 20M events of the same production, with the default MiNNLO scales: validation
    "Zmumu2to10DefaultScales_2016PostVFP": {
        "filepaths": [
            "/ceph/submit/data/user/d/david_w/MC_Production/261011_DYMM_M2to10/results/nano_merged",
        ],
        "xsec": common.xsec_DYJetsToMuMuMass2to10BornPt10DefaultScales,
        "group": "Zmumu",
        "auxiliary": True,
    },
    "Ztautau_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/DYJetsToTauTau_M-50_AtLeastOneEorMuDecay_H2ErratumFix_PDF_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        # At least one tau->e or mu decay, so everything that's not all other decays
        "xsec": common.xsec_DYJetsToLL * common.Z_TAU_TO_LEP_RATIO,
        "group": "Ztautau",
    },
    "Wplusmunu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WplusJetsToMuNu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WplusJetsToLNu,
        "group": "Wmunu",
    },
    "Wminusmunu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WminusJetsToMuNu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WminusJetsToLNu,
        "group": "Wmunu",
    },
    "Wplustaunu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WplusJetsToTauNu_TauToMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.BR_TAUToMU * common.xsec_WplusJetsToLNu,
        "group": "Wtaunu",
    },
    "Wminustaunu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WminusJetsToTauNu_TauToMu_H2ErratumFix_PDFExt_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.BR_TAUToMU * common.xsec_WminusJetsToLNu,
        "group": "Wtaunu",
    },
    "TTLeptonic_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 88.29,
        "group": "Top",
    },
    "TTSemileptonic_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 366.34,
        "group": "Top",
    },
    "SingleTschanLepDecays_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ST_s-channel_4f_leptonDecays_TuneCP5_13TeV-amcatnlo-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 3.609,
        "group": "Top",
    },
    "SingleTtWAntitop_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ST_tW_antitop_5f_NoFullyHadronicDecays_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 19.55,  # 35.85 * (1.0-((1-0.1086*3)*(1-0.1086*3))) = 19.5 pb
        "group": "Top",
    },
    "SingleTtWTop_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ST_tW_top_5f_NoFullyHadronicDecays_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 19.55,
        "group": "Top",
    },
    "SingleTtchanAntitop_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ST_t-channel_antitop_5f_InclusiveDecays_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 80.0,
        "group": "Top",
    },
    "SingleTtchanTop_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ST_t-channel_top_5f_InclusiveDecays_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 134.2,
        "group": "Top",
    },
    # inclusive samples, keep for reference
    # 'WWPostVFP' : {
    #                 'filepaths' :
    #                 ["{BASE_PATH}/BKGV9/WW_TuneCP5_13TeV-pythia8"],
    #                 'xsec' : 118.7,
    #                 'group' : "Diboson",
    # },
    # 'WZPostVFP' : {
    #                 'filepaths' :
    #                 ["{BASE_PATH}/BKGV9/WZ_TuneCP5_13TeV-pythia8"],
    #                 'xsec' : 47.026760,  # to check, taken from WZTo1L1Nu2Q dividing by BR: 10.71/(3*0.1086)/(1-3*0.033658-0.2)
    #                 'group' : "Diboson",
    # },
    ##
    "WWTo2L2Nu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WWTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_WWTo2L2Nu,
        "group": "Diboson",
    },
    "WWTo1L1Nu2Q_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WWTo1L1Nu2Q_4f_TuneCP5_13TeV-amcatnloFXFX-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_WWTo1L1Nu,
        "group": "Diboson",
    },
    "WZTo3LNu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WZTo3LNu_TuneCP5_13TeV-amcatnloFXFX-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_WZTo3LNu,
        "group": "Diboson",
    },
    "WZTo2Q2L_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WZTo2Q2L_mllmin4p0_TuneCP5_13TeV-amcatnloFXFX-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_WZTo2Q2L,
        "group": "Diboson",
    },
    "WZTo1L1Nu2Q_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WZTo1L1Nu2Q_4f_TuneCP5_13TeV-amcatnloFXFX-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_WZTo1L1Nu2Q,
        "group": "Diboson",
    },
    "ZZTo2L2Nu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ZZTo2L2Nu_TuneCP5_13TeV_powheg_pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_ZZTo2L2Nu,
        "group": "Diboson",
    },
    "ZZTo2Q2L_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/ZZTo2Q2L_mllmin4p0_TuneCP5_13TeV-amcatnloFXFX-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": common.xsec_ZZTo2Q2L,
        "group": "Diboson",
    },
    "QCDmuEnrichPt15_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/QCD_Pt-20_MuEnrichedPt15_TuneCP5_13TeV-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}"
        ],
        "xsec": 238800,
        "group": "QCD",
    },
    "GGToMuMuMass5to50_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/GGToMuMu_M-5To50_TuneCP5_13TeV-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_GGtoMuMu,
        "group": "PhotonInduced",
    },
    # unfiltered ee, mumu and tautau (366 pb of mumu, as GGToMuMu before its generator
    # filter), auxiliary: the filtered GGToMuMu sample above has far more events at the
    # muon pt of the analyses
    "GGToLLMass5to50_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/GGToLL_M-5To50_TuneCP5_13TeV-pythia8/NanoV9MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 9.448e02,
        "group": "PhotonInduced",
        "auxiliary": True,
    },
    "GGToLL_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/GGToLL_TuneCP5_13TeV-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 14.93,
        "group": "PhotonInduced",
    },
    # the inclusive (e, mu, tau) photon-induced V+q samples are auxiliary: the muon-only
    # samples below have ~14x more events in the muon channels
    "QGToDYQTo2L_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/QGToDYQTo2L_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 1.373,
        "group": "PhotonInduced",
        "auxiliary": True,
    },
    "QGToWQToLNu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/QGToWQToLNu_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 4.224e01,
        "xsec_up": 4.827e01,
        "xsec_dn": 3.588e01,
        "group": "PhotonInduced",
        "auxiliary": True,
    },
    # muon-only versions (SMP-RunIISummer20UL16GEN-00076/00077, 0.4M and 3.5M events) with
    # a generator filter: a status-1 muon with pT > 15 GeV and |eta| < 2.6. Cross sections
    # from GenXSecAnalyzer on the full MiniAOD: before the filter 0.4592 pb and 14.07 pb
    # (one third of the inclusive samples), filter efficiency 0.7179 +- 0.0006 and
    # 0.7337 +- 0.0002
    "QGToDYQTo2Mu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/QGToDYQTo2Mu_TuneCP5_13TeV-pythia8-photos/NanoV9MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 3.297e-01,
        "group": "PhotonInduced",
    },
    "QGToWQToMuNu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/QGToWQToMuNu_TuneCP5_13TeV-pythia8-photos/NanoV9MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": 1.032e01,
        # the relative variations of the inclusive sample
        "xsec_up": 1.032e01 * 4.827 / 4.224,
        "xsec_dn": 1.032e01 * 3.588 / 4.224,
        "group": "PhotonInduced",
    },
    "WtoNMuMass5_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WtoNMu_MN-5-V-0p001_TuneCP5_13TeV_madgraph-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WtoNMu,
        "group": "WtoNMu",
        "auxiliary": True,
    },
    "WtoNMuMass10_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WtoNMu_MN-10-V-0p001_TuneCP5_13TeV_madgraph-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WtoNMu,
        "group": "WtoNMu",
        "auxiliary": True,
    },
    "WtoNMuMass30_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WtoNMu_MN-30-V-0p001_TuneCP5_13TeV_madgraph-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WtoNMu,
        "group": "WtoNMu",
        "auxiliary": True,
    },
    "WtoNMuMass50_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WtoNMu_MN-50-V-0p001_TuneCP5_13TeV_madgraph-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WtoNMu,
        "group": "WtoNMu",
        "auxiliary": True,
    },
    "WtoMuNuSMEFT_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/WtoMuNu_nuSMEFT_MNu-0p1_Lambda-246_TuneCP5_13TeV_madgraph-pythia8/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_WtoNMu,
        "group": "WtoNMu",
        "auxiliary": True,
    },
    "YnSToMuMu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/YnSToMuMu_TuneCP5_13TeV-pythia8-evtgen+RunIISummer20UL16MiniAOD-106X_mcRun2_asymptotic_v13-v2+MINIAODSIM"
        ],
        "xsec": 3000,  # guessed on data vs. MC
        "group": "Upsilon",
        "auxiliary": True,
    },
    "Y1SToMuMu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/Upsilon1SToMuMu_Pt5_TuneCP5_13TeV_pythia8-EvtGen/NanoV9MCPostVFP_TrackFitV722_NanoProdv6/"
        ],
        "xsec": 700,  # guessed on data vs. MC
        "group": "Upsilon",
        "auxiliary": True,
    },
    "Y2SToMuMu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/Upsilon2SToMuMu_Pt5_TuneCP5_13TeV_pythia8-EvtGen/NanoV9MCPostVFP_TrackFitV722_NanoProdv6/"
        ],
        "xsec": 300,  # guessed on data vs. MC
        "group": "Upsilon",
        "auxiliary": True,
    },
    "Y3SToMuMu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/Upsilon3SToMuMu_Pt5_TuneCP5_13TeV_pythia8-EvtGen/NanoV9MCPostVFP_TrackFitV722_NanoProdv6/"
        ],
        "xsec": 200,  # guessed on data vs. MC
        "group": "Upsilon",
        "auxiliary": True,
    },
    "JpsiToMuMu_2016PostVFP": {
        "filepaths": [
            "{BASE_PATH}/JpsiToMuMu_JpsiPt8_TuneCP5_13TeV-pythia8/NanoV9MCPostVFP_TrackFitV722_NanoProdv6/"
        ],
        "xsec": 25000.0,  # guessed on data vs. MC
        "group": "JPsi",
        "auxiliary": True,
    },
    # private Pythia8 onia -> mu mu productions with a single-muon filter (pT > 20 GeV, |eta| < 2.5),
    # WMassNanoProduction#45. Decays are unpolarised; GenPart keeps the onium and chi states,
    # so direct and feed-down production can be told apart. Y(1S,2S,3S) are enabled by default
    # with unfolded by-helicity corrections and Y-specific isolation scale factors; J/psi and psi(2S)
    # remain auxiliary until validated on data.
    "Upsilon1SToMuMu_2016PostVFP": {  # Bottomonium:all = on, incl. chi_b and Y(2S, 3S) feed-down
        "filepaths": [
            "{BASE_PATH}/Upsilon1SToMuMu_MuFilterPt20_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_Upsilon1SToMuMuFilterPt20,
        "group": "Quarkonia",
        "auxiliary": False,
    },
    "Upsilon2SToMuMu_2016PostVFP": {  # incl. Y(3S) feed-down
        "filepaths": [
            "{BASE_PATH}/Upsilon2SToMuMu_MuFilterPt20_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_Upsilon2SToMuMuFilterPt20,
        "group": "Quarkonia",
        "auxiliary": False,
    },
    "Upsilon3SToMuMu_2016PostVFP": {  # direct only (no feed-down in Pythia)
        "filepaths": [
            "{BASE_PATH}/Upsilon3SToMuMu_MuFilterPt20_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_Upsilon3SToMuMuFilterPt20,
        "group": "Quarkonia",
        "auxiliary": False,
    },
    "JPsiToMuMu_2016PostVFP": {  # Charmonium:all = on, incl. chi_c and psi(2S) feed-down
        "filepaths": [
            "{BASE_PATH}/JPsiToMuMu_MuFilterPt20_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_JPsiToMuMuFilterPt20,
        "group": "Quarkonia",
        "auxiliary": True,
    },
    "Psi2SToMuMu_2016PostVFP": {  # direct only (no feed-down in Pythia)
        "filepaths": [
            "{BASE_PATH}/Psi2SToMuMu_MuFilterPt20_TuneCP5_13TeV-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
        ],
        "xsec": common.xsec_Psi2SToMuMuFilterPt20,
        "group": "Quarkonia",
        "auxiliary": True,
    },
}

# extended version with additional samples (but missing some pdf sets)
dataDict_extended = copy.deepcopy(dataDict)

dataDict_extended["Zmumu_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/DYJetsToMuMu_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)

dataDict_extended["Ztautau_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/DYJetsToTauTau_M-50_AtLeastOneEorMuDecay_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)

dataDict_extended["Wplusmunu_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/WplusJetsToMuNu_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)

dataDict_extended["Wminusmunu_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/WminusJetsToMuNu_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)

dataDict_extended["Wplustaunu_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/WplusJetsToTauNu_TauToMu_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)

dataDict_extended["Wminustaunu_2016PostVFP"]["filepaths"].extend(
    [
        "{BASE_PATH}/WminusJetsToTauNu_TauToMu_H2ErratumFix_TuneCP5_13TeV-powhegMiNNLO-pythia8-photos/Nano{NANO_VERSION}MCPostVFP_{NANO_PROD_TAG}",
    ]
)
