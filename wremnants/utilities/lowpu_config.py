"""Era defaults for the low-pileup W and Z histmakers."""

import argparse
from dataclasses import dataclass

from wremnants.utilities import parsing

DEFAULT_ERA = "2017H"
RUN3_ERA = "2026_LowPU"
RUN3_MET_BRANCHES = {
    "RawPFMET": "RawPFMET",
    "DeepMETReso": "DeepMETResolutionTune",
    "DeepMETResp": "DeepMETResponseTune",
    "PuppiMET": "PuppiMET",
    "DeepMETPVRobust": "DeepMETPVRobust",
    "DeepMETPVRobustNoPUPPI": "DeepMETPVRobustNoPUPPI",
}


@dataclass(frozen=True)
class LowPUConfig:
    nano_version: str
    muon_stream: str
    electron_stream: str
    run3: bool
    w_pt_max: int

    def output_name(self, args, boson):
        if boson == "W":
            if self.run3:
                return f"w_lowpu26_{args.flavor}_{args.met}.hdf5"
            return f"mw_lowPU_{args.flavor}.hdf5"

        era = f"_{args.era}_{args.met}" if self.run3 else ""
        mode = "_metPerformance" if args.metPerformance else ""
        return f"mz_lowPU_{args.flavor}{era}{mode}.hdf5"


def parse_args(analysis_label, boson):
    era_parser = argparse.ArgumentParser(add_help=False)
    era_parser.add_argument("-e", "--era", default=DEFAULT_ERA)
    era_args, _ = era_parser.parse_known_args()
    run3 = era_args.era == RUN3_ERA

    parser, _ = parsing.common_parser(analysis_label)
    parser.set_defaults(era=DEFAULT_ERA, met="RawPFMET")
    if run3:
        # The Run 3 NanoAOD lacks the PDF weights for the pdfvars and pdfas corrections.
        parser.set_defaults(
            pdfs=["nnpdf31"], theoryCorr=["scetlib_dyturbo_CT18Z_N3p0LL_N2LO"]
        )

    if boson == "W":
        parser.set_defaults(pt=[34, 25, 1000])
        parser.add_argument(
            "--flavor", choices=["mu"] if run3 else ["mu", "e"], default="mu"
        )
        if run3:
            parser.set_defaults(aggregateGroups=["Diboson", "Top", "Wtaunu", "Wenu"])
            parser.add_argument(
                "--ptBins", type=int, default=4, help="Number of lepton pt bins"
            )
            parser.add_argument(
                "--etaBins", type=int, default=3, help="Number of lepton eta bins"
            )
        else:
            parser.add_argument(
                "--noGenMatchMC",
                action="store_true",
                help="Disable prompt lepton matching for non-QCD simulation",
            )
    else:
        parser.add_argument(
            "--flavor", choices=["mumu"] if run3 else ["mumu", "ee"], default="mumu"
        )
        parser.add_argument(
            "--metPerformance",
            action="store_true",
            help="Add MET recoil-component and vertex-count histograms",
        )
        parser.set_defaults(
            aggregateGroups=["Diboson", "Top", "Wtaunu", "Wmunu", "Wenu"]
        )

    args = parser.parse_args()
    if run3 and args.unfolding:
        parser.error(f"--unfolding is unsupported for {RUN3_ERA}")
    if run3 and not args.noRecoil and args.met != "RawPFMET":
        parser.error(
            "The low-pileup recoil calibration requires --met RawPFMET. "
            "Use --noRecoil to select a different MET."
        )
    config = (
        LowPUConfig("v15", "Muon", "EGamma", run3=True, w_pt_max=56)
        if run3
        else LowPUConfig("v12", "SingleMuon", "HighEGJet", run3=False, w_pt_max=56)
    )
    return args, config
