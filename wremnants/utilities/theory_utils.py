import copy
import glob
import os
import re

import lhapdf
import numpy as np

from rabbit import io_tools
from wremnants.utilities import common, samples
from wums import logging

logger = logging.child_logger(__name__)

pdfMap = {
    "nnpdf31": {
        "name": "pdfNNPDF31",
        "lha_name": "NNPDF31_nnlo_hessian_pdfas",
        "branch": "LHEPdfWeight",
        "combine": "symHessian",
        "entries": 101,
        "alphas": ["LHEPdfWeight[0]", "LHEPdfWeight[101]", "LHEPdfWeight[102]"],
        "alphasRange": "002",
        "inflation_factor_wmass": 3.0,
        "inflation_factor_alphaS": 3.0,
    },
    "ct18": {
        "name": "pdfCT18",
        "lha_name": "CT18NNLO",
        "branch": "LHEPdfWeightAltSet11",
        "combine": "asymHessian",
        "entries": 59,
        "alphas": [
            "LHEPdfWeightAltSet11[0]",
            "LHEPdfWeightAltSet11[59]",
            "LHEPdfWeightAltSet11[62]",
        ],
        "alphasRange": "002",
        "scale": 1 / 1.645,  # Convert from 90% CL to 68%
        "inflation_factor_wmass": 1.0,
        "inflation_factor_alphaS": 1.2,
    },
    "nnpdf30": {
        "name": "pdfNNPDF30",
        "lha_name": "NNPDF30_nnlo_as_0118_hessian",
        "branch": "LHEPdfWeightAltSet7",
        "combine": "symHessian",
        "entries": 101,
        "alphas": [
            "LHEPdfWeightAltSet13[0]",
            "LHEPdfWeightAltSet15[0]",
            "LHEPdfWeightAltSet16[0]",
        ],
        "alphasRange": "001",
        "inflation_factor_wmass": 1.0,  # not determined
        "inflation_factor_alphaS": 1.0,
    },
    "nnpdf40": {
        "name": "pdfNNPDF40",
        "lha_name": "NNPDF40_nnlo_hessian_pdfas",
        "branch": "LHEPdfWeightAltSet3",
        "combine": "symHessian",
        "entries": 51,
        "alphas": [
            "LHEPdfWeightAltSet3[0]",
            "LHEPdfWeightAltSet3[51]",
            "LHEPdfWeightAltSet3[52]",
        ],
        "alphasRange": "001",
        "inflation_factor_wmass": 5.0,
        "inflation_factor_alphaS": 5.0,
    },
    "pdf4lhc21": {
        "name": "pdfPDF4LHC21",
        "lha_name": "PDF4LHC21_40_pdfas",
        "branch": "LHEPdfWeightAltSet10",
        "combine": "symHessian",
        "entries": 41,
        "alphas": [
            "LHEPdfWeightAltSet10[0]",
            "LHEPdfWeightAltSet10[41]",
            "LHEPdfWeightAltSet10[42]",
        ],
        "alphasRange": "001",
        "inflation_factor_wmass": 1.0,
        "inflation_factor_alphaS": 2.0,
    },
    "msht20": {
        "name": "pdfMSHT20",
        "lha_name": "MSHT20nnlo_as118",
        "branch": "LHEPdfWeightAltSet12",
        "combine": "asymHessian",
        "entries": 65,
        "alphas": [
            "LHEPdfWeightAltSet12[0]",
            "LHEPdfWeightAltSet12[67]",
            "LHEPdfWeightAltSet12[70]",
        ],
        "alphasRange": "002",
        "inflation_factor_wmass": 1.5,
        "inflation_factor_alphaS": 2.2,
    },
    "msht20mcrange": {
        "name": "pdfMSHT20mcrange",
        "lha_name": "MSHT20nnlo_mcrange_nf5",
        "branch": "LHEPdfWeightAltSet12",
        "combine": "asymHessian",
        "entries": 9,
        "first_entry": 72,
    },
    "msht20mbrange": {
        "name": "pdfMSHT20mbrange",
        "lha_name": "MSHT20nnlo_mbrange_nf5",
        "branch": "LHEPdfWeightAltSet12",
        "combine": "asymHessian",
        "entries": 7,
        "first_entry": 81,
    },
    "msht20mcrange_renorm": {
        "name": "pdfMSHT20mcrange",
        "lha_name": "MSHT20nnlo_mcrange_nf5",
        "branch": "LHEPdfWeightAltSet12",
        "combine": "asymHessian",
        "entries": 9,
        "first_entry": 72,
        "renorm": True,
    },
    "msht20mbrange_renorm": {
        "name": "pdfMSHT20mbrange",
        "lha_name": "MSHT20nnlo_mbrange_nf5",
        "branch": "LHEPdfWeightAltSet12",
        "combine": "asymHessian",
        "entries": 7,
        "first_entry": 81,
        "renorm": True,
    },
    "msht20an3lo": {
        "name": "pdfMSHT20an3lo",
        "lha_name": "MSHT20an3lo_as118",
        "branch": "LHEPdfWeightAltSet24",
        "combine": "asymHessian",
        "entries": 105,
        "alphas": [
            "LHEPdfWeightAltSet24[0]",
            "LHEPdfWeightAltSet24[108]",
            "LHEPdfWeightAltSet24[111]",
        ],
        "alphasRange": "002",
        "inflation_factor_wmass": 1.5,
        "inflation_factor_alphaS": 1.5,
    },
    "ct18z": {
        "name": "pdfCT18Z",
        "lha_name": "CT18ZNNLO",
        "branch": "LHEPdfWeightAltSet11",
        "combine": "asymHessian",
        "entries": 59,
        "first_entry": 63,
        "alphas": [
            "LHEPdfWeightAltSet11[63]",
            "LHEPdfWeightAltSet11[122]",
            "LHEPdfWeightAltSet11[125]",
        ],
        "alphasRange": "002",
        "scale": 1 / 1.645,  # Convert from 90% CL to 68%
        "inflation_factor_wmass": 1.0,
        "inflation_factor_alphaS": 1.0,
    },
    "atlasWZj20": {
        "name": "pdfATLASWZJ20",
        "lha_name": "ATLASepWZVjet20-EIG",
        "branch": "LHEPdfWeightAltSet19",
        "combine": "asymHessian",
        "entries": 60,
        "alphas": ["LHEPdfWeight[0]", "LHEPdfWeight[41]", "LHEPdfWeight[42]"],
        "alphasRange": "002",
        "inflation_factor_wmass": 1.0,  # not determined
        "inflation_factor_alphaS": 1.0,  # not determined
    },
    "herapdf20": {
        "name": "pdfHERAPDF20",
        "lha_name": "HERAPDF20_NNLO_EIG",
        "branch": "LHEPdfWeightAltSet20",
        "combine": "asymHessian",
        "entries": 29,
        "alphas": [
            "LHEPdfWeightAltSet20[0]",
            "LHEPdfWeightAltSet22[0]",
            "LHEPdfWeightAltSet23[0]",
        ],  # alphas 116-120
        "alphasRange": "002",
        "inflation_factor_wmass": 4.0,
        "inflation_factor_alphaS": 3.5,
    },
    "herapdf20ext": {
        "name": "pdfHERAPDF20ext",
        "lha_name": "HERAPDF20_NNLO_VAR",
        "branch": "LHEPdfWeightAltSet21",
        "combine": "asymHessian",
        "entries": 14,
        "alphas": [
            "LHEPdfWeightAltSet20[0]",
            "LHEPdfWeightAltSet22[0]",
            "LHEPdfWeightAltSet23[0]",
        ],  # dummy AS
        "alphasRange": "002",
        "inflation_factor_wmass": 4.0,
        "inflation_factor_alphaS": 3.5,
    },
}


only_central_pdf_datasets = [
    "Wplusmunu_bugfix",
    "Wminusmunu_bugfix",
    "Zmumu_bugfix",
    "Zmumu_bugfix_slc7",
]


def _with_branches(pdf, branch, alphas=None, first_entry=None):
    info = copy.deepcopy(pdfMap[pdf])
    info["branch"] = branch
    if alphas is not None:
        info["alphas"] = alphas
    if first_entry is None:
        info.pop("first_entry", None)
    else:
        info["first_entry"] = first_entry
    return info


# PDF weights of the private UL16 MiNNLO productions of 2026 (DY->mumu with 2 < m < 10 GeV and
# DY->tautau with 10 < m < 50 GeV): every LHAPDF set, and every alpha_s variation, is its own LHE
# weight group, so the LHEPdfWeightAltSet numbering differs from the central samples, where e.g.
# CT18 and CT18Z share one group. The members within a set are in the same order as there.
# NNPDF3.0 and ATLASepWZVjet20 are not in these samples.
pdfMap_private2026 = {
    "nnpdf31": copy.deepcopy(pdfMap["nnpdf31"]),
    "nnpdf40": copy.deepcopy(pdfMap["nnpdf40"]),
    "pdf4lhc21": _with_branches(
        "pdf4lhc21",
        "LHEPdfWeightAltSet7",
        [
            "LHEPdfWeightAltSet7[0]",
            "LHEPdfWeightAltSet7[41]",
            "LHEPdfWeightAltSet7[42]",
        ],
    ),
    # CT18NNLO_as_0116/0117/0119/0120 are AltSet9-12
    "ct18": _with_branches(
        "ct18",
        "LHEPdfWeightAltSet8",
        [
            "LHEPdfWeightAltSet8[0]",
            "LHEPdfWeightAltSet9[0]",
            "LHEPdfWeightAltSet12[0]",
        ],
    ),
    # CT18ZNNLO_as_0116/0117/0119/0120 are AltSet14-17
    "ct18z": _with_branches(
        "ct18z",
        "LHEPdfWeightAltSet13",
        [
            "LHEPdfWeightAltSet13[0]",
            "LHEPdfWeightAltSet14[0]",
            "LHEPdfWeightAltSet17[0]",
        ],
    ),
    # MSHT20nnlo_as_smallrange (AltSet19): members 2 and 5 are alpha_s = 0.116 and 0.120
    "msht20": _with_branches(
        "msht20",
        "LHEPdfWeightAltSet18",
        [
            "LHEPdfWeightAltSet18[0]",
            "LHEPdfWeightAltSet19[2]",
            "LHEPdfWeightAltSet19[5]",
        ],
    ),
    "msht20mcrange": _with_branches(
        "msht20mcrange", "LHEPdfWeightAltSet20", first_entry=0
    ),
    "msht20mbrange": _with_branches(
        "msht20mbrange", "LHEPdfWeightAltSet21", first_entry=0
    ),
    "msht20mcrange_renorm": _with_branches(
        "msht20mcrange_renorm", "LHEPdfWeightAltSet20", first_entry=0
    ),
    "msht20mbrange_renorm": _with_branches(
        "msht20mbrange_renorm", "LHEPdfWeightAltSet21", first_entry=0
    ),
    # MSHT20an3lo_as118 (0-104) and MSHT20an3lo_as_smallrange (105-111) in one group, as in
    # the central samples (it is labelled MSHT20qed_nnlo_neutron_elastic in the NanoAOD)
    "msht20an3lo": _with_branches(
        "msht20an3lo",
        "LHEPdfWeightAltSet26",
        [
            "LHEPdfWeightAltSet26[0]",
            "LHEPdfWeightAltSet26[108]",
            "LHEPdfWeightAltSet26[111]",
        ],
    ),
    # HERAPDF20_NNLO_ALPHAS_116/120 are AltSet24/25
    "herapdf20": _with_branches(
        "herapdf20",
        "LHEPdfWeightAltSet22",
        [
            "LHEPdfWeightAltSet22[0]",
            "LHEPdfWeightAltSet24[0]",
            "LHEPdfWeightAltSet25[0]",
        ],
    ),
    "herapdf20ext": _with_branches(
        "herapdf20ext",
        "LHEPdfWeightAltSet23",
        [
            "LHEPdfWeightAltSet22[0]",
            "LHEPdfWeightAltSet24[0]",
            "LHEPdfWeightAltSet25[0]",
        ],
    ),
}

private2026_pdf_datasets = [
    "Zmumu0p2to2_2016PostVFP",
    "Zmumu2to10_2016PostVFP",
    "Zmumu2to10DefaultScales_2016PostVFP",
]

# datasets below the mass range of the QCD theory corrections (m > 10 GeV for the Z): the QCD
# corrections and their variations are not applied to them, the EW corrections are
datasets_without_qcd_corr = [
    "Zmumu0p2to2_2016PostVFP",
    "Zmumu2to10_2016PostVFP",
    "Zmumu2to10DefaultScales_2016PostVFP",
]

# datasets generated with largeptscales 1 as nominal: their MEParamWeightAltSet3 holds the
# default scales, so --highptscales leaves them as they are
datasets_largeptscales_nominal = [
    "Zmumu0p2to2_2016PostVFP",
    "Zmumu2to10_2016PostVFP",
]

# datasets whose MiNNLO QCD scale uncertainties by helicity (qcdScaleByHelicity) use their
# own helicity cross sections instead of the W or Z ones: the 2-10 GeV DY sample has a
# different scale choice (largeptscales) and is below the mass range of the Z file.
# Maps the dataset to the key of make_helicity_smoothing_helpers and the file (in
# data_dir/angularCoefficients) with its helicity cross sections from w_z_gen_dists.py
datasets_own_helicity_xsecs = {
    "Zmumu2to10_2016PostVFP": "Zmumu2to10",
    # default-scale validation sample: no helicity cross sections of its own, so no
    # qcdScaleByHelicity rather than the Z ones (it is below their mass range too)
    "Zmumu2to10DefaultScales_2016PostVFP": "Zmumu2to10DefaultScales",
    # 2 m_mu < m < 2 GeV: its LHE pre-selection and GEN muon filter sculpt the decay angles,
    # so it has no helicity cross sections of its own. It uses the 2-10 GeV ones, with their
    # mass bin extended down to 0 (own_helicity_xsecs_mass_edges): the angular coefficients
    # depend on m only through m/pT, which is small at the pT of the W selection
    "Zmumu0p2to2_2016PostVFP": "Zmumu0p2to2",
}
own_helicity_xsecs_files = {
    "Zmumu2to10": "w_z_helicity_xsecs_Zmumu2to10_largeptscales.hdf5",
    "Zmumu0p2to2": "w_z_helicity_xsecs_Zmumu2to10_largeptscales.hdf5",
}
# replaced edges of the massVgen axis of the helicity cross sections of a key of
# own_helicity_xsecs_files (same number of bins), for samples outside the mass range of the file
own_helicity_xsecs_mass_edges = {
    "Zmumu0p2to2": [0.0, 10.0],
}

# datasets generated with massless leptons in the matrix element close to the dilepton
# threshold: weighted with the threshold factor beta (3 - beta^2) / 2 of gamma* -> l l,
# beta = sqrt(1 - 4 m_l^2 / m_ll^2) at the LHE dilepton mass
datasets_lepton_mass_threshold = {
    "Zmumu0p2to2_2016PostVFP": 0.1056583755,  # muon mass (GeV)
}


def pdf_info_map(dataset, pdfset):
    infoMap = pdfMap_private2026 if dataset in private2026_pdf_datasets else pdfMap

    # Just ignore PDF variations for non W/Z samples and non-MiNNLO samples
    # whose LHEPdfWeightAltSet branches do not follow pdfMap
    if (
        pdfset is None
        or not (dataset[0] in ["W", "Z"] and dataset[1] not in ["W", "Z"])
        or "horace" in dataset
        or "winhac" in dataset
        or samples.is_bsm(dataset)
        or (pdfset != "nnpdf31" and dataset in only_central_pdf_datasets)
        or pdfset not in infoMap
    ):
        raise ValueError(f"Skipping PDF {pdfset} for dataset {dataset}")
    return infoMap[pdfset]


def pdfNamesSymHessian(entries, pdfset=""):
    return [f"pdf{i+1}{pdfset.replace('pdf', '')}" for i in range(entries)]


def pdfNamesAsymHessian(entries, pdfset=""):
    pdfNames = ["pdf0" + pdfset.replace("pdf", "")]
    if pdfset == "pdfHERAPDF20ext":
        entries -= 3
    pdfNames.extend(
        [
            f"pdf{int((j+2)/2)}{pdfset.replace('pdf', '')}{'Up' if j % 2 else 'Down'}"
            for j in range(entries - 1)
        ]
    )
    if pdfset == "pdfHERAPDF20ext":
        pdfNames.extend(
            [f"pdf{entries//2 + j}{pdfset.replace('pdf', '')}" for j in range(1, 4)]
        )
    return pdfNames


def valid_theory_corrections():
    corr_files = glob.glob(common.data_dir + "TheoryCorrections/*Corr*.pkl.lz4")
    matches = [
        re.match(r"(^.*?)(?:_?Corr(?:W|Z|BSM))\.pkl\.lz4", os.path.basename(c))
        for c in corr_files
    ]
    return [m[1] for m in matches if m] + ["none"]


def valid_ew_theory_corrections():
    corr_files = glob.glob(
        common.data_dir + "TheoryCorrections/*[eE][wW]*Corr*.pkl.lz4"
    )
    matches = [
        re.match(r"(^.*?)(?:_?Corr(?:W|Z))\.pkl\.lz4", os.path.basename(c))
        for c in corr_files
    ]
    return [m[1] for m in matches if m] + ["none"]


def valid_upsilon_theory_corrections():
    corr_files = glob.glob(common.data_dir + "TheoryCorrections/*CorrUpsilon1S.pkl.lz4")
    matches = [
        re.match(r"(^.*?)(?:_?CorrUpsilon1S)\.pkl\.lz4", os.path.basename(c))
        for c in corr_files
    ]
    return sorted({m[1] for m in matches if m}) + ["none"]


def massWeightNames(matches=None, proc="", exclude=[]):
    if isinstance(exclude, (int, float)):
        exclude = [
            exclude,
        ]
    central = 10
    nweights = 21
    names = [
        f"massShift{proc[0] if len(proc) else proc}{int(abs(central-i)*10)}MeV{'' if i == central else ('Down' if i < central else 'Up')}"
        for i in range(nweights)
        if int(abs(central - i) * 10) not in exclude
    ]
    if proc and (proc in samples.zprocs or proc == "Z") and 2.1 not in exclude:
        # This is the PDG uncertainty (turned off for now since it doesn't seem to have been read into the nano)
        names.extend(["massShiftZ2p1MeVDown", "massShiftZ2p1MeVUp"])

    # If name is "" it won't be stored
    return [x if not matches or any(y in x for y in matches) else "" for x in names]


def widthWeightNames(matches=None, proc="", exclude=[]):
    if isinstance(exclude, (int, float)):
        exclude = [
            exclude,
        ]
    if proc[0] == "Z":
        widths = (2.49333, 2.49493, 2.4929, 2.4952, 2.4975)
    elif proc[0] == "W":
        widths = (2.09053, 2.09173, 2.043, 2.085, 2.127)
    else:
        raise RuntimeError(f"No width found for process {proc}")
    # 0 and 1 are Up, Down from mass uncertainty EW fit (already accounted for in mass variations)
    # 2, 3, and 4 are PDG width Down, Central, Up
    names = [
        f"width{proc[0]}{str(width).replace('.','p')}GeV"
        for width in widths
        if width not in exclude
    ]

    return [x if not matches or any(y in x for y in matches) else "" for x in names]


def sin2thetaWeightNames(matches=None, proc=""):
    if proc[0] != "Z":
        raise RuntimeError("sin2theta weights are only defined for Z")

    sin2thetas = (
        0.23151,
        0.23154,
        0.23157,
        0.2230,
        0.2300,
        0.2305,
        0.2310,
        0.2315,
        0.2320,
        0.2325,
        0.2330,
    )

    # 1 is the central value
    # 0 and 2 are Down, Up from uncertainty in EW fit
    names = [
        f"sin2theta{proc[0]}{str(sin2theta).replace('.','p')}"
        for sin2theta in sin2thetas
    ]

    return [x if not matches or any(y in x for y in matches) else "" for x in names]


# A subset of the options (can be extended) taken from
# https://gist.github.com/bendavid/601286f2fc8d89b30d7c20d108782a76#file-plotpdf-py-L782-L823
def eval_pdf(pdf, flav, x, q):
    flav_map = {
        "g": 21,
        "d": 1,
        "dbar": -1,
        "u": 2,
        "ubar": -2,
        "s": 3,
        "sbar": -3,
        "c": 4,
        "cbar": -4,
        "b": 5,
        "bbar": -5,
    }
    if flav in flav_map:
        flav = flav_map[flav]
    # Try to convert string digits to int for PDG IDs
    try:
        if (
            isinstance(flav, int)
            or flav.isdigit()
            or (flav.startswith("-") and flav[1:].isdigit())
        ):
            return pdf.xfxQ(int(flav), x, q)
    except AttributeError:
        pass

    if flav == "uv":
        return pdf.xfxQ(2, x, q) - pdf.xfxQ(-2, x, q)
    elif flav == "dv":
        return pdf.xfxQ(1, x, q) - pdf.xfxQ(-1, x, q)
    elif flav == "rs":
        denom = pdf.xfxQ(-1, x, q) + pdf.xfxQ(-2, x, q)
        return (pdf.xfxQ(3, x, q) + pdf.xfxQ(-3, x, q)) / denom if denom != 0 else 0
    else:
        raise NotImplementedError(f"Flavor type {flav} is unsupported")


def pdf_data_from_lhapdf(pdf_name, flavor, Q, x_range):
    pdf_set = lhapdf.getPDFSet(pdf_name)
    members = pdf_set.mkPDFs()
    # Calculate values for all members (exclude alpha_s members if present)
    all_vals = np.array(
        [
            [eval_pdf(m, flavor, x, Q) for x in x_range]
            for m in members[: pdf_set.errorInfo.nmemCore + 1]
        ]
    )
    return all_vals


def pdf_inflation_factor(infoMap, noi):
    """Return the PDF uncertainty inflation factor for given nuisance parameters."""

    if noi == ["wmass"] or noi == ["wmass", "wwidth"]:
        return infoMap.get("inflation_factor_wmass", 1)
    elif noi == ["alphaS"]:
        return infoMap.get("inflation_factor_alphaS", 1)
    else:
        logger.debug(
            f"No inflation factor defined for nuisance parameters {noi}, returning 1."
        )
        return 1


def read_vals_and_errors_from_fit(fitresult_file, fit_types, chan):
    fitresult = io_tools.get_fitresult(fitresult_file)
    values = []
    errors = []  # Will store list of [err, err] to match asymmetric format
    for fit in fit_types:
        h = fitresult["mappings"]["BaseMapping"]["channels"][chan][
            f"hist_{fit}_inclusive"
        ].get()
        val = h.values()
        err = np.sqrt(h.variances())
        values.append(val)
        # Symmetrical fits are treated as [err, err] for consistency
        errors.append([err, err])
    return values, errors


def read_pdf_vals_and_errors(flavor, q_scale, x_range, pdf_sets):
    values = []
    errors = []
    for name in pdf_sets:
        pdf_set = lhapdf.getPDFSet(name)
        vals = pdf_data_from_lhapdf(name, flavor, q_scale, x_range)
        central = vals[0]
        variations = vals[1:]  # All members except central

        scale_err = 1 / 1.645 if pdf_set.errorConfLevel == 90 else 1.0
        if scale_err != 1.0:
            logger.info(
                f"Scaling error by {scale_err:.3f} to convert from 90% CL to 68% CL"
            )

        if "symmhessian" in pdf_set.errorType.lower():
            # Standard symmetric Hessian
            err = np.sqrt(np.sum((variations - central) ** 2, axis=0)) * scale_err
            err_down = err_up = err
        # Check if set is asymmetric Hessian (eigenvector pairs)
        # Common for CT, MSHT, HERAPDF. nmemCore is even: members 1,2 are pair 1, etc.
        elif (
            "hessian" in pdf_set.errorType.lower()
            and pdf_set.errorInfo.nmemCore % 2 == 0
        ):
            # Members come in pairs: (2i-1, 2i) are the two variations for eigenvector i.
            # In variations array: index 0 is member 1, index 1 is member 2, etc.
            var_a = variations[0::2]  # members 1, 3, 5, ...
            var_b = variations[1::2]  # members 2, 4, 6, ...

            # Standard asymmetric Hessian: take the max excursion in each direction
            err_up = (
                np.sqrt(
                    np.sum(
                        np.maximum(0, np.maximum(var_a - central, var_b - central))
                        ** 2,
                        axis=0,
                    )
                )
                * scale_err
            )
            err_down = (
                np.sqrt(
                    np.sum(
                        np.maximum(0, np.maximum(central - var_a, central - var_b))
                        ** 2,
                        axis=0,
                    )
                )
                * scale_err
            )

        values.append(central)
        errors.append([err_down, err_up])
    return values, errors
