"""
Export the PDF part of a rabbit fit result to the self-describing postfit PDF file
read by postfit-pdf-grids (https://github.com/kdlong/postfit-pdf-grids), which builds
LHAPDF grids from it. All knowledge of how the fit set up the PDF nuisances (set,
scale, symmetrization, nuisance names) is here, and written into the file as the
member weights.
"""

import re

import h5py
import numpy as np

from rabbit import io_tools
from wremnants.utilities import theory_utils
from wums import logging

logger = logging.child_logger(__name__)

# Version of the postfit-pdf-grids file format written here
FORMAT_VERSION = 1

# Factor of the SymDiff template relative to (up + down) / 2 in rabbit
_DIFF_FACTORS = {"quadratic": np.sqrt(3), "linear": 1.0}


def pdf_settings_from_meta(meta, pdf=None):
    """
    The PDF set, scale and symmetrization used in the fit, from the fit result
    metadata, matching rabbit_theory_helper.add_pdf_uncertainty.
    pdf (a theory_utils.pdfMap key) overrides the set from the metadata.
    """
    input_meta = meta["meta_info_input"]
    fit_args = input_meta["meta_info"]["args"]
    if pdf is None:
        pdfs = input_meta.get("meta_info_input", {}).get("args", {}).get("pdfs")
        if not pdfs:
            raise ValueError(
                "No PDF set in the fit result metadata, it must be specified"
            )
        pdf = pdfs[0]

    pdf_info = theory_utils.pdf_info_map("Zmumu_2016PostVFP", pdf)
    if pdf_info["combine"] not in ["symHessian", "asymHessian"]:
        raise NotImplementedError(
            f"PDF uncertainty type {pdf_info['combine']} of {pdf} is not supported"
        )
    symmetric = pdf_info["combine"] == "symHessian"

    scale = fit_args["scalePdf"]
    if scale == -1.0:
        scale = theory_utils.pdf_inflation_factor(pdf_info, fit_args["noi"])
    scale *= pdf_info.get("scale", 1)

    symmetrization = None if symmetric else fit_args["symmetrizePdfUnc"]
    if not symmetric and symmetrization not in ["average", *_DIFF_FACTORS]:
        raise NotImplementedError(
            f"PDF symmetrization {symmetrization} is not linear in the nuisance parameters"
        )
    if symmetric and fit_args.get("pdfUncFromCorr", False):
        raise NotImplementedError(
            "Symmetric PDF sets from theory corrections use different nuisance names"
        )

    return dict(
        pdf=pdf,
        pdf_info=pdf_info,
        symmetric=symmetric,
        scale=scale,
        symmetrization=symmetrization,
        no_symmetrize=fit_args.get("noSymmetrize"),
    )


def pdf_parameters(pdf_info, symmetric, symmetrization=None, no_symmetrize=None):
    """
    Nuisance names of the PDF parameters and their member weights W, of shape
    (n_parameters, n_members): the template of parameter i is sum_j W_ij (f_j - f_0).
    Follows the naming of theory_utils.pdfNames(A)symHessian and the symmetrization
    of rabbit.tensorwriter.
    """
    n_members = pdf_info["entries"] - 1
    suffix = pdf_info["name"].replace("pdf", "")

    if symmetric:
        # pdfNamesSymHessian names member m pdf{m+1}; pdf1 is the central member
        names = [f"pdf{m + 1}{suffix}" for m in range(1, n_members + 1)]
        return names, np.eye(n_members)

    if n_members % 2:
        raise ValueError(
            f"Odd number of members ({n_members}) for asymmetric set {pdf_info['name']}"
        )
    base_names = [f"pdf{k}{suffix}" for k in range(1, n_members // 2 + 1)]
    if no_symmetrize is not None and (
        not no_symmetrize
        or any(re.search(p, n) for p in no_symmetrize for n in base_names)
    ):
        raise NotImplementedError(
            "PDF nuisances were forced asymmetric with --noSymmetrize"
        )

    # pdfNamesAsymHessian: members (2k-1, 2k) are pdf{k}Down, pdf{k}Up.
    # rabbit uses logkup = log(up/nom), logkdown = -log(down/nom), so to first order
    # SymAvg = (up - down) / 2 and SymDiff = factor * (up + down) / 2
    names = []
    weights = []
    for k, name in enumerate(base_names):
        down, up = 2 * k, 2 * k + 1
        avg = np.zeros(n_members)
        avg[[down, up]] = [-0.5, 0.5]
        if symmetrization == "average":
            names.append(name)
            weights.append(avg)
            continue

        diff = np.zeros(n_members)
        diff[[down, up]] = 0.5 * _DIFF_FACTORS[symmetrization]
        names.extend([f"{name}SymAvg", f"{name}SymDiff"])
        weights.extend([avg, diff])
    return names, np.array(weights)


def postfit_parameters(fitresult, names):
    """Postfit values and covariance of the named parameters, in the given order."""

    def indices(labels):
        lookup = {l: i for i, l in enumerate(labels)}
        missing = [n for n in names if n not in lookup]
        if missing:
            raise ValueError(
                f"{len(missing)} PDF nuisances not found in the fit result, e.g. {missing[:3]}"
            )
        return [lookup[n] for n in names]

    h_parms = fitresult["parms"].get()
    pulls = h_parms.values()[indices(np.array(h_parms.axes["parms"]))]

    h_cov = fitresult["cov"].get()
    idx = indices(np.array(h_cov.axes["parms_x"]))
    covariance = h_cov.values()[np.ix_(idx, idx)]
    return pulls, covariance


def write_postfit_pdf_file(path, fitresult_path, pdf=None, result=None, **metadata):
    """Write the postfit PDF file for a rabbit fit result; returns the PDF settings."""
    fitresult, meta = io_tools.get_fitresult(fitresult_path, meta=True, result=result)
    settings = pdf_settings_from_meta(meta, pdf)
    names, weights = pdf_parameters(
        settings["pdf_info"],
        settings["symmetric"],
        settings["symmetrization"],
        settings["no_symmetrize"],
    )
    pulls, covariance = postfit_parameters(fitresult, names)
    logger.info(
        f"{len(names)} PDF parameters for {settings['pdf_info']['lha_name']}, "
        f"symmetrization {settings['symmetrization']}, scale {settings['scale']}"
    )

    with h5py.File(path, "w") as f:
        f.create_dataset("covariance", data=covariance)
        f.create_dataset("pulls", data=pulls)
        f.create_dataset(
            "labels", data=np.array(names, dtype=h5py.special_dtype(vlen=str))
        )
        f.create_dataset("member_weights", data=weights)
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["pdf_name"] = settings["pdf_info"]["lha_name"]
        f.attrs["pdf_scale"] = settings["scale"]
        f.attrs["fitresult"] = fitresult_path
        if settings["symmetrization"] is not None:
            f.attrs["pdf_symmetrization"] = settings["symmetrization"]
        for key, value in metadata.items():
            if value is not None:
                f.attrs[key] = value
    return settings
