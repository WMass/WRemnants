"""Regression tests for BSM sample theory-weight handling and C++ bounds checks.

pytest scripts/tests/test_bsm_theory_weights.py
"""

import pytest
import ROOT

import narf
from wremnants.production import theory_corrections
from wremnants.utilities import samples, theory_utils

narf.clingutils.Declare('#include "theoryTools.hpp"')


@pytest.mark.parametrize(
    "dataset",
    [
        "WtoNMuMass5_2016PostVFP",
        "WtoNMuMass10_2016PostVFP",
        "WtoNMuMass30_2016PostVFP",
        "WtoNMuMass50_2016PostVFP",
        "WtoMuNuSMEFT_2016PostVFP",
        "WtoNMuMN50V0p001",
    ],
)
def test_bsm_datasets_skip_minnlo_pdf_map(dataset):
    assert samples.is_bsm(dataset)
    for pdf in ("ct18z", "nnpdf31", "msht20mcrange_renorm", "msht20mbrange_renorm"):
        with pytest.raises(ValueError):
            theory_utils.pdf_info_map(dataset, pdf)


@pytest.mark.parametrize(
    "dataset",
    [
        "Wplusmunu_2016PostVFP",
        "Wminusmunu_2016PostVFP",
        "Zmumu_2016PostVFP",
        "Wplustaunu_2016PostVFP",
    ],
)
def test_minnlo_datasets_keep_pdf_map(dataset):
    assert not samples.is_bsm(dataset)
    info = theory_utils.pdf_info_map(dataset, "ct18z")
    assert info["branch"] == "LHEPdfWeightAltSet11"
    assert info["first_entry"] == 63


def test_winhac_skips_pdf_map():
    with pytest.raises(ValueError):
        theory_utils.pdf_info_map("Wplusmunu_winhac-nlo", "ct18z")


def test_expand_pdf_entries_uses_checked_at():
    entries = theory_corrections.expand_pdf_entries("ct18z")
    assert len(entries) == 59
    assert all(".at(" in e and "[" not in e for e in entries)

    alphas_entries = theory_corrections.expand_pdf_entries(
        "ct18z", alphas=True, renorm=True
    )
    assert len(alphas_entries) == 3
    assert all(".at(" in e and "[" not in e for e in alphas_entries)


def test_load_corr_helpers_skips_minnlo_pdf_corrs_for_bsm():
    corrs = [
        "scetlib_dyturbo_CT18Z_N3p0LL_N2LO",
        "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfvars",
        "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfas",
    ]
    helpers = theory_corrections.load_corr_helpers(
        ["WtoNMuMass50_2016PostVFP"], corrs, make_tensor=False
    )
    bsm_helpers = helpers["WtoNMuMass50_2016PostVFP"]
    assert "scetlib_dyturbo_CT18Z_N3p0LL_N2LO" in bsm_helpers
    assert "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfvars" not in bsm_helpers
    assert "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfas" not in bsm_helpers


def test_cpp_weight_helpers_bounds_checked():
    short_vec = ROOT.VecOps.RVec("float")([1.0])
    empty_vec = ROOT.VecOps.RVec("float")()
    valid_scale = ROOT.VecOps.RVec("float")(
        [0.5, 1.0, 2.0, 0.8, 1.0, 1.2, 0.9, 1.1, 15.0]
    )

    with pytest.raises(Exception):
        ROOT.wrem.vec_to_tensor_t["double", 59](short_vec, 63)

    with pytest.raises(Exception):
        ROOT.wrem.vec_to_tensor[2](short_vec, 0)

    with pytest.raises(Exception):
        ROOT.wrem.slice_vec(short_vec, 0, 21)

    with pytest.raises(Exception):
        ROOT.wrem.makeScaleTensor(empty_vec, 10.0)

    scale = ROOT.wrem.makeScaleTensor(valid_scale, 10.0)
    assert scale(1, 1) == pytest.approx(1.0)
    assert scale(2, 2) == pytest.approx(10.0)


def test_prefsr_leptons_handles_negative_mother_idx():
    status = ROOT.VecOps.RVec("int")([21, 21, 22, 23, 22])
    flags = ROOT.VecOps.RVec("int")([0, 0, 0, 1 << 8, 1 << 8])
    pdg_id = ROOT.VecOps.RVec("int")([2, -1, 24, -13, 9900012])
    mother_idx = ROOT.VecOps.RVec("int")([-1, -1, 0, 2, 2])
    out = ROOT.wrem.prefsrLeptons(status, flags, pdg_id, mother_idx)
    assert {int(out(0)), int(out(1))} == {3, 4}


def test_define_central_pdf_weight_bsm_and_bounds():
    df = ROOT.RDataFrame(2).Define(
        "LHEPdfWeightAltSet11", "ROOT::VecOps::RVec<float>{1.03f}"
    )
    df = df.DefinePerSample("theory_weight_truncate", "10.")

    df_bsm = theory_corrections.define_central_pdf_weight(
        df, "WtoNMuMass50_2016PostVFP", "ct18z"
    )
    vals = df_bsm.AsNumpy(["central_pdf_weight"])["central_pdf_weight"]
    assert list(vals) == pytest.approx([1.0, 1.0])

    df_bad = theory_corrections.define_central_pdf_weight(
        df, "Wplusmunu_2016PostVFP", "ct18z"
    )
    with pytest.raises(Exception):
        df_bad.AsNumpy(["central_pdf_weight"])
