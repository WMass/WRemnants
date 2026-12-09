"""Checks of the theory-correction hist names TheoryHelper picks, against a stub
datagroups that only carries the histmaker metadata and stored keys and records the
addSystematic calls.

    pytest scripts/tests/test_theory_corr_name_flags.py
"""

import re
from types import SimpleNamespace

import pytest

from wremnants.postprocessing.rabbit_theory_helper import TheoryHelper

NOMINAL = "scetlib_dyturbo_CT18Z_N3p0LL_N2LO"
NEWNP_MB = "scetlib_dyturbo_LatticeNP_MSHT20mbrange_N3p0LL_N2LO_pdfvars"
NEWNP_MC = "scetlib_dyturbo_LatticeNP_MSHT20mcrange_N3p0LL_N2LO_pdfvars"
FV = "scetlib_dyturbo_LatticeNPLambda4Bugfix_FranksValsVars"
MB = f"{FV}_MSHT20mbrange_N3p0LL_N2LO_pdfvars"
MC = f"{FV}_MSHT20mcrange_N3p0LL_N2LO_pdfvars"
PDFVARS = f"{FV}_CT18Z_N3p0LL_N2LO_pdfvars"
PDFAS = f"{FV}_CT18Z_N3p0LL_N2LO_pdfas"


class StubDatagroups:
    def __init__(self, theory_corrs, pdfs, stored=()):
        self.meta = {"theoryCorr": theory_corrs, "pdfs": pdfs}
        self.nominalName = "nominal"
        self.results = {"Zmumu": {"output": dict.fromkeys(stored)}}
        self.procGroups = {
            g: [("Zmumu", None)]
            for g in ("signal_samples", "signal_samples_inctau", "single_v_samples")
        }
        self.calls = []

    def args_from_metadata(self, key):
        return self.meta.get(key)

    def addSystematic(self, histname=None, **kwargs):
        self.calls.append(histname)


def make_helper(theory_corrs, pdfs=("ct18z",), stored=(), **flags):
    args = SimpleNamespace(
        noi=["alphaS"],
        **{k: flags.get(k) for k in ("mbCorr", "mcCorr")},
    )
    dg = StubDatagroups(list(theory_corrs), list(pdfs), stored)
    th = TheoryHelper("Z", dg, args)
    th.configure(
        resumUnc="none",
        np_model="none",
        pdf_from_corr=True,
        as_from_corr=True,
        samples=["signal_samples_inctau"],
        from_hels=True,
    )
    return th, dg


def test_pdf_as_default_unchanged():
    corrs = [NOMINAL, f"{NOMINAL}_pdfvars", f"{NOMINAL}_pdfas"]
    th, dg = make_helper(corrs)
    th.add_pdf_uncertainty()
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == [
        f"{NOMINAL}_pdfvars_CorrByHelicity",
        f"{NOMINAL}_pdfas_CorrByHelicity",
    ]


def test_quark_mass_default_unchanged():
    pdfs = ["ct18z", "msht20mcrange_renorm", "msht20mbrange_renorm"]
    th, dg = make_helper([NOMINAL, MB, MC], pdfs)
    th.add_quark_mass_vars()
    assert dg.calls == ["pdfMSHT20mbrangeByHelicity", "pdfMSHT20mcrangeByHelicity"]
    th, dg = make_helper([NOMINAL, NEWNP_MB, NEWNP_MC], pdfs)
    th.add_quark_mass_vars()
    assert dg.calls == [
        f"{NEWNP_MB}_CorrByHelicity",
        f"{NEWNP_MC}_CorrByHelicity",
    ]


MASS_PDFS = ["ct18z", "msht20mcrange_renorm", "msht20mbrange_renorm"]
HELS = ["nominal", f"nominal_{MB}_CorrByHelicity", f"nominal_{MC}_CorrByHelicity"]


def only_quark_mass_unc(th):
    # stub out everything add_all_theory_unc calls before add_quark_mass_vars
    for name in (
        "add_nonpert_unc",
        "add_resum_unc",
        "add_fixed_order_unc",
        "add_helicity_shower_kt_uncertainty",
        "add_pdf_uncertainty",
    ):
        setattr(th, name, lambda *a, **k: None)
    return th


def test_quark_mass_from_flags():
    th, dg = make_helper([NOMINAL, MB, MC], MASS_PDFS, HELS, mbCorr=MB, mcCorr=MC)
    th.add_quark_mass_vars()
    assert dg.calls == [f"{MB}_CorrByHelicity", f"{MC}_CorrByHelicity"]


def test_quark_mass_flag_without_new_corrs_raises():
    # a flag set but the new-corr path not taken raises instead of using MiNNLO
    for corrs, flags, missing in [
        ([NOMINAL, MB, MC], dict(mbCorr="nope", mcCorr=MC), "nope (--mbCorr)"),
        ([NOMINAL, MB, MC], dict(mbCorr=MB, mcCorr="nope"), "nope (--mcCorr)"),
        ([NOMINAL, NEWNP_MB, NEWNP_MC], dict(mbCorr="nope"), "nope (--mbCorr)"),
        ([NOMINAL, MB, MC], dict(mbCorr=MB), f"{NEWNP_MC} (--mcCorr default)"),
    ]:
        th, _ = make_helper(corrs, MASS_PDFS, HELS, **flags)
        with pytest.raises(RuntimeError, match=re.escape(missing)):
            th.add_quark_mass_vars()


def test_quark_mass_flag_raise_reaches_add_all_theory_unc():
    th, _ = make_helper([NOMINAL, MB, MC], MASS_PDFS, HELS, mbCorr=MB)
    with pytest.raises(RuntimeError, match="--mcCorr default"):
        only_quark_mass_unc(th).add_all_theory_unc()


def test_quark_mass_flags_need_helicity_hists():
    # the explicit legacy pair has no ByHelicity hists: raise, request nothing
    pdfs = ["msht20", "msht20mcrange_renorm", "msht20mbrange_renorm"]
    old_mb, old_mc = "scetlib_dyturboMSHT20mbrange", "scetlib_dyturboMSHT20mcrange"
    stored = ["nominal", f"nominal_{old_mb}Corr", f"nominal_{old_mc}Corr"]
    corrs = [NOMINAL, old_mb, old_mc]
    th, dg = make_helper(corrs, pdfs, stored, mbCorr=old_mb, mcCorr=old_mc)
    with pytest.raises(RuntimeError, match="helicity-smoothed"):
        only_quark_mass_unc(th).add_all_theory_unc()
    assert dg.calls == []
    # flags set but the mass variations not taken from the helicity hists
    th, dg = make_helper([NOMINAL, MB, MC], MASS_PDFS, HELS, mbCorr=MB, mcCorr=MC)
    th.set_from_hels([])
    with pytest.raises(RuntimeError, match="helicity-smoothed"):
        only_quark_mass_unc(th).add_all_theory_unc()


def test_quark_mass_old_np_needs_mb_and_mc():
    # the old-NP mass corrections are used only when both mb and mc are present
    pdfs = ["msht20", "msht20mcrange_renorm", "msht20mbrange_renorm"]
    old_mb, old_mc = "scetlib_dyturboMSHT20mbrange", "scetlib_dyturboMSHT20mcrange"
    th, dg = make_helper([NOMINAL, old_mb, old_mc], pdfs)
    th.add_quark_mass_vars()
    assert dg.calls == [f"{old_mb}Corr", f"{old_mc}Corr"]
    th, dg = make_helper([NOMINAL, old_mc], pdfs)
    th.add_quark_mass_vars()
    assert dg.calls == ["pdfMSHT20mbrangeByHelicity", "pdfMSHT20mcrangeByHelicity"]


def test_pdf_as_of_suffixed_nominal():
    nominal = f"{FV}_CT18Z_N3p0LL_N2LO_adcorrAV"
    th, dg = make_helper([nominal, PDFVARS, PDFAS, MB, MC])
    th.add_pdf_uncertainty()
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == [f"{PDFVARS}_CorrByHelicity", f"{PDFAS}_CorrByHelicity"]


def test_pdf_as_stem_ends_at_separator():
    ct18z_as = "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfas"
    nominal = f"{FV}_MSHT20mcrange_N3p0LL_N2LO_adcorr"
    th, dg = make_helper([nominal, f"{FV}_MSHT20_pdfas", ct18z_as], pdfs=("msht20",))
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == [f"{ct18z_as}_CorrByHelicity"]
    nominal = f"{FV}_MSHT20_N3p0LL_N2LO_adcorr"
    th, dg = make_helper([nominal, f"{FV}_MSHT20_pdfas", ct18z_as], pdfs=("msht20",))
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == [f"{FV}_MSHT20_pdfas_CorrByHelicity"]


def test_pdf_as_ambiguous_raises():
    ct18z_as = "scetlib_dyturbo_CT18Z_N3p0LL_N2LO_pdfas"
    nominal = f"{FV}_CT18Z_N3p0LL_N2LO_adcorrAV"
    corrs = [nominal, PDFVARS, f"{FV}_CT18Z_pdfvars", PDFAS, f"{FV}_CT18Z_pdfas"]
    th, _ = make_helper(corrs + [ct18z_as])
    with pytest.raises(RuntimeError, match="pdfvars"):
        th.add_pdf_uncertainty()
    with pytest.raises(RuntimeError, match="pdfas"):
        th.add_pdf_alphas_variation(noi=True)


def test_separator_default_underscore():
    # nothing stored: a suffixed nominal and a single-entry list give <name>_Corr
    suffixed = "scetlib_dyturbo_LatticeMAP22_CT18Z_N4p0LL_N2LO_adcorrY35"
    th, _ = make_helper([suffixed, PDFVARS, PDFAS, MC, MB])
    assert th.corr_hist_name == f"{suffixed}_Corr"
    th, _ = make_helper([suffixed])
    assert th.corr_hist_name == f"{suffixed}_Corr"


LEGACY = ["scetlib_dyturbo", "scetlib_dyturboCT18ZVars", "scetlib_dyturboCT18Z_pdfas"]


def test_separator_from_stored_keys():
    # older files store `nominal_<generator>Corr`
    legacy = LEGACY
    th, dg = make_helper(legacy, stored=["nominal", "nominal_scetlib_dyturboCorr"])
    assert th.corr_hist_name == "scetlib_dyturboCorr"
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == ["scetlib_dyturboCT18Z_pdfasCorrByHelicity"]
    th, _ = make_helper([NOMINAL], stored=["nominal", f"nominal_{NOMINAL}_Corr"])
    assert th.corr_hist_name == f"{NOMINAL}_Corr"


def test_separator_without_central_hist():
    # skimmed inputs that keep only the alphaS hist of the correction
    legacy_as = "nominal_scetlib_dyturboCT18Z_pdfasCorrByHelicity"
    th, dg = make_helper(LEGACY, stored=["nominal", legacy_as])
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == ["scetlib_dyturboCT18Z_pdfasCorrByHelicity"]
    corrs = [NOMINAL, f"{NOMINAL}_pdfas"]
    th, dg = make_helper(
        corrs, stored=["nominal", f"nominal_{NOMINAL}_pdfas_CorrByHelicity"]
    )
    th.add_pdf_alphas_variation(noi=True)
    assert dg.calls == [f"{NOMINAL}_pdfas_CorrByHelicity"]
