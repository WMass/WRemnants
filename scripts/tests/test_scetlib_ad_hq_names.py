#!/usr/bin/env python3
"""The heavy-quark SCETlib-AD parameter names, without a cache.

A cache built with ``[Heavy_quarks] heavy_quark_nuisances = yes`` (plus the
blend and mu_m options) registers 12 ``hq_*`` coordinates. Each must have a
rabbit name, a central value, a prior and an impact group, and a registry that
contains them must build the param model's name maps.
"""

import contextlib
import io
import types

import numpy as np
import tensorflow as tf

from wremnants.postprocessing.scetlib_ad import params as adp
from wremnants.postprocessing.scetlib_ad.param_model import SCETlibADParamModel

# SCETlib autodiff-sigmaul ad_context.cpp _build_registry, in registration order.
HQ_REGISTRY = (
    "hq_mum_b",
    "hq_mum_c",
    "hq_tnp_cs_b",
    "hq_tnp_cs_c",
    "hq_tnp_cusp_b",
    "hq_tnp_cusp_c",
    "hq_tnp_beam_b",
    "hq_tnp_beam_c",
    "hq_tnp_primary2_b",
    "hq_tnp_primary2_c",
    "hq_blend",
    "hq_blend_c",
)

# A heavy-quark cache's registry, shortened: alphaS, two NP lambdas, two TNPs,
# the scales, the 12 HQ coordinates, two PDF eigenvectors.
SCETLIB_NAMES = (
    ("alphas", "np_eff_lambda2", "np_gnu_lambda2", "tnp_gamma_cusp", "tnp_b_qqV")
    + ("scale_kappa_R", "scale_x2", "scale_kappa_F")
    + HQ_REGISTRY
    + ("pdf_eig0", "pdf_eig1")
)


def test_hq_names_are_the_registry():
    assert sorted(adp.HQ_NAMES) == sorted(HQ_REGISTRY)
    assert len(set(adp.HQ_NAMES)) == 12


def test_hq_rabbit_names_are_identity():
    for name in HQ_REGISTRY:
        assert adp.rabbit_name(name) == name
        assert adp.scetlib_name(name) == name


def test_hq_centrals_priors_and_tape():
    for name in HQ_REGISTRY:
        assert adp.corr_anchor_key(name) is None
        assert adp.structural_central(name) == 0.0
        assert adp.prior_sigma(name) == 1.0
        assert adp.reparam(name) is None
        # not overridable in cache_to_theorycorr (no runcard key either)
        assert not adp.tape_served(name)
        assert name not in adp.DEFAULT_FROZEN
    assert adp.uncovered_params(list(HQ_REGISTRY)) == ()


def test_hq_impact_groups():
    g = adp.IMPACT_GROUP_MEMBERS
    assert set(g["scetlibHQ"]) == set(HQ_REGISTRY)
    fine = (
        "scetlibHQcs",
        "scetlibHQcusp",
        "scetlibHQbeam",
        "scetlibHQprimary2",
        "scetlibHQwindows",
        "scetlibHQmatchingScales",
    )
    members = [n for label in fine for n in g[label]]
    # the fine groups partition the coarse one
    assert sorted(members) == sorted(HQ_REGISTRY)
    assert g["scetlibHQcusp"] == ("hq_tnp_cusp_b", "hq_tnp_cusp_c")
    assert g["scetlibHQwindows"] == ("hq_blend", "hq_blend_c")
    assert g["scetlibHQmatchingScales"] == ("hq_mum_b", "hq_mum_c")
    # no HQ name leaks into the existing groups
    for label, group in g.items():
        if not label.startswith("scetlibHQ"):
            assert not set(group) & set(HQ_REGISTRY), label


def test_existing_names_unchanged():
    assert adp.rabbit_name("tnp_gamma_cusp") == "resumTNP_gamma_cusp"
    assert adp.rabbit_name("np_eff_lambda2") == "lambda2"
    assert adp.tape_served("lambda2") and not adp.tape_served("hq_blend")


def stub_model(scetlib_names, fit_params=""):
    """SCETlibADParamModel without a cache: the name maps, anchor and
    registration from a SCETlib name list (as __init__ builds them)."""
    m = SCETlibADParamModel.__new__(SCETlibADParamModel)
    m.indata = types.SimpleNamespace(dtype=tf.float64)
    m.scetlib_names = list(scetlib_names)
    m.rabbit_names = [adp.rabbit_name(n) for n in m.scetlib_names]
    assert adp.uncovered_params(m.rabbit_names) == ()
    anchor = {"alphaS": 0.118, "lambda2": 0.5, "lambda2_nu": 0.1}
    anchor["resumTransition2"] = 0.6
    m._anchor = np.array(
        [anchor.get(n, adp.structural_central(n) or 0.0) for n in m.rabbit_names],
        dtype=np.float64,
    )
    m._env_spec = None
    m._qed_selected = ()
    m.pdf_coeff_scale = 1.0
    with contextlib.redirect_stdout(io.StringIO()):
        m._register_params(fit_params, "alphaS", None)
        m._setup_priors(True, None)
    return m


def test_hq_registry_builds_the_model_maps():
    m = stub_model(SCETLIB_NAMES)
    parms = [p.decode() for p in m.params]
    for name in HQ_REGISTRY:
        assert name in parms
        i = parms.index(name)
        assert m.prior_sigmas[i] == 1.0
        assert m.xparamdefault.numpy()[i] == 0.0
    groups = m.param_impact_groups
    assert set(groups["scetlibHQ"]) == set(HQ_REGISTRY)
    assert groups["scetlibHQwindows"] == ("hq_blend", "hq_blend_c")
    assert groups["resumTNP"] == ("resumTNP_gamma_cusp", "resumTNP_b_qqV")


def test_partial_hq_registry():
    # bottom only, no windows or mu_m (heavy_quark_charm = no, NLO): groups
    # are intersected with what is registered, empty ones dropped
    names = ("alphas", "hq_tnp_cs_b", "hq_tnp_cusp_b", "hq_tnp_beam_b")
    m = stub_model(names)
    groups = m.param_impact_groups
    assert groups["scetlibHQ"] == ("hq_tnp_cs_b", "hq_tnp_cusp_b", "hq_tnp_beam_b")
    assert "scetlibHQwindows" not in groups
    assert "scetlibHQprimary2" not in groups


def test_hq_freeze_by_fit_params():
    fit = [n for n in adp.HQ_NAMES if n not in adp.HQ_MATCHING_SCALE_NAMES]
    m = stub_model(SCETLIB_NAMES, ",".join(["alphaS"] + fit))
    parms = [p.decode() for p in m.params]
    assert "hq_mum_b" not in parms and "hq_blend_c" in parms
    assert "scetlibHQmatchingScales" not in m.param_impact_groups
