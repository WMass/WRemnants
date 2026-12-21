"""Charge assignment, production templates and separate in-situ mass diagnostics."""

import hist
import numpy as np

from wremnants.production import muon_calibration
from wums import ioutils

FAIL_CATEGORIES = ("failIso", "failHLT", "failID")
TOP_CATEGORIES = ("failIso", "failHLT")
DEFAULT_EDGES = (60, 62.5, 65, 67.5, 70, 105, 107.5, 110, 112.5, 115, 117.5, 120)


def production_axis(args, window):
    """Use the full selected interval so removing mll recovers the count fit."""
    if not args.insituEffMCFile:
        raise ValueError("--insituMassBins requires --insituEffMCFile")
    if getattr(args, "nToysMC", 0) > 0:
        raise ValueError("--insituMassBins is incompatible with --nToysMC")
    for option in (
        "dileptonSameSign",
        "splitPromptNonprompt",
        "insituMassStudy",
        "makeInsituEffMC",
        "makeUTQuantileHists",
        "makeCSQuantileHists",
        "unfolding",
        "xnormOnly",
        "cvhEfficiencyHists",
    ):
        if getattr(args, option, None):
            raise ValueError(f"--insituMassBins is incompatible with --{option}")
    edges = np.asarray(args.insituMassBins or DEFAULT_EDGES, dtype=float)
    if edges.size < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError(
            "--insituMassBins needs at least two finite, strictly increasing edges"
        )
    if tuple(edges[[0, -1]]) != tuple(window):
        raise ValueError(
            f"--insituMassBins must span the full mll window {tuple(window)} in GeV"
        )
    return hist.axis.Variable(edges, name="mll", underflow=False, overflow=False)


def prompt_fail_regions(dfs, dataset, mass_axis=None):
    """Build the usual prompt-only regions, optionally retaining both pair signs.

    All variations use the same axes as the counts. The logical efficiency
    category is independent of the sign and of the separate top component.
    """
    nominal = dfs["nominal"]
    out = {"nominal": nominal}
    signs = (("", None),)
    if mass_axis is not None:
        out["nominal"] = dict(nominal, df=nominal["df"].Filter("!pairSS"))
        signs = (("", "!pairSS"), ("ss_", "pairSS != 0"))

    prompt = "tagMuons_isPrompt0 && probeMuons_isPrompt0"
    for prefix, sign_cut in signs:
        for category in FAIL_CATEGORIES:
            region = dfs[category]
            name = prefix + category
            df = region["df"]
            axes, cols = region["axes"], region["cols"]
            if sign_cut is not None:
                df = df.Filter(sign_cut)
                axes, cols = [*axes, mass_axis], [*cols, "mll"]
            info = dict(axes=axes, cols=cols, category=category)
            out[name] = dict(info, df=df if dataset.is_data else df.Filter(prompt))
            if (
                not dataset.is_data
                and dataset.group == "Top"
                and category in TOP_CATEGORIES
            ):
                out[name + "_nonprompt"] = dict(info, df=df.Filter(f"!({prompt})"))
    return out


def extract_nonprompt_top(results, top_names):
    """Move all top templates, including variations, keeping their original normalization."""
    for name in top_names:
        if name not in results:
            continue
        top = results[name]
        output = top["output"]
        nonprompt = {}
        for prefix in ("", "ss_"):
            for category in TOP_CATEGORIES:
                base = prefix + category
                source = base + "_nonprompt"
                for key in list(output):
                    if key == source or key.startswith(source + "_"):
                        nonprompt[base + key[len(source) :]] = output.pop(key)
        if nonprompt:
            target = "NonpromptTop" if name == "Top" else f"NonpromptTop_{name}"
            results[target] = {
                "output": nonprompt,
                "dataset": dict(top["dataset"], name=target),
                "weight_sum": top["weight_sum"],
            }


def _max_recoil(axes, cdf):
    """Upper limit on uT in each probe cell, including clipped high recoils."""
    if "recoUT" in axes.name:
        shape = [1] * len(axes)
        shape[axes.name.index("recoUT")] = -1
        return axes["recoUT"].edges[1:].reshape(shape)

    q = axes["recoUT_quantile"]
    coords = [a.name for a in axes if a.name != q.name]
    source = cdf.project("recoUT", *coords)
    # Use the very same upper-edge CDF lookup as the event weight helper.
    # Signed input bins can make the preimage of a quantile disconnected.
    lookup = q.index(source.values().ravel()).reshape(source.values().shape)
    high = source.axes["recoUT"].edges[1:].copy()
    high[-1] = np.inf
    high = high.reshape((-1,) + (1,) * len(coords))
    upper = np.stack(
        [np.where(lookup == j, high, -np.inf).max(axis=0) for j in range(q.size)],
        axis=axes.name.index(q.name),
    )
    # The output eta grid can be coarser than that of the recoil lookup.
    for name in coords:
        old, new = source.axes[name].edges, axes[name].edges
        if np.array_equal(old, new):
            continue
        dim = axes.name.index(name)
        upper = np.stack(
            [
                np.compress((old[:-1] < hi) & (old[1:] > lo), upper, axis=dim).max(
                    axis=dim, initial=-np.inf
                )
                for lo, hi in zip(new[:-1], new[1:])
            ],
            axis=dim,
        )
    return upper


def mass_volume(axes, cdf=None):
    """Flat-density bin integrals excluding kinematically impossible bins.

    For probe pT p and tag pT t, u = p + t cos(dphi) gives
    mll^2 >= 2p(t+p-u) >= 4p(p-u). This is a conservative veto on entire
    bins. It does not estimate acceptance inside a partially populated bin.
    """
    volume = hist.Hist(*axes, storage=hist.storage.Double())
    widths = [
        np.diff(a.edges) if a.name != "charge" else np.full(a.size, 1 / a.size)
        for a in axes
    ]
    volume.values()[...] = np.prod(np.meshgrid(*widths, indexing="ij"), axis=0)
    if "recoUT_quantile" in axes.name or "recoUT" in axes.name:
        probe = volume.project(*(n for n in axes.name if n != "mll")).axes
        u = _max_recoil(probe, cdf)
        shape = [1] * len(probe)
        shape[probe.name.index("pt")] = -1
        p = probe["pt"].edges[:-1].reshape(shape)
        lower = 2 * np.sqrt(np.maximum(0, p * (p - u)))
        # Leave a 1 MeV margin for float-valued recoil and momentum inputs.
        view = np.moveaxis(volume.values(), axes.name.index("mll"), -1)
        view[...] *= axes["mll"].edges[1:] >= lower[..., None] - 0.001
    return volume


def add_mass_volumes(result, cdfs):
    """Store geometry once alongside the data, independently of observed occupancy."""
    output = result["output"]
    for category in FAIL_CATEGORIES:
        axes = output[category].get().axes
        helper = cdfs.get(category)
        volume = mass_volume(axes, helper.hist if helper is not None else None)
        for prefix in ("", "ss_"):
            values = output[prefix + category].get().values()
            if np.any(values[volume.values() == 0]):
                raise ValueError(
                    f"Observed a pair outside the {prefix}{category} mass support"
                )
        output[category + "_massVolume"] = ioutils.H5PickleProxy(volume)


def define_pair(df):
    """Keep the usual negative-first OS and leading-first SS leg conventions.

    Exactly two in-situ probes have already been selected. Ordering matters for
    the event-parity assignment when both muons pass ID and HLT.
    """
    df = df.Filter("Sum(insituProbeMuons && abs(Muon_correctedCharge) == 1) == 2")
    df = df.Define("pairSS", "int(Sum(Muon_correctedCharge[insituProbeMuons]) != 0)")
    for rank, (leg, charge) in enumerate((("firstMuons", -1), ("secondMuons", 1))):
        df = df.Define(
            leg,
            f"if (pairSS) return wrem::nth_by_pt(insituProbeMuons, Muon_correctedPt, {rank}); "
            f"ROOT::VecOps::RVec<bool> mask = insituProbeMuons && Muon_correctedCharge == {charge}; "
            "return mask;",
        )
        df = muon_calibration.define_corrected_reco_muon_kinematics(df, leg)
    return df


def book(dfs, dataset, mass_axis, pass_axes, pass_cols, tags=None):
    """Append mass without replicating the large theory and efficiency tensors.

    The flowless probe pT axis is required also in failID. In contrast to the
    auxiliary failID_mll, this drops probes above the analysis pT limit.
    Origin 0 is the standard two-prompt selection, 1 has a known nonprompt
    flavour, 2 has unmatched legs with any other leg prompt or unmatched.
    """
    sign = hist.axis.Integer(0, 2, name="sameSign", underflow=False, overflow=False)
    origin = hist.axis.Integer(0, 3, name="origin", underflow=False, overflow=False)
    if tags:
        iso_branch, threshold = tags
        iso = hist.axis.Integer(0, 3, name="probeIso", underflow=False, overflow=False)
        photon = hist.axis.Integer(
            0, 2, name="probePhoton", underflow=False, overflow=False
        )
    results = []
    for name, info in dfs.items():
        df = info["df"]
        axes, cols = (
            (pass_axes, pass_cols)
            if name == "nominal"
            else (info["axes"], info["cols"])
        )
        if tags:
            # Keep the original pT acceptance, including the upper edge, and
            # the recoil quantile when it is present. Same event set as grid.
            keep = [
                i for i, a in enumerate(axes) if a.name in ("pt", "recoUT_quantile")
            ]
            axes = [axes[i] for i in keep] + [iso, photon]
            cols = [cols[i] for i in keep] + ["probeIsoClass", "probeHasPhoton"]
            df = df.Define(
                "probeIsoClass",
                f"auto rel = {iso_branch}[probeMuons][0]; "
                f"return int(rel >= {threshold}) + int(rel >= {2 * threshold});",
            ).Define("probeHasPhoton", "int(Muon_fsrPhotonIdx[probeMuons][0] >= 0)")
        axes, cols = [*axes, mass_axis, sign], [*cols, "mll", "pairSS"]
        if not dataset.is_data:
            df = df.Define(
                "pairOrigin",
                "if (tagMuons_isPrompt0 && probeMuons_isPrompt0) return 0; "
                "if ((!firstMuons_isPrompt0 && Muon_genPartFlav[firstMuons][0] != 0) || "
                "    (!secondMuons_isPrompt0 && Muon_genPartFlav[secondMuons][0] != 0)) return 1; "
                "return 2;",
            )
            axes.append(origin)
            cols.extend(["pairOrigin", "nominal_weight"])
        results.append(df.HistoBoost(name, axes, cols))
    return results


def book_response(dfs, dataset, mass_axis, pt_axis, iso_branch, iso_threshold):
    """OS control spectra for understanding the prompt low-mass shoulder.

    Separate large pre-FSR to matched dimuon mass losses from ordinary
    detector response. The loss is a proxy and is not a photon truth label.
    Only use matched indices after a two-prompt requirement and range check.
    """
    if not dataset.is_data and dataset.name != "Zmumu_2016PostVFP":
        raise ValueError("Select SingleMuon and the main Zmumu sample in response mode")
    radiation = hist.axis.Integer(0, 7, name="loss", underflow=False, overflow=False)
    flag = hist.axis.Integer(0, 8, name="flag", underflow=False, overflow=False)
    results = []
    for name, info in dfs.items():
        # A variable boost-histogram axis with overflow=False includes the
        # last upper edge. In particular failID can have pT exactly 65 GeV.
        df = info["df"].Filter(
            f"!pairSS && probeMuons_pt0 >= {pt_axis.edges[0]} && probeMuons_pt0 <= {pt_axis.edges[-1]}"
        )
        df = df.Define(
            "detectorFlag",
            "int(Muon_fsrPhotonIdx[probeMuons][0] >= 0) + "
            "2*int(Muon_fsrPhotonIdx[(firstMuons || secondMuons) && !probeMuons][0] >= 0) + "
            f"4*int({iso_branch}[probeMuons][0] >= {iso_threshold})",
        )
        axes, cols = [mass_axis, flag], ["mll", "detectorFlag"]
        if not dataset.is_data:
            df = df.Filter("tagMuons_isPrompt0 && probeMuons_isPrompt0")
            df = df.Define(
                "bareMass",
                """
                const int i = Muon_genPartIdx[firstMuons][0];
                const int j = Muon_genPartIdx[secondMuons][0];
                if (i < 0 || j < 0 || i == j || size_t(i) >= GenPart_pt.size()
                        || size_t(j) >= GenPart_pt.size()
                        || abs(GenPart_pdgId[i]) != 13 || abs(GenPart_pdgId[j]) != 13)
                    return -1.;
                const auto genMuon = [&](int k) {
                    return ROOT::Math::PtEtaPhiMVector(GenPart_pt[k], GenPart_eta[k], GenPart_phi[k],
                        wrem::get_generator_mass(GenPart_pdgId[k], GenPart_mass[k]));
                };
                return double((genMuon(i) + genMuon(j)).M());
                """,
            )
            df = df.Define(
                "lossSlice",
                "if (bareMass <= 0.) return 0; double d = massVgen - bareMass; "
                "return 1 + int(d >= 2.) + int(d >= 5.) + int(d >= 10.) + int(d >= 15.) + int(d >= 25.);",
            )
            axes.append(radiation)
            cols.extend(["lossSlice", "nominal_weight"])
            if df.HasColumn("insituCentralW"):
                df = df.Define("weightBeforeInsitu", "nominal_weight / insituCentralW")
                results.append(
                    df.HistoBoost(
                        f"{name}_beforeInsitu", axes, [*cols[:-1], "weightBeforeInsitu"]
                    )
                )
            # Shape-only shifts after event selection. Preserve the event count
            # by assigning events crossing the window to the nearest edge bin.
            for label, delta in [
                ("scaleUp", "0.001*mll"),
                ("scaleDown", "-0.001*mll"),
                ("resolutionUp", "0.10*(bareMass>0 ? mll-bareMass : 0.)"),
                ("resolutionDown", "-0.10*(bareMass>0 ? mll-bareMass : 0.)"),
            ]:
                col = "mass" + label
                df = df.Define(
                    col,
                    f"std::clamp(double(mll + {delta}), {mass_axis.edges[0]}+1.e-5, {mass_axis.edges[-1]}-1.e-5)",
                )
                results.append(df.HistoBoost(f"{name}_{label}", axes, [col, *cols[1:]]))
        results.append(df.HistoBoost(name, axes, cols))
    return results
