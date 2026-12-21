"""Identify structure in mass and test shape sharing or extra MC templates."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint
from inputs import FAIL, SIGNS, VARIABLE, Grid
from massfit import PROCS, MassModel, indices, merge, profiled_poisson
from merged import EXAMPLE, edges_for
from prepare import BASE, csv_write


def window_test(y, v):
    """Three equal intervals. An exponential gives M² = L*H at every slope."""
    l, m, h = y
    pred, diff, error = [np.nan] * 3
    if min(l, h) > 0:
        pred = np.sqrt(l * h)
        diff = m - pred
        error = np.sqrt(v[1] + 0.25 * (v[0] * h / l + v[2] * l / h))
    return dict(
        low=l,
        middle=m,
        high=h,
        total=sum(y),
        error=np.sqrt(sum(v)),
        exp_middle=pred,
        difference=diff,
        difference_error=error,
    )


def windows(grid, sign, truth):
    s = grid.spectrum(sign)
    j = SIGNS.index(sign)
    mc = np.stack([s.mc.sum(axis=0), s.var.sum(axis=0)])
    data = np.stack([s.data, s.data])
    samples = dict(
        data=data,
        prompt=mc,
        residual=np.stack([s.data - mc[0], s.data + mc[1]]),
        all_nonprompt=grid.np_mc(sign),
        top=grid.np_mc(sign, ["Top"]),
        wjets=grid.np_mc(sign, ["W"]),
        qcd=grid.np_mc(sign, ["QCD"]),
        dy_unmatched=grid.truth["unmatched_Zmumu"][..., j],
        dy_identified=grid.truth["identified_Zmumu"][..., j],
        other_nonprompt=grid.np_mc(sign, ["Ztautau", "Diboson", "PhotonInduced"]),
    )
    for name in ("SingleT", "TTSemileptonic", "TTLeptonic"):
        starts = tuple(
            f"{grid.cat}_{sign}_{t}_{name}" for t in ("identified", "unmatched")
        )
        samples[name] = sum(truth[k] for k in truth.files if k.startswith(starts))
    for name, pair in samples.items():
        v, w = merge(pair, indices(s.edges, [60.0, 80.0, 100.0, 120.0]))
        yield dict(category=grid.cat, sign=sign, sample=name, **window_test(v, w))


def template(s, grid, names):
    """Move named MC nonprompt pairs to the corresponding prompt process."""
    mc, var = s.mc.copy(), s.var.copy()
    extra = np.zeros((2,) + mc.shape)
    for name in names:
        v, w = merge(grid.np_mc(s.sign, [name]), indices(grid.edges, s.edges))
        k = PROCS.index(name)
        extra[:, k] = v, w
        mc[k] += v
        var[k] += w
    return replace(s, mc=mc, var=var), extra


def sum_nonprompt(model, sol, extra):
    """Count the profiled extra MC component once alongside the free continuum.

    Add the conditional variance of that component to the propagated Hessian
    variance. It is the Schur complement for independent Gaussian auxiliaries.
    Errors are suppressed when parameters are on a boundary.
    """

    def predict(x):
        p, _, m, v = model.components(x)
        scale = np.exp(x[model.i_rate :] @ model.rates)
        t = scale @ extra[0]
        tv = scale**2 @ extra[1]
        var = v.sum(axis=0)
        _, r, lam = profiled_poisson(model.s.data, m.sum(axis=0) + p * x[0], var)
        den = lam**2 + model.s.data * var
        w = np.divide(model.s.data, den, out=np.zeros_like(den), where=den > 0)
        value = x[0] + (t - r * tv * model.mask).sum()
        conditional = (tv - tv**2 * w * model.mask).sum()
        return value, conditional

    y, variance = predict(sol.x)
    if sol.boundary:
        return y, np.nan
    delta = np.maximum(1.0, np.abs(sol.x)) * 1.0e-5
    g = np.array(
        [
            (predict(sol.x + d)[0] - predict(sol.x - d)[0]) / (2 * h)
            for d, h in zip(np.diag(delta), delta)
        ]
    )
    return y, np.sqrt(variance + g @ sol.cov @ g)


def hybrid(grid, sign, merged=False):
    s = grid.spectrum(sign).rebin(edges_for(*EXAMPLE) if merged else VARIABLE)
    for names in [[], ["Top"], ["Zmumu"], ["Top", "Zmumu"]]:
        spec, extra = template(s, grid, names)
        for order in (1, 2, 3):
            for tails in ((False,) if merged else (False, True)):
                model = MassModel(spec, order, tails=tails)
                sol = model.fit()
                if sol.edm >= 1.0e-6 or (order > 1 and sol.boundary):
                    sol = model.refined(sol)
                total, err = sum_nonprompt(model, sol, extra)
                yield dict(
                    category=grid.cat,
                    sign=sign,
                    in_mc="+".join(names) or "none",
                    order=order,
                    tails=tails,
                    analytic=sol.x[0],
                    extra=total - sol.x[0],
                    yield_np=total,
                    error=err,
                    a=sol.x[1],
                    b=sol.x[2] if order >= 2 else 0.0,
                    c=sol.x[3] if order == 3 else 0.0,
                    dev=2 * sol.nll,
                    ndof=model.ndof,
                    top_pull=sol.x[model.names.index("Top")],
                    edm=sol.edm,
                    boundary=" ".join(sol.boundary),
                )


def joint_shapes(grid, target, merged=False):
    """No OS/SS rate relation. Share shape terms and nuisance pulls only."""
    for source in ("data", "mix"):
        spectra = []
        for sign in SIGNS:
            edges = edges_for(*EXAMPLE) if merged and sign == "OS" else VARIABLE
            s = grid.spectrum(sign).rebin(edges)
            if source == "mix":
                b = merge(grid.np_mc(sign)[0], indices(grid.edges, s.edges))
                count = target if sign == "OS" else s.data.sum() - s.mc.sum()
                s = replace(s, data=s.mc.sum(axis=0) + b * (count / b.sum()))
            spectra.append(s)
        for order in (1, 2, 3):
            for nfree in range(order + 1):
                tags = [
                    tuple(i if k < nfree else 0 for k in range(order)) for i in range(2)
                ]
                model = Joint(spectra, tags, order)
                sol = model.fit()
                os, ss = model.yields
                yield dict(
                    category=grid.cat,
                    source=source,
                    order=order,
                    free_terms=nfree,
                    yield_os=sol.x[os],
                    error_os=sol.err[os],
                    yield_ss=sol.x[ss],
                    error_ss=sol.err[ss],
                    os_reference=target,
                    dev=2 * sol.nll,
                    ndof=model.ndof,
                    edm=sol.edm,
                    boundary=" ".join(sol.boundary),
                )


def main(base):
    tests, models, sharing, wide_models, wide_sharing = [], [], [], [], []
    with np.load(base / "transfer.npz") as ref, np.load(base / "truth.npz") as truth:
        for cat in FAIL:
            grid = Grid(base, cat)
            for sign in SIGNS:
                tests.extend(windows(grid, sign, truth))
                models.extend(hybrid(grid, sign))
            sharing.extend(joint_shapes(grid, ref[cat].sum()))
            wide_models.extend(hybrid(grid, "OS", merged=True))
            wide_sharing.extend(joint_shapes(grid, ref[cat].sum(), merged=True))
            print(cat, "completed", flush=True)
            del grid
    csv_write(base / "windows.csv", tests)
    csv_write(base / "hybrid.csv", models)
    csv_write(base / "sharing.csv", sharing)
    csv_write(base / "merged_hybrid.csv", wide_models)
    csv_write(base / "merged_sharing.csv", wide_sharing)


def enriched_mixture(base):
    """Sensitivity to each source at fixed total, including shape statistics."""
    from closure import influence
    from enriched import enriched, inputs, transfer

    rows = []
    for cat in ("failHLT", "failID"):
        g, top, r, _ = inputs(base, cat)
        sel = enriched(g)
        os, _, info = transfer(g, sel, top, r)
        s = os.rebin(VARIABLE)
        target = info["direct"]
        by_group = {}
        with np.load(g.file) as f:
            for key in f.files:
                if not key.startswith(("identified_", "unmatched_")):
                    continue
                group = key.split("_", 1)[1]
                values = (
                    f[key].reshape(2, g.ncell, -1, 2)[..., 0][:, sel, :].sum(axis=1)
                )
                by_group[group] = by_group.get(group, 0.0) + merge(
                    values, indices(g.edges, VARIABLE)
                )
        all_np = sum(by_group.values())
        for omit in ("none", "QCD", "W", "Top", "Zmumu"):
            w, v = all_np - by_group.get(omit, 0.0)
            if w.min() < 0.0 or v.min() < -1.0e-7:
                raise ValueError(f"Unphysical injection for {cat} without {omit}")
            data = s.mc.sum(axis=0) + target * w / w.sum()
            for k in (3, 6):
                m = MassModel(replace(s, data=data), k, legendre=True)
                sol = m.fit()
                if sol.edm > 1.0e-6 or sol.boundary:
                    sol = m.refined(sol)
                score = influence(m, sol)
                score = (score - score @ w / w.sum()) * target / w.sum()
                variance = v @ score**2
                qcd = by_group["QCD"][1] @ score**2 if omit != "QCD" else 0.0
                rows.append(
                    dict(
                        category=cat,
                        omit=omit,
                        order=k,
                        fraction_removed=1.0 - w.sum() / all_np[0].sum(),
                        target=target,
                        bias=sol.x[0] - target,
                        template_error=np.sqrt(variance),
                        qcd_variance_fraction=qcd / variance,
                        fit_error=sol.err[0],
                        dev=2 * sol.nll,
                        ndof=m.ndof,
                        edm=sol.edm,
                        boundary=" ".join(sol.boundary),
                    )
                )
                print(
                    cat,
                    omit,
                    k,
                    round(sol.x[0] - target, 1),
                    "±",
                    round(np.sqrt(variance), 1),
                    "QCD share of variance",
                    round(qcd / variance, 4),
                    flush=True,
                )
    csv_write(base / "enriched_mixture.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--enriched", action="store_true")
    args = parser.parse_args()
    if args.enriched:
        enriched_mixture(args.base)
    else:
        main(args.base)
