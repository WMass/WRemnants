"""Compare mass binnings, sideband extrapolations and prompt-shape stress tests."""

import argparse
import csv
import json
from dataclasses import replace

import numpy as np
from inputs import COARSE, FAIL, SIGNS, VARIABLE, Grid, choices
from massfit import MassModel, Shape, in_sidebands, indices, merge
from prepare import BASE, csv_write
from scipy.stats import chi2


def summarise(model, sol, interval=False):
    s = model.s
    x = sol.x
    _, m, _, _ = model.expected(x)
    coeff = x[1 : model.i_rate] if model.fixed is None else model.fixed
    prob, deriv = Shape(
        [60, *model.window, 120],
        model.shape.order,
        minimum=model.shape.minimum,
        legendre=model.shape.legendre,
    ).evaluate(coeff)
    g = np.zeros_like(x)
    g[0] = prob[1]
    g[1 : model.i_rate] = x[0] * deriv[: model.k, 1]
    core = x[0] * prob[1]
    core_err = np.sqrt(max(g @ sol.cov @ g, 0.0))
    data = s.data[model.mask]
    if interval:
        lo, hi = model.interval(sol)
    else:
        lo, hi = np.nan, np.nan
    withheld, prediction, pull = np.nan, np.nan, np.nan
    if not model.mask.all():
        mcore = m[:, ~model.mask].sum(axis=1)
        vcore = model.components(x)[3][:, ~model.mask].sum()
        withheld = s.data[~model.mask].sum()
        prediction = mcore.sum() + core
        g[model.i_rate :] += model.rates @ mcore
        pull = (withheld - prediction) / np.sqrt(prediction + vcore + g @ sol.cov @ g)
    return dict(
        bins=int(model.mask.sum()),
        min_data=int(np.min(data)),
        empty=int(np.sum(data == 0)),
        core_low=model.window[0],
        core_high=model.window[1],
        data=data.sum(),
        yield_np=x[0],
        error=sol.err[0],
        lo=lo,
        hi=hi,
        core=core,
        core_err=core_err,
        a=coeff[0],
        a_err=sol.err[1] if model.k else np.nan,
        b=coeff[1] if len(coeff) >= 2 else 0.0,
        c=coeff[2] if len(coeff) >= 3 else 0.0,
        zscale=np.exp(x[model.i_rate]) if model.free_z else 1.0,
        zscale_err=(
            np.exp(x[model.i_rate]) * sol.err[model.i_rate] if model.free_z else 0.0
        ),
        top_pull=x[model.names.index("Top")] if "Top" in model.names else 0.0,
        vv_pull=x[model.names.index("Diboson")] if "Diboson" in model.names else 0.0,
        dev=2 * sol.nll,
        ndof=model.ndof,
        asymptotic_p=chi2.sf(2 * sol.nll, model.ndof) if model.ndof else np.nan,
        edm=sol.edm,
        cond=sol.condition,
        boundary=" ".join(sol.boundary),
        withheld=withheld,
        extrapolated=prediction,
        pull=pull,
    )


def detail(model, sol):
    b, m, mp, lam = model.expected(sol.x)
    return dict(
        edges=model.s.edges,
        data=model.s.data,
        prompt_mc=model.s.mc,
        variance=model.s.var,
        fit_mask=model.mask,
        nll=sol.nll,
        y_np=b,
        prompt=m,
        prompt_profiled=mp,
        expected=lam,
        parameters=model.names,
        values=sol.x,
        cov=sol.cov,
    )


def pass_ratio(pass_grid):
    """Shape-only scale of pass data, after MC subtraction, relative to Z."""
    nominal = pass_grid.spectrum("OS").rebin(VARIABLE)
    peaking = pass_grid.np_mc("OS")[0]
    others = merge(peaking, indices(pass_grid.edges, VARIABLE)) + nominal.mc[1:].sum(
        axis=0
    )
    residual = (nominal.data - others) / nominal.mc[0]
    residual /= np.average(residual, weights=nominal.mc[0])
    return residual


def variations(grid, pass_grid):
    """Changes of prompt inputs. No selection of cuts on fail data."""
    s = grid.spectrum("OS")
    edge_idx = indices(s.edges, VARIABLE)
    transfer = np.repeat(pass_ratio(pass_grid), np.diff(edge_idx))
    for name, ratio in (
        ("pass_shape", transfer),
        ("tails_up_1pct", 1 + 0.01 * in_sidebands(s.edges)),
        ("tails_down_1pct", 1 - 0.01 * in_sidebands(s.edges)),
        ("tilt_1pct", 1 + 0.01 * ((s.edges[:-1] + s.edges[1:]) / 2 - 90) / 30),
    ):
        v, w = s.mc.copy(), s.var.copy()
        v[0] *= ratio
        w[0] *= ratio**2
        yield name, replace(s, mc=v, var=w)
    # Take the difference on the main Z sample at identical acceptance.
    # Leave the low-mass DY component unchanged.
    with np.load(grid.base / "response.npz") as response:
        np.testing.assert_array_equal(response["edges"], s.edges)
        change = (
            response[grid.cat + "_beforeInsitu"] - response[grid.cat + "_nominal"]
        ).sum(axis=(2, 3))
    for name, proc, pair in (
        ("before_insitu", 0, change),
        ("include_qcd_prompt", -1, grid.truth["prompt_QCD"][..., 0]),
        ("dy_unmatched_in_mc", 0, grid.truth["unmatched_Zmumu"][..., 0]),
    ):
        v, w = s.mc.copy(), s.var.copy()
        v[proc] += pair[0]
        w[proc] += pair[1]
        yield name, replace(s, mc=v, var=w)
    yield "no_mc_stat", replace(s, var=np.zeros_like(s.var))


def fit_grid(base, cat, pass_grid, rows, plot, ref, config):
    grid = Grid(base, cat)
    for sign in SIGNS:
        spectrum = grid.spectrum(sign)
        print(
            f"{cat} {sign}: data {spectrum.data.sum():.0f}, MC prompt {spectrum.mc.sum():.2f}, "
            f"NP MC {grid.np_mc(sign)[0].sum():.2f}",
            flush=True,
        )

        def fit(s, binning, order=1, tails=False, variant="base", **opts):
            model = MassModel(s, order, tails=tails, **opts)
            sol = model.fit()
            if sol.edm >= 1.0e-6 or (order > 1 and sol.boundary):
                sol = model.refined(sol)
            key = f"{cat}_{sign}_{binning}_{order}_{'tails' if tails else 'all'}_{variant}"
            primary = variant == "base" and binning in ("variable", "uniform2")
            stats = summarise(model, sol, interval=primary)
            rows.append(
                dict(
                    category=cat,
                    sign=sign,
                    binning=binning,
                    order=order,
                    tails=tails,
                    variant=variant,
                    **stats,
                )
            )
            if primary or (
                variant == "base" and binning in ("coarse", "anchored9", "quantile9")
            ):
                plot[key] = detail(model, sol)
            if primary and binning == "variable":
                print(
                    f"  order {order} tails {tails}: B {stats['yield_np']:.1f} "
                    f"± {stats['error']:.1f} [{stats['lo']:.1f}, {stats['hi']:.1f}], "
                    f"a {stats['a']:.3f}, b {stats['b']:.3f}, Z {stats['zscale']:.5f}, "
                    f"dev {stats['dev']:.1f}/{stats['ndof']}, "
                    f"EDM {sol.edm:.3g}, boundary {stats['boundary']}",
                    flush=True,
                )
            if (sol.edm > 1.0e-5 or sol.boundary) and not primary:
                print("  check", key, sol.edm, sol.boundary, flush=True)
            return sol

        for binning, edges in choices(spectrum).items():
            config[f"{cat}_{sign}_{binning}"] = edges.tolist()
            s = spectrum.rebin(edges)
            for order in (1, 2, 3):
                if order > 1 and binning not in (
                    "fine",
                    "uniform2",
                    "variable",
                    "coarse",
                    "uniform5",
                    "quantile9",
                    "anchored9",
                    "anchored18",
                ):
                    continue
                fit(s, binning, order)
                if binning in (
                    "variable",
                    "uniform2",
                    "fine",
                    "uniform5",
                    "anchored18",
                ):
                    fit(s, binning, order, tails=True)
        for variant, opts in (
            ("midpoint", {"midpoint": True}),
            ("falling", {"falling": True}),
            ("fixed_other_rates", {"rates": False}),
        ):
            for name, edges in (("variable", VARIABLE), ("coarse", COARSE)):
                fit(spectrum.rebin(edges), name, variant=variant, **opts)
        for left, right in [(75.0, 105.0), (84.0, 97.0), (87.0, 95.0), (89.0, 93.0)]:
            for order in (1, 2, 3):
                fit(
                    spectrum.rebin(VARIABLE),
                    "variable",
                    order,
                    tails=True,
                    variant=f"omit_{left:g}_{right:g}",
                    window=(left, right),
                )
        if sign == "OS":
            for name, alternate in variations(grid, pass_grid):
                for order in (1, 2, 3):
                    fit(alternate.rebin(VARIABLE), "variable", order, variant=name)
            for order in (1, 2, 3):
                fit(
                    spectrum.rebin(VARIABLE),
                    "variable",
                    order,
                    variant="fixed_z",
                    free_z=False,
                )
            # SS templates predict only the shape in this diagnostic. No
            # transfer factor or same-sign count is used for the OS rate.
            for order in (1, 2, 3):
                ss = MassModel(grid.spectrum("SS").rebin(VARIABLE), order)
                coeff = ss.fit().x[1 : 1 + order]
                fit(
                    spectrum.rebin(VARIABLE),
                    "variable",
                    order,
                    variant="fixed_ss_shape",
                    shape_fixed=coeff,
                )
            print(f"  nominal SS transfer comparison: {ref[cat].sum():.1f}")
    csv_write(base / "fits.csv", rows)
    (base / "edges.json").write_text(json.dumps(config, indent=2))
    np.savez_compressed(
        base / "spectra.npz",
        **{key + "__" + k: a for key, info in plot.items() for k, a in info.items()},
    )


def main(base):
    rows, plot, config = [], {}, {}
    pass_grid = Grid(base, "nominal")
    with np.load(base / "transfer.npz") as ref:
        for category in FAIL:
            fit_grid(base, category, pass_grid, rows, plot, ref, config)
    compare_ss(base, rows)


def compare_ss(base, rows):
    """Extrapolate SS mass fits through the nominal factors for comparison.

    The mass fit already includes nonprompt top in B. Remove it before
    transferring in categories that model top separately, then add it in OS.
    """
    with open(base / "transfer.csv") as fh:
        baseline = {r["category"]: r for r in csv.DictReader(fh)}
    with open(base / "checks.csv") as fh:
        top = {
            (r["category"], r["sign"]): r
            for r in csv.DictReader(fh)
            if r["origin"] == "nonprompt" and r["group"] == "Top"
        }
    estimates = []
    for row in rows:
        if (
            row["sign"] != "SS"
            or row["variant"] != "base"
            or row["binning"] != "variable"
        ):
            continue
        cat = row["category"]
        ratio = float(baseline[cat]["ratio"])
        nominal = float(baseline[cat]["total_os"])
        adjust = 0.0 if cat == "failID" else 1.0
        os_top = float(top[cat, "OS"]["new"]) * adjust
        ss_top = float(top[cat, "SS"]["new"]) * adjust
        top_stat = adjust * np.sqrt(
            float(top[cat, "OS"]["var_new"])
            + ratio**2 * float(top[cat, "SS"]["var_new"])
        )
        np.testing.assert_allclose(os_top, float(baseline[cat]["top_np_os"]), atol=0.1)
        offset = os_top - ratio * ss_top
        value = row["yield_np"] * ratio + offset
        estimates.append(
            dict(
                category=cat,
                order=row["order"],
                tails=row["tails"],
                fitted_ss=row["yield_np"],
                ratio=ratio,
                top_ss=ss_top,
                top_os=os_top,
                estimate_os=value,
                conditional_error=ratio * row["error"],
                lo=ratio * row["lo"] + offset,
                hi=ratio * row["hi"] + offset,
                nominal_os=nominal,
                delta=value - nominal,
                top_mc_stat=top_stat,
                top_scale_shift_6pct=0.06 * offset,
                withheld=row["withheld"],
                predicted=row["extrapolated"],
                pull=row["pull"],
            )
        )
    csv_write(base / "ss_transfer.csv", estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE, type=type(BASE))
    main(parser.parse_args().base)
