"""Build the standalone study note from checked tables and framework plots."""

import argparse
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from publish import BASE, TABLES

FAIL = ("failIso", "failHLT", "failID")
NAMES = ("Exponential", "Log-quadratic", "Log-cubic")
SUB = {"failIso": "Isolation", "failHLT": "Trigger", "failID": "ID and IP"}
BINS = {
    "fine": "0.5 GeV",
    "uniform2": "2 GeV",
    "variable": "Variable 18",
    "anchored18": "Anchored 18",
    "coarse": "Variable 9",
    "quantile9": "Quantile 9",
    "anchored9": "Anchored 9",
    "uniform10": "10 GeV",
    "three": "20 GeV",
}

TOP = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nonprompt dimuons in the in-situ Z efficiency measurement</title>
<style>
*{box-sizing:border-box}html{font:17px/1.56 system-ui,sans-serif;color:#192d40;background:#fff}
body{margin:0}main,header,nav,footer{max-width:1120px;padding:0 28px;margin:0 auto}
header{padding-top:38px;padding-bottom:15px}h1,h2,h3{color:#102c48;line-height:1.2;letter-spacing:-.025em}
h1{font-size:clamp(1.85rem,4.3vw,2.85rem);max-width:925px;margin:.28em 0}
h2{font-size:1.68rem;border-top:1px solid #cbd9e4;padding-top:1.25em;margin:1.65em 0 .6em}
h3{font-size:1.19rem;margin:1.45em 0 .5em}p,ul,ol{max-width:90ch}
a{color:#075a9b;text-underline-offset:3px}a:hover{color:#993300}
nav{display:flex;gap:7px 19px;flex-wrap:wrap;font-size:.93rem;padding-bottom:.7rem}
.kicker{font-weight:650;letter-spacing:.065em;text-transform:uppercase;color:#30627d;font-size:.84rem}
.lead{font-size:1.09rem;margin:.8rem 0}.call{border-left:5px solid #126b72;padding:12px 20px;
margin:1.2rem 0;background:#eef8f8}.call p{margin:.25rem 0}.muted,figcaption,footer,small{color:#496071;font-size:.9rem}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:min(100%,720px);font-size:.91rem;
font-variant-numeric:tabular-nums;margin:8px 0 12px}td,th{padding:7px 11px;white-space:nowrap;
text-align:right;border-bottom:1px solid #d6e0e8}td:first-child,th:first-child{text-align:left}
th{font-weight:620;color:#133b59;background:#eaf2f6}tbody tr:nth-child(even){background:#f7fafc}
tbody tr:hover{background:#fef3d8}figure{padding:0;margin:1.1em 0}img{max-width:100%;height:auto}
figcaption{max-width:100ch;margin:.3em 0 .9em}summary{cursor:pointer;color:#154c77;font-weight:600}
details{margin:1.2em 0;padding:.7em 1em;background:#f6f9fb;border-radius:4px}details[open] summary{margin-bottom:1em}
code{font: .88em ui-monospace,monospace;overflow-wrap:anywhere}.eq{font-family:Georgia,serif;
font-size:1.17rem;padding:8px 14px;background:#f1f6fb;display:inline-block}
.downloads{columns:2;line-height:1.9}.gallery{display:grid;grid-template-columns:1fr 1fr;gap:15px}
footer{padding-bottom:30px;margin-top:2em}li{margin:.35em 0}
@media(max-width:690px){html{font-size:16px}main,header,nav,footer{padding-left:15px;padding-right:15px}
.downloads{columns:1}.gallery{grid-template-columns:1fr}td,th{padding:6px 8px}}
</style></head><body>
<header><div class="kicker">CMS work in progress · 2016 postVFP · 16.81 fb⁻¹ · 13 TeV</div>
<h1>Can the dimuon mass constrain nonprompt backgrounds in the Z efficiency fit?</h1>
<p class="lead">A study of the opposite-sign and same-sign failure categories used in the simultaneous W and Z measurement.</p>
</header>
<nav><a href="summary.pdf">Two-page PDF</a><a href="#result">Result</a><a href="#enriched">Enriched sample</a><a href="#wide">Wide Z bin</a>
<a href="#ratio">OS/SS ratio</a><a href="#ss">Same sign</a><a href="#os">Full resolution</a>
<a href="#prompt">Prompt control</a><a href="#binning">Binning</a><a href="#validation">Validation</a>
<a href="#combined">W+Z use</a><a href="#method">Method</a><a href="#files">Files</a></nav><main>
"""


def fmt(x, decimals=0):
    if not np.isfinite(x):
        return "—"
    value = round(float(x), decimals) or 0.0
    return f"{value:,.{decimals}f}".replace("-", "−")


def unc(x, err, precision=0):
    return fmt(x, precision) + (
        " ± " + fmt(err, precision) if np.isfinite(err) else " *"
    )


def probability(x):
    return "—" if not np.isfinite(x) else f"{x:.3f}"


def percent(x, digits=1):
    return fmt(x * 100, digits) + "%"


def table(headings, rows):
    def row(items, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in items)
            + "</tr>"
        )

    result = (
        '<div class="scroll"><table><thead>' + row(headings, "th") + "</thead><tbody>"
    )
    for values in rows:
        assert len(values) == len(headings)
        result += row(values, "td")
    return result + "</tbody></table></div>"


def fig(name, description):
    return f"""<figure><a href="{name}.png"><img src="{name}.png" loading="lazy"
    alt="{escape(description)}"></a><figcaption>{escape(description)}
    <a href="{name}.pdf">PDF</a> · <a href="{name}.png">PNG</a> ·
    <a href="{name}.log">Log</a></figcaption></figure>"""


def details(label, body):
    return f"<details><summary>{escape(label)}</summary>{body}</details>"


def pick(df, **kwargs):
    keep = np.ones(len(df), bool)
    for key, value in kwargs.items():
        keep &= df[key].to_numpy() == value
    return df.loc[keep]


def one(df, **kwargs):
    rows = pick(df, **kwargs)
    if len(rows) != 1:
        raise ValueError(f"Found {len(rows)} instead of one row for {kwargs}")
    return rows.iloc[0]


def dev(row):
    return fmt(row.dev, 1) + "/" + str(int(row.ndof))


def boundary(row):
    return " *" if pd.notna(row.boundary) or row.edm > 1.0e-5 else ""


def profile(row):
    return f"{fmt(row.yield_np)} [{fmt(row.lo)}, {fmt(row.hi)}]" + boundary(row)


def direct(t, cat):
    return one(t["by_pt"], category=cat, pt_low=26.0, pt_high=65.0)


def wide(t, cat):
    return one(
        t["merged"],
        category=cat,
        left=70.0,
        right=105.0,
        width=2.5,
        order=1 if cat == "failIso" else 2,
    )


def fits_page(t, sign, tails):
    rows = []
    for cat in FAIL:
        for order, name in enumerate(NAMES, 1):
            sel = dict(
                category=cat, sign=sign, binning="variable", order=order, tails=tails
            )
            r = one(t["fits"], variant="base", **sel)
            toy = one(t["toys"], test="gof", **sel)
            np.testing.assert_allclose(toy.target, r.dev, rtol=1.0e-6, atol=1.0e-7)
            rows.append(
                [cat, name, profile(r), fmt(r.core), dev(r), probability(toy.pvalue)]
            )
    return table(
        [
            "Category",
            "Continuum",
            "B [profile range]",
            "B in 80–100",
            "D / dof",
            "Toy p",
        ],
        rows,
    )


def holdout_page(t, sign):
    rows = []
    for cat in FAIL:
        for order, name in enumerate(NAMES, 1):
            sel = dict(
                category=cat, sign=sign, binning="variable", order=order, tails=True
            )
            r = one(t["fits"], variant="base", **sel)
            toy = one(t["toys"], test="gof", **sel)
            np.testing.assert_allclose(
                r.withheld - r.extrapolated, toy.withheld_diff, atol=1.0e-5
            )
            rows.append(
                [
                    cat,
                    name,
                    fmt(r.withheld),
                    fmt(r.extrapolated, 1),
                    fmt(toy.withheld_diff, 1),
                    f"[{fmt(toy.withheld_q16)}, {fmt(toy.withheld_q84)}]",
                    probability(toy.withheld_p),
                ]
            )
    return table(
        [
            "Category",
            "Continuum",
            "Observed",
            "Predicted",
            "Difference",
            "Toy 16–84%",
            "Tail p",
        ],
        rows,
    )


def download_page(base, tables):
    parts = [
        '<h2 id="files">Tables, fit checks and plots</h2>',
        '<p>Download the <a href="edges.json">physical mass edges</a> or the '
        '<a href="sha256.json">file checksums</a>. The edge list covers the pooled, enriched and wide-bin fits. '
        "For example, <code>merged_70_105_2.5</code> encodes the pooled OS example. "
        "Values in the CSV files retain full precision.</p>",
        '<ul class="downloads">',
    ]
    parts += [f'<li><a href="{key}.csv">{TABLES[key]}</a></li>' for key in tables]
    parts.append("</ul>")
    for folder, order in [
        ("rabbit/enriched", 3),
        ("rabbit/merged", 1),
        ("rabbit/merged", 2),
        ("rabbit", 1),
        ("rabbit", 2),
        ("rabbit", 3),
    ]:
        name = NAMES[order - 1]
        check = pd.read_csv(base / f"{folder}/check_exp{order}.csv")
        gallery = ""
        for r in check.itertuples():
            sign, cat = r.channel.split("_")
            if folder == "rabbit/enriched" and cat != "failIso":
                continue
            filename = f"{folder}/postfit_exp{order}_mll_{r.channel}_BaseMapping"
            assert (
                base / folder / "plots" / (filename.split("/")[-1] + ".pdf")
            ).exists()
            gallery += fig(
                filename,
                f"{sign} {cat}, {name.lower()}. The band is conditional on the fitted model.",
            )
        grid = {
            "rabbit/merged": "Wide Z bin",
            "rabbit/enriched": "Enriched sample",
        }.get(folder, "18 bins")
        label = f"{grid} · {name} · {len(check)} Rabbit post-fit " + (
            "stacks" if len(check) > 1 else "stack"
        )
        if folder == "rabbit/enriched":
            label = (
                "Enriched sample · Log-cubic · Isolation stack and all three fit checks"
            )
        parts.append(
            details(
                label,
                f'<a href="{folder}/check_exp{order}.csv">Numerical comparison</a>'
                + '<div class="gallery">'
                + gallery
                + "</div>",
            )
        )
    return "".join(parts)


def method(t, base):
    checks = t["checks"]
    compare = pd.concat(
        pd.read_csv(p) for p in (base / "rabbit").glob("**/check_exp*.csv")
    )
    toys = t["toys"]
    return f"""
    <h2 id="method">Method and reproducibility</h2>
    <h3>Event selection and reference</h3>
    <p>Use the in-situ selection in <code>mz_dilepton.py</code> on full 2016 postVFP SingleMuon data.
    The tag passes ID and trigger. A single tag makes the other muon the probe. With two tags,
    event parity chooses the probe. The probe pT axis runs from 26 to 65 GeV, including the
    65 GeV endpoint. The SS sample combines both charge signs.</p>
    <ul>
    <li><b>failIso</b> has two tags and the probe fails the offline isolation cut.</li>
    <li><b>failHLT</b> has one tag and the probe passes ID but fails the trigger. There is no offline isolation requirement.</li>
    <li><b>failID</b> has one tag and the probe fails ID or impact parameter requirements.</li></ul>
    <p>Both simulated legs must have generator flavour 1 or 15 to enter the prompt template.
    All other pairs, including unmatched legs, enter the nonprompt definition. This makes a
    small peaking component possible. Keep the two-prompt component of the inclusive QCD sample
    out of the baseline to avoid possible double counting. Its inclusion is a variation.
    The nominal spectra use iteration-2 in-situ scale factors, so this test is conditional on an
    existing efficiency calibration.</p>
    <p>The direct SS comparison subtracts prompt pairs using the same definition as the mass fit.
    It uses the December 14 W+Z transfer factors and puts the separately simulated nonprompt top
    back once in failIso and failHLT. No W data or W fit parameters enter the mass fits.
    In the W+Z tensor the initial Fake yield is distributed with a constant density in the
    probe coordinates. <code>AxisExpPolyModel</code> subsequently fits that shape.
    We use the prefit totals as benchmarks for injections and design, and do not interpret
    the starting distribution as a measured pT spectrum.</p>
    <h3>Counts in physical mass intervals</h3>
    <p>The model predicts an event count for each interval. Its continuum yield B always refers to
    the full 60–120 GeV window, including when only the tails enter the likelihood.</p>
    <div class="eq">μᵢ = z Zᵢ + Σⱼ θⱼ Pⱼᵢ + B · ∫<sub>lᵢ</sub><sup>hᵢ</sup> f(m) dm / ∫<sub>60</sub><sup>120</sup> f(m) dm</div>
    <p>Here f(m) = exp(a x + b x² + c x³) and x = (m − 90 GeV)/(30 GeV). The exponential has
    b = c = 0 and the log-quadratic has c = 0. Integrate the exponential exactly, with the
    flat limit (hᵢ − lᵢ)/60. Integrate the curved alternatives by 20-point Gauss–Legendre quadrature.
    The continuum is positive and only the sign-restricted exponential variation forces a falling slope.
    Prompt histograms already contain counts. The plots of a mass density divide by the bin width after fitting.</p>
    <p>Fit independent Poisson bins. The main Z normalization floats for OS and stays at its MC value for SS.
    The top, diboson and photon-induced QG and GG rates have Gaussian-constrained log-normal
    shifts of 6%, 16%, 25% and 10% respectively. The small prompt Z→ττ and W terms are fixed.
    Keep signed weights and sum of squared weights. Profile the independent Gaussian MC bin errors.
    The nominal fit bounds B at zero, each free shape coefficient at ±6 and log z at ±3.
    An asterisk marks a boundary or failed curvature check. The reported profile ranges use
    2ΔNLL = 1. They omit uncertainty from the choice of continuum, inherited efficiencies and
    other prompt shape mismodelling.</p>
    <p>Goodness of fit uses D = 2 times the likelihood difference to saturated counts,
    with the auxiliary penalties. The displayed dof subtract the number of unconstrained
    parameters and are descriptive at boundaries. For each toy p-value, generate counts and
    auxiliary observations from the fitted model, refit and add one to the tail count and
    denominator. The smallest resolvable p-value for 1,000 successful trials is 0.001.
    Model comparisons and the 75–84 GeV diagnostic were explored on these data.
    These p-values do not correct for choosing among alternatives.</p>
    <h3>Independent checks</h3>
    <p>The projection onto the original fail grids reproduces each of the 23,664 cells in each
    sign of the December 14 data. All 52,732 input paths match the December productions.
    The MC comparison with the December 12 prompt split
    has a largest absolute per-cell difference of {checks.max_abs_cell.max():.3g} events.
    The current code applies the continuum photon vacuum-polarization correction to
    the 0.2–2 GeV DY sample since revision <code>6f306d9f</code>. A rerun of its 157 files
    with the earlier setting reproduces the old dimuon DY sums and squared weights to
    {t["vp_check"].max_check.max():.2g}. The two settings shift the fitted full-window
    exponential or log-cubic background yield by at most {t["vp_check"].difference.abs().max():.2f}
    events. The main results use the current correction.
    The 2–10 GeV DY input list was pinned to that production. This excludes 127 newer files
    including 16 empty files and leaves the shared inputs untouched.</p>
    <p>Several original Slurm wrappers exited with errors after saving their output
    when the shared script changed. The checks used the files, per-cell yields and
    second moments above. All seven independent production jobs with photon and
    isolation flags completed successfully. Summing the additional classes reproduced
    every mass bin, including its simulated sum of squared weights, in the common
    probe pT, recoil, charge-sign and origin projections for pass and fail samples.</p>
    <p>The independent SciPy solver and the public Rabbit fit agree on {len(compare)} interior
    solutions for degrees one through three. The largest yield difference is {compare['diff'].abs().max():.3g} events, and
    the largest difference in a total post-fit bin is {compare.max_total_bin_diff.max():.3g} events.
    Rabbit uses a flat Fake density with a count proportional to each physical width and zero MC
    variance. The external parameter model multiplies that count by a normalized bin-average
    density. The two implementations compare the same MC statistical treatment. Boundary
    solutions remain visible in the scan and are excluded from the unbounded Rabbit check.</p>
    <p>There are {int(toys.n.sum()):,} fits in the original {len(toys)} toy configurations,
    with {int(toys.failed.sum()):,} excluded by the numerical checks. The simultaneous
    SS test, wide-bin OS fit, four-pT study and common transfer test use additional
    ensembles of 1,000, {int(t["merged_toys"].n.sum()):,}, {int(t["pt_toys"].n.sum()):,}
    and {int(t["transfer_toys"].n.sum()):,} experiments respectively.
    Different binnings of the
    same injected spectrum use the same random draws. The reported coverage is the fraction
    with 2ΔNLL at the injected B at most one. The pseudoexperiments test the fit conditional
    on the chosen simulation and shape family. The enriched sample has an additional
    9,000 experiments, with a fixed selection in every trial. There are 18,000
    additional fits of the same enriched trigger and ID experiments with extra
    coefficients. The ratio toys reuse the same random draws when a constrained
    solution reveals a better starting point in the less constrained model.
    All numerical checks pass after these retries. Boundary solutions are
    counted separately from numerical failures.</p>
    <p>Source and commands are in <code>WRemnants/scripts/studies/insitu_mass/README.md</code>.
    The study is opt-in. Intermediate histograms, fit tensors, full logs and arrays are under
    <code>{escape(str(base))}</code>.</p>
    """


def sign_comparison(t):
    values = []
    for cat in FAIL:
        total = one(t["windows"], category=cat, sign="SS", sample="residual")
        values.append(
            [
                cat,
                fmt(total.low, 1),
                fmt(total.middle, 1),
                fmt(total.high, 1),
                fmt(total.exp_middle, 1),
                unc(total.difference, total.difference_error, 1),
            ]
        )
    counts = table(
        [
            "Category",
            "60–80",
            "80–100",
            "100–120",
            "√(low × high)",
            "Middle − prediction",
        ],
        values,
    )
    transfer = []
    for cat in FAIL:
        ref = one(t["transfer"], category=cat)
        take = lambda order, tails: one(
            t["ss_transfer"], category=cat, order=order, tails=tails
        )

        def estimate(r):
            return f"{fmt(r.estimate_os)} [{fmt(r.lo)}, {fmt(r.hi)}]"

        transfer.append(
            [
                cat,
                fmt(ref.ratio, 2),
                fmt(ref.total_os),
                estimate(take(1, True)),
                estimate(take(3, True)),
                estimate(take(3, False)),
            ]
        )
    comparison = table(
        [
            "Category",
            "OS/SS",
            "W+Z start",
            "Exponential tails",
            "Log-cubic tails",
            "Log-cubic full",
        ],
        transfer,
    )
    bin_checks = []
    for cat in FAIL:
        rows = pick(
            t["fits"], category=cat, sign="SS", order=3, variant="base", tails=True
        )
        values = [
            fmt(one(rows, binning=k).extrapolated, 1)
            for k in ("fine", "uniform2", "variable", "anchored18")
        ]
        bin_checks.append([cat, fmt(one(rows, binning="variable").withheld), *values])
    bin_test = table(
        ["Category", "Data", "0.5 GeV", "2 GeV", "Variable 18", "Anchored 18"],
        bin_checks,
    )
    return f"""
    <h2 id="ss">Can the SS tails predict the centre?</h2>
    <p>Subtract the nominal prompt MC for a quick shape check. In three equal 20 GeV intervals
    a single exponential obeys M² = L × H for any slope. The trigger and ID samples have
    more events in the middle than that relation predicts. The quoted errors use data and
    MC counting statistics. The fits below use the original counts.</p>
    {counts}
    {fig("ss_density","Same-sign data after nominal prompt subtraction, with fits over 60–120 GeV. Horizontal bars span the physical mass bins. Vertical bars combine Poisson intervals and MC statistics.")}
    <h3>Predicting data excluded from the fit</h3>
    <p>Fit 60–80 and 100–120 GeV, then predict the total count in 80–100 GeV, including prompt MC.
    The difference is observed minus predicted. The last columns show the central 68% of that
    difference in refitted pseudoexperiments and the probability of an absolute difference
    at least as large as observed. The toys include the Poisson fluctuation of the withheld events.</p>
    {holdout_page(t,"SS")}
    {details("Stability of the log-cubic prediction for 80–100 GeV", bin_test)}
    <p>Changing the mass binning shifts the log-cubic prediction by at most 7 events for
    failHLT and 11 events for failID. This is small compared with the variation across
    continuum models. Variable 18 has the same 5 GeV tail bins as a uniform 5 GeV grid.</p>
    {details("Full-window SS fits and goodness of fit", fits_page(t,"SS",False))}
    {details("SS fits in the tails and goodness of fit", fits_page(t,"SS",True))}
    <h3>Propagating the SS result with the existing transfer factors</h3>
    <p>The estimate is R × (B<sub>SS</sub> − T<sub>SS</sub>) + T<sub>OS</sub>. T is nonprompt top
    where the reference keeps it separately and zero for failID. Brackets show the conditional
    profile range at fixed R and T. This tests the mass interpolation. It provides no
    independent test of R. A fit to the full SS spectrum is already nearly fixed by its event count.</p>
    {comparison}
    """


def binning(t):
    occ = t["occupancy"]
    out = []
    for key, name in BINS.items():
        groups = []
        for cat in FAIL:
            get = lambda k: one(occ, grid="native", category=cat, sign="OS", binning=k)
            r = get(key)
            groups.extend(
                [
                    percent(r.frac_zero),
                    fmt(r.expected_rel_error / get("fine").expected_rel_error, 2),
                ]
            )
        out.append([name, *groups])
    design = table(
        [
            "Binning",
            "Iso empty",
            "σ ratio",
            "HLT empty",
            "σ ratio",
            "ID empty",
            "σ ratio",
        ],
        out,
    )
    counts = []
    for cat in FAIL:
        for level, label in (
            ("native", "Original"),
            ("regional", "Regional"),
            ("kinematic", "pT and recoil"),
        ):
            r = one(occ, category=cat, sign="SS", grid=level, binning="variable")
            counts.append(
                [
                    cat,
                    label,
                    fmt(r.cells),
                    fmt(r["median"]),
                    percent(r.frac_zero),
                    percent(r.frac_lt5),
                ]
            )
    ss = table(
        ["Category", "Pooling", "Cells", "Median SS", "Empty", "Fewer than 5"], counts
    )
    yield_rows = []
    for strategy, name in BINS.items():
        row = [name]
        for cat in FAIL:
            r = one(
                t["fits"],
                binning=strategy,
                category=cat,
                sign="OS",
                variant="base",
                order=1,
                tails=False,
            )
            row += [unc(r.yield_np, r.error), dev(r)]
        yield_rows.append(row)
    fit_scan = table(
        [
            "Exponential",
            "Iso yield",
            "D / dof",
            "HLT yield",
            "D / dof",
            "ID yield",
            "D / dof",
        ],
        yield_rows,
    )
    return f"""
    <h2 id="binning">Choosing a mass binning</h2>
    <p>Poisson fits can use bins containing zero events. A bin with zero data and a positive
    expected count constrains the model. A bin excluded by the kinematics carries no such information.
    With 18 mass bins on the original probe grids, 99.8% of SS bins in isolation,
    95.6% in trigger and 88.8% in ID contain no events. Even the median SS count
    <em>before</em> adding mass is zero in trigger and isolation. A separate slope
    in every probe cell is out of reach. Pooling or sharing parameters is essential.</p>
    {fig("occupancy","The left panel counts empty bins of the original probe grids. The right panel estimates the precision cost of merging bins for a specified continuum. Lower ratios retain more information.")}
    <p>The design calculation fixes the relative nonprompt populations to the W+Z starting template,
    with tiny negative cells set to zero and the total restored. It uses one common rate and slope,
    a free Z normalization per OS cell, MC bin variances and the small background priors.
    The example exponential has a = −0.8 and is restricted to the kinematically allowed range
    of each cell. The σ ratios compare the Fisher errors on the common background rate to 0.5 GeV bins.
    Empty MC cells contribute zero estimated variance, which can make the finest grids
    look too precise. The relative errors are for design only. Injection tests below
    address fit stability and shape bias.</p>
    {details("OS occupancy and relative expected errors",design)}
    {details("SS occupancy with the 18 variable mass bins",ss)}
    {details("OS exponential fits across alternative mass binnings",fit_scan)}
    <h3>Physical edges for quantile bins</h3>
    <p>The preferred starting grid for pooled fits uses the following edges in GeV.</p>
    <p><code>60, 65, 70, 75, 80, 84, 87, 89, 90, 91, 92, 93, 95, 97, 100, 105, 110, 115, 120</code></p>
    <p>For the pooled OS fits, snap quantiles of the prompt MC to 0.5 GeV boundaries.
    For SS, use a fixed reference exponential. Anchored quantiles divide each of
    60–80, 80–100 and 100–120 GeV separately. For the occupancy study the OS quantiles
    also include the illustrative continuum, separately for each cell. Collapse repeated
    boundaries. The likelihood always uses the physical mass edges.
    In OS failHLT, for example, one quantile spans 91–91.5 GeV and another spans
    94.5–120 GeV. A flat continuum gives the second bin 51 times the count of
    the first. Treating both as unit-width quantiles would assign equal counts.</p>
    <p>
    Three intervals alone leave no degrees of freedom for an OS exponential with a free
    Z rate, background yield and slope.</p>
    {fig("mass_cuts","Example edges for the pooled opposite-sign fits. Equal probability intervals can concentrate most boundaries near the Z peak.")}
    <h3>The recoil dependence changes the allowed mass range</h3>
    <p>For probe pT p, tag pT t and projected reconstructed recoil u = p + t cos Δφ,
    the dimuon kinematics give m² ≥ 4p(p − u). Using the lower pT edge and the highest
    recoil allowed by the quantile map, the full region below 80 GeV is forbidden
    in 1,185 of 5,712 failIso cells and 3,518 of 16,320 failHLT cells. The observed
    and simulated spectra have no entries below these conservative bounds.</p>
    <p>For example, in failHLT at 38–45 GeV and the lowest 30% of recoil, the OS data
    contain 0, 156,045 and 6,007 events in the three equal mass intervals. The SS counts
    are 0, 165 and 201. This is a selection effect. Fit a conditional shape or pool across
    recoil before using a smooth mass interpolation.</p>
    {fig("recoil_support","Kinematic lower bounds and observed sideband occupancy. The bound is conservative and does not describe the full selection turn-on.")}
    """


def prompt_control(t):
    rows = []
    for cat in FAIL:
        for level, label in (
            ("inclusive", "One Z rate"),
            ("native", "Z rate per cell"),
        ):
            r = one(t["projection"], category=cat, grid=level, left=75, right=84)
            rows.append(
                [
                    cat,
                    label,
                    fmt(r.data),
                    fmt(r.z),
                    fmt(r.other),
                    unc(r.residual, r.error),
                ]
            )
    projection = table(
        [
            "Category",
            "Z normalization",
            "Data",
            "Fitted Z",
            "Other prompt",
            "Remaining",
        ],
        rows,
    )
    r = one(t["response_windows"], category="failHLT", left=75, right=84)
    groups = [
        ("probe_noniso", "Nonisolated, photon"),
        ("probe_iso", "Isolated, photon"),
        ("other_noniso", "Nonisolated, no photon"),
        ("other_iso", "Isolated, no photon"),
    ]
    counts = [
        [
            label,
            fmt(r[k + "_data"]),
            fmt(r[k + "_before"]),
            fmt(r[k + "_z"]),
            fmt(r[k + "_data"] - r[k + "_z"]),
        ]
        for k, label in groups
    ]
    tag_counts = table(
        ["Probe in failHLT", "Data", "Z before SF", "Z after SF", "Data − Z after SF"],
        counts,
    )
    checks = []
    for shift, split, loss, label in [
        ("nominal", "none", 0, "Nominal"),
        ("beforeInsitu", "none", 0, "Before in-situ SF"),
        ("before_probe", "none", 0, "Before SF on photon probes only"),
        ("pass_shape", "none", 0, "Shape from pass control"),
        ("nominal", "loss", 5, "Float mass loss ≥ 5 GeV"),
        ("nominal", "probe", 0, "Float probe photon"),
        ("nominal", "tag", 0, "Float tag photon"),
        ("nominal", "probe_noniso", 0, "Float nonisolated probe photon"),
        ("pass_shape", "probe", 0, "Pass shape and float probe photon"),
        (
            "pass_shape",
            "probe_noniso",
            0,
            "Pass shape and float nonisolated probe photon",
        ),
    ]:
        x = one(
            t["response_fits"],
            category="failHLT",
            shift=shift,
            split=split,
            loss=loss,
            order=3,
        )
        checks.append(
            [
                label,
                fmt(x.yield_np) + boundary(x),
                fmt(x.zscale, 3),
                unc(x.relative, x.relative_error, 3) if split != "none" else "—",
                dev(x),
            ]
        )
    stress = table(
        ["Trigger-fail variation", "B", "Z scale", "Subset / rest", "D / dof"], checks
    )
    return f"""
    <h2 id="prompt">Why the OS subtraction matters</h2>
    <p>Assume the W+Z starting total for this check only. Subtract the smaller
    prompt backgrounds and normalize Z to the remaining full-window count after removing that yield.
    The residual in any subinterval must then be nonnegative in expectation for <em>any</em>
    physical nonprompt shape. The inclusive check assumes no mass or probe distribution for B.
    With one Z rate per cell, apportion B using the starting probe fractions.</p>
    <h3>Residual in 75–84 GeV</h3>
    {projection}
    <p>At the central prompt shape the inclusive failHLT residual reaches zero
    only if the assumed nonprompt total increases to
    {fmt(one(t["projection"],category="failHLT",grid="inclusive",left=75,right=84).minimum)}.
    This number follows by lowering the Z rate in the subtraction. It is a diagnostic
    of the shape mismatch, with no confidence level attached.</p>
    <p class="muted">Errors propagate shared data counts, signed MC statistics and minor background
    normalization priors. These do not include the uncertainty on the assumed nonprompt total,
    inherited efficiencies or prompt mass shape. The interval was selected after inspecting the data.</p>
    {fig("prompt_check","After imposing the nominal nonprompt total, the residual in OS failHLT goes negative on the low side of the peak. The two normalizations use the same events.")}
    <h3>Association with photon reconstruction</h3>
    <p>The following check uses data from all processes and the main prompt Z→μμ sample only,
    at the nominal luminosity, in the same 75–84 GeV interval. The flag is
    <code>Muon_fsrPhotonIdx ≥ 0</code> on the probe. About {percent(r.loss_ge5/r.main_z)}
    of prompt Z events in this interval have a pre-FSR mass at least 5 GeV above the mass
    of the two matched generator muons. This mass difference is a proxy for radiation.</p>
    {tag_counts}
    {fig("photon_check","The denominator in every panel is all OS trigger-fail events for the respective sample and mass bin. The right panel requires both offline isolation failure and a photon on the probe. Only counting errors are shown.")}
    <p>Removing the iteration-2 weights changes ID, trigger and tag factors together.
    The trigger-fail probe has no separate isolation factor. A reconstructed photon can also
    come from another source. This comparison locates a shape disagreement without identifying
    a unique cause.</p>
    <h3>Effect on the mass-only fit</h3>
    <p>Repeat the OS failHLT log-cubic fit. A floated subset gets a second relative normalization
    of the main prompt Z template, with its own disjoint MC variance. The pass control transfers
    a shape-only ratio after subtracting all other simulated sources. These variations are
    diagnostic and their spread is not a calibrated systematic error.</p>
    {stress}
    <p>One combination can give a small global deviance. The yield then depends strongly
    on how the MC is split. These mass-only fits have no requirement to match the
    actual counts in each photon class. A good inclusive description is insufficient
    to establish that the separation into prompt and nonprompt is correct.</p>
    """


def validation(t):
    rows = []
    for cat in FAIL:
        for order, name in enumerate(NAMES, 1):
            s = one(
                t["closure"],
                category=cat,
                sign="OS",
                binning="variable",
                order=order,
                source="mix",
                tails=False,
            )
            ss = one(
                t["closure"],
                category=cat,
                sign="OS",
                binning="variable",
                order=order,
                source="ss_data",
                tails=False,
            )
            rows.append(
                [
                    cat,
                    name,
                    fmt(s.target),
                    unc(s.bias, s.template_err),
                    fmt(s.bias_sigma, 1),
                    unc(ss.bias, ss.template_err),
                    fmt(ss.bias_sigma, 1),
                ]
            )
    closure = table(
        ["Category", "Fit", "Injected B", "MC bias", "In σ", "SS-shape bias", "In σ"],
        rows,
    )
    trial = []
    for cat in FAIL:
        for label, origin, k in [
            ("Exp → exp", "inject", 1),
            ("Curved → exp", "curved", 1),
            ("Curved → log-cubic", "curved", 3),
        ]:
            r = one(
                t["toys"],
                category=cat,
                sign="OS",
                binning="variable",
                tails=False,
                test=origin,
                order=k,
            )
            trial.append(
                [
                    cat,
                    label,
                    fmt(r.bias, 1),
                    fmt(r.sd),
                    percent(r.coverage),
                    percent(r.boundary_zero),
                    percent(r.boundary_shape),
                ]
            )
    toys = table(
        [
            "Category",
            "Truth → fit",
            "Mean bias",
            "Spread",
            "Coverage",
            "B at zero",
            "Shape at limit",
        ],
        trial,
    )
    pooled = []
    for cat in FAIL:
        for key, name in (
            ("fine", "0.5 GeV"),
            ("variable", "Variable 18"),
            ("coarse", "Variable 9"),
            ("anchored9", "Anchored 9"),
            ("quantile9", "Quantile 9"),
        ):
            r = one(
                t["toys"],
                category=cat,
                sign="OS",
                binning=key,
                tails=False,
                test="inject",
                order=1,
            )
            pooled.append(
                [
                    cat,
                    name,
                    fmt(r.bias, 1),
                    fmt(r.sd),
                    percent(r.coverage),
                    percent(r.boundary_zero),
                    percent(r.boundary_shape),
                ]
            )
    scan = table(
        [
            "Category",
            "Binning",
            "Mean bias",
            "Spread",
            "Coverage",
            "B at zero",
            "Slope at limit",
        ],
        pooled,
    )

    def curved(cat, key):
        return one(
            t["toys"],
            category=cat,
            sign="OS",
            binning=key,
            tails=False,
            test="curved",
            order=3,
        )

    hlt = curved("failHLT", "quantile9")
    ident = curved("failID", "quantile9")
    return f"""
    <h2 id="validation">Tests with known background yields</h2>
    <h3>Can the analytic shapes recover a simulated mixture?</h3>
    <p>Add a continuum to the nominal OS prompt template and fit the mean counts without Poisson fluctuations.
    Scale the complete simulated nonprompt mixture to the W+Z starting OS yield, keeping the component
    fractions within that mixture. A separate injection uses the prompt-subtracted SS data as the shape.
    The following biases are fitted minus injected B. The errors on the biases propagate finite source
    template statistics at fixed integral. The σ column divides the bias by the fit's statistical error.
    Both injections are stress tests. The true OS shape remains unknown.</p>
    {closure}
    <h3>Do the fitted intervals cover the input?</h3>
    <p>Generate 1,000 trials per configuration at the same reference yields. The exponential truth has
    a = −0.8. The curved truth uses (a, b, c) = (−1, −0.5, 0.4). Coverage near 68% is expected in a
    well-behaved one-parameter profile, with approximately 1.5 percentage points of toy precision.
    The limits are numerical safeguards and a frequent boundary indicates poor identification.</p>
    {toys}
    <h3>Do quantiles stabilize the separation?</h3>
    <p>Fit the known log-cubic shape family to the same simulated OS sample rebinned four ways.
    With nine unanchored quantiles, a shape parameter reaches a limit in
    {percent(hlt.boundary_shape)} of trigger and {percent(ident.boundary_shape)} of ID fits.
    In failHLT the yield spread is {fmt(hlt.sd)} events, compared with
    {fmt(curved("failHLT","anchored9").sd)} for nine anchored bins and
    {fmt(curved("failHLT","variable").sd)} for 18 variable bins. Anchoring keeps measurements
    on both sides of the peak. Even the 18-bin fit reaches a shape limit in
    {percent(curved("failIso","variable").boundary_shape)} of isolation trials.</p>
    {fig("stability","Paired OS trials with a log-cubic continuum. The spread is the standard deviation of the fitted yield. The limit fraction counts trials with B above zero and at least one shape coefficient at ±6.")}
    {details("Paired trials across binnings for an injected exponential",scan)}
    """


def os_page(t):
    row = []
    for cat in FAIL:
        nominal = direct(t, cat).direct
        for order, name in enumerate(NAMES, 1):
            args = dict(
                category=cat, sign="OS", binning="variable", order=order, variant="base"
            )
            full, tails = [one(t["fits"], tails=flag, **args) for flag in (False, True)]
            row.append(
                [
                    cat,
                    name,
                    fmt(nominal),
                    profile(full),
                    dev(full),
                    profile(tails),
                    dev(tails),
                ]
            )
    estimates = table(
        [
            "Category",
            "Continuum",
            "Direct SS",
            "Full B [range]",
            "D / dof",
            "Tails B [range]",
            "D / dof",
        ],
        row,
    )
    windows = []
    for cat in FAIL:
        subset = pick(
            t["fits"], category=cat, sign="OS", order=3, binning="variable", tails=True
        )
        for r in subset.sort_values("core_low").itertuples():
            windows.append(
                [
                    cat,
                    f"{r.core_low:g}–{r.core_high:g}",
                    fmt(r.yield_np) + boundary(r),
                    dev(r),
                    fmt(r.withheld),
                    fmt(r.extrapolated),
                    fmt(r.pull, 1),
                ]
            )
    sensitivity = table(
        [
            "Category",
            "Excluded (GeV)",
            "Full B",
            "D / dof",
            "Excluded data",
            "Predicted",
            "Pull",
        ],
        windows,
    )
    return f"""
    <h2 id="os">What happens if we resolve the Z peak or exclude it?</h2>
    <p>The fit uses opposite-sign counts alone, with one free prompt Z normalization per category.
    It does not constrain B to the SS prediction. The full fit uses 18 bins over 60–120 GeV.
    The tails fit uses only eight of them and extrapolates the yield to the full window. The comparison
    includes the nonprompt top contribution in all columns.</p>
    {estimates}
    <p class="muted">Brackets give conditional 2ΔNLL = 1 ranges. An asterisk marks a solution at a
    limit or a failed curvature check. The goodness of fit must be assessed before interpreting any yield.</p>
    {fig("os_yield","Nonprompt event yields over the full window. Filled points use all masses. Open points fit only the two tails. Each row is a separate fit to overlapping data.")}
    {details("Full OS mass fits, nonprompt in the peak and toy goodness of fit", fits_page(t,"OS",False))}
    {details("OS mass tails, nonprompt in the peak and toy goodness of fit", fits_page(t,"OS",True))}
    {details("Prediction of the excluded OS peak", holdout_page(t,"OS"))}
    {details("Log-cubic fits with different excluded mass windows", sensitivity)}
    <p>In failHLT the inferred full-window yield changes from about 58,200 when excluding
    75–105 GeV to 15,700 when excluding only 89–93 GeV. With the widest exclusion there
    is just one degree of freedom left in the fitted tails. The pull uses a linearized
    error on the prediction and counting statistics. The different windows overlap.</p>
    """


def process_page(t):
    fields = [
        ("qcd", "QCD"),
        ("wjets", "W+jets"),
        ("SingleT", "Single top"),
        ("TTSemileptonic", "Semileptonic tt̄"),
        ("TTLeptonic", "Dileptonic tt̄"),
        ("dy_unmatched", "Unmatched Z→μμ"),
        ("dy_identified", "Other nonprompt Z→μμ"),
        ("other_nonprompt", "Other nonprompt"),
        ("all_nonprompt", "Total nonprompt MC"),
    ]
    rows = []
    for key, label in fields:
        vals = [one(t["windows"], category=cat, sign="OS", sample=key) for cat in FAIL]
        rows.append([label] + [unc(r.total, r.error, 1) for r in vals])
    yields = table(["Nonprompt pairs in OS", *FAIL], rows)
    hybrid = []
    for cat in FAIL:
        for name in ["none", "Top", "Zmumu", "Top+Zmumu"]:
            r = one(
                t["hybrid"], category=cat, sign="OS", in_mc=name, order=3, tails=False
            )
            hybrid.append(
                [
                    cat,
                    name,
                    fmt(r.analytic),
                    fmt(r.extra),
                    unc(r.yield_np, r.error),
                    dev(r),
                ]
            )
    compare = table(
        ["Category", "In MC", "Analytic", "Added MC", "Total B", "D / dof"], hybrid
    )
    return details(
        "What is included in the continuum?",
        f"""
    <p>Nonprompt or unmatched pairs over 60–120 GeV, scaled to the observed luminosity.
    The errors are MC statistical only. These rates illustrate composition. They are not
    constraints in the baseline mass fit.</p>{yields}
    <p>Putting nonprompt top and/or nonprompt dimuon DY back into the corresponding
    MC component tests a hybrid description. The following log-cubic fits include
    both the profiled extra MC contribution and the fitted analytic yield in B.</p>{compare}
    """,
    )


def operating_points(t):
    rows = []
    for cat in FAIL:
        for mode in ["pt", "kinematic"] if cat != "failID" else ["pt"]:
            for sign in ["SS", "OS"]:
                r = one(
                    t["differential"],
                    category=cat,
                    source="data",
                    sign=sign,
                    grid=mode,
                    binning="variable",
                    sharing="common",
                    order=3,
                )
                rows.append(
                    [
                        cat,
                        sign,
                        "pT" if mode == "pt" else "pT and recoil",
                        int(r.regions),
                        fmt(r.yield_np) + boundary(r),
                        int(r.zero),
                        dev(r),
                    ]
                )
    fits = table(
        ["Category", "Sign", "Split", "Regions", "Total B", "At zero", "D / dof"], rows
    )
    return details(
        "Direct check of sharing shapes across probe regions",
        f"""
    <p>Use four probe pT ranges with boundaries at 26, 32, 38, 45 and 65 GeV.
    For trigger and isolation also split in three broad recoil quantile ranges.
    Each region gets its own continuum normalization and, in OS, its own prompt Z rate.
    All share log-cubic coefficients, and each region truncates the shape at its conservative
    lower mass bound. Fits with additional shape freedom are in
    <a href="differential.csv">the complete comparison</a>.</p>{fits}""",
    )


def pooling(t):
    tests = t["pooling_toys"]
    checks = []
    for mode, desc in [
        ("all", "One shape"),
        ("category", "Per failure category"),
        ("pt", "Per pT range"),
        ("iso_slope", "Per pT, extra isolation slope"),
        ("independent", "Separate for each sample"),
    ]:
        args = dict(binning="variable", order=3, sharing=mode)
        a = one(t["pooling"], **args, tails=False)
        b = one(t["pooling"], **args, tails=True)
        checks.append([desc, dev(a) + boundary(a), dev(b) + boundary(b)])
    models = table(["SS log-cubic parameters", "Full D / dof", "Tails D / dof"], checks)
    rows = []
    for cat in FAIL:
        r = pick(
            t["pooling_bins"], binning="variable", sharing="pt", order=3, category=cat
        )
        for line in r.itertuples():
            key = f"{cat}_{line.pt_low:g}_{line.pt_high:g}"
            check = one(tests, test=key)
            np.testing.assert_allclose(check.observed, line.difference, atol=0.001)
            rows.append(
                [
                    cat,
                    f"{line.pt_low:g}–{line.pt_high:g}",
                    fmt(line.nfit),
                    fmt(line.observed),
                    unc(line.predicted, line.pred_error, 1),
                    fmt(line.difference, 1),
                    probability(check.pvalue),
                ]
            )
    counts = table(
        [
            "Category",
            "pT (GeV)",
            "Tail events",
            "Peak events",
            "Predicted",
            "Obs. − pred.",
            "Local p",
        ],
        rows,
    )
    tails = one(tests, test="tails")
    core = one(tests, test="withheld")
    return f"""
    <h3>A test for sparse samples</h3>
    <p>Pool over recoil, probe charge and η. Allow the SS continuum shape to change across
    four pT intervals, sharing the shape between the three disjoint failure categories
    only within an interval. Each of the 12 samples has a separate continuum yield.
    Fit all tails simultaneously with shared minor background rate uncertainties.</p>
    {fig("pooling","Predictions for counts excluded from the fit, including prompt MC. Prediction bars propagate the fit covariance and withheld MC statistics. Black bars show Poisson intervals on the observations.")}
    <p>The joint test of all 12 withheld counts gives p = {probability(core.pvalue)}.
    The distribution within the fitted tails is less well described, with
    D = {fmt(tails.observed,1)} for 72 degrees of freedom and p = {probability(tails.pvalue)}.
    All {fmt(tails.n)} simulated fits converge and remain away from parameter limits.
    Sharing within pT helps identify the shape, but the discrepancy in the tails
    requires further study before adopting it.</p>
    {details("Shared and independent shapes in the same 12 samples",models)}
    {details("All 12 SS predictions for 80–100 GeV",counts)}
    <p class="muted">The joint statistic is the quadratic form of observed minus
    predicted counts with the inverse covariance of those differences. The covariance
    includes the observed-count Poisson variance evaluated at the prediction, MC
    statistics in the excluded bins and common fitted parameters. Calibrate the
    statistic with the same metric and refit each simulated sample. Local p-values
    compare absolute differences without a trials correction.</p>
    """


def turn_on(t):
    rows = []
    for cat in FAIL:
        ss = one(
            t["turnon"],
            category=cat,
            sign="SS",
            source="data",
            binning="variable",
            tails=False,
        )
        tails = one(
            t["turnon"],
            category=cat,
            sign="SS",
            source="data",
            binning="variable",
            tails=True,
        )
        os = one(
            t["turnon"],
            category=cat,
            sign="OS",
            source="data",
            binning="variable",
            tails=False,
        )
        rows.append(
            [
                cat,
                fmt(ss.centre, 1),
                fmt(ss.width, 1),
                dev(ss),
                fmt(tails.observed - tails.withheld_difference, 1),
                fmt(tails.observed),
                fmt(os.yield_np) + boundary(os),
                dev(os),
            ]
        )
    shape = table(
        [
            "Category",
            "m₀ (GeV)",
            "w (GeV)",
            "SS D / dof",
            "Predicted",
            "Observed",
            "OS B",
            "OS D / dof",
        ],
        rows,
    )
    return details(
        "A falling exponential with a smooth turn-on",
        f"""
    <p>As a check on the functional form, multiply exp[−λ(m − 90 GeV)] by
    1 / (1 + exp[−(m − m₀)/w]). This limits the shape to a single maximum.
    Use 0 ≤ λ ≤ 0.2 GeV⁻¹, 30 ≤ m₀ ≤ 90 GeV and 1 ≤ w ≤ 30 GeV.
    The shape and D columns use the full window. The prediction uses only
    the SS tails and includes prompt counts in 80–100 GeV.</p>
    {shape}
    <p>The SS turnover is robust to this change in functional form. The OS results
    hit limits and have large deviances with the same prompt MC.</p>""",
    )


def additional_constraints(t):
    hybrid, sharing = [], []
    for cat in FAIL:
        for key in ("none", "Top", "Zmumu", "Top+Zmumu"):
            h = one(
                t["merged_hybrid"],
                category=cat,
                in_mc=key,
                order=1 if cat == "failIso" else 2,
            )
            hybrid.append(
                [
                    cat,
                    key,
                    fmt(h.analytic),
                    fmt(h.extra),
                    unc(h.yield_np, h.error),
                    dev(h),
                ]
            )
        for nfree, label in enumerate(("a, b, c", "b, c", "c", "None")):
            filt = dict(category=cat, order=3, free_terms=nfree)
            d = one(t["merged_sharing"], source="data", **filt)
            s = one(t["merged_sharing"], source="mix", **filt)
            result = (
                (fmt(d.yield_os) + " *") if boundary(d) else unc(d.yield_os, d.error_os)
            )
            sharing.append(
                [cat, label, result, dev(d), fmt(s.yield_os - s.os_reference)]
            )
    extra = table(
        ["Category", "Extra MC", "Analytic B", "MC B", "Total OS B", "D / dof"], hybrid
    )
    common = table(
        ["Category", "Shared coefficients", "OS B", "D / dof", "Injected MC bias"],
        sharing,
    )
    return details(
        "Separate top simulation or shared shapes between signs",
        f"""
    <p>For the 70–105 GeV central bin, transfer nonprompt top or dimuon DY to the
    corresponding MC template. Each added contribution follows its parent rate
    and brings its own MC statistics. Add the fitted MC contribution to the
    analytic continuum once when quoting the total.</p>{extra}
    <p>Separately, fit the 11 OS bins together with all 18 SS bins and keep the two
    yields free. Use a cubic in the exponent and share selected coefficients between
    signs. No OS/SS factor enters. The last column repeats this exercise on the
    mean simulated nonprompt mixtures scaled to the reference totals. It is a
    stress test with finite source statistics.</p>{common}
    <p>For trigger, sharing every coefficient reduces the conditional error to 968
    events, but the simulated mixture shows an upward bias of 2,024 events.
    Allowing separate slopes reduces that bias for this particular mixture. The
    remaining shapes still disagree with the simulated spectra. The smaller
    fit error relies on a strong assumption about the relationship between signs.</p>
    """,
    )


def flexibility_page(t):
    fits, components = [], []
    for cat in ("failHLT", "failID"):
        for degree in (3, 4, 5, 6):
            d = one(t["flexibility"], category=cat, source="data", order=degree)
            group = (
                t["enriched_toys"]
                if degree == 3
                else pick(t["flexibility_toys"], order=degree)
            )
            a, b, c = [
                one(group, category=cat, source=k) for k in ("fitted", "mix", "ss_data")
            ]
            if degree == 3:
                start = one(
                    t["enriched_fits"],
                    category=cat,
                    selection="enriched",
                    variant="variable",
                    pt_low=26.0,
                    pt_high=65.0,
                    order=3,
                )
                np.testing.assert_allclose(d.yield_np, start.yield_np, atol=0.01)
            fits.append(
                [
                    cat,
                    degree,
                    profile(d),
                    dev(d),
                    percent(a.coverage),
                    fmt(b.bias),
                    percent(b.coverage),
                    fmt(c.bias),
                    percent(c.coverage),
                ]
            )
        for name, label in [
            ("none", "None"),
            ("QCD", "QCD"),
            ("W", "W+jets"),
            ("Top", "Top"),
            ("Zmumu", "Dimuon DY"),
        ]:
            a, b = [
                one(t["enriched_mixture"], category=cat, omit=name, order=k)
                for k in [3, 6]
            ]
            components.append(
                [
                    cat,
                    label,
                    percent(a.fraction_removed),
                    unc(a.bias, a.template_error),
                    unc(b.bias, b.template_error),
                    percent(a.qcd_variance_fraction),
                ]
            )
    degrees = table(
        [
            "Category",
            "Degree",
            "OS B [range]",
            "D / dof",
            "Cubic coverage",
            "MC bias",
            "MC coverage",
            "SS bias",
            "SS coverage",
        ],
        fits,
    )
    composition = table(
        [
            "Category",
            "Omit",
            "Removed share",
            "Cubic bias",
            "Degree 6 bias",
            "QCD share of variance",
        ],
        components,
    )
    return f"""
    <h3>Can a more flexible continuum reduce the bias?</h3>
    <p>Repeat the 18-bin fits using polynomials through degree six in the exponent.
    Use Legendre polynomials of x to reduce parameter correlations, omitting the
    redundant constant. Degree three reproduces the original curve. For each
    alternative use the same 1,000 simulated observations and fluctuated auxiliaries.
    “Cubic coverage” uses the fitted cubic as truth. “MC” and “SS” use the
    simulated mixture and prompt-subtracted SS shape in the enriched sample.</p>
    {degrees}
    <p>For trigger failures, increasing the degree from three to six shifts the
    observed yield by −376 events. With the simulated mixture, coverage rises from
    35% to 64%, while the spread grows from 366 to 495 events. For ID, coverage
    in that test stays below 35% across all four degrees. The same ID data fit
    changes by just 18 events from degree three to six. Stability on data alone
    can give a false impression of precision.</p>
    <h3>How reliable is the simulated shape in this test?</h3>
    <p>Remove one component from the simulated mixture at a time, renormalize to
    the same injected yield, and fit the resulting mean counts. The error on
    each bias propagates the finite statistics of the input shape. For the
    cubic, QCD contributes 99% of this variance in trigger and 98% in ID.
    Removing QCD reduces the ID bias from −154 ± 137 to −14 ± 26 events.
    This sensitivity includes both the QCD shape and its statistical fluctuations.
    It does not justify removing QCD from the background prediction.</p>
    {details("Changing the composition at fixed injected yield",composition)}
    <p><b>Next validation.</b> Use an independent, more precise multijet control
    to evaluate shape bias in both signs. Keep the enriched fits as conditional
    cross-checks until the low-mass prompt shape, the residual transfer and
    continuum bias have been tested independently.</p>
    """


def enriched_page(t):
    counts, rest, stresses, binning, validation, regions = [], [], [], [], [], []
    for cat in FAIL:
        a = one(t["enriched"], category=cat, selection="enriched")
        b = one(t["enriched"], category=cat, selection="rest")
        rate = direct(t, cat)
        np.testing.assert_allclose(a.direct + b.direct, rate.direct, atol=0.01)
        data = pick(t["enriched_fits"], category=cat, selection="enriched", order=3)
        pooled = pick(data, pt_low=26.0, pt_high=65.0)
        get = lambda key: one(pooled, variant=key)
        s = get("variable")
        gof = one(t["enriched_toys"], category=cat, source="fitted")
        np.testing.assert_allclose(s.dev, gof.observed_dev, atol=1.0e-5)
        counts.append(
            [
                cat,
                fmt(a.os_data),
                fmt(a.ss_data),
                percent(a.ss_data / (a.ss_data + b.ss_data)),
                unc(a.direct, a.stat),
                profile(s),
                fmt(s.zscale, 3),
                dev(s),
                probability(gof.pvalue),
            ]
        )
        rest.append(
            [
                cat,
                unc(b.direct, b.stat),
                fmt(s.yield_np + b.direct),
                fmt(rate.direct),
                unc(a.mc_ratio, a.mc_ratio_err, 2),
                unc(b.mc_ratio, b.mc_ratio_err, 2),
                fmt(s.yield_np + b.os_top + b.mc_ratio * b.residual),
            ]
        )
        change = lambda key: fmt(get(key).yield_np - s.yield_np)
        stresses.append(
            [
                cat,
                change("outer_up"),
                change("outer_down"),
                change("tail_up"),
                change("tail_down"),
                change("pass_shape"),
                fmt(get("tails").withheld),
                fmt(get("tails").extrapolated),
            ]
        )
        reg = pick(data, variant="variable")
        reg = reg[reg.pt_high - reg.pt_low < 39].sort_values("pt_low")
        regions.append(
            [
                cat,
                *[fmt(q.yield_np) + boundary(q) for q in reg.itertuples()],
                fmt(reg.yield_np.sum()),
                fmt(s.yield_np),
            ]
        )
        for src, title in (
            ("fitted", "Fitted model"),
            ("mix", "Simulated mixture"),
            ("ss_data", "SS shape"),
        ):
            r = one(t["enriched_toys"], category=cat, source=src)
            delta = "—"
            if src != "fitted":
                mean = one(t["enriched_injections"], category=cat, source=src)
                np.testing.assert_allclose(r.target, a.direct, atol=0.01)
                delta = unc(mean.bias, mean.template_err)
            validation.append(
                [
                    cat,
                    title,
                    fmt(r.target),
                    delta,
                    fmt(r.bias),
                    fmt(r.sd),
                    percent(r.coverage),
                    percent(r["shape"]),
                ]
            )
    for key, name in BINS.items():
        if key in ("three", "uniform10"):
            continue
        row = [name]
        for cat in FAIL:
            r = one(
                t["enriched_fits"],
                category=cat,
                selection="enriched",
                order=3,
                pt_low=26.0,
                pt_high=65.0,
                variant=key,
            )
            row += [fmt(r.min_data), fmt(r.yield_np) + boundary(r)]
        binning.append(row)
    yields = table(
        [
            "Category",
            "OS data",
            "SS data",
            "SS share",
            "Direct SS",
            "OS B [range]",
            "Z scale",
            "D / dof",
            "Toy p",
        ],
        counts,
    )
    sensitivity = table(
        [
            "Category",
            "Outer +1%",
            "Outer −1%",
            "Tails +1%",
            "Tails −1%",
            "Pass shape",
            "Peak data",
            "Peak from tails",
        ],
        stresses,
    )
    scan = table(
        ["Binning", "Iso min.", "Iso B", "HLT min.", "HLT B", "ID min.", "ID B"],
        binning,
    )
    split = table(
        ["Category", "26–32", "32–38", "38–45", "45–65", "Sum", "Pooled"], regions
    )
    alternatives = table(
        [
            "Category",
            "SS in rest",
            "Combined",
            "SS all",
            "MC R selected",
            "MC R rest",
            "Combined, MC R in rest",
        ],
        rest,
    )
    stress = table(
        [
            "Category",
            "Truth",
            "Input B",
            "Mean spectrum bias",
            "Toy bias",
            "Spread",
            "Coverage",
            "Shape at limit",
        ],
        validation,
    )
    return f"""
    <h2 id="enriched">A smaller sample with more separation</h2>
    <p>Require probe relative isolation ≥ 0.30 and no associated photon on the probe
    (<code>Muon_fsrPhotonIdx &lt; 0</code>). A large isolation value means more activity near
    the muon. This disjoint subset retains about four fifths of the same-sign trigger
    and ID events. It contains only 5.7% and 3.6% of their respective OS counts.
    The choice followed inspection of the data. It needs confirmation on an independent sample.</p>
    <p>Use the 18 variable-width bins, including the resolved peak, with a cubic in the
    exponent. No SS information enters the OS fit. The SS column uses the same inclusive
    transfer factor as before, now applied within this subset. The Z scale is the
    fitted prompt Z normalization relative to its nominal simulation.</p>
    {yields}
    <div class="gallery">
    {fig("rabbit/enriched/postfit_exp3_mll_OS_failHLT_BaseMapping","Enriched OS trigger failures. The log-cubic continuum describes both tails.")}
    {fig("rabbit/enriched/postfit_exp3_mll_OS_failID_BaseMapping","Enriched OS ID failures. Nonprompt pairs account for about 63% of the fitted total.")}
    </div>
    <p>In the trigger subset, the exponential has D = 383.4 for 15 degrees of freedom.
    The log-quadratic gives 91.0/14 and the log-cubic gives 18.6/13. For ID the values
    are 96.1/15, 27.3/14 and 8.7/13. The free Z rates settle at roughly three quarters
    of their nominal values in both selections. Their interpretation requires checking
    the efficiency corrections for these unusual probes.</p>
    <h3>How much does the binning matter here?</h3>
    <p>The minimum data count in an 18-bin trigger spectrum is 619. Replacing these
    bins with 0.5 GeV bins changes B by only 12 events. Nine unrestricted quantiles
    give at least 5,964 events per bin, yet shift B down by 2,116 and put the cubic
    coefficient at a limit. Eighteen anchored quantiles shift B by 30.</p>
    {details("Minimum count and fitted yield for each binning",scan)}
    {details("Separate pT fits with the 18 variable-width bins",split+'''
    <p>Mass fits use a separate shape and prompt normalization in each interval.
    The sum is for comparison only. The lowest trigger interval has D = 28.0/13.
    Asterisks mark a fit at a boundary.</p>''')}
    <p>The first five columns below give yield shifts. “Outer” varies the Z rate only
    outside 70–105 GeV, for direct comparison to the wide-bin analysis. “Tails”
    varies it outside 80–100 GeV. The pass shape transfers the same mass correction
    as in the inclusive check. The final columns compare the actual 80–100 GeV count
    with an extrapolation from fitting only the two tails. The ID extrapolation
    has a poorly constrained Z normalization. Keep the peak in the fit.</p>
    {sensitivity}
    <h3>What is left for the same-sign method?</h3>
    <p>Fit the selected OS events and add the direct SS estimate for the remaining
    events. This could reduce reliance on the transfer factor. Using the inclusive
    factor in the remainder is an untested assumption. The two MC ratios are computed
    on the simulated nonprompt component after the same top separation as the reference.
    Their errors are MC statistical only. The last column changes the transfer in the
    remainder to its MC value as a sensitivity check.</p>
    {alternatives}
    <p>The ID transfer differs substantially in simulation between the selected events
    and the rest. That difference alone changes the combined estimate by about 480 events.
    These totals are diagnostics. The mass spectrum in the remainder is poorly described
    by the resolved model, with D = 948.3/13 in trigger and 40.0/13 in ID.</p>
    <h3>Does the fitted precision survive a change in shape?</h3>
    <p>With the fitted model as truth the profile ranges have near-nominal coverage.
    A fixed simulated mixture leads to mean underestimates of 491 trigger and 155 ID
    events, with coverage of 35% and 27%. The finite simulation contributes appreciable
    uncertainty to these biases. The SS shape gives a smaller effect. The following
    checks use 1,000 trials per row. Each alternative is normalized to the direct SS
    prediction in the selected sample. The uncertainty in the mean spectrum bias
    propagates the statistical uncertainty in its shape at a fixed integral.</p>
    {details("Bias and coverage in the selected sample",stress)}
    {flexibility_page(t)}
    """


def ratio_page(t):
    whole, regional, calibration = [], [], []
    for cat in FAIL:
        for level in (["pooled"] if cat == "failIso" else ["pooled", "pt"]):
            rows = pick(t["transfer_fit"], category=cat, level=level)
            r = one(rows, source="data")
            stress = [one(rows, source=k) for k in ("up", "down", "wide")]
            interval = f"{r.ratio:.2f} [{r.lo:.2f}, {r.hi:.2f}]" + boundary(r)
            whole.append(
                [
                    cat,
                    "Pooled" if level == "pooled" else "Four pT",
                    fmt(r.reference, 2),
                    interval,
                    dev(r),
                    *[fmt(s.ratio, 2) + boundary(s) for s in stress],
                ]
            )
        if cat == "failIso":
            continue
        pts = pick(
            t["transfer_regions"], category=cat, level="pt", source="data"
        ).sort_values("pt_low")
        regional.append(
            [
                cat,
                *[unc(p.ratio, p.error, 2) for p in pts.itertuples()],
                fmt(r.delta_common, 2),
            ]
        )
        for k, label in [
            ("fitted", "Fitted model"),
            ("mix", "Simulated mixture"),
            ("ss_data", "SS shape"),
        ]:
            a = one(t["transfer_toys"], category=cat, source=k)
            np.testing.assert_allclose(a.observed, r.delta_common, atol=1.0e-5)
            calibration.append(
                [
                    cat,
                    label,
                    fmt(a.target, 2),
                    fmt(a.bias, 2),
                    fmt(a.sd, 2),
                    percent(a.coverage),
                    fmt(a["median"], 2),
                    probability(a["tail"]),
                ]
            )
    fit = table(
        [
            "Category",
            "OS model",
            "W+Z R",
            "Fitted R [range]",
            "D / dof",
            "Tails +1%",
            "Tails −1%",
            "70–110 GeV",
        ],
        whole,
    )
    split = table(
        [
            "Category",
            "26–32 GeV",
            "32–38 GeV",
            "38–45 GeV",
            "45–65 GeV",
            "ΔD for common R",
        ],
        regional,
    )
    checks = table(
        [
            "Category",
            "Injected shape",
            "True R",
            "Bias",
            "Spread",
            "Coverage",
            "Median ΔD",
            "Tail fraction",
        ],
        calibration,
    )
    return f"""
    <h2 id="ratio">Can mass constrain the OS/SS transfer factor?</h2>
    <p>This check combines the OS mass bins with a single SS count per probe pT range.
    Give each range a free residual SS yield S and an analytic OS yield R × S. Fit R
    without a prior. The two signs need no common mass shape. For isolation and trigger
    failures, put nonprompt top in the top simulation in both signs, with a common 6%
    normalization uncertainty. In ID failures it remains in the transferred component.
    This change in composition makes the trigger result different from a direct rescaling
    of the first table.</p>
    {fit}
    <p>Brackets give the conditional 2ΔNLL = 1 profile range. The last three columns
    show alternative fitted ratios after changing only the prompt Z tails or after
    extending the central mass interval. The four-pT model has four sets of shape
    coefficients and one common R. It still uses a single Z normalization in each
    pT interval. All five nominal intervals contain the starting W+Z factor.</p>
    <h3>Does one factor describe all four ranges?</h3>
    <p>Now give each pT range its own R. Errors use the local covariance.
    ΔD measures the increase in deviance when requiring one common ratio,
    a reduction by three free parameters.</p>
    {split}
    <p>The ID result is more sensitive to the probe pT than the trigger result.
    Changing the central interval to 70–110 GeV lowers the ID discrepancy from
    ΔD = 10.37 to 4.51. Both measurements use the same events.</p>
    <h3>How much structure can a constant ratio produce?</h3>
    <p>Inject a common ratio in 1,000 trials per row. Fluctuate both data samples,
    MC statistics and the auxiliary rate measurements. The fitted model uses the
    best common R. In the two stress tests, rescale the simulated mixture or the
    prompt-subtracted SS shape in each pT bin to give the W+Z ratio. The background
    shapes then differ from the quadratic in the exponent used in the fit.
    Each tail fraction counts trials with ΔD at least as large as in data, with
    the same finite-sample correction as the other toy tests.</p>
    {checks}
    {fig("common_transfer","A constant transfer factor is injected in each ensemble. Vertical lines mark the observed difference in deviance. Curves give the fraction at or above each threshold, with points showing the comparison to data.")}
    <p>In ID failures, ΔD as large as observed occurs in 2.3% of trials generated
    from the fitted model, 14.7% of trials with the SS shape and 29.8% of trials
    with the simulated mixture. The underlying R is constant in all three cases.
    The apparent pT dependence can therefore arise from a mass-shape error.
    Trigger failures give little evidence of variation under any of the three
    hypotheses. The aggregate comparison concerns all four pT intervals together.</p>
    """


def wide_page(t):
    rows, systematics, quality, mc, pt, check = [], [], [], [], [], []
    for cat in FAIL:
        s = direct(t, cat)
        r = wide(t, cat)
        ref = one(t["merged_toys"], category=cat, source="fitted")
        np.testing.assert_allclose(ref.observed_dev, r.dev, rtol=1.0e-6, atol=1.0e-6)
        rows.append(
            [
                cat,
                NAMES[r.order - 1],
                fmt(r.min_data),
                profile(r),
                dev(r),
                probability(ref.pvalue),
                percent(ref.coverage),
                percent(ref["shape"]),
            ]
        )
        check.append(
            [
                cat,
                fmt(s.flat_start),
                fmt(s.card_transfer),
                unc(s.direct, s.stat),
                f"{fmt(s.ratio_down)} / +{fmt(s.ratio_up)}",
            ]
        )
        shifts = pick(
            t["merged_changes"], category=cat, left=70, right=105, order=r.order
        )
        variation = lambda key: fmt(one(shifts, variation=key).change)
        systematics.append(
            [
                cat,
                variation("tail_down"),
                variation("tail_up"),
                variation("scaleDown"),
                variation("scaleUp"),
                variation("resolutionDown"),
                variation("resolutionUp"),
                variation("pass_shape"),
            ]
        )
        for key, name in [
            ("exp3", "Log-cubic"),
            ("mix", "MC mixture"),
            ("ss_data", "SS data shape"),
        ]:
            tr = one(t["merged_toys"], category=cat, source=key)
            bias = "—"
            if key != "exp3":
                a = one(
                    t["merged_closure"],
                    category=cat,
                    source=key,
                    left=70,
                    right=105,
                    order=r.order,
                )
                bias = unc(a.bias, a.template_err)
            mc.append(
                [
                    cat,
                    name,
                    fmt(tr.target),
                    bias,
                    fmt(tr.bias),
                    fmt(tr.sd),
                    percent(tr.coverage),
                ]
            )
        if cat == "failIso":
            continue
        p = one(
            t["merged_differential"],
            category=cat,
            sign="OS",
            source="data",
            grid="pt",
            order=2,
            sharing="pt",
        )
        toy = one(t["pt_toys"], category=cat, source="fitted")
        np.testing.assert_allclose(toy.observed_dev, p.dev, rtol=1.0e-6, atol=1.0e-6)
        for order in (2, 3):
            for lo, hi in [(75, 105), (70, 105), (70, 110)]:
                v = one(
                    t["pt_variations"],
                    category=cat,
                    order=order,
                    variation="base",
                    width=2.5,
                    left=lo,
                    right=hi,
                )
                if (order, lo, hi) == (2, 70, 105):
                    np.testing.assert_allclose(v.yield_np, p.yield_np, rtol=1.0e-6)
                pt.append(
                    [
                        cat,
                        NAMES[order - 1],
                        f"{lo}–{hi}",
                        unc(v.yield_np, v.error) + boundary(v),
                        dev(v),
                    ]
                )
        inj = [one(t["pt_toys"], category=cat, source=k) for k in ("mix", "ss_data")]
        quality.append(
            [
                cat,
                unc(s.direct, s.stat),
                unc(p.yield_np, p.error),
                dev(p),
                probability(toy.pvalue),
                fmt(inj[0].bias),
                fmt(inj[1].bias),
            ]
        )
    mass = table(
        [
            "Category",
            "Continuum",
            "Min. data/bin",
            "OS B [range]",
            "D / dof",
            "Toy p",
            "Coverage",
            "Shape at limit",
        ],
        rows,
    )
    checks = table(
        ["Category", "W+Z start", "Card SS counts", "Direct SS ± stat.", "R down / up"],
        check,
    )
    changes = table(
        [
            "Category",
            "Tails −1%",
            "Tails +1%",
            "Scale −",
            "Scale +",
            "Resolution −",
            "Resolution +",
            "Pass shape",
        ],
        systematics,
    )
    mixtures = table(
        [
            "Category",
            "Truth",
            "B input",
            "Mean spectrum bias",
            "Toy bias",
            "Spread",
            "Coverage",
        ],
        mc,
    )
    pt_tests = table(
        [
            "Category",
            "Direct SS ± stat.",
            "OS B ± fit",
            "D / dof",
            "Toy p",
            "MC bias",
            "SS-shape bias",
        ],
        quality,
    )
    pt_edges = table(
        ["Category", "Continuum", "Central (GeV)", "OS B ± fit", "D / dof"], pt
    )
    return f"""
    <h2 id="wide">An independent OS check with one central mass bin</h2>
    <p>Retain one count from 70 to 105 GeV and measure the shape in 2.5 GeV intervals
    on both sides. This preserves the overall normalization while discarding the
    distribution within the peak and its low-mass shoulder. The likelihood has 11
    independent counts per sample. It uses no same-sign data or transfer factor.
    These choices were explored on the data and need independent validation.</p>
    <p><code>60, 62.5, 65, 67.5, 70, 105, 107.5, 110, 112.5, 115, 117.5, 120 GeV</code></p>
    <h3>One fit per category</h3>
    <p>Use a simple exponential in failIso, where curvature is poorly determined.
    In failHLT and failID add a quadratic term in the exponent. A separate prompt Z
    rate floats in each category. The brackets give conditional profile ranges at
    2ΔNLL = 1. The last three columns use 1,000 repeated experiments per row
    generated from the fitted model. Coverage tests the profile at the generating yield.</p>
    {mass}
    <p>All three projected spectra can be fitted. Inside the wide bin, the data can still
    disagree with the prompt simulation. The fit only requires the integrated count to agree.
    Changing the tail resolution from 2.5 to 0.5 GeV moves the trigger and ID results by
    89 and 43 events. The placement of the wide bin matters much more.</p>
    {fig("merged_windows","OS yields over 60–120 GeV relative to the direct SS transfer. The central interval is one bin in each fit. Open markers indicate an asymptotic p-value below 0.05 or a parameter limit. Bars show conditional profile ranges for overlapping fits.")}
    <p>Moving the lower boundary from 70 to 75 GeV exposes the trigger-fail discrepancy.
    For a 75–105 GeV bin the trigger log-quadratic fit has D = 55.8 for 9 degrees of freedom.
    A 1% change of the prompt Z yield in the outer bins alone changes the inferred
    trigger background by roughly 3,000 events.</p>
    {details("Prompt shape stresses for the 70–105 GeV bin",changes+'''
    <p>Entries are changes in the inferred yield. Vary only the Z tails by ±1% relative
    to the centre, or change the reconstructed mass by ±0.1% or its residual relative to
    matched generator muons by ±10% after event selection. The pass shape uses a normalized
    data/MC correction from the pass sample. These are sensitivity checks, with no
    probability assigned to the variations.</p>''')}
    {details("Injected backgrounds and coverage for the 70–105 GeV bin",mixtures+'''
    <p>Keep each source shape fixed while fluctuating counts, MC auxiliaries and minor
    normalization constraints. Each row uses 1,000 trials. The mean spectrum bias
    comes from fitting the injected means. Its uncertainty is the effect of finite
    source statistics at fixed integral. The toy bias also includes nonlinearity.
    Coverage is the fraction of repeated profiles with 2ΔNLL ≤ 1 at the injected yield.</p>''')}
    <p>For example, when the injected background follows the simulated mixture,
    the trigger fit underestimates B by about 1,540 events on average. Coverage
    drops to 54%. The nominal fit interval alone does not account for this uncertainty.</p>
    {additional_constraints(t)}
    <h3>Four separate probe pT ranges</h3>
    <p>Repeat the OS measurement with a separate log-quadratic continuum and Z rate in
    each pT interval. Small prompt rate uncertainties remain common. For failIso,
    even an exponential with a shared slope puts one of four yields at zero.
    Keep that sample pooled.</p>
    {pt_tests}
    <p>Errors on the summed mass estimates use the full fitted covariance. The final two
    columns are mean biases in tests with simulated nonprompt events or a continuum
    shaped like the prompt-subtracted SS data in each pT range. The comparisons use
    1,000 trials per model and category.</p>
    {fig("by_pt","The OS mass fits choose the yield and shape independently in each pT range. SS bars include counting and MC statistical errors. The shaded band changes the non-top transfer by ×1.25 or ÷1.25, correlated across pT within each category. In failID top also transfers.")}
    <p>The ID total hides a difference in shape. The mass fit gives about 1,597 events
    at 26–32 GeV versus 2,280 from same sign. At 38–45 GeV the numbers are about
    1,812 and 896. For trigger, the total changes by about 3,140 when the upper
    edge moves to 110 GeV. Further splitting by recoil gives D = 187.4 for
    82 degrees of freedom for trigger, with one yield at zero.</p>
    {details("Four-pT fit stability versus central interval and curvature",pt_edges)}
    <h3>Which SS reference is being compared?</h3>
    {checks}
    <p>The W+Z start is the prefit total in the December tensor. Its analytic Fake term
    starts at constant density in the probe axes. The next column transfers aggregate SS data
    after subtracting the other processes present in that tensor. Here the direct SS column
    also subtracts all prompt pairs used in the mass fits, including same-sign prompt DY.
    Each comparison uses R × (SS data − prompt − T<sub>SS</sub>) + T<sub>OS</sub>,
    where T is nonprompt top in failIso and failHLT and zero for failID. The final column
    shows the effect of varying R alone with the factor in the tensor. It excludes
    top theory, efficiency and shape uncertainties. No post-fit W+Z inputs enter these results.</p>
    """


def findings(t):
    rows, comparison = [], []
    for cat in FAIL:
        s = one(t["windows"], category=cat, sign="SS", sample="data")
        o = one(t["windows"], category=cat, sign="OS", sample="data")
        rate = direct(t, cat)
        r = wide(t, cat)
        pt = "—"
        if cat != "failIso":
            x = one(
                t["merged_differential"],
                category=cat,
                sign="OS",
                source="data",
                grid="pt",
                sharing="pt",
                order=2,
            )
            pt = unc(x.yield_np, x.error)
        comparison.append(
            [
                cat,
                fmt(o.total),
                fmt(s.total),
                unc(rate.direct, rate.stat),
                profile(r),
                pt,
            ]
        )

        def hold(k):
            return one(
                t["fits"],
                category=cat,
                sign="SS",
                variant="base",
                binning="variable",
                tails=True,
                order=k,
            )

        rows.append(
            [cat, fmt(s.middle), fmt(hold(1).extrapolated), fmt(hold(3).extrapolated)]
        )
    summary = table(
        ["Category", "SS peak data", "Exp prediction", "Log-cubic prediction"], rows
    )
    result = table(
        [
            "Category",
            "OS data",
            "SS data",
            "Direct SS ± stat.",
            "OS mass [range]",
            "OS by pT ± fit",
        ],
        comparison,
    )
    return f"""
    <section id="result" class="call">
    <p><b>Keep the same-sign estimate as the working baseline.</b> For an independent
    opposite-sign check, fit the two mass tails and keep 70–105 GeV as one count.
    This gives plausible totals for trigger and ID failures. The results still depend on
    the prompt tails and continuum model. Isolation has too little statistical power
    for a separate shape measurement in each probe bin.</p></section>
    <p>Fit the dimuon mass with prompt MC plus a positive analytic continuum.
    B is the nonprompt event count over 60–120 GeV. The last three columns compare
    estimates of B in opposite-sign (OS) events. The OS mass fits use no same-sign
    (SS) count or transfer factor.</p>
    {result}
    <p class="muted">The direct transfer uses the measured SS counts and fixed OS/SS ratios.
    Its errors omit uncertainty in those ratios. OS brackets give one-parameter profile ranges
    and the last column sums four pT ranges with correlated fit errors. All errors are
    conditional. The two OS columns use the same events.</p>
    <h3>What the same-sign events tell us about the shape</h3>
    <p>Fit 60–80 and 100–120 GeV, then predict the observed SS count at 80–100 GeV.</p>
    {summary}
    <ul>
    <li><b>Trigger.</b> A single exponential misses the withheld SS peak by about 893 events.
    With a cubic in the exponent the discrepancy falls to 48 events. In OS the trigger-fail
    data have a deficit of 6,563 ± 454 events relative to the normalized prompt prediction
    at 75–84 GeV. A positive continuum cannot fill a deficit.</li>
    <li><b>ID.</b> The SS exponential also underpredicts the peak. With the log-cubic curve
    the prediction improves, with a remaining deficit of about 117 events. In OS the
    inferred yield depends strongly on whether the peak is included.</li>
    <li><b>Isolation.</b> There are only 225 SS events. In OS the tails-only exponential
    gives a profile range from zero to 385 nonprompt events. The flexible fits have broad
    ranges or hit coefficient limits.</li>
    </ul>
    <p><b>Practical choice.</b> Start with fixed variable-width bins that preserve the mass tails,
    integrate the analytic density in GeV, and pool enough events to validate the shape.
    Equal-population quantiles can make most bins look well populated while removing sensitivity to B.</p>
    <p><b>Promising subset.</b> Requiring large probe relative isolation and no associated
    photon retains about 80% of SS trigger and ID failures. Here the resolved OS mass fit
    is less sensitive to the prompt tails. The fitted Z rates and the continuum bias tests
    still require validation. The next section shows this split and the transfer needed
    for the remaining events.</p>
    """


def conclusion():
    return """
    <h2 id="combined">Implications for the simultaneous measurement</h2>
    <ol>
    <li>Use the pooled SS tails as an interpolation check and keep the uncertainty on the OS/SS
    transfer separate. SS fits cannot determine that factor by themselves.</li>
    <li>Test the high-isolation subset without a probe photon on independent data.
    Validate the continuum against alternate nonprompt compositions. If this subset
    is modeled with mass, constrain the transfer separately for its complement.</li>
    <li>Constrain the prompt shape using independent controls for photon-associated trigger
    failures, the momentum scale and the resolution. Retain the correlation between changes
    in trigger efficiency and migration between the pass and fail categories.</li>
    <li>Require acceptable held-out counts and small injection biases in each proposed
    grouping before using mass to determine B. A common continuum shape across all pT and
    recoil regions fails even where the inclusive SS spectrum looks reasonable.</li>
    <li>In a simultaneous likelihood replace each affected count by disjoint mass bins,
    or condition the mass likelihood on the counts already used. Adding this study as an
    independent constraint to a fit of the same events would count data twice.</li>
    </ol>
    <h3>One way to add the mass information</h3>
    <p>For each original probe cell j let Nⱼ be the observed count and μⱼ the sum of
    predicted mass-bin counts μⱼᵢ. The exact Poisson factorization at fixed nuisance values is</p>
    <div class="eq">∏ᵢ Pois(nⱼᵢ | μⱼᵢ) = Pois(Nⱼ | μⱼ) ×
    Multinomial({nⱼᵢ} | Nⱼ, {μⱼᵢ / μⱼ})</div>
    <p>If the existing fit retains the first factor, add just the second, with the same
    efficiencies, background yields and nuisance parameters. A cell with no observed events
    then adds no conditional shape information. The conditional probabilities depend on
    the probe kinematics. Pooling all masses across cells and also keeping their original
    counts generally requires a more detailed joint model. The simplest implementation
    retains the native axes and shares a small set of shape parameters.</p>
    """


def main(base):
    t = {name: pd.read_csv(base / f"{name}.csv") for name in TABLES}
    pages = [
        TOP,
        findings(t),
        enriched_page(t),
        wide_page(t),
        ratio_page(t),
        sign_comparison(t),
        turn_on(t),
        os_page(t),
        process_page(t),
        prompt_control(t),
        tag_page(t),
        binning(t),
        operating_points(t),
        pooling(t),
        validation(t),
        conclusion(),
        method(t, base),
        download_page(base, t),
        "</main><footer>CMS work in progress · WRemnants · December 2026</footer></body></html>",
    ]
    (base / "report.html").write_text("\n".join(pages))
    print("Rendered", base / "report.html")


def tag_page(t):
    rows = []
    for mode, name in [
        ("photon", "Photon"),
        ("iso", "Isolation"),
        ("both", "Both"),
        ("fine", "Both, with a tighter isolation split"),
    ]:
        r = one(
            t["tag_projection"], category="failHLT", grouping=mode, selection="total"
        )
        s = one(
            t["tag_fits"],
            category="failHLT",
            grouping=mode,
            sign="OS",
            source="data",
            sharing="common",
            order=3,
            binning="variable",
        )
        rows.append(
            [
                name,
                int(s.selections),
                unc(r.residual, r.error),
                fmt(s.yield_np) + boundary(s),
                dev(s),
            ]
        )
    splits = table(
        [
            "Free Z normalization by",
            "Samples",
            "75–84 GeV residual",
            "Total B",
            "D / dof",
        ],
        rows,
    )
    cuts = []
    for r in pick(
        t["tags"], grouping="fine", category="failHLT", sign="OS", order=3
    ).itertuples():
        level, photon = r.selection.split("_")
        label = {"isolated": "< 0.15", "moderate": "0.15–0.30", "high": "≥ 0.30"}[level]
        cuts.append(
            [
                label,
                "Yes" if photon == "photon" else "No",
                fmt(r.data),
                fmt(r.all_prompt),
                unc(r.all_np_mc, r.all_np_mc_stat),
                fmt(r.yield_np) + boundary(r),
                dev(r),
            ]
        )
    class_fits = table(
        [
            "Relative isolation",
            "Photon",
            "Data",
            "Prompt MC",
            "Nonprompt MC",
            "Fitted B",
            "D / dof",
        ],
        cuts,
    )
    rows = []
    for shift, name in [("nominal", "Nominal"), ("pass_shape", "Pass shape")]:
        for split, free in [("none", "Fixed"), ("probe_noniso", "Free")]:
            subset = pick(t["partition"], shift=shift, split=split)
            start = one(subset, fit="pooled")
            end = one(subset, fit="split")
            rows.append(
                [
                    name,
                    free,
                    fmt(start.yield_np),
                    fmt(start.pooled_dev, 1),
                    f"{int(start.impossible)}/{int(start.bins)}",
                    fmt(start.dev, 1),
                    fmt(end.yield_np) + boundary(end),
                    fmt(end.dev, 1),
                ]
            )
    breakdown = table(
        [
            "Z template",
            "Subset rate",
            "Mass B",
            "Mass D",
            "Outside range",
            "Split D",
            "Refit B",
            "Refit D",
        ],
        rows,
    )
    return f"""
    <h3>Checking the split directly in data</h3>
    <p>Reprocess all samples using the actual photon and isolation flags. Each split below
    partitions OS failHLT into disjoint samples. A log-cubic fit shares shape coefficients
    and gives each sample its own Z rate and continuum yield. In the separate residual test
    the nominal total B is apportioned by the simulated nonprompt fractions.</p>
    {splits}
    <p>A separate Z rate by isolation removes the negative 75–84 GeV residual
    in the sum. This hides compensating differences among the classes.
    In the finest split the isolated probes without a photon have a residual
    of −1,852 ± 340 events, while probes at isolation ≥ 0.30 without a photon
    have +4,697 ± 118. A shared continuum shape fails to describe all six
    samples at once.</p>
    <p>The finest split uses the original 0.15 isolation cut and an additional boundary
    at 0.30. In this table each subset has independent shape parameters. The MC columns
    show the nominal expectation before fitting.</p>
    {class_fits}
    <p>The sum of the split histograms agrees with the original inputs in data counts and
    both simulated weight moments for every mass, probe pT, recoil and sign bin.</p>
    <h3>Can the inclusive fit reproduce the two observed classes?</h3>
    <p>Group all trigger failures with a nonisolated probe and an associated probe
    photon into one sample, and all remaining failures into the other. For each of
    the 18 mass bins, let the fraction of the fitted continuum in the first class
    vary anywhere from zero to one. No simulated fraction enters this check.
    Even with this freedom, matching the observed proportions can require a
    negative nonprompt prediction in one of the two classes.</p>
    <p>The first fit uses mass alone. The next columns count bins where the
    required fraction leaves the physical range and evaluate the deviance of
    the split counts at those same global parameters. The last two columns
    refit the global parameters, always profiling the allowed split and MC
    errors. The additional fractions can reach their physical limits, so these
    deviances are diagnostic and have no nominal χ² calibration.</p>
    {breakdown}
    <p>With the pass shape and a floating Z subset, the mass-only fit gives
    D = 12.7 and B = 35,934. In the four bins between 89 and 93 GeV, matching
    the split would require assigning more than the entire continuum to the
    nonisolated photon probes. At 91–92 GeV it would require 1,021 events
    when only 594 are available. The deviance rises to 108.3 at the pooled
    parameters, then falls to 42.1 when refitting both observed classes.
    The inclusive fit alone cannot validate this correction.</p>
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    main(args.base)
