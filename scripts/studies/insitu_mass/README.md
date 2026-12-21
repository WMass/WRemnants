# Nonprompt background from the dimuon mass in the in-situ Z fail samples

For the simultaneous W+Z fit use [the production commands](#one-z-production-for-both-fits).
The separate diagnostic study uses `--insituMassStudy` in `mz_dilepton.py`.

The [study report](https://submit.mit.edu/~david_w/CMS/WMass/261221_insitu_mass/report.html)
contains numerical results, figures and checks. Inputs and intermediate files live under
`/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass`.

## One Z production for both fits

The [stage script](production.sh) shows the full commands. Run from the
WRemnants root on an allocated CPU worker in the v72 WMass container with
the SubMIT mounts. The script writes under
`/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_inSitu_WZ`.
Set `INSITU_OUT` consistently across stages to change this directory. A new
`hist` invocation in the same directory replaces the previous Z file.

```bash
source setup.sh
run=scripts/studies/insitu_mass/production.sh
bash "$run" hist
bash "$run" setup-ss
bash "$run" setup-mass
```

These commands use the iteration-2 central efficiencies, the existing
261214 W histograms (`INSITU_W`) and a NanoAOD directory (`INSITU_NANO`)
that uses the study's frozen 2–10 GeV DY file list. The example reuses W templates. Set `INSITU_BASE`, `INSITU_ZEFF`,
`INSITU_WEFF`, `INSITU_UTQ` and `INSITU_SF` to override the project root,
efficiency inputs, recoil CDF input and central scale factors. The Z histmaker runs one dataset at a time, storing the raw
weights for Datagroups to normalize and group. All mass bins multiply the
size of the efficiency tensors. Check peak RAM before increasing the
thread count or the number of bins.

`--insituMassBins` enables the combined output and implies
`--insituPromptOnlyFails`. Its default is 2.5 GeV bins from 60 to 70
and 105 to 120 GeV plus a single 70–105 GeV bin. To supply a common
variable or quantile grid, pass the physical edges in GeV, including the
endpoints of the selected window. For example, use
`bash "$run" hist 60 65 70 105 110 115 120` in a fresh output directory.
The default models need at least three bins. Counts and MC variations in
the output are bin integrals. Do not divide them by the mass width.

| OS histogram | SS histogram | Fail axes with the reference recoil CDF |
|---|---|---|
| `nominal` | — | Standard Z signal axes without added mass bins |
| `failIso` | `ss_failIso` | eta, pt, recoUT_quantile, mll |
| `failHLT` | `ss_failHLT` | eta, pt, recoUT_quantile, charge, mll |
| `failID` | `ss_failID` | eta, pt, charge, mll |

The SS setup passes the same Z file to `--insituSSFile`. It integrates
mass before the SS control-region rebinning and retains the separate
nonprompt top contribution in failIso and failHLT. The OS/SS transfer
factors are 1.98, 2.43 and 1.44 with a common choice of 1.25 for the
independent log-normal uncertainty factors.

The `--insituMassFit` setup keeps the OS mass bins, including the central
count, and uses prompt-pair MC. The continuum includes nonprompt top and
has no SS constraint. The `Fake` seed has zero MC variance and starts at
1% of the observed yield in each category. Its fitted rates use the same
probe polynomials as the SS setup. Each category has its own mass shape
shared across probe cells. The default is an exponential for isolation
and an exponential of a quadratic for trigger and ID. The optional last
argument to each `InsituMassModel` selects degree 1, 2 or 3.

The histmaker stores `<category>_massVolume` with the data. It includes
the mass width and excludes whole bins forbidden by the recoil kinematics.
Partially accessible bins retain their full width. Rabbit multiplies this
template by the bin-averaged density, so the width enters exactly once.
Choose new mass edges at production. Both setups use `--realData` and the
default Rabbit clipping of negative grouped MC bins. Check the impact of
clipping, sparse MC and partial acceptance before interpreting the fit.

On an allocated GPU worker, check available memory and use the same
environment with GPU support. Each command below runs a separate fit
without requesting unblinding. The mass tensor is larger than the SS
tensor. Its production memory requirements and fit stability still need
validation.

```bash
source setup.sh
bash scripts/studies/insitu_mass/production.sh fit-ss
bash scripts/studies/insitu_mass/production.sh fit-mass
```

## Validation and related studies

Run the synthetic checks in the analysis environment from the repository root.

```bash
PYTHONPATH=scripts/studies/insitu_mass:$PYTHONPATH python3 -m unittest \
    scripts.tests.test_insitu_mass_production scripts.tests.test_insitu_mass_rabbit \
    scripts.tests.test_insitu_axes test_massfit test_rabbit_model
```

The shared SS and OS probe model is `wremnants.postprocessing.insitu_axes.InsituProbeModel`.
It uses Rabbit's external model interface. The in-situ coefficient bound
requires the recorded Rabbit submodule revision or a compatible checkout.

The earlier `scripts/studies/*failhlt*`, `*failiso*`, occupancy and
unweighted-QCD studies explore alternative transfer models and coarsening.
The `plot_insitu_*` and `eval_insitu_full_fit.py` scripts reproduce specific
historical fits, with their original input paths, channel choices and
blinding settings. Use the stage script above for a new blinded comparison.
The optional direct-Hessian benchmark in `scripts/rabbit/studies` requires
the additional Rabbit implementation indicated in its header.

## Main finding

Keep the existing same-sign (SS) method as the baseline. For an independent
opposite-sign (OS) cross-check, the most useful variation retains just **one
count between 70 and 105 GeV**, with 2.5 GeV bins on both sides. An extended
Poisson fit determines the Z and continuum yields without an OS/SS prior.
The example uses an exponential for isolation and a quadratic in the
exponent for trigger and ID. All bins include their physical mass integral.

| OS nonprompt yield in 60–120 GeV | Direct SS transfer | One OS mass fit | Sum of four OS pT ranges |
|---|---:|---:|---:|
| failIso | 386 ± 30 | 275 [37, 522] | One yield at zero |
| failHLT | 23,626 ± 299 | 21,055 [18,985, 23,311] | 23,897 ± 2,109 |
| failID | 5,439 ± 89 | 5,766 [5,133, 6,473] | 5,688 ± 723 |

SS errors are statistical at fixed transfer factors. OS intervals use
2ΔNLL = 1 and the four-bin errors use the fitted covariance. The choice of
central bin was explored on data. A 1% change in the integrated prompt Z
tails shifts the pooled trigger estimate by roughly 3,000 events. For a
simulated nonprompt mixture its profile covers the input in only 54% of
trials. Resolving the peak exposes a large low-mass discrepancy in the
trigger selection. The mass results are exploratory, with no uncertainty
assigned for those effects.

The direct comparison uses the measured SS counts, the prompt definition
of this study and the tensor's OS/SS factors. The prefit tensor totals
including separately modeled nonprompt top are 392, 23,727 and 5,511.
The analytic Fake process starts at constant density across probe axes.
The pT comparison therefore uses the measured SS distribution in each
interval. No W or in-situ fit result is used to set the OS mass yield.

An exploratory control sample requires relative isolation ≥ 0.30 and no
associated photon on the probe. This retains 83% of SS trigger failures and
79% of SS ID failures. In these subsets the 18-bin OS log-cubic fits give
21,632 [21,289, 21,976] and 3,879 [3,790, 3,969]. The corresponding direct SS
transfers are 19,356 and 4,362. This split reduces sensitivity to the
prompt tails, but both fitted Z rates are close to 0.75 of nominal.
Validation must address the continuum shape and the applicability of the
OS/SS ratio in the complement. These events overlap the inclusive fits.

With the simulated mixture and a cubic in the exponent, the profile covers
the input in 35% of trigger and 27% of ID trials in this subset. A degree-six
curve raises these to 64% and 35%. The finite QCD sample dominates the
statistical uncertainty on these bias checks. The same-sign shape gives
different results. The apparent pT dependence of the inclusive ID transfer
also changes substantially with the injected shape.

## Reproduce the 2016 postVFP study

Start from the WRemnants repository root on a SubMIT compute node. Use Slurm for independent jobs.
The scripts use the v72 W mass image, the working WRemnants submodules and `setup.sh`.
For a fresh run use a separate Ceph directory, e.g.

```bash
export MASS_BASE=/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass_repeat
study=scripts/studies/insitu_mass
mkdir -p "$MASS_BASE/logs" "$MASS_BASE/hist"
bash "$study/run.sh" test
bash "$study/run.sh" reference
sbatch --chdir="$PWD" --output="$MASS_BASE/logs/input_%A_%a.log" "$study/produce.sbatch"
bash "$study/run.sh" response 8 > "$MASS_BASE/logs/response_produce.log" 2>&1
```

The sample order is Z, other DY, electroweak, top, W, QCD, data.
The script can also run one group on a compute host with
`bash "$study/produce.sh" data 8`. The optional `smoke` group processes one file per
selected sample and is only for a booking test. The fine grid has 120 bins in
60–120 GeV, both signs and three exclusive MC origin labels. Probe pT uses
the same flowless 26–65 GeV axis in every category, including failID.
The independent response control keeps the upper edge at exactly 65 GeV,
as required by this variable axis with overflow disabled. It reads data
and the main Zmumu sample, and records the reconstructed photon flag
on each leg and the probe isolation in the selected opposite-sign pairs.

Use the exact December 12 input list for the growing 2–10 GeV dimuon production.
`produce.sh otherdy` constructs the private `dy_snapshot` link tree automatically.
This avoids 16 zero-length files added in the shared input area after the
reference was made. Nothing in the shared NanoAOD directories is modified.
The integer data totals, axes, luminosity and file lists must agree with the
December references. Inspect `checks.csv` for any differences in MC sums and
sum of squared weights after collapsing the mass axis.

After the seven inputs and the response control are complete, run the following
on a compute host. The second array produces the additional isolation and
photon projections under `tags/` using the same selection, input file lists
and weight convention.

```bash
bash "$study/run.sh" prepare
bash "$study/run.sh" support
bash "$study/run.sh" by_pt
bash "$study/run.sh" vp_check
bash "$study/run.sh" response_fits
sbatch --chdir="$PWD" --output="$MASS_BASE/logs/toys_%A_%a.log" "$study/toys.sbatch" --base "$MASS_BASE"
sbatch --chdir="$PWD" --array=0-9%4 --output="$MASS_BASE/logs/pool_%A_%a.log" "$study/toys.sbatch" pooling --base "$MASS_BASE"
sbatch --chdir="$PWD" --array=0-11%4 --output="$MASS_BASE/logs/merged_%A_%a.log" "$study/toys.sbatch" merged --base "$MASS_BASE"
sbatch --chdir="$PWD" --array=0-11%4 --output="$MASS_BASE/logs/pt_%A_%a.log" "$study/toys.sbatch" pt_validation --base "$MASS_BASE"
sbatch --chdir="$PWD" --array=0-11%6 --output="$MASS_BASE/logs/ratio_%A_%a.log" "$study/toys.sbatch" transfer_toys --base "$MASS_BASE"
sbatch --chdir="$PWD" --output="$MASS_BASE/logs/tags_%A_%a.log" "$study/produce.sbatch" tags
for stage in scan occupancy closure components differential projection turnon pooling merged pt_validation transfer_fit; do
    bash "$study/run.sh" "$stage" > "$MASS_BASE/logs/$stage.log" 2>&1 || break
done
bash "$study/run.sh" differential --merged
```

Wait for the five toy arrays before running their summaries.
The default is 1,000 trials per configuration. The paired injection ensembles use the same
Poisson draws across binnings. The goodness-of-fit ensembles generate data and
auxiliaries at the fitted model and refit each sample. After the seven
tag projections finish, validate and fit them, then cross-check with Rabbit.

```bash
bash "$study/run.sh" toys
bash "$study/run.sh" pooling --summary
bash "$study/run.sh" merged --summary
bash "$study/run.sh" pt_validation --summary
bash "$study/run.sh" transfer_toys
bash "$study/run.sh" prepare --tagged
bash "$study/run.sh" tags
bash "$study/run.sh" partition
bash "$study/run.sh" enriched
bash "$study/run.sh" components --enriched
sbatch --chdir="$PWD" --array=0-8%3 --output="$MASS_BASE/logs/enriched_toys_%A_%a.log" "$study/toys.sbatch" enriched --base "$MASS_BASE"
bash "$study/run.sh" flexibility
sbatch --chdir="$PWD" --array=0-17%4 --output="$MASS_BASE/logs/degree_%A_%a.log" "$study/toys.sbatch" flexibility --base "$MASS_BASE"
for order in 1 2 3; do
    bash "$study/run.sh" rabbit_study all --order "$order" || break
done
for order in 1 2; do
    bash "$study/run.sh" rabbit_study all --order "$order" --merged || break
done
bash "$study/run.sh" rabbit_study all --order 3 --enriched
# After the enriched and degree arrays have finished
bash "$study/run.sh" enriched --summary
bash "$study/run.sh" flexibility --summary
```

The commands call `rabbit/bin/rabbit_fit.py` and `rabbit/bin/rabbit_plot_hists.py`.
Rabbit checks the exponential, log-quadratic and log-cubic hypotheses.
The higher-degree sensitivity tests use the standalone solver.
Each check compares interior solutions for the nonprompt yield, its Hessian error, the fitted mass
spectrum, the total likelihood and the estimated distance to minimum to the
independent analytic-profile implementation. The Rabbit shape parameters
are unbounded, so hard-boundary solutions remain in the standalone scan only.
The public plotting command
produces standard WRemnants `sv` prompt/nonprompt stacks and error bands.
Run the diagnostic plots and report after checking the fit outputs.

```bash
export PYTHONPATH="$PWD:$PWD/wums:${PYTHONPATH:-}"
export MPLBACKEND=Agg
py="$HOME/.claude/skills/cms-plots/.venv/bin/python"
"$py" "$study/plot_diagnostics.py" --base "$MASS_BASE"
"$py" "$study/report.py" --base "$MASS_BASE"
tex="$PWD/$study/summary.tex"
mkdir -p "$MASS_BASE/summary"
(cd "$MASS_BASE" && pdflatex -halt-on-error -output-directory=summary "$tex")
python3 "$study/publish.py" --base "$MASS_BASE" --web "$HOME/public_html/CMS/WMass/261221_insitu_mass_repeat"
```

The two-page PDF is a dated summary of the December 21 results.
Update its numbers before using it with changed inputs. The HTML report reads
the numerical tables directly and includes interpretation for this selection.

The publisher copies only analysis outputs. Each figure has PDF, PNG and a wums
log. The full working-tree diff remains with each original log on Ceph.
The web copy identifies that section by checksum to keep unrelated local edits
out of the report. The inherited SubMIT browser handles directory indexes.

## Statistical model

* In each sign and fail selection, fit independent Poisson counts. True prompt
  pairs require both legs to have generator flavour 1 or 15. The baseline
  continuum includes a nonprompt or unmatched leg in any sample. QCD samples
  with two prompt legs are kept as a variation because of overlap. Prompt Z
  floats in OS, with small prompt components constrained as in `massfit.py`.
  The nominal shapes include the iteration-2 efficiency weights.
* The continuum shape is proportional to `exp(a*x + b*x² + c*x³)` with
  `x=(m-90 GeV)/(30 GeV)`. Setting b and c to zero gives the exponential.
  Integrate over each physical interval once, then normalize over the full
  60–120 GeV domain. The standalone code bounds the yield at zero, the free
  shape coefficients at ±6 and the OS log Z scale at ±3. Inspect boundary
  flags and likelihood intervals, especially for weakly constrained shapes.
* In Rabbit, set the starting Fake template to
  `B_seed * diff(edges) / (edges[-1] - edges[0])` with zero MC variance.
  `IntegratedMassModel` multiplies that by the ratio of the bin-average
  density to the window-average density and a free exponential rate factor.
  Only physical edges work. A unit-spaced quantile coordinate would lose
  the bin volumes. Give distinct physical binnings their own channels.
* For weighted MC, retain signed bin sums and the sum of squared weights.
  Profile independent Gaussian bin uncertainties and propagate the process
  normalizations. Fixed binning options include 0.5, 2, 5, 10 and 20 GeV.
  `variable` and `coarse` are hand-specified 18- and 9-bin partitions.
  `quantile9` follows the OS prompt MC CDF or a fixed exponential for SS.
  `anchored9` divides each of 60–80, 80–100 and 100–120 GeV into three
  quantiles. These quantile edges are set without using observed OS counts.
  The wide central interval and isolation selection were explored on data.
* The nominal same-sign transfer tensor is used for a comparison, design
  weights and injected rates. It is absent from the OS mass-only likelihood.
  The comparison adds nonprompt Top back once for failIso and failHLT.
  `components.py` also tests moving nonprompt Top and DY into separate MC
  contributions, and sharing higher-order shape terms between signs with
  free relative normalization.
* `by_pt.py` reads the Z control channels and constructs unsmoothed SS
  transfers by probe pT. `transfer_fit.py` gives each SS count its own
  nonprompt yield S and fits the OS mass spectrum with continuum yield R S.
  It tests one shared R against four independent R values, with no transfer
  prior or SS mass model. It treats nonprompt top separately in trigger and
  isolation following the reference tensor. `transfer_toys.py` calibrates
  the deviance difference under three hypotheses with a common true R.
  The summary rechecks any inconsistent nested minima on the same random draw
  and stores the accepted results in `toys/ratio_checked.npz`.
* `pooling.py` tests one SS shape per pT region
  shared between disjoint fail categories. It holds out 80–100 GeV from
  every sample and calibrates the joint predictive discrepancy with toys.
* `merged.py` retains the count but discards the shape within one central
  interval. It varies that interval, tail granularity and the prompt spectrum.
  `differential.py --merged` and `pt_validation.py` repeat this exercise
  with regional yields, shifts and conditional injection ensembles.
  The `reference` column in the regional scan is the W+Z starting template
  for OS data and the injected yield for MC. Use `by_pt.csv` for the actual
  unsmoothed SS comparison.
* `projection.py` tests the nonnegativity of the residual after normalizing
  Z to the remaining full-window count at the reference yield. It projects
  out local Z normalizations and retains the correlation between counts
  inside each mass interval and the full-window total.
* `vp_check.py` reruns only the 0.2–2 GeV DY sample with
  `--noDyVacuumPolarization`, matching the convention before 6f306d9f. This
  explains the small change in `checks.csv` relative to December 12. It
  compares both moments in every dimuon DY cell and refits both signs
  without changing any central results.
* `response.py` checks the main Z spectrum with mass loss relative to the
  matched generator-level muons, after-selection mass scale and resolution
  stresses, and variants of the iteration-2 weights. `tags.py` independently
  checks all MC sums and squared weights by pT, recoil, mass and sign. The
  extra categories split the probe by reconstructed photon association and
  relative isolation with thresholds 0.15 and 0.30. They overlap the
  original spectrum when pooled and are only used in separate fits.
  `partition.py` tests the trigger-fail mass description against the two
  observed photon and isolation classes. The nonprompt fraction assigned
  to each class can vary independently in every mass bin.
* `enriched.py` separates probes with relative isolation ≥ 0.30 and no
  associated photon. It checks both charge signs, the direct SS estimates
  and simulated transfer factors for that subset and the remainder. In the
  selected OS sample it performs the nominal fit with the 18 variable bins,
  changes the mass resolution and prompt tails and repeats the injections.
  `components.py --enriched` removes individual sources and restores the
  integral to study how composition affects the mean injection biases.
  `flexibility.py` tests extra continuum terms in the enriched trigger and ID
  channels. It uses Legendre polynomials of x inside the exponent for
  numerical stability, with the same physical integrals. Identical simulated
  observations and auxiliary fluctuations are reused at each degree.
* In bins of reconstructed recoil the mass has a kinematic lower bound.
  `support.py` computes it using the actual binned CDF and verifies it against
  both signs. `differential.py` repeats fits in four pT bins and additionally
  three recoil intervals for failIso and failHLT. The regional threshold
  is necessary for kinematic support. It cannot describe the whole turn-on.
  `occupancy.py` makes an idealized information comparison with a common
  nonprompt rate and slope, one OS Z rate per cell and the nominal
  nonprompt fractions held fixed. Signed cells are projected to positive
  fractions only in this design calculation.
* Do not add these yields as independent constraints to a W+Z likelihood
  containing the same events. A simultaneous implementation should replace
  the affected bins with their mass-resolved counterparts, use a correctly
  conditioned likelihood or split the events into disjoint samples.
