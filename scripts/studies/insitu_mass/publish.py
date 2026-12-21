"""Publish only named study figures, their provenance, tables and the report."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

BASE = Path("/ceph/submit/data/user/d/david_w/WMassAnalysis/261221_insitu_mass")
WEB = Path("/home/submit/david_w/public_html/CMS/WMass/261221_insitu_mass")
TABLES = {
    "fits": "All mass fits and sideband windows",
    "windows": "Three mass slices by process",
    "transfer": "W+Z prefit initialization and transfer factors",
    "by_pt": "Direct SS transfers by pT and inclusive",
    "transfer_fit": "Free OS/SS ratio from OS mass and SS counts",
    "transfer_regions": "Independent OS/SS ratios by probe pT",
    "transfer_toys": "Calibration of the common-ratio test",
    "ss_transfer": "SS mass fits propagated to OS",
    "merged": "OS fits with a wide central bin",
    "merged_changes": "Prompt shape checks for the wide-bin model",
    "merged_hybrid": "Wide-bin fits with extra top and DY templates",
    "merged_sharing": "Wide-bin OS and resolved SS fits with shared shapes",
    "merged_closure": "Mean injections with a wide central bin",
    "merged_toys": "Wide-bin goodness of fit, bias and coverage",
    "merged_differential": "Wide-bin fits in pT and recoil",
    "merged_regions": "Individual wide-bin fit regions",
    "pt_variations": "Stability of the four-pT mass fits",
    "pt_toys": "Validation of the four-pT mass fits",
    "occupancy": "Occupancies and expected precision",
    "support": "Kinematic exclusions",
    "kinematics": "Counts by pT and recoil",
    "projection": "Residual after normalizing prompt Z",
    "closure": "Mean injection tests",
    "toys": "Bias, coverage and goodness of fit",
    "hybrid": "Extra top and DY templates",
    "sharing": "Joint OS and SS shapes",
    "differential": "Fits in pT and recoil bins",
    "regions": "Details by probe region",
    "pooling": "SS shapes shared between failure categories",
    "pooling_bins": "Withheld SS predictions by probe pT",
    "pooling_toys": "Calibration of the joint SS prediction",
    "response_windows": "Photon and isolation counts",
    "response_fits": "Prompt response variations",
    "tags": "Mass fits by photon and isolation",
    "tag_fits": "Simultaneous fits of the probe samples",
    "tag_projection": "Residuals by photon and isolation",
    "enriched": "SS subtraction and MC ratios in two exclusive samples",
    "enriched_fits": "OS mass fits for high relative isolation without a probe photon",
    "enriched_injections": "Bias on the mean spectra in the enriched sample",
    "enriched_toys": "Goodness of fit, bias and coverage in the enriched sample",
    "enriched_mixture": "Composition and statistical uncertainty of simulated injections",
    "flexibility": "Higher-degree fits to data and injected means",
    "flexibility_toys": "Paired tests with higher-degree continua",
    "partition": "Consistency of the fitted Z split with the measured classes",
    "partition_bins": "Nonnegative allocation check by mass bin",
    "checks": "Input and reference comparison",
    "vp_check": "Low-mass DY correction check",
    "turnon": "Falling exponential with a smooth turn-on",
}


def copy_log(log, destination):
    """Keep wums metadata. Represent unrelated working tree edits by a digest."""
    marker = "\n" + "-" * 80 + "\n"
    parts = log.read_text().split(marker)
    for i, value in enumerate(parts):
        if value.startswith("git_diff:"):
            sha = hashlib.sha256(value.encode()).hexdigest()
            parts[i] = (
                f"git_diff:\nThe complete working tree diff is in {log}.\n"
                f"SHA256 of this section including its heading: {sha}\n"
            )
        elif '"git_diff":' in value:
            # Rabbit also embeds fit and tensor metadata. These sections
            # have literal newlines in quoted strings and are not JSON.
            before, _, body = value.partition('"git_diff":')
            diff, after_mark, after = body.partition('\n     "seeds":')
            sha = hashlib.sha256(diff.encode()).hexdigest()
            suffix = "," + after_mark + after if after_mark else "\n}\n"
            parts[i] = before + f'"git_diff": "See {log} (SHA256 {sha})"' + suffix
    cleaned = marker.join(parts)
    if "diff --git" in cleaned:
        raise ValueError(f"Unexpected diff format in {log}")
    (destination / log.name).write_text(cleaned)


def copy_plot(pdf, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        shutil.copyfile(pdf.with_suffix(ext), destination / pdf.with_suffix(ext).name)
    copy_log(pdf.with_suffix(".log"), destination)


def publish(base, web):
    web.mkdir(exist_ok=True, parents=True)
    for pdf in sorted((base / "diagnostics").glob("*.pdf")):
        copy_plot(pdf, web)
    for path in ("rabbit", "rabbit/merged", "rabbit/enriched"):
        for pdf in sorted(
            (base / path / "plots").glob("postfit_exp*_mll_*_BaseMapping.pdf")
        ):
            copy_plot(pdf, web / path)
        for table in sorted((base / path).glob("check_exp*.csv")):
            shutil.copyfile(table, web / path / table.name)
    for table in TABLES:
        shutil.copyfile(base / (table + ".csv"), web / (table + ".csv"))
    edges = json.loads((base / "edges.json").read_text())
    edges.update(json.loads((base / "enriched_edges.json").read_text()))
    (web / "edges.json").write_text(json.dumps(edges, indent=2))
    shutil.copyfile(base / "report.html", web / "report.html")
    shutil.copyfile(base / "summary/summary.pdf", web / "summary.pdf")
    (web / "00_README.txt").write_text(
        "Open report.html for the in-situ Z dimuon nonprompt study.\n"
        "The rabbit subdirectory holds the standard post-fit stacks.\n"
        "Reproduction instructions are in WRemnants/scripts/studies/insitu_mass/README.md.\n"
    )
    (web / "sha256.json").write_text(
        json.dumps(
            {
                str(f.relative_to(web)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(web.rglob("*"))
                if f.is_file()
                and (
                    f.suffix in (".csv", ".pdf", ".png", ".html", ".log")
                    or f.name == "edges.json"
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--web", type=Path, default=WEB)
    args = parser.parse_args()
    publish(args.base, args.web)
