"""Compare results from two matched iter2mll_failID rabbit_fit runs.

Use the same tensor and fit settings, with --hessianPacking off for the
reference. Report only differences for the mass parameter. Supply the log
files using --logs in the same order as the HDF5 results.
"""

import argparse
import re
from pathlib import Path

import hdf5plugin  # noqa: F401
import numpy as np

from rabbit import io_tools


def timings(path):
    text = Path(path).read_text()
    steps = re.findall(r"Iteration (\d+): loss (\S+)  \[dt=([\d.]+)s", text)
    changed = [
        float(cur[2]) for prev, cur in zip(steps, steps[1:]) if prev[1] != cur[1]
    ]
    print(path, "iterations", len(steps), "median changed step [s]", np.median(changed))
    print(
        "Failed Cholesky trials",
        text.count("Cholesky decomposition was not successful"),
    )
    for line in text.splitlines():
        if "seconds " in line or "fitter.minimize():" in line:
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2)
    parser.add_argument("--logs", nargs=2)
    args = parser.parse_args()
    for path in args.logs or []:
        timings(path)
    ref, new = map(io_tools.get_fitresult, args.files)
    for key in ("nllvalreduced", "edmval"):
        print(key, ref[key], new[key], "difference", new[key] - ref[key])
    labels = io_tools.get_syst_labels(ref)
    np.testing.assert_array_equal(labels, io_tools.get_syst_labels(new))
    index = list(labels).index("massShiftW100MeV")
    pars = [r["parms"].get() for r in (ref, new)]
    x0, x1 = (h.values() for h in pars)
    s0, s1 = (np.sqrt(h.variances()) for h in pars)
    print("Parameters", len(labels))
    print("Mass difference [MeV]", (x1[index] - x0[index]) * 100)
    print("Mass errors [MeV]", s0[index] * 100, s1[index] * 100)
    mask = s0 > 0
    pull = np.abs(x1[mask] - x0[mask]) / s0[mask]
    print("Largest shift [sigma]", pull.max(), labels[mask][pull.argmax()])
    print(
        "Largest relative uncertainty change", np.max(np.abs(s1[mask] / s0[mask] - 1))
    )
    c0, c1 = (r["cov"].get().values() for r in (ref, new))
    print(
        "Relative covariance difference", np.linalg.norm(c1 - c0) / np.linalg.norm(c0)
    )


if __name__ == "__main__":
    main()
