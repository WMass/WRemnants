"""Check the dataset and histogram contents of a low-PU smoke-test output."""

import argparse

import h5py
import numpy as np

from wremnants.utilities.io_tools.base_io import load_results_h5py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("simulation")
    parser.add_argument("histograms", nargs="+")
    args = parser.parse_args()

    with h5py.File(args.output, "r") as h5file:
        results = load_results_h5py(h5file)
        for dataset in ("Muon_2026_LowPU", args.simulation):
            if dataset not in results:
                raise RuntimeError(f"{args.output} is missing dataset {dataset}")
            histograms = results[dataset]["output"]
            for name in args.histograms:
                if name not in histograms:
                    raise RuntimeError(f"{dataset} is missing histogram {name}")
                values = histograms[name].get().values(flow=True)
                if not np.isfinite(values).all() or not values.any():
                    raise RuntimeError(f"{dataset}/{name} is empty or nonfinite")


if __name__ == "__main__":
    main()
