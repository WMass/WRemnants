"""Time the seven large log-normal residual products in the iter2mll_failID fit.

Run on a free 32 GB V100 with CUDA_VISIBLE_DEVICES set to one GPU and
TF_FORCE_GPU_ALLOW_GROWTH=true. Pass the path to Combination.hdf5.
Uses real slopes, synthetic signed weights, and the second of two equal
shards by default. Excludes plan construction, the tiny Fake block, the
Jacobian product, and all other parts of the fit. No Rabbit changes needed.
"""

import argparse
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import tensorflow as tf

N, P, S = 46888, 8, 4629


def plan(slopes, norm, groups, packed):
    """Precompute indices once, outside the optimizer loop."""
    blocks = []
    for block in range(groups):
        lo = block * N // groups
        hi = (block + 1) * N // groups
        for proc in range(P):
            if proc == 1:  # Fake already uses the small active-column path
                continue
            nonzero = slopes[lo:hi, proc, :] != 0
            rows = np.flatnonzero(norm[lo:hi, proc] != 0)
            cols = np.flatnonzero(nonzero.any(0))
            if not len(cols) or not len(rows):
                continue
            start, end = 0, S
            indices = None
            if packed:
                indices = tf.constant(cols, tf.int32)
                if len(rows) == hi - lo:
                    rows = None
            else:
                # DirectHessianBuilder's full-sample symmetric path in #246.
                if len(rows) > (hi - lo) // 2:
                    rows = None
                if cols[-1] + 1 - cols[0] <= 0.85 * S:
                    start, end = int(cols[0]), int(cols[-1]) + 1
            if rows is not None:
                rows = tf.constant(rows, tf.int32)
            inverse = np.full(S, len(cols), np.int32)
            inverse[cols] = np.arange(len(cols))
            blocks.append(
                (proc, lo, hi, start, end, rows, indices, tf.constant(inverse))
            )
    return blocks


def contract(slopes, weights, blocks):
    total = tf.zeros([S, S], tf.float64)
    for proc, lo, hi, start, end, rows, cols, inverse in blocks:
        design = slopes[lo:hi, proc, start:end]
        weight = weights[lo:hi, proc : proc + 1]
        if rows is not None:
            design = tf.gather(design, rows)
            weight = tf.gather(weight, rows)
        if cols is not None:
            design = tf.gather(design, cols, axis=1)
        part = tf.matmul(design, design * weight, transpose_a=True)
        if cols is None:
            if end - start < S:
                part = tf.pad(part, [[start, S - end]] * 2)
        else:
            # Absent columns map to a single zero row and column.
            padded = tf.pad(part, [[0, 1]] * 2)
            part = tf.gather(tf.gather(padded, inverse), inverse, axis=1)
            del padded
        total = total + part
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename")
    parser.add_argument("--shard", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    tf.config.experimental.enable_op_determinism()
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("This benchmark requires a GPU")
    lo = args.shard * N
    hi = lo + N
    with h5py.File(args.filename) as f:
        dataset = f["hlogk"]
        if (
            tuple(dataset.attrs["original_shape"]) != (2 * N, P, S)
            or f["hprocs"][1] != b"Fake"
        ):
            raise ValueError("Expected the iter2mll_failID Combination.hdf5 tensor")
        norm = f["hnorm"][:].reshape(-1, P)[lo:hi]
        slopes = dataset[lo * P * S : hi * P * S].reshape(N, P, S)
    with tf.device("/GPU:0"):
        design = tf.constant(slopes)
        weights = tf.constant(
            norm * np.random.default_rng(42).standard_normal(norm.shape)
        )
        reference = None
        for groups in (0, 1, 2, 4, 8, 0):
            blocks = plan(slopes, norm, max(1, groups), packed=groups > 0)
            value = contract(design, weights, blocks)
            if reference is None:
                reference = value
            error = float(tf.norm(value - reference) / tf.norm(reference))
            times = []
            for _ in range(4):
                start = time.perf_counter()
                value = contract(design, weights, blocks)
                value[0, 0].numpy()  # synchronize
                times.append(time.perf_counter() - start)
            print(groups or "baseline", error, np.median(times), times, flush=True)


if __name__ == "__main__":
    main()
