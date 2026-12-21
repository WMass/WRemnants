"""Compare exact direct Hessians at common points of the iter2mll_failID fit.

Pass a fitresults file from the two-GPU SmoothExtendedABCDIsoMT fit. Set
PYTHONPATH to include wums and a Rabbit checkout with the direct Hessian
builder (e.g. WMass/rabbit PR #244). Also measure the Schur-complement
solve with one RHS on the fitted Hessian. The timings omit setup and warmup.
"""

import argparse
import gc
import time

import numpy as np
import tensorflow as tf

from rabbit import fitter, inputdata, io_tools
from rabbit.direct_hessian import ShardedDirectHessianBuilder
from rabbit.param_models.helpers import load_models
from rabbit.regularization.insitu import InSituEfficiencyBound


def timed(fn, repeats=3):
    fn()[0].numpy()
    times = []
    for i in range(repeats):
        if i:
            del result
        start = time.perf_counter()
        result = fn()
        result[0].numpy()
        times.append(time.perf_counter() - start)
    return result, np.median(times)


def compare_solve(h, info):
    """Factorize and solve the permuted ABCD + systematic system."""
    outer = info["n_outer"]
    regions = info["n_free_reg"]
    nc = info["nc"]
    d = regions * nc
    n = outer * d
    size = int(h.shape[0])
    perm = np.arange(n).reshape(regions, outer, nc).transpose(1, 0, 2).ravel()
    # A has independent d x d blocks indexed by the outer ABCD slice.
    index = np.stack(np.meshgrid(np.arange(d), np.arange(d), indexing="ij"), -1)
    grid = perm.reshape(outer, d)[:, index]
    a = tf.gather_nd(h, grid)
    assert float(tf.norm(a)) > 0
    mask = np.argsort(perm) // d
    off = tf.where(mask[:, None] != mask[None, :], h[:n, :n], 0.0)
    assert float(tf.norm(off)) == 0
    b = tf.reshape(tf.gather(h[:n, n:], perm), (outer, d, size - n))
    c = h[n:, n:]
    rhs = tf.constant(np.random.default_rng(27).normal(size=(size, 1)))
    first = tf.reshape(tf.gather(rhs, perm), (outer, d, 1))
    second = rhs[n:]

    def schur():
        l = tf.linalg.cholesky(a)
        u = tf.reshape(tf.linalg.triangular_solve(l, b), (n, size - n))
        y = tf.reshape(tf.linalg.triangular_solve(l, first), (n, 1))
        reduced = c - tf.matmul(u, u, transpose_a=True)
        r = second - tf.matmul(u, y, transpose_a=True)
        x = tf.linalg.cholesky_solve(tf.linalg.cholesky(reduced), r)
        z = tf.reshape(y - u @ x, (outer, d, 1))
        z = tf.reshape(tf.linalg.triangular_solve(l, z, adjoint=True), (n, 1))
        return tf.concat([tf.gather(z, np.argsort(perm)), x], axis=0)

    def dense():
        return tf.linalg.cholesky_solve(tf.linalg.cholesky(h), rhs)

    ref, t0 = timed(dense, 7)
    result, t1 = timed(schur, 7)
    print("dense and Schur seconds", t0, t1)
    print("relative solve difference", float(tf.norm(result - ref) / tf.norm(ref)))
    print(
        "relative residuals",
        *[float(tf.norm(h @ x - rhs) / tf.norm(rhs)) for x in (ref, result)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    args = parser.parse_args()
    tf.config.experimental.enable_op_determinism()
    assert len(tf.config.list_physical_devices("GPU")) == 2
    result, meta = io_tools.get_fitresult(args.result, meta=True)
    options = argparse.Namespace(**meta["meta_info"]["args"])
    options.hessianPacking = "off"
    data = inputdata.FitInputData(options.filename, host_memory=True)
    model = load_models(options.paramModel, data, **vars(options))
    f = fitter.make_fitter(data, model, options, do_blinding=True)
    f.regularizers = [InSituEfficiencyBound(None, data.dtype, indata=data, smooth=1.0)]
    f.tau.assign(options.regularizationStrength)
    f.defaultassign()
    f.set_nobs(data.data_obs)
    f.set_blinding_offsets(True)
    np.testing.assert_array_equal(f.parms.astype(str), io_tools.get_syst_labels(result))
    refs = {}
    points = [("initial", f.x.numpy()), ("final", result["parms"].get().values())]
    for mode in ["off", "compact", "channel"]:
        f.hessian_packing = mode
        builder = ShardedDirectHessianBuilder(f)
        for label, point in points:
            f.x.assign(point)
            print(label, "loss", float(f.loss_val()))
            h, elapsed = timed(builder.hessian)
            host = h.numpy()
            del h
            if mode == "off":
                refs[label] = host
            error = np.linalg.norm(host - refs[label]) / np.linalg.norm(refs[label])
            print(label, mode, elapsed, error)
            assert error < 1e-11
        info = next(b.abcd_info for b in builder.shard_builders if b.abcd_info)
        del builder
        gc.collect()
    compare_solve(tf.constant(refs["final"]), info)


if __name__ == "__main__":
    main()
