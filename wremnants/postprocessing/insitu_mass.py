"""Rabbit parameter model for a mass density integrated over unequal bins.

Use with a nominal Fake template proportional to the physical bin widths
in mll, with zero MC variance. The scale of that template only sets the
starting yield. Per-channel log yields and shape parameters are independent.
Additional probe axes are supported if the mass binning is shared. For
conditional mass quantiles, supply distinct channels with physical edges.
"""

import numpy as np
import tensorflow as tf

from rabbit.param_models.param_model import CompositeParamModel, ParamModel
from wremnants.postprocessing.insitu_axes import InsituProbeModel


class IntegratedMassModel(ParamModel):
    def __init__(
        self,
        indata,
        channels,
        process="Fake",
        axis="mll",
        order="1",
        *,
        fit_rate=True,
        **kwargs,
    ):
        self.fit_rate = fit_rate
        super().__init__(indata)
        self.order = int(order)
        if self.order not in (1, 2, 3):
            raise ValueError("Use order 1, 2 or 3")
        self.channels = channels.split(",")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("Repeated channel")
        self.process = list(np.asarray(indata.procs).astype(str)).index(process)
        self.plans = {}
        self.params = []
        for key in self.channels:
            axes = indata.channel_info[key]["axes"]
            idx = [a.name for a in axes].index(axis)
            edges = np.asarray(axes[idx].edges, dtype=float)
            if axes[idx].size <= self.order:
                raise ValueError(
                    f"{key} needs more than {self.order} mll bins for this shape order"
                )
            if not np.all(np.diff(edges) > 0) or not np.isfinite(edges).all():
                raise ValueError("Need finite physical mass boundaries")
            x = 2 * (edges - edges[0]) / (edges[-1] - edges[0]) - 1
            mid = (x[1:] + x[:-1]) / 2
            half = np.diff(x) / 2
            nodes, w = np.polynomial.legendre.leggauss(20)
            t = mid[:, None] + half[:, None] * nodes
            self.plans[key] = dict(
                start=len(self.params),
                shape=[a.size for a in axes],
                broadcast=[a.size if j == idx else 1 for j, a in enumerate(axes)],
                mid=tf.constant(mid, dtype=indata.dtype),
                half=tf.constant(half, dtype=indata.dtype),
                power=tf.constant(
                    [t**k for k in range(1, self.order + 1)], dtype=indata.dtype
                ),
                logw=tf.constant(np.log(w / 2), dtype=indata.dtype),
            )
            if self.fit_rate:
                self.params.append(f"{key}_{process}_logRate")
            self.params.extend(f"{key}_{process}_{p}" for p in "abc"[: self.order])
        self.npoi = 0
        self.npou = len(self.params)
        self.params = np.array(self.params, dtype="S")
        self.is_linear = False
        self.allowNegativeParam = True
        self.xparamdefault = tf.zeros(self.npou, dtype=indata.dtype)

    def scaling(self, param, key):
        """Return the ratio of the bin-averaged density to a flat density."""
        plan = self.plans[key]
        i = plan["start"]
        log_rate = param[i] if self.fit_rate else 0.0
        i += int(self.fit_rate)
        coeff = param[i : i + self.order]
        if self.order == 1:
            t = coeff[0] * plan["half"]
            # Closed form with the removable singularity at zero treated
            # analytically, including derivatives for Rabbit's exact Hessian.
            tiny = tf.abs(t) < 0.01
            u = tf.where(tiny, tf.ones_like(t), tf.abs(t))
            log_sinhc = tf.where(
                tiny,
                t * t * (1 / 6 + t * t * (-1 / 180 + t * t / 2835)),
                u + tf.math.log(-tf.math.expm1(-2 * u)) - tf.math.log(2 * u),
            )
            log_mean = coeff[0] * plan["mid"] + log_sinhc
        else:
            expo = tf.einsum("k,kij->ij", coeff, plan["power"])
            log_mean = tf.reduce_logsumexp(expo + plan["logw"], axis=-1)
        log_norm = tf.reduce_logsumexp(log_mean + tf.math.log(plan["half"]))
        return tf.exp(log_rate + log_mean - log_norm)

    def compute(self, param, full=False):
        tables = []
        is_np = tf.range(self.indata.nproc)[None, :] == self.process
        for key, info in self.indata.channel_info.items():
            if info["masked"] and not full:
                continue
            size = int(np.prod([a.size for a in info["axes"]]))
            table = tf.ones([size, self.indata.nproc], dtype=self.indata.dtype)
            if key in self.plans:
                plan = self.plans[key]
                f = tf.reshape(self.scaling(param, key), plan["broadcast"])
                scale = tf.reshape(tf.broadcast_to(f, plan["shape"]), [-1, 1])
                table = tf.where(is_np, scale, table)
            tables.append(table)
        return tf.concat(tables, axis=0)


class InsituMassModel(CompositeParamModel):
    """OS-only continuum. Share the mass shape across probe bins in a category.

    InsituProbeModel supplies the rates (one amplitude per eta, common probe
    polynomials). Omit the independent logRate of the mass model, which would
    be exactly degenerate with a common shift of those amplitudes.
    """

    @classmethod
    def parse_args(cls, indata, channel, category, order=None, **kwargs):
        axes = {a.name for a in indata.channel_info[channel]["axes"]}
        recoil = "recoUT_quantile" if "recoUT_quantile" in axes else "recoUT"
        probe, degrees, mass_order = {
            "failIso": (f"pt,{recoil}", "1,2:2", 1),
            "failHLT": (f"pt,{recoil}", "3,4", 2),
            "failID": ("pt", "1", 2),
        }[category]
        grouping = ["none"]
        if category == "failHLT":
            # Match the two |eta| regions of the reference SS fit through degree two.
            grouping = ["eta:abs:0:1.2:2.4"] * 5 + grouping
        rate = InsituProbeModel(
            indata,
            channel,
            f"Fake@{category}",
            probe,
            "eta",
            degrees,
            order_axes_csv=grouping,
        )
        shape = IntegratedMassModel(
            indata,
            channel,
            order=mass_order if order is None else order,
            fit_rate=False,
        )
        return cls([rate, shape])
