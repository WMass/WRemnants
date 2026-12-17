"""Keep the NP lambdas of the SCETlib-AD param model in the damping region.

The lambdas are the values SCETlib is evaluated at, read from the fit's
SCETlibADParamModel (``scetlib_full_vector_tf``): fitted ones through the
model's theta -> physical map, held ones at the value the model pins. The NP
forms and the gen |Y| reach come from the card.

Damping means the tanh argument is >= 0 for all b_T, i.e. a polynomial in
u = b_T^2 is non-negative on u >= 0:

  CS   gamma_nu^NP = -lambda_inf_nu*tanh(P(u)/lambda_inf_nu),
       P(u) = lambda2_nu*u + lambda4_nu*u^2 + lambda6_nu*u^3     (tanh_2: no u^3)
       lambda_inf_nu >= floor, lambda2_nu >= 0, leading coefficient >= 0, and
       for tanh_6 4*lambda2_nu*lambda6_nu - relu(-lambda4_nu)^2 >= 0
  TMD  f^NP = exp(-2*lambda_inf*b*tanh(a)),  a*lambda_inf = b*Q(u),
       Q(u) = L2 + B*u + lambda6*u^2,  L2 = lambda2 + delta_lambda2*Y^2,
       B = lambda4 + L2^3/(3*lambda_inf^2)
       lambda_inf >= floor, L2 >= 0, and tanh_2: 3*lambda_inf^2*lambda4 + L2^3
       >= 0; tanh_6: lambda6 >= 0 and 36*lambda_inf^4*L2*lambda6
       - relu(-(3*lambda_inf^2*lambda4 + L2^3))^2 >= 0; at Y = 0 and Y = ymax.

Each condition is ``coeff >= bound``. As a penalty (``-r``) it adds
P(bound - coeff), times exp(2*tau) from ``--regularizationStrength tau``, with
P the C^2 ramp of width d = NP_WALL_C2_DELTA / scale:

    P(x) = 0 (x <= 0),  x^3/(3d) (0 < x < d),  x^2 - d*x + d^2/3 (x >= d)

where scale is the NP exponent per unit of coeff at b_T = NP_WALL_BMAX. The
tanh_6 discriminants have no such scale and use relu(x)^2. As hard
constraints (trust-constr) the conditions are the rows.

Options: ``smallb=<0|1>`` the lambda2_nu >= 0 and L2 >= 0 conditions (1);
``ymax=<float>`` the |Y| of the second TMD endpoint (the card's gen |Y| reach);
``margin=<float>`` the bound of every condition except the lambda_inf floors
and the discriminants (0).

    rabbit_fit.py ... --regularizationStrength 8 \\
      -r wremnants.postprocessing.scetlib_ad.np_damping_wall.NPDampingWall \\
         wremnants.postprocessing.scetlib_ad.np_damping_wall.NPDampingMapping \\
         [key=value ...]
    rabbit_fit.py ... --minimizerMethod trust-constr --constraints \\
      wremnants.postprocessing.scetlib_ad.np_damping_wall.NPDomainConstraints \\
      [key=value ...]
"""

import numpy as np

from wremnants.postprocessing.scetlib_ad import params as adp
from wremnants.postprocessing.scetlib_ad.response import (
    CORR_CONFIG_META_KEY,
    corr_config_from_meta,
)

SOFTPLUS_UNION_QUARTIC_SCALE = 0.5  # GeV^4, normalization of the all-Y row
_FORM_ALIASES = {"hyp_tangent": "tanh_2"}

# the lambdas each side's conditions read, per form
_CS_LAMBDAS = {
    "tanh_2": ("lambda_inf_nu", "lambda2_nu", "lambda4_nu"),
    "tanh_6": ("lambda_inf_nu", "lambda2_nu", "lambda4_nu", "lambda6_nu"),
}
_TMD_LAMBDAS = {
    adp.SOFTPLUS_FORM: ("lambda_inf", "lambda2", "lambda4", "delta_lambda2"),
    "tanh_2": ("lambda_inf", "lambda2", "lambda4", "delta_lambda2"),
    "tanh_6": ("lambda_inf", "lambda2", "lambda4", "delta_lambda2", "lambda6"),
}

ABSY_AXIS_NAMES = ("absYVGen", "absYVgenSig", "yVGen")
_NP_MODEL_TMD_OFF = ("off", "none", "")

LAMBDA_INF_FLOOR = 1e-3
NP_DAMPING_MARGIN = 0.0
NP_WALL_C2_DELTA = 1e-3  # ramp width in the NP exponent at b_T = NP_WALL_BMAX
NP_WALL_BMAX = 12.6  # GeV^-1, the largest b_T of the AD cache grid


def _parse_margin(value):
    margin = float(value)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError(
            f"np_damping_wall: margin must be finite and >= 0, got {value!r}"
        )
    return margin


def c2_ramp(x, delta, maximum=np.maximum, where=np.where):
    """The C^2 penalty P(x). A select on x < delta, so that autodiff is exact
    at x = delta too; pass tf.maximum / tf.where to evaluate it in TF."""
    xc = maximum(x, 0.0)
    return where(
        x < delta,
        xc * xc * xc / (3.0 * delta),
        x * x - delta * x + delta * delta / 3.0,
    )


def resolve_form(form, side):
    raw = str(form).strip().lower()
    resolved = _FORM_ALIASES.get(raw, raw)
    supported = _CS_LAMBDAS if side == "CS" else _TMD_LAMBDAS
    if resolved not in supported:
        raise NotImplementedError(
            f"np_damping_wall: no damping conditions for the {side} form "
            f"{form!r}; supported: {list(supported)}"
        )
    return resolved


def _section(cfg, name):
    body = cfg.get(name)
    if not isinstance(body, dict):
        return {}
    return {str(k).strip().lower(): v for k, v in body.items()}


def forms_from_corr_config(cfg):
    """``(np_model, np_model_nu)`` of a correction runcard."""
    npsec = _section(cfg, "Nonperturbative")
    missing = [k for k in ("np_model", "np_model_nu") if k not in npsec]
    if missing:
        raise ValueError(
            f"np_damping_wall: the correction runcard has no Nonperturbative.{missing}"
        )
    tmd = str(npsec.get("np_model_tmd", "off")).strip().lower()
    if tmd not in _NP_MODEL_TMD_OFF:
        raise NotImplementedError(
            f"np_damping_wall: Nonperturbative.np_model_tmd = {tmd!r} is not covered"
        )
    return (
        resolve_form(npsec["np_model"], "TMD"),
        resolve_form(npsec["np_model_nu"], "CS"),
    )


def _binding_absY(indata):
    """``(ymax, {source: value})``: the gen |Y| reach of the card."""
    found = {}
    for group, bundle in (getattr(indata, "auxiliary", None) or {}).items():
        if not isinstance(bundle, dict):
            continue
        for name in bundle.get("gen_axes", []) or []:
            name = str(name)
            edges = bundle.get(f"edges__{name}")
            if name in ABSY_AXIS_NAMES and edges is not None:
                found[f"auxiliary[{group}].{name}"] = float(
                    np.max(np.abs(np.asarray(edges, dtype=np.float64)))
                )
    for channel, info in (getattr(indata, "channel_info", None) or {}).items():
        for axis in info.get("axes", []) or []:
            name = str(getattr(axis, "name", ""))
            if name in ABSY_AXIS_NAMES:
                found[f"channel[{channel}].{name}"] = float(
                    np.max(np.abs(np.asarray(axis.edges, dtype=np.float64)))
                )
    if not found:
        raise ValueError(
            f"np_damping_wall: no gen |Y| axis ({list(ABSY_AXIS_NAMES)}) on the "
            "card; pass ymax=<float>"
        )
    values = sorted(set(round(v, 12) for v in found.values()))
    if len(values) > 1:
        raise ValueError(
            f"np_damping_wall: the gen |Y| axes disagree: {found}; pass ymax=<float>"
        )
    return values[0], found


def physical_spec(cfg, name):
    """``(kind, coeffs)`` of the card's theta -> physical map for ``name``:
    None (identity), "quad" (c0 + c1*theta + c2*theta^2) or "log" (exp(theta*L))."""
    spec = adp.reparam(name)
    if spec is None:
        return (None, ())
    kind, coeffs = spec
    if kind in ("log", "quad"):
        return (kind, tuple(float(c) for c in coeffs))
    if kind == "unit":
        (width,) = coeffs
        anchor = adp.corr_anchor_value(cfg, name)
        if anchor is None:
            raise ValueError(f"np_damping_wall: the card carries no anchor for {name}")
        return ("quad", (float(anchor), float(width), 0.0))
    raise ValueError(f"np_damping_wall: REPARAM kind {kind!r} of {name} not handled")


def physical_from_theta(spec, theta, exp=np.exp):
    kind, coeffs = spec
    if kind is None:
        return theta
    if kind == "log":
        (length,) = coeffs
        return exp(theta * length)
    c0, c1, c2 = coeffs
    return c0 + c1 * theta + c2 * theta * theta


class Condition:
    """``coeff(values, relu2) >= bound``, reading the lambdas ``names``.

    ``scale``: the NP exponent per unit of coeff at b_T = bmax (None: no C^2
    ramp). ``held_bound``: what the condition is checked against when every
    lambda it reads is held. ``interior``: set on the tanh_6 discriminants.
    """

    def __init__(
        self,
        label,
        names,
        coeff,
        bound,
        scale=None,
        held_bound=0.0,
        interior=None,
    ):
        self.label = label
        self.names = tuple(names)
        self.coeff = coeff
        self.bound = bound
        self.scale = scale
        self.held_bound = held_bound
        self.interior = interior

    def value(self, values, relu2):
        return self.coeff(values, relu2)

    def penalty(self, values, relu2, outer=None):
        return (relu2 if outer is None else outer)(
            self.bound - self.value(values, relu2)
        )

    def __repr__(self):
        return f"Condition({self.label!r} >= {self.bound:g})"


class Interior:
    """A discriminant ``product - relu(-x)^2 >= 0``, product = prod of
    ``factors`` (``(names, fn)`` each)."""

    def __init__(self, tag, product_label, factors, x_label, x_names, x, x_scale):
        self.tag = tag
        self.product_label = product_label
        self.factors = tuple(factors)
        self.x_label = x_label
        self.x_names = tuple(x_names)
        self.x = x
        self.x_scale = x_scale

    def product(self, v):
        out = 1.0
        for _, fn in self.factors:
            out = out * fn(v)
        return out


def reduce_interior(cond, held, frozen=(), tfm=None):
    """``cond``, or the equivalent row ``x >= -sqrt(product)`` when the product
    is constant.

    With a constant product the discriminant depends on the floated lambdas
    only through relu(-x)^2, whose gradient vanishes at a start with x >= 0, so
    rabbit's constraint adapter would drop the row. ``held``: values of the
    lambdas out of the fit; ``frozen``: fitted lambdas rabbit freezes, whose
    values are known only in the fit, so the row is then chosen with
    ``tfm.where`` (``tfm``: the TensorFlow module). A negative constant product
    keeps ``cond``.
    """
    info = cond.interior
    if info is None:
        return cond

    def known(names):
        return all(n in held for n in names)

    def const(names):
        return all(n in held or n in frozen for n in names)

    if any(known(nm) and float(fn(held)) == 0.0 for nm, fn in info.factors):
        return Condition(
            f"{info.x_label} >= 0 ({info.tag}, {info.product_label} held at 0)",
            info.x_names,
            lambda v, r: info.x(v),
            0.0,
            scale=info.x_scale,
        )
    if all(known(nm) for nm, _ in info.factors):
        p0 = float(info.product(held))
        if p0 < 0.0:
            return cond
        b = -float(np.sqrt(p0))
        return Condition(
            f"{info.x_label} >= {b:.6g} ({info.tag}, {info.product_label} "
            f"held at {p0:.6g})",
            info.x_names,
            lambda v, r: info.x(v),
            b,
            scale=info.x_scale,
            held_bound=b,
        )
    if not any(const(nm) and not known(nm) for nm, _ in info.factors):
        return cond
    orig = cond.coeff
    if all(const(nm) for nm, _ in info.factors):

        def coeff(v, r):
            p = tfm.stop_gradient(info.product(v))
            return tfm.where(
                p >= 0.0, info.x(v) + tfm.sqrt(tfm.maximum(p, 0.0)), orig(v, r)
            )

        how = f"x >= -sqrt({info.product_label}), frozen"
    else:
        cf = [fn for nm, fn in info.factors if const(nm)]

        def coeff(v, r):
            zero = tfm.reduce_any(
                tfm.stack([tfm.equal(tfm.stop_gradient(fn(v)), 0.0) for fn in cf])
            )
            return tfm.where(zero, info.x(v), orig(v, r))

        how = "x >= 0 if a frozen factor is 0"
    return Condition(f"{cond.label} [{how}]", cond.names, coeff, cond.bound)


def _softplus_q(s):
    return -np.expm1(-adp.SOFTPLUS_ANCHOR / s)


def l2_rapidity(lambda2, delta_lambda2, y_sq, softplus_s=None, tf=None):
    """The effective coefficient shared by damping rows and NP plots."""
    quadratic = lambda2 + delta_lambda2 * y_sq if y_sq is not None else lambda2
    if softplus_s is None:
        return quadratic
    s = softplus_s
    anchor = adp.SOFTPLUS_ANCHOR
    q = _softplus_q(s)
    t = anchor + s * np.log(q) + (quadratic - anchor) / q
    if tf is not None:
        return s * tf.math.softplus(t / s)
    return np.maximum(t, 0.0) + s * np.log1p(np.exp(-np.abs(t) / s))


def _softplus_union(b, quartic, tf=None):
    """Exact sign of b + quartic + hypot(b, quartic), without cancellation."""
    if tf is None:
        abs_, maximum, sqrt, where = np.abs, np.maximum, np.sqrt, np.where
    else:
        abs_, maximum, sqrt, where = tf.abs, tf.maximum, tf.sqrt, tf.where
    magnitude = maximum(abs_(b), abs_(quartic))
    nonzero = magnitude > 0
    scale = where(nonzero, magnitude, 1.0)
    x, y = b / scale, quartic / scale
    total = x + y
    # The corner has no unique derivative. Return its exact value, and keep
    # both branches finite for TF autodiff there.
    radius = sqrt(where(nonzero, x * x + y * y, 1.0))
    denominator = where(total < 0.0, total - radius, -1.0)
    large = where(abs_(b) >= abs_(quartic), x, y)
    small = where(abs_(b) >= abs_(quartic), quartic, b)
    residual = where(
        total < 0.0, small * (2.0 * large / denominator), magnitude * (total + radius)
    )
    # At the exact corner choose the zero subgradient of the norm. The
    # resulting (1, 1) row keeps a live inequality in the native adapter.
    return where(nonzero, residual, b + quartic)


def damping_conditions(
    np_model,
    np_model_nu,
    ymax,
    smallb=True,
    margin=NP_DAMPING_MARGIN,
    floor=LAMBDA_INF_FLOOR,
    bmax=NP_WALL_BMAX,
    lambda_inf_ref=1.0,
    softplus_s=None,
    tf=None,
):
    """Every damping condition of the two forms (see the module docstring)."""
    conds = []
    b2 = float(bmax) ** 2

    # ---- CS: P(u) = l2nu*u + l4nu*u^2 + l6nu*u^3 >= 0 for u >= 0
    conds.append(
        Condition(
            "lambda_inf_nu > 0 (CS saturation scale)",
            ("lambda_inf_nu",),
            lambda v, r: v["lambda_inf_nu"],
            floor,
            scale=1.0,
            held_bound=floor,
        )
    )
    if np_model_nu == "tanh_2":
        conds.append(
            Condition(
                "lambda4_nu >= 0 (CS large-b leading)",
                ("lambda4_nu",),
                lambda v, r: v["lambda4_nu"],
                margin,
                scale=b2 * b2,
            )
        )
    else:
        conds.append(
            Condition(
                "lambda6_nu >= 0 (CS large-b leading)",
                ("lambda6_nu",),
                lambda v, r: v["lambda6_nu"],
                margin,
                scale=b2 * b2 * b2,
            )
        )
        # lambda4_nu >= 0 or lambda4_nu^2 <= 4*l2nu*l6nu
        conds.append(
            Condition(
                "4*lambda2_nu*lambda6_nu - relu(-lambda4_nu)^2 >= 0 (CS interior)",
                ("lambda2_nu", "lambda4_nu", "lambda6_nu"),
                lambda v, r: 4.0 * v["lambda2_nu"] * v["lambda6_nu"]
                - r(-v["lambda4_nu"]),
                0.0,
                interior=Interior(
                    "CS interior",
                    "4*lambda2_nu*lambda6_nu",
                    (
                        (("lambda2_nu",), lambda v: 4.0 * v["lambda2_nu"]),
                        (("lambda6_nu",), lambda v: v["lambda6_nu"]),
                    ),
                    "lambda4_nu",
                    ("lambda4_nu",),
                    lambda v: v["lambda4_nu"],
                    b2 * b2,
                ),
            )
        )
    if smallb:
        conds.append(
            Condition(
                "lambda2_nu >= 0 (CS small-b turn-on)",
                ("lambda2_nu",),
                lambda v, r: v["lambda2_nu"],
                margin,
                scale=b2,
            )
        )

    # ---- TMD: Q(u) = L2 + B*u + lambda6*u^2 >= 0 for u >= 0, multiplied by
    # 3*lambda_inf^2: cubic = 3*lambda_inf^2*lambda4 + L2^3
    conds.append(
        Condition(
            "lambda_inf > 0 (TMD saturation scale)",
            ("lambda_inf",),
            lambda v, r: v["lambda_inf"],
            floor,
            scale=2.0 * float(bmax),
            held_bound=floor,
        )
    )

    def _l2Y(v, y_sq):
        delta = v["delta_lambda2"] if y_sq else None
        return l2_rapidity(v["lambda2"], delta, y_sq or None, softplus_s, tf)

    def _cubic(v, y_sq):
        return (
            3.0 * v["lambda_inf"] * v["lambda_inf"] * v["lambda4"] + _l2Y(v, y_sq) ** 3
        )

    cubic_scale = 2.0 * b2 * b2 / (3.0 * float(lambda_inf_ref) ** 2)
    if np_model == adp.SOFTPLUS_FORM:
        softplus_s = adp.require_softplus_width(softplus_s)
        if margin != 0.0:
            raise ValueError("tanh_2_softplus all-Y conditions require zero margin")
        # L2 is positive. For nonnegative slope its minimum is at Y=0;
        # for negative slope it tends to zero as |Y| tends to infinity.
        slope_scale = softplus_s * _softplus_q(softplus_s)
        conds.append(
            Condition(
                "3*lambda_inf^2*lambda4 + L2(0)^3 >= 0 (TMD large-b)",
                ("lambda_inf", "lambda2", "lambda4"),
                lambda v, r: _cubic(v, 0.0),
                0.0,
                scale=cubic_scale,
            )
        )
        conds.append(
            Condition(
                "b >= 0 OR lambda4 >= 0 (TMD all-Y)",
                ("delta_lambda2", "lambda4"),
                lambda v, r: _softplus_union(
                    v["delta_lambda2"] / slope_scale,
                    v["lambda4"] / SOFTPLUS_UNION_QUARTIC_SCALE,
                    tf,
                ),
                0.0,
            )
        )
        return conds

    if np_model == "tanh_6":
        conds.append(
            Condition(
                "lambda6 >= 0 (TMD large-b leading)",
                ("lambda6",),
                lambda v, r: v["lambda6"],
                margin,
                scale=2.0 * b2 * b2 * b2,
            )
        )

    for y in (0.0, float(ymax)):
        y_sq = y * y
        tag = f"|Y|={y:g}"
        dl2 = ("delta_lambda2",) if y_sq else ()  # no delta_lambda2 term at Y = 0
        if smallb:
            conds.append(
                Condition(
                    f"lambda2 + delta_lambda2*Y^2 >= 0 at {tag} (TMD small-b turn-on)",
                    ("lambda2",) + dl2,
                    lambda v, r, y_sq=y_sq: _l2Y(v, y_sq),
                    margin,
                    scale=2.0 * b2,
                )
            )
        if np_model == "tanh_2":
            conds.append(
                Condition(
                    f"3*lambda_inf^2*lambda4 + L2^3 >= 0 at {tag} (TMD large-b)",
                    ("lambda_inf", "lambda2", "lambda4") + dl2,
                    lambda v, r, y_sq=y_sq: _cubic(v, y_sq),
                    margin,
                    scale=cubic_scale,
                )
            )
        else:
            # cubic >= 0 or cubic^2 <= 36*lambda_inf^4*L2*lambda6
            conds.append(
                Condition(
                    f"36*lambda_inf^4*L2*lambda6 - relu(-cubic)^2 >= 0 at {tag} "
                    "(TMD interior)",
                    ("lambda_inf", "lambda2", "lambda4") + dl2 + ("lambda6",),
                    lambda v, r, y_sq=y_sq: 36.0
                    * v["lambda_inf"] ** 4
                    * _l2Y(v, y_sq)
                    * v["lambda6"]
                    - r(-_cubic(v, y_sq)),
                    0.0,
                    interior=Interior(
                        f"TMD interior at {tag}",
                        "36*lambda_inf^4*L2*lambda6",
                        (
                            (("lambda_inf",), lambda v: 36.0 * v["lambda_inf"] ** 4),
                            (("lambda2",) + dl2, lambda v, y_sq=y_sq: _l2Y(v, y_sq)),
                            (("lambda6",), lambda v: v["lambda6"]),
                        ),
                        "3*lambda_inf^2*lambda4 + L2^3",
                        ("lambda_inf", "lambda2", "lambda4") + dl2,
                        lambda v, y_sq=y_sq: _cubic(v, y_sq),
                        cubic_scale,
                    ),
                )
            )
    return conds


def numpy_relu2(x):
    return np.maximum(0.0, x) ** 2


def _corr_entry(indata):
    entry = corr_config_from_meta(getattr(indata, "metadata", None) or {})
    if entry is None:
        raise ValueError(
            f"np_damping_wall: the card records no theory-correction config "
            f"({CORR_CONFIG_META_KEY})"
        )
    return entry


def _card_forms_and_reach(indata, ymax=None):
    """The card's NP forms, |Y| endpoint (and its source) and lambda names."""
    entry = _corr_entry(indata)
    np_model, np_model_nu = forms_from_corr_config(entry["config"])
    softplus_s = adp.softplus_settings(entry["config"])
    if softplus_s is not None:
        if ymax is not None:
            raise ValueError(
                "ymax= is incompatible with the all-Y tanh_2_softplus model"
            )
        y, y_source = np.inf, {"tanh_2_softplus": np.inf}
    elif ymax is None:
        y, y_source = _binding_absY(indata)
    else:
        y, y_source = float(ymax), {"ymax=": float(ymax)}
    names = tuple(dict.fromkeys(_TMD_LAMBDAS[np_model] + _CS_LAMBDAS[np_model_nu]))
    return dict(
        corr_tag=entry.get("tag"),
        np_model=np_model,
        np_model_nu=np_model_nu,
        softplus_s=softplus_s,
        ymax=y,
        ymax_source=y_source,
        names=names,
    )


def resolve_wall_inputs(indata, ymax=None):
    """What the wall reads from the card: the two forms, the |Y| endpoint, the
    lambda names, and the card's theta -> physical map and anchor per lambda."""
    inputs = _card_forms_and_reach(indata, ymax)
    cfg = _corr_entry(indata)["config"]
    names = inputs["names"]
    return {
        **inputs,
        "specs": {n: physical_spec(cfg, n) for n in names},
        "anchors": {n: adp.corr_anchor_value(cfg, n) for n in names},
    }


def _make_mapping_class():
    from rabbit.mappings.mapping import BaseMapping

    class NPDampingMapping(BaseMapping):
        """Carries the wall's options: smallb=<0|1>, ymax=<float>, margin=<float>."""

        def __init__(
            self, indata, key, smallb=True, ymax=None, margin=NP_DAMPING_MARGIN
        ):
            super().__init__(indata, key)
            self.indata = indata
            self.smallb = bool(smallb)
            self.ymax = None if ymax is None else float(ymax)
            self.margin = _parse_margin(margin)

        @classmethod
        def parse_args(cls, indata, *args):
            kw = {}
            for a in args:
                k, sep, v = a.partition("=")
                k = k.strip()
                if not sep or k not in ("smallb", "ymax", "margin"):
                    raise ValueError(
                        f"NPDampingMapping: expected smallb=, ymax=, margin=; got {a!r}"
                    )
                if k == "smallb":
                    kw[k] = v.strip().lower() not in ("0", "false", "no", "off")
                elif k == "ymax":
                    kw[k] = float(v)
                else:
                    kw[k] = _parse_margin(v)
            return cls(indata, " ".join([cls.__name__, *args]), **kw)

    return NPDampingMapping


def _make_regularizer_class():
    import tensorflow as tf

    from rabbit.regularization.regularizer import Regularizer
    from wremnants.postprocessing.scetlib_ad.param_model import (
        find_fitter,
        resolve_scetlib_model,
        submodel_vector,
    )

    class NPDampingWall(Regularizer):
        """The damping conditions as a penalty (module docstring)."""

        needs_observables = False
        # without a fitter on the call stack: the param model to read
        param_model_override = None

        def __init__(self, mapping, dtype, *, _for_constraints=False):
            super().__init__(mapping, dtype)
            self.dtype = dtype
            self.indata = mapping.indata
            self.margin = _parse_margin(getattr(mapping, "margin", NP_DAMPING_MARGIN))
            self.smallb = bool(getattr(mapping, "smallb", True))
            self.inputs = _card_forms_and_reach(
                self.indata, getattr(mapping, "ymax", None)
            )
            if self.inputs["np_model"] == adp.SOFTPLUS_FORM and not _for_constraints:
                raise ValueError(
                    "NPDampingWall does not support tanh_2_softplus; "
                    "use NPDomainConstraints with trust-constr and margin=0"
                )
            self.conditions = []
            self._idx, self._held, self._slot, self._frozen = {}, {}, {}, set()
            self._active, self._outer = [], []
            self._relu2_tf = lambda x: tf.square(
                tf.maximum(tf.constant(0.0, self.dtype), x)
            )
            print(
                f"[NPDampingWall] np_model={self.inputs['np_model']}, "
                f"np_model_nu={self.inputs['np_model_nu']} (card "
                f"{self.inputs['corr_tag']!r}), |Y| endpoint "
                f"{self.inputs['ymax']:g} from {self.inputs['ymax_source']}, "
                f"margin={self.margin:g}",
                flush=True,
            )

        def set_expectations(self, initial_params, initial_observables, parms=None):
            if parms is None:
                raise ValueError("NPDampingWall: needs the fit's parameter names")
            names = np.asarray(parms).astype(str)
            fitter = find_fitter()
            pm = fitter.param_model if fitter is not None else self.param_model_override
            if pm is None:
                raise ValueError(
                    "NPDampingWall: no rabbit Fitter on the call stack and no "
                    "param_model_override"
                )
            self._sub, self._k = resolve_scetlib_model(pm)
            self._pm, self._npm = pm, int(pm.nparams)
            sub_names = [
                p.decode() if isinstance(p, bytes) else str(p) for p in self._sub.params
            ]
            pos = np.asarray(
                self._sub_vector(tf.range(len(names), dtype=tf.float64))
            ).astype(int)
            if list(names[pos]) != sub_names:
                raise ValueError(
                    "NPDampingWall: the SCETlib model's parameters are not where "
                    "the fit's layout puts them"
                )
            slots = {n: i for i, n in enumerate(self._sub.rabbit_names)}
            missing = [n for n in self.inputs["names"] if n not in slots]
            if missing:
                raise ValueError(
                    f"NPDampingWall: {missing} are not parameters of the SCETlib model"
                )
            # the model's vector at its start: held values, and lambda_inf for
            # the ramp widths
            full0 = self._sub.scetlib_full_vector_tf(
                tf.cast(self._sub.xparamdefault, tf.float64)
            ).numpy()
            self._idx, self._held, self._slot = {}, {}, {}
            for n in self.inputs["names"]:
                if n in sub_names:
                    self._idx[n] = int(pos[sub_names.index(n)])
                    self._slot[n] = slots[n]
                else:
                    self._held[n] = float(full0[slots[n]])
            frozen_pos = getattr(fitter, "frozen_indices", ())
            frozen_names = set(names[np.asarray(frozen_pos, dtype=int)])
            self._frozen = {n for n in self._idx if n in frozen_names}

            self.conditions = damping_conditions(
                self.inputs["np_model"],
                self.inputs["np_model_nu"],
                self.inputs["ymax"],
                smallb=self.smallb,
                margin=self.margin,
                lambda_inf_ref=float(full0[slots["lambda_inf"]]),
                softplus_s=self.inputs["softplus_s"],
                tf=tf,
            )
            conditions = [
                reduce_interior(c, self._held, self._frozen, tf)
                for c in self.conditions
            ]
            # conditions on held lambdas only are constants: check and drop
            self._active, dropped = [], []
            for cond in conditions:
                if any(n in self._idx for n in cond.names):
                    self._active.append(cond)
                    continue
                val = float(cond.value(self._held, numpy_relu2))
                if val < cond.held_bound:
                    at = {n: self._held[n] for n in cond.names}
                    raise ValueError(
                        f"NPDampingWall: '{cond.label}' is violated by lambdas held "
                        f"out of the fit {at} ({val:.6g} < {cond.held_bound:g})"
                    )
                dropped.append(cond.label)

            self._outer = []
            for cond in self._active:
                if cond.scale is None:
                    self._outer.append(None)
                else:
                    d = float(NP_WALL_C2_DELTA / cond.scale)
                    self._outer.append(
                        lambda x, d=d: c2_ramp(x, d, maximum=tf.maximum, where=tf.where)
                    )
            print(
                f"[NPDampingWall] {len(self._active)} active condition(s); fitted "
                f"{sorted(self._idx)}"
                + (f", frozen {sorted(self._frozen)}" if self._frozen else "")
                + f"; held {self._held}; dropped (held, satisfied) {dropped}",
                flush=True,
            )

        def _sub_vector(self, params):
            if self._k is None:
                return params[: self._npm]
            return submodel_vector(self._pm, self._k, params[: self._npm])

        def _physical(self, params):
            values = {
                n: tf.constant(v, dtype=self.dtype) for n, v in self._held.items()
            }
            if self._idx:
                full = self._sub.scetlib_full_vector_tf(self._sub_vector(params))
                for n, slot in self._slot.items():
                    values[n] = tf.cast(full[slot], self.dtype)
            return values

        def compute_nll_penalty(self, params, observables):
            if not self._active:
                return tf.zeros([], dtype=self.dtype)
            values = self._physical(params)
            return tf.add_n(
                [
                    c.penalty(values, self._relu2_tf, outer=fn)
                    for c, fn in zip(self._active, self._outer)
                ]
            )

        def constraint_values(self, params):
            values = self._physical(params)
            return tf.stack(
                [
                    tf.cast(c.value(values, self._relu2_tf), self.dtype)
                    for c in self._active
                ]
            )

    return NPDampingWall


def _make_constraints_class():
    import tensorflow as tf

    from rabbit.constraints.constraints import Constraints

    class NPDomainConstraints(Constraints):
        """The damping conditions as hard constraints for trust-constr; same
        options as NPDampingMapping."""

        def __init__(self, indata, *args, **kwargs):
            super().__init__(indata)
            mapping = _lazy_class("NPDampingMapping").parse_args(indata, *args)
            # Reuse the layout and rows without enabling them as a penalty.
            self._wall = _lazy_class("NPDampingWall")(
                mapping, indata.dtype, _for_constraints=True
            )

        def set_layout(self, parms):
            self._wall.set_expectations(None, None, parms=parms)
            active = self._wall._active
            self.labels = [c.label for c in active]
            self.lower = np.array([float(c.bound) for c in active], dtype=np.float64)
            self.upper = np.full(len(active), np.inf)

        def parameter_indices(self):
            return sorted(self._wall._idx.values())

        def values(self, x):
            if not self._wall._active:
                return tf.zeros([0], dtype=x.dtype)
            return self._wall.constraint_values(x)

    return NPDomainConstraints


def _lazy_class(name):
    cls = globals().get(name)
    return cls if cls is not None else __getattr__(name)


# the rabbit-facing classes are built on first access, so that this module
# imports without rabbit or TF
def __getattr__(name):
    factories = {
        "NPDampingMapping": _make_mapping_class,
        "NPDampingWall": _make_regularizer_class,
        "NPDomainConstraints": _make_constraints_class,
    }
    if name not in factories:
        raise AttributeError(name)
    cls = factories[name]()
    globals()[name] = cls
    return cls
