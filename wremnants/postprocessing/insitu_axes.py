"""Rabbit parameter model for nonprompt dimuon probes in the in-situ fit.

Extend the per-axis orthonormal expansion used by Rabbit's AxisExpPolyModel
to a tensor product on probe axes, with rates and shapes shared between
coarse SS and fine OS grids. This external model uses the public ParamModel
interface and can also supply the rates for the OS mass-shape model.
"""

import itertools

import numpy as np
import tensorflow as tf

from rabbit.param_models.param_model import ParamModel, axes_in_channel_order


def _parse_axis_csv(csv):
    raw = csv.strip()
    if not raw or raw.lower() == "none":
        return []
    return [n.strip() for n in raw.split(",") if n.strip()]


def _parse_group_token(token):
    """Parse a grouping token for InsituProbeModel order_axes_csv.

    Supported forms:
      - ``<axis>``: full binning of ``<axis>`` from the reference channel
      - ``<axis>:abs:<e0>:<e1>:...``: group by ``|center|`` into edge intervals
      - ``<axis>:bins:<e0>:<e1>:...``: group by signed ``center`` into edge intervals
    """
    if ":" not in token:
        return token, None, None
    parts = [p.strip() for p in token.split(":")]
    if len(parts) < 4 or parts[1] not in ("abs", "bins"):
        raise ValueError(
            f"Invalid InsituProbeModel grouping token '{token}'. Expected "
            "'<axis>', '<axis>:abs:<e0>:<e1>:...', or '<axis>:bins:<e0>:<e1>:...'."
        )
    ax_name, mode = parts[0], parts[1]
    edges = np.array([float(x) for x in parts[2:]], dtype=np.float64)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            f"Grouping edges for '{token}' must be strictly increasing, got {edges.tolist()}."
        )
    if mode == "abs" and edges[0] < 0.0:
        raise ValueError(
            f"Absolute grouping edges for '{token}' must be >= 0, got {edges.tolist()}."
        )
    return ax_name, mode, edges


def _map_axis_to_edges(ax_ch, edges, mode, ch_name):
    """Map bin centers (or |centers| when mode=='abs') of `ax_ch` into edge bins."""
    centers_ch = getattr(ax_ch, "centers", None)
    if centers_ch is None:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has no numeric centers for "
            f"'{mode}' edge grouping."
        )
    vals = np.asarray(centers_ch, dtype=np.float64)
    if mode == "abs":
        vals = np.abs(vals)
    lo, hi = float(edges[0]), float(edges[-1])
    tol = 1e-6 * max(1.0, abs(hi - lo))
    if vals.min() < lo - tol or vals.max() > hi + tol:
        raise ValueError(
            f"Axis '{ax_ch.name}' ({mode}) in channel '{ch_name}' has values "
            f"[{vals.min()}, {vals.max()}] outside grouping edges [{lo}, {hi}]."
        )
    idx = np.searchsorted(edges, vals, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2).astype(np.int32)
    return tf.constant(idx, dtype=tf.int32)


def _map_axis_to_ref(ax_ch, ax_ref, ch_name, ref_name):
    """Return int32 gather indices mapping each bin of `ax_ch` to its parent
    bin in `ax_ref`, or `None` if the two axes have identical binning."""
    if ax_ch == ax_ref:
        return None

    edges_ref = getattr(ax_ref, "edges", None)
    edges_ch = getattr(ax_ch, "edges", None)
    centers_ch = getattr(ax_ch, "centers", None)
    if edges_ref is not None and edges_ch is not None and centers_ch is not None:
        edges_ref = np.asarray(edges_ref, dtype=np.float64)
        edges_ch = np.asarray(edges_ch, dtype=np.float64)
        if edges_ch.shape == edges_ref.shape and np.allclose(
            edges_ch, edges_ref, rtol=1e-6, atol=1e-9
        ):
            return None
        centers_ch = np.asarray(centers_ch, dtype=np.float64)
        lo, hi = float(edges_ref[0]), float(edges_ref[-1])
        tol = 1e-6 * max(1.0, abs(hi - lo))
        if centers_ch.min() < lo - tol or centers_ch.max() > hi + tol:
            raise ValueError(
                f"Axis '{ax_ch.name}' in channel '{ch_name}' has bin centers "
                f"[{centers_ch.min()}, {centers_ch.max()}] outside reference "
                f"channel '{ref_name}' range [{lo}, {hi}]."
            )
        idx = np.searchsorted(edges_ref, centers_ch, side="right") - 1
        idx = np.clip(idx, 0, len(edges_ref) - 2).astype(np.int32)
        return tf.constant(idx, dtype=tf.int32)

    ref_vals = list(ax_ref)
    ch_vals = list(ax_ch)
    if ch_vals == ref_vals:
        return None
    try:
        idx = np.array([ref_vals.index(v) for v in ch_vals], dtype=np.int32)
    except ValueError as exc:
        raise ValueError(
            f"Axis '{ax_ch.name}' in channel '{ch_name}' has values {ch_vals} "
            f"not contained in reference channel '{ref_name}' values {ref_vals}."
        ) from exc
    return tf.constant(idx, dtype=tf.int32)


class InsituProbeModel(ParamModel):
    """Positive continuum rates from per-cell log amplitudes and shape terms.

    For a comma-separated channel list the first grid sets the basis and
    the amplitude bins. For instance, use the SS control grid first, then
    the OS channel. A process tag (e.g. Fake@failIso) makes the parameter
    names distinct between categories that share the same process.

    Group shapes by a subset of the amplitude axes, use explicit edges
    (eta:abs:0:1.2:2.4 or eta:bins:-2.4:0:2.4), or use "none" to share
    a coefficient across all cells. The last grouping repeats for the
    remaining terms. Each term has zero mean on the reference grid. The
    orthonormal polynomials on that grid are evaluated at each channel's
    own bin centers.

    Supply one order per shape axis, e.g. "1,2:2" for pT and uT through
    total degree 2. Terms are ordered by total degree and then by the
    multi-index. The all-zero multi-index belongs to the log amplitudes.
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) < 5:
            raise ValueError(
                f"InsituProbeModel requires at least 5 positional arguments "
                f"(channel, proc_spec, shape_axis, cell_axes, order) but got "
                f"{len(args)}: {args}"
            )
        channel, proc_spec, shape_axis, cell_axes_csv, order = args[:5]
        return cls(
            indata,
            channel,
            proc_spec,
            shape_axis,
            cell_axes_csv,
            order,
            order_axes_csv=list(args[5:]) or None,
            **kwargs,
        )

    @staticmethod
    def _build_1d_basis(axis_obj, max_order, axis_name):
        centers = np.asarray(axis_obj.centers, dtype=np.float64)
        edges = np.asarray(axis_obj.edges, dtype=np.float64)
        lo, hi = float(edges[0]), float(edges[-1])
        if not hi > lo:
            raise ValueError(
                f"Shape axis '{axis_name}' has zero width: edges {lo} to {hi}."
            )
        t = 2.0 * (centers - lo) / (hi - lo) - 1.0
        basis = []
        basis_coeffs = []
        for k in range(1, max_order + 1):
            v = t.astype(np.float64) ** k
            c = np.zeros(max_order + 1, dtype=np.float64)
            c[k] = 1.0
            mean_v = float(v.mean())
            v = v - mean_v
            c[0] -= mean_v
            for u, cu in zip(basis, basis_coeffs):
                proj = float(v @ u) / float(u @ u)
                v = v - proj * u
                c = c - proj * cu
            nrm = float(np.sqrt(np.mean(v * v)))
            if nrm < 1e-12:
                raise ValueError(
                    f"Order {k} is degenerate on shape axis '{axis_name}' "
                    f"({len(centers)} bins): the basis collapsed. Lower the order."
                )
            basis.append(v / nrm)
            basis_coeffs.append(c / nrm)
        return edges, lo, hi, basis, basis_coeffs

    def __init__(
        self,
        indata,
        channel,
        proc_spec,
        shape_axis,
        cell_axes_csv,
        order,
        order_axes_csv=None,
        expectSignal=None,
        allowNegativeParam=False,
        **kwargs,
    ):
        super().__init__(indata)
        if expectSignal is not None:
            raise ValueError(
                "InsituProbeModel does not support expectSignal; its parameters "
                "start at zero, a flat unit background."
            )

        channels = [c.strip() for c in channel.split(",") if c.strip()]
        if not channels:
            raise ValueError("InsituProbeModel requires at least one channel.")
        if len(set(channels)) != len(channels):
            raise ValueError(f"Channel listed more than once in '{channel}'.")
        for ch in channels:
            if ch not in indata.channel_info:
                raise ValueError(
                    f"Channel '{ch}' not found in tensor. "
                    f"Available: {list(indata.channel_info.keys())}"
                )
        self.channels = channels
        self.channel = channels[0]

        channel_axes = indata.channel_info[self.channel]["axes"]
        axis_by_name = {a.name: a for a in channel_axes}

        shape_names = [s.strip() for s in shape_axis.split(",") if s.strip()]
        if not shape_names:
            raise ValueError("InsituProbeModel requires at least one shape axis.")
        if len(set(shape_names)) != len(shape_names):
            raise ValueError(f"Shape axis listed more than once in '{shape_axis}'.")
        for sname in shape_names:
            if sname not in axis_by_name:
                raise ValueError(
                    f"Shape axis '{sname}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
        self.shape_axes = shape_names
        self.shape_axis = shape_names[0] if len(shape_names) == 1 else shape_axis

        # Parse order specification: int, "N", "N1,N2", or "N1,N2:M"
        max_total_order = None
        if isinstance(order, (int, np.integer)):
            orders = [int(order)] * len(shape_names)
        else:
            order_str = str(order).strip()
            if ":" in order_str:
                ord_part, tot_part = order_str.split(":", 1)
                max_total_order = int(tot_part.strip())
                if max_total_order < 1:
                    raise ValueError(
                        f"InsituProbeModel max total order must be >= 1, got {max_total_order}"
                    )
            else:
                ord_part = order_str
            orders = [int(x.strip()) for x in ord_part.split(",") if x.strip()]
            if len(orders) == 1 and len(shape_names) > 1:
                orders = orders * len(shape_names)
        if len(orders) != len(shape_names):
            raise ValueError(
                f"InsituProbeModel got {len(orders)} orders {orders} for "
                f"{len(shape_names)} shape axes {shape_names}."
            )
        if any(o < 1 for o in orders):
            raise ValueError(f"InsituProbeModel orders must all be >= 1, got {orders}")
        self.orders = tuple(orders)
        self.max_total_order = max_total_order
        self.order = orders[0] if len(shape_names) == 1 else self.orders

        # Enumerate multi-index terms (k_0, ..., k_{D-1}) != (0, ..., 0),
        # ordered by (total_degree, ks) so lower degrees nest cleanly.
        terms = [
            ks
            for ks in itertools.product(*[range(o + 1) for o in orders])
            if any(k > 0 for k in ks)
            and (max_total_order is None or sum(ks) <= max_total_order)
        ]
        terms.sort(key=lambda ks: (sum(ks), ks))
        self.poly_terms = terms
        self.n_terms = len(terms)

        cell_names = _parse_axis_csv(cell_axes_csv)
        shape_name_set = set(shape_names)
        for name in cell_names:
            if name not in axis_by_name:
                raise ValueError(
                    f"Cell axis '{name}' not found in channel '{self.channel}'. "
                    f"Available: {list(axis_by_name.keys())}"
                )
            if name in shape_name_set:
                raise ValueError(
                    f"Axis '{name}' appears in both shape_axis and cell_axes."
                )
        self.cell_axis_names = set(cell_names)
        self.cell_axes = axes_in_channel_order(cell_names, channel_axes)

        if order_axes_csv is None:
            order_axes_csv = [cell_axes_csv]
        groupings = []
        group_specs = []
        for m in range(self.n_terms):
            csv = order_axes_csv[min(m, len(order_axes_csv) - 1)]
            tokens = _parse_axis_csv(csv)
            parsed = [_parse_group_token(tok) for tok in tokens]
            names = [ax_name for ax_name, _, _ in parsed]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) lists an axis more than once in '{csv}'."
                )
            bad = [n for n in names if n not in self.cell_axis_names]
            if bad:
                raise ValueError(
                    f"Term-{m+1} ({terms[m]}) axes {bad} are not in cell_axes "
                    f"'{cell_axes_csv}'. They must be a subset of cell_axes."
                )
            spec_by_name = {ax_name: (mode, edges) for ax_name, mode, edges in parsed}
            ordered_axes = axes_in_channel_order(names, channel_axes)
            term_spec = []
            for a in ordered_axes:
                mode, edges = spec_by_name[a.name]
                if mode is None:
                    term_spec.append((a, None, None, a.name, a.size))
                else:
                    lbl = f"abs{a.name}" if mode == "abs" else f"{a.name}bin"
                    term_spec.append((a, mode, edges, lbl, len(edges) - 1))
            groupings.append(names)
            group_specs.append(term_spec)
        self.order_axis_names = [set(g) for g in groupings]
        self.order_axes = [[entry[0] for entry in spec] for spec in group_specs]
        self.order_group_specs = group_specs
        self.n_order_groups = [
            int(np.prod([entry[4] for entry in spec])) for spec in group_specs
        ]

        if "@" in proc_spec:
            proc_spec_match, param_tag = proc_spec.split("@", 1)
            param_tag = param_tag.strip()
        else:
            proc_spec_match, param_tag = proc_spec, ""
        if proc_spec_match == "all":
            target_encoded = list(indata.procs)
        else:
            target_encoded = []
            for name in [p.strip() for p in proc_spec_match.split(",")]:
                encoded = name.encode() if isinstance(name, str) else name
                if encoded not in indata.procs:
                    raise ValueError(
                        f"Process '{name}' not found in tensor. "
                        f"Available: {[p.decode() if isinstance(p, bytes) else p for p in indata.procs]}"
                    )
                target_encoded.append(encoded)
        if len(set(target_encoded)) != len(target_encoded):
            raise ValueError(f"Process listed more than once in '{proc_spec}'.")
        self.proc_idxs = [
            int(np.where(indata.procs == p)[0][0]) for p in target_encoded
        ]

        cell_shape = [a.size for a in self.cell_axes]
        self.n_cell = int(np.prod(cell_shape))
        self.stride = self.n_cell + sum(self.n_order_groups)
        self.npou = len(self.proc_idxs) * self.stride

        names = []
        for proc_encoded in target_encoded:
            proc_name = (
                proc_encoded.decode()
                if isinstance(proc_encoded, bytes)
                else str(proc_encoded)
            )
            param_proc = f"{proc_name}_{param_tag}" if param_tag else proc_name
            if self.cell_axes:
                for idxs in itertools.product(*[range(s) for s in cell_shape]):
                    label = "_".join(
                        f"{a.name}{i}" for a, i in zip(self.cell_axes, idxs)
                    )
                    names.append(f"lnAmpl_{param_proc}_{label}".encode())
            else:
                names.append(f"lnAmpl_{param_proc}_global".encode())
            for m, ks in enumerate(self.poly_terms):
                term_tag = (
                    f"poly{ks[0]}"
                    if len(ks) == 1
                    else "poly" + "x".join(str(k) for k in ks)
                )
                spec = self.order_group_specs[m]
                if spec:
                    shp = [entry[4] for entry in spec]
                    for idxs in itertools.product(*[range(s) for s in shp]):
                        label = "_".join(
                            f"{entry[3]}{i}" for entry, i in zip(spec, idxs)
                        )
                        names.append(f"{term_tag}_{param_proc}_{label}".encode())
                else:
                    names.append(f"{term_tag}_{param_proc}_global".encode())
        self.params = np.array(names)

        # Build per-shape-axis 1D orthonormal bases on the reference channel
        ref_bases = {}
        overlaps = [0.0]
        for sname, max_o in zip(shape_names, orders):
            edges, lo, hi, basis, basis_coeffs = self._build_1d_basis(
                axis_by_name[sname], max_o, sname
            )
            ref_bases[sname] = (edges, lo, hi, basis, basis_coeffs)
            overlaps.extend(abs(float(v.mean())) for v in basis)
            n_pts = len(basis[0])
            for i in range(len(basis)):
                for j in range(i + 1, len(basis)):
                    overlaps.append(abs(float(basis[i] @ basis[j]) / n_pts))
        self.basis_max_overlap = max(overlaps)
        if len(shape_names) == 1:
            _, _, _, b0, c0 = ref_bases[shape_names[0]]
            self.basis_coeffs = c0
            self.p_k = [tf.constant(v, dtype=indata.dtype) for v in b0]
        else:
            self.basis_coeffs = {s: ref_bases[s][4] for s in shape_names}

        self.channel_plans = {}
        for ch in self.channels:
            ch_axes = indata.channel_info[ch]["axes"]
            ch_axis_by_name = {a.name: a for a in ch_axes}
            ch_1d = {}
            for sname in shape_names:
                if sname not in ch_axis_by_name:
                    raise ValueError(
                        f"Shape axis '{sname}' not found in channel '{ch}'. "
                        f"Available: {list(ch_axis_by_name.keys())}"
                    )
                ref_edges, lo, hi, ref_basis, ref_coeffs = ref_bases[sname]
                ch_shape_axis = ch_axis_by_name[sname]
                ch_edges = np.asarray(ch_shape_axis.edges, dtype=np.float64)
                n_ch_s = ch_shape_axis.size
                ones = np.ones(n_ch_s, dtype=np.float64)
                if ch == self.channel or (
                    ch_edges.shape == ref_edges.shape
                    and np.allclose(ch_edges, ref_edges, rtol=1e-6, atol=1e-9)
                ):
                    ch_1d[sname] = [ones, *ref_basis]
                else:
                    ch_centers = np.asarray(ch_shape_axis.centers, dtype=np.float64)
                    tol_shape = 1e-6 * max(1.0, abs(hi - lo))
                    if (
                        ch_centers.min() < lo - tol_shape
                        or ch_centers.max() > hi + tol_shape
                    ):
                        raise ValueError(
                            f"Shape axis '{sname}' in channel '{ch}' has bin centers "
                            f"[{ch_centers.min()}, {ch_centers.max()}] outside reference "
                            f"channel '{self.channel}' range [{lo}, {hi}]."
                        )
                    t_ch = 2.0 * (ch_centers - lo) / (hi - lo) - 1.0
                    ch_1d[sname] = [
                        ones,
                        *[np.polyval(c[::-1], t_ch) for c in ref_coeffs],
                    ]

            # Precompute tensor-product basis arrays reshaped onto ch_axes
            shape_reshape = [a.size if a.name in shape_name_set else 1 for a in ch_axes]
            p_reshaped = []
            for ks in self.poly_terms:
                # Start with scalar 1.0 in shape_reshape's rank and multiply each active axis
                prod_arr = np.ones(shape_reshape, dtype=np.float64)
                for sname, k_val in zip(shape_names, ks):
                    if k_val == 0:
                        continue
                    vec = ch_1d[sname][k_val]
                    v_shp = [a.size if a.name == sname else 1 for a in ch_axes]
                    prod_arr = prod_arr * vec.reshape(v_shp)
                p_reshaped.append(tf.constant(prod_arr, dtype=indata.dtype))

            self.channel_plans[ch] = {
                "full_shape": [a.size for a in ch_axes],
                "cell": self._build_group_plan(
                    [(a, None, None, a.name, a.size) for a in self.cell_axes],
                    ch,
                    ch_axes,
                    ch_axis_by_name,
                ),
                "orders": [
                    self._build_group_plan(
                        self.order_group_specs[m], ch, ch_axes, ch_axis_by_name
                    )
                    for m in range(self.n_terms)
                ],
                "p_reshaped": p_reshaped,
                "shape_reshape": shape_reshape,
            }

        ref_plan = self.channel_plans[self.channel]
        self.full_shape = ref_plan["full_shape"]
        self.cell_reshape = ref_plan["cell"]["broadcast_shape"]
        self.order_reshape = [p["broadcast_shape"] for p in ref_plan["orders"]]
        self.shape_reshape = ref_plan["shape_reshape"]
        if len(shape_names) > 1:
            self.p_k = ref_plan["p_reshaped"]

        # Background-shape parameters are not results: declared as model
        # nuisances (POUs) they are never blinded or squared. allowNegativeParam
        # only governs POIs, and a POU-only model does not vote on it in a
        # CompositeParamModel.
        self.npoi = 0
        self.allowNegativeParam = True
        self.is_linear = False
        self.xparamdefault = tf.zeros([self.npou], dtype=indata.dtype)

    def _build_group_plan(self, ref_group_specs, ch_name, ch_axes, ch_axis_by_name):
        if not ref_group_specs:
            return {
                "ref_shape": None,
                "gathers": [],
                "perm": None,
                "broadcast_shape": [1] * len(ch_axes),
            }
        ref_shape = [entry[4] for entry in ref_group_specs]
        gathers = []
        ch_pos = []
        ch_name_to_idx = {a.name: i for i, a in enumerate(ch_axes)}
        for d, (ax_ref, mode, edges, _, _) in enumerate(ref_group_specs):
            if ax_ref.name not in ch_axis_by_name:
                raise ValueError(
                    f"Axis '{ax_ref.name}' from reference channel '{self.channel}' "
                    f"not found in channel '{ch_name}'. "
                    f"Available: {list(ch_axis_by_name.keys())}"
                )
            ax_ch = ch_axis_by_name[ax_ref.name]
            if mode is None:
                gidx = _map_axis_to_ref(ax_ch, ax_ref, ch_name, self.channel)
            else:
                gidx = _map_axis_to_edges(ax_ch, edges, mode, ch_name)
            if gidx is not None:
                gathers.append((d, gidx))
            ch_pos.append(ch_name_to_idx[ax_ref.name])

        perm = list(np.argsort(ch_pos))
        if perm == list(range(len(perm))):
            perm = None

        group_names = {entry[0].name for entry in ref_group_specs}
        broadcast_shape = [a.size if a.name in group_names else 1 for a in ch_axes]
        return {
            "ref_shape": ref_shape,
            "gathers": gathers,
            "perm": perm,
            "broadcast_shape": broadcast_shape,
        }

    @staticmethod
    def _apply_group_plan(param_slice, plan):
        if not plan["gathers"] and plan["perm"] is None:
            return tf.reshape(param_slice, plan["broadcast_shape"])
        t = tf.reshape(param_slice, plan["ref_shape"])
        for axis, gidx in plan["gathers"]:
            t = tf.gather(t, gidx, axis=axis)
        if plan["perm"] is not None:
            t = tf.transpose(t, plan["perm"])
        return tf.reshape(t, plan["broadcast_shape"])

    def compute(self, param, full=False):
        rnorms = []
        for key, v in self.indata.channel_info.items():
            if v["masked"] and not full:
                continue
            nbins_channel = int(np.prod([a.size for a in v["axes"]]))
            irnorm = tf.ones(
                [nbins_channel, self.indata.nproc], dtype=self.indata.dtype
            )
            plan = self.channel_plans.get(key)
            if plan is not None:
                p_reshaped = plan["p_reshaped"]
                for i, proc_idx in enumerate(self.proc_idxs):
                    off = i * self.stride
                    a = self._apply_group_plan(
                        param[off : off + self.n_cell], plan["cell"]
                    )
                    expo = a
                    pos = off + self.n_cell
                    for m in range(self.n_terms):
                        n = self.n_order_groups[m]
                        cm = self._apply_group_plan(
                            param[pos : pos + n], plan["orders"][m]
                        )
                        expo = expo + cm * p_reshaped[m]
                        pos += n
                    scaling = tf.reshape(
                        tf.broadcast_to(tf.exp(expo), plan["full_shape"]), [-1, 1]
                    )
                    # select the column rather than adding (scaling - 1) * one-hot,
                    # which rounds a tiny scaling to 0 and puts inf * 0 = NaN
                    # into the other processes when exp() overflows
                    is_proc = tf.reshape(
                        tf.range(self.indata.nproc) == proc_idx, [1, -1]
                    )
                    irnorm = tf.where(is_proc, scaling, irnorm)
            rnorms.append(irnorm)
        return tf.concat(rnorms, axis=0)
