"""Book the inverted W selection's mass spectrum alongside its fit templates."""

import hist


class LowMassDimuonTemplates:
    """Forward RDF operations and book a second observable on each template's own node.

    This shares selections, shifted columns, scalar/tensor weights and MC-stat
    folds without adding a 60-bin dimension to the full eta-by-pt fit.
    """

    mass_axis = hist.axis.Regular(
        60,
        0,
        12,
        name="mllCompanion",
        label=r"$m_{\mu\mu}$ [GeV]",
        underflow=False,
        overflow=False,
    )

    def __init__(self, df, results, pt_axis, abcd_axes):
        self.df = df
        self.results = results
        self.pt_axis = pt_axis
        self.abcd_axes = abcd_axes

    def __getattr__(self, name):
        method = getattr(self.df, name)
        if name in ("Define", "DefinePerSample", "Redefine", "Alias", "Filter"):

            def branch(*args, **kwargs):
                return type(self)(
                    method(*args, **kwargs), self.results, self.pt_axis, self.abcd_axes
                )

            return branch
        return method

    def HistoBoost(self, name, axes, cols, **kwargs):
        nominal = self.df.HistoBoost(name, axes, cols, **kwargs)
        # Only mirror W fit templates, using their configured ABCD binning.
        names = [axis.name for axis in axes]
        if (
            names[:3] != ["eta", "pt", "charge"]
            or not all(axis in axes for axis in self.abcd_axes)
            or name in ("nominal_withUt", "nominal_withUtAngleCosine")
        ):
            return nominal

        df = self.df
        eta, pt = cols[:2]
        mass = "lowMassDimuonMass"
        if (eta, pt) != ("goodMuons_eta0", "goodMuons_pt0"):
            # For a shifted tag reuse the nominally selected KF companion.
            phi = "goodMuons_phi0"
            if "_eta0_gen" in eta:
                phi = eta.split("_eta0_gen")[0] + "_genPhi[0]"
            mass = "lowMassDimuonMass_shifted"
            df = df.Define(
                mass,
                f"wrem::lowMassDimuonPairMass({pt}, {eta}, {phi}, "
                "Muon_pt[lowMassDimuonPair.second], Muon_eta[lowMassDimuonPair.second], "
                "Muon_phi[lowMassDimuonPair.second], Muon_mass[lowMassDimuonPair.second])",
            )
        # eta is integrated out. Apply its original template acceptance even
        # when the configured eta range is tighter than the event selection.
        df = df.Filter(f"{eta} >= {axes[0].edges[0]} && {eta} < {axes[0].edges[-1]}")

        # The coarse tag-pT axis supports the standard fake-rate selectors.
        # Keep additional axes (e.g. gen bins or folds) and scalar/tensor weights.
        mass_axes = [self.mass_axis, self.pt_axis, *axes[3:]]
        mass_cols = [mass, pt, *cols[3:]]
        suffix = name.removeprefix("nominal_")
        mass_name = "lowMassDimuon" if name == "nominal" else f"lowMassDimuon_{suffix}"
        self.results.append(df.HistoBoost(mass_name, mass_axes, mass_cols, **kwargs))
        return nominal
