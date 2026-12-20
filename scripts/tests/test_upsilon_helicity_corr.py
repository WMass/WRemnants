"""Unit and closure tests for the by-helicity unfolded Upsilon correction.

Run inside the WRemnants container after `source setup.sh`:
    python scripts/tests/test_upsilon_helicity_corr.py
"""

import json
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import ROOT

from wremnants.production import theory_corrections
from wremnants.utilities import common, samples

UNFOLDED_HDF5 = Path(
    os.environ.get(
        "UPSILON_UNFOLDED_HDF5",
        common.base_dir / ".upsilon_barrel/kalman_calibrated/barrel_observed.hdf5",
    )
)
SOURCE_JSON = Path(
    os.environ.get(
        "UPSILON_SOURCE_JSON",
        Path(common.data_dir) / "reweighting/upsilon_prefsr_2016postVFP.json",
    )
)
GENERATOR = "upsilonUnfoldedHelicity"


def cs_poly4(c, phi):
    s = math.sqrt(max(1.0 - c * c, 0.0))
    return np.array(
        [
            1.0 + c * c,
            0.5 * (1.0 - 3.0 * c * c),
            2.0 * c * s * math.cos(phi),
            0.5 * s * s * math.cos(2.0 * phi),
        ],
        dtype=float,
    )


def make_cs_vars(c, phi):
    cs = ROOT.wrem.CSVars()
    cs.costheta = c
    cs.sintheta = math.sqrt(max(1.0 - c * c, 0.0))
    cs.cosphi = math.cos(phi)
    cs.sinphi = math.sin(phi)
    return cs


class TestUpsilonHelicityCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = theory_corrections.load_corr_helpers(
            samples.upsilon_procs, [GENERATOR]
        )

    def load_closure_inputs(self):
        if not UNFOLDED_HDF5.is_file() or not SOURCE_JSON.is_file():
            self.skipTest(
                "Set UPSILON_UNFOLDED_HDF5 and UPSILON_SOURCE_JSON to the unfolding "
                "and reference inputs to run the closure tests"
            )
        with h5py.File(UNFOLDED_HDF5, "r") as f:
            self.H = f["helicity_pb"][:3].astype(float)
            self.cov_H = f["helicity_covariance_pb2"][:324, :324].astype(float)
        ref = json.loads(SOURCE_JSON.read_text())
        self.src = np.asarray(ref["unfiltered_source_pb"], dtype=float)
        self.cov_src = np.asarray(ref["source_covariance_pb2"], dtype=float)

    def test_exact_nominal_weight_closure(self):
        self.load_closure_inputs()
        pt_centers = [10.0, 21.0, 23.0, 25.0, 27.0, 30.0, 35.0, 43.0, 80.0]
        y_centers = [0.25, 0.90, 1.80]
        masses = [9.4604, 10.0234, 10.3551]
        angles = [(0.0, 0.0), (0.6, 0.7), (-0.8, -2.1), (0.35, 1.57)]

        for s_idx, proc in enumerate(samples.upsilon_procs):
            helper = self.helpers[proc][GENERATOR]
            for ip, pt in enumerate(pt_centers):
                for iy, absy in enumerate(y_centers):
                    h_vec = self.H[s_idx, ip, iy]
                    sigma = self.src[s_idx, ip, iy]
                    for c, phi in angles:
                        expected = 0.75 * float(np.dot(h_vec, cs_poly4(c, phi))) / sigma
                        got = float(
                            helper(
                                masses[s_idx], absy, pt, 0, make_cs_vars(c, phi), 1.0
                            )(0)
                        )
                        self.assertAlmostEqual(
                            got,
                            expected,
                            places=11,
                            msg=f"Mismatch for {proc} pt={pt} y={absy} c={c} phi={phi}",
                        )

    def test_exact_covariance_closure(self):
        self.load_closure_inputs()
        # Verify cross-resonance, cross-bin, cross-angle covariance reproduced by the
        # 324 orthogonal eigenmodes in vars[1:]
        inv_src = np.repeat((1.0 / self.src).ravel(), 4)
        cov_from_H = self.cov_H * np.outer(inv_src, inv_src)
        j_src = np.zeros((324, 81), dtype=float)
        for cell in range(81):
            s, p, y = np.unravel_index(cell, (3, 9, 3))
            j_src[4 * cell : 4 * (cell + 1), cell] = -self.H[s, p, y, :] / (
                self.src[s, p, y] ** 2
            )
        cov_r = cov_from_H + j_src @ self.cov_src @ j_src.T

        probes = [
            (0, 4, 0, 9.46, 0.3, 27.0, 0.4, 0.5),
            (1, 7, 1, 10.02, 0.9, 42.0, -0.5, 1.2),
            (2, 8, 2, 10.36, 1.7, 65.0, 0.7, -0.9),
        ]
        vecs = []
        grads = []
        for s_idx, ip, iy, m, y, pt, c, phi in probes:
            proc = samples.upsilon_procs[s_idx]
            helper = self.helpers[proc][GENERATOR]
            t = helper(m, y, pt, 0, make_cs_vars(c, phi), 1.0)
            nom = float(t(0))
            shifts = np.array([float(t(k + 1)) - nom for k in range(324)], dtype=float)
            vecs.append(shifts)
            g = np.zeros(324, dtype=float)
            offset = ((s_idx * 9 + ip) * 3 + iy) * 4
            g[offset : offset + 4] = 0.75 * cs_poly4(c, phi)
            grads.append(g)

        for i in range(len(probes)):
            for j in range(len(probes)):
                got_cov = float(np.dot(vecs[i], vecs[j]))
                exp_cov = float(grads[i] @ cov_r @ grads[j])
                self.assertAlmostEqual(
                    got_cov,
                    exp_cov,
                    places=10,
                    msg=f"Covariance mismatch for probe pair ({i}, {j})",
                )

    def test_out_of_domain_and_high_pt_overflow(self):
        cs = make_cs_vars(0.5, 0.9)
        for proc in samples.upsilon_procs:
            helper = self.helpers[proc][GENERATOR]
            # Out-of-domain |Y| >= 2.4 and invalid mass must return 1.0 for all vars
            for m, y, pt in [(-1.0, 0.5, 30.0), (9.46, 2.5, 30.0), (15.0, 0.5, 30.0)]:
                t = helper(m, y, pt, 0, cs, 2.5)
                for v in (0, 1, 10, 324):
                    self.assertAlmostEqual(float(t(v)), 2.5, places=12)
            # High-pT overflow (>= 13000 GeV) matches the [48, inf) bin
            t_hi = helper(9.46, 0.3, 100.0, 0, cs, 1.0)
            t_ov = helper(9.46, 0.3, 20000.0, 0, cs, 1.0)
            for v in (0, 1, 324):
                self.assertAlmostEqual(float(t_hi(v)), float(t_ov(v)), places=12)

    def test_dy_is_not_corrected(self):
        dy_helpers = theory_corrections.load_corr_helpers(
            ["Zmumu2to10_2016PostVFP", "Zmumu10to50_2016PostVFP"], [GENERATOR]
        )
        self.assertEqual(dy_helpers["Zmumu2to10_2016PostVFP"], {})
        self.assertEqual(dy_helpers["Zmumu10to50_2016PostVFP"], {})

    def test_upsilon_prefsr_rdf_cases(self):
        # Build 4 synthetic events for Y(1S) (pdgId = 553):
        # 0: direct status-1 decay
        # 1: PHOTOS FSR decay (status 746 pre-FSR + softer status 1 post-FSR)
        # 2: feed-down from chi_b1 (pdgId = 20553 -> 553 -> mu+ mu-)
        # 3: no Y(1S) decay (e.g. wrong state 100553 only) -> mass = -1 -> weight = 1
        m_y = 9.4604
        m_mu = 0.1056583745
        p_star = math.sqrt(m_y * m_y / 4.0 - m_mu * m_mu)
        # Parent at pT = 30 GeV, eta = 0.5, phi = 0 -> construct back-to-back muons in CM then boost
        parent_v = ROOT.Math.PtEtaPhiMVector(30.0, 0.5, 0.0, m_y)
        parent_p4 = ROOT.Math.PxPyPzEVector(parent_v)
        boost_to_lab = ROOT.Math.Boost(-parent_p4.BoostToCM())
        # Muons in CM at some angle
        mu_minus_cm = ROOT.Math.PxPyPzEVector(
            0.6 * p_star, 0.4 * p_star, math.sqrt(1 - 0.52) * p_star, m_y / 2.0
        )
        mu_plus_cm = ROOT.Math.PxPyPzEVector(
            -mu_minus_cm.X(), -mu_minus_cm.Y(), -mu_minus_cm.Z(), m_y / 2.0
        )
        mu_minus_lab = ROOT.Math.PtEtaPhiMVector(boost_to_lab(mu_minus_cm))
        mu_plus_lab = ROOT.Math.PtEtaPhiMVector(boost_to_lab(mu_plus_cm))

        # Event 1: post-FSR status-1 muons degraded by 10%, pre-FSR status-746 exact
        events = [
            # (pdgId, mother, pt, eta, phi, mass, status)
            (
                [553, -13, 13],
                [-1, 0, 0],
                [parent_v.Pt(), mu_plus_lab.Pt(), mu_minus_lab.Pt()],
                [parent_v.Eta(), mu_plus_lab.Eta(), mu_minus_lab.Eta()],
                [parent_v.Phi(), mu_plus_lab.Phi(), mu_minus_lab.Phi()],
                [m_y, m_mu, m_mu],
                [2, 1, 1],
            ),
            (
                [553, -13, 13, -13, 13],
                [-1, 0, 0, 0, 0],
                [
                    parent_v.Pt(),
                    mu_plus_lab.Pt(),
                    mu_minus_lab.Pt(),
                    0.9 * mu_plus_lab.Pt(),
                    0.9 * mu_minus_lab.Pt(),
                ],
                [
                    parent_v.Eta(),
                    mu_plus_lab.Eta(),
                    mu_minus_lab.Eta(),
                    mu_plus_lab.Eta(),
                    mu_minus_lab.Eta(),
                ],
                [
                    parent_v.Phi(),
                    mu_plus_lab.Phi(),
                    mu_minus_lab.Phi(),
                    mu_plus_lab.Phi(),
                    mu_minus_lab.Phi(),
                ],
                [m_y, m_mu, m_mu, m_mu, m_mu],
                [2, 746, 746, 1, 1],
            ),
            (
                [20553, 553, 22, -13, 13],
                [-1, 0, 0, 1, 1],
                [31.0, parent_v.Pt(), 1.0, mu_plus_lab.Pt(), mu_minus_lab.Pt()],
                [0.5, parent_v.Eta(), 0.5, mu_plus_lab.Eta(), mu_minus_lab.Eta()],
                [0.0, parent_v.Phi(), 0.0, mu_plus_lab.Phi(), mu_minus_lab.Phi()],
                [9.89, m_y, 0.0, m_mu, m_mu],
                [2, 2, 1, 1, 1],
            ),
            (
                [100553, -13, 13],
                [-1, 0, 0],
                [parent_v.Pt(), mu_plus_lab.Pt(), mu_minus_lab.Pt()],
                [parent_v.Eta(), mu_plus_lab.Eta(), mu_minus_lab.Eta()],
                [parent_v.Phi(), mu_plus_lab.Phi(), mu_minus_lab.Phi()],
                [10.0234, m_mu, m_mu],
                [2, 1, 1],
            ),
        ]

        def fmt_vec(rows, ctype):
            inner = ",".join("{" + ",".join(map(str, r)) + "}" for r in rows)
            return f"std::vector<ROOT::RVec<{ctype}>>{{{inner}}}[rdfentry_]"

        df = ROOT.RDataFrame(len(events))
        df = df.Define("GenPart_pdgId", fmt_vec([e[0] for e in events], "int"))
        df = df.Define(
            "GenPart_genPartIdxMother", fmt_vec([e[1] for e in events], "int")
        )
        df = df.Define("GenPart_pt", fmt_vec([e[2] for e in events], "float"))
        df = df.Define("GenPart_eta", fmt_vec([e[3] for e in events], "float"))
        df = df.Define("GenPart_phi", fmt_vec([e[4] for e in events], "float"))
        df = df.Define("GenPart_mass", fmt_vec([e[5] for e in events], "float"))
        df = df.Define("GenPart_status", fmt_vec([e[6] for e in events], "int"))
        df = df.Define(
            "GenPart_statusFlags",
            fmt_vec([[0] * len(e[0]) for e in events], "int"),
        )
        df = df.DefinePerSample("weight", "1.0")
        df = df.DefinePerSample("exp_weight", "1.0")

        args = SimpleNamespace(
            dyVacuumPolarization=None,
            pdfs=[],
            theoryCorr=["scetlib_dyturbo_CT18Z_N3p0LL_N2LO"],
            ewTheoryCorr=[],
            theoryCorrAltOnly=False,
            highptscales=False,
            altPdfOnlyCentral=False,
            upsilonCorr=GENERATOR,
        )
        proc = "Upsilon1SToMuMu_2016PostVFP"
        df = theory_corrections.define_theory_weights_and_corrs(
            df, proc, self.helpers, args
        )
        res = df.AsNumpy(
            ["massVgen", "ptVgen", "absYVgen", "theory_corr_weight", "nominal_weight"]
        )

        # Events 0, 1, 2 must have identical pre-FSR kinematics and identical weights
        for i in (1, 2):
            self.assertAlmostEqual(
                float(res["massVgen"][i]), float(res["massVgen"][0]), places=5
            )
            self.assertAlmostEqual(
                float(res["ptVgen"][i]), float(res["ptVgen"][0]), places=5
            )
            self.assertAlmostEqual(
                float(res["absYVgen"][i]), float(res["absYVgen"][0]), places=5
            )
            self.assertAlmostEqual(
                float(res["theory_corr_weight"][i]),
                float(res["theory_corr_weight"][0]),
                places=10,
            )
        # Event 0 weight must be non-trivial (~0.3-0.5 for Y1S at pT=30 GeV)
        self.assertGreater(float(res["theory_corr_weight"][0]), 0.1)
        self.assertLess(float(res["theory_corr_weight"][0]), 0.8)
        self.assertAlmostEqual(
            float(res["nominal_weight"][0]),
            float(res["theory_corr_weight"][0]),
            places=12,
        )
        # Event 3 has no Y(1S) decay -> massVgen == -1 -> exact weight 1.0
        self.assertEqual(float(res["massVgen"][3]), -1.0)
        self.assertAlmostEqual(float(res["theory_corr_weight"][3]), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
