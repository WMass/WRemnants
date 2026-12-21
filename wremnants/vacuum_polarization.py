"""SCETlib's time-like continuum photon vacuum polarization for low-mass DY.

The exported amplitude ratio is normalized at the Z mass. The event weight
interpolates its tabulated square in the LHE dimuon mass Q. Applying this
photon rate factor to the whole DY rate uses photon dominance in the low-mass
continuum. The photon–Z interference would instead carry one amplitude factor
and the squared Z amplitude would be unchanged.
"""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wremnants.utilities import samples

DEFAULT_TABLE = (
    Path(__file__).resolve().parents[1]
    / "wremnants-data/data/TheoryCorrections"
    / "photon_vp_0p2to20000.csv"
)
REFERENCE_MASS_GEV = 91.1876


def applies_to_dataset(dataset_name):
    """Apply the continuum correction to registered low-mass (m < 50 GeV) dimuon DY."""
    return dataset_name in samples.zprocs_emu_minnlo and dataset_name.startswith(
        ("Zmumu0p2to2", "Zmumu2to10", "Zmumu10to50")
    )


@dataclass(frozen=True)
class PhotonVacuumPolarization:
    mass: np.ndarray
    pure_photon_weight: np.ndarray
    sha256: str

    def __call__(self, mass_gev):
        """Evaluate the continuum photon rate weight at scalar or array Q (GeV)."""
        q = np.asarray(mass_gev, dtype=float)
        if not np.all(np.isfinite(q) & (q >= self.mass[0]) & (q <= self.mass[-1])):
            raise ValueError(
                f"SCETlib vacuum polarization requires finite Q within "
                f"[{self.mass[0]:g}, {self.mass[-1]:g}] GeV"
            )
        return np.interp(q, self.mass, self.pure_photon_weight)

    def rdf_helper(self):
        """Construct the equivalent thread-safe C++ lookup for RDataFrame."""
        import ROOT

        header = Path(__file__).parent / "production/include/vacuumPolarization.hpp"
        if not ROOT.gInterpreter.Declare(f'#include "{header}"'):
            raise RuntimeError("Could not load the photon vacuum polarization helper")
        vector = ROOT.std.vector["double"]
        return ROOT.wrem.PhotonVacuumPolarization(
            vector(self.mass), vector(self.pure_photon_weight)
        )


def load_vacuum_polarization(filename=DEFAULT_TABLE):
    """Read a SCETlib photon lookup covering its fixed reference mass of 91.1876 GeV."""
    data = Path(filename).read_bytes()
    table = io.BytesIO(data)
    header = table.readline().strip()
    if header == b"version https://git-lfs.github.com/spec/v1":
        raise ValueError(
            f"{filename}: Git LFS pointer; fetch the CSV payload with git lfs pull"
        )
    if header != b"Q_GeV,amplitude_ratio,pure_photon_weight":
        raise ValueError(
            f"{filename}: expected the SCETlib photon vacuum polarization CSV header"
        )
    points = np.loadtxt(table, delimiter=",", ndmin=2)
    if points.shape[0] < 2 or points.shape[1] != 3:
        raise ValueError(
            f"{filename}: need at least two rows of Q, amplitude ratio and rate weight"
        )
    mass, amplitude, weight = points.T
    if not np.all(np.isfinite(points) & (points > 0)) or not np.all(np.diff(mass) > 0):
        raise ValueError(
            f"{filename}: expected finite positive values and strictly increasing Q"
        )
    if not np.allclose(weight, amplitude**2, rtol=2e-6, atol=0):
        raise ValueError(
            f"{filename}: pure_photon_weight does not equal amplitude_ratio squared"
        )
    if not mass[0] <= REFERENCE_MASS_GEV <= mass[-1]:
        raise ValueError(
            f"{filename}: table must cover the SCETlib reference mass {REFERENCE_MASS_GEV} GeV"
        )
    reference_weight = np.interp(REFERENCE_MASS_GEV, mass, weight)
    if not np.isclose(reference_weight, 1, rtol=0, atol=1e-6):
        raise ValueError(
            f"{filename}: expected unit rate weight at {REFERENCE_MASS_GEV} GeV, "
            f"found {reference_weight:g}"
        )
    # Contiguous arrays can be passed directly to PyROOT's vector constructor.
    mass = np.ascontiguousarray(mass)
    weight = np.ascontiguousarray(weight)
    mass.flags.writeable = weight.flags.writeable = False
    return PhotonVacuumPolarization(mass, weight, hashlib.sha256(data).hexdigest())
