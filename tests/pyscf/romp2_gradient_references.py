"""References for the ROMP2 gradient gates (docs/ROHF_CORRELATION_SCOPE.md step 2b).

PySCF has no ROMP2 gradient (romp2.ROMP2.nuc_grad_method raises
NotImplementedError), so the reference is a fourth-order central FD of
PySCF's ROMP2 ENERGY (mp.RMP2 on ROHF = romp2.ROMP2, semicanonical, singles
included), h = 0.005 Angstrom, every component. Planck's GBS, CODATA 2018
Bohr, cart following basis_type, input frame, init_guess '1e' (Planck's
guess hcore). The ROHF reference is checked to be internally stable.
  tests/pyscf/.venv/bin/python tests/pyscf/romp2_gradient_references.py
"""
from pathlib import Path

import numpy as np
from pyscf import mp, scf

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests/inputs/regression/rohf_correlation"
BOHR_ANGSTROM = 0.529177210903
STEP = 0.005 / BOHR_ANGSTROM  # Bohr


def romp2(mol, check_stability=False):
    mf = scf.ROHF(mol)
    mf.init_guess = "1e"
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    assert mf.converged
    if check_stability:
        stable = mf.stability(internal=True, external=False, return_status=True)[2]
        assert stable, "ROHF reference is not internally stable"
    pt = mp.RMP2(mf)
    assert type(pt).__name__ == "ROMP2", type(pt)
    pt.kernel()
    return mf, pt


def load(path):
    mol = build_molecule(parse_input_file(path))
    mol.symmetry = False
    mol.build()
    return mol


def fd_gradient(mol):
    """Fourth-order central FD of the ROMP2 energy, Ha/Bohr."""
    x0 = mol.atom_coords()  # Bohr
    fd = np.zeros_like(x0)
    for a in range(mol.natm):
        for k in range(3):
            e = {}
            for m in (-2, -1, 1, 2):
                x = x0.copy()
                x[a, k] += m * STEP
                e[m] = romp2(mol.set_geom_(x, unit="Bohr", inplace=False))[1].e_tot
            fd[a, k] = (8 * (e[1] - e[-1]) - (e[2] - e[-2])) / (12 * STEP)
    return fd


def run(path):
    mol = load(path)
    mf, pt = romp2(mol, check_stability=True)
    fd = fd_gradient(mol)
    print(f"{path.stem}: E(ROHF) = {mf.e_tot:.10f}  E(ROMP2) = {pt.e_tot:.10f}")
    print("  energy FD (reference):")
    for row in fd:
        print("   [" + ", ".join(f"{v:.10f}" for v in row) + "],")


if __name__ == "__main__":
    for p in sorted(CASES.glob("*romp2*_gradient_631gd.hfinp")):
        run(p)
