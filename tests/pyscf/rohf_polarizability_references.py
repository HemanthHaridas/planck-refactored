"""References for the ROHF static polarizability gates.

PySCF has no ROHF polarizability, so the reference is a five-point central
difference of PySCF's analytic ROHF electronic dipole, mu_k = -tr(P r_k), in
a finite field: H_core + sum_l F_l r_l, Planck's field convention
(docs/IR_RAMAN_SPECTRA.md step 1); alpha_kl = d mu_k / d F_l. ROHF is
variational, so its dipole is the exact -dE/dF. Planck's GBS, CODATA 2018
Bohr, cart following basis_type, input frame, init_guess '1e' (Planck's
guess hcore), origin at 0 (alpha does not depend on it).
  tests/pyscf/.venv/bin/python tests/pyscf/rohf_polarizability_references.py
"""
from pathlib import Path

import numpy as np
from pyscf import scf

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests/inputs/regression/rohf_correlation"
H = 2e-3  # a.u. of field


def dipole(mol, field, dm0=None):
    r = mol.intor("int1e_r")
    mf = scf.ROHF(mol)
    h1 = mf.get_hcore() + np.einsum("x,xij->ij", field, r)
    mf.get_hcore = lambda *args: h1
    mf.init_guess = "1e"
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 300
    mf.kernel(dm0=dm0)
    assert mf.converged
    P = mf.make_rdm1().sum(axis=0)
    return -np.einsum("xij,ji->x", r, P), mf


def run(name):
    mol = build_molecule(parse_input_file(CASES / f"{name}.hfinp"))
    mol.symmetry = False
    mol.build()
    _, mf0 = dipole(mol, np.zeros(3))
    dm0 = mf0.make_rdm1()
    alpha = np.zeros((3, 3))
    for l in range(3):
        mu = {}
        for m in (-2, -1, 1, 2):
            f = np.zeros(3)
            f[l] = m * H
            mu[m] = dipole(mol, f, dm0)[0]
        alpha[:, l] = (8 * (mu[1] - mu[-1]) - (mu[2] - mu[-2])) / (12 * H)
    alpha = 0.5 * (alpha + alpha.T)
    iso = np.trace(alpha) / 3
    d = np.diag(alpha)
    aniso = np.sqrt(0.5 * ((d[0] - d[1]) ** 2 + (d[1] - d[2]) ** 2 + (d[2] - d[0]) ** 2
                           + 6 * (alpha[0, 1] ** 2 + alpha[1, 2] ** 2 + alpha[0, 2] ** 2)))
    print(f"{name}: E = {mf0.e_tot:.10f}")
    for row in alpha:
        print("  " + " ".join(f"{v:16.8f}" for v in row))
    print(f"  isotropic {iso:.8f}  anisotropy {aniso:.8f}")


for name in ("water_cation_rohf_polarizability_631g", "water_cation_rohf_polarizability_spherical_631gd"):
    run(name)
