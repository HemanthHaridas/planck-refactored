"""References for the ROHF stability gates (docs/KS_STABILITY.md, ROHF).

Lowest eigenvalue of PySCF's ROHF internal Hessian (newton_ah.gen_g_hop_rohf,
hop * 2 as rohf_internal applies it), built dense and divided by 4: Planck
reports the same scale as its RHF real-internal channel, which is
rohf_internal / 4 (on a closed shell the two coincide). Planck's GBS, CODATA
2018 Bohr, cart following basis_type, input frame, init_guess '1e' (Planck's
guess hcore), symmetry off.

The follow case starts from the H_core saddle. Each follow tries the lowest mode
and its negative (an eigenvector's sign is arbitrary) and keeps the lower energy,
until the solution is stable, as Planck does.
  tests/pyscf/.venv/bin/python tests/pyscf/rohf_stability_references.py
"""
from pathlib import Path

import numpy as np
from pyscf import scf
from pyscf.scf.stability import _rotate_mo
from pyscf.soscf import newton_ah

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests/inputs/regression/rohf_correlation"


def converge(mol, dm=None):
    mf = scf.ROHF(mol)
    mf.init_guess = "1e"
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 300
    mf.kernel(dm0=dm)
    assert mf.converged
    return mf


def lowest(mf):
    g, hop, _ = newton_ah.gen_g_hop_rohf(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)
    n = g.size
    H = np.array([hop(np.eye(n)[k]).real * 2 for k in range(n)])
    w, v = np.linalg.eigh(0.5 * (H + H.T))
    return w[0] / 4, v[:, 0]


def load(name):
    mol = build_molecule(parse_input_file(CASES / f"{name}.hfinp"))
    mol.symmetry = False
    mol.build()
    return mol


for name in ("water_cation_rohf_stability_631g", "water_cation_rohf_stability_spherical_631gd"):
    mf = converge(load(name))
    print(f"{name}: E = {mf.e_tot:.10f}  lambda = {lowest(mf)[0]:+.7f}")

name = "no2_rohf_stability_follow_sto3g"
mf = converge(load(name))
lam, mode = lowest(mf)
print(f"{name}: saddle E = {mf.e_tot:.10f}  lambda = {lam:+.7f}")
while lam < -1e-5:
    both = [converge(mf.mol, mf.make_rdm1(_rotate_mo(mf.mo_coeff, mf.mo_occ, sign * mode), mf.mo_occ))
            for sign in (1, -1)]
    print("  both ways: E =", *(f"{m.e_tot:.10f}" for m in both))
    mf = min(both, key=lambda m: m.e_tot)
    lam, mode = lowest(mf)
    print(f"  kept: E = {mf.e_tot:.10f}  lambda = {lam:+.8f}")
