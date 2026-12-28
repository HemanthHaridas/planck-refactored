"""ROHF Hessian references (docs/ROHF_ANALYTIC_HESSIAN.md).

PySCF 2.15 has no ROHF Hessian, so the reference is a five-point central
difference (h = 1e-3 Bohr unless --step) of PySCF's analytic ROHF gradient
(grad.rohf), on a Planck input through input_utils (Planck's GBS, CODATA 2018
Bohr, cart following basis_type), init_guess '1e' (Planck's guess hcore),
every displaced SCF warm-started from the reference density. Atom-major 3N x
3N, Ha/Bohr^2, symmetrized.

    python rohf_hessian_references.py INPUT [--planck RESULTS_JSON] [--step H]

prints the matrix as JSON (rounded to 1e-10) and, with --planck, the largest
element difference against Planck's results-JSON "hessian". Run it at two
steps: their difference is the reference's own error.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import scf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from input_utils import build_molecule, parse_input_file  # noqa: E402


def gradient(mol, coords, dm0):
    m = mol.set_geom_(coords, unit="Bohr", inplace=False)
    mf = scf.ROHF(m)
    mf.init_guess = "1e"
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 300
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError("PySCF ROHF did not converge")
    return mf.nuc_grad_method().kernel().ravel(), mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--planck", type=Path)
    ap.add_argument("--step", type=float, default=1e-3)
    args = ap.parse_args()
    mol = build_molecule(parse_input_file(args.input))
    mol.symmetry = False
    mol.build()
    x0 = mol.atom_coords(unit="Bohr")
    _, mf0 = gradient(mol, x0, None)
    dm0, h = mf0.make_rdm1(), args.step
    n = 3 * mol.natm
    H = np.zeros((n, n))
    for y in range(n):
        g = {}
        for m in (-2, -1, 1, 2):
            x = x0.copy().ravel()
            x[y] += m * h
            g[m] = gradient(mol, x.reshape(-1, 3), dm0)[0]
        H[:, y] = (8 * (g[1] - g[-1]) - (g[2] - g[-2])) / (12 * h)
    asym = abs(H - H.T).max()
    H = 0.5 * (H + H.T)
    print(json.dumps(np.round(H, 10).tolist()))
    print(f"E = {mf0.e_tot:.10f}, max |H - H^T| before symmetrizing {asym:.2e}", file=sys.stderr)
    if args.planck:
        planck = json.load(open(args.planck))
        # The same ROHF solution, or the comparison means nothing.
        print(f"E_planck - E_pyscf = {planck['scf_total_energy'] - mf0.e_tot:.2e}", file=sys.stderr)
        P = np.array(planck["hessian"])
        print(f"max |H_planck - H_pyscf| = {abs(P - H).max():.3e}", file=sys.stderr)


if __name__ == "__main__":
    main()
