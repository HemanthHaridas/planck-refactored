"""Analytic RHF Hessian references (docs/ANALYTIC_HESSIAN.md step 9).

PySCF's hessian.RHF on a Planck input, through input_utils (Planck's GBS
files, CODATA 2018 Bohr, cart=True for a Cartesian basis), as the 3N x 3N
matrix in Planck's atom-major order (row 3a+p, column 3b+q), Ha/Bohr^2.

    python analytic_hessian_references.py INPUT [--planck RESULTS_JSON]

prints the matrix as JSON (rounded to 1e-10, the pin format of
regression_cases.json "matrix" checks), and with --planck the largest
element difference against Planck's results-JSON "hessian".
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import scf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from input_utils import build_molecule, parse_input_file  # noqa: E402


def pyscf_hessian(input_path: Path) -> np.ndarray:
    mol = build_molecule(parse_input_file(input_path))
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9  # the default sqrt(conv_tol) is too loose for a reference
    mf.max_cycle = 200  # heavy-atom ECP cases sit at the 1e-12 energy noise floor for a while
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PySCF RHF did not converge")
    hobj = mf.Hessian()
    hobj.conv_tol = 1e-12  # CPHF
    h = hobj.kernel()  # (natm, natm, 3, 3)
    n = mol.natm
    return h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--planck", type=Path, help="Planck --json results file to compare")
    args = ap.parse_args()
    h = pyscf_hessian(args.input)
    print(json.dumps([[round(float(v), 10) for v in row] for row in h]))
    if args.planck:
        planck = np.array(json.loads(args.planck.read_text())["hessian"])
        diff = np.abs(planck - h)
        print(f"max |Planck - PySCF| = {diff.max():.3e} Ha/Bohr^2 (max |H| {np.abs(h).max():.3e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
