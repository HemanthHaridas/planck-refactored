"""Analytic RHF, UHF and RKS Hessian references (docs/ANALYTIC_HESSIAN.md step 9,
docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.4).

PySCF's hessian.RHF, or hessian.UHF for scf_type uhf, on a Planck input, through input_utils (Planck's GBS
files, CODATA 2018 Bohr, cart=True for a Cartesian basis), as the 3N x 3N
matrix in Planck's atom-major order (row 3a+p, column 3b+q), Ha/Bohr^2.
With scf_ri_jk on, PySCF's df.hessian.rhf (mf.density_fit, defaults kept:
auxbasis_response = 2) with the auxiliary set read from Planck's GBS file
(docs/RI_JK_HESSIAN.md).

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
from pyscf import dft, scf
from pyscf.gto.basis import parse_gaussian

sys.path.insert(0, str(Path(__file__).resolve().parent))
from input_utils import build_molecule, grid_level, parse_bool, parse_input_file, planck_basis_file, pyscf_xc  # noqa: E402


def pyscf_hessian(input_path: Path) -> np.ndarray:
    spec = parse_input_file(input_path)
    mol = build_molecule(spec)
    uhf = spec["scf"].get("scf_type", "rhf").lower() == "uhf"
    if "dft" in spec:
        # RKS on Planck's default grid policy (PySCF's level grid, point for
        # point); PySCF's KS Hessian has no grid response, as Planck's
        # (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 2.2).
        mf = (dft.UKS if uhf else dft.RKS)(mol)
        mf.xc = pyscf_xc(spec["dft"])[0]
        mf.grids.level = grid_level(spec["dft"].get("grid", spec["dft"].get("grid_level")))
    else:
        mf = scf.UHF(mol) if uhf else scf.RHF(mol)
    if parse_bool(spec["scf"].get("scf_ri_jk", ".false.")):
        aux = str(planck_basis_file(spec["scf"]["mp2_ri_basis"]))
        mf = mf.density_fit(auxbasis={e: parse_gaussian.load(aux, e) for e in set(mol.elements)})
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9  # the default sqrt(conv_tol) is too loose for a reference
    mf.max_cycle = 200  # heavy-atom ECP cases sit at the 1e-12 energy noise floor for a while
    try:
        mf.kernel()
    except np.linalg.LinAlgError:
        # Near convergence PySCF's 8-vector DIIS matrix can break its eigh
        # (density-fitted water at conv_tol 1e-13); a 6-vector space does not.
        mf.diis_space = 6
        mf.kernel()
    if not mf.converged:
        raise RuntimeError("PySCF SCF did not converge")
    if uhf:
        # An open-shell reference must be the stable UHF minimum, or Planck and
        # PySCF may sit on different stationary points.
        mo, _, stable, _ = mf.stability(return_status=True)
        if not stable:
            raise RuntimeError("PySCF UHF reference is not stable")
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
