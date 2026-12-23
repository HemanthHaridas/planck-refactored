"""Analytic RHF, UHF, RKS and UKS Hessian references (docs/ANALYTIC_HESSIAN.md step 9,
docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md steps 1.4, 2.2 and 3).

PySCF's hessian.RHF, or hessian.UHF for scf_type uhf, on a Planck input, through input_utils (Planck's GBS
files, CODATA 2018 Bohr, cart=True for a Cartesian basis), as the 3N x 3N
matrix in Planck's atom-major order (row 3a+p, column 3b+q), Ha/Bohr^2.
With scf_ri_jk on, PySCF's df.hessian.rhf (mf.density_fit, defaults kept:
auxbasis_response = 2) with the auxiliary set read from Planck's GBS file
(docs/RI_JK_HESSIAN.md).

    python analytic_hessian_references.py INPUT [--planck RESULTS_JSON] [--ir]

prints the matrix as JSON (rounded to 1e-10, the pin format of
regression_cases.json "matrix" checks), and with --planck the largest
element difference against Planck's results-JSON "hessian".

--ir also prints the IR intensities (km/mol) of that Hessian, with dipole
derivatives by five-point differences (h = 1e-3 Bohr) of PySCF's dipole
(origin 0) on the reference geometry's grid held fixed, as the analytic
Hessian treats it (no grid response), and Planck's masses and Eckart
analysis (vibrational_spectrum_references.py). Its SCFs run at
conv_tol_grad 1e-11: at 1e-9 the five-point derivatives drift as 1/h.

--add-hessian FILE adds a 3N x 3N matrix (JSON, Eh/Bohr^2, atom-major) before
the comparison and the IR analysis: the D3 block from d3_hessian_references.py,
which PySCF's hessian.RKS does not include. Dispersion has no dipole, so the
dipole derivatives are unchanged.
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


def pyscf_hessian(input_path: Path, ir: bool = False, extra=None):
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
    mf.conv_tol_grad = 1e-11 if ir else 1e-9  # the default sqrt(conv_tol) is too loose for a reference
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
    H = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    if extra is not None:
        H = H + extra
    return (H, ir_intensities(mf, H)) if ir else H


def ir_intensities(mf, H, step=1e-3):
    from vibrational_spectrum_references import IR_KM_MOL, MASS, eckart_vib_basis

    mol = mf.mol
    x0 = mol.atom_coords()  # Bohr
    grids = getattr(mf, "grids", None)
    fixed = (grids.coords.copy(), grids.weights.copy()) if grids is not None else None
    dm0 = mf.make_rdm1()
    D = np.zeros((3, x0.size))
    for j in range(x0.size):
        mu = []
        for k in (-2, -1, 1, 2):
            x = x0.copy()
            x[j // 3, j % 3] += k * step
            m2 = mf.copy()
            m2.reset(mol.set_geom_(x, unit="Bohr", inplace=False))
            if fixed is not None:  # the grid held in space, every AO screened in
                m2.grids.coords, m2.grids.weights = fixed[0].copy(), fixed[1].copy()
                m2.grids.non0tab = None
            m2.kernel(dm0=dm0)
            if not m2.converged:
                raise RuntimeError("PySCF displaced SCF did not converge")
            mu.append(m2.dip_moment(unit="AU", verbose=0))
        D[:, j] = (mu[0] - 8 * mu[1] + 8 * mu[2] - mu[3]) / (12 * step)
    m = np.array([MASS[e] for e in mol.elements])
    mvec = np.repeat(m, 3)
    Q = eckart_vib_basis(x0, m)
    _, v = np.linalg.eigh(Q.T @ (0.5 * (H + H.T) / np.sqrt(np.outer(mvec, mvec))) @ Q)
    dmudQ = D @ (Q @ v / np.sqrt(mvec)[:, None])
    return [IR_KM_MOL * float(np.sum(dmudQ[:, k] ** 2)) for k in range(dmudQ.shape[1])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--planck", type=Path, help="Planck --json results file to compare")
    ap.add_argument("--ir", action="store_true", help="also the IR intensities, km/mol")
    ap.add_argument("--add-hessian", type=Path, help="JSON 3N x 3N block added before comparing (the D3 term)")
    args = ap.parse_args()
    extra = np.array(json.loads(args.add_hessian.read_text())) if args.add_hessian else None
    h = pyscf_hessian(args.input, args.ir, extra)
    if args.ir:
        h, ir = h
    print(json.dumps([[round(float(v), 10) for v in row] for row in h]))
    if args.ir:
        print("IR (km/mol):", json.dumps([round(v, 6) for v in ir]))
    if args.planck:
        planck = np.array(json.loads(args.planck.read_text())["hessian"])
        diff = np.abs(planck - h)
        print(f"max |Planck - PySCF| = {diff.max():.3e} Ha/Bohr^2 (max |H| {np.abs(h).max():.3e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
