"""PySCF references for ROHF-UCCSD in the determinant-space solver.

PySCF's cc.UCCSD on an ROHF object runs UCCSD on the ROHF orbitals, which
have f_ov != 0; so does Planck (the common orbitals in both spin channels).
Planck's GBS, CODATA 2018 Bohr, cart following basis_type, input frame.
  tests/pyscf/.venv/bin/python tests/pyscf/rohf_uccsd_references.py
"""
from pathlib import Path

from pyscf import cc, scf

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]

for path in sorted((ROOT / "tests/inputs/regression/rohf_correlation").glob("*rohf_uccsd*.hfinp")):
    spec = parse_input_file(path)
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    mf = scf.ROHF(mol)
    mf.init_guess = "1e" if spec["scf"].get("guess") == "hcore" else "minao"
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    assert mf.converged, path.stem
    mycc = cc.UCCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-12, 1e-10
    mycc.max_cycle = 500
    mycc.kernel()
    assert mycc.converged, path.stem
    print(f"{path.stem:32s} E_ROHF {mf.e_tot:.10f}  e_corr {mycc.e_corr:.10f}  E_tot {mycc.e_tot:.10f}")
