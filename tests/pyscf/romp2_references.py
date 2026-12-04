"""PySCF references for semicanonical ROHF-MP2 (docs/ROHF_CORRELATION_SCOPE.md step 2).

PySCF's mp.RMP2 on an ROHF object is romp2.ROMP2: UMP2 doubles on the
semicanonical orbitals (Knowles et al., CPL 186, 130 (1991)) plus the
second-order singles. (mp.UMP2 on an ROHF object is a different, non-
semicanonical number and is not the reference.) Planck's GBS, CODATA 2018
Bohr, cart following basis_type, input frame.
  tests/pyscf/.venv/bin/python tests/pyscf/romp2_references.py
"""
from pathlib import Path

from pyscf import mp, scf

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]

for path in sorted((ROOT / "tests/inputs/regression/rohf_correlation").glob("*romp2*.hfinp")):
    spec = parse_input_file(path)
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    mf = scf.ROHF(mol)
    mf.init_guess = "1e"  # Planck's guess hcore
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    assert mf.converged, path.stem
    frozen = spec["scf"].get("mp2_frozen")
    pt = mp.RMP2(mf, frozen=int(frozen) if frozen else None)
    assert type(pt).__name__ == "ROMP2", type(pt)
    pt.kernel()
    print(f"{path.stem:40s} E_ROHF {mf.e_tot:.10f}  e_corr {pt.e_corr:.10f}  "
          f"singles {pt.e_corr_singles:.10f}  E_tot {pt.e_tot:.10f}")
