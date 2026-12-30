"""PySCF references for generated UCC on an ROHF reference
(docs/ROHF_CC_GENERATED_SCOPE.md step 1).

- `*_uccsd_gen_*`: cc.UCCSD on the ROHF object, which runs on the ROHF
  orbitals with f_ov != 0, as Planck does.
- `*_ucc3_*`, `*_ucc4_*`: CC at full excitation rank is FCI, whatever the
  reference, so the reference is fci.FCI.
- `*_density_*`: PySCF's own lambda and make_rdm1 (unrelaxed), printed as
  Planck logs them (tests/pyscf/cc_lambda_references.py ucc_density).

Planck's GBS, CODATA 2018 Bohr, cart following basis_type, input frame.
  tests/pyscf/.venv/bin/python tests/pyscf/rohf_ucc_generated_references.py
"""
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import cc, fci, scf
from pyscf.cc import uccsd_rdm

from input_utils import build_molecule, parse_input_file

ROOT = Path(__file__).resolve().parents[2]
rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))  # noqa: E731

paths = sorted((ROOT / "tests/inputs/regression/rohf_correlation").glob("*_rohf_ucc*.hfinp"))
for path in [p for p in paths if any(k in p.name for k in ("_uccsd_gen", "_ucc3_", "_ucc4_"))]:
    spec = parse_input_file(path)
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    mf = scf.ROHF(mol)
    mf.init_guess = "1e"  # Planck's guess hcore
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    assert mf.converged, path.stem
    head = f"{path.stem:44s} E_ROHF {mf.e_tot:.10f}"
    if "_ucc3_" in path.name or "_ucc4_" in path.name:
        e_fci = fci.FCI(mf).kernel()[0]
        print(f"{head}  E_FCI {e_fci:.10f}  e_corr {e_fci - mf.e_tot:.10f}")
        continue
    mycc = cc.UCCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = 1e-13, 1e-11, 500
    mycc.kernel()
    assert mycc.converged, path.stem
    print(f"{head}  e_corr {mycc.e_corr:.10f}  E_tot {mycc.e_tot:.10f}")
    if "density" not in path.name:
        continue
    l1, l2 = mycc.solve_lambda()
    Ds = uccsd_rdm.make_rdm1(mycc, mycc.t1, mycc.t2, l1, l2)
    for s, D, no in zip("ab", Ds, mycc.nocc):
        D = 0.5 * (D + D.T)
        print(f"  rms D_oo_{s} {rms(D[:no, :no]):.10e}  rms D_ov_{s} {rms(D[:no, no:]):.10e}  "
              f"rms D_vv_{s} {rms(D[no:, no:]):.10e}  trace_{s} {np.trace(D):.10f}")
        print("  natural occupations_" + s + " " +
              " ".join(f"{x:.10f}" for x in np.linalg.eigvalsh(D)[::-1][:4]))
    C = mycc.mo_coeff  # ROHF: the same orbitals in both channels
    P = sum(Cs @ (0.5 * (D + D.T)) @ Cs.T for Cs, D in zip(C, Ds))
    mu = mol.atom_charges() @ mol.atom_coords() - np.einsum("xpq,pq->x", mol.intor("int1e_r"), P)
    S = mol.intor("int1e_ovlp")
    n = scipy.linalg.eigh(S @ P @ S, S, eigvals_only=True)[::-1]
    print(f"  dipole x {mu[0]:.10f} y {mu[1]:.10f} z {mu[2]:.10f} norm {np.linalg.norm(mu):.10f}")
    print("  total natural occupations " + " ".join(f"{x:.10f}" for x in n[:4]))
