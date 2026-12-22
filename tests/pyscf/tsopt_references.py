"""References for the transition-state gates (docs/IRC_SCOPE.md step 1).

For each tsopt input: PySCF + geomeTRIC (transition=True, GAU_TIGHT) from the
input's starting geometry, with Planck's GBS file and Bohr (and, for a
%begin_dft input, its functional and grid level); then the PySCF analytic
Hessian's frequencies at the TS it finds.
  tests/pyscf/.venv/bin/python tests/pyscf/tsopt_references.py
"""
import pathlib
import sys

import numpy as np
from pyscf import dft, scf
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from input_utils import BOHR_ANGSTROM, build_molecule, grid_level, parse_input_file, pyscf_xc  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = ["tests/inputs/regression/geometry/hcn_hnc_tsopt_631gd.hfinp",
         "tests/inputs/regression/geometry/vinyl_alcohol_13shift_tsopt_321g.hfinp",
         "tests/inputs/regression/dft/vinyl_alcohol_13shift_b3lyp_tsopt_321g.hfinp"]

for case in CASES:
    spec = parse_input_file(ROOT / case)
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    dft_section = spec.get("dft")

    def solver(m):
        if not dft_section:
            mf = scf.RHF(m)
        else:
            mf = dft.RKS(m)
            mf.xc = pyscf_xc(dft_section)[0]
            mf.grids.level = grid_level(dft_section.get("grid", dft_section.get("grid_level")))
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        return mf

    ts = optimize(solver(mol), transition=True, convergence_set="GAU_TIGHT", maxsteps=100)
    mf = solver(ts).run()
    freq = thermo.harmonic_analysis(ts, mf.Hessian().kernel())["freq_wavenumber"]
    imaginary = [f for f in freq if np.iscomplexobj(f) and abs(f.imag) > 1e-6]
    print(case)
    print(f"  E_TS = {mf.e_tot:.10f} Eh")
    labels = [f"{f.imag:.2f}i" if np.iscomplexobj(f) and abs(f.imag) > 1e-6 else f"{np.real(f):.2f}" for f in freq]
    print("  frequencies / cm-1:", ", ".join(labels))
    print(f"  imaginary modes: {len(imaginary)}")
    for symbol, r in zip([mol.atom_symbol(i) for i in range(mol.natm)], ts.atom_coords() * BOHR_ANGSTROM):
        print(f"  {symbol} {r[0]:14.8f} {r[1]:14.8f} {r[2]:14.8f}")
