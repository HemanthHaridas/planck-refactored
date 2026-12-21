"""References for the transition-state gates (docs/IRC_SCOPE.md step 1).

For each tsopt input: PySCF + geomeTRIC (transition=True, GAU_TIGHT) from the
input's starting geometry, with Planck's GBS file and Bohr; then the PySCF
analytic Hessian's frequencies at the TS it finds.
  tests/pyscf/.venv/bin/python tests/pyscf/tsopt_references.py
"""
import pathlib
import re

import numpy as np
from pyscf import gto, scf
from pyscf.geomopt.geometric_solver import optimize
from pyscf.gto.basis import parse_gaussian
from pyscf.hessian import thermo

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = ["tests/inputs/regression/geometry/hcn_hnc_tsopt_631gd.hfinp",
         "tests/inputs/regression/geometry/vinyl_alcohol_13shift_tsopt_321g.hfinp"]
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)

for case in CASES:
    text = re.sub(r"#.*", "", (ROOT / case).read_text())
    field = lambda key: re.search(rf"^\s*{key}\s+(\S+)", text, re.M).group(1)
    rows = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, multiplicity = map(int, rows[1].split())
    atoms = [(r.split()[0], [float(v) for v in r.split()[1:4]]) for r in rows[2:]]
    basis = {e: parse_gaussian.load(str(ROOT / "basis-sets" / field("basis").lower()), e) for e, _ in atoms}
    mol = gto.M(atom=[(e, [c / BOHR_ANGSTROM for c in xyz]) for e, xyz in atoms], unit="Bohr",
                cart=field("basis_type") != "spherical", basis=basis, charge=charge,
                spin=multiplicity - 1, verbose=0)

    def solver(m):
        mf = scf.RHF(m)
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
        return mf

    ts = optimize(solver(mol), transition=True, convergence_set="GAU_TIGHT", maxsteps=100)
    mf = solver(ts).run()
    freq = thermo.harmonic_analysis(ts, mf.Hessian().kernel())["freq_wavenumber"]
    imaginary = [f for f in freq if np.iscomplexobj(f) and abs(f.imag) > 1e-6]
    xyz = ts.atom_coords() * BOHR_ANGSTROM
    print(case)
    print(f"  E_TS = {mf.e_tot:.10f} Eh")
    print("  frequencies / cm-1:", ", ".join(f"{f.imag:.2f}i" if np.iscomplexobj(f) and abs(f.imag) > 1e-6
                                            else f"{np.real(f):.2f}" for f in freq))
    print(f"  imaginary modes: {len(imaginary)}")
    for (e, _), r in zip(atoms, xyz):
        print(f"  {e} {r[0]:14.8f} {r[1]:14.8f} {r[2]:14.8f}")
