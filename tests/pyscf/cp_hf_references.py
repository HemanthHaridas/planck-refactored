"""References for the hartree-fock counterpoise gates (docs/HF_COUNTERPOISE_SCOPE.md).

The five Boys-Bernardi energies of tests/inputs/regression/bsse/*.hfinp with
Planck's GBS files and its Bohr, the method read from the input, then BSSE and
the CP interaction. A correlated input adds a second line with the SCF part of
each (docs/HF_COUNTERPOISE_SCOPE.md step 3). `frozen a b` freezes a + b core
orbitals in the dimer and each fragment's own count in its monomers.
  tests/pyscf/.venv/bin/python tests/pyscf/cp_hf_references.py
"""
import pathlib
import re
import sys

from pyscf import cc, fci, gto, mp, scf
from pyscf.gto.basis import parse_gaussian

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = ROOT / "tests/inputs/regression/bsse"
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)


def total_energy(mol, reference, method, frozen=0):
    """(total energy, SCF energy) of the method on mol."""
    mf = (scf.UHF if reference == "uhf" else scf.RHF)(mol)
    mf.init_guess = "hcore"
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-8, 200
    mf.kernel()
    assert mf.converged
    if reference == "uhf":  # the references must be minima, not saddles
        assert mf.stability(return_status=True)[2], "UHF solution is unstable"
    if method is None:
        return mf.e_tot, mf.e_tot
    if method in ("rmp2", "ump2"):
        return mf.e_tot + mp.MP2(mf, frozen=frozen or None).run().e_corr, mf.e_tot
    if method == "ccsd(t)":
        solver = cc.CCSD(mf)
        solver.conv_tol, solver.conv_tol_normt = 1e-11, 1e-9
        solver.run()
        return solver.e_tot + solver.ccsd_t(), mf.e_tot
    if method == "fci":
        solver = fci.FCI(mf)
        solver.conv_tol = 1e-12
        return solver.kernel()[0], mf.e_tot
    raise ValueError(method)


for path in sorted(CASES.glob("*.hfinp")):
    text = re.sub(r"#.*", "", path.read_text())
    field = lambda key, default=None: (m.group(1) if (m := re.search(rf"^\s*{key}\s+(\S+)", text, re.M)) else default)
    rows = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, multiplicity = map(int, rows[1].split())
    atoms = [(r.split()[0], " ".join(r.split()[1:4])) for r in rows[2:]]
    A, B = ([int(i) - 1 for i in f.split()] for f in re.findall(r"^\s*fragment\s+(.+)$", text, re.M))
    charges = [int(x) for x in re.search(r"^\s*charge\s+(\S+)\s+(\S+)", text, re.M).groups()]
    mults = [int(x) for x in re.search(r"^\s*multiplicity\s+(\S+)\s+(\S+)", text, re.M).groups()]
    basis = {e: parse_gaussian.load(str(ROOT / "basis-sets" / field("basis").lower()), e) for e, _ in atoms}

    frozen = [int(x) for x in re.search(r"^\s*frozen\s+(\S+)\s+(\S+)", text, re.M).groups()] \
        if re.search(r"^\s*frozen\s", text, re.M) else [0, 0]

    def energy(real, ghost, q, m, n_frozen):
        spec = [f"{atoms[i][0]} {atoms[i][1]}" for i in real] + [f"ghost-{atoms[i][0]} {atoms[i][1]}" for i in ghost]
        mol = gto.M(atom="\n".join(spec), unit=BOHR_ANGSTROM, cart=field("basis_type") != "spherical",
                    basis=basis, charge=q, spin=m - 1, verbose=0)
        return total_energy(mol, field("scf_type"), field("correlation"), n_frozen)

    runs = [energy(A + B, [], charge, multiplicity, sum(frozen)),
            energy(A, [], charges[0], mults[0], frozen[0]), energy(B, [], charges[1], mults[1], frozen[1]),
            energy(A, B, charges[0], mults[0], frozen[0]), energy(B, A, charges[1], mults[1], frozen[1])]
    for part, label in ((0, ""), (1, "  SCF part:")):
        if part and all(t == s for t, s in runs):
            break
        ab, a, b, ag, bg = (r[part] for r in runs)
        print(f"{label or path.stem} {ab:.10f} {a:.10f} {b:.10f} {ag:.10f} {bg:.10f} {ag - a + bg - b:.10f} "
              f"{ab - ag - bg:.10f} {ab - a - b:.10f}")
    sys.stdout.flush()
