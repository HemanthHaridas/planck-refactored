"""References for the DFT counterpoise gates (docs/DFT_COUNTERPOISE.md §1).

The five Boys-Bernardi energies for tests/inputs/regression/dft/*_cp_*.hfinp
(D3 inputs excluded: their gate is that BSSE does not change), each a PySCF KS
single point from an hcore guess, as Planck's sub-calculations run. Ghost grids
at the element's Z (see ghost_dft_references.py). A double hybrid adds its PT2
term with `frozen a b`'s counts (a + b in the dimer), and prints the KS part of
BSSE and the CP interaction too (docs/HF_COUNTERPOISE_SCOPE.md steps 2-3).
  tests/pyscf/.venv/bin/python tests/pyscf/cp_dft_references.py
"""
import re

from ghost_dft_references import CASES, energy, parse

for p in sorted(CASES.glob("*_cp_*.hfinp")):
    s = parse(p)
    if re.search(r"^\s*dispersion", s["text"], re.M):
        continue
    frags = [[int(i) - 1 for i in f.split()] for f in re.findall(r"^\s*fragment\s+(.+)$", s["text"], re.M)]
    A, B = frags
    fz = re.search(r"^\s*frozen\s+(\S+)\s+(\S+)", s["text"], re.M)
    fa, fb = (int(fz.group(1)), int(fz.group(2))) if fz else (0, 0)

    def e(real, ghost, frozen):
        atoms = [s["atoms"][i][:2] + (False,) for i in real] + [s["atoms"][i][:2] + (True,) for i in ghost]
        return energy(atoms, 0, 1, s["xc"], s["basis"], s["cart"], pt2=s["pt2"], frozen=frozen, parts=True)

    runs = [e(A + B, [], fa + fb), e(A, [], fa), e(B, [], fb), e(A, B, fa), e(B, A, fb)]
    for part, label in ((0, ""), (1, " KS part")):
        if part and s["pt2"] is None:
            break
        e_ab, e_a, e_b, e_a_cp, e_b_cp = (r[part] for r in runs)
        bsse = (e_a_cp - e_a) + (e_b_cp - e_b)
        print(f"{p.stem}{label}: E(AB) {e_ab:.10f}  E(A) {e_a:.10f}  E(B) {e_b:.10f}  E(A)* {e_a_cp:.10f}  "
              f"E(B)* {e_b_cp:.10f}  BSSE {bsse:.10f}  interaction CP {e_ab - e_a_cp - e_b_cp:.10f}")
