"""References for the frozen-core MP2 gradient (Open Work closing order 2).

PySCF 2.15's analytic MP2(frozen=...).Gradients() on a Planck input: RHF + MP2 for
correlation rmp2, UHF + UMP2 for ump2, through input_utils (Planck's GBS files,
CODATA 2018 Bohr, cart from basis_type). PySCF >= 2.15 fixed its MP2 CPHF
termination (pre-2.15 analytic MP2 gradients missed their own energy FD by up to
4e-7 on C1 molecules), so this needs the 2.15 venv. mp2_frozen is a count of the
lowest orbitals, or a list of 0-based orbital indices (core and virtual), as in
Planck. The gradient is printed on the line that starts with "[[" (PySCF may
print warnings before it).

    tests/pyscf/.venv/bin/python tests/pyscf/frozen_mp2_gradient_references.py INPUT [--planck RESULTS_JSON]

prints E_MP2 and the gradient (Ha/Bohr, atom-major rows) and, with --planck, the
largest component difference from Planck's results-JSON gradient.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import mp, scf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from input_utils import build_molecule, parse_input_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--planck", type=Path)
    args = ap.parse_args()
    spec = parse_input_file(args.input)
    mol = build_molecule(spec)
    unrestricted = spec["scf"].get("correlation", "").lower() == "ump2"
    mf = (scf.UHF if unrestricted else scf.RHF)(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    assert mf.converged
    if unrestricted:
        _, _, stable, _ = mf.stability(return_status=True)
        assert stable, "the UHF reference is not stable"
    values = [int(v) for v in spec["scf"].get("mp2_frozen", "0").split()]
    frozen = values[0] if len(values) == 1 else values
    pt = (mp.UMP2 if unrestricted else mp.MP2)(mf, frozen=frozen).run()
    g = pt.Gradients().kernel()
    print(f"E_MP2 = {pt.e_tot:.10f} Eh (frozen {frozen})")
    print(json.dumps([[round(float(v), 10) for v in row] for row in g]))
    if args.planck:
        planck = np.array(json.loads(args.planck.read_text())["gradient"])
        print(f"max |Planck - PySCF| = {np.abs(planck - g).max():.3e} Ha/Bohr (max |g| {np.abs(g).max():.3e})",
              file=sys.stderr)


if __name__ == "__main__":
    main()
