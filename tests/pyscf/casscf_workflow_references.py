"""PySCF references for CASSCF optimizations and frequencies
(docs/CASSCF_GRADIENTS_SCOPE.md step 2).

    python casscf_workflow_references.py RESULTS.json INPUT.hfinp

RESULTS.json is Planck's own (`--json`). At its final geometry, PySCF converges
the CASSCF solution nearest Planck's energy and prints the energy, the largest
gradient component (zero at a minimum) and, when Planck printed a Hessian, the
largest element by which central differences of PySCF gradients differ from it.
Each displacement starts from the reference orbitals, so it stays on one solution.
"""
import json
import pathlib
import re
import sys

import numpy as np
from pyscf import scf
from scipy.linalg import expm

from casscf_gradient_references import build, exact_ci, solve

STEP = 5e-3  # Bohr, Planck's _hessian_step


def orthonormal(C, S):
    w, v = np.linalg.eigh(C.T @ S @ C)
    return C @ (v / np.sqrt(w)) @ v.T


def main(results, path):
    data, text = json.loads(pathlib.Path(results).read_text()), pathlib.Path(path).read_text()
    get = lambda key: re.search(rf"^\s*{key}\s+(\S+)", text, re.M).group(1)
    mol = build(pathlib.Path(path), cart=get("basis_type") == "cartesian")
    xyz = np.array(data["coordinates_bohr"]).reshape(-1, 3)
    norb, nelec = int(get("nactorb")), int(get("nactele"))
    method = scf.ROHF if get("scf_type") == "rohf" else scf.RHF

    def run(R, guess):
        m = mol.set_geom_(R, unit="Bohr", inplace=False)
        mf = method(m).run(conv_tol=1e-12)
        C = mf.mo_coeff if guess is None else orthonormal(guess, m.intor("int1e_ovlp"))
        return solve(mf, norb, nelec, C)

    # HF orbitals, then perturbed ones, until PySCF is on Planck's solution.
    rng = np.random.default_rng(0)
    for k in range(12):
        ref = run(xyz, None)
        if k:
            x = rng.normal(size=(mol.nao,) * 2) * 0.15
            ref = run(xyz, ref.mo_coeff @ expm(x - x.T))
        if abs(ref.e_tot - data["total_energy"]) < 1e-6:
            break
    else:
        sys.exit(f"{pathlib.Path(path).stem}: PySCF did not reach Planck's solution")
    g = ref.nuc_grad_method().kernel()
    print(f"{pathlib.Path(path).stem}: E {ref.e_tot:.10f} (Planck {data['total_energy'] - ref.e_tot:+.1e}), max|g| {abs(g).max():.1e}")
    if data.get("hessian"):
        n = xyz.size
        H = np.zeros((n, n))
        for j in range(n):
            d = np.zeros(n)
            d[j] = STEP
            plus, minus = (run(xyz + s * d.reshape(-1, 3), ref.mo_coeff).nuc_grad_method().kernel().ravel() for s in (1, -1))
            H[:, j] = (plus - minus) / (2 * STEP)
        H = (H + H.T) / 2
        print(f"   Hessian: largest element difference {abs(H - np.array(data['hessian']).reshape(n, n)).max():.1e} "
              f"of {abs(H).max():.2f} Ha/Bohr^2")


if __name__ == "__main__":
    main(*sys.argv[1:3])
