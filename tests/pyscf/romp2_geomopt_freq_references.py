"""References for the ROMP2 geomopt and frequency gates
(docs/ROHF_CORRELATION_SCOPE.md).

PySCF has no ROMP2 gradient, so its gradient here is the fourth-order FD of
PySCF ROMP2 energies (romp2_gradient_references.fd_gradient).
  - geomopt: geomeTRIC (GAU_TIGHT) on that gradient through
    pyscf.geomopt.as_pyscf_method; E_opt is the ROMP2 energy at its minimum.
  - frequencies: as mp2_frequency_references.py, central differences of that
    gradient at h = 5e-3 Bohr (Planck's default hessian step), symmetrized,
    then thermo.harmonic_analysis, at the input geometry.
  tests/pyscf/.venv/bin/python tests/pyscf/romp2_geomopt_freq_references.py
"""
import numpy as np
from pyscf.geomopt import as_pyscf_method
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo

from romp2_gradient_references import CASES, fd_gradient, load, romp2

STEP = 5e-3  # Bohr


def geomopt(path):
    mol = load(path)

    def energy_gradient(m):
        return romp2(m)[1].e_tot, fd_gradient(m)

    mol_eq = optimize(as_pyscf_method(mol, energy_gradient), convergence_set="GAU_TIGHT")
    mf, pt = romp2(mol_eq, check_stability=True)
    print(f"{path.stem}: E_opt(ROMP2) = {pt.e_tot:.10f}  max|g| at the minimum "
          f"{np.abs(fd_gradient(mol_eq)).max():.2e}")


def frequencies(path):
    mol = load(path)
    mf, pt = romp2(mol, check_stability=True)
    x0 = mol.atom_coords()
    n3 = 3 * mol.natm
    hess = np.zeros((n3, n3))
    for j in range(n3):
        a, k = divmod(j, 3)
        g = {}
        for s in (1, -1):
            x = x0.copy()
            x[a, k] += s * STEP
            g[s] = fd_gradient(mol.set_geom_(x, unit="Bohr", inplace=False)).ravel()
        hess[:, j] = (g[1] - g[-1]) / (2 * STEP)
    hess = 0.5 * (hess + hess.T)
    n = mol.natm
    freqs = thermo.harmonic_analysis(mol, hess.reshape(n, 3, n, 3).transpose(0, 2, 1, 3))
    print(f"{path.stem}: E(ROMP2) = {pt.e_tot:.10f}")
    print("  frequencies (cm-1): " + "  ".join(f"{f:.2f}" for f in freqs["freq_wavenumber"]))


if __name__ == "__main__":
    geomopt(CASES / "water_cation_romp2_geomopt_631gd.hfinp")
    frequencies(CASES / "water_cation_romp2_spherical_freq_631gd.hfinp")
