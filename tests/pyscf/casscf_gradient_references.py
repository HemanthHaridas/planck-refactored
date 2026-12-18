"""PySCF references for the CASSCF nuclear gradients (docs/CASSCF_GRADIENTS_SCOPE.md).

    python casscf_gradient_references.py [CASE ...]

Reads each input with Planck's own basis (and ECP) file and its Bohr constant.
CASSCF has several solutions, so each case starts from the HF orbitals and from
perturbed ones, and reports every distinct energy found with its gradient.
Compare the energy with Planck's before the gradient: a different energy is a
different solution, not a gradient error. `residual` is the largest orbital
gradient left; the nuclear gradient's error is first order in it.
"""
import pathlib
import re
import sys

import numpy as np
from pyscf import mcscf, scf
from pyscf.fci import cistring, direct_spin1, spin_op
from scipy.linalg import expm

from def2_ecp_references import ROOT, build

INPUTS = ROOT / "tests/inputs/regression/casscf_gradient"


def exact_ci(spin):
    """Lowest state of the given total spin, by dense diagonalization. PySCF's
    iterative solver stops on the energy and leaves a CI residual near 5e-7,
    which is the nuclear gradient's error; unconstrained, it returns a triplet
    for water CAS(4,4)."""
    def kernel(h1, h2, norb, nelec, ci0=None, ecore=0, **_):
        shape = tuple(cistring.num_strings(norb, n) for n in nelec)
        op = direct_spin1.absorb_h1e(h1, h2, norb, nelec, 0.5)
        basis = np.eye(shape[0] * shape[1])
        H = np.array([direct_spin1.contract_2e(op, b.reshape(shape), norb, nelec).ravel() for b in basis])
        energies, vectors = np.linalg.eigh((H + H.T) / 2)
        for e, v in zip(energies, vectors.T):
            c = v.reshape(shape)
            if abs(spin_op.spin_square0(c, norb, nelec)[0] - spin * (spin + 1)) < 1e-6:
                return e + ecore, c if ci0 is None or np.vdot(c, ci0) >= 0 else -c
        raise RuntimeError("no state of the requested spin")
    return kernel


def solve(mf, norb, nelec, mo):
    mc = mcscf.CASSCF(mf, norb, nelec)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-12, 1e-7, 200
    mc.fcisolver.kernel = mc.fcisolver.approx_kernel = exact_ci(mf.mol.spin / 2)
    mc.kernel(mo)
    # Restart on the converged orbitals: the first pass stops on the energy.
    mc.conv_tol, mc.conv_tol_grad, mc.ah_conv_tol = 1e-14, 1e-9, 1e-14
    for _ in range(4):
        mc.kernel(mc.mo_coeff, mc.ci)
    return mc


def residual(mc):
    g = mc.get_grad() if hasattr(mc, "get_grad") else mc.gen_g_hop(
        mc.mo_coeff, 1, *mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas), mc.ao2mo())[0]
    return abs(np.asarray(g)).max()


def reference(path, starts=3):
    text = path.read_text()
    get = lambda key: re.search(rf"^\s*{key}\s+(\S+)", text, re.M).group(1)
    mol = build(path, cart=get("basis_type") == "cartesian")
    mf = (scf.ROHF if get("scf_type") == "rohf" else scf.RHF)(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.kernel()
    rng, found = np.random.default_rng(0), []
    for k in range(starts):
        x = rng.normal(size=(mol.nao,) * 2) * 0.15 * (k > 0)
        mc = solve(mf, int(get("nactorb")), int(get("nactele")), mf.mo_coeff @ expm(x - x.T))
        if all(abs(mc.e_tot - other.e_tot) > 1e-7 for other in found):
            found.append(mc)
    return mf, [(mc, mc.nuc_grad_method().kernel()) for mc in found]


if __name__ == "__main__":
    np.set_printoptions(precision=10, suppress=True)
    for path in sorted(INPUTS.glob("*.hfinp")):
        if len(sys.argv) > 1 and path.stem not in sys.argv[1:] or "calculation gradient" not in path.read_text():
            continue
        mf, solutions = reference(path)
        hf = mf.nuc_grad_method().kernel()
        for mc, grad in solutions:
            print(f"{path.stem}: HF {mf.e_tot:.10f} CASSCF {mc.e_tot:.10f} residual {residual(mc):.0e}, "
                  f"HF gradient off by {abs(hf - grad).max():.4f}")
            print(grad, flush=True)
