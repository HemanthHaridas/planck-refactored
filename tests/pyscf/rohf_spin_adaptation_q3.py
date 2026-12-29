"""Q3 of docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md: what does the second
spin coupling add to the common-orbital (E_pq) ROHF response, and how much
does it change alpha(omega)?

Part 1, exact, in the full determinant space of the C1 water cation / STO-3G
(tests/pyscf/rohf_response_q1.py):
  a. for each closed->virtual i->a, the doublet orthogonal to E_ai|ROHF>
     (the second spin coupling, X_ia): <X_ia|H|ROHF>, against the Brillouin
     condition <E_ai ROHF|H|ROHF> = 0. A nonzero coupling means the ROHF
     determinant is not stationary along X: a linear response that adds X to
     the E_pq operators is not the response of the ROHF energy.
  b. alpha(omega) of the E_pq response, TD-UHF and the exact (FCI)
     sum-over-states, at 0, 2000 and 1064 nm.
Part 2, the five open-shell fixtures / 6-31G (Planck's GBS): alpha(omega) of
the E_pq response (tests/pyscf/rohf_dynamic_response_prototype.py) against
TD-UHF (pyscf-properties UHF, the reference Planck's UHF alpha(omega) is
pinned to), at 0, 532 and 355 nm, with the lowest poles and UHF <S^2>; each
UHF and ROHF is checked for (real, internal) stability first.

  tests/pyscf/.venv/bin/python tests/pyscf/rohf_spin_adaptation_q3.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto, scf, tdscf
from pyscf.gto.basis import parse_gaussian

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/pyscf"))
import rohf_response_q1 as q1  # noqa: E402
from input_utils import BOHR_ANGSTROM, build_molecule, parse_input_file, planck_basis_file  # noqa: E402
from rohf_dynamic_response_prototype import CommonOrbitalResponse, nm, rohf  # noqa: E402

LAMBDAS = {"static": None, "532 nm": 532.0, "355 nm": 355.0}


def stable_uhf(mol, dm0=None):
    """UHF from dm0, following internal (real) instabilities: a second-order
    step along the unstable mode, then DIIS to polish, until stable."""
    def diis(dm):
        mf = scf.UHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-12, 1e-9, 300, 0
        mf.kernel(dm)
        if not mf.converged:  # second-order from the same start, then polish
            nf = scf.UHF(mol).newton()
            nf.conv_tol, nf.conv_tol_grad, nf.max_cycle, nf.verbose = 1e-12, 1e-8, 200, 0
            nf.kernel(dm)
            mf.kernel(nf.make_rdm1())
        return mf
    mf = diis(dm0)
    stable = False
    for _ in range(6):
        mo, _, stable, _ = mf.stability(internal=True, external=False, return_status=True)
        if stable:
            break
        nf = scf.UHF(mol).newton()
        nf.conv_tol, nf.conv_tol_grad, nf.max_cycle, nf.verbose = 1e-12, 1e-8, 200, 0
        nf.kernel(mf.make_rdm1(mo, mf.mo_occ))
        mf = diis(nf.make_rdm1())
    assert mf.converged
    return mf, stable


def tduhf_alpha(mf, w):
    from pyscf.prop.polarizability.uhf import Polarizability
    p = Polarizability(mf)
    return p.polarizability() if w == 0.0 else p.polarizability_with_freq(freq=w)


def part1(path):
    mol = build_molecule(parse_input_file(path))
    mol.symmetry = False
    mol.build()
    mf = rohf(mol)
    nc, no = int(np.sum(mf.mo_occ == 2)), int(np.sum(mf.mo_occ == 1))
    mf.mo_coeff = mf.mo_coeff[:, np.argsort(-mf.mo_occ, kind="stable")]
    sp = q1.Space(mol, mf, nc, no)
    ref = sp.ref
    H0 = sp.H(ref)
    from pyscf.fci import spin_op

    # a. the second spin coupling and the Brillouin condition
    o = nc  # the open orbital (a doublet: one)
    rows = []
    for i in range(nc):
        for a in range(sp.nocc, sp.norb):
            singles = [sp.E(a, i, ref, "a"), sp.E(a, i, ref, "b")]
            flip = sp.E(o, i, sp.E(a, o, ref, "a"), "b")
            Q, _ = np.linalg.qr(np.array([v.ravel() for v in singles + [flip]]).T)
            S2 = np.array([[q1.dot(Q[:, m], spin_op.contract_ss(Q[:, n].reshape(ref.shape), sp.norb, sp.nelec).ravel())
                            for n in range(3)] for m in range(3)])
            ev, U = np.linalg.eigh(S2)
            D = Q @ U[:, abs(ev - 0.75) < 1e-8]  # the doublets of i->a (two)
            e = sp.E(a, i, ref).ravel()
            e /= np.linalg.norm(e)
            x = D @ (D.T @ e)
            assert abs(np.linalg.norm(x) - 1) < 1e-10  # E_ai|0> lies in the doublet space
            X = D - np.outer(e, e @ D)
            X = np.linalg.svd(X, full_matrices=False)[0][:, :1].ravel()  # the doublet orthogonal to E_ai|0>
            rows.append((i, a, abs(e @ H0.ravel()), abs(X @ H0.ravel()),
                         X @ sp.H(X.reshape(ref.shape)).ravel() - ref.ravel() @ H0.ravel()))
    br = max(r[2] for r in rows)
    cx = max(r[3] for r in rows)
    e2 = sum(r[3] ** 2 / r[4] for r in rows)
    print(f"   Brillouin, max |<E_ai 0|H|0>| over {len(rows)} closed->virtual pairs: {br:.1e}")
    print(f"   second coupling, max |<X_ia|H|0>|: {cx:.4f} Eh (i, a = "
          f"{max(rows, key=lambda r: r[3])[:2]}); second-order energy lowering along all X: {-e2*1e3:.3f} mEh")

    # b. alpha(omega): E_pq, TD-UHF and exact (FCI sum over states, all doublets)
    dim = ref.size
    Hm = np.array([sp.H(np.eye(dim)[k].reshape(ref.shape)).ravel() for k in range(dim)]).T
    Hm = 0.5 * (Hm + Hm.T)
    E, V = np.linalg.eigh(Hm)
    s2 = [spin_op.spin_square0(V[:, k].reshape(ref.shape), sp.norb, sp.nelec)[0] for k in range(5)]
    g = 0
    assert abs(s2[g] - 0.75) < 1e-8, f"FCI ground state is not a doublet: {s2}"
    dip = [sp.one_body(-(sp.C.T @ d @ sp.C), V[:, g].reshape(ref.shape)).ravel() for d in mol.intor("int1e_r")]
    T = np.array([V.T @ dvec for dvec in dip])  # <n|mu|0>
    wn = E - E[g]
    keep = wn > 1e-9

    def exact(w):
        f = 2 * wn[keep] / (wn[keep] ** 2 - w ** 2)
        return np.einsum("xn,yn,n->xy", T[:, keep], T[:, keep], f)

    resp = CommonOrbitalResponse(mol, mf).build()
    uhf, ust = stable_uhf(mol)
    print(f"   UHF <S^2> {uhf.spin_square()[0]:.4f} (stable {ust}); FCI ground state E {E[g] + sp.e_nuc:.8f}")
    print(f"   lowest dipole-allowed FCI excitations (Eh): "
          f"{np.round(wn[keep][np.linalg.norm(T[:, keep], axis=0) > 1e-6][:3], 5)}")
    print(f"   {'':>8} {'E_pq (ROHF)':>12} {'TD-UHF':>12} {'exact (FCI)':>12}")
    for lam in (None, 2000.0, 1064.0):
        w = 0.0 if lam is None else nm(lam)
        vals = [np.trace(resp.alpha(w)) / 3, np.trace(tduhf_alpha(uhf, w)) / 3, np.trace(exact(w)) / 3]
        print(f"   {('static' if lam is None else f'{lam:.0f} nm'):>8} " + " ".join(f"{v:12.6f}" for v in vals))


FIXTURES = {
    # name: (atoms in Angstrom, charge, spin)
    "water cation": None,  # from the regression input
    "CH3": None,
    "CN (2Sigma+)": ("C 0 0 0; N 0 0 1.1718", 0, 1),
    "NO2 (2A1)": ("N 0 0 0; O 0 1.0989 0.4653; O 0 -1.0989 0.4653", 0, 1),
    "O2 (3Sigma-g)": ("O 0 0 0; O 0 0 1.2075", 0, 2),
}


def fixture(name):
    gbs = str(planck_basis_file("6-31g"))
    if name == "water cation":
        spec = parse_input_file(REPO / "tests/inputs/regression/rohf_correlation/water_cation_rohf_polarizability_631g.hfinp")
    elif name == "CH3":
        spec = parse_input_file(REPO / "tests/inputs/regression/rohf_correlation/ch3_radical_romp2_spherical_gradient_631gd.hfinp")
        spec["control"]["basis"], spec["control"]["basis_type"] = "6-31g", "cartesian"
    else:
        atom, charge, spin = FIXTURES[name]
        mol = gto.M(atom=atom, unit=BOHR_ANGSTROM, charge=charge, spin=spin, cart=True, verbose=0,
                    basis={el: parse_gaussian.load(gbs, el) for el in {a.split()[0] for a in atom.split(";")}})
        return mol
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    return mol


def part2():
    for name in FIXTURES:
        mol = fixture(name)
        mf = rohf(mol)
        for _ in range(4):  # follow ROHF instabilities, as Planck's driver does
            mo, _, rst, _ = mf.stability(internal=True, return_status=True)
            if rst:
                break
            nf = scf.ROHF(mol)
            nf.conv_tol, nf.conv_tol_grad, nf.max_cycle, nf.verbose = 1e-13, 1e-10, 300, 0
            nf.kernel(nf.make_rdm1(mo, mf.mo_occ))
            mf = nf
        uhf, ust = stable_uhf(mol, mf.make_rdm1())
        resp = CommonOrbitalResponse(mol, mf).build()
        tdu = tdscf.TDHF(uhf)
        tdu.nstates = 4
        tdu.kernel()
        print(f"   {name}: ROHF E {mf.e_tot:.8f} (stable {rst}); UHF E {uhf.e_tot:.8f}, <S^2> "
              f"{uhf.spin_square()[0]:.4f} (stable {ust}); pairs {resp.npair}")
        print(f"      lowest poles (Eh): E_pq {np.round(resp.poles(3), 5)}, TD-UHF {np.round(np.sort(tdu.e)[:3], 5)}")
        for lab, lam in LAMBDAS.items():
            w = 0.0 if lam is None else nm(lam)
            a_r, a_u = np.trace(resp.alpha(w)) / 3, np.trace(tduhf_alpha(uhf, w)) / 3
            print(f"      {lab:>7} (omega {w:.4f}): E_pq {a_r:10.5f}  TD-UHF {a_u:10.5f}  "
                  f"rel {(a_u - a_r) / a_r:+.2%}")


if __name__ == "__main__":
    wc = REPO / "tests/inputs/regression/rohf_correlation/water_cation_rohf_polarizability_631g.hfinp"
    tmp = Path(tempfile.mkdtemp()) / "wc_sto3g.hfinp"
    tmp.write_text(wc.read_text().replace("6-31g", "sto-3g"))
    print("Part 1. C1 water cation / STO-3G, full determinant space")
    part1(tmp)
    print("Part 2. Open-shell fixtures / 6-31G: E_pq (common-orbital ROHF) against TD-UHF")
    part2()
