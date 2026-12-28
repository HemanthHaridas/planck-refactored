"""Q1 of docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md, numerically.

    tests/pyscf/.venv/bin/python -I tests/pyscf/rohf_response_q1.py


In the full determinant space of a small molecule (PySCF fci strings):
  1. <S^2> of E_pq|ROHF> for every common-orbital rotation (spin-free E_pq),
     against alpha-only / beta-only excitations;
  2. the doublet couplings of one closed->virtual excitation: how many exist,
     how many E_pq reaches;
  3. the time-derivative metric <0|[O_k^+, O_k]|0> per block;
  4. single-CSF MCSCF linear response built from commutators in this space:
     static alpha against finite fields of PySCF's ROHF, and the closed-shell
     dynamic alpha against pyscf-properties' RHF.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import ao2mo, fci, scf
from pyscf.fci import direct_spin1, spin_op

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/pyscf"))
from input_utils import build_molecule, parse_input_file  # noqa: E402

CM_INV_TO_HARTREE = 4.556335252912e-6
OMEGA_532 = 1.0e7 / 532.0 * CM_INV_TO_HARTREE


class Space:
    """The full determinant space over a reference's MOs (closed | open | virtual)."""

    def __init__(self, mol, mf, n_closed, n_open):
        self.mol, self.mf = mol, mf
        self.C = mf.mo_coeff if mf.mo_coeff.ndim == 2 else mf.mo_coeff[0]
        self.norb = self.C.shape[1]
        self.nc, self.no = n_closed, n_open
        self.nocc = n_closed + n_open
        self.nelec = (self.nocc, n_closed)
        h1 = self.C.T @ mf.get_hcore() @ self.C
        eri = ao2mo.restore(1, ao2mo.full(mol, self.C), self.norb)
        self.h2 = direct_spin1.absorb_h1e(h1, eri, self.norb, self.nelec, 0.5)
        self.e_nuc = mol.energy_nuc()
        na = fci.cistring.num_strings(self.norb, self.nelec[0])
        nb = fci.cistring.num_strings(self.norb, self.nelec[1])
        self.ref = np.zeros((na, nb))
        self.ref[0, 0] = 1.0  # string 0 occupies the lowest orbitals: the ROHF determinant

    def H(self, c):
        return direct_spin1.contract_2e(self.h2, c, self.norb, self.nelec)

    def E(self, p, q, c, spin=None):
        """E_pq c (spin-free), or a^+_p a_q of one spin ('a' / 'b'), from the
        single creation/annihilation operators: direct_spin1.contract_1e treats
        its matrix as Hermitian, so it would apply E_pq + E_qp."""
        if spin is None:
            return self.E(p, q, c, "a") + self.E(p, q, c, "b")
        na, nb = self.nelec
        if spin == "a":
            if na == 0:
                return np.zeros_like(c)
            d = fci.addons.des_a(c, self.norb, (na, nb), q)
            return fci.addons.cre_a(d, self.norb, (na - 1, nb), p)
        if nb == 0:
            return np.zeros_like(c)
        d = fci.addons.des_b(c, self.norb, (na, nb), q)
        return fci.addons.cre_b(d, self.norb, (na, nb - 1), p)

    def one_body(self, M, c):
        out = np.zeros_like(c)
        for p in range(self.norb):
            for q in range(self.norb):
                if M[p, q] != 0.0:
                    out += M[p, q] * self.E(p, q, c)
        return out

    def s2(self, c):
        n = np.linalg.norm(c)
        return spin_op.spin_square0(c / n, self.norb, self.nelec)[0] if n > 1e-12 else float("nan")

    def rotations(self):
        """(p, q) pairs of the three nonredundant blocks, p the less occupied."""
        out = [(o, i, "closed->open") for i in range(self.nc) for o in range(self.nc, self.nocc)]
        out += [(a, i, "closed->virtual") for i in range(self.nc) for a in range(self.nocc, self.norb)]
        out += [(a, o, "open->virtual") for o in range(self.nc, self.nocc) for a in range(self.nocc, self.norb)]
        return out


def dot(x, y):
    return float(np.vdot(x, y))


def double_commutator(sp, X, Y):
    """<0|[X, [H, Y]]|0> for one-body operators given as (p, q) index pairs (E_pq)."""
    r = sp.ref
    (xp, xq), (yp, yq) = X, Y
    EX = lambda c: sp.E(xp, xq, c)
    EY = lambda c: sp.E(yp, yq, c)
    # [X,[H,Y]] = X H Y - X Y H - H Y X + Y H X
    v = EX(sp.H(EY(r))) - EX(EY(sp.H(r))) - sp.H(EY(EX(r))) + EY(sp.H(EX(r)))
    return dot(r, v)


def single_commutator(sp, X, op):
    """<0|[X, V]|0> with X = E_pq and V a one-body operator given by its MO matrix."""
    r = sp.ref
    xp, xq = X
    v = sp.E(xp, xq, sp.one_body(op, r)) - sp.one_body(op, sp.E(xp, xq, r))
    return dot(r, v)


def mcscf_response(sp, dip_mo):
    rot = sp.rotations()
    K = len(rot)
    A, B, D = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K))
    for k, (p, q, _) in enumerate(rot):
        Okd = (q, p)  # O_k^+ = E_qp de-excites
        for l, (s, t, _) in enumerate(rot):
            A[k, l] = double_commutator(sp, Okd, (s, t))
            B[k, l] = double_commutator(sp, Okd, (t, s))
            r = sp.ref
            D[k, l] = dot(r, sp.E(q, p, sp.E(s, t, r)) - sp.E(s, t, sp.E(q, p, r)))
    g = np.array([[single_commutator(sp, (q, p), d) for (p, q, _) in rot] for d in dip_mo])
    return rot, A, B, D, g


def alpha_from(A, B, D, g, omega):
    """Real linear response: (E2 - w S2) [X; Y] = [g; -g] with E2 = [[A, B], [B, A]], S2 = diag(D, -D).

    alpha(w) = -<<d; d>>_w = [g, -g] . [X, Y] up to the sign settled by the static check."""
    K = A.shape[0]
    E2 = np.block([[A, B], [B, A]])
    S2 = np.block([[D, np.zeros((K, K))], [np.zeros((K, K)), -D]])
    G = np.vstack([g.T, -g.T])  # 2K x 3
    sol = np.linalg.solve(E2 - omega * S2, G)
    return G.T @ sol


def finite_field_alpha(mol, make_mf, h=2e-3):
    r = mol.intor("int1e_r")

    def mu(f, dm0=None):
        mf = make_mf(mol)
        h1 = mf.get_hcore() + np.einsum("x,xij->ij", f, r)
        mf.get_hcore = lambda *a: h1
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 300
        mf.kernel(dm0=dm0)
        assert mf.converged
        P = mf.make_rdm1()
        P = P.sum(axis=0) if P.ndim == 3 else P
        return -np.einsum("xij,ji->x", r, P), mf.make_rdm1()

    _, dm0 = mu(np.zeros(3))
    al = np.zeros((3, 3))
    for l in range(3):
        m = {}
        for s in (-2, -1, 1, 2):
            f = np.zeros(3)
            f[l] = s * h
            m[s] = mu(f, dm0)[0]
        al[:, l] = (8 * (m[1] - m[-1]) - (m[2] - m[-2])) / (12 * h)
    return 0.5 * (al + al.T)


def run_open_shell(path):
    mol = build_molecule(parse_input_file(path))
    mol.symmetry = False
    mol.build()
    mf = scf.ROHF(mol)
    mf.init_guess, mf.conv_tol, mf.conv_tol_grad = "1e", 1e-13, 1e-10
    mf.kernel()
    nc = int(np.sum(mf.mo_occ == 2)); no = int(np.sum(mf.mo_occ == 1))
    order = np.argsort(-mf.mo_occ, kind="stable")  # closed | open | virtual
    mf.mo_coeff = mf.mo_coeff[:, order]
    sp = Space(mol, mf, nc, no)
    # E_pq is not Hermitian: E_ai|0> != 0, E_ia|0> = 0, and <0|E_ia E_ai|0> = 2.
    t = sp.E(sp.nocc, 0, sp.ref)
    assert np.linalg.norm(sp.E(0, sp.nocc, sp.ref)) < 1e-14 and abs(dot(sp.ref, sp.E(0, sp.nocc, t)) - 2.0) < 1e-12
    E_ref = dot(sp.ref, sp.H(sp.ref)) + sp.e_nuc
    print(f"ROHF E = {mf.e_tot:.10f}; <0|H|0> in the determinant space = {E_ref:.10f}")
    print(f"norb {sp.norb}, nelec {sp.nelec}, dim {sp.ref.size}, <S^2>(ROHF) = {sp.s2(sp.ref):.12f}")

    # 1. spin purity
    print("\n1. <S^2> of each rotation applied to ROHF (doublet: 0.75)")
    worst = 0.0
    contam = {}
    for p, q, blk in sp.rotations():
        v = sp.E(p, q, sp.ref)
        worst = max(worst, abs(sp.s2(v) - 0.75))
        for spin in ("a", "b"):
            w = sp.E(p, q, sp.ref, spin)
            if np.linalg.norm(w) > 1e-12:
                contam.setdefault((blk, spin), []).append(sp.s2(w))
    print(f"   spin-free E_pq|0>: max |<S^2> - 0.75| = {worst:.2e} over {len(sp.rotations())} rotations")
    for (blk, spin), vals in sorted(contam.items()):
        print(f"   {spin}-only a+a on {blk:>15}: <S^2> in [{min(vals):.4f}, {max(vals):.4f}]")

    # 2. couplings of one closed->virtual excitation i->a with the open shell o
    i, o, a = 0, nc, sp.nocc
    dets = [sp.E(a, i, sp.ref, "a"), sp.E(a, i, sp.ref, "b")]
    flip = sp.E(o, i, sp.E(a, o, sp.ref, "a"), "b")  # a^+_a(a) a_o(a) then a^+_o(b) a_i(b): i(b) -> a(a), o flips
    print("\n2. Spin couplings of closed->virtual i->a (doublets = eigenvalue 0.75 of S^2)")
    for label, basis in (("alpha and beta singles", dets), ("+ the open-shell recoupled determinant", dets + [flip])):
        Q, _ = np.linalg.qr(np.array([b.ravel() for b in basis]).T)
        S2m = np.array([[dot(Q[:, m], spin_op.contract_ss(Q[:, n].reshape(sp.ref.shape), sp.norb, sp.nelec).ravel())
                         for n in range(Q.shape[1])] for m in range(Q.shape[1])])
        ev = np.linalg.eigvalsh(S2m)
        print(f"   {label:<40}: S^2 eigenvalues {np.round(ev, 6)} -> {int(np.sum(abs(ev - 0.75) < 1e-8))} doublet(s)")
    print(f"   E_ai|0> is one fixed combination of the two singles (norm^2 = {np.linalg.norm(sp.E(a, i, sp.ref))**2:.1f})")

    # 3 and 4: single-CSF MCSCF response
    dip_ao = mol.intor("int1e_r")
    dip_mo = [-(sp.C.T @ d @ sp.C) for d in dip_ao]  # electronic dipole operator, -r
    rot, A, B, D, g = mcscf_response(sp, dip_mo)
    print("\n3. Metric <0|[O_k^+, O_k]|0> per block (scope prediction: 2, 1, 1)")
    for blk in ("closed->open", "closed->virtual", "open->virtual"):
        idx = [k for k, r_ in enumerate(rot) if r_[2] == blk]
        print(f"   {blk:>15}: diag {sorted(set(np.round(np.diag(D)[idx], 10)))}")
    print(f"   off-diagonal max |D_kl| = {abs(D - np.diag(np.diag(D))).max():.1e}")

    a0 = alpha_from(A, B, D, g, 0.0)
    ff = finite_field_alpha(mol, lambda m: _rohf(m))
    print("\n4. Static alpha: single-CSF MCSCF response vs finite fields of PySCF ROHF")
    print(f"   iso: response {np.trace(a0)/3:.8f}, finite field {np.trace(ff)/3:.8f}; "
          f"max |diff| = {abs(a0 - ff).max():.2e} (sign {'+' if np.trace(a0) > 0 else '-'})")
    K = A.shape[0]
    E2 = np.block([[A, B], [B, A]])
    S2 = np.block([[D, np.zeros((K, K))], [np.zeros((K, K)), -D]])
    poles = np.sort(scipy.linalg.eigvals(E2, S2).real)
    poles = poles[poles > 1e-8]
    print(f"   E2 positive definite (stable): {np.linalg.eigvalsh(E2).min() > 0}; lowest poles (Eh): {np.round(poles[:3], 6)}")
    for lam in (2000.0, 1064.0, 532.0):
        om = 1.0e7 / lam * CM_INV_TO_HARTREE
        print(f"   alpha({lam:.0f} nm, omega {om:.6f}) iso = {np.trace(alpha_from(A, B, D, g, om))/3:.8f}")
    print("   (no external value: Psi4 and PySCF have no ROHF response)")
    return a0, ff


def _rohf(m):
    mf = scf.ROHF(m)
    mf.init_guess = "1e"
    return mf


def run_closed_shell(path):
    from pyscf.prop.polarizability.rhf import Polarizability
    mol = build_molecule(parse_input_file(path))
    mol.charge, mol.spin = 0, 0
    mol.symmetry = False
    mol.build()
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.kernel()
    nc = int(np.sum(mf.mo_occ == 2))
    sp = Space(mol, mf, nc, 0)
    dip_mo = [-(sp.C.T @ d @ sp.C) for d in mol.intor("int1e_r")]
    rot, A, B, D, g = mcscf_response(sp, dip_mo)
    pol = Polarizability(mf)
    for w in (0.0, OMEGA_532):
        a = alpha_from(A, B, D, g, w)
        ref = pol.polarizability() if w == 0.0 else pol.polarizability_with_freq(freq=w)
        print(f"   omega = {w:.6f}: response iso {np.trace(a)/3:.8f}, pyscf-properties {np.trace(ref)/3:.8f}, "
              f"max |diff| = {abs(a - ref).max():.2e}")


if __name__ == "__main__":
    wc = REPO / "tests/inputs/regression/rohf_correlation/water_cation_rohf_polarizability_631g.hfinp"
    import tempfile
    src = wc.read_text().replace("6-31g", "sto-3g")
    tmp = Path(tempfile.mkdtemp()) / "wc_sto3g.hfinp"
    tmp.write_text(src)
    print("=== C1 water cation / STO-3G, ROHF doublet ===")
    run_open_shell(tmp)
    print("\n=== Closed-shell check: neutral water at the same geometry / STO-3G, RHF ===")
    run_closed_shell(tmp)
