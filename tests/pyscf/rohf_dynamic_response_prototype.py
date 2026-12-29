"""Orbital-space prototype of the dynamic common-orbital ROHF response.

docs/SPIN_ADAPTED_OPEN_SHELL_RESPONSE_SCOPE.md Q2: the response Planck would
build in docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md Part B, on PySCF integrals, at
any basis size (Q1's determinant-space prototype is limited to STO-3G). No
Planck code.

Parametrization: one rotation of the common orbitals for both spins,
C -> C exp(X), X = K + iL, K real antisymmetric and L real symmetric over the
closed->open, closed->virtual and open->virtual pairs (p more occupied than q).
To second order the quasienergy is
    Q = 1/2 K.H_KK.K + 1/2 L.H_LL.L + F b.K - sum_k m_k (K_k dL_k/dt - L_k dK_k/dt),
with H_KK and H_LL the ROHF energy Hessians along real and imaginary
rotations, b_k = dE/dK_k per unit field (Planck's H + F r), and
m_k = n_p - n_q (2 closed->virtual, 1 closed->open, 1 open->virtual: the metric
of Hettema & Wormer Eq. 21 and of Part B). Its Euler-Lagrange equations,
H_KK K - 2 M dL/dt = -b F and H_LL L + 2 M dK/dt = 0, give
    alpha(omega) = b.[H_KK - 4 omega^2 M H_LL^-1 M]^-1.b,
and the Cauchy moments S(-2k-2) = b.(G^-1 Q)^k G^-1.b, G = H_KK,
Q = 4 M H_LL^-1 M (isotropic: averaged over x, y, z).

Checks, in order:
  1. closed-shell water / STO-3G: equals pyscf-properties RHF alpha(omega);
  2. C1 water cation / STO-3G: equals the determinant-space single-CSF MCSCF
     response of tests/pyscf/rohf_response_q1.py, static and dynamic;
  3. NH, OH+ and N in Hettema & Wormer's basis: their S(-2), S(-4), S(-6).
  tests/pyscf/.venv/bin/python tests/pyscf/rohf_dynamic_response_prototype.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import scf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests/pyscf"))
from input_utils import build_molecule, parse_input_file  # noqa: E402

CM_INV_TO_HARTREE = 4.556335252912e-6


def nm(lam):
    return 1.0e7 / lam * CM_INV_TO_HARTREE


class CommonOrbitalResponse:
    """Matrix-free: every operator is a Hessian-vector product, one J/K build
    per vector and spin (K-only for the imaginary rotations, whose densities are
    antisymmetric and have no Coulomb part)."""

    def __init__(self, mol, mf, tol=1e-10):
        order = np.argsort(-mf.mo_occ, kind="stable")  # closed | open | virtual
        self.C = mf.mo_coeff[:, order]
        occ = mf.mo_occ[order]
        nc, no = int(np.sum(occ == 2)), int(np.sum(occ == 1))
        n = self.C.shape[1]
        self.ns = (np.diag([1.0] * (nc + no) + [0.0] * (n - nc - no)), np.diag([1.0] * nc + [0.0] * (n - nc)))
        sets = {"c": range(nc), "o": range(nc, nc + no), "v": range(nc + no, n)}
        pairs = [(p, q) for a, b in (("c", "o"), ("c", "v"), ("o", "v")) for p in sets[a] for q in sets[b]]
        self.p = np.array([a for a, _ in pairs]); self.q = np.array([b for _, b in pairs])
        self.npair = len(pairs)
        self.m = occ[self.p] - occ[self.q]
        self.mol, self.mf, self.tol = mol, mf, tol
        h = mf.get_hcore()
        P = [self.C @ n_ @ self.C.T for n_ in self.ns]
        vj, vk = mf.get_jk(mol, np.array(P))
        self.F = [self.C.T @ (h + vj[0] + vj[1] - vk[s]) @ self.C for s in (0, 1)]
        self.r = [self.C.T @ x @ self.C for x in mol.intor("int1e_r")]
        f = 0.5 * (np.diag(self.F[0]) + np.diag(self.F[1]))
        self.diag = np.maximum(2.0 * self.m * (f[self.q] - f[self.p]), 0.05)  # preconditioner
        self.nmatvec = 0

    def _unpack(self, y, kind):
        n = self.C.shape[1]
        Y = np.zeros((n, n))
        if kind == "K":
            Y[self.p, self.q], Y[self.q, self.p] = y, -y
        else:  # the imaginary rotation iL, carried as the real symmetric L
            Y[self.p, self.q] = Y[self.q, self.p] = y
        return Y

    def matvec(self, y, kind):
        """(H y)_k = tr(X_k Z(Y)): the ROHF energy's second derivative along
        C exp(Y), Y = K or iL. Fock part 1/2 sum_s tr(F_s([X,[Y,n_s]] + [Y,[X,n_s]])),
        two-electron part sum_s tr(d_s(X) (J[d_a + d_b] - K[d_s])(Y))."""
        self.nmatvec += 1
        C, ns = self.C, self.ns
        # For kind L the generator is i*Y with Y real symmetric. Every factor of
        # i is carried analytically: d = i[Y, n], G = J - K = -i K([Y, n]) (J of
        # an antisymmetric density vanishes), Z = i Z_r, tr(iE_k i Z_r) = -tr(E_k Z_r).
        Y = self._unpack(y, kind)
        d = [Y @ n_ - n_ @ Y for n_ in ns]
        d_ao = np.array([C @ x @ C.T for x in d])
        if kind == "K":  # real symmetric densities
            vj, vk = self.mf.get_jk(self.mol, d_ao, hermi=1)
            G = [vj[0] + vj[1] - vk[s] for s in (0, 1)]
        else:  # i * antisymmetric: J = 0, K(i A) = i K(A); i*i from the two factors
            vk = self.mf.get_k(self.mol, d_ao, hermi=2)
            G = [-vk[s] for s in (0, 1)]
        Z = np.zeros_like(Y)
        for s, n_ in enumerate(ns):
            F = self.F[s]
            YF = Y @ F - F @ Y
            Z += 0.5 * ((d[s] @ F - F @ d[s]) - (n_ @ YF - YF @ n_))
            Gm = C.T @ G[s] @ C
            Z += n_ @ Gm - Gm @ n_
        if kind == "K":
            return Z[self.q, self.p] - Z[self.p, self.q]
        return -(Z[self.q, self.p] + Z[self.p, self.q])  # tr(iX_k * i Z)

    def dense(self, kind):
        I = np.eye(self.npair)
        H = np.array([self.matvec(I[k], kind) for k in range(self.npair)]).T
        return 0.5 * (H + H.T)

    def field_gradient(self):
        b = np.zeros((3, self.npair))
        for x, r in enumerate(self.r):
            Zr = sum(n_ @ r - r @ n_ for n_ in self.ns)
            b[x] = Zr[self.q, self.p] - Zr[self.p, self.q]
        return b

    def solve(self, rhs, kind):
        import scipy.sparse.linalg as sla
        A = sla.LinearOperator((self.npair,) * 2, matvec=lambda v: self.matvec(v, kind))
        Minv = sla.LinearOperator((self.npair,) * 2, matvec=lambda v: v / self.diag)
        x, info = sla.cg(A, rhs, rtol=self.tol, atol=0.0, M=Minv, maxiter=500)
        assert info == 0, f"CG ({kind}) did not converge"
        return x

    def build(self):
        self.b = self.field_gradient()
        return self

    def cauchy(self):
        """Isotropic S(-2), S(-4), S(-6): with G = H_KK, Q = 4 M H_LL^-1 M,
        v = G^-1 b, w = H_LL^-1 M v, u = G^-1 4 M w:
        S(-2) = b.v, S(-4) = 4 (M v).w, S(-6) = (4 M w).u."""
        S = np.zeros(3)
        for x in range(3):
            b = self.b[x]
            v = self.solve(b, "K")
            w = self.solve(self.m * v, "L")
            u = self.solve(4.0 * self.m * w, "K")
            S += np.array([b @ v, 4.0 * (self.m * v) @ w, (4.0 * self.m * w) @ u]) / 3
        return S

    def alpha(self, omega):
        """alpha(omega) from the pair system G K - 2 w M L = -b, H_LL L - 2 w M K = 0
        (symmetric, indefinite above the first pole): alpha = -b.K."""
        import scipy.sparse.linalg as sla
        n = self.npair
        def mv(z):
            K, L = z[:n], z[n:]
            return np.concatenate([self.matvec(K, "K") - 2 * omega * self.m * L,
                                   self.matvec(L, "L") - 2 * omega * self.m * K])
        A = sla.LinearOperator((2 * n,) * 2, matvec=mv)
        d = np.concatenate([self.diag, self.diag])
        Minv = sla.LinearOperator((2 * n,) * 2, matvec=lambda v: v / d)
        al = np.zeros((3, 3))
        sol = []
        for x in range(3):
            z, info = sla.gmres(A, np.concatenate([-self.b[x], np.zeros(n)]), rtol=self.tol, atol=0.0,
                                M=Minv, restart=200, maxiter=50)
            assert info == 0, "GMRES did not converge"
            sol.append(z[:n])
        for x in range(3):
            for y in range(3):
                al[x, y] = -self.b[x] @ sol[y]
        return 0.5 * (al + al.T)

    def dense_alpha(self, omega):
        """The same alpha(omega) from explicit Hessians (small systems only)."""
        if not hasattr(self, "_G"):
            self._G, Hl = self.dense("K"), self.dense("L")
            M = np.diag(self.m)
            self._Q = 4.0 * M @ np.linalg.solve(Hl, M)
        return self.b @ np.linalg.solve(self._G - omega**2 * self._Q, self.b.T)

    def poles(self, k=3):
        self.dense_alpha(0.0)
        w2 = np.sort(np.linalg.eigvals(np.linalg.solve(self._Q, self._G)).real)
        w2[abs(w2) < 1e-8] = 0.0  # a zero mode of (A + B) (O2: decoupled from the field)
        return np.sqrt(w2[:k])  # nan marks a real instability (w^2 < 0)


def rohf(mol):
    mf = scf.ROHF(mol)
    mf.init_guess, mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = "1e", 1e-13, 1e-10, 300
    mf.kernel()
    assert mf.converged
    return mf


def check_closed_shell(path):
    from pyscf.prop.polarizability.rhf import Polarizability
    mol = build_molecule(parse_input_file(path))
    mol.charge, mol.spin = 0, 0
    mol.build()
    mf = rohf(mol)
    resp = CommonOrbitalResponse(mol, mf).build()
    rhf = scf.RHF(mol); rhf.conv_tol, rhf.conv_tol_grad = 1e-13, 1e-10; rhf.kernel()
    pol = Polarizability(rhf)
    for lam, w in (("static", 0.0), ("532 nm", nm(532.0))):
        a = resp.alpha(w)
        assert abs(a - resp.dense_alpha(w)).max() < 1e-8
        ref = pol.polarizability() if w == 0.0 else pol.polarizability_with_freq(freq=w)
        print(f"   {lam:>7}: iso {np.trace(a)/3:.10f}, pyscf-properties {np.trace(ref)/3:.10f}, "
              f"max |diff| {abs(a - ref).max():.1e}")


def check_q1(path):
    import rohf_response_q1 as q1
    mol = build_molecule(parse_input_file(path))
    mol.symmetry = False
    mol.build()
    mf = rohf(mol)
    resp = CommonOrbitalResponse(mol, mf).build()
    nc, no = int(np.sum(mf.mo_occ == 2)), int(np.sum(mf.mo_occ == 1))
    mf_q1 = rohf(mol)
    mf_q1.mo_coeff = mf_q1.mo_coeff[:, np.argsort(-mf_q1.mo_occ, kind="stable")]
    sp = q1.Space(mol, mf_q1, nc, no)
    dip_mo = [-(sp.C.T @ d @ sp.C) for d in mol.intor("int1e_r")]
    _, A, B, D, g = q1.mcscf_response(sp, dip_mo)
    for lam, w in (("static", 0.0), ("2000 nm", nm(2000.0)), ("1064 nm", nm(1064.0)), ("532 nm", nm(532.0))):
        a, ref = resp.alpha(w), q1.alpha_from(A, B, D, g, w)
        assert abs(a - resp.dense_alpha(w)).max() < 1e-8  # matrix-free = explicit Hessians
        print(f"   {lam:>7}: iso {np.trace(a)/3:.10f}, determinant space {np.trace(ref)/3:.10f}, "
              f"max |diff| {abs(a - ref).max():.1e}")
    print(f"   lowest poles (Eh): {np.round(resp.poles(), 6)}")
    G, Q, bb = resp._G, resp._Q, resp.b
    dense = [np.trace(bb @ np.linalg.solve(G, X)) / 3 for X in
             (bb.T, Q @ np.linalg.solve(G, bb.T), Q @ np.linalg.solve(G, Q @ np.linalg.solve(G, bb.T)))]
    S = resp.cauchy()
    print(f"   Cauchy S(-2), S(-4), S(-6): {np.round(S, 8)}; matrix-free - dense max {abs(S - dense).max():.1e}")


PAPER = {  # Hettema & Wormer (1990) Tables III-IV: S(-2), S(-4), S(-6)
    "nh_rohf_polarizability_hettema_wormer": ("NH", 9.3655, 63.0802, 2013.1605),
    "ohp_rohf_polarizability_hettema_wormer": ("OH+", 3.7501, 15.7516, 613.6720),
    "n_atom_rohf_polarizability_hettema_wormer": ("N", 7.08114, 26.3474, 150.242),
}


def check_hettema_wormer():
    cases = REPO / "tests/inputs/regression/rohf_correlation"
    for name, (label, *paper) in PAPER.items():
        mol = build_molecule(parse_input_file(cases / f"{name}.hfinp"))
        resp = CommonOrbitalResponse(mol, rohf(mol)).build()
        S = resp.cauchy()
        print(f"        (Hessian-vector products: {resp.nmatvec})")
        print(f"   {label:>3}: " + "   ".join(
            f"S({-2*k-2}) {s:.6f} (paper {p}, rel {(s - p)/p:+.1e})" for k, (s, p) in enumerate(zip(S, paper))))
        print(f"        pairs {resp.npair}")


def aniso(a):
    d = np.diag(a)
    return np.sqrt(0.5 * ((d[0] - d[1]) ** 2 + (d[1] - d[2]) ** 2 + (d[2] - d[0]) ** 2
                          + 6 * (a[0, 1] ** 2 + a[1, 2] ** 2 + a[0, 2] ** 2)))


def references():
    """alpha(omega) of the dynamic ROHF regression inputs: the prototype for the
    open shells, pyscf-properties RHF for the singlet (closed-shell limit), and
    for the Hettema-Wormer fixtures the paper's Cauchy series."""
    from pyscf.prop.polarizability.rhf import Polarizability
    cases = REPO / "tests/inputs/regression/rohf_correlation"
    names = ["water_cation_rohf_alpha_1064nm_sto3g", "water_cation_rohf_alpha_532nm_sto3g",
             "water_cation_rohf_alpha_1064nm_spherical_631gd", "water_rohf_singlet_alpha_532nm_631gd",
             "nh_rohf_alpha_911nm_hettema_wormer", "ohp_rohf_alpha_911nm_hettema_wormer",
             "n_atom_rohf_alpha_911nm_hettema_wormer"]
    for name in names:
        spec = parse_input_file(cases / f"{name}.hfinp")
        w = nm(float(spec["control"]["laser_wavelength"]))
        mol = build_molecule(spec)
        mol.symmetry = False
        mol.build()
        if mol.spin == 0:
            mf = scf.RHF(mol); mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10; mf.kernel()
            a = Polarizability(mf).polarizability_with_freq(freq=w)
            src = "pyscf-properties RHF"
        else:
            resp = CommonOrbitalResponse(mol, rohf(mol)).build()
            a = resp.alpha(w)
            src = "prototype"
        print(f"{name}: omega {w:.10f}  [{src}] isotropic {np.trace(a)/3:.8f}  anisotropy {aniso(a):.8f}")
        key = name.replace("_alpha_911nm_", "_polarizability_")
        if key in PAPER:
            S = resp.cauchy()
            _, *P = PAPER[key]
            own = S[0] + w**2 * S[1] + w**4 * S[2]
            paper = P[0] + w**2 * P[1] + w**4 * P[2]
            print(f"    series through w^4: prototype moments {own:.8f} (truncation {np.trace(a)/3 - own:+.1e}), "
                  f"paper moments {paper:.8f}")


if __name__ == "__main__" and "--references" in sys.argv:
    references()
    sys.exit(0)

if __name__ == "__main__":
    wc = REPO / "tests/inputs/regression/rohf_correlation/water_cation_rohf_polarizability_631g.hfinp"
    tmp = Path(tempfile.mkdtemp()) / "wc_sto3g.hfinp"
    tmp.write_text(wc.read_text().replace("6-31g", "sto-3g"))
    print("1. Closed-shell water / STO-3G against pyscf-properties RHF")
    check_closed_shell(tmp)
    print("2. C1 water cation / STO-3G against the determinant-space response (rohf_response_q1.py)")
    check_q1(tmp)
    print("3. Hettema & Wormer (1990) Cauchy moments, isotropic, a.u.")
    check_hettema_wormer()
