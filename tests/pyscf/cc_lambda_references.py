"""Λ references for the `cc_lambda` gates (docs/CC_LAMBDA_SCOPE.md, 3c).

RCC: Planck's spatial λ is not PySCF's RCCSD λ, so it is solved here from
ccgen's spatial Λ equations at PySCF's converged t (GMRES, as in
python/ccgen/tests/test_lambda_spatial.py). UCC: Planck's λ is PySCF's
UCCSD λ unscaled, so PySCF's `solve_lambda` is the reference. Both are
printed as the rms of each λ block over its full stored array, as Planck logs
them. Cartesian 6-31G from Planck's own GBS file (parse_gaussian), the
regression inputs' geometries.

Run with tests/pyscf/.venv/bin/python from the repository root.
"""
import os
import sys

import numpy as np
from pyscf import cc, gto, scf
from pyscf.gto.basis import parse_gaussian

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python", "ccgen", "tests"))

from test_lambda_spatial import _pyscf_rccsd, _solve_lambda, _spatial_lagrangian  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
BASIS = {el: parse_gaussian.load(os.path.join(ROOT, "basis-sets", "6-31g"), el)
         for el in ("O", "H")}
rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))  # noqa: E731

WATER = "O 0 0 0.117176; H 0 0.756950 -0.468703; H 0 -0.756950 -0.468703"


def rcc():
    from pyscf import gto as _gto
    real = _gto.M
    _gto.M = lambda **kw: real(cart=True, **kw)   # Planck's inputs are Cartesian
    try:
        mycc, eris, tensors, no, nv = _pyscf_rccsd(WATER, BASIS)
    finally:
        _gto.M = real
    _, _, G = _spatial_lagrangian()
    worst = _solve_lambda(G, no, nv, tensors)
    print(f"water RCCSD/6-31G  E_corr={mycc.e_corr:.10f}  max|R_Λ|={worst:.1e}")
    print(f"  l1 rms {rms(tensors['l1']):.10e}")
    print(f"  l2 rms {rms(tensors['l2']):.10e}")


def ucc():
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis=BASIS, spin=1, cart=True, verbose=0)
    # conv_tol_grad matters: converged on the energy alone, PySCF's λ1 sits
    # 7e-9 from its tightly converged value.
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    mycc = cc.UCCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-13, 1e-12
    mycc.kernel()
    l1, l2 = mycc.solve_lambda()
    print(f"OH UCCSD/6-31G  E_corr={mycc.e_corr:.10f}")
    for name, x in zip(("l1_aa", "l1_bb", "l2_aaaa", "l2_abab", "l2_bbbb"), (*l1, *l2)):
        print(f"  {name} rms {rms(x):.10e}")


def _properties(mol, P):
    """3e: unrelaxed dipole about the origin (a.u.) and the natural
    occupations of the total AO density P, from S P S c = n S c."""
    import scipy.linalg
    r = mol.intor("int1e_r")
    mu = mol.atom_charges() @ mol.atom_coords() - np.einsum("xpq,pq->x", r, P)
    print(f"  dipole x {mu[0]:.10f} y {mu[1]:.10f} z {mu[2]:.10f} norm {np.linalg.norm(mu):.10f}")
    S = mol.intor("int1e_ovlp")
    n = scipy.linalg.eigh(S @ P @ S, S, eigvals_only=True)[::-1]
    print(f"  total natural occupation sum {n.sum():.10f}")
    for k, x in enumerate(n[:6], 1):
        print(f"  total natural occupation {k} {x:.10f}")


def rcc_density():
    """Unrelaxed RCCSD 1-RDM (3d): PySCF make_rdm1 from its own λ, in the MO
    basis, symmetrized; printed as Planck logs it (block rms, trace, natural
    occupations), all independent of orbital phases."""
    from pyscf.cc import ccsd_rdm
    mol = gto.M(atom=WATER, basis=BASIS, cart=True, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    mycc = cc.CCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-12, 1e-10
    mycc.kernel()
    l1, l2 = mycc.solve_lambda()
    D = ccsd_rdm.make_rdm1(mycc, mycc.t1, mycc.t2, l1, l2)
    D = 0.5 * (D + D.T)
    no = mycc.nocc
    print(f"water RCCSD/6-31G  E_corr={mycc.e_corr:.10f}")
    print(f"  rms D_oo {rms(D[:no, :no]):.10e}")
    print(f"  rms D_ov {rms(D[:no, no:]):.10e}")
    print(f"  rms D_vv {rms(D[no:, no:]):.10e}")
    print(f"  trace {np.trace(D):.10f}")
    for k, x in enumerate(np.linalg.eigvalsh(D)[::-1][:8], 1):
        print(f"  natural occupation {k} {x:.10f}")
    C = mf.mo_coeff
    _properties(mol, C @ D @ C.T)


def ucc_density():
    """Unrelaxed UCCSD 1-RDM (3d): PySCF make_rdm1 from its own λ, one matrix
    per spin in that spin's MO basis, symmetrized; printed as Planck logs it."""
    from pyscf.cc import uccsd_rdm
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis=BASIS, spin=1, cart=True, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    mycc = cc.UCCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-13, 1e-12
    mycc.kernel()
    l1, l2 = mycc.solve_lambda()
    Ds = uccsd_rdm.make_rdm1(mycc, mycc.t1, mycc.t2, l1, l2)
    print(f"OH UCCSD/6-31G  E_corr={mycc.e_corr:.10f}")
    for s, D, no in zip("ab", Ds, mycc.nocc):
        D = 0.5 * (D + D.T)
        print(f"  rms D_oo_{s} {rms(D[:no, :no]):.10e}")
        print(f"  rms D_ov_{s} {rms(D[:no, no:]):.10e}")
        print(f"  rms D_vv_{s} {rms(D[no:, no:]):.10e}")
        print(f"  trace_{s} {np.trace(D):.10f}")
        for k, x in enumerate(np.linalg.eigvalsh(D)[::-1][:6], 1):
            print(f"  natural occupation {k}_{s} {x:.10f}")
    _properties(mol, sum(C @ (0.5 * (D + D.T)) @ C.T for C, D in zip(mf.mo_coeff, Ds)))


class _Terms:
    """ccgen terms compiled once to einsum calls with cached contraction paths."""

    def __init__(self, terms, no):
        import string
        self.no, self.calls = no, []
        for t in terms:
            pool = iter(string.ascii_letters)
            letter = {i: next(pool) for i in (*t.free_indices, *t.summed_indices)}
            ops = [(f.name, tuple(i.space == "occ" for i in f.indices) if f.name in ("v", "f") else None,
                    "".join(letter[i] for i in f.indices)) for f in t.factors]
            out = "".join(letter[i] for i in [*[i for i in t.free_indices if i.space == "vir"],
                                                  *[i for i in t.free_indices if i.space == "occ"]])
            self.calls.append([",".join(s for *_, s in ops) + "->" + out, ops, float(t.coeff), None])

    def __call__(self, tensors):
        o, w = slice(0, self.no), slice(self.no, None)
        total = 0.0
        for call in self.calls:
            expr, ops, coeff, path = call
            arrs = [tensors[n][tuple(o if x else w for x in sl)] if sl else tensors[n] for n, sl, _ in ops]
            if path is None:
                path = call[3] = np.einsum_path(expr, *arrs, optimize="greedy")[0]
            total = total + coeff * np.einsum(expr, *arrs, optimize=path)
        return total


def rcc4(atom="B 0 0 0; H 0 0 1.2324", basis_name="sto-3g", fd_check=True):
    """Spatial Λ-CCSDTQ at a numpy CCSDTQ solve, both from ccgen's equations.

    No code has RCCSDTQ Λ, so the reference is the Λ equations solved by GMRES
    at a converged t, and the check that they are right is the unrelaxed
    energy derivative: dL/dε by complex step against a central difference of
    E_corr under f -> f + εX. X is kept to the oo and vv blocks so f_ov stays
    0 and the canonical-Fock equations stay exact.
    """
    from scipy.sparse.linalg import LinearOperator, gmres
    from pyscf import ao2mo
    from ccgen.generate import generate_cc_equations
    from ccgen.lagrangian import lagrangian_terms, lambda_residual_terms
    from ccgen.optimization.permutation import block_symmetry_group
    from ccgen.spin import spin_adapt_equations

    els = sorted({a.split()[0] for a in atom.split(";")})
    bas = {el: parse_gaussian.load(os.path.join(ROOT, "basis-sets", basis_name), el) for el in els}
    mol = gto.M(atom=atom, basis=bas, cart=True, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    n, no = mf.mo_coeff.shape[1], mol.nelectron // 2
    nv = n - no
    eri = ao2mo.kernel(mol, mf.mo_coeff, compact=False).reshape((n,) * 4)
    v = eri.transpose(0, 2, 1, 3)                 # <pq|rs> = (pr|qs)
    eps = mf.mo_energy

    eqs = spin_adapt_equations(generate_cc_equations("ccsdtq", engine="diagram", canonical_fock=True))
    G = lambda_residual_terms(eqs, "rcc", occ_first=True)
    blocks = []                                    # (key, rank, suffix, names, group)
    for key, terms in G.items():
        r = len(terms[0].free_indices) // 2
        tag = key.split("_", 1)[1] if "_" in key else ""
        names = [i.name for i in terms[0].free_indices]
        group = block_symmetry_group(terms[0], False, tag[:r].count("a") if tag else None)
        # The evaluator writes vir-then-occ, each in free-index order; that must
        # be λ's order within each space for the occ-first transpose to hold.
        for t in eqs[key] + G[key]:
            per_space = [i.name for i in t.free_indices if i.space == "vir"] + \
                        [i.name for i in t.free_indices if i.space == "occ"]
            assert per_space == names[r:] + names[:r], (key, per_space, names)
        blocks.append((key, r, f"{r}_{tag}" if tag else f"{r}", names, group))
    energy = _Terms(eqs["energy"], no)
    T_res = {k: _Terms(eqs[k], no) for k, *_ in blocks}
    L_res = {k: _Terms(G[k], no) for k, *_ in blocks}
    lag = _Terms(lagrangian_terms(eqs, "rcc"), no)

    def occ_first(x, r):
        return np.transpose(x, list(range(r, 2 * r)) + list(range(r)))

    def project(x, names, group):
        return sum(s * np.einsum(f"{''.join(m.get(c, c) for c in names)}->{''.join(names)}", x)
                   for m, s in group) / len(group)

    def denom(r):
        e_o, e_v = eps[:no], eps[no:]
        d = np.zeros((no,) * r + (nv,) * r)
        for k in range(r):
            d = d + np.expand_dims(e_o, [j for j in range(2 * r) if j != k])
            d = d - np.expand_dims(e_v, [j for j in range(2 * r) if j != r + k])
        return d

    D = {k: denom(r) for k, r, *_ in blocks}
    shapes = {k: (no,) * r + (nv,) * r for k, r, *_ in blocks}
    sizes = [int(np.prod(shapes[k])) for k, *_ in blocks]

    def pack(d):
        return np.concatenate([d[k].ravel() for k, *_ in blocks])

    def unpack(x):
        out, off = {}, 0
        for (k, *_), s in zip(blocks, sizes):
            out[k] = x[off:off + s].reshape(shapes[k])
            off += s
        return out

    def t_residual(tensors, amps):
        for k, r, suf, names, group in blocks:
            tensors[f"t{suf}"] = np.transpose(amps[k], list(range(r, 2 * r)) + list(range(r)))
        return {k: project(occ_first(T_res[k](tensors), r), names, group) for k, r, _, names, group in blocks}

    def solve_t(f):
        tensors = {"v": v, "f": f}
        amps = {k: np.zeros(shapes[k]) for k, *_ in blocks}
        # R ≈ R0 + c·D·δ per block; measure c once at t = 0 (DIIS mops up the rest).
        R0, c = t_residual(tensors, amps), {}
        for k, r, _, names, group in blocks:
            delta = project(np.random.default_rng(7).standard_normal(shapes[k]) * 1e-4, names, group)
            trial = dict(amps, **{k: delta})
            dR = t_residual(tensors, trial)[k] - R0[k]
            c[k] = float(np.sum(dR * D[k] * delta) / np.sum((D[k] * delta) ** 2))
        hist_x, hist_e = [], []
        for it in range(200):
            R = t_residual(tensors, amps)
            err = pack(R)
            if np.abs(err).max() < 1e-12:
                break
            stepped = {k: amps[k] - R[k] / (c[k] * D[k]) for k, *_ in blocks}
            hist_x.append(pack(stepped)), hist_e.append(err)
            hist_x, hist_e = hist_x[-8:], hist_e[-8:]
            E = np.array(hist_e) / np.abs(hist_e[-1]).max()
            m = len(E)
            B = -np.ones((m + 1, m + 1))
            B[:m, :m], B[m, m] = E @ E.T, 0.0
            B[:m, :m] /= np.abs(B[:m, :m]).max()
            w = np.linalg.lstsq(B, np.r_[np.zeros(m), -1.0], rcond=None)[0][:m]
            amps = unpack(np.array(hist_x).T @ w)
        else:
            raise RuntimeError("numpy CCSDTQ did not converge")
        return tensors, float(energy(tensors)), it

    tensors, e_corr, its = solve_t(np.diag(eps))
    print(f"{atom} RCCSDTQ/{basis_name}  E_corr={e_corr:.10f}  ({its} iterations)")

    def l_residual(x):
        lam = unpack(x)
        for k, r, suf, names, group in blocks:
            tensors[f"l{suf}"] = project(lam[k], names, group)
        return pack({k: project(occ_first(L_res[k](tensors), r), names, group)
                     for k, r, _, names, group in blocks})

    b = l_residual(np.zeros(sum(sizes)))
    op = LinearOperator((b.size,) * 2, matvec=lambda x: l_residual(x) - b)
    x, info = gmres(op, -b, rtol=1e-13, atol=0.0, restart=300, maxiter=50)
    assert info == 0, f"GMRES did not converge ({info})"
    print(f"  max|R_Λ| = {np.abs(l_residual(x)).max():.1e}")
    for k, r, suf, names, group in blocks:
        print(f"  l{suf} rms {rms(tensors[f'l{suf}']):.10e}")

    if fd_check:
        rng = np.random.default_rng(11)
        X = rng.standard_normal((n, n))
        X = 0.5 * (X + X.T)
        X[:no, no:] = X[no:, :no] = 0.0
        h = 1e-20
        tc = {k: a.astype(complex) for k, a in tensors.items()}
        tc["f"] = tc["f"] + 1j * h * X
        analytic = lag(tc).imag / h
        s = 1e-3
        e = {k: solve_t(np.diag(eps) + k * s * X)[1] for k in (-2, -1, 1, 2)}
        fd = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * s)
        print(f"  dL/dε {analytic:.12e}  FD of E_corr {fd:.12e}  diff {analytic - fd:.1e}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["rcc", "ucc"]
    for name in which:
        {"rcc": rcc, "ucc": ucc, "rcc4": rcc4, "rcc_density": rcc_density,
         "ucc_density": ucc_density}[name]()
