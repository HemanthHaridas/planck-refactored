#!/usr/bin/env python3
"""Independent four-way coupled-cluster residual equivalence validation (V04, V05 / P1-02).

Runs `build/planck-cc-residual-validation --dump-dir <tmpdir>` and compares
elementwise residuals at identical nonzero trial amplitudes across four
independent evaluators:
  1. Independent Python determinant-space similarity transformation
       R_mu = <Phi_mu| e^{-T} H e^{T} |Phi_0>
  2. Wick-generated expressions (ccgen, engine='wick')
  3. Diagram-generated expressions (ccgen, diagram_manifold_terms)
  4. Spin-adapted compiled C++ kernels (Planck's generated runtime)

Reports max absolute error (eps_max) and normalized L2 error (eps_rel) for
every rank and higher-Sz sector.
"""
from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ccgen.generate import generate_cc_equations  # noqa: E402
from ccgen.tests.residual_eval import residual_einsum  # noqa: E402


def _err_metrics(a: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    diff = a - ref
    max_abs = float(np.max(np.abs(diff)))
    denom = max(1.0, float(np.linalg.norm(ref)))
    rel = float(np.linalg.norm(diff)) / denom
    max_sig = float(np.max(np.abs(ref)))
    return max_abs, rel, max_sig


def _popcount_below(det: int, orb: int) -> int:
    return (det & ((1 << orb) - 1)).bit_count()


def _apply_ann(det: int, orb: int) -> tuple[int, float] | None:
    if not (det & (1 << orb)):
        return None
    sgn = 1.0 if (_popcount_below(det, orb) & 1) == 0 else -1.0
    return det ^ (1 << orb), sgn


def _apply_cre(det: int, orb: int) -> tuple[int, float] | None:
    if det & (1 << orb):
        return None
    sgn = 1.0 if (_popcount_below(det, orb) & 1) == 0 else -1.0
    return det | (1 << orb), sgn


def _apply_excitation(det: int, occ: tuple[int, ...], virt: tuple[int, ...]) -> tuple[int, float] | None:
    cur = det
    phase = 1.0
    for i in occ:
        res = _apply_ann(cur, i)
        if res is None:
            return None
        cur, s = res
        phase *= s
    for a in reversed(virt):
        res = _apply_cre(cur, a)
        if res is None:
            return None
        cur, s = res
        phase *= s
    return cur, phase


def _lift_spin_orbital_amplitudes(
    n_occ_sp: int,
    n_virt_sp: int,
    rank: int,
    spatial_blocks: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Lift Planck spatial RCC amplitude blocks (occ..., vir...) into full
    antisymmetric spin-orbital tensors in (occ_so..., vir_so...) order."""
    n_occ_so = 2 * n_occ_sp
    n_virt_so = 2 * n_virt_sp
    out: dict[str, np.ndarray] = {}

    # Rank 1: aa and bb
    t1_sp = spatial_blocks["t1"]
    t1_so = np.zeros((n_occ_so, n_virt_so))
    t1_so[0::2, 0::2] = t1_sp
    t1_so[1::2, 1::2] = t1_sp
    out["t1"] = t1_so

    # Helper to scatter an (n_a alpha, n_b beta) representative spatial tensor
    # into all spin permutations of that (n_a, n_b) signature (plus spin-flip).
    def scatter_block(target: np.ndarray, block: np.ndarray, n_a: int, r: int) -> None:
        # Canonical half-mask: 0 for alpha, 1 for beta.
        n_b = r - n_a
        base_spins = (0,) * n_a + (1,) * n_b

        def perms_with_parity(seq):
            # All permutations of positions [0..r-1] along with parity.
            for perm in itertools.permutations(range(r)):
                inv = sum(1 for u in range(r) for v in range(u + 1, r) if perm[u] > perm[v])
                yield perm, (1.0 if (inv & 1) == 0 else -1.0)

        # Unique spin assignments with n_a alphas and n_b betas:
        seen_spin_tuples = set()
        occ_assignments = []
        for perm, sgn in perms_with_parity(base_spins):
            sp_tup = tuple(base_spins[p] for p in perm)
            # Keep only one canonical permutation per distinct spin pattern; the
            # spatial indices already carry antisymmetry within equal-spin slots.
            # Actually: mapping base slot k -> output slot q = perm^{-1}(k):
            # A[out_0, ..., out_{r-1}] = sgn * block[out_{perm_inv[0]}, ...]
            if sp_tup in seen_spin_tuples:
                continue
            seen_spin_tuples.add(sp_tup)
            # Verify base_spins[perm[q]] == sp_tup[q]:
            # Map output indices back to canonical alpha-then-beta order:
            alphas = [q for q, s in enumerate(sp_tup) if s == 0]
            betas = [q for q, s in enumerate(sp_tup) if s == 1]
            # Order of output positions to bring alphas before betas:
            order = alphas + betas
            inv = sum(1 for u in range(r) for v in range(u + 1, r) if order[u] > order[v])
            p_sgn = 1.0 if (inv & 1) == 0 else -1.0
            occ_assignments.append((sp_tup, order, p_sgn))

        for sp_occ, ord_occ, sgn_o in occ_assignments:
            for sp_vir, ord_vir, sgn_v in occ_assignments:
                # Reorder block axes (which are in alpha-then-beta order) to
                # output axes matching sp_occ, sp_vir.
                # Specifically, output slot q has canonical axis index pos_in_order(q).
                inv_o = [0] * r
                for canon_pos, out_pos in enumerate(ord_occ):
                    inv_o[out_pos] = canon_pos
                inv_v = [0] * r
                for canon_pos, out_pos in enumerate(ord_vir):
                    inv_v[out_pos] = r + canon_pos
                transposed = np.transpose(block, tuple(inv_o) + tuple(inv_v)) * (sgn_o * sgn_v)
                sl = tuple(slice(s, None, 2) for s in sp_occ + sp_vir)
                target[sl] = transposed

    if rank >= 2:
        t2_sp = spatial_blocks["t2"]
        t2_so = np.zeros((n_occ_so,) * 2 + (n_virt_so,) * 2)
        scatter_block(t2_so, t2_sp, 1, 2)
        # All-alpha (aaaa) and all-beta (bbbb) from bra antisymmetrization:
        t2_same = t2_sp - np.transpose(t2_sp, (0, 1, 3, 2))
        t2_so[0::2, 0::2, 0::2, 0::2] = t2_same
        t2_so[1::2, 1::2, 1::2, 1::2] = t2_same
        out["t2"] = t2_so

    if rank >= 3:
        t3_sp = spatial_blocks["t3"]
        t3_so = np.zeros((n_occ_so,) * 3 + (n_virt_so,) * 3)
        scatter_block(t3_so, t3_sp, 2, 3)  # aabaab
        # Spin-flip of aabaab is bbabba -> transpose (2,0,1 | 5,3,4) puts the
        # single alpha slot first into canonical abbabb order (sign (+1)*(+1) = +1).
        scatter_block(t3_so, np.transpose(t3_sp, (2, 0, 1, 5, 3, 4)), 1, 3)  # abbabb
        # aaaaaa and bbbbbb via bra-only antisymmetrization from aabaab:
        t3_same = np.zeros_like(t3_sp)
        for q in range(2, -1, -1):
            order = [x for x in range(3) if x != q] + [q]
            inv = [order.index(x) for x in range(3)]
            sgn = 1.0 if ((2 - q) & 1) == 0 else -1.0
            t3_same += sgn * np.transpose(t3_sp, (0, 1, 2) + tuple(3 + x for x in inv))
        t3_so[0::2, 0::2, 0::2, 0::2, 0::2, 0::2] = t3_same
        t3_so[1::2, 1::2, 1::2, 1::2, 1::2, 1::2] = t3_same
        out["t3"] = t3_so

    if rank >= 4:
        t4_aabb = spatial_blocks["t4"]
        t4_aaab = spatial_blocks["t_aaabaaab"]
        t4_so = np.zeros((n_occ_so,) * 4 + (n_virt_so,) * 4)
        scatter_block(t4_so, t4_aabb, 2, 4)  # aabbaabb
        scatter_block(t4_so, t4_aaab, 3, 4)  # aaabaaab
        # Spin-flip of aaabaaab is bbbabbba -> transpose (3,0,1,2 | 7,4,5,6) gives
        # canonical abbbabbb order with parity (-1)^3 * (-1)^3 = +1.
        scatter_block(t4_so, np.transpose(t4_aaab, (3, 0, 1, 2, 7, 4, 5, 6)), 1, 4)  # abbbabbb
        # aaaaaaaa and bbbbbbbb via bra-only antisymmetrization from aaabaaab:
        t4_same = np.zeros_like(t4_aaab)
        for q in range(3, -1, -1):
            order = [x for x in range(4) if x != q] + [q]
            inv = [order.index(x) for x in range(4)]
            sgn = 1.0 if ((3 - q) & 1) == 0 else -1.0
            t4_same += sgn * np.transpose(t4_aaab, (0, 1, 2, 3) + tuple(4 + x for x in inv))
        t4_so[0::2, 0::2, 0::2, 0::2, 0::2, 0::2, 0::2, 0::2] = t4_same
        t4_so[1::2, 1::2, 1::2, 1::2, 1::2, 1::2, 1::2, 1::2] = t4_same
        out["t4"] = t4_so

    return out


def _python_determinant_residuals(
    h1_so: np.ndarray,
    g2_so: np.ndarray,
    n_occ_so: int,
    n_mo_so: int,
    t_so: dict[str, np.ndarray],
    rank: int,
) -> tuple[float, dict[int, np.ndarray]]:
    """Independent determinant-space R_mu = <Phi_mu| e^{-T} H e^{T} |Phi_0>
    in the exact Sz=0 Slater-determinant manifold."""
    from scipy import sparse

    n_occ_a = n_occ_so // 2
    alpha_orbs = range(0, n_mo_so, 2)
    beta_orbs = range(1, n_mo_so, 2)
    dets = []
    det_to_idx: dict[int, int] = {}
    for occ_a in itertools.combinations(alpha_orbs, n_occ_a):
        ma = 0
        for p in occ_a:
            ma |= 1 << p
        for occ_b in itertools.combinations(beta_orbs, n_occ_a):
            m = ma
            for p in occ_b:
                m |= 1 << p
            det_to_idx[m] = len(dets)
            dets.append(m)

    ndet = len(dets)
    ref_det = (1 << n_occ_so) - 1
    ref_idx = det_to_idx[ref_det]

    # Precompute sparse nilpotent cluster operator T in determinant space.
    rows_t: list[int] = []
    cols_t: list[int] = []
    vals_t: list[float] = []
    for r in range(1, rank + 1):
        t_arr = t_so[f"t{r}"]
        for occ_i in itertools.combinations(range(n_occ_so), r):
            n_a_o = sum(1 for p in occ_i if (p & 1) == 0)
            for virt_a in itertools.combinations(range(n_occ_so, n_mo_so), r):
                n_a_v = sum(1 for a in virt_a if (a & 1) == 0)
                if n_a_o != n_a_v:
                    continue
                val = float(t_arr[occ_i + tuple(a - n_occ_so for a in virt_a)])
                if abs(val) <= 1e-16:
                    continue
                om = 0
                for p in occ_i:
                    om |= 1 << p
                vm = 0
                for a in virt_a:
                    vm |= 1 << a
                for idx, d in enumerate(dets):
                    if (d & om) == om and (d & vm) == 0:
                        d_new, ph = _apply_excitation(d, occ_i, virt_a)
                        j = det_to_idx.get(d_new)
                        if j is not None:
                            rows_t.append(j)
                            cols_t.append(idx)
                            vals_t.append(val * ph)
    t_mat = sparse.csr_matrix((vals_t, (rows_t, cols_t)), shape=(ndet, ndet), dtype=np.float64)

    def apply_exp_T(vec: np.ndarray, sign: float) -> np.ndarray:
        out = vec.copy()
        term = vec.copy()
        for k in range(1, n_occ_so + 1):
            term = (sign / float(k)) * (t_mat @ term)
            out += term
            if float(np.linalg.norm(term)) < 1e-15:
                break
        return out

    # Matrix-free Slater-Condon action H |psi>.
    def apply_H(psi: np.ndarray) -> np.ndarray:
        sigma = np.zeros(ndet, dtype=np.float64)
        all_mask = (1 << n_mo_so) - 1
        for idx, c in enumerate(psi):
            if abs(c) < 1e-16:
                continue
            d = dets[idx]
            occ = [p for p in range(n_mo_so) if (d >> p) & 1]
            unocc = [a for a in range(n_mo_so) if not ((d >> a) & 1)]

            # Diagonal
            e_diag = 0.0
            for p in occ:
                e_diag += h1_so[p, p]
            for iu, p in enumerate(occ):
                for q in occ[iu + 1 :]:
                    e_diag += g2_so[p, q, p, q]
            sigma[idx] += c * e_diag

            # Singles: a_r^\dagger a_p (same spin only for Sz=0)
            for p in occ:
                d1, ph1 = _apply_ann(d, p)
                sp = p & 1
                for r in unocc:
                    if (r & 1) != sp:
                        continue
                    d2, ph2 = _apply_cre(d1, r)
                    j = det_to_idx.get(d2)
                    if j is None:
                        continue
                    val = h1_so[r, p]
                    for q in occ:
                        if q != p:
                            val += g2_so[r, q, p, q]
                    sigma[j] += c * ph1 * ph2 * val

            # Doubles: a_r^\dagger a_s^\dagger a_q a_p  (p < q, r < s, spin-conserving)
            for iu, p in enumerate(occ):
                d1, ph1 = _apply_ann(d, p)
                for q in occ[iu + 1 :]:
                    d2, ph2 = _apply_ann(d1, q)
                    sp_occ = (p & 1) + (q & 1)
                    for iv, r in enumerate(unocc):
                        sr = r & 1
                        for s in unocc[iv + 1 :]:
                            if sr + (s & 1) != sp_occ:
                                continue
                            d3, ph3 = _apply_cre(d2, s)
                            d4, ph4 = _apply_cre(d3, r)
                            j = det_to_idx.get(d4)
                            if j is not None:
                                sigma[j] += c * ph1 * ph2 * ph3 * ph4 * g2_so[r, s, p, q]
        return sigma

    phi0 = np.zeros(ndet, dtype=np.float64)
    phi0[ref_idx] = 1.0
    psi = apply_exp_T(phi0, +1.0)
    sigma = apply_H(psi)
    bar_h = apply_exp_T(sigma, -1.0)

    e_elec = float(bar_h[ref_idx])
    # Subtract SCF electronic energy to get E_corr.
    e_scf_elec = sum(h1_so[i, i] for i in range(n_occ_so)) + 0.5 * sum(
        g2_so[i, j, i, j] for i in range(n_occ_so) for j in range(n_occ_so)
    )
    e_corr = e_elec - float(e_scf_elec)

    # Extract full spin-orbital residual tensors R_r(occ..., vir...)
    n_virt_so = n_mo_so - n_occ_so
    r_so: dict[int, np.ndarray] = {}
    for r in range(1, rank + 1):
        arr = np.zeros((n_occ_so,) * r + (n_virt_so,) * r, dtype=np.float64)
        for occ_i in itertools.combinations(range(n_occ_so), r):
            n_a_o = sum(1 for p in occ_i if (p & 1) == 0)
            for virt_a in itertools.combinations(range(n_occ_so, n_mo_so), r):
                if sum(1 for a in virt_a if (a & 1) == 0) != n_a_o:
                    continue
                d_exc, ph_ref = _apply_excitation(ref_det, occ_i, virt_a)
                val = ph_ref * float(bar_h[det_to_idx[d_exc]])
                # Fill all antisymmetric permutations of occ_i and virt_a.
                for po in itertools.permutations(range(r)):
                    inv_o = sum(1 for u in range(r) for v in range(u + 1, r) if po[u] > po[v])
                    so = 1.0 if (inv_o & 1) == 0 else -1.0
                    oo = tuple(occ_i[k] for k in po)
                    for pv in itertools.permutations(range(r)):
                        inv_v = sum(1 for u in range(r) for v in range(u + 1, r) if pv[u] > pv[v])
                        sv = 1.0 if (inv_v & 1) == 0 else -1.0
                        vv = tuple(virt_a[k] - n_occ_so for k in pv)
                        arr[oo + vv] = so * sv * val
        r_so[r] = arr
    return e_corr, r_so


def _extract_spatial_block(r_so: np.ndarray, rank: int, spin_half: str) -> np.ndarray:
    spins = tuple(0 if ch == "a" else 1 for ch in spin_half) * 2
    return r_so[tuple(slice(s, None, 2) for s in spins)]


def main() -> int:
    exe = ROOT / "build" / "planck-cc-residual-validation"
    if not exe.is_file():
        print(f"FAIL: missing executable {exe}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            [str(exe), "--dump-dir", str(tmp_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            return proc.returncode
        print(proc.stdout.strip())

        # Pre-generate Wick (CCSD, CCSDT) and Diagram (CCSD, CCSDT, CCSDTQ) equations.
        wick_ccsd = generate_cc_equations("ccsd", engine="wick")
        wick_ccsdt = generate_cc_equations("ccsdt", engine="wick")
        diag_ccsd_eqs = generate_cc_equations("ccsd", engine="diagram")
        diag_ccsdt_eqs = generate_cc_equations("ccsdt", engine="diagram")
        diag_ccsdtq_eqs = generate_cc_equations("ccsdtq", engine="diagram")
        diag_ccsd = {
            "energy": list(diag_ccsd_eqs["energy"]),
            1: list(diag_ccsd_eqs["singles"]),
            2: list(diag_ccsd_eqs["doubles"]),
        }
        diag_ccsdt = {
            "energy": list(diag_ccsdt_eqs["energy"]),
            1: list(diag_ccsdt_eqs["singles"]),
            2: list(diag_ccsdt_eqs["doubles"]),
            3: list(diag_ccsdt_eqs["triples"]),
        }
        diag_ccsdtq = {
            "energy": list(diag_ccsdtq_eqs["energy"]),
            1: list(diag_ccsdtq_eqs["singles"]),
            2: list(diag_ccsdtq_eqs["doubles"]),
            3: list(diag_ccsdtq_eqs["triples"]),
            4: list(diag_ccsdtq_eqs["quadruples"]),
        }
        diag_by_rank = {2: diag_ccsd, 3: diag_ccsdt, 4: diag_ccsdtq}
        wick_by_rank = {2: wick_ccsd, 3: wick_ccsdt}

        cdirs = sorted(p for p in tmp_path.iterdir() if p.is_dir())
        if not cdirs:
            print("FAIL: planck-cc-residual-validation dumped no residual cases", file=sys.stderr)
            return 1

        failures = 0
        for cdir in cdirs:
            meta = json.loads((cdir / "meta.json").read_text())
            name = meta["name"]
            rank = meta["rank"]
            no, nv, nmo = meta["n_occ"], meta["n_virt"], meta["n_mo"]
            no_so, nv_so, nmo_so = 2 * no, 2 * nv, 2 * nmo

            f_sp = np.fromfile(cdir / "fock_spatial.bin", dtype=np.float64).reshape(nmo, nmo)
            eri_chem = np.fromfile(cdir / "eri_chem.bin", dtype=np.float64).reshape(nmo, nmo, nmo, nmo)

            # Build spin-orbital Fock and antisymmetrized physicist ERIs <pq||rs>.
            f_so = np.zeros((nmo_so, nmo_so), dtype=np.float64)
            f_so[0::2, 0::2] = f_sp
            f_so[1::2, 1::2] = f_sp

            v_so = np.zeros((nmo_so, nmo_so, nmo_so, nmo_so), dtype=np.float64)
            # Chemists' (pr|qs) -> <pq|rs> = eri_chem.transpose(0, 2, 1, 3)
            v_phys_sp = eri_chem.transpose(0, 2, 1, 3)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    v_so[s1::2, s2::2, s1::2, s2::2] += v_phys_sp
                    v_so[s1::2, s2::2, s2::2, s1::2] -= v_phys_sp.transpose(0, 1, 3, 2)

            # Bare h1_so = f_so - sum_i <pi||qi>
            h1_so = f_so - np.einsum("piqi->pq", v_so[:, :no_so, :, :no_so])

            spatial_amps = {}
            for r in range(1, rank + 1):
                dims = (no,) * r + (nv,) * r
                spatial_amps[f"t{r}"] = np.fromfile(cdir / f"t{r}.bin", dtype=np.float64).reshape(dims)
            for tag in meta["sectors"]:
                dims = (no,) * rank + (nv,) * rank
                spatial_amps[f"t_{tag}"] = np.fromfile(cdir / f"t_{tag}.bin", dtype=np.float64).reshape(dims)

            t_so_occ_vir = _lift_spin_orbital_amplitudes(no, nv, rank, spatial_amps)
            # ccgen residual_einsum uses (vir..., occ...) layout.
            t_ccgen = {
                k: np.transpose(v, tuple(range(r, 2 * r)) + tuple(range(r)))
                for r in range(1, rank + 1)
                for k, v in [(f"t{r}", t_so_occ_vir[f"t{r}"])]
            }
            tensors_ccgen = {"v": v_so, "f": f_so, **t_ccgen}

            # 1. Independent Python determinant-space reference
            e_pydet, r_pydet_so = _python_determinant_residuals(
                h1_so, v_so, no_so, nmo_so, t_so_occ_vir, rank
            )

            # 2 & 3. Diagram & Wick evaluators
            diag_src = diag_by_rank[rank]
            wick_src = wick_by_rank.get(rank)
            e_diag = float(sum(residual_einsum(t, no_so, nv_so, tensors=tensors_ccgen) for t in diag_src["energy"]))
            if wick_src is not None:
                e_wick = float(sum(residual_einsum(t, no_so, nv_so, tensors=tensors_ccgen) for t in wick_src["energy"]))
            else:
                e_wick = None

            print(
                f"\n[four-way] {name} (rank={rank}, no_so={no_so}, nv_so={nv_so}): "
                f"E_corr cpp={meta['e_corr_cpp']:.12f} pydet={e_pydet:.12f} diag={e_diag:.12f}"
                + (f" wick={e_wick:.12f}" if e_wick is not None else "")
            )
            if abs(meta["e_corr_cpp"] - e_pydet) > 1e-11 or abs(e_diag - e_pydet) > 1e-11:
                failures += 1
            if e_wick is not None and abs(e_wick - e_pydet) > 1e-11:
                failures += 1

            names_by_rank = {1: "singles", 2: "doubles", 3: "triples", 4: "quadruples"}
            spin_halves = {1: "a", 2: "ab", 3: "aab", 4: "aabb"}

            diag_so_by_rank: dict[int, np.ndarray] = {}
            for r in range(1, rank + 1):
                dims = (no,) * r + (nv,) * r
                r_cpp = np.fromfile(cdir / f"r{r}_cpp.bin", dtype=np.float64).reshape(dims)
                r_det = np.fromfile(cdir / f"r{r}_det.bin", dtype=np.float64).reshape(dims)
                r_pydet = _extract_spatial_block(r_pydet_so[r], r, spin_halves[r])

                r_diag_vo = sum(residual_einsum(t, no_so, nv_so, tensors=tensors_ccgen) for t in diag_src[r])
                r_diag_so = np.transpose(r_diag_vo, tuple(range(r, 2 * r)) + tuple(range(r)))
                diag_so_by_rank[r] = r_diag_so
                r_diag = _extract_spatial_block(r_diag_so, r, spin_halves[r])

                m_cpp_pydet = _err_metrics(r_cpp, r_pydet)
                m_diag_pydet = _err_metrics(r_diag, r_pydet)
                m_det_pydet = _err_metrics(r_det, r_pydet)

                line = (
                    f"  rank {r} ({spin_halves[r]*2:8s}): "
                    f"cpp-pydet=({m_cpp_pydet[0]:.2e},{m_cpp_pydet[1]:.2e}) "
                    f"diag-pydet=({m_diag_pydet[0]:.2e},{m_diag_pydet[1]:.2e}) "
                    f"cppdet-pydet=({m_det_pydet[0]:.2e},{m_det_pydet[1]:.2e})"
                )
                if wick_src is not None:
                    r_wick_vo = sum(
                        residual_einsum(t, no_so, nv_so, tensors=tensors_ccgen)
                        for t in wick_src[names_by_rank[r]]
                    )
                    r_wick_so = np.transpose(r_wick_vo, tuple(range(r, 2 * r)) + tuple(range(r)))
                    r_wick = _extract_spatial_block(r_wick_so, r, spin_halves[r])
                    m_wick_pydet = _err_metrics(r_wick, r_pydet)
                    line += f" wick-pydet=({m_wick_pydet[0]:.2e},{m_wick_pydet[1]:.2e})"
                    if m_wick_pydet[0] > 1e-11 or m_wick_pydet[1] > 1e-11:
                        failures += 1
                print(line)
                for m in (m_cpp_pydet, m_diag_pydet, m_det_pydet):
                    if m[0] > 1e-11 or m[1] > 1e-11 or m[2] <= 1e-6:
                        failures += 1

            for tag in meta["sectors"]:
                dims = (no,) * rank + (nv,) * rank
                r_cpp = np.fromfile(cdir / f"r_{tag}_cpp.bin", dtype=np.float64).reshape(dims)
                r_pydet = _extract_spatial_block(r_pydet_so[rank], rank, tag[:rank])
                r_diag_so = diag_so_by_rank[rank]
                r_diag = _extract_spatial_block(r_diag_so, rank, tag[:rank])
                m_cpp_pydet = _err_metrics(r_cpp, r_pydet)
                m_diag_pydet = _err_metrics(r_diag, r_pydet)
                n_a_sec = sum(1 for ch in tag[:rank] if ch == "a")
                n_b_sec = rank - n_a_sec
                physically_populated = (no >= n_a_sec and no >= n_b_sec and nv >= n_a_sec and nv >= n_b_sec)
                note = "" if physically_populated else " [pauli-empty]"
                print(
                    f"  sector ({rank}, {tag}): "
                    f"cpp-pydet=({m_cpp_pydet[0]:.2e},{m_cpp_pydet[1]:.2e}) "
                    f"diag-pydet=({m_diag_pydet[0]:.2e},{m_diag_pydet[1]:.2e}){note}"
                )
                for m in (m_cpp_pydet, m_diag_pydet):
                    if m[0] > 1e-11 or m[1] > 1e-11 or (physically_populated and m[2] <= 1e-6):
                        failures += 1

        if failures:
            print(f"\nFAILED: {failures} residual checks exceeded tolerance", file=sys.stderr)
            return 1
        print("\ncc_residual_equivalence: ALL FOUR-WAY CHECKS PASSED")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
