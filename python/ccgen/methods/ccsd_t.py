"""CCSD(T) perturbative-triples generation (docs/CCSD_T_SCOPE.md step 1).

Not a residual: (T) needs two triples-manifold projections of a bare operator
product, no BCH expansion,

    W_ijk^abc = <Phi_ijk^abc | (V_N T2)_C | 0>     connected
    V_ijk^abc = <Phi_ijk^abc | V_N T1 | 0>         disconnected only

and the scalar  E(T) = (1/36) sum (W + V) W / D_ijk^abc  in spin orbitals.
With a canonical reference (f_ov = 0) F_N contributes only through D. The
unrestricted (T) also serves semicanonical ROHF (f_oo, f_vv diagonal, f_ov
not zero), whose V gains the disconnected <Phi_ijk^abc | F_N T2 | 0> =
P f_kc t_ij^ab (docs/ROHF_CC_GENERATED_SCOPE.md step 3).
"""

from __future__ import annotations

import re

from ..algebra import multiply
from ..cluster import build_tn
from ..generate import _generate_manifold_equation
from ..hamiltonian import build_fock_operator, build_two_body_operator
from ..project import AlgebraTerm


def _project_triples(product, connected_only: bool) -> list[AlgebraTerm]:
    # ponytail: no bucket_terms_by_manifold pre-filter. Its block-connectivity
    # test assumes BCH commutator terms (connected by construction) and drops
    # the disconnected V_N T1 product outright; two bare products need no
    # pre-pruning.
    _, _, canonical = _generate_manifold_equation(
        "triples", tuple(product.terms), connected_only,
        collect_denominators=False, permutation_grouping=False,
        exploit_symmetry=False, parallel_workers=1,
    )
    return canonical


def build_ccsd_t_equations(general_fock: bool = False) -> dict[str, list[AlgebraTerm]]:
    """Return ``{"W": [...], "V": [...]}`` triples-manifold term lists.

    ``general_fock`` adds the f_ov part of V (<Phi_ijk^abc | F_N T2 | 0>), which
    a canonical reference zeroes."""
    vn = build_two_body_operator()
    w = _project_triples(multiply(vn, build_tn(2)), connected_only=True)
    # V_N T1 cannot reach triples through a connected product (it tops out at
    # doubles), so the unfiltered projection is the disconnected term alone.
    # Assert it: a connected term here would mean the projector or the
    # connectivity flag is wrong, and it would silently enter E(T).
    v_all = _project_triples(multiply(vn, build_tn(1)), connected_only=False)
    assert all(not t.connected for t in v_all), "connected term in V_N T1 triples"
    assert all({f.name for f in t.factors} == {"t1", "v"} for t in v_all)
    if general_fock:
        # F_N T2 reaches triples only disconnected, through f_ov: the same
        # check as for V_N T1.
        v_f = _project_triples(multiply(build_fock_operator(), build_tn(2)), connected_only=False)
        assert v_f and all(not t.connected for t in v_f), "connected term in F_N T2 triples"
        assert all({f.name for f in t.factors} == {"f", "t2"} for t in v_f)
        v_all = v_all + v_f
    return {"W": w, "V": v_all}


def build_ccsd_t_restricted() -> dict[str, list[AlgebraTerm]]:
    """Closed-shell (T): W and V lowered to spatial orbitals on the aab|aab
    block (a, b, i, j alpha; c, k beta), in spatial t1, t2 (abab) and the
    non-antisymmetrized <pq|rs>.

    That one block carries the whole energy. Closed shell gives aaa = bbb and
    aab = abb, and the all-alpha block is half the full antisymmetrizer over the
    three virtuals applied to the aab block (exact, measured to 4e-14 for both
    W and V):

        X_aaa(abc, ijk) = 1/2 sum_P sign(P) X_aab(P(abc), ijk)

    so with S_blk = sum (W + V) W / D over a block,

        E(T) = (2 S_aaa + 18 S_aab) / 36 = S_aaa / 18 + S_aab / 2.
    """
    from ..spin import spin_adapt_equations

    eqs = build_ccsd_t_equations()
    for terms in eqs.values():
        # spin_adapt_equations assigns the block by slot position over these
        # names; a renamed external would silently land on another block.
        assert {i.name for i in terms[0].free_indices} == set("abcijk")
    return spin_adapt_equations(eqs)


def build_ccsd_t_unrestricted() -> dict[str, list[AlgebraTerm]]:
    """Open-shell (T): W and V on each of the four UCC triples blocks.

    Keys ``W_<tag>`` / ``V_<tag>`` for tag in aaaaaa, aabaab, abbabb, bbbbbb
    (vir a, b, c then occ i, j, k; alpha-before-beta per half). Each mixed block
    stands for 9 index arrangements and each pure block for 1, so

        E(T) = (S_aaa + S_bbb) / 36 + (S_aab + S_abb) / 4,

    with each S over its own alpha/beta denominators. There is no aaa-from-aab
    identity here: alpha and beta orbitals differ.
    """
    from ..spin import ucc_adapt_equations

    eqs = build_ccsd_t_equations(general_fock=True)
    for terms in eqs.values():
        assert {i.name for i in terms[0].free_indices} == set("abcijk")
    return ucc_adapt_equations(eqs)


def emit_planck_ccsd_t_translation_unit() -> str:
    """The restricted (T) TU: W and V over the aab block, in two shapes.

    Full tensors (the oracle) and one-virtual-triple blocks (production),
    emitted from the same lowered terms through the same per-term product text.

    ``compute_ccsd_t_W_residual`` / ``compute_ccsd_t_V_residual`` each return a
    Tensor6D (i, j, k, a, b, c) from spatial t1/t2 (ArbitraryOrderRCCAmplitudes)
    and the physicist ERI blocks; ``src/post_hf/cc/ccsd_t.cpp`` contracts E(T).
    The emitter parses its ``method`` as a CC level, so the kernels are emitted
    under ``ccsd`` with targets ``t_W`` / ``t_V``.
    """
    from ..emit.planck_tensor_cpp import _emit_kernel

    eqs = build_ccsd_t_restricted()
    parts = [
        "// Auto-generated by ccgen (python/ccgen/methods/ccsd_t.py)",
        "// CCSD(T) W and V, restricted (aab|aab block) and unrestricted (four t3 blocks),",
        "// as full o^3 v^3 tensors (the oracle) and as o^3 blocks per virtual triple.",
        "",
        "#include <algorithm>",
        "",
        '#include "post_hf/cc/tensor_backend.h"',
        '#include "post_hf/cc/generated_arbitrary_runtime.h"',
        "",
        "namespace HartreeFock::Correlation::CC",
        "{",
        "",
    ]
    for target in ("W", "V"):
        parts.append(_emit_kernel("ccsd", f"t_{target}", eqs[target], force_arbitrary=True))
        parts.append("")
    # W for all six orderings of a triple at once (production); V per ordering.
    parts.append(_emit_triple_kernel("W", eqs["W"]))
    parts.append("")
    parts.append(_emit_block_kernel("V", eqs["V"]))
    parts.append("")
    # Unrestricted (UCCSD(T)): the same two shapes per t3 block. The types they
    # use exist in every build; only running ucc2 needs -DPLANCK_CC_UCC=ON.
    ueqs = build_ccsd_t_unrestricted()
    for key, terms in ueqs.items():
        parts.append(_emit_kernel("ccsd", f"t_{key}", terms, force_arbitrary=True, ucc=True))
        parts.append("")
        # W per item as shared GEMMs (U4); V stays per term (~2 % of (T)).
        if key.startswith("V_"):
            parts.append(_emit_block_kernel(key, terms, ucc=True))
            parts.append("")
    parts.append(_emit_ucc_triple_kernels(ueqs))
    parts.append("")
    parts.append("} // namespace HartreeFock::Correlation::CC")
    from ..emit.planck_tensor_cpp import with_gemm_include
    return with_gemm_include("\n".join(parts))


# The six orderings of a virtual triple (v0, v1, v2), as positions into it:
# ordering p binds (a, b, c) = (v[P[0]], v[P[1]], v[P[2]]). Must match kPerms in
# src/post_hf/cc/ccsd_t.cpp, which reads block p as that ordering.
TRIPLE_ORDERINGS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))

_INDEX_TOKEN = re.compile(r"\b([ijkabcdl])\b")
_T2_READ = re.compile(r"\bt2\(([^()]*)\)")


def _swap_t2_pair(expr: str) -> str:
    """`t2(p, q, r, s)` -> `t2(q, p, s, r)`: the same value in spatial RCC."""
    def swap(m):
        p, q, r, s = (x.strip() for x in m.group(1).split(","))
        return f"t2({q}, {p}, {s}, {r})"
    return _T2_READ.sub(swap, expr)


def _emit_triple_kernel(target: str, terms) -> str:
    """W (or V) for all six orderings of one virtual triple, into out[6 * o^3].

    Each ordering's block is the same 24 terms with (a, b, c) bound to a
    different arrangement of the triple, and each term is an o^3 elementary
    block (one contraction of two factors) up to a renaming of i, j, k. Over
    the six orderings the 144 term evaluations hit only 24 distinct elementary
    blocks, so each is computed once and every (ordering, term) adds it with
    its occupied indices transposed. The blocks are GEMMs on layouts made once
    per (T) by the emitted ``prepare_ccsd_t_triple_layouts``, so the result
    equals the per-ordering kernel to roundoff, not bitwise; it does not
    depend on the thread count.
    """
    from ..emit.planck_tensor_cpp import (
        _amplitude_view_bindings, _coeff_literal, _map_factor, _orbital_count_preamble)

    keys: dict[tuple, int] = {}  # elementary block -> slot
    key_text: list[tuple] = []   # per slot: (factor texts, summed bound)
    adds: list[list[tuple]] = [[] for _ in TRIPLE_ORDERINGS]  # per ordering: (slot, coeff, occ map)
    for p, perm in enumerate(TRIPLE_ORDERINGS):
        vmap = {"a": f"v{perm[0]}", "b": f"v{perm[1]}", "c": f"v{perm[2]}"}
        for term in terms:
            assert len(term.summed_indices) == 1 and len(term.factors) == 2, term
            s = term.summed_indices[0]
            assert s.name in "dl", s
            sign, exprs = 1, []
            for f in term.factors:
                fs, e = _map_factor(f, None, True)
                sign *= fs
                exprs.append(e)
            # Occupied externals renamed u0, u1, u2 by first appearance, so terms
            # equal up to an i, j, k renaming share one block. The t2 read is
            # taken in whichever spelling under t2(i,j,a,b) = t2(j,i,b,a) gives
            # the smaller key, so a block and its t2 partner share one slot:
            # 24 blocks per triple -> 12, PySCF's count.
            best = None
            for spelling in (exprs, [_swap_t2_pair(e) for e in exprs]):
                occ: list[str] = []
                for e in spelling:
                    occ += [x for x in _INDEX_TOKEN.findall(e) if x in "ijk" and x not in occ]
                assert sorted(occ) == ["i", "j", "k"], occ
                rename = {x: f"u{n}" for n, x in enumerate(occ)} | vmap | {s.name: s.name}
                cand = tuple(_INDEX_TOKEN.sub(lambda m: rename[m.group(1)], e) for e in spelling)
                if best is None or cand < best[0]:
                    best = (cand, occ)
            key, occ = best
            if key not in keys:
                keys[key] = len(key_text)
                key_text.append((key, s.name, "nv" if s.name == "d" else "no"))
            adds[p].append((keys[key], term.coeff * sign, occ))

    # Step 1a (docs/CCSD_T_SIZE_SCOPE.md, 10c): every operand is read from a
    # layout made once per (T), where each slice a triple needs is contiguous,
    # so the elementary blocks are GEMMs on views with no per-triple gathers.
    # Only these two block shapes occur; anything else is a generator change.
    ovvv_block = re.compile(r"^t2\(u0, u1, d, (v\d)\)$"), re.compile(r"^mo_blocks\.ovvv\(u2, d, (v\d), (v\d)\)$")
    ooov_block = re.compile(r"^t2\(l, u0, (v\d), (v\d)\)$"), re.compile(r"^mo_blocks\.ooov\(u1, u2, l, (v\d)\)$")
    gemms: list[str] = []
    for slot, (exprs, s, _) in enumerate(key_text):
        ta, tb = ovvv_block if s == "d" else ooov_block
        ma = next(filter(None, (ta.match(e) for e in exprs)), None)
        mb = next(filter(None, (tb.match(e) for e in exprs)), None)
        assert ma and mb, f"unexpected (T) block shape: {exprs}"
        dst = f"Eigen::Map<RowMat>(&e[{slot} * o3], no * no, no).noalias() = "
        if s == "d":
            # e(u0 u1, u2) = t2(u0, u1, d, x) ovvv(u2, d, x', y'): (o^2 x v)(v x o).
            x, (xp, yp) = ma.group(1), mb.groups()
            gemms += [
                f"    // Elementary block {slot}: {' * '.join(exprs)}",
                "    " + dst + f"Eigen::Map<const RowMat>(&lay.t2_xpqr[{x} * o2 * nv], no * no, nv) *"
                f" Eigen::Map<const RowMat>(&lay.ovvv_xydu[(static_cast<std::size_t>({xp}) * nv + {yp}) * nv * no], nv, no);",
            ]
        else:
            # e(u0, u1 u2) = t2(l, u0, x, y) ooov(u1, u2, l, z): (o x o)^T (o x o^2).
            (x, y), z = ma.groups(), mb.group(1)
            dst = f"Eigen::Map<RowMat>(&e[{slot} * o3], no, no * no).noalias() = "
            gemms += [
                f"    // Elementary block {slot}: {' * '.join(exprs)}",
                "    " + dst + f"Eigen::Map<const RowMat>(&lay.t2_xypq[({x} * nv + {y}) * o2], no, no).transpose() *"
                f" Eigen::Map<const RowMat>(&lay.ooov_zluv[{z} * o3], no, no * no);",
            ]

    lines = [
        "// Layouts for compute_ccsd_t_W_triple, made once per (T): every slice a",
        "// triple reads is contiguous. t2(p, q, r, x) at [x][p][q][r] and",
        "// t2(p, q, x, y) at [x][y][p][q] (o^2 v^2 each), ovvv(u, d, x, y) at",
        "// [x][y][d][u] (o v^3, the size of ovvv), ooov(u, v, l, z) at [z][l][u][v].",
        "struct CCSDTripleLayouts",
        "{",
        "    std::vector<double> t2_xpqr, t2_xypq, ovvv_xydu, ooov_zluv;",
        "};",
        "",
        "CCSDTripleLayouts prepare_ccsd_t_triple_layouts(",
        "    const RCCReference &reference,",
        "    const TensorCCBlockCache &mo_blocks,",
        "    const ArbitraryOrderRCCAmplitudes &amplitudes)",
        "{",
    ]
    lines += _orbital_count_preamble(False)
    lines += _amplitude_view_bindings(terms)
    lines += [
        "    const std::size_t o2 = static_cast<std::size_t>(no) * no;",
        "    CCSDTripleLayouts lay;",
        "    lay.t2_xpqr.resize(o2 * nv * nv);",
        "    lay.t2_xypq.resize(o2 * nv * nv);",
        "    lay.ovvv_xydu.resize(static_cast<std::size_t>(no) * nv * nv * nv);",
        "    lay.ooov_zluv.resize(o2 * no * nv);",
        "#ifdef USE_OPENMP",
        "#pragma omp parallel for schedule(static)",
        "#endif",
        "    for (int x = 0; x < nv; ++x)",
        "    {",
        "        for (int p = 0; p < no; ++p)",
        "        for (int q = 0; q < no; ++q)",
        "        for (int r = 0; r < nv; ++r)",
        "            lay.t2_xpqr[((static_cast<std::size_t>(x) * no + p) * no + q) * nv + r] = t2(p, q, r, x);",
        "        for (int y = 0; y < nv; ++y)",
        "        {",
        "            for (int p = 0; p < no; ++p)",
        "            for (int q = 0; q < no; ++q)",
        "                lay.t2_xypq[((static_cast<std::size_t>(x) * nv + y) * no + p) * no + q] = t2(p, q, x, y);",
        "            for (int d = 0; d < nv; ++d)",
        "            for (int u = 0; u < no; ++u)",
        "                lay.ovvv_xydu[((static_cast<std::size_t>(x) * nv + y) * nv + d) * no + u] ="
        " mo_blocks.ovvv(u, d, x, y);",
        "        }",
        "        for (int l = 0; l < no; ++l)",
        "        for (int u = 0; u < no; ++u)",
        "        for (int v = 0; v < no; ++v)",
        "            lay.ooov_zluv[((static_cast<std::size_t>(x) * no + l) * no + u) * no + v] ="
        " mo_blocks.ooov(u, v, l, x);",
        "    }",
        "    return lay;",
        "}",
        "",
        f"void compute_ccsd_t_{target}_triple(",
        "    int v0, int v1, int v2,",
        "    const RCCReference &reference,",
        "    const CCSDTripleLayouts &lay,",
        "    double *out)",
        "{",
    ]
    lines += _orbital_count_preamble(False)
    lines += [
        "    const std::size_t o2 = static_cast<std::size_t>(no) * no;",
        "    const std::size_t o3 = o2 * no;",
        f"    std::fill(out, out + {len(TRIPLE_ORDERINGS)} * o3, 0.0);",
        "    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;",
        "    static thread_local std::vector<double> e, t;",
        f"    if (e.size() < {len(key_text)} * o3) e.resize({len(key_text)} * o3);",
        "    if (t.size() < o3) t.resize(o3);",
    ]
    lines += gemms
    # Assembly: per ordering, the terms reading their blocks in the same
    # occupied order are summed contiguously, then added once through that
    # transposition (identity: straight into out). Fixed order, so the result
    # does not depend on the thread count.
    for p, perm in enumerate(TRIPLE_ORDERINGS):
        lines += [
            f"    // Ordering {p}: (a, b, c) = (v{perm[0]}, v{perm[1]}, v{perm[2]})",
            "    {",
            f"        double *w = out + {p} * o3;",
        ]
        groups: dict[tuple, list] = {}
        for slot, coeff, occ in adds[p]:
            groups.setdefault(tuple(occ), []).append((slot, coeff))
        for occ, members in groups.items():
            rhs = " ".join(f"+ {_coeff_literal(c)}e[{sl} * o3 + x]" for sl, c in members).replace("+ -", "- ")
            rhs = rhs[2:] if rhs.startswith("+ ") else "-" + rhs[2:]
            if occ == ("i", "j", "k"):
                lines += [
                    "        for (std::size_t x = 0; x < o3; ++x)",
                    f"            w[x] += {rhs};",
                ]
                continue
            u = f"(static_cast<std::size_t>({occ[0]}) * no + {occ[1]}) * no + {occ[2]}"
            lines += [
                "        for (std::size_t x = 0; x < o3; ++x)",
                f"            t[x] = {rhs};",
                "        for (int i = 0; i < no; ++i)",
                "        for (int j = 0; j < no; ++j)",
                "        for (int k = 0; k < no; ++k)",
                f"            w[(static_cast<std::size_t>(i) * no + j) * no + k] += t[{u}];",
            ]
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


_UCC_TOKEN = re.compile(r"\b([a-z]\d?)\b")


def _emit_ucc_triple_kernels(ueqs) -> str:
    """UCC W blocks as shared elementary GEMMs (U4, docs/CCSD_T_SIZE_SCOPE.md).

    Every UCC W term is one contraction of two factors over one summed index
    with fixed virtuals a, b, c, so per (a, b, c) it is an o^3 elementary block
    e(u0, u1, u2) = sum_s A[u's of A, s] B[s, u's of B], up to a renaming of
    the occupied externals (u numbered by first appearance, so A holds the
    lower ones). Terms equal up to that renaming share one block, computed once
    as a GEMM and added through each term's occupied order: 16-18 loop nests
    per item become 6-10 GEMMs.

    Each factor read (a same-spin ERI read is the antisymmetrized difference
    `_map_factor` writes) gets a layout made once per (T): [its fixed virtuals]
    then [A's occupied][summed] or [summed][B's occupied], so every slice an
    item reads is contiguous. Layouts are shared across blocks by a canonical
    text (virtuals x0.., occupied p0.., summed s).

    Emits the `UCCSDTripleLayouts` struct, `prepare_ucc_ccsd_t_triple_layouts`,
    and `compute_ucc_ccsd_t_W_<tag>_triple(a, b, c, reference, lay, out)`, whose
    `out` is the (i, j, k) block the per-term `_block` kernel wrote. Not bitwise
    equal to it (GEMM order); independent of the thread count.
    """
    from ..emit.planck_tensor_cpp import (
        _amplitude_view_bindings, _coeff_literal, _eri_view_bindings, _map_factor,
        _orbital_count_preamble)
    from ..spin import ucc_term_index_spins

    def dim(space, spin):
        return ("no" if space == "occ" else "nv") + spin

    def sub(text, mapping):
        return _UCC_TOKEN.sub(lambda m: mapping.get(m.group(1), m.group(1)), text)

    def flat(names, dims):
        expr = f"static_cast<std::size_t>({names[0]})"
        for n, d in zip(names[1:], dims[1:]):
            expr = f"({expr} * {d} + {n})"
        return expr

    layouts: dict[tuple, dict] = {}   # (canonical text, role) -> layout
    kernels: list[str] = []
    all_terms = []
    for key in sorted(k for k in ueqs if k.startswith("W_")):
        tag, terms = key[2:], ueqs[key]
        all_terms += terms
        spins = ucc_term_index_spins(terms[0])
        out_dims = {x: dim("occ", spins[x]) for x in "ijk"}
        slots: dict[tuple, int] = {}
        gemms: list[str] = []
        adds: list[tuple] = []        # (slot, coeff, occupied order)
        for term in terms:
            assert len(term.summed_indices) == 1 and len(term.factors) == 2, term
            s_idx = term.summed_indices[0]
            s = s_idx.name
            tsp = ucc_term_index_spins(term)
            sign, exprs = 1, []
            for f in term.factors:
                fs, e = _map_factor(f, None, True)
                sign *= fs
                exprs.append(e)
            occ: list[str] = []
            for e in exprs:
                for x in _UCC_TOKEN.findall(e):
                    if x in "ijk" and x not in occ:
                        occ.append(x)
            assert sorted(occ) == ["i", "j", "k"], occ
            ren = {x: f"u{n}" for n, x in enumerate(occ)}
            ktext = tuple(sub(e, ren) for e in exprs)
            space = {ren[x]: "occ" for x in occ} | {s: s_idx.space} | {v: "vir" for v in "abc"}
            kspin = {ren[x]: tsp[x] for x in occ} | {s: tsp[s]} | {v: tsp[v] for v in "abc"}
            if ktext not in slots:
                slots[ktext] = len(slots)
                sides = []
                for role, e in zip("AB", ktext):
                    names: list[str] = []
                    for x in _UCC_TOKEN.findall(e):
                        if x not in names and x in kspin:
                            names.append(x)
                    us = sorted(x for x in names if x.startswith("u"))
                    vs = [x for x in names if x in "abc"]
                    assert s in names and us, (e, names)
                    canon = ({v: f"x{n}" for n, v in enumerate(vs)}
                             | {u: f"p{n}" for n, u in enumerate(us)} | {s: "s"})
                    order = vs + (us + [s] if role == "A" else [s] + us)
                    dims = [dim(space[x], kspin[x]) for x in order]
                    lid = (sub(e, canon), role)
                    if lid not in layouts:
                        layouts[lid] = {"name": f"L{len(layouts)}", "expr": lid[0],
                                        "order": [canon[x] for x in order], "dims": dims}
                    tail = dims[len(vs):]
                    off = (f"{flat(vs, dims[:len(vs)])} * {' * '.join(tail)}" if vs else "0")
                    sides.append((layouts[lid]["name"], off,
                                  " * ".join(dim("occ", kspin[u]) for u in us),
                                  dim(space[s], kspin[s])))
                (la, oa, rows, sdim), (lb, ob, cols, _) = sides
                gemms += [
                    f"    // Elementary block {slots[ktext]}: {' * '.join(ktext)}",
                    f"    Eigen::Map<RowMat>(&e[{slots[ktext]} * o3], {rows}, {cols}).noalias() ="
                    f" Eigen::Map<const RowMat>(lay.{la}.data() + {oa}, {rows}, {sdim}) *"
                    f" Eigen::Map<const RowMat>(lay.{lb}.data() + {ob}, {sdim}, {cols});",
                ]
            adds.append((slots[ktext], term.coeff * sign, tuple(occ)))

        ni, nj, nk = (out_dims[x] for x in "ijk")
        body = [
            f"void compute_ucc_ccsd_t_W_{tag}_triple(",
            "    int a, int b, int c,",
            "    const UCCReference &reference,",
            "    const UCCSDTripleLayouts &lay,",
            "    double *out)",
            "{",
        ]
        body += _orbital_count_preamble(True)
        body += ["    (void)a; (void)b; (void)c; (void)nva; (void)nvb;",
                 f"    const std::size_t o3 = static_cast<std::size_t>({ni}) * {nj} * {nk};",
                 "    std::fill(out, out + o3, 0.0);",
                 "    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;",
                 "    static thread_local std::vector<double> e, t;",
                 f"    if (e.size() < {len(slots)} * o3) e.resize({len(slots)} * o3);",
                 "    if (t.size() < o3) t.resize(o3);"]
        body += gemms
        # Terms reading their blocks in the same occupied order are summed
        # contiguously, then added once through that order. Fixed order, so
        # the result does not depend on the thread count.
        groups: dict[tuple, list] = {}
        for slot, coeff, occ in adds:
            groups.setdefault(occ, []).append((slot, coeff))
        for occ, members in groups.items():
            rhs = " ".join(f"+ {_coeff_literal(c)}e[{sl} * o3 + x]" for sl, c in members).replace("+ -", "- ")
            rhs = rhs[2:] if rhs.startswith("+ ") else "-" + rhs[2:]
            if occ == ("i", "j", "k"):
                body += ["    for (std::size_t x = 0; x < o3; ++x)", f"        out[x] += {rhs};"]
                continue
            src = flat(list(occ), [out_dims[x] for x in occ])
            body += ["    for (std::size_t x = 0; x < o3; ++x)", f"        t[x] = {rhs};",
                     f"    for (int i = 0; i < {ni}; ++i)",
                     f"    for (int j = 0; j < {nj}; ++j)",
                     f"    for (int k = 0; k < {nk}; ++k)",
                     f"        out[{flat(['i', 'j', 'k'], [ni, nj, nk])}] += t[{src}];"]
        body.append("}")
        kernels.append("\n".join(body))

    lines = [
        "// Layouts for compute_ucc_ccsd_t_W_<tag>_triple, made once per (T): each",
        "// factor read, indexed [fixed virtuals][rows][cols] as its GEMM reads it.",
        "struct UCCSDTripleLayouts",
        "{",
        "    std::vector<double> " + ", ".join(L["name"] for L in layouts.values()) + ";",
        "};",
        "",
        "UCCSDTripleLayouts prepare_ucc_ccsd_t_triple_layouts(",
        "    const UCCReference &reference,",
        "    const TensorCCBlockCache &mo_blocks,",
        "    const ArbitraryOrderRCCAmplitudes &amplitudes)",
        "{",
    ]
    lines += _orbital_count_preamble(True)
    lines += _amplitude_view_bindings(all_terms)
    lines += _eri_view_bindings(all_terms)
    lines.append("    UCCSDTripleLayouts lay;")
    for L in layouts.values():
        order, dims = L["order"], L["dims"]
        lines += [f"    lay.{L['name']}.resize(static_cast<std::size_t>({' * '.join(dims)}));",
                  "#ifdef USE_OPENMP",
                  "#pragma omp parallel for schedule(static)",
                  "#endif"]
        lines += [f"    for (int {n} = 0; {n} < {d}; ++{n})" for n, d in zip(order, dims)]
        lines.append(f"        lay.{L['name']}[{flat(order, dims)}] = {L['expr']};")
    lines += ["    return lay;", "}", ""]
    return "\n".join(lines + kernels)


def _emit_block_kernel(target: str, terms, ucc: bool = False) -> str:
    """One (a, b, c) block of W or V: o^3 doubles over (i, j, k), row-major.

    The virtual externals are function parameters, so only the occupied
    externals and the summed index are looped. Each term's accumulation text is
    ``_term_coeff_product``, the same string the full-tensor kernel uses. With
    ``ucc`` the loop bounds, the out strides and the ERI views are per spin, and
    the symbol is ``compute_ucc_ccsd_t_<target>_block``.
    """
    from ..emit.planck_tensor_cpp import (
        _amplitude_view_bindings, _eri_view_bindings, _fock_view_bindings, _loop_bound,
        _orbital_count_preamble, _term_coeff_product)
    from ..spin import ucc_term_index_spins

    prefix = "ucc_" if ucc else ""
    spins = ucc_term_index_spins(terms[0]) if ucc else {}
    ni, nj, nk = (_loop_bound(next(x for x in terms[0].free_indices if x.name == n),
                              spins.get(n)) for n in "ijk")
    lines = [
        f"void compute_{prefix}ccsd_t_{target}_block(",
        "    int a, int b, int c,",
        f"    const {'UCCReference' if ucc else 'RCCReference'} &reference,",
        "    const TensorCCBlockCache &mo_blocks,",
        "    const ArbitraryOrderRCCAmplitudes &amplitudes,",
        "    double *out)",
        "{",
    ]
    lines += _orbital_count_preamble(ucc)
    lines += [f"    (void){n};" for n in (("nva", "nvb") if ucc else ("nv",))]
    lines.append(f"    std::fill(out, out + static_cast<std::size_t>({ni}) * {nj} * {nk}, 0.0);")
    lines += _amplitude_view_bindings(terms)
    if ucc:
        lines += _eri_view_bindings(terms)
        lines += _fock_view_bindings(terms)
    for n, term in enumerate(terms, 1):
        occ = [i for i in term.free_indices if i.space == "occ"]
        vir = [i for i in term.free_indices if i.space == "vir"]
        # The parameters bind a, b, c and out is laid out over i, j, k: a
        # renamed external would read the wrong slot silently.
        assert [i.name for i in occ] == ["i", "j", "k"], occ
        assert sorted(i.name for i in vir) == ["a", "b", "c"], vir
        term_spins = ucc_term_index_spins(term) if ucc else {}
        assert all(term_spins.get(x) == spins.get(x) for x in "abcijk"), term_spins
        lines.append(f"    // Term {n}")
        for idx in occ:
            lines.append(f"    for (int {idx.name} = 0; {idx.name} < "
                         f"{_loop_bound(idx, term_spins.get(idx.name))}; ++{idx.name})")
        lines.append("    {")
        product = _term_coeff_product(term, term.factors, None, True)
        slot = f"out[(static_cast<std::size_t>(i) * {nj} + j) * {nk} + k]"
        if term.summed_indices:
            lines.append("        double acc = 0.0;")
            for idx in term.summed_indices:
                lines.append(
                    f"        for (int {idx.name} = 0; {idx.name} < "
                    f"{_loop_bound(idx, term_spins.get(idx.name))}; ++{idx.name})")
            lines.append(f"            acc += {product};")
            lines.append(f"        {slot} += acc;")
        else:
            lines.append(f"        {slot} += {product};")
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines)
