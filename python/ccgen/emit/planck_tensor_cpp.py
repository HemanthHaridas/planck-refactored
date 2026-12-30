"""Planck-specific C++ emitter for coupled-cluster tensor kernels.

The generic ``cpp_loops`` backend emits abstract ``F/V/R`` accessors. This
backend targets the concrete tensor objects already present in Planck's CC
implementation:

- ``RCCReference`` / ``UCCReference`` (one per family) for Fock blocks
- ``TensorCCBlockCache`` for ERI blocks
- ``DenominatorCache`` for orbital-energy denominators
- ``RCCSDAmplitudes`` / ``RCCSDTAmplitudes`` for cluster amplitudes
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import os
import re
from typing import Sequence, TYPE_CHECKING

from ..cluster import parse_cc_level
from ..indices import Index
from ..lowering import (
    LoweredTensorFactor,
    RestrictedClosedShellTerm,
    lower_equations_restricted_closed_shell,
    lower_term_restricted_closed_shell,
)
from ..project import AlgebraTerm
from ..spin import ucc_term_index_spins
from ..tensors import SPATIAL_ERI_SYMMETRIES, Tensor

if TYPE_CHECKING:
    from ..optimization.intermediates import IntermediateSpec


_CANONICAL_ERI_BLOCKS: dict[str, tuple[str, str, str, str]] = {
    "oooo": ("o", "o", "o", "o"),
    "ooov": ("o", "o", "o", "v"),
    "oovv": ("o", "o", "v", "v"),
    "ovov": ("o", "v", "o", "v"),
    "ovvo": ("o", "v", "v", "o"),
    "ovvv": ("o", "v", "v", "v"),
    "vvvv": ("v", "v", "v", "v"),
}

# These are the symmetries _map_eri_tensor may use to route an abstract `v`
# factor to a canonical mo_blocks block. `mo_blocks` holds the NON-antisymmetrized
# spatial physicist integral <pq|rs> (built by build_tensor_cc_block_cache;
# rebound to physicist for the generated-kernel path in
# generated_arbitrary_prepare.cpp). Its only genuine index symmetries for real
# orbitals are the four +1 relations below: identity, particle swap <qp|sr>,
# bra<->ket <rs|pq>, and their product <sr|qp>. They cover all 16 four-index o/v
# patterns (verified), so no coverage is lost.
#
# The four antisymmetric single-swap relations <qp|rs> = -<pq|rs> and
# <pq|sr> = -<pq|rs> hold ONLY for the antisymmetrized <pq||rs> the spin-ORBITAL
# equations use -- NOT for these spatial blocks. Emitting them produced reads like
# `oovv(l,k,c,d)` with a bogus sign, which was the residual-emit defect: the
# energy kernel (identity-perm oovv reads only) was exact while the doubles/
# quadruples residuals were wrong. Do NOT re-add the -1 perms.
# Shared with the lowering path (D5): both resolve SPATIAL blocks, and keeping
# two copies is what let one of them carry the invalid -1 relations.
_ERI_SYMMETRY_PERMUTATIONS = SPATIAL_ERI_SYMMETRIES


def eri_permutation_preserves_block(block_tag: str, perm: tuple[int, ...]) -> bool:
    """U3.0 -- is `perm` a valid symmetry of the UCC spin block `block_tag`?

    The four permutations above are symmetries of the SPATIAL physicist integral
    `<pq|rs>`, and applying them is sound as long as there is one such integral.
    Under UCC there are three (`v_aaaa`, `v_abab`, `v_bbbb`), and a permutation
    that reorders the indices also reorders their SPINS. It is therefore usable on
    a block only when it maps that block's spin string to itself; otherwise it
    relates the block to a DIFFERENT one and using it silently reads the wrong
    integral with permuted indices.

    Measured on the current CCSD UCC manifold, with `_ERI_SYMMETRY_PERMUTATIONS`
    applied spin-blindly as it is today:

        identity          (0,1,2,3)   abab -> abab   valid      92 reads
        particle <qp|sr>  (1,0,3,2)   abab -> baba   INVALID    24 reads
        bra<->ket <rs|pq> (2,3,0,1)   abab -> abab   valid      13 reads
        product <sr|qp>   (3,2,1,0)   abab -> baba   INVALID    13 reads

    i.e. 37 of 142 mixed-block reads currently use a symmetry that holds only for
    `baba`. Same-spin blocks are unaffected: every permutation of `aaaa` is `aaaa`,
    which is why this never surfaced on the RCC path (one block, all four valid).

    Verified numerically on random real orbitals rather than by tag algebra alone:
    `baba == abab.transpose(1,0,3,2)`, `abab` IS invariant under `(2,3,0,1)`, and
    `abab` is NOT invariant under `(1,0,3,2)`.

    `baba` is deliberately NOT a stored block -- it is `abab` under the particle
    swap, so storing it would cost ~33% more ERI memory to avoid one explicit swap
    at the point of use.
    """
    if len(perm) != len(block_tag):
        raise ValueError(
            f"eri_permutation_preserves_block: permutation of length {len(perm)} "
            f"cannot apply to block tag {block_tag!r} of length {len(block_tag)}")
    return "".join(block_tag[i] for i in perm) == block_tag


def eri_permutations_for_block(
    block_tag: str | None,
) -> tuple[tuple[tuple[int, int, int, int], int], ...]:
    """The subset of `_ERI_SYMMETRY_PERMUTATIONS` usable on `block_tag`.

    `block_tag=None` is the RCC path (a bare `v` with no spin resolution), which
    keeps all four -- there is a single spatial tensor and nothing to leave.
    """
    if block_tag is None:
        return _ERI_SYMMETRY_PERMUTATIONS
    return tuple(
        (perm, sign) for perm, sign in _ERI_SYMMETRY_PERMUTATIONS
        if eri_permutation_preserves_block(block_tag, perm))


def _space_char(idx: Index) -> str:
    if idx.space == "occ":
        return "o"
    if idx.space == "vir":
        return "v"
    return "g"


def _loop_bound(idx: Index, spin: str | None = None) -> str:
    """The C++ loop bound for one index.

    U3b.2a: under UCC the bound is spin-resolved -- an alpha-occupied index runs
    to ``noa`` and a beta-occupied one to ``nob``, and under UHF those differ.
    ``spin`` is ``'a'``/``'b'`` (from ``ucc_term_index_spins``) or ``None`` on the
    RCC path, where one (n_occ, n_virt) pair covers every index and the emitted
    text must stay byte-identical.
    """
    suffix = spin if spin in ("a", "b") else ""
    if idx.space == "occ":
        return "no" + suffix
    if idx.space == "vir":
        return "nv" + suffix
    return "n"


def _orbital_count_preamble(ucc: bool) -> list[str]:
    """The `const int` orbital-count declarations at the top of a kernel.

    U3b.2b: RCC reads the single (n_occ, n_virt) pair off `orbital_partition`.
    UCC cannot -- `build_ucc_fock_blocks` deliberately leaves `orbital_partition`
    DEFAULT, because it holds one pair and an unrestricted partition needs four
    (filling it with either spin's counts is the plausible-wrong-answer shortcut
    U3b.1 explicitly rejects). So UCC declares the four spin-resolved counts that
    U3b.2a's loop bounds and U3b.2c's allocations refer to.

    The four public members are read directly rather than through
    `occupied_count('a')` / `virtual_count('b')`. Those return
    `std::expected<int, std::string>` and would need an unwrap at every kernel
    preamble for an error path that cannot fire: the emitter writes the spin
    literal itself, so a non-'a'/'b' spin is unreachable by construction. The
    accessors stay the checked entry point for callers whose spin is data.
    """
    if not ucc:
        return [
            "    const int no = reference.orbital_partition.n_occ;",
            "    const int nv = reference.orbital_partition.n_virt;",
        ]
    return [
        "    const int noa = reference.n_occ_alpha;",
        "    const int nob = reference.n_occ_beta;",
        "    const int nva = reference.n_virt_alpha;",
        "    const int nvb = reference.n_virt_beta;",
    ]


def _reference_type(ucc: bool) -> str:
    """The C++ reference type a kernel of this family takes
    (docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md B1): an RCC kernel reads the
    spin-free partition and Fock blocks, a UCC kernel the spin counts and
    spin-resolved blocks, and each type carries only its own."""
    return "UCCReference" if ucc else "RCCReference"


def _coeff_literal(coeff: Fraction) -> str:
    value = float(coeff)
    if value == int(value):
        integer = int(value)
        if integer == 1:
            return ""
        if integer == -1:
            return "-"
        return f"{integer} * "
    return f"{value} * "


def _tensor_type(rank: int) -> str:
    if rank == 0:
        return "double"
    if rank == 2:
        return "Tensor2D"
    if rank == 4:
        return "Tensor4D"
    if rank == 6:
        return "Tensor6D"
    if rank > 0:
        return "TensorND"
    raise ValueError(f"Unsupported tensor rank {rank} for Planck emitter")


def _is_supported_tensor_rank(rank: int) -> bool:
    return rank >= 0


def _dims_expr(
    indices: Sequence[Index],
    result_type: str | None = None,
    spins: dict[str, str] | None = None,
) -> str:
    """The extents for a result allocation.

    U3b.2c: under UCC each extent is spin-resolved, so `doubles_abab` allocates
    `(noa, nob, nva, nvb)` rather than four copies of one pair. `spins` maps index
    name -> 'a'/'b' (from `ucc_term_index_spins`); absent or unmapped indices fall
    back to the RCC `no`/`nv`, which is what keeps that emit byte-identical.

    Folded in with U3b.2b rather than shipped separately: 2b removes the
    `const int no/nv` declarations, so leaving the allocations spin-blind emits a
    TU that does not compile ("use of undeclared identifier 'no'", 16 errors on
    the CCSD UCC TU). The two are one atomic change.
    """
    result_type = result_type or _tensor_type(len(indices))
    spins = spins or {}
    dims: list[str] = []
    for idx in indices:
        suffix = spins.get(idx.name, "")
        if suffix not in ("a", "b"):
            suffix = ""
        if idx.space == "occ":
            dims.append("no" + suffix)
        elif idx.space == "vir":
            dims.append("nv" + suffix)
        else:
            raise ValueError(
                "Planck emitter only supports occupied/virtual tensors, "
                f"got index {idx!r}"
            )
    if result_type == "TensorND":
        return "std::vector<int>{" + ", ".join(dims) + "}, 0.0"
    return ", ".join(dims) + ", 0.0"


def _inverse_permutation(perm: Sequence[int]) -> tuple[int, ...]:
    inverse = [0] * len(perm)
    for i, value in enumerate(perm):
        inverse[value] = i
    return tuple(inverse)


def _source_tensor(factor: Tensor | LoweredTensorFactor) -> Tensor:
    if isinstance(factor, LoweredTensorFactor):
        return factor.source
    return factor


def _access_indices(factor: Tensor | LoweredTensorFactor) -> tuple[Index, ...]:
    if isinstance(factor, LoweredTensorFactor):
        return factor.spatial_indices
    return _source_tensor(factor).indices


def _block_needs_explicit_exchange(block_tag: str | None) -> bool:
    """Does a `v` read on this spin block need an explicit exchange term?

    U5.4. THE CONVENTION, stated in one place because having it implicit on both
    sides is what let the two halves disagree:

        every array in the UCC block cache stores the PLAIN <pq|rs>.

    The UCC algebra means the ANTISYMMETRIZED <pq||rs> when it writes `v_aaaa` --
    `ucc_integrate_term_antisym` is documented as integrating "for REAL
    ANTISYMMETRIC tensors", and the energy manifold carries ONE same-spin term at
    coefficient 1/4 with no exchange partner, which only balances for <pq||rs>.
    So the exchange has to appear somewhere. It appears HERE, in the emitted text,
    rather than being folded into the stored array.

    WHY THIS SIDE, and not by antisymmetrizing the cache:

    1. `<pq||rs> = <pq|rs> - <pq|sr>` requires slots 2 and 3 to be interchangeable,
       which holds only when they carry the SAME spin. For a mixed block the
       exchange partner is a different tensor SHAPE -- `oovv_abab` is
       (noa, nob, nva, nvb) and its partner would be (noa, nob, nvb, nva), which
       the array cannot even hold. So antisymmetrizing the cache is not one
       transform over a vocabulary; it is a conditional applied to a subset,
       leaving one accessor with two meanings and no marker saying which.
    2. `ucc_blocks.cpp` already states the rule this would break: the four
       antisymmetric single-swap relations "hold only for the ANTISYMMETRIZED
       <pq||rs> ... do not add them here either". `kEriSymmetries` is built on
       that premise and would be invalid for exactly the blocks that changed.
    3. Three landed C++ gates assert on the plain blocks -- U3.4's MP2 limit
       (which writes the exchange by hand as `gab - gba`), U5.2c's UMP2 energy,
       and the structural rebind gate. Antisymmetrizing under them keeps them
       passing while silently changing what they mean.

    The 2-index Fock blocks are unaffected: they are plain on both sides already.
    Mixed 4-index blocks are unaffected because the algebra gives them no exchange
    partner -- `abab` appears at coefficient 1, not 1/4.

    Returns False on the RCC path (`block_tag is None`), where a single spatial
    ERI tensor serves every read and the closed-shell equations already carry
    their own exchange structure.
    """
    if block_tag is None:
        return False
    return len(set(block_tag)) == 1


def _resolve_eri_block_name(
    spaces: tuple[str, ...],
    block_tag: str | None,
) -> str | None:
    """The stored block one o/v pattern resolves to, or None if unreachable.

    Shares the search with `_resolve_eri_read` so the bound views and the emitted
    reads cannot disagree about which arrays a kernel touches.
    """
    permutations = eri_permutations_for_block(block_tag)
    for block_name, block_spaces in _canonical_eri_blocks_for(block_tag).items():
        for perm, _sign in permutations:
            if tuple(block_spaces[i] for i in perm) == tuple(spaces):
                return block_name
    return None


def _resolve_eri_read(
    spaces: tuple[str, ...],
    names: Sequence[str],
    block_tag: str | None,
) -> tuple[int, str] | None:
    """Resolve one o/v pattern to `(sign, "array(args)")`, or None if unreachable.

    The block search, factored out of `_map_eri_tensor` so the antisymmetrization
    partner can go through exactly the same routing as the direct read rather
    than reusing the direct read's array and argument order.
    """
    permutations = eri_permutations_for_block(block_tag)
    for block_name, block_spaces in _canonical_eri_blocks_for(block_tag).items():
        for perm, sign in permutations:
            if tuple(block_spaces[i] for i in perm) != tuple(spaces):
                continue
            inverse = _inverse_permutation(perm)
            reordered = [names[i] for i in inverse]
            return sign, f"{_eri_read(block_tag, block_name)}({', '.join(reordered)})"
    return None


def _map_eri_tensor(
    tensor: Tensor | LoweredTensorFactor,
    block_tag: str | None = None,
) -> tuple[int, str]:
    """Route an abstract `v` factor to a stored mo_blocks array.

    `block_tag` (U3.2) is the UCC spin block (`"abab"`), or None on the RCC path
    where a single spatial ERI tensor serves every read. It does two things, and
    doing only the first is worse than doing neither:

    1. Routes to the block's OWN array (`v_abab` -> `v_abab.oovv`), rather than
       collapsing all three spin blocks onto `mo_blocks.oovv`.
    2. Restricts the symmetry search to the permutations that are actually
       symmetries of that block (U3.0). Two of the four map `abab` to `baba`, so
       using them would read the right array with permuted indices -- a quieter
       wrong answer than the name collapse, and one that fixing (1) alone would
       have introduced.
    """
    if isinstance(tensor, LoweredTensorFactor):
        if "g" in tensor.spatial_block:
            raise NotImplementedError(
                "General-space ERI blocks are not supported in Planck output: "
                f"{tensor.source!r}"
            )
        return (
            tensor.phase,
            f"{_eri_read(block_tag, tensor.spatial_block)}("
            f"{', '.join(idx.name for idx in tensor.spatial_indices)})",
        )

    tensor_obj = _source_tensor(tensor)
    spaces = tuple(_space_char(idx) for idx in tensor_obj.indices)
    if "g" in spaces:
        raise NotImplementedError(
            "General-space ERI blocks are not supported in Planck output: "
            f"{tensor_obj!r}"
        )

    names = [idx.name for idx in tensor_obj.indices]
    direct = _resolve_eri_read(spaces, names, block_tag)
    if direct is not None:
        sign, direct_expr = direct
        if not _block_needs_explicit_exchange(block_tag):
            return sign, direct_expr

        # U5.4 / R5: `v_aaaa` means the ANTISYMMETRIZED <pq||rs>, but the stored
        # array holds the plain <pq|rs>, so the exchange is emitted here.
        #
        # `<pq||rs> = <pq|rs> - <pq|sr>` swaps the two KET slots of the PHYSICIST
        # integral. The partner is then re-resolved through the SAME block search
        # as the direct read, because the ket-swapped PATTERN is generally a
        # DIFFERENT stored block reached by a DIFFERENT permutation.
        #
        # R4: the original fix swapped the last two ARGUMENT POSITIONS of the
        # direct read instead. That coincides with the ket swap only when it
        # stays inside one space (oooo/oovv/vvvv) and is wrong on
        # ooov/ovov/ovvv, where it crosses occ/vir and indexes the wrong array --
        # e.g. <ic|ka> (ovov) has ket-swapped partner <ic|ak> (ovvo), which the
        # old code read out of `ovov`. Half the emitted exchange pairs were
        # affected.
        ex_spaces = (spaces[0], spaces[1], spaces[3], spaces[2])
        ex_names = [names[0], names[1], names[3], names[2]]
        partner = _resolve_eri_read(ex_spaces, ex_names, block_tag)
        if partner is None:
            raise NotImplementedError(
                f"No Planck ERI block mapping for the exchange partner pattern "
                f"{''.join(ex_spaces)} in spin block {block_tag!r} "
                f"(direct pattern {''.join(spaces)})")
        partner_sign, partner_expr = partner
        # The partner carries its own permutation sign; fold it against the
        # direct read's so the emitted subtraction has the right relative sign.
        joiner = "-" if partner_sign * sign > 0 else "+"
        return sign, f"({direct_expr} {joiner} {partner_expr})"

    raise NotImplementedError(
        f"No Planck ERI block mapping available for pattern "
        f"{''.join(spaces)}"
        + (f" in spin block {block_tag!r}" if block_tag else "")
        + f" in {tensor_obj!r}"
    )


def _fock_read(block_tag: str | None, space: str, *names: str) -> str:
    """The C++ expression reading one Fock element.

    RCC reads the reference member directly (`reference.f_ov(i, a)`). UCC reads a
    per-spin view bound once per kernel (`f_aa_ov(i, a)`), the same shape as the
    spin-blocked ERI reads and the amplitude sector views. Must agree with
    `_fock_view_bindings`, which declares these names.
    """
    args = ", ".join(names)
    if block_tag is None:
        return f"reference.f_{space}({args})"
    return f"f_{block_tag}_{space}({args})"


def _fock_blocks_used(terms) -> list[tuple[str, str]]:
    """Distinct (space, spin tag) Fock blocks referenced across `terms`.

    `vo` is normalized to `ov` here exactly as `_map_factor` does, so the bound
    set and the reads cannot disagree about whether a `vo` read needs its own
    view (it does not -- the Fock is symmetric).
    """
    used: set[tuple[str, str]] = set()
    for term in terms:
        for factor in term.factors:
            obj = _source_tensor(factor)
            m = re.fullmatch(r"f_([ab]+)", obj.name)
            if not m:
                continue
            spaces = tuple(_space_char(idx) for idx in obj.indices)
            if spaces == ("o", "o"):
                space = "oo"
            elif spaces == ("v", "v"):
                space = "vv"
            else:
                space = "ov"
            used.add((space, m.group(1)))
    return sorted(used)


def _fock_view_bindings(terms, indent: int = 4) -> list[str]:
    """C++ lines binding one spin-resolved Fock view per (space, tag) used.

    Empty on the RCC path, where every `f` is a bare `reference.f_<space>` read.
    """
    pad = " " * indent
    return [
        f'{pad}const auto &f_{tag}_{space} = '
        f'*reference.spin_block("{space}", "{tag}").value();'
        for space, tag in _fock_blocks_used(terms)
    ]


def _canonical_eri_blocks_for(block_tag: str | None) -> dict[str, tuple[str, ...]]:
    """The stored canonical blocks available to `block_tag`.

    U3.2. RCC uses the seven `_CANONICAL_ERI_BLOCKS`, whose 8-fold orbit reaches
    all 16 o/v patterns. A UCC block cannot: two of the four permutations are not
    its symmetries (U3.0), so its orbits are smaller and more of them are needed
    to cover the same patterns. Measured on the CCSD UCC manifold, a mixed block
    reaches only 11 of 16 patterns from the seven, and four of the five it misses
    (`oovo`, `vooo`, `vovo`, `vovv`) are patterns the residuals actually read.

    So the block set is DERIVED from the tag's own symmetry group rather than
    shared: every four-index pattern is offered as a candidate, and the search in
    `_map_eri_tensor` picks the first whose orbit contains the requested pattern.
    That yields 6 stored arrays for a same-spin tag and 10 for a mixed one -- the
    same counts `build_ucc_spin_block_cache` (U3.1) is driven with, and the same
    counts `test_ucc_eri_symmetry` pins. The three sets must agree; they are one
    fact on three sides of the codegen boundary.
    """
    if block_tag is None:
        return _CANONICAL_ERI_BLOCKS

    permutations = eri_permutations_for_block(block_tag)
    blocks: dict[str, tuple[str, ...]] = {}
    covered: set[tuple[str, ...]] = set()
    # Deterministic order, and canonical members chosen occupied-first so the
    # names stay recognizable (`oovv`, not `vvoo`).
    for pattern in sorted(itertools.product("ov", repeat=4)):
        spaces = tuple(pattern)
        if spaces in covered:
            continue
        orbit = {tuple(spaces[i] for i in perm) for perm, _ in permutations}
        covered |= orbit
        blocks["".join(spaces)] = spaces
    return blocks


def _eri_read(block_tag: str | None, space: str) -> str:
    """The C++ expression naming the stored ERI array for (space, spin block).

    RCC reads the cache member directly (`mo_blocks.oovv`). UCC reads a per-block
    view bound once at the top of the kernel (`v_abab_oovv`), mirroring how the
    arbitrary-order amplitudes bind `t<rank>_<tag>` -- same mechanism, not a
    parallel one. Must agree exactly with `_eri_view_bindings`, which declares
    these names; they are the two halves of one convention.
    """
    if block_tag is None:
        return f"mo_blocks.{space}"
    return f"v_{block_tag}_{space}"


def _map_factor(
    tensor: Tensor | LoweredTensorFactor,
    intermediate_names: frozenset[str] | None = None,
    arbitrary_amplitudes: bool = False,
) -> tuple[int, str]:
    tensor_obj = _source_tensor(tensor)
    indices = _access_indices(tensor)
    # `t<rank>` is the reference Sz sector; `t<rank>_<tag>` (R3.1.3d) is a higher
    # independent Sz sector of the same amplitude (t4_aaabaaab), stored/read as a
    # distinct block. Both are rank-`\d+` amplitudes; the tag routes the read to
    # the sector's own tensor.
    amplitude_match = re.fullmatch(r"([tl])(\d+)(?:_([ab]+))?", tensor_obj.name)

    # v/f may carry a UCC spin-block suffix (`v_abab`, `f_aa`). RCC emits bare
    # `v`/`f`, so this is a strict superset: `re.fullmatch(r"v(?:_([ab]+))?", "v")`
    # matches with a None tag and takes exactly the old path.
    #
    # U3.2: the tag is CARRIED, not stripped and discarded. F2.0b's comment here
    # said it "does not change which space block it is, so the mapping below is
    # unchanged once the suffix is stripped" -- right about the SPACE block
    # (`oovv` stays `oovv`) and wrong about the ARRAY: under UHF <aa|aa>, <ab|ab>
    # and <bb|bb> are three different integrals. It also selects which symmetries
    # may be used to reach the block, since two of the four are not symmetries of
    # a mixed block (U3.0). Both go through `_map_eri_tensor`.
    integral_match = re.fullmatch(r"([vf])(?:_([ab]+))?", tensor_obj.name)
    integral_root = integral_match.group(1) if integral_match else None
    integral_tag = integral_match.group(2) if integral_match else None

    if integral_root == "f":
        # U3.3: same tag routing as the ERIs, and simpler by nature. The Fock is
        # two-index, so BOTH slots carry the same spin -- there is no mixed block,
        # no permutation-validity question, and nothing to enumerate. Collapsing
        # `vo` onto `ov` stays correct because the Fock is symmetric, and that
        # reorder is spin-safe precisely because a two-index tag cannot mix spins
        # the way <ab|ab> does.
        left, right = indices
        if left.space == "occ" and right.space == "occ":
            return 1, _fock_read(integral_tag, "oo", left.name, right.name)
        if left.space == "vir" and right.space == "vir":
            return 1, _fock_read(integral_tag, "vv", left.name, right.name)
        occ = next((idx for idx in indices if idx.space == "occ"), None)
        vir = next((idx for idx in indices if idx.space == "vir"), None)
        if occ is not None and vir is not None:
            return 1, _fock_read(integral_tag, "ov", occ.name, vir.name)
        raise NotImplementedError(f"Unsupported Fock block for {tensor_obj!r}")

    if integral_root == "v":
        return _map_eri_tensor(tensor, integral_tag)

    if amplitude_match is not None:
        root = amplitude_match.group(1)            # t, or l for a Λ multiplier
        excitation_rank = int(amplitude_match.group(2))
        sector_tag = amplitude_match.group(3)      # None for the reference sector
        occ = [idx.name for idx in indices if idx.space == "occ"]
        vir = [idx.name for idx in indices if idx.space == "vir"]
        if len(occ) != excitation_rank or len(vir) != excitation_rank:
            raise ValueError(f"Invalid amplitude tensor layout for {tensor_obj!r}")
        # The arbitrary-order runtime type (ArbitraryOrderRCCAmplitudes, rank ≥ 4
        # methods) exposes only `.tensor(rank)` — returning std::expected<view> —
        # with no t1/t2/t3 members. The view is bound ONCE per kernel/builder as a
        # local `t<rank>` of fixed rank (see _amplitude_view_bindings); the factor
        # then indexes that local with plain arguments `t<rank>(i, j, ...)`, which
        # expand to inline arithmetic. (The braced runtime-rank form `t<rank>({...})`
        # looped over the rank on every read: 5.7x slower on a triples nest at the
        # registry's -O1.) The rank ≤ 3 tensor_backend types
        # (RCCSD/RCCSDTAmplitudes) have direct t1/t2/t3(...) accessors instead.
        if arbitrary_amplitudes:
            # R3.1.3d: a higher Sz sector reads from its own bound view
            # `t<rank>_<tag>` (sector_tag), the reference from `t<rank>`.
            view = (f"{root}{excitation_rank}_{sector_tag}" if sector_tag
                    else f"{root}{excitation_rank}")
            return 1, f"{view}({', '.join(occ + vir)})"
        if root == "l":
            raise ValueError(f"λ factor {tensor_obj!r} outside the arbitrary-order emit")
        if excitation_rank == 1:
            return 1, f"amplitudes.t1({occ[0]}, {vir[0]})"
        if excitation_rank == 2:
            return 1, f"amplitudes.t2({', '.join(occ + vir)})"
        if excitation_rank == 3:
            return 1, f"amplitudes.t3({', '.join(occ + vir)})"
        return 1, (
            f"amplitudes.tensor({excitation_rank})"
            f"({{{', '.join(occ + vir)}}})"
        )

    if tensor_obj.name == "D":
        occ = [idx.name for idx in indices if idx.space == "occ"]
        vir = [idx.name for idx in indices if idx.space == "vir"]
        rank = len(indices)
        excitation_rank = rank // 2
        if rank == 2 and len(occ) == 1 and len(vir) == 1:
            return 1, f"denominators.d1({occ[0]}, {vir[0]})"
        if rank == 4 and len(occ) == 2 and len(vir) == 2:
            return 1, f"denominators.d2({', '.join(occ + vir)})"
        if rank == 6 and len(occ) == 3 and len(vir) == 3:
            return 1, f"denominators.d3({', '.join(occ + vir)})"
        if rank > 0 and len(occ) == excitation_rank and len(vir) == excitation_rank:
            return 1, (
                f"denominators.tensor({excitation_rank})"
                f"({{{', '.join(occ + vir)}}})"
            )
        raise ValueError(f"Invalid denominator tensor layout for {tensor_obj!r}")

    if tensor_obj.name == "delta":
        left, right = indices
        return 1, f"(({left.name} == {right.name}) ? 1.0 : 0.0)"

    # Extracted intermediates -- CSE "W_*", the tau/tau_c pseudo-amplitudes, and
    # (D7.3) the recognized dressed operators (Wmnij/Wabef/Wmbej/Fae/...) -- are
    # materialized locals built once per kernel; reference them by name.  Any
    # factor named in ``intermediate_names`` (the specs passed to the kernel)
    # resolves as such a local; the W_/tau prefixes stay as a fallback for the
    # CSE path that does not thread the name set.
    if (
        tensor_obj.name.startswith("W_")
        or tensor_obj.name == "tau"
        or (intermediate_names is not None and tensor_obj.name in intermediate_names)
    ):
        return 1, _target_expr(tensor_obj.name, indices)

    raise NotImplementedError(f"Unsupported tensor factor {tensor_obj!r}")


def _omp_collapse_setting() -> int:
    """How many loop levels to collapse in the emitted OpenMP pragma, from
    `CCGEN_OMP_COLLAPSE`.

    An env var rather than a threaded parameter, following `_fuse_loops_setting`
    and for the same reason: `print_cpp_planck` already carries 16 branches, and
    W3 set the precedent that a knob earns a parameter only once it is staying.
    The CMake option `PLANCK_CC_OMP_COLLAPSE` (default 3) passes it to every
    generator invocation, so a CMake build is threaded by default; a direct
    script run without the variable is not.

    Unset or 0 => no pragma, byte-identical to the unthreaded emit. **3 is the
    measured value** (docs/CCGEN_GENERATED_CC_COST.md): 3.22x at 4 threads on HF/6-31G
    with the energy bitwise identical at 1/2/4/8 threads. 2 also works but is
    ~4 % slower -- 25 chunks over 4 threads against 125.
    """
    raw = os.environ.get("CCGEN_OMP_COLLAPSE", "")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _fuse_loops_setting() -> int:
    """How many loop-signature groups to fuse, from `CCGEN_FUSE_LOOPS`.

    An env var rather than a threaded parameter, deliberately and temporarily:
    F3 is a mechanism landing behind a default-off switch, and `print_cpp_planck`
    already carries 16 branches -- W3 set the precedent that a knob earns a
    parameter only once it is staying. If F5 justifies fusion, this becomes a
    proper `--fuse-loops` axis; if not, one function goes away.

    Unset or 0 => one nest per term, byte-identical to the pre-F3 emit.
    """
    raw = os.environ.get("CCGEN_FUSE_LOOPS", "")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _emit_terms(
    emitted_terms,
    intermediate_names,
    arbitrary: bool,
    ucc: bool,
    fuse_loops: int = 0,
    annotate: bool = True,
    omp_collapse: int = 0,
    factor_spins: dict[str, tuple[str, ...]] | None = None,
) -> list[str]:
    """Emit the term bodies of a residual kernel.

    `fuse_loops` is the F3/F4 knob (docs/CCGEN_GENERATED_CC_COST.md): 0 emits
    one nest per term (the default, byte-identical to before); N > 0 fuses the N
    LARGEST loop-signature groups into one nest each and leaves the rest per-term.
    F3 uses N=1 to land the mechanism against a bit-identical-energy gate before
    F4 widens it.

    Terms keep their original `// Term i` numbering wherever they are emitted, so
    a fused TU can still be diffed against an unfused one term by term.
    """
    lines: list[str] = []
    if fuse_loops <= 0:
        for i, term in enumerate(emitted_terms, start=1):
            # `annotate` is False on the chunked path, which historically emitted
            # neither the `// Term N` comment nor a trailing blank. Kept exactly
            # so the default emit stays BYTE-IDENTICAL -- F2's contract.
            if annotate:
                lines.append(f"    // Term {i}")
            lines.append(emit_planck_term(
                term, lhs="result", indent=4,
                intermediate_names=intermediate_names,
                arbitrary_amplitudes=arbitrary, ucc=ucc,
                omp_collapse=omp_collapse, factor_spins=factor_spins))
            if annotate:
                lines.append("")
        return lines

    groups = group_terms_by_loop_signature(emitted_terms)
    # Largest first, ties broken by first appearance so the choice is
    # deterministic and does not depend on dict iteration subtleties.
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
    fused_keys = {k for k, _ in ranked[:fuse_loops] if len(_) > 1}

    emitted_positions: set[int] = set()
    for key, positions in ranked:
        if key not in fused_keys:
            continue
        terms = [emitted_terms[i] for i in positions]
        numbers = ", ".join(str(i + 1) for i in positions)
        lines.append(
            f"    // Fused group: {len(positions)} terms sharing"
            f" free{list(key[0])} summed{list(key[1])} -- Terms {numbers}")
        lines.append(emit_planck_fused_group(
            terms, lhs="result", indent=4,
            intermediate_names=intermediate_names,
            arbitrary_amplitudes=arbitrary, ucc=ucc))
        lines.append("")
        emitted_positions.update(positions)

    for i, term in enumerate(emitted_terms, start=1):
        if (i - 1) in emitted_positions:
            continue
        if annotate:
            lines.append(f"    // Term {i}")
        lines.append(emit_planck_term(
            term, lhs="result", indent=4,
            intermediate_names=intermediate_names,
            arbitrary_amplitudes=arbitrary, ucc=ucc,
            omp_collapse=omp_collapse, factor_spins=factor_spins))
        if annotate:
            lines.append("")
    return lines


def _term_coeff_product(
    term,
    factors,
    intermediate_names: frozenset[str] | None,
    arbitrary_amplitudes: bool,
) -> str:
    """The `<coeff><factors>` accumulation expression for one term.

    Shared by the per-term emitter and the fused one (F3) so a term contributes
    the identical text either way -- which is what makes fusion a pure
    regrouping of accumulations rather than a re-derivation.
    """
    sign = 1
    factor_exprs: list[str] = []
    for factor in factors:
        factor_sign, factor_expr = _map_factor(
            factor, intermediate_names, arbitrary_amplitudes)
        sign *= factor_sign
        factor_exprs.append(factor_expr)
    coeff = term.coeff * sign
    product = " * ".join(factor_exprs) if factor_exprs else "1.0"
    return f"{_coeff_literal(coeff)}{product}"


def emit_planck_fused_group(
    terms: Sequence[AlgebraTerm | RestrictedClosedShellTerm],
    lhs: str = "result",
    indent: int = 4,
    intermediate_names: frozenset[str] | None = None,
    arbitrary_amplitudes: bool = False,
    ucc: bool = False,
) -> str:
    """Emit several terms sharing a loop signature as ONE nest (F3).

    Every term in `terms` must have the same `term_loop_signature`; the caller
    guarantees this by construction (`group_terms_by_loop_signature`). The nest
    header is emitted once and each term contributes one `acc +=` line, which is
    the shape the hand-written kernel writes by hand (~9 accumulations per
    single-index loop).

    See docs/CCGEN_GENERATED_CC_COST.md: this does not change FLOP count. It
    cuts how many times the o^3v^3 result is traversed and its operands
    re-streamed -- 414 nests -> 13 on the factorized manifold, 399 -> 8 undressed.

    NOT bitwise-neutral by construction: accumulation ORDER within the shared
    `acc` changes relative to the per-term emit, so floating-point results may
    differ in the last bits. The F3 gate is bit-identical CC energies on
    ch4/lih_rccsdt_generated_sto3g; if they move, characterise before widening.
    """
    if not terms:
        return ""
    signatures = {term_loop_signature(t) for t in terms}
    if len(signatures) != 1:
        raise ValueError(
            f"emit_planck_fused_group requires one loop signature, got {signatures}")

    first = terms[0]
    index_spins = ucc_term_index_spins(first) if ucc else {}
    if isinstance(first, RestrictedClosedShellTerm):
        free = list(first.canonical_free_indices)
        summed = list(first.canonical_summed_indices)
    else:
        free = list(first.free_indices)
        summed = list(first.summed_indices)

    pad = " " * indent
    lines: list[str] = []
    for idx in free:
        lines.append(
            f"{pad}for (int {idx.name} = 0; {idx.name} < {_loop_bound(idx, index_spins.get(idx.name))}; ++{idx.name})"
        )
    lines.append(f"{pad}{{")

    target = _target_expr(lhs, free)
    exprs = [
        _term_coeff_product(
            t,
            t.factors,
            intermediate_names,
            arbitrary_amplitudes,
        )
        for t in terms
    ]

    if summed:
        lines.append(f"{pad}    double acc = 0.0;")
        for idx in summed:
            lines.append(
                f"{pad}    for (int {idx.name} = 0; {idx.name} < {_loop_bound(idx, index_spins.get(idx.name))}; ++{idx.name})"
            )
        lines.append(f"{pad}    {{")
        for expr in exprs:
            lines.append(f"{pad}        acc += {expr};")
        lines.append(f"{pad}    }}")
        lines.append(f"{pad}    {target} += acc;")
    else:
        for expr in exprs:
            lines.append(f"{pad}    {target} += {expr};")

    lines.append(f"{pad}}}")
    return "\n".join(lines)


def term_loop_signature(
    term: AlgebraTerm | RestrictedClosedShellTerm,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The `(free, summed)` index-name pair that defines a term's loop nest.

    F2 (docs/CCGEN_GENERATED_CC_COST.md). Terms sharing this signature emit
    IDENTICAL loop headers and differ only in the accumulated expression, so they
    are exactly the candidates for fusing into one nest -- which is what the
    hand-written kernel does by hand (~9 accumulations per single-index loop).

    Measured on rank-3 spatial triples: 414 nests collapse to **13** signatures,
    every nest sharing with at least one other, largest group 81. All 414 also
    share ONE free-index order `(i,j,k,a,b,c)`, so the key needs no canonical
    reordering -- but it is returned as an ordered tuple rather than a set,
    deliberately: two terms whose free indices differ in ORDER emit different
    headers and must not be fused.

    This mirrors the extraction in `emit_planck_term` exactly. If that changes,
    this must change with it, or the grouping will not describe what is emitted.
    """
    if isinstance(term, RestrictedClosedShellTerm):
        free = term.canonical_free_indices
        summed = term.canonical_summed_indices
    else:
        free = term.free_indices
        summed = term.summed_indices
    return tuple(i.name for i in free), tuple(i.name for i in summed)


def group_terms_by_loop_signature(
    terms: Sequence[AlgebraTerm | RestrictedClosedShellTerm],
) -> dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]]:
    """Group term INDICES by loop signature, preserving emission order.

    Returns positions rather than terms so a caller can fuse while keeping the
    original `// Term N` numbering. Dict order is first-appearance, so iterating
    the groups and then each group's members reproduces a deterministic emit.
    """
    groups: dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]] = {}
    for position, term in enumerate(terms):
        groups.setdefault(term_loop_signature(term), []).append(position)
    return groups


def with_gemm_include(text: str) -> str:
    """Include the GEMM helper after tensor_backend.h, only when a lowered
    contraction uses it, so a TU without one is unchanged."""
    if "cc_gemm_contract(" not in text:
        return text
    return text.replace('#include "post_hf/cc/tensor_backend.h"\n',
                        '#include "post_hf/cc/tensor_backend.h"\n'
                        '#include "post_hf/cc/gemm_contract.h"\n', 1)


_READ = re.compile(r"([A-Za-z_][\w.]*)\(([^(){}]*)\)")
# A UCC same-spin ERI read as <pq||rs> = <pq|rs> - <pq|sr>
# (`_block_needs_explicit_exchange`). The two reads are one stored array, or
# two when the routing puts <pq|sr> in another block (`ovov` - `ovvo`).
_DIFF_READ = re.compile(
    r"\(([A-Za-z_][\w.]*)\(([^(){}]*)\) - ([A-Za-z_][\w.]*)\(([^(){}]*)\)\)")
# Operands the UCC kernels bind locally: ERI and Fock spin blocks
# (Tensor4D/Tensor2D references), and a builder's scratch arrays.
_UCC_OPERAND = re.compile(r"v_[ab]{4}_[ov]{4}|f_[ab]{2}_[ov]{2}|X\d+")


def _gemm_lowering(term, factors, free, summed, lhs, intermediate_names,
                   arbitrary_amplitudes, pad):
    """One binary contraction as a `cc_gemm_contract` call
    (src/post_hf/cc/gemm_contract.h; docs/CCSD_T_SIZE_SCOPE.md, R3),
    or None to keep the loop nest.

    Lowered when: two factors, at least one summed index and five distinct
    indices in all (o^2v^3, o^3v^2 and up), every summed index in both
    factors and every free index in exactly one, and each operand either used
    in place by the helper or small enough to copy (at most three virtual
    indices, so at most o v^3, the size of the ovvv block). The vvvv block is
    therefore never copied.

    Group orders: k as stored in the operand with more virtual indices, m as
    stored in the first factor, n as stored in the second. The helper uses an
    operand in place exactly when its storage is r+c or c+r in those orders,
    which is the test below.

    UCC: operands are spin blocks bound locally (`v_abab_oovv`, `f_aa_vv`,
    `t2_abab`, builder scratch `X1`), and a same-spin ERI read is the
    antisymmetrized difference `(v(..cd) - v(..dc))` of one stored array.
    Each alternative of a difference is lowered as its own call with its
    sign, so one term can emit up to four calls.
    """
    # Five or more distinct indices: o^2v^3 and up. Smaller nests are cheap
    # enough that the GEMM setup would not pay.
    if len(factors) != 2 or not summed or len(free) + len(summed) < 5:
        return None
    # Per factor, its alternatives (sign, name, labels): one read, or the two
    # reads of an antisymmetrized UCC difference, each lowered as its own call.
    alternatives = []
    sign = 1
    for factor in factors:
        s, expr = _map_factor(factor, intermediate_names, arbitrary_amplitudes)
        sign *= s
        m = _READ.fullmatch(expr)
        d = None if m else _DIFF_READ.fullmatch(expr)
        if m:
            parts = [(1, m.group(1), m.group(2))]
        elif d:
            parts = [(1, d.group(1), d.group(2)), (-1, d.group(3), d.group(4))]
        else:
            return None
        alts = []
        for alt_sign, name, args in parts:
            labels = [x.strip() for x in args.split(",")]
            known = (name.startswith("mo_blocks.")
                     or name in (intermediate_names or ())
                     or (arbitrary_amplitudes and re.fullmatch(r"[tl]\d+(?:_[ab]+)?", name))
                     or _UCC_OPERAND.fullmatch(name))
            if not known or any(len(x) != 1 for x in labels) or len(set(labels)) != len(labels):
                return None
            alts.append((alt_sign, name, "".join(labels)))
        if any(set(lab) != set(alts[0][2]) for _, _, lab in alts):
            return None
        alternatives.append(alts)
    (_, a_name, a_lab), (_, b_name, b_lab) = alternatives[0][0], alternatives[1][0]
    free_names = [i.name for i in free]
    sum_names = [i.name for i in summed]
    if any(len(x) != 1 for x in free_names + sum_names):
        return None
    if not all(c in a_lab and c in b_lab for c in sum_names):
        return None
    if not all((c in a_lab) != (c in b_lab) for c in free_names):
        return None
    if set(a_lab) | set(b_lab) != set(free_names) | set(sum_names):
        return None
    space = {i.name: i.space for i in list(free) + list(summed)}
    n_vir = lambda lab: sum(space[c] == "vir" for c in lab)  # noqa: E731
    if not any(c not in sum_names for c in a_lab) or not any(c not in sum_names for c in b_lab):
        return None

    def groups(a_lab, b_lab):
        k_src = b_lab if n_vir(b_lab) > n_vir(a_lab) else a_lab
        return ("".join(c for c in a_lab if c not in sum_names),
                "".join(c for c in k_src if c in sum_names),
                "".join(c for c in b_lab if c not in sum_names))

    def allowed(lab, r, c):
        # Used in place, or small enough to copy (never vvvv).
        return lab in (r + c, c + r) or n_vir(lab) <= 3

    def swapped(lab, x, y):
        return lab.translate(str.maketrans({x: y, y: x}))

    def batched(a_lab, b_lab, m, k, n):
        """(m, n, batch) when one operand's leading free labels can be
        batched so that each slice is used in place or is small enough to
        copy, e.g. t1(ic) vvvv(abcd): batch `ab`, slices vvvv(ab, c, d)."""
        for lab, own, other_ok in ((b_lab, n, allowed(a_lab, m, k)),
                                   (a_lab, m, allowed(b_lab, k, n))):
            if not other_ok:
                continue
            batch = ""
            for c in lab:
                if c in sum_names:
                    break
                batch += c
            rest_own = "".join(c for c in own if c not in batch)
            if not batch or not rest_own:
                continue
            rest = lab[len(batch):]
            pair = (k, rest_own) if lab is b_lab else (rest_own, k)
            if allowed(rest, *pair):
                return ((m, rest_own, batch) if lab is b_lab else (rest_own, n, batch))
        return None

    def plan(a_lab, b_lab, mkn):
        """(a_lab, b_lab, m, k, n, batch) for one pair of reads, or None."""
        m, k, n = mkn
        if allowed(a_lab, m, k) and allowed(b_lab, k, n):
            return a_lab, b_lab, m, k, n, ""
        # Rename two summed (dummy) indices in both operands: the same
        # sum, with the permutation moved onto the operand that may be
        # copied. Turns t2(ijcd) v(abdc) into t2(ijdc) v(abcd).
        for x, y in itertools.combinations(sum_names, 2):
            a2, b2 = swapped(a_lab, x, y), swapped(b_lab, x, y)
            if allowed(a2, m, k) and allowed(b2, k, n):
                return a2, b2, m, k, n, ""
        # Else batch over the leading free labels of the operand
        # that cannot be copied (U2).
        found = batched(a_lab, b_lab, m, k, n)
        return None if found is None else (a_lab, b_lab, found[0], k, found[1], found[2])

    def eri_reads(name, lab):
        """`lab` and its relabelings under the ERI's own symmetries, when the
        permuted read is the same stored block: v(cdae) = v(aecd), bra<->ket.
        The Λ residuals read vvvv with a free index third, where no renaming
        of the summed indices makes the block usable in place, and the term
        fell back to an o v^4 loop (Λ-CCSD singles: 63 % of an iteration,
        water cc-pVTZ)."""
        out = [lab]
        ucc = re.fullmatch(r"v_([ab]{4})_([ov]{4})", name)
        rcc = re.fullmatch(r"mo_blocks\.([ov]{4})", name)
        if len(lab) != 4 or not (ucc or rcc):
            return out
        spaces = ucc.group(2) if ucc else rcc.group(1)
        for perm, s in eri_permutations_for_block(ucc.group(1) if ucc else None):
            if s == 1 and "".join(spaces[p] for p in perm) == spaces:
                new = "".join(lab[p] for p in perm)
                if new not in out:
                    out.append(new)
        return out

    mkn0 = groups(a_lab, b_lab)
    calls = []
    for a_sign, a_name, a_lab in alternatives[0]:
        for b_sign, b_name, b_lab in alternatives[1]:
            # The labels as read, with the groups of the first alternative, so
            # every contraction that lowered before keeps its plan; ERI
            # relabelings only when that fails.
            found = plan(a_lab, b_lab, mkn0)
            for a2 in eri_reads(a_name, a_lab):
                for b2 in eri_reads(b_name, b_lab):
                    if found:
                        break
                    found = plan(a2, b2, groups(a2, b2))
            if found is None:
                return None
            a_lab, b_lab, mm, k, nn, batch = found
            coeff = float(term.coeff * sign * a_sign * b_sign)
            tail = f', false, "{batch}");' if batch else ");"
            calls.append(
                f'{pad}cc_gemm_contract({lhs}, "{"".join(free_names)}", {coeff!r}, '
                f'cc_operand({a_name}), "{a_lab}", cc_operand({b_name}), "{b_lab}", '
                f'"{mm}", "{k}", "{nn}"{tail}')
    return "\n".join(calls)


def emit_planck_term(
    term: AlgebraTerm | RestrictedClosedShellTerm,
    lhs: str = "result",
    indent: int = 4,
    intermediate_names: frozenset[str] | None = None,
    arbitrary_amplitudes: bool = False,
    ucc: bool = False,
    omp_collapse: int = 0,
    factor_spins: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Emit a single algebraic term using Planck tensor accessors.

    ``factor_spins`` (UCC only) gives the slot spins of factors whose names carry
    no spin tag: derived operators (`W_...`) and a builder's scratch arrays. An
    index that meets only such factors gets its spin from here.

    ``intermediate_names`` lists the materialized intermediates in scope (the
    kernel's specs) so their factors resolve as local references (D7.3).
    ``arbitrary_amplitudes`` routes t-amplitude accessors through

    ``omp_collapse`` > 0 prefixes the free-index nest with
    ``#pragma omp parallel for collapse(N) schedule(static)``. Safe because each
    nest writes one disjoint ``result(free...)`` slice per iteration and
    accumulates into a thread-private ``acc`` -- no cross-thread reduction, which
    is what made the DFT J/K builds bitwise thread-invariant, and what the DFT
    grid reduction (summed in completion order) did not have.

    **3 is the value that was MEASURED**, not the maximum available: the outer
    index alone has only ``no`` = 5 trips on every reachable system, so a bare
    ``parallel for`` gives 1-2 iterations per thread. collapse(3) gives 125
    chunks against collapse(2)'s 25, worth a consistent ~4 percent (measured).
    Default 0 keeps the emit byte-identical.
    ``.tensor(rank)(...)`` for the arbitrary-order runtime type (rank ≥ 4)."""
    # U3b.2a: the per-index spin map, for spin-resolved loop bounds. An `Index`
    # carries only a space (occ/vir) -- the U1 bridge drops spin by design -- so
    # the spin has to come from the FACTORS, where slot k of `t2_abab` / `v_aaaa`
    # carries `tag[k]`.
    #
    # GATED ON `ucc`, NOT on the map coming back empty. An earlier version relied
    # on "non-UCC terms have no tagged factors", which is FALSE for the
    # SPIN-ADAPTED path: its rank-4 sector amplitudes are named `t4_aaabaaab`,
    # which matches the same `_[ab]+` suffix. That emitted `noa`/`nvb` bounds into
    # a spin-adapted kernel whose preamble declares only `no`/`nv`, and the TU
    # stopped compiling (caught by
    # `test_spin_adapted_ccsdtq_compiles_with_sector_accessor`, not by the RCC
    # SHA-256 pin -- that pin emits with spin_adapt=False and never sees this
    # path).
    index_spins = _term_index_spins(term, factor_spins) if ucc else {}

    pad = " " * indent
    lines: list[str] = []

    if isinstance(term, RestrictedClosedShellTerm):
        free = list(term.canonical_free_indices)
        summed = list(term.canonical_summed_indices)
        factors: Sequence[Tensor | LoweredTensorFactor] = term.factors
    else:
        free = list(term.free_indices)
        summed = list(term.summed_indices)
        factors = term.factors

    # RCC and UCC alike (1c, docs/CCSD_T_SIZE_SCOPE.md): the helper takes its
    # extents from the operands, so spin blocks need nothing extra.
    lowered = _gemm_lowering(term, factors, free, summed, lhs,
                             intermediate_names, arbitrary_amplitudes, pad)
    if lowered is not None:
        return lowered

    if omp_collapse > 0 and len(free) >= omp_collapse:
        lines.append(
            f"{pad}#pragma omp parallel for collapse({omp_collapse}) schedule(static)"
        )
    for idx in free:
        lines.append(
            f"{pad}for (int {idx.name} = 0; {idx.name} < {_loop_bound(idx, index_spins.get(idx.name))}; ++{idx.name})"
        )

    lines.append(f"{pad}{{")

    coeff_product = _term_coeff_product(
        term, factors, intermediate_names, arbitrary_amplitudes)

    target = _target_expr(lhs, free)

    if summed:
        lines.append(f"{pad}    double acc = 0.0;")
        for idx in summed:
            lines.append(
                f"{pad}    for (int {idx.name} = 0; {idx.name} < {_loop_bound(idx, index_spins.get(idx.name))}; ++{idx.name})"
            )
        lines.append(f"{pad}        acc += {coeff_product};")
        lines.append(f"{pad}    {target} += acc;")
    else:
        lines.append(f"{pad}    {target} += {coeff_product};")

    lines.append(f"{pad}}}")
    return "\n".join(lines)


def _amplitude_type(method: str, force_arbitrary: bool = False) -> str:
    max_rank = max(parse_cc_level(method), default=0)
    if force_arbitrary or max_rank >= 4:
        return "ArbitraryOrderRCCAmplitudes"
    if max_rank >= 3:
        return "RCCSDTAmplitudes"
    return "RCCSDAmplitudes"


def _amplitude_ranks_used(terms, root: str = "t") -> list[tuple[int, str | None]]:
    """Distinct t-amplitude `(rank, sector_tag)` pairs referenced across `terms`,
    sorted. `sector_tag` is None for the reference Sz sector (`t<rank>`) and the
    tag string for a higher sector (`t<rank>_<tag>`, R3.1.3d). Drives the
    per-kernel view bindings for the arbitrary-order runtime."""
    used: set[tuple[int, str | None]] = set()
    for term in terms:
        for factor in term.factors:
            m = re.fullmatch(root + r"(\d+)(?:_([ab]+))?", _source_tensor(factor).name)
            if m:
                used.add((int(m.group(1)), m.group(2)))
    return sorted(used, key=lambda rt: (rt[0], rt[1] or ""))


def _amplitude_view_bindings(terms, indent: int = 4) -> list[str]:
    """C++ lines binding one amplitude view per (rank, sector) used — the
    arbitrary-order runtime returns std::expected from its accessors, so the view
    is unwrapped once here and indexed in the loops. `.value()` is safe: the
    solver constructs every rank ≤ max before calling. The reference sector binds
    `t<rank> = amplitudes.tensor(rank)`; a higher Sz sector (R3.1.3d) binds
    `t<rank>_<tag> = amplitudes.sector_tensor(rank, "<tag>")`. Each is wrapped
    in `fixed_rank_view<2*rank>` so the loops index it with inline arithmetic."""
    pad = " " * indent
    lines: list[str] = []
    # λ (`l<rank>`, Λ kernels) binds from the `lambdas` argument the same way.
    for root, source in (("t", "amplitudes"), ("l", "lambdas")):
        for rank, tag in _amplitude_ranks_used(terms, root):
            if tag is None:
                lines.append(
                    f"{pad}const auto {root}{rank} = "
                    f"fixed_rank_view<{2 * rank}>({source}.tensor({rank}).value());")
            else:
                lines.append(
                    f'{pad}const auto {root}{rank}_{tag} = fixed_rank_view<{2 * rank}>('
                    f'{source}.sector_tensor({rank}, "{tag}").value());')
    return lines


def _eri_blocks_used(terms) -> list[tuple[str, str]]:
    """Distinct (space pattern, spin tag) ERI blocks referenced across `terms`.

    U3.2. Each becomes one bound view at the top of the kernel. The SPACE pattern
    is the canonical block the symmetry search lands on -- not the factor's raw
    index pattern -- so this resolves each factor exactly the way `_map_eri_tensor`
    will, rather than re-deriving it and risking the two disagreeing.
    """
    used: set[tuple[str, str]] = set()
    for term in terms:
        for factor in term.factors:
            obj = _source_tensor(factor)
            m = re.fullmatch(r"v_([ab]+)", obj.name)
            if not m:
                continue
            tag = m.group(1)
            spaces = tuple(_space_char(idx) for idx in obj.indices)
            patterns = [spaces]
            if _block_needs_explicit_exchange(tag):
                # R5: a same-spin read also emits its KET-SWAPPED partner, which
                # generally lives in a DIFFERENT stored block (ovov -> ovvo), so
                # that block needs a bound view too. Missing it is a compile
                # error, not a wrong number -- which is how the omission was
                # caught, and why this must stay in step with `_map_eri_tensor`.
                patterns.append((spaces[0], spaces[1], spaces[3], spaces[2]))
            for pattern in patterns:
                block = _resolve_eri_block_name(pattern, tag)
                if block is not None:
                    used.add((block, tag))
    return sorted(used)


def _eri_view_bindings(terms, indent: int = 4) -> list[str]:
    """C++ lines binding one spin-blocked ERI view per (space, tag) used.

    Mirrors `_amplitude_view_bindings` deliberately: the UCC block cache returns
    `std::expected<const Tensor4D *>` from `spin_block`, so the pointer is
    unwrapped once per kernel and the loops index it, exactly as the
    arbitrary-order amplitudes bind `t<rank>_<tag>` once. Same mechanism, not a
    parallel one.

    Emits nothing on the RCC path, where every `v` is a bare `mo_blocks.<block>`
    read and no view is needed -- which is what keeps the RCC emit byte-identical.
    """
    pad = " " * indent
    lines: list[str] = []
    for space, tag in _eri_blocks_used(terms):
        lines.append(
            f'{pad}const auto &v_{tag}_{space} = '
            f'*mo_blocks.spin_block("{space}", "{tag}").value();')
    return lines


def _denominator_type(method: str, force_arbitrary: bool = False) -> str:
    max_rank = max(parse_cc_level(method), default=0)
    if force_arbitrary or max_rank >= 4:
        return "ArbitraryOrderDenominatorCache"
    return "DenominatorCache"


def _accessor(lhs: str, names: Sequence[str]) -> str:
    """`lhs(i, j, ...)` for the fixed-rank types (rank 2/4/6), the braced
    `lhs({i, j, ...})` for TensorND. One rule for every emitted element access."""
    if not names:
        return lhs
    if len(names) in (2, 4, 6):
        return f"{lhs}({', '.join(names)})"
    return f"{lhs}({{{', '.join(names)}}})"


def _target_expr(lhs: str, indices: Sequence[Index]) -> str:
    return _accessor(lhs, [idx.name for idx in indices])


def _lam_tag(lam) -> str:
    """Symbol tag of a kernel that reads λ: `lambda_` for the Λ residuals
    (lam=True), `density_` for the density kernels (lam="density"), which
    take the same arguments but link beside the Λ ones."""
    return "" if not lam else ("lambda_" if lam is True else f"{lam}_")


def _kernel_name(method: str, target: str, ucc: bool = False, lam: bool = False) -> str:
    """The C++ name of one emitted kernel.

    U5.0: `ucc=True` prefixes the symbol so a UCC translation unit does not
    collide with the RCC one for the same method. Measured before this landed,
    at a rank where both sides emit a bundle: `compute_ccsdt_energy` AND
    `make_generated_ccsdt_kernels` were defined by both. (Rank 2 shows only the
    first, because RCC emits no bundle below the arbitrary floor -- so measuring
    there alone understates the collision.)

    The prefix goes on the emitted NAME only, never on `method` itself:
    `method` is also parsed for the excitation rank (`parse_cc_level`), which
    requires a 'cc' prefix and rejects `ucc_ccsd`. Overloading one string for
    both roles is what makes this look like a one-line change and then fail at
    the rank parse.
    """
    prefix = ("ucc_" if ucc else "") + _lam_tag(lam)
    if target == "energy":
        return f"compute_{prefix}{method}_energy"
    return f"compute_{prefix}{method}_{target}_residual"


def _target_rank(
    target: str,
    terms: Sequence[AlgebraTerm],
    lowered_terms: Sequence[RestrictedClosedShellTerm] | None = None,
) -> int:
    if target == "energy":
        return 0
    if lowered_terms:
        return len(lowered_terms[0].canonical_free_indices) // 2
    if terms:
        return len(terms[0].free_indices) // 2
    raise ValueError(f"Cannot infer excitation rank for target {target!r}")


def _builder_symbol(method: str, name: str, lam: bool = False, ucc: bool = False) -> str:
    """The C++ symbol for intermediate ``name``'s builder in ``method``'s TU (V1.3.2).

    Method-suffixed (``build_tau_ccsdt``), because the kernel registry ``#include``s several
    generated TUs into ONE translation unit. Unsuffixed builders collide there: in
    arbitrary-order form every method's builders take ``ArbitraryOrderRCCAmplitudes``, so the
    signatures are identical and co-inclusion is a REDEFINITION, not an overload -- measured, 5
    errors, one per dressed builder (gated by ``test_dressed_tu_coinclusion``). In the plain
    per-method TUs the amplitude type differs, so those happen to overload cleanly; the suffix
    makes both cases correct by construction instead of relying on that accident.

    Chosen over restricting dressing to one rank and enforcing it: the collision is a property of
    the NAMING SCHEME, not of how many ranks are enabled, so a scope restriction would leave the
    trap armed for whoever enables a second dressed rank. Same reasoning as V1.1e.2 -- fix the
    mechanism, not each caller.

    One function for all four emission sites (the definition plus three call sites), so a
    definition and its calls cannot drift apart.
    """
    # `ucc_` as on the entry points: a UCC builder with no `v` factor carries no
    # spin block in its name, so RCC and UCC Λ-CCSDTQ both emitted
    # build_W_l4_aaabaaabt4_aaabaaabv_oovv_<tag>_lambda_ccsdtq into one registry TU.
    return f"build_{name}_{'ucc_' if ucc else ''}{_lam_tag(lam)}{method.lower()}"


def _amp_params(amplitude_type: str, lam: bool) -> list[str]:
    """The amplitude parameters of every emitted function: t, and for a Λ
    kernel (``lam``) the multipliers λ beside it, in the same container type."""
    out = [f"const {amplitude_type} &amplitudes"]
    if lam:
        out.append("const ArbitraryOrderRCCAmplitudes &lambdas")
    return out


def _call_args(lam: bool) -> str:
    """The matching argument list for a call from one emitted function to another."""
    return "reference, mo_blocks, denominators, amplitudes" + (", lambdas" if lam else "")


def _required_intermediates(terms, intermediate_map) -> list[IntermediateSpec]:
    """The intermediates *terms* read, in first-use order."""
    out: list[IntermediateSpec] = []
    seen: set[str] = set()
    for term in terms:
        for factor in term.factors:
            if factor.name in intermediate_map and factor.name not in seen:
                seen.add(factor.name)
                out.append(intermediate_map[factor.name])
    return out


def _emit_kernel(
    method: str,
    target: str,
    terms: Sequence[AlgebraTerm],
    lowered_terms: Sequence[RestrictedClosedShellTerm] | None = None,
    intermediates: Sequence[IntermediateSpec] | None = None,
    free_indices: Sequence[Index] | None = None,
    force_arbitrary: bool = False,
    ucc: bool = False,
    symmetrizer: Sequence[tuple[dict[str, str], int]] | None = None,
    pair_half: bool = False,
    shared_ops: str | None = None,
    lam: bool = False,
) -> str:
    """``shared_ops`` (U3a): the name of the file's residual-ops struct. The
    kernel then takes it as a last `const&` argument and binds its
    intermediates from it instead of building them."""
    if pair_half:
        return _pair_half_kernel(_emit_kernel(
            method, target, terms, lowered_terms, intermediates, free_indices,
            force_arbitrary, ucc, symmetrizer, shared_ops=shared_ops, lam=lam))
    lowered_terms = tuple(lowered_terms or ())
    if free_indices is None:
        if lowered_terms:
            free_indices = lowered_terms[0].canonical_free_indices
        else:
            free_indices = terms[0].free_indices if terms else ()
    free_indices = tuple(free_indices)
    result_rank = len(free_indices)
    result_type = _tensor_type(result_rank)
    amplitude_type = _amplitude_type(method, force_arbitrary)
    denominator_type = _denominator_type(method, force_arbitrary)
    intermediate_map = {spec.name: spec for spec in intermediates or ()}

    lines: list[str] = []
    lines.append(f"{result_type} {_kernel_name(method, target, ucc, lam)}(")
    lines.append(f"    const {_reference_type(ucc)} &reference,")
    lines.append("    const TensorCCBlockCache &mo_blocks,")
    params = [f"const {denominator_type} &denominators", *_amp_params(amplitude_type, lam)]
    if shared_ops:
        params.append(f"const {shared_ops} &ops")
    lines.extend(f"    {p}{',' if k + 1 < len(params) else ')'}" for k, p in enumerate(params))
    lines.append("{")
    lines.extend(_orbital_count_preamble(ucc))
    # U3b.2c: the result's extents are per-spin under UCC, read off the kernel's
    # own terms. Not the first term alone: after the merges (U3b) a term can
    # read only a merged sum, whose name carries no spin, so every term is
    # resolved through the operators' slot table and the free indices must
    # agree across them.
    slot_spins = _operator_slot_spins(intermediates) if ucc else None
    result_spins = None
    if ucc and terms:
        free = {i.name for i in terms[0].free_indices}
        result_spins = {}
        for term in terms:
            for name, spin in _term_index_spins(term, slot_spins).items():
                if name in free and result_spins.setdefault(name, spin) != spin:
                    raise ValueError(
                        f"{target}: free index {name!r} is both spin "
                        f"{result_spins[name]!r} and {spin!r} across its terms")
    if result_rank == 0:
        lines.append("    double result = 0.0;")
    else:
        lines.append(
            f"    {result_type} result("
            f"{_dims_expr(free_indices, result_type, result_spins)});"
        )
    required_intermediates = _required_intermediates(terms, intermediate_map)
    emitted_terms: Sequence[AlgebraTerm | RestrictedClosedShellTerm]
    emitted_terms = lowered_terms if lowered_terms else terms
    intermediate_names = frozenset(intermediate_map)
    arbitrary = amplitude_type == "ArbitraryOrderRCCAmplitudes"
    chunked = result_rank > 0 and len(emitted_terms) > _KERNEL_CHUNK_TERMS

    # Emit these ONLY on the inline path. The chunked path builds the same
    # operators into the `<kernel>_ops` struct and passes that to the parts, so
    # emitting them here too built every operator TWICE -- and the locals were
    # then never referenced, because the parts read `ops`. Pure dead work: H5
    # added the struct hoist without removing the emission it superseded.
    # Measured on HF/6-31G rank 3 (88 operators): 4.9 s serial, 4.3 s at 4
    # threads, ~6 % of the solve. It scales with operator count, so rank 4 (894)
    # is worth more. Removing them changes no energy -- that they were unused is
    # exactly why.
    if required_intermediates and not chunked:
        lines.append("")
        if shared_ops:
            lines.append("    // Intermediates, built once per residual evaluation (U3a)")
            for spec in required_intermediates:
                lines.append(f"    const auto &{spec.name} = ops.{spec.name};")
        else:
            lines.append("    // Build reused intermediates once for this kernel")
            for spec in required_intermediates:
                lines.append(
                    f"    const auto {spec.name} = {_builder_symbol(method, spec.name, lam, ucc)}("
                    f"{_call_args(lam)});"
                )
    lines.append("")
    lines.append(f"    // {target} kernel ({len(terms)} terms)")

    # Large kernels (the spin-adapted CCSDTQ quadruples residuals are ~5000
    # statements each) are super-linear to optimize as one function -- an -O3
    # compile of the containing TU takes 40+ min. Split them into `_partN`
    # sub-functions each accumulating a slice of the terms into `result` (passed
    # by reference); the compiler then optimizes N bounded functions in ~linear
    # total time. Small kernels stay inline (byte-identical). Amplitude-view
    # bindings are re-emitted per part -- cheap, local, and keeps each part
    # self-contained; the intermediate BUILDS are not (H5 hoisted them into a
    # `<kernel>_ops` struct built once and passed by `const&`).
    # `result_rank == 0` (energy) stays inline
    # (a scalar accumulator can't be passed the same way and is always tiny).
    if chunked:
        return _emit_chunked_kernel(
            method, target, lines, emitted_terms, result_type, free_indices,
            denominator_type, amplitude_type, required_intermediates,
            intermediate_names, arbitrary, ucc, symmetrizer=symmetrizer,
            result_spins=result_spins, shared_ops=shared_ops, slot_spins=slot_spins,
            lam=lam)

    if arbitrary:
        bindings = (_amplitude_view_bindings(emitted_terms)
                    + _eri_view_bindings(emitted_terms)
                    + _fock_view_bindings(emitted_terms))
        if bindings:
            lines.append("")
            lines.extend(bindings)
    lines.extend(_emit_terms(
        emitted_terms, intermediate_names, arbitrary, ucc, _fuse_loops_setting(),
        omp_collapse=_omp_collapse_setting(),
        factor_spins=slot_spins))
    lines.extend(_symmetrize_lines(result_type, free_indices, symmetrizer,
                                   result_spins))
    lines.append("    return result;")
    lines.append("}")
    return "\n".join(lines)


_PAIR_J_FULL = "for (int j = 0; j < no; ++j)"
_PAIR_J_HALF = "for (int j = i; j < no; ++j)"


def _pair_half_kernel(text: str) -> str:
    """Compute a spatial doubles residual on j >= i only, then mirror.

    R(i,j,a,b) = R(j,i,b,a) holds because t2 has it (the MP2 start does,
    Jacobi divides by symmetric denominators, DIIS mixes). So every term nest
    starts j at i, and one pass fills i > j from it: (o+1)/(2o) of the work,
    for every term including the self-symmetric vvvv ladder, with no orbit
    matching (PySCF's i >= j; docs/CCSD_T_SIZE_SCOPE.md, R1).

    In this kernel j is only ever the free occupied index (summed occupied
    indices are k, l, ...), so the loop header is rewritten as text. Checked:
    the result is declared (no, no, nv, nv) and some nest loops j. The
    mirror comment is deliberately not `// symmetrize`: the numpy evaluator
    ignores loop bounds and so already sees the full R.
    """
    assert re.search(r"Tensor4D result\(no, no, nv, nv\b", text), \
        "pair_half: not an (o, o, v, v) kernel"
    nests = text.count(_PAIR_J_FULL)
    assert nests > 0, "pair_half: no free j loop found"
    text = text.replace(_PAIR_J_FULL, _PAIR_J_HALF)
    # Lowered contractions (R3) take the same half: a GEMM group holding both
    # i and j keeps j >= i (the ladder); other groups compute in full and the
    # mirror below overwrites j < i. A batched call (U2, `false, "batch"`)
    # stays full range; the mirror covers it the same way.
    text = re.sub(r'^(\s*cc_gemm_contract\(result, (?!.*, false, ").*)\);$', r"\1, true);",
                  text, flags=re.M)
    # GCC refuses `schedule` on a non-rectangular collapsed loop. The default
    # schedule is harmless here: each element is written by one iteration.
    text = re.sub(r"(#pragma omp parallel for collapse\(\d+\)) schedule\(static\)", r"\1", text)
    head, sep, tail = text.rpartition("    return result;\n")
    assert sep, "pair_half: kernel has no final return"
    collapse = _omp_collapse_setting()
    mirror = ["", "    // mirror ijab: only j >= i was computed; R(j,i,b,a) = R(i,j,a,b)"]
    if collapse > 0:
        mirror.append(f"    #pragma omp parallel for collapse({min(collapse, 2)})")
    mirror += [
        "    for (int i = 0; i < no; ++i)",
        "    for (int j = 0; j < i; ++j)",
        "    for (int a = 0; a < nv; ++a)",
        "    for (int b = 0; b < nv; ++b)",
        f"        {_accessor('result', ['i', 'j', 'a', 'b'])} = "
        f"{_accessor('result', ['j', 'i', 'b', 'a'])};",
    ]
    return head + "\n".join(mirror) + "\n" + sep + tail


def _symmetrize_lines(result_type, free_indices, symmetrizer,
                      spins=None) -> list[str]:
    """R = sum_g s_g g(X), for a kernel whose terms were folded to X by
    `fold_external_symmetry`. One o^n pass over a copy of X.

    ``spins`` (UCC) sizes each loop by its index's spin; None keeps the RCC
    `no`/`nv` bounds.

    The comment line is read by the numpy evaluator in ccgen/tests, so the
    value gates apply the same pass the C++ does.
    """
    if not symmetrizer or len(symmetrizer) < 2:   # the identity group is a no-op
        return []
    names = [i.name for i in free_indices]
    images = []
    for mapping, sign in symmetrizer:
        args = [mapping.get(n, n) for n in names]
        images.append(("+" if sign > 0 else "-", args))
    tag = " ".join(f"{sg}{''.join(a)}" for sg, a in images)
    rhs = " ".join(f"{sg} {_accessor('x', a)}" for sg, a in images)
    out = ["", f"    // symmetrize {''.join(names)}: {tag}", "    {",
           f"        const {result_type} x = result;"]
    collapse = _omp_collapse_setting()
    if collapse > 0 and len(free_indices) >= collapse:
        out.append(f"        #pragma omp parallel for collapse({collapse}) schedule(static)")
    for idx in free_indices:
        out.append(f"        for (int {idx.name} = 0; {idx.name} < {_loop_bound(idx, (spins or {}).get(idx.name))}; ++{idx.name})")
    out.append(f"            {_accessor('result', names)} = {rhs.lstrip('+ ')};")
    out.append("    }")
    return out


# Terms-per-function threshold above which a residual kernel is split into
# `_partN` sub-functions (see _emit_kernel). Smaller = smaller functions = faster
# optimizer, with diminishing returns; measured g++-15 -O1 on the CCSDTQ registry
# object: 512→176s, 256→135s. 256 is the chosen balance (fewer, but still bounded,
# functions). The largest kernel (6871-term sector) splits into ~27 parts.
_KERNEL_CHUNK_TERMS = 256


def _emit_chunked_kernel(
    method, target, header_lines, emitted_terms, result_type, free_indices,
    denominator_type, amplitude_type, required_intermediates,
    intermediate_names, arbitrary, ucc=False, symmetrizer=None,
    result_spins=None, shared_ops=None, slot_spins=None, lam=False,
):
    """Emit a large residual kernel as `_partN` sub-functions accumulating into a
    by-reference `result`, plus the main kernel that allocates `result`, calls
    each part, and returns it. Keeps per-function body size bounded so any -O
    level compiles in ~linear time. See _emit_kernel for why."""
    kernel = _kernel_name(method, target, ucc, lam)

    # F3: with fusion on, reorder so each loop-signature group is CONTIGUOUS
    # before slicing into parts. Chunks are contiguous slices, so an unsorted
    # order would split a group across two `_partN` functions and silently
    # un-fuse most of it -- the fusion would still be "applied" and buy nothing.
    # Reordering is safe because every term accumulates into `result` with `+=`;
    # what it does change is floating-point accumulation order, which is exactly
    # what the F3 bit-identical-energy gate is there to catch.
    fuse = _fuse_loops_setting()
    if fuse > 0:
        groups = group_terms_by_loop_signature(emitted_terms)
        ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[1][0]))
        order = [i for _, positions in ranked for i in positions]
        emitted_terms = [emitted_terms[i] for i in order]

    n_parts = (len(emitted_terms) + _KERNEL_CHUNK_TERMS - 1) // _KERNEL_CHUNK_TERMS

    # H5 (docs/CCGEN_GENERATED_CC_COST.md_SCOPE.md): build each dressed operator
    # ONCE and pass it to the parts, instead of every part rebuilding the whole set.
    #
    # The comment this replaces called the per-part rebuild "cheap". It was, for an
    # UNDRESSED emit, where `required_intermediates` is empty. Dressing populated
    # that list and nobody re-measured: on the rank-3 triples kernel it emitted 1080
    # builder calls for 270 distinct operators -- 75% duplication -- and a `sample`
    # profile put 67.7% of total runtime in `build_W_*`.
    #
    # A struct rather than 270 parameters: it keeps each part's signature stable as
    # the operator set changes, and one `const&` costs nothing at the call.
    # U3a: with a file-wide residual-ops struct the kernel already holds every
    # intermediate (its last argument), so the parts take that one.
    own_struct = bool(required_intermediates) and not shared_ops
    ops_struct = shared_ops or (f"{kernel}_ops" if required_intermediates else None)
    out: list[str] = []
    if own_struct:
        out.append(f"struct {ops_struct}")
        out.append("{")
        for spec in required_intermediates:
            # `_tensor_type(spec.rank)` is the same expression the builder's own
            # definition uses for its return type (see `_emit_intermediate_builder`),
            # so the struct member and the builder cannot drift. Preferred over
            # `decltype(...)`, which would drag `<utility>` into every generated TU
            # for no benefit.
            out.append(f"    {_tensor_type(spec.rank)} {spec.name};")
        out.append("};")
        out.append("")

    for p in range(n_parts):
        chunk = emitted_terms[p * _KERNEL_CHUNK_TERMS:(p + 1) * _KERNEL_CHUNK_TERMS]
        out.append(f"static void {kernel}_part{p}(")
        out.append(f"    {result_type} &result,")
        out.append(f"    const {_reference_type(ucc)} &reference,")
        out.append("    const TensorCCBlockCache &mo_blocks,")
        params = [f"const {denominator_type} &denominators", *_amp_params(amplitude_type, lam)]
        if ops_struct:
            params.append(f"const {ops_struct} &ops")
        out.extend(f"    {q}{',' if k + 1 < len(params) else ')'}" for k, q in enumerate(params))
        out.append("{")
        out.extend(_orbital_count_preamble(ucc))
        if ucc:
            out.append("    (void)noa; (void)nob; (void)nva; (void)nvb;")
        else:
            out.append("    (void)no; (void)nv;")
        if required_intermediates:
            # Bound as references into the hoisted struct: the term bodies below
            # reference operators by bare name, so this keeps them unchanged.
            for spec in required_intermediates:
                out.append(f"    const auto &{spec.name} = ops.{spec.name};")
        if arbitrary:
            bindings = (_amplitude_view_bindings(chunk)
                        + _eri_view_bindings(chunk)
                        + _fock_view_bindings(chunk))
            out.extend(bindings)
        out.extend(_emit_terms(
            chunk, intermediate_names, arbitrary, ucc, fuse, annotate=False,
            omp_collapse=_omp_collapse_setting(),
            factor_spins=slot_spins))
        out.append("}")
        out.append("")

    # main kernel: allocate result, call the parts, return it. header_lines holds
    # the signature + result allocation already; strip its trailing setup we don't
    # reuse (the parts do their own no/nv + intermediates) by appending calls.
    body = list(header_lines)
    if own_struct:
        body.append(f"    const {ops_struct} ops{{")
        for spec in required_intermediates:
            body.append(
                f"        {_builder_symbol(method, spec.name, lam, ucc)}({_call_args(lam)}),")
        body.append("    };")
    call_tail = ", ops);" if ops_struct else ");"
    for p in range(n_parts):
        body.append(
            f"    {kernel}_part{p}(result, {_call_args(lam)}"
            f"{call_tail}")
    body.extend(_symmetrize_lines(result_type, free_indices, symmetrizer,
                                  result_spins))
    body.append("    return result;")
    body.append("}")
    return "\n".join(out + body)


def _term_index_spins(term, factor_spins) -> dict[str, str]:
    """`ucc_term_index_spins`, plus positional spins from ``factor_spins`` for
    untagged factors. A conflict means a slot table is wrong; refuse it."""
    spins = dict(ucc_term_index_spins(term))
    for factor in term.factors:
        slots = (factor_spins or {}).get(_source_tensor(factor).name)
        if slots is None:
            continue
        for idx, spin in zip(_access_indices(factor), slots):
            if spins.setdefault(idx.name, spin) != spin:
                raise ValueError(
                    f"index {idx.name!r} is spin {spins[idx.name]!r} in the term "
                    f"but {spin!r} in slot table of {_source_tensor(factor).name}")
    return spins


def _operator_slot_spins(specs) -> dict[str, tuple[str, ...]]:
    """Slot spins of each derived operator, read off its own definition.

    Specs come in dependency order, so a definition that reads other derived
    operators (a merged sum Y over the factorizer's W's, U3b) resolves their
    untagged factors from the slots already in the table. Only the operator's
    own indices must agree across its definition terms; dummies are per term."""
    table: dict[str, tuple[str, ...]] = {}
    for spec in specs or ():
        if not spec.definition_terms:
            continue
        own = {i.name for i in spec.indices}
        spins: dict[str, str] = {}
        for term in spec.definition_terms:
            for name, spin in _term_index_spins(term, table).items():
                if name in own and spins.setdefault(name, spin) != spin:
                    raise ValueError(
                        f"{spec.name}: index {name!r} is both spin "
                        f"{spins[name]!r} and {spin!r} across its definition")
        table[spec.name] = tuple(spins[i.name] for i in spec.indices)
    return table


def _builder_index_spins(spec: IntermediateSpec, steps) -> dict[str, str]:
    """One spin per index name across a UCC builder's definition and steps.

    A factored step's scratch arrays are untagged, so an index that meets only
    scratch (and the result) gets no spin from its own step. All steps come from
    the builder's own definition, so its index names are shared; a name with two
    spins would mean that assumption broke, and is refused rather than guessed.
    """
    merged: dict[str, str] = {}
    for term in list(spec.definition_terms) + [s for _, s in steps]:
        for name, spin in ucc_term_index_spins(term).items():
            if merged.setdefault(name, spin) != spin:
                raise ValueError(
                    f"{spec.name}: index {name!r} is both spin {merged[name]!r} "
                    f"and {spin!r} across the builder's terms")
    return merged


def _direct_sibling_deps(
    spec: IntermediateSpec,
    sibling_specs: dict[str, IntermediateSpec] | None,
    lowered_definition_terms: tuple = (),
) -> list[str]:
    """Ordered, deduplicated names of sibling intermediates referenced by *spec*."""
    if not sibling_specs:
        return []
    referenced: list[str] = []
    seen: set[str] = set()
    for term in lowered_definition_terms or spec.definition_terms:
        for factor in term.factors:
            name = getattr(factor, "name", None)
            if name in sibling_specs and name != spec.name and name not in seen:
                seen.add(name)
                referenced.append(name)
    return referenced


def _emit_intermediate_builder(
    method: str,
    spec: IntermediateSpec,
    sibling_names: frozenset[str] | None = None,
    factor_body: bool = False,
    stride_order: bool = False,
    force_arbitrary: bool = False,
    sibling_specs: dict[str, IntermediateSpec] | None = None,
    ucc: bool = False,
    slot_spins: dict[str, tuple[str, ...]] | None = None,
    lam: bool = False,
    pass_siblings: bool = False,
) -> str:
    """``slot_spins`` (UCC): every derived operator's slot spins, built once
    per file by `_operator_slot_spins`. A definition term that reads only
    other operators (a merged sum, U3b) has no spin-tagged factor of its own,
    so its loop bounds and this builder's extents come from this table.

    ``pass_siblings``: when True, sibling intermediates referenced by *spec*
    are received as trailing ``const Tensor&`` parameters (built once in
    topological order by ``build_<shared_ops>``) instead of being rebuilt
    inline inside this function."""
    result_type = _tensor_type(spec.rank)
    if ucc and slot_spins is None:
        slot_spins = _operator_slot_spins((sibling_specs or {}).values())
    amplitude_type = _amplitude_type(method, force_arbitrary)
    denominator_type = _denominator_type(method, force_arbitrary)
    # UCC definition terms are already spin-resolved AlgebraTerms, like the UCC
    # residual terms `_emit_kernel` receives: the closed-shell lowering must not
    # run on them, or their `v` reads skip the canonical spin-block resolution.
    lowered_definition_terms = () if ucc else tuple(
        lower_term_restricted_closed_shell(term, "reference")
        for term in spec.definition_terms
    )
    definition_terms = lowered_definition_terms or tuple(spec.definition_terms)
    if lowered_definition_terms:
        builder_indices = lowered_definition_terms[0].canonical_free_indices
    else:
        builder_indices = spec.indices

    referenced = _direct_sibling_deps(spec, sibling_specs, lowered_definition_terms)

    lines: list[str] = []
    lines.append(f"{result_type} {_builder_symbol(method, spec.name, lam, ucc)}(")
    lines.append(f"    const {_reference_type(ucc)} &reference,")
    lines.append("    const TensorCCBlockCache &mo_blocks,")
    lines.append(f"    const {denominator_type} &denominators,")
    params = list(_amp_params(amplitude_type, lam))
    if pass_siblings and referenced:
        for name in referenced:
            params.append(f"const {_tensor_type(sibling_specs[name].rank)} &{name}")
    lines.extend(f"    {q}{',' if k + 1 < len(params) else ')'}" for k, q in enumerate(params))
    lines.append("{")
    lines.extend(_orbital_count_preamble(ucc))
    from ..optimization.factorize import factored_builder_steps
    steps = factored_builder_steps(spec, stride_order=stride_order)
    result_spins = (_builder_index_spins(spec, steps)
                    if (ucc and spec.definition_terms) else None)
    if result_spins is not None and spec.name in slot_spins:
        result_spins.update(
            {i.name: s for i, s in zip(spec.indices, slot_spins[spec.name])})
    lines.append(
        f"    {result_type} result({_dims_expr(builder_indices, result_type, result_spins)});"
    )
    lines.append("")
    lines.append(
        f"    // Intermediate {spec.name} ({spec.index_space_sig}, usage={spec.usage_count})"
    )

    # V1.3: bind the SIBLING intermediates this definition references, unless
    # `pass_siblings` already bound them as `const Tensor&` parameters.
    if referenced and not pass_siblings:
        for name in referenced:
            lines.append(
                f"    const auto {name} = {_builder_symbol(method, name, lam, ucc)}("
                f"{_call_args(lam)});"
            )
        lines.append("")

    # M3.0: emit the builder body as a factored contraction tree (scratch-step
    # pairwise contractions) instead of one flat n-ary nest, when it factors
    # below the flat cost. Cuts the builder's own FLOP scaling (e.g.
    # W_t1t2v_oooovv o^5v^3 -> o^5v^2) at ~0.3x scratch memory. Falls back to the
    # flat lowered emit for single-step (<=2-factor) definitions.
    arbitrary = amplitude_type == "ArbitraryOrderRCCAmplitudes"
    if arbitrary:
        # bind amplitude views once; the factored steps and the flat definition
        # both reference the same leaf amplitudes, so bind from the definition.
        binding_terms = ([s for _, s in steps] if (factor_body and len(steps) > 1)
                         else definition_terms)
        bindings = (_amplitude_view_bindings(binding_terms)
                    + _eri_view_bindings(binding_terms)
                    + _fock_view_bindings(binding_terms))
        if bindings:
            lines.extend(bindings)
            lines.append("")
    if factor_body and len(steps) > 1:
        scratch_names = frozenset(
            lhs for lhs, _ in steps if lhs != "result")
        names_in_scope = (sibling_names or frozenset()) | scratch_names
        factor_spins = dict(slot_spins) if ucc else {}
        for lhs, step in steps:
            if lhs != "result":
                stype = _tensor_type(len(step.free_indices))
                lines.append(
                    f"    {stype} {lhs}({_dims_expr(step.free_indices, stype, result_spins)});")
            # Builders thread like the residual nests: each nest writes disjoint
            # elements of its lhs, and each step is its own parallel region, so
            # the barrier orders a scratch write before the next step reads it.
            lines.append(emit_planck_term(
                step, lhs=lhs, indent=4, intermediate_names=names_in_scope,
                arbitrary_amplitudes=arbitrary, ucc=ucc,
                omp_collapse=_omp_collapse_setting(), factor_spins=factor_spins))
            if ucc and lhs != "result":
                factor_spins[lhs] = tuple(
                    result_spins[i.name] for i in step.free_indices)
            lines.append("")
    else:
        for i, term in enumerate(definition_terms, start=1):
            lines.append(f"    // Definition term {i}")
            lines.append(emit_planck_term(
                term, lhs="result", indent=4, intermediate_names=sibling_names,
                arbitrary_amplitudes=arbitrary, ucc=ucc,
                omp_collapse=_omp_collapse_setting(),
                factor_spins=slot_spins if ucc else None))
            lines.append("")
    lines.append("    return result;")
    lines.append("}")
    return "\n".join(lines)


def _bundle_emitted(method: str, force_arbitrary: bool) -> bool:
    """Whether the file emits a `GeneratedArbitraryOrderKernels` bundle."""
    return force_arbitrary or max(parse_cc_level(method), default=0) >= 4


def _residual_ops_name(method: str, ucc: bool, lam: bool = False) -> str:
    return f"{'ucc_' if ucc else ''}{_lam_tag(lam)}{method}_residual_ops"


def _topological_spec_closure(
    roots: list[IntermediateSpec],
    sibling_specs: dict[str, IntermediateSpec],
) -> list[IntermediateSpec]:
    """Return every spec in *roots* and its transitive sibling dependencies in
    dependency-first topological order (each spec appears once, after all its
    dependencies)."""
    ordered: list[IntermediateSpec] = []
    visited: set[str] = set()

    def visit(spec: IntermediateSpec) -> None:
        if spec.name in visited:
            return
        visited.add(spec.name)
        for dep in _direct_sibling_deps(spec, sibling_specs):
            visit(sibling_specs[dep])
        ordered.append(spec)

    for root in roots:
        visit(root)
    return ordered


def _emit_residual_ops(
    method,
    struct,
    specs,
    force_arbitrary,
    lam=False,
    ucc=False,
    build_order: list[IntermediateSpec] | None = None,
    sibling_specs: dict[str, IntermediateSpec] | None = None,
) -> list[str]:
    """The residual-ops struct and its builder (U3a + shared sub-builders).

    Every spec in *build_order* (the transitive dependency closure of *specs*)
    is built ONCE in topological order and passed by ``const&`` into every
    dependent builder, eliminating repeated sub-builder calls (e.g. 8 -> 4
    ``W_t2v_oovv`` builds in CCSD and 63/170 repeated sub-builders in Λ-CCSD).
    Local-only sub-builders not in *specs* are freed when ``build_<struct>``
    returns; members of *specs* are moved into the returned struct."""
    amplitude_type = _amplitude_type(method, force_arbitrary)
    denominator_type = _denominator_type(method, force_arbitrary)
    lines = [f"struct {struct}", "{"]
    lines += [f"    {_tensor_type(spec.rank)} {spec.name};" for spec in specs]
    lines += ["};", "",
              f"static {struct} build_{struct}(",
              f"    const {_reference_type(ucc)} &reference,",
              "    const TensorCCBlockCache &mo_blocks,",
              f"    const {denominator_type} &denominators,"]
    params = _amp_params(amplitude_type, lam)
    lines += [f"    {q}{',' if k + 1 < len(params) else ')'}" for k, q in enumerate(params)]
    lines += ["{"]
    if build_order is not None and sibling_specs is not None:
        union_names = {s.name for s in specs}
        base_args = _call_args(lam)
        for spec in build_order:
            deps = _direct_sibling_deps(spec, sibling_specs)
            call_args = base_args + ("".join(f", {d}" for d in deps))
            qual = "auto" if spec.name in union_names else "const auto"
            lines.append(
                f"    {qual} {spec.name} = {_builder_symbol(method, spec.name, lam, ucc)}"
                f"({call_args});"
            )
        lines.append(f"    return {struct}{{")
        lines += [f"        std::move({spec.name})," for spec in specs]
        lines += ["    };", "}"]
    else:
        lines += [f"    return {struct}{{"]
        lines += [f"        {_builder_symbol(method, spec.name, lam, ucc)}({_call_args(lam)}),"
                  for spec in specs]
        lines += ["    };", "}"]
    return lines


def _emit_arbitrary_order_kernel_bundle(
    method: str,
    equations: dict[str, list[AlgebraTerm]],
    lowered_equations: dict[str, list[RestrictedClosedShellTerm]],
    force_arbitrary: bool = False,
    ucc: bool = False,
    shared_ops: str | None = None,
) -> str:
    max_rank = max(parse_cc_level(method), default=0)
    if not _bundle_emitted(method, force_arbitrary):
        return ""

    # Split targets into the per-rank REFERENCE residuals (residuals_by_rank) and
    # the higher-Sz SECTOR residuals (`quadruples_aaabaaab`, R3.1.3d), keyed
    # (rank, tag). The sector kernels are emitted as their own functions; B3
    # registers them in the bundle's `sector_residuals` + `sector_tags` so B1
    # allocates the sector amplitude block and B4 evaluates/updates it.
    ranked_targets: list[tuple[int, str]] = []
    sector_targets: list[tuple[int, str, str]] = []   # (rank, tag, target)
    for target, terms in equations.items():
        if target == "energy":
            continue
        rank = _target_rank(target, terms, lowered_equations.get(target))
        m = re.search(r"_([ab]+)$", target)
        if m:
            sector_targets.append((rank, m.group(1), target))
        else:
            ranked_targets.append((rank, target))
    ranked_targets.sort()
    sector_targets.sort()

    args = "reference, mo_blocks, denominators, amplitudes"
    call_tail = ", ops" if shared_ops else ""

    def _signature(indent: str, returns: str) -> list[str]:
        return [
            f"{indent}[](",
            f"{indent}    const {_reference_type(ucc)} &reference,",
            f"{indent}    const TensorCCBlockCache &mo_blocks,",
            f"{indent}    const ArbitraryOrderDenominatorCache &denominators,",
            f"{indent}    const ArbitraryOrderRCCAmplitudes &amplitudes) -> {returns}",
            f"{indent}{{",
        ]

    def _residual_lambda(target: str, indent: str) -> list[str]:
        # One kernel on its own builds the whole struct; the runtime uses
        # `all_residuals` below, which builds it once for every kernel.
        build = ([f"{indent}    const auto ops = build_{shared_ops}({args});"]
                 if shared_ops else [])
        return _signature(indent, "TensorND") + build + [
            f"{indent}    return to_tensor_nd("
            f"{_kernel_name(method, target, ucc)}({args}{call_tail}));",
            f"{indent}}}",
        ]

    def _all_residuals_lambda(indent: str) -> list[str]:
        body = [f"{indent}    const auto ops = build_{shared_ops}({args});",
                f"{indent}    std::vector<TensorND> out;",
                f"{indent}    out.reserve({len(ranked_targets) + len(sector_targets)});"]
        for target in [t for _, t in ranked_targets] + [t for _, _, t in sector_targets]:
            body.append(f"{indent}    out.push_back(to_tensor_nd("
                        f"{_kernel_name(method, target, ucc)}({args}, ops)));")
        return (_signature(indent, "std::vector<TensorND>") + body
                + [f"{indent}    return out;", f"{indent}}};"])

    lines: list[str] = []
    factory = f"make_generated_{'ucc_' if ucc else ''}{method}_kernels"
    lines.append(f"GeneratedArbitraryOrderKernels<{_reference_type(ucc)}> {factory}()")
    lines.append("{")
    lines.append(f"    GeneratedArbitraryOrderKernels<{_reference_type(ucc)}> kernels;")
    lines.append(f"    kernels.max_excitation_rank = {max_rank};")
    lines.append(f"    kernels.energy = {_kernel_name(method, 'energy', ucc)};")
    lines.append(f"    kernels.residuals_by_rank.reserve({max_rank});")
    for rank, target in ranked_targets:
        lines.append("    kernels.residuals_by_rank.push_back(")
        lines.extend(_residual_lambda(target, "        "))
        lines.append("        );")
    for rank, tag, target in sector_targets:
        lines.append(f'    kernels.sector_tags.push_back({{{rank}, "{tag}"}});')
        lines.append("    kernels.sector_residuals.push_back(")
        lines.append(f'        {{{rank}, "{tag}",')
        lines.extend(_residual_lambda(target, "         "))
        lines.append("        });")
    if shared_ops:
        lines.append("    kernels.all_residuals =")
        lines.extend(_all_residuals_lambda("        "))
    lines.append("    return kernels;")
    lines.append("}")
    return "\n".join(lines)


def _emit_lambda_kernel_bundle(method, equations, lowered_equations, shared_ops,
                               ucc=False, scales=None) -> str:
    """`make_generated_[ucc_]lambda_<method>_kernels()`: every Λ residual from
    one evaluation, read with t and λ (docs/CC_LAMBDA_SCOPE.md, 3b). Order: the
    per-rank reference residuals by rank, then the block-tagged ones in
    `sector_tags` order (UCC has only the latter, as its T bundle).
    `diagonal_scale` holds each output's c (`lagrangian.lambda_diagonal_scale`),
    in the same order: the solver divides by c·D."""
    ranked, sectors = [], []
    for target, terms in equations.items():
        if target == "energy":
            continue
        rank = _target_rank(target, terms, lowered_equations.get(target))
        m = re.search(r"_([ab]+)$", target)
        (sectors.append((rank, m.group(1), target)) if m else ranked.append((rank, target)))
    ranked.sort()
    sectors.sort()
    args = _call_args(True)
    factory = f"make_generated_{'ucc_' if ucc else ''}lambda_{method}_kernels"
    lines = [f"GeneratedLambdaKernels<{_reference_type(ucc)}> {factory}()",
             "{",
             f"    GeneratedLambdaKernels<{_reference_type(ucc)}> kernels;",
             f"    kernels.max_excitation_rank = {max(parse_cc_level(method))};"]
    lines += [f'    kernels.sector_tags.push_back({{{r}, "{tag}"}});' for r, tag, _ in sectors]
    order = [t for _, t in ranked] + [t for _, _, t in sectors]
    lines.append("    kernels.diagonal_scale = {"
                 + ", ".join(repr(float(scales[t])) for t in order) + "};")
    lines += ["    kernels.residuals = [](",
              f"        const {_reference_type(ucc)} &reference,",
              "        const TensorCCBlockCache &mo_blocks,",
              "        const ArbitraryOrderDenominatorCache &denominators,",
              "        const ArbitraryOrderRCCAmplitudes &amplitudes,",
              "        const ArbitraryOrderRCCAmplitudes &lambdas) -> std::vector<TensorND>",
              "    {"]
    if shared_ops:
        lines.append(f"        const auto ops = build_{shared_ops}({args});")
    lines += ["        std::vector<TensorND> out;",
              f"        out.reserve({len(ranked) + len(sectors)});"]
    tail = ", ops" if shared_ops else ""
    for target in order:
        lines.append(f"        out.push_back(to_tensor_nd("
                     f"{_kernel_name(method, target, ucc, True)}({args}{tail})));")
    lines += ["        return out;", "    };", "    return kernels;", "}"]
    return "\n".join(lines)


def _emit_density_kernel_bundle(method, equations, shared_ops, ucc=False) -> str:
    """`make_generated_[ucc_]density_<method>_kernels()`: every density block
    (∂L/∂f_oo, ...) from one evaluation, in `blocks` order, each an array in
    its block's slot order (docs/CC_LAMBDA_SCOPE.md, 3d)."""
    args = _call_args(True)
    factory = f"make_generated_{'ucc_' if ucc else ''}density_{method}_kernels"
    order = list(equations)
    lines = [f"GeneratedDensityKernels<{_reference_type(ucc)}> {factory}()",
             "{",
             f"    GeneratedDensityKernels<{_reference_type(ucc)}> kernels;",
             f"    kernels.max_excitation_rank = {max(parse_cc_level(method))};"]
    lines += [f'    kernels.blocks.push_back("{t}");' for t in order]
    lines += ["    kernels.compute = [](",
              f"        const {_reference_type(ucc)} &reference,",
              "        const TensorCCBlockCache &mo_blocks,",
              "        const ArbitraryOrderDenominatorCache &denominators,",
              "        const ArbitraryOrderRCCAmplitudes &amplitudes,",
              "        const ArbitraryOrderRCCAmplitudes &lambdas) -> std::vector<TensorND>",
              "    {"]
    if shared_ops:
        lines.append(f"        const auto ops = build_{shared_ops}({args});")
    lines += ["        std::vector<TensorND> out;", f"        out.reserve({len(order)});"]
    tail = ", ops" if shared_ops else ""
    for target in order:
        lines.append(f"        out.push_back(to_tensor_nd("
                     f"{_kernel_name(method, target, ucc, 'density')}({args}{tail})));")
    lines += ["        return out;", "    };", "    return kernels;", "}"]
    return "\n".join(lines)


def emit_planck_translation_unit(
    method: str,
    equations: dict[str, list[AlgebraTerm]],
    intermediates: Sequence[IntermediateSpec] | None = None,
    lowered_equations: dict[str, list[RestrictedClosedShellTerm]] | None = None,
    factor_builder_bodies: bool = False,
    force_arbitrary: bool = False,
    spin_adapted: bool = False,
    ucc: bool = False,
    symmetrizers: dict[str, Sequence[tuple[dict[str, str], int]]] | None = None,
    lambda_scales: dict[str, float] | None = None,
    density: bool = False,
) -> str:
    """Emit a Planck-compatible C++ translation unit.

    ``factor_builder_bodies`` (M3.0): emit each intermediate's `build_W` as a
    factored contraction tree (scratch-step pairwise contractions) instead of one
    flat n-ary loop nest, cutting the builder's own FLOP scaling. Default off ->
    byte-identical flat emit.

    ``spin_adapted`` (R3.1.3d): the ``equations`` are ALREADY spatial RCC
    ``AlgebraTerm``s from ``spin_adapt_equations`` -- the genuine spatial
    contraction (2*(direct)-(exchange)), the whole point of the spin adaptation.
    Skip the relabel-only ``lower_equations_restricted_closed_shell`` (which would
    both re-apply the defect it was meant to replace AND crash on the multi-Sz
    target names like ``quadruples_aaabaaab``); emit the AlgebraTerms directly.

    ``lambda_scales`` (Λ kernels, docs/CC_LAMBDA_SCOPE.md): the equations are
    Λ residuals, and this maps each to its Jacobi diagonal scale.

    ``density``: the equations are density blocks (``f_oo``, ...: ∂L/∂f per
    space block, free indices in the block's slot order), read with t and λ
    like the Λ residuals and bundled by ``_emit_density_kernel_bundle``."""
    method = method.lower()
    lam = "density" if density else lambda_scales is not None
    if spin_adapted:
        lowered_equations = {}                  # emit AlgebraTerms directly
    else:
        lowered_equations = lowered_equations or lower_equations_restricted_closed_shell(
            equations
        )
    lines: list[str] = []
    lines.append("// Auto-generated by ccgen")
    lines.append(f"// Planck tensor kernels for {method.upper()}")
    lines.append("")
    lines.append('#include "post_hf/cc/tensor_backend.h"')
    if force_arbitrary or max(parse_cc_level(method), default=0) >= 4:
        lines.append('#include "post_hf/cc/generated_arbitrary_runtime.h"')
    lines.append("")
    lines.append("namespace HartreeFock::Correlation::CC")
    lines.append("{")
    lines.append("")

    # U3a + shared sub-builders: compute the residual-ops struct and its
    # transitive builder closure BEFORE emitting intermediate builders, so
    # builders in the closure receive their sibling dependencies by `const&`
    # instead of rebuilding them inline.
    shared_ops = None
    union: list[IntermediateSpec] = []
    ops_build_order: list[IntermediateSpec] = []
    ops_closure_names: set[str] = set()
    sibling_spec_map = {spec.name: spec for spec in intermediates} if intermediates else {}
    if intermediates and _bundle_emitted(method, force_arbitrary):
        seen: set[str] = set()
        for target, terms in equations.items():
            if target == "energy":
                continue
            for spec in _required_intermediates(terms, sibling_spec_map):
                if spec.name not in seen:
                    seen.add(spec.name)
                    union.append(spec)
        if union:
            shared_ops = _residual_ops_name(method, ucc, lam)
            ops_build_order = _topological_spec_closure(union, sibling_spec_map)
            ops_closure_names = {s.name for s in ops_build_order}

    if intermediates:
        sibling_names = frozenset(spec.name for spec in intermediates)
        file_slot_spins = _operator_slot_spins(intermediates) if ucc else None
        for spec in intermediates:
            if not _is_supported_tensor_rank(spec.rank):
                continue
            lines.append(_emit_intermediate_builder(
                method, spec, sibling_names, factor_body=factor_builder_bodies,
                stride_order=factor_builder_bodies, force_arbitrary=force_arbitrary,
                sibling_specs=sibling_spec_map, ucc=ucc, slot_spins=file_slot_spins,
                lam=lam, pass_siblings=(spec.name in ops_closure_names)))
            lines.append("")

    if shared_ops:
        lines.extend(_emit_residual_ops(
            method, shared_ops, union, force_arbitrary, lam, ucc,
            build_order=ops_build_order, sibling_specs=sibling_spec_map))
        lines.append("")

    for target, terms in equations.items():
        lines.append(
            _emit_kernel(
                method,
                target,
                terms,
                lowered_terms=lowered_equations.get(target),
                intermediates=intermediates,
                force_arbitrary=force_arbitrary,
                ucc=ucc,
                symmetrizer=(symmetrizers or {}).get(target),
                # Spatial doubles: R(i,j,a,b) = R(j,i,b,a). Under UCC the swap
                # maps an abab block to baba, another block, so not there.
                # Not for Λ: G is not pair symmetric; the symmetrizer makes R so.
                pair_half=spin_adapted and not ucc and not lam and target == "doubles",
                shared_ops=shared_ops if target != "energy" else None,
                lam=lam,
            )
        )
        lines.append("")

    if density:
        bundle_code = _emit_density_kernel_bundle(method, equations, shared_ops, ucc)
    elif lam:
        bundle_code = _emit_lambda_kernel_bundle(
            method, equations, lowered_equations, shared_ops, ucc, lambda_scales)
    else:
        bundle_code = _emit_arbitrary_order_kernel_bundle(
            method,
            equations,
            lowered_equations,
            force_arbitrary=force_arbitrary,
            ucc=ucc,
            shared_ops=shared_ops,
        )
    if bundle_code:
        lines.append(bundle_code)
        lines.append("")

    lines.append("} // namespace HartreeFock::Correlation::CC")
    return with_gemm_include("\n".join(lines))
