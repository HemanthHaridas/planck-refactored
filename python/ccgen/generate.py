"""Top-level CC equation generation API."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .hamiltonian import build_hamiltonian
from .cluster import build_cluster, build_tn, canonicalize_cc_level, parse_cc_level
from .algebra import bch_expand_from_prefix_levels, bch_levels, bch_result_from_levels
from .expr import Expr
from .project import (
    iter_projected_terms_from_terms,
    bucket_terms_by_manifold,
    AlgebraTerm,
    manifold_name,
)
from .canonicalize import (
    canonicalize_term,
    canonicalize_term_to_fixed_point,
    merge_exact_term_into_buckets,
    merge_term_into_buckets,
    term_is_zero_before_canonicalization,
    collect_fock_diagonals,
)
from .emit.pretty import format_equations, format_equations_with_intermediates
from .emit.einsum import format_equations_einsum
from .emit.cpp_loops import (
    emit_translation_unit,
    emit_optimized_translation_unit,
    emit_blas_translation_unit,
)
from .emit.planck_tensor_cpp import emit_planck_translation_unit
from .lowering import lower_equations_restricted_closed_shell, RestrictedClosedShellTerm
from .tensor_ir import lower_equations, lower_equations_ex, BackendTerm, BackendTermEx


@dataclass
class PipelineStats:
    """Term count and timing statistics from a generation run."""

    method: str = ""
    bch_terms: int = 0
    bch_time_s: float = 0.0
    bch_cache_hit: bool = False
    bch_reused_from: str | None = None
    manifolds: dict[str, dict[str, int | float]] = field(
        default_factory=dict,
    )

    def summary(self) -> str:
        """Return a human-readable summary of the pipeline statistics."""
        lines = [
            f"{self.method.upper()} generation:",
            f"  After BCH expansion:     {self.bch_terms:>6d} terms"
            f"  ({self.bch_time_s:.2f}s)",
        ]
        if self.bch_cache_hit:
            lines.append("  BCH cache:              exact cache hit")
        elif self.bch_reused_from is not None:
            lines.append(f"  BCH prefix reuse:       {self.bch_reused_from.upper()}")
        for name, stats in self.manifolds.items():
            lines.append(f"  {name}:")
            lines.append(
                f"    After Wick projection: {stats['after_projection']:>6d} terms"
                f"  ({stats['projection_time_s']:.2f}s)"
            )
            if stats.get("after_connected_filter", None) is not None:
                lines.append(
                    f"    After connected filter:{stats['after_connected_filter']:>6d} terms"
                )
            if stats.get("after_precanonical_prune") is not None:
                lines.append(
                    f"    After pre-canonical prune:{stats['after_precanonical_prune']:>6d} terms"
                )
            lines.append(
                f"    After canonicalization: {stats['after_canonicalization']:>6d} terms"
                f"  ({stats['canonicalization_time_s']:.2f}s)"
            )
            lines.append(
                f"    After merge_like_terms:{stats['after_merge']:>6d} terms"
            )
            if stats.get("after_denom_collection") is not None:
                lines.append(
                    f"    After denom collection:{stats['after_denom_collection']:>6d} terms"
                )
            if stats.get("after_perm_grouping") is not None:
                lines.append(
                    f"    After perm grouping:   {stats['after_perm_grouping']:>6d} terms"
                )
            if stats.get("after_symmetry") is not None:
                lines.append(
                    f"    After symmetry exploit:{stats['after_symmetry']:>6d} terms"
                )
        return "\n".join(lines)


# Module-level storage for the most recent pipeline stats.
last_stats: PipelineStats | None = None

_PARALLEL_ENV_VAR = "CCGEN_PARALLEL_WORKERS"
_MIN_CHUNK_TERMS = 8
_CACHE_VERSION = 1
_BCH_CACHE_VERSION = 1
_BCH_MAX_ORDER = 4


def targets_for_method(method: str) -> list[str]:
    """Derive the default projection targets for a CC method.

    Returns ``["energy"]`` plus the manifold name for each
    excitation rank present in *method*.
    """
    ranks = parse_cc_level(method)
    return ["energy"] + [manifold_name(r) for r in ranks]


def _generate_diagram_equations(
    method: str,
    targets: list[str],
    canonical_fock: bool,
) -> dict[str, list[AlgebraTerm]]:
    """The DIAGRAM engine (D4.2): build each residual manifold from the
    solve-free diagram weights instead of BCH + Wick projection.

    Each manifold's terms are the signed AlgebraTerm orbit of every enumerated
    diagram (``diagram_manifold_terms``) plus the bare Hamiltonian term, then run
    through the SAME finalization the wick path uses
    (``canonicalize_term_to_fixed_point`` + ``merge_term_into_buckets``). The
    result is EQUIVALENT to the wick output -- verified by residual equality (the
    correct gate; canonical-multiset equality is NOT expected, because the two
    paths split repeated-factor terms differently, an exchange-symmetry
    representational choice that lowers/emits to the same kernel).
    """
    from .canonicalize import (
        canonicalize_term_to_fixed_point, merge_term_into_buckets,
    )
    from .diagram import diagram_manifold_terms
    from .project import _NAME_TO_RANK

    ranks = parse_cc_level(method)

    def finalize(raw_terms):
        buckets: dict = {}
        order: list = []
        for t in raw_terms:
            merge_term_into_buckets(
                canonicalize_term_to_fixed_point(t), buckets, order
            )
        return [buckets[s] for s in order if buckets[s].coeff != 0]

    equations: dict[str, list[AlgebraTerm]] = {}
    for manifold in targets:
        bra = _NAME_TO_RANK[manifold]  # energy=0, singles=1, ...
        equations[manifold] = finalize(diagram_manifold_terms(ranks, bra))

    if canonical_fock:
        equations = {
            manifold: [t for t in terms if not _drops_under_canonical_fock(t)]
            for manifold, terms in equations.items()
        }
    return equations


def _resolve_parallel_workers(parallel_workers: int | None) -> int:
    if parallel_workers is not None:
        return max(1, parallel_workers)

    env_value = os.environ.get(_PARALLEL_ENV_VAR)
    if env_value:
        try:
            return max(1, int(env_value))
        except ValueError:
            return 1
    return 1


def _chunk_term_bucket(
    terms: tuple[object, ...],
    workers: int,
) -> list[tuple[object, ...]]:
    # Tiny workloads are cheaper to run serially than to pickle, dispatch, and
    # merge across worker processes.  Once a bucket is large enough, split it
    # into reasonably even chunks so each worker gets a similar amount of work.
    if workers <= 1 or len(terms) < workers * _MIN_CHUNK_TERMS:
        return [terms]

    chunk_size = max(_MIN_CHUNK_TERMS, (len(terms) + workers - 1) // workers)
    return [
        terms[offset:offset + chunk_size]
        for offset in range(0, len(terms), chunk_size)
    ]


def _process_term_chunk(
    terms: tuple[object, ...],
    manifold: str,
    connected_only: bool,
) -> tuple[dict[str, int | float], tuple[AlgebraTerm, ...]]:
    raw_count = 0
    filtered_count = 0
    canonicalized_count = 0
    projection_time = 0.0
    canonicalization_time = 0.0
    raw_buckets: dict[tuple[object, ...], AlgebraTerm] = {}
    raw_order: list[tuple[object, ...]] = []
    buckets: dict[tuple[object, ...], AlgebraTerm] = {}
    order: list[tuple[object, ...]] = []

    # Projection is streamed term-by-term so we never materialize the full
    # projected list for a large BCH expansion.  This keeps memory usage closer
    # to "current chunk" size instead of "all terms for the manifold".
    projected_terms = iter(iter_projected_terms_from_terms(
        terms, manifold, require_connected=connected_only))

    while True:
        t1 = time.monotonic()
        try:
            projected = next(projected_terms)
        except StopIteration:
            break
        projection_time += time.monotonic() - t1
        raw_count += 1
        if connected_only and manifold not in ("energy", "reference"):
            if not projected.connected:
                continue
            filtered_count += 1

        # Many projected terms can be recognized as zero before the more
        # expensive canonicalization step.  Pruning them here keeps the later
        # merge/canonicalize passes focused on genuinely distinct algebra.
        if term_is_zero_before_canonicalization(projected):
            continue
        merge_exact_term_into_buckets(projected, raw_buckets, raw_order)

    raw_terms = [
        raw_buckets[sig] for sig in raw_order if raw_buckets[sig].coeff != 0
    ]

    for raw_term in raw_terms:
        # Canonicalization normalizes dummy-index naming and tensor ordering so
        # algebraically equivalent terms acquire the same signature and can be
        # merged into a single bucket.
        t1 = time.monotonic()
        # Fixed-point, not a single pass: canonicalize_term is not idempotent
        # (an antisym-factor swap induced by the dummy relabel leaves a residual
        # sign un-folded), so a single pass gives equivalent terms different
        # canonical forms and they fail to merge. See
        # canonicalize_term_to_fixed_point.
        canonical = canonicalize_term_to_fixed_point(raw_term)
        canonicalization_time += time.monotonic() - t1
        canonicalized_count += 1
        merge_term_into_buckets(canonical, buckets, order)

    merged_terms = tuple(
        buckets[sig] for sig in order if buckets[sig].coeff != 0
    )
    stats = {
        "after_projection": raw_count,
        "after_connected_filter": filtered_count,
        "after_precanonical_prune": len(raw_terms),
        "after_canonicalization": canonicalized_count,
        "projection_time_s": projection_time,
        "canonicalization_time_s": canonicalization_time,
    }
    return stats, merged_terms


def _generate_manifold_equation(
    manifold: str,
    terms: tuple[object, ...],
    connected_only: bool,
    collect_denominators: bool,
    permutation_grouping: bool,
    exploit_symmetry: bool,
    parallel_workers: int,
) -> tuple[str, dict[str, int | float], list[AlgebraTerm]]:
    mstats: dict[str, int | float] = {}
    buckets: dict[tuple[object, ...], AlgebraTerm] = {}
    order: list[tuple[object, ...]] = []

    # First parallelization layer: split one manifold's BCH term bucket into
    # chunks.  This is the right level when a single target equation dominates
    # the runtime.
    chunk_terms = _chunk_term_bucket(terms, parallel_workers)
    if len(chunk_terms) == 1:
        chunk_results = [
            _process_term_chunk(
                chunk_terms[0],
                manifold,
                connected_only,
            )
        ]
    else:
        try:
            with ProcessPoolExecutor(max_workers=parallel_workers) as executor:
                chunk_results = list(executor.map(
                    _process_term_chunk,
                    chunk_terms,
                    [manifold] * len(chunk_terms),
                    [connected_only] * len(chunk_terms),
                ))
        except (OSError, PermissionError):
            # Multiprocessing is opportunistic.  If the host disallows process
            # creation or file-descriptor passing, we transparently fall back
            # to the serial path instead of failing the generation request.
            chunk_results = [
                _process_term_chunk(chunk, manifold, connected_only)
                for chunk in chunk_terms
            ]

    projection_time = 0.0
    canonicalization_time = 0.0
    raw_count = 0
    filtered_count = 0
    precanonical_count = 0
    canonicalized_count = 0

    for chunk_stats, chunk_canonical in chunk_results:
        projection_time += float(chunk_stats["projection_time_s"])
        canonicalization_time += float(chunk_stats["canonicalization_time_s"])
        raw_count += int(chunk_stats["after_projection"])
        filtered_count += int(chunk_stats["after_connected_filter"])
        precanonical_count += int(chunk_stats["after_precanonical_prune"])
        canonicalized_count += int(chunk_stats["after_canonicalization"])
        for term in chunk_canonical:
            merge_term_into_buckets(term, buckets, order)

    mstats["projection_time_s"] = projection_time
    mstats["after_projection"] = raw_count

    if connected_only and manifold not in ("energy", "reference"):
        mstats["after_connected_filter"] = filtered_count
    else:
        mstats["after_connected_filter"] = None  # type: ignore[assignment]

    mstats["after_precanonical_prune"] = precanonical_count
    mstats["canonicalization_time_s"] = canonicalization_time
    mstats["after_canonicalization"] = canonicalized_count

    canonical = [
        buckets[sig] for sig in order if buckets[sig].coeff != 0
    ]
    mstats["after_merge"] = len(canonical)

    # The remaining passes are optional algebra simplifications layered after
    # the canonical term list has been established.
    if collect_denominators and manifold not in ("energy", "reference"):
        canonical = collect_fock_diagonals(canonical)
        mstats["after_denom_collection"] = len(canonical)

    if permutation_grouping and manifold not in ("energy", "reference"):
        from .optimization.permutation import apply_permutation_grouping
        canonical = apply_permutation_grouping(canonical)
        mstats["after_perm_grouping"] = len(canonical)

    if exploit_symmetry and manifold not in ("energy", "reference"):
        from .optimization.symmetry import exploit_antisymmetry
        canonical = exploit_antisymmetry(canonical)
        mstats["after_symmetry"] = len(canonical)

    return manifold, mstats, canonical


def _cache_config(
    method: str,
    targets: tuple[str, ...],
    connected_only: bool,
    collect_denominators: bool,
    permutation_grouping: bool,
    exploit_symmetry: bool,
) -> dict[str, object]:
    return {
        "version": _CACHE_VERSION,
        "method": method,
        "targets": list(targets),
        "connected_only": connected_only,
        "collect_denominators": collect_denominators,
        "permutation_grouping": permutation_grouping,
        "exploit_symmetry": exploit_symmetry,
    }


def _cache_root(
    cache_dir: str,
    method: str,
) -> Path:
    return Path(cache_dir).expanduser().resolve() / method


def _bch_cache_config(method: str) -> dict[str, object]:
    return {
        "version": _BCH_CACHE_VERSION,
        "method": method,
        "ranks": parse_cc_level(method),
        "max_order": _BCH_MAX_ORDER,
    }


def _bch_config_path(root: Path) -> Path:
    return root / "bch_config.json"


def _bch_cache_file(root: Path) -> Path:
    return root / "bch_levels.pkl"


def _bch_cache_ready(root: Path, config: dict[str, object]) -> bool:
    config_path = _bch_config_path(root)
    if not config_path.exists():
        root.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return True
    try:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return existing == config


def _load_cached_bch_levels(root: Path) -> tuple[Expr, ...] | None:
    path = _bch_cache_file(root)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def _store_cached_bch_levels(root: Path, levels: tuple[Expr, ...]) -> None:
    if not _bch_cache_ready(root, _bch_cache_config(root.name)):
        return
    path = _bch_cache_file(root)
    with path.open("wb") as handle:
        pickle.dump(levels, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _find_prefix_bch_cache(
    cache_dir: str,
    method: str,
) -> tuple[str, tuple[object, ...]] | None:
    root = Path(cache_dir).expanduser().resolve()
    if not root.exists():
        return None

    method_ranks = tuple(parse_cc_level(method))
    best_method: str | None = None
    best_levels: tuple[Expr, ...] | None = None
    best_len = -1

    for child in root.iterdir():
        if not child.is_dir():
            continue
        config_path = _bch_config_path(child)
        if not config_path.exists():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        candidate_method = str(config.get("method", child.name))
        candidate_ranks = tuple(config.get("ranks", []))
        if not candidate_ranks or len(candidate_ranks) >= len(method_ranks):
            continue
        if not set(candidate_ranks).issubset(method_ranks):
            continue
        # Reuse is only valid when the cached method is a strict prefix in the
        # excitation hierarchy, e.g. CCSD -> CCSDT.  Among valid candidates we
        # prefer the longest prefix to minimize the amount of new BCH work.
        levels = _load_cached_bch_levels(child)
        if levels is None:
            continue
        if len(candidate_ranks) > best_len:
            best_method = candidate_method
            best_levels = levels
            best_len = len(candidate_ranks)

    if best_method is None or best_levels is None:
        return None
    return best_method, best_levels


def _cache_ready(
    root: Path,
    config: dict[str, object],
) -> bool:
    config_path = root / "config.json"
    if not config_path.exists():
        root.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
        return True
    try:
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return existing == config


def _cache_file(root: Path, manifold: str) -> Path:
    return root / f"{manifold}.pkl"


def _load_cached_manifold(
    root: Path,
    manifold: str,
) -> tuple[dict[str, int | float], list[AlgebraTerm]] | None:
    path = _cache_file(root, manifold)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def _store_cached_manifold(
    root: Path,
    manifold: str,
    mstats: dict[str, int | float],
    canonical: list[AlgebraTerm],
) -> None:
    path = _cache_file(root, manifold)
    with path.open("wb") as handle:
        pickle.dump((mstats, canonical), handle, protocol=pickle.HIGHEST_PROTOCOL)


def _drops_under_canonical_fock(term: AlgebraTerm) -> bool:
    """Whether *term* vanishes for a canonical HF reference.

    A canonical Hartree-Fock reference diagonalizes the Fock matrix, so its
    occupied-virtual blocks are zero: ``f_ov = f_vo = 0``. Any term carrying an
    ``f`` factor whose two indices span one occupied and one virtual space is
    therefore identically zero and must be dropped. Diagonal ``f_oo`` / ``f_vv``
    terms survive (they contribute the orbital energies via ``t2 * Fae`` /
    ``t2 * Fmi``), matching the hand-written GCCSD reference in
    ``src/post_hf/cc/ccsd.cpp``, which uses only ``eps_occ`` / ``eps_virt``.
    """
    for fac in term.factors:
        if fac.name == "f" and len(fac.indices) == 2:
            p, q = fac.indices
            if {p.space, q.space} == {"occ", "vir"}:
                return True
    return False


def generate_cc_equations(
    method: str,
    targets: list[str] | None = None,
    connected_only: bool = True,
    collect_denominators: bool = False,
    permutation_grouping: bool = False,
    exploit_symmetry: bool = False,
    canonical_fock: bool = False,
    debug: bool = False,
    parallel_workers: int | None = None,
    cache_dir: str | None = None,
    engine: str = "diagram",
) -> dict[str, list[AlgebraTerm]]:
    """Generate coupled-cluster equations for a given method.

    Parameters
    ----------
    engine : str
        ``"diagram"`` (default) builds each manifold from enumerated diagrams:
        connected by construction and ~200x faster than Wick at CCSDT.
        ``"wick"`` is the textbook BCH + Wick projection; the options below
        marked wick-only (``connected_only=False``, ``collect_denominators``,
        ``permutation_grouping``, ``exploit_symmetry``, ``parallel_workers``,
        ``cache_dir``, ``debug``) need it, and the diagram engine refuses them.
    collect_denominators : bool
        If True, apply orbital energy denominator collection as a
        post-canonicalization pass.  Diagonal Fock terms like
        ``-f(i,i)*t2 + f(a,a)*t2`` are collected into denominator
        tensors ``D(i,a)*t2``.
    permutation_grouping : bool
        If True, apply permutation-based term grouping to merge
        terms related by index permutations (Phase 3).
    exploit_symmetry : bool
        If True, apply implicit antisymmetry exploitation to reduce
        term count (Phase 3, experimental).
    canonical_fock : bool
        If True, drop terms that vanish for a canonical HF reference --
        those carrying an ``f`` factor with an occupied-virtual block
        (``f_ov`` / ``f_vo`` = 0). Matches the hand-written GCCSD reference,
        which uses only diagonal orbital energies. Default False keeps the
        general (Brillouin-incomplete) Fock so the output is unchanged.
    debug : bool
        If True, print term counts and timing at each pipeline stage
        to stderr.  Statistics are also stored in ``ccgen.generate.last_stats``.
    """
    global last_stats

    method = canonicalize_cc_level(method.lower())
    if targets is None:
        targets = targets_for_method(method)

    if engine == "diagram":
        wick_only = {
            "connected_only=False": not connected_only,
            "collect_denominators": collect_denominators,
            "permutation_grouping": permutation_grouping,
            "exploit_symmetry": exploit_symmetry,
            "parallel_workers": parallel_workers not in (None, 1),
            "cache_dir": cache_dir is not None,
            "debug": debug,
        }
        requested = [name for name, on in wick_only.items() if on]
        if requested:
            raise ValueError(
                f"{', '.join(requested)} need engine='wick'; the diagram "
                "engine does not implement them")
        return _generate_diagram_equations(method, targets, canonical_fock)
    if engine != "wick":
        raise ValueError(f"unknown engine {engine!r}; expected 'wick' or 'diagram'")

    # Build the symbolic Hamiltonian H and cluster operator T once, then reuse
    # them throughout the pipeline.  Everything below transforms or projects
    # the resulting BCH-expanded similarity-transformed Hamiltonian.
    H = build_hamiltonian()
    T = build_cluster(method)

    cache_root_path: Path | None = None
    bch_root_path: Path | None = None
    if cache_dir is not None:
        cache_root_path = _cache_root(cache_dir, method)
        bch_root_path = _cache_root(cache_dir, method)

    t0 = time.monotonic()
    bch_cache_hit = False
    bch_reused_from: str | None = None
    bch_levels_cached: tuple[object, ...] | None = None
    if bch_root_path is not None and _bch_cache_ready(
        bch_root_path,
        _bch_cache_config(method),
    ):
        bch_levels_cached = _load_cached_bch_levels(bch_root_path)

    if bch_levels_cached is not None:
        levels = bch_levels_cached
        Hbar = bch_result_from_levels(levels)
        bch_cache_hit = True
    else:
        prefix_cached: tuple[str, tuple[object, ...]] | None = None
        if cache_dir is not None:
            prefix_cached = _find_prefix_bch_cache(cache_dir, method)
        if prefix_cached is not None:
            prefix_method, prefix_levels = prefix_cached
            prefix_ranks = set(parse_cc_level(prefix_method))
            delta_ranks = [
                rank for rank in parse_cc_level(method)
                if rank not in prefix_ranks
            ]
            T_prefix = build_cluster(prefix_method)
            T_delta = build_tn(delta_ranks[0])
            for rank in delta_ranks[1:]:
                T_delta = T_delta + build_tn(rank)
            # Reconstruct Hbar by continuing from the cached prefix BCH levels
            # rather than restarting from H.  For higher-rank methods this can
            # avoid repeating the most expensive lower-order commutators.
            Hbar, levels = bch_expand_from_prefix_levels(
                prefix_levels,
                T_prefix,
                T_delta,
                max_order=_BCH_MAX_ORDER,
            )
            bch_reused_from = prefix_method
        else:
            levels = bch_levels(H, T, max_order=_BCH_MAX_ORDER)
            Hbar = bch_result_from_levels(levels)

        if bch_root_path is not None:
            _store_cached_bch_levels(bch_root_path, levels)

    bch_time = time.monotonic() - t0

    stats = PipelineStats(
        method=method,
        bch_terms=len(Hbar.terms),
        bch_time_s=bch_time,
        bch_cache_hit=bch_cache_hit,
        bch_reused_from=bch_reused_from,
    )

    equations: dict[str, list[AlgebraTerm]] = {}
    target_tuple = tuple(targets)
    term_buckets = bucket_terms_by_manifold(Hbar, target_tuple)
    resolved_workers = _resolve_parallel_workers(parallel_workers)
    if cache_dir is not None:
        config = _cache_config(
            method,
            target_tuple,
            connected_only,
            collect_denominators,
            permutation_grouping,
            exploit_symmetry,
        )
        if not _cache_ready(cache_root_path, config):
            cache_root_path = None

    pending: list[str] = []
    for manifold in target_tuple:
        if cache_root_path is None:
            pending.append(manifold)
            continue
        cached = _load_cached_manifold(cache_root_path, manifold)
        if cached is None:
            pending.append(manifold)
            continue
        mstats, canonical = cached
        stats.manifolds[manifold] = mstats
        equations[manifold] = canonical

    if pending:
        manifold_results: list[tuple[str, dict[str, int | float], list[AlgebraTerm]]] = []
        # Second parallelization layer: distribute different manifolds across
        # workers.  When we take this route, each worker handles its assigned
        # manifold serially to avoid nested process pools.
        use_manifold_parallel = resolved_workers > 1 and len(pending) > 1
        if use_manifold_parallel:
            try:
                with ProcessPoolExecutor(max_workers=min(resolved_workers, len(pending))) as executor:
                    manifold_results = list(executor.map(
                        _generate_manifold_equation,
                        pending,
                        [term_buckets[name] for name in pending],
                        [connected_only] * len(pending),
                        [collect_denominators] * len(pending),
                        [permutation_grouping] * len(pending),
                        [exploit_symmetry] * len(pending),
                        [1] * len(pending),
                    ))
            except (OSError, PermissionError):
                # If manifold-level fan-out is unavailable, retry locally and
                # still allow intra-manifold chunking via resolved_workers.
                manifold_results = [
                    _generate_manifold_equation(
                        manifold,
                        term_buckets[manifold],
                        connected_only,
                        collect_denominators,
                        permutation_grouping,
                        exploit_symmetry,
                        resolved_workers,
                    )
                    for manifold in pending
                ]
        else:
            manifold_results = [
                _generate_manifold_equation(
                    manifold,
                    term_buckets[manifold],
                    connected_only,
                    collect_denominators,
                    permutation_grouping,
                    exploit_symmetry,
                    resolved_workers,
                )
                for manifold in pending
            ]

        for manifold, mstats, canonical in manifold_results:
            stats.manifolds[manifold] = mstats
            equations[manifold] = canonical
            if cache_root_path is not None:
                _store_cached_manifold(cache_root_path, manifold, mstats, canonical)

    # Preserve the caller-requested target order even if cache hits and parallel
    # execution completed in a different sequence.
    stats.manifolds = {
        manifold: stats.manifolds[manifold]
        for manifold in target_tuple
    }
    equations = {
        manifold: equations[manifold]
        for manifold in target_tuple
    }

    if canonical_fock:
        equations = {
            manifold: [
                t for t in terms if not _drops_under_canonical_fock(t)
            ]
            for manifold, terms in equations.items()
        }

    last_stats = stats

    if debug:
        print(stats.summary(), file=sys.stderr)

    return equations


def print_equations(method: str, **kwargs: Any) -> str:
    """Generate and format equations as readable text."""
    eqs = generate_cc_equations(method, **kwargs)
    return format_equations(eqs)


def generate_cc_contractions(
    method: str,
    targets: list[str] | None = None,
    connected_only: bool = True,
) -> dict[str, list[BackendTerm]]:
    """Generate coupled-cluster equations lowered to contraction IR."""
    eqs = generate_cc_equations(
        method,
        targets=targets,
        connected_only=connected_only,
    )
    return lower_equations(eqs)


def generate_cc_equations_lowered(
    method: str,
    orbital_model: str = "restricted_closed_shell",
    **kwargs: Any,
) -> dict[str, list[RestrictedClosedShellTerm]]:
    """Generate equations lowered to a backend-oriented orbital model.

    The current lowering target is ``restricted_closed_shell``, which preserves
    the original algebra terms and annotates each tensor factor with explicit
    spatial-orbital layout metadata for restricted backends.
    """
    eqs = generate_cc_equations(method, **kwargs)
    if orbital_model != "restricted_closed_shell":
        raise ValueError(
            "Unsupported orbital model "
            f"{orbital_model!r}; expected 'restricted_closed_shell'"
        )
    return lower_equations_restricted_closed_shell(eqs)


def generate_cc_contractions_ex(
    method: str,
    targets: list[str] | None = None,
    connected_only: bool = True,
    detect_blas: bool = True,
    tile_occ: int = 16,
    tile_vir: int = 16,
    **kwargs: Any,
) -> dict[str, list[BackendTermEx]]:
    """Generate equations lowered to extended contraction IR with hints.

    Returns ``BackendTermEx`` objects with BLAS hints, FLOP estimates,
    optimal contraction ordering, and blocking hints.
    """
    eqs = generate_cc_equations(
        method,
        targets=targets,
        connected_only=connected_only,
        **kwargs,
    )
    return lower_equations_ex(
        eqs,
        detect_blas=detect_blas,
        tile_occ=tile_occ,
        tile_vir=tile_vir,
    )


def print_einsum(
    method: str,
    use_opt_einsum: bool = False,
    **kwargs: Any,
) -> str:
    """Generate and format equations as numpy einsum code.

    Parameters
    ----------
    use_opt_einsum : bool
        If True and opt_einsum is installed, emit optimized
        contraction paths via ``opt_einsum.contract()``.
    """
    eqs = generate_cc_equations(method, **kwargs)
    return format_equations_einsum(eqs, use_opt_einsum=use_opt_einsum)


def print_cpp(method: str, **kwargs: Any) -> str:
    """Generate and format equations as C++ loop nests."""
    eqs = generate_cc_equations(method, **kwargs)
    return emit_translation_unit(eqs)


def print_cpp_optimized(
    method: str,
    tile_occ: int = 16,
    tile_vir: int = 16,
    use_openmp: bool = True,
    **kwargs: Any,
) -> str:
    """Generate and format equations as tiled C++ loop nests with OpenMP."""
    eqs = generate_cc_equations(method, **kwargs)
    return emit_optimized_translation_unit(
        eqs,
        tile_occ=tile_occ,
        tile_vir=tile_vir,
        use_openmp=use_openmp,
    )


def print_cpp_blas(
    method: str,
    tile_occ: int = 16,
    tile_vir: int = 16,
    use_openmp: bool = True,
    use_blas: bool = True,
    **kwargs: Any,
) -> str:
    """Generate equations as C++ with BLAS/GEMM lowering (Phase 3).

    Detects GEMM patterns in two-factor contractions and emits
    CBLAS dgemm calls.  Falls back to tiled loops for non-GEMM terms.
    """
    eqs = generate_cc_equations(method, **kwargs)
    return emit_blas_translation_unit(
        eqs,
        tile_occ=tile_occ,
        tile_vir=tile_vir,
        use_openmp=use_openmp,
        use_blas=use_blas,
    )


def _dress_operator_equations(eqs, operators=None):
    """D7.3.2d: rewrite each manifold of ``eqs`` into its dressed form (recognized
    W/F operators + tau/tau_c pseudo-amplitudes + bare remainder) and return
    ``(dressed_eqs, ordered_intermediates)``.

    ``operators`` selects which dressed operators to recognize; ``None`` (default)
    uses the full seeded CCSD family, so every existing caller is unchanged. Passing
    a subset dresses only those operators and leaves the rest bare -- used by the
    V1.1e.3 per-operator gate so a regression names one operator rather than a whole
    manifold.

    The intermediates list is dependency-ordered (D7.3.3): the tau/tau_c
    pseudo-amplitude specs come first, then the operator specs that reference
    them, so the emitter materializes ``build_tau``/``build_tau_c`` before
    ``build_Wmnij`` etc. -- no forward reference.

    Assumes ``eqs`` was generated with ``canonical_fock=True`` (Planck feeds only
    a canonical Fock; f_ov terms are runtime-inert -- see cc_canonical_fock_only).
    """
    from .optimization.dressing import (
        seeded_operators,
        assemble_dressed_equation,
        operator_to_intermediate_spec,
        intermediate_dependencies,
        TAU_NAME,
        TAU_CONTRACTED_NAME,
    )
    from .optimization.tau import (
        tau_intermediate_spec,
        tau_contracted_intermediate_spec,
    )
    from .optimization.intermediates import IntermediateSpec

    ops = seeded_operators() if operators is None else list(operators)
    dressed = {m: assemble_dressed_equation(ops, terms) for m, terms in eqs.items()}

    # which intermediates does the dressed equation actually reference?
    #
    # The residual is not the only consumer. An operator's own DEFINITION can reference
    # a pseudo-amplitude (`Wmnij` and `Wabef` are both defined in terms of `tau`), so a
    # name can be needed by the emitted code while appearing nowhere in the residual.
    # Scanning only the residual then emits an operator whose builder calls `build_tau`
    # with no `tau` spec to emit it -- a dangling reference.
    #
    # It happens not to bite on the GCC path, where `tau` also appears in the residual
    # directly, but it does on a spatial (already-adapted) input where those residual
    # uses have been collapsed away. Closing over definitions rather than special-casing
    # that input keeps one rule for both.
    primitives = {"t1", "t2", "v", "f"}
    op_definitions = {op.name: op.definition_terms for op in ops}

    def _names_in(terms):
        return {f.name for t in terms for f in t.factors if f.name not in primitives}

    referenced: set = set()
    frontier = set()
    for terms in dressed.values():
        frontier |= _names_in(terms)
    while frontier:
        name = frontier.pop()
        if name in referenced:
            continue
        referenced.add(name)
        # follow into the operator's definition, so its dependencies are emitted too
        frontier |= _names_in(op_definitions.get(name, ()))

    # usage: count references and record manifolds, per referenced intermediate.
    #
    # Counts definition-site uses alongside residual ones, matching the closure above.
    # Without this a pseudo-amplitude referenced ONLY by an operator definition gets
    # usage_count=0, which `recount_intermediate_usage` rejects as an orphan -- so the
    # emitted spec would be dropped for being unused while its builder is still called.
    # The target list stays residual-only: `usage_targets` names the residual manifolds
    # a spec serves, and a definition-site use belongs to no manifold.
    def usage(name):
        count = 0
        targets = []
        for m, terms in dressed.items():
            n = sum(1 for t in terms for f in t.factors if f.name == name)
            if n:
                count += n
                targets.append(m)
        for owner, terms in op_definitions.items():
            if owner in referenced:
                count += sum(1 for t in terms for f in t.factors if f.name == name)
        return count, tuple(targets)

    pseudo_specs = []
    if TAU_NAME in referenced:
        pseudo_specs.append(tau_intermediate_spec(*usage(TAU_NAME)))
    if TAU_CONTRACTED_NAME in referenced:
        pseudo_specs.append(tau_contracted_intermediate_spec(*usage(TAU_CONTRACTED_NAME)))

    op_specs = []
    for op in ops:
        if op.name in referenced:
            c, tg = usage(op.name)
            spec = operator_to_intermediate_spec(op, canonical_fock=True)
            op_specs.append(
                IntermediateSpec(
                    name=spec.name, indices=spec.indices,
                    definition_terms=spec.definition_terms,
                    usage_count=c, index_space_sig=spec.index_space_sig,
                    usage_targets=tg,
                )
            )

    # pseudo (tau/tau_c) have no operator deps -> first; operators after.
    # (An operator's intermediate_dependencies are all pseudo, so this two-level
    # order is a valid topological sort of the whole DAG.)
    return dressed, pseudo_specs + op_specs


def print_cpp_planck(
    method: str,
    include_intermediates: bool = False,
    intermediate_threshold: int = 5,
    intermediate_memory_budget_bytes: int | None = None,
    intermediate_peak_memory_budget_bytes: int | None = None,
    factorize_tau: bool = False,
    dress_operators: bool = False,
    dressing: str | None = None,
    force_arbitrary: bool = False,
    spin_adapt: bool | None = None,
    ucc: bool = False,
    lambda_: bool = False,
    density: bool = False,
    **kwargs: Any,
) -> str:
    """Emit supported Planck kernels: spatial RCC or spin-blocked UCC.

    RCC spin adaptation is automatic. Dressing is ``none`` or ``derived``.
    Retired settings fail before generation; see docs/CC_GENERATOR_MODES.md.
    ``lambda_`` and ``density`` select the left residual and unrelaxed 1-RDM.
    """
    from .configuration import validate_planck_configuration

    spin_adapt, dressing = validate_planck_configuration(
        spin_adapt=spin_adapt, ucc=ucc, dressing=dressing,
        dress_operators=dress_operators)
    return _print_cpp_planck(
        method, include_intermediates=include_intermediates,
        intermediate_threshold=intermediate_threshold,
        intermediate_memory_budget_bytes=intermediate_memory_budget_bytes,
        intermediate_peak_memory_budget_bytes=intermediate_peak_memory_budget_bytes,
        factorize_tau=factorize_tau, dressing=dressing,
        force_arbitrary=force_arbitrary, spin_adapt=spin_adapt, ucc=ucc,
        lambda_=lambda_, density=density, **kwargs)


def _print_cpp_planck(
    method: str,
    include_intermediates: bool = False,
    intermediate_threshold: int = 5,
    intermediate_memory_budget_bytes: int | None = None,
    intermediate_peak_memory_budget_bytes: int | None = None,
    factorize_tau: bool = False,
    dress_operators: bool = False,
    dressing: str | None = None,
    force_arbitrary: bool = False,
    spin_adapt: bool = False,
    ucc: bool = False,
    lambda_: bool = False,
    density: bool = False,
    **kwargs: Any,
) -> str:
    """Shared emitter implementation; production validates configuration first.

    Raw RCC and recognized dressing remain only for the reproduction API.
    Their presence here does not make those historical modes scientifically valid.

    ``density`` emits the unrelaxed one-particle density blocks instead:
    ∂L/∂f per space block (``f_oo``, ``f_ov``, ``f_vo``, ``f_vv``), read
    with t and λ (docs/CC_LAMBDA_SCOPE.md, 3d). L comes from the
    general-Fock equations, whose f_ov terms make up D_ov; terms still
    carrying an f_ov factor after the derivative vanish on Planck's canonical
    reference and are dropped. Spin-adapted (RCC) only.

    ``lambda_`` emits the Λ residual kernels instead of the T ones
    (docs/CC_LAMBDA_SCOPE.md, 3b): the derivative of the CC Lagrangian built
    from the adapted T equations, read with t and λ, written in λ's
    (occ..., vir...) layout, at any rank, restricted or UCC.

    ``dress_operators=True`` (D7.3) rewrites the residual to reference the
    recognized CC intermediates (Wmnij/Wabef/Wmbej + tau/tau_c) and emits their
    ``build_<name>`` functions, dependency-ordered.  It generates against the
    CANONICAL-Fock residual, but its historical spatial lowering is defective.
    Production callers must use derived dressing instead. Supersedes
    ``factorize_tau`` (which only collapses tau); the two are mutually exclusive.
    Default off -> byte-identical to the undressed emit.

    ``dressing`` (W3.2) selects WHICH route derives the dressed operators:
    ``"none"``, ``"recognized"`` (the hand-seeded fingerprints ``dress_operators``
    has always meant), or ``"derived"`` (the factorizer, deriving operators from
    each term's own contraction tree). ``dress_operators=True`` is the legacy
    spelling of ``"recognized"``. One axis, not two booleans: the routes are
    alternatives, never combined, and both feed the SAME downstream emit path so
    the composition with spin_adapt / ucc / force_arbitrary stays single.
    """
    # V1.2.4: dressing supersedes tau collapse -- dressing already recognizes tau/tau_c as
    # pseudo-amplitudes, so running `factorize_tau` too would materialize tau twice through
    # two different code paths. Before V1.2.1 this combination was silently ignored (the
    # early return fired first), which is why the parent scope recorded it as "already
    # mutually exclusive" -- it was unreachable, not guarded. Raise rather than pick a
    # winner: silent precedence is exactly what disguised the hazard.
    # W3.2: resolve the legacy boolean onto the one axis FIRST, so every check
    # below reads a single variable. `dress_operators=True` is `"recognized"`.
    if dressing is not None and dress_operators:
        raise ValueError(
            "dress_operators is the legacy spelling of dressing='recognized'; pass "
            "one or the other, not both.")
    if dressing is None:
        dressing = "recognized" if dress_operators else "none"
    if dressing not in ("none", "recognized", "derived"):
        raise ValueError(
            f"dressing must be one of none/recognized/derived, got {dressing!r}")
    dress_operators = dressing != "none"

    if dress_operators and factorize_tau:
        raise ValueError(
            "dress_operators and factorize_tau are mutually exclusive: dressing already "
            "recognizes tau/tau_c, so factorize_tau would materialize it twice. Pass only "
            "dress_operators=True.")

    # V1.2.1: dressing feeds the SAME downstream path as every other flag (one exit at
    # the bottom of this function) rather than returning early. The early return made
    # spin_adapt / factorize_tau / force_arbitrary silently unreachable under dressing;
    # composing them is the point of V1.2, and a second emit call site would fork the
    # composition so V5 (UCC) had to be wired twice.
    dressed_intermediates = None
    if dress_operators:
        # Dressing requires the diagram engine; override any conflicting caller
        # kwargs rather than error on a duplicate. The f_ov terms are kept for
        # the density (∂L/∂f_ov) and for derived UCC, whose reference may be
        # ROHF (f_ov != 0, docs/ROHF_CC_GENERATED_SCOPE.md); the derived route
        # factorizes whatever reaches it. RCC references are canonical, and
        # `recognized` collapses Fme on f_ov = 0, so both drop them.
        dress_kwargs = dict(kwargs)
        dress_kwargs.pop("engine", None)
        dress_kwargs.pop("canonical_fock", None)
        general_fock = density or (ucc and dressing == "derived")
        eqs = generate_cc_equations(
            method, engine="diagram", canonical_fock=not general_fock, **dress_kwargs)
        if dressing == "derived":
            # W3.2: the factorizer derives operators from each term's own
            # contraction tree instead of matching hand-seeded fingerprints. It
            # is deliberately NOT applied here -- it runs AFTER spin_adapt below,
            # because it keys on contraction structure and the adapted manifold is
            # the one that reaches the emitter. `recognized` dresses here because
            # its specs must then be adapted alongside the terms.
            pass
        else:
            eqs, dressed_intermediates = _dress_operator_equations(eqs)
            dressed_intermediates = dressed_intermediates or None
    else:
        if density:
            kwargs = dict(kwargs, canonical_fock=False)
        eqs = generate_cc_equations(method, **kwargs)

    if ucc and spin_adapt:
        # Both resolve spin, in opposite directions: spin_adapt COLLAPSES the
        # blocks into one spatial tensor per rank, ucc KEEPS them resolved. Running
        # both would collapse and then attempt to re-resolve, which is not a
        # composition -- raise rather than pick a winner, the same way
        # dress_operators/factorize_tau do.
        raise ValueError(
            "ucc and spin_adapt are mutually exclusive: spin adaptation collapses "
            "spin blocks into one spatial tensor per rank, while UCC keeps them "
            "resolved. Pass only one.")

    if ucc:
        # U4: keep the spin blocks resolved instead of collapsing them, so an
        # unrestricted reference drives one residual per stored block
        # (`doubles_aaaa`, `doubles_abab`, ...). Every target is block-tagged, so
        # the emitted bundle carries no per-rank reference residual at all -- an
        # ALL-SECTORS bundle, which the runtime accepts as of U4.0.
        from .spin import ucc_adapt_equations
        eqs = ucc_adapt_equations(eqs)

    if spin_adapt:
        # R1.0: spin-adapt the GCC manifold to restricted (spatial) terms so the
        # emitted kernel is a genuine spatial contraction (2*(direct)-(exchange)),
        # not spin-orbital algebra bound to spatial storage (the defect).
        from .spin import spin_adapt_equations
        eqs = spin_adapt_equations(eqs)

        # V1.2.2: the dressed operator specs must be adapted TOO, not left in GCC form.
        # Adaptation changes three of the five declared layouts (tau vvoo->oovv, tau_c
        # vvoo->oovv, Wmbej ovvo->oovv), so emitting the GCC specs alongside a
        # spin-adapted residual declares one layout and builds another -- the residual
        # would reference spatially-adapted Wmbej while build_Wmbej built the GCC slot
        # order. `adapter=` is left at its default here but kept a parameter of
        # adapt_intermediate_spec so V5 (UCC) is a substitution, not a second path.
        if dressed_intermediates is not None:
            from .optimization.intermediates import validate_intermediate_specs
            from .spin import adapt_intermediate_spec

            dressed_intermediates = [
                adapt_intermediate_spec(spec) for spec in dressed_intermediates]
            # V1.1f as a wired assertion, not merely a test: this is the one place a
            # declared-vs-built layout mismatch would be introduced, so the guard is
            # load-bearing here rather than precautionary.
            problems = validate_intermediate_specs(dressed_intermediates)
            if problems:
                raise ValueError(
                    "adapted dressed intermediate specs are invalid: "
                    + "; ".join(problems))

        # CSE intermediate detection (detect_intermediates / rewrite_equations)
        # was built for the raw occ-first spin-orbital layout and is NOT validated
        # on spin-adapted spatial terms: rewriting mislabels indices (occ/vir size
        # mismatch), and the combination has no numeric gate (the validated V4
        # CCSDTQ==FCI path used no intermediates). It also explodes compile time
        # (~1544 build_W_* functions -> a ~26 min -O3 registry compile). So the
        # two are mutually exclusive: spin-adaptation forces intermediates OFF
        # until CSE is validated on the spatial layout. See
        # docs/CCGEN_CCSDTQ_MULTISECTOR.md.
        if include_intermediates:
            include_intermediates = False

    if density:
        if not (spin_adapt or ucc) or lambda_ or dressing == "recognized":
            raise NotImplementedError(
                "density kernels are emitted from spin-adapted or UCC equations, undressed "
                "or dressing='derived', and not together with lambda_ "
                "(docs/CC_LAMBDA_SCOPE.md, 3d)")
        from .lagrangian import density_terms, lagrangian_terms

        def carries_f_ov(term):
            return any(f.name.split("_")[0] == "f" and f.indices[0].space != f.indices[1].space
                       for f in term.factors)

        spin = "ucc" if ucc else "rcc"
        dens = density_terms(lagrangian_terms(eqs, spin), spin)
        eqs = {f"{name}_{block}": kept
               for name in (("f_aa", "f_bb") if ucc else ("f",))
               for block in ("oo", "ov", "vo", "vv")
               if (kept := [t for t in dens[name].get(block, ()) if not carries_f_ov(t)])}

    lambda_symmetrizers = None
    if lambda_:
        if not (spin_adapt or ucc) or dressing == "recognized":
            raise NotImplementedError(
                "Λ kernels are emitted from spin-adapted or UCC equations, undressed "
                "or dressing='derived' (docs/CC_LAMBDA_SCOPE.md, 3b)")
        from .lagrangian import lambda_diagonal_scale, lambda_residual_terms
        from .optimization.permutation import block_symmetry_group, fold_external_symmetry
        eqs = lambda_residual_terms(eqs, "ucc" if ucc else "rcc", occ_first=True)
        # Each Λ residual is G symmetrized over its amplitude block's group,
        # R = Σ_g s_g g(G). Folding G gives X with Σ_g s_g g(X) = R / |G| and
        # merges the G terms that are images of each other, so X is scaled by |G|.
        lambda_symmetrizers = {}
        lambda_scales = {}
        for key, terms in eqs.items():
            n = len(terms[0].free_indices) // 2
            tag = key.split("_", 1)[1] if "_" in key else None
            k_alpha = tag[:n].count("a") if (tag and not ucc) else None
            group = block_symmetry_group(terms[0], ucc, k_alpha)
            lambda_scales[key] = lambda_diagonal_scale(terms, group, ucc)
            if len(group) > 1:
                eqs[key] = [t.scaled(len(group)) for t in fold_external_symmetry(terms, group)]
                lambda_symmetrizers[key] = group

    # Symmetrize once: the spin-adapted rank-3 residual is the aabaab block,
    # antisymmetric under a<->b and under i<->j. Emit one term per orbit (X) and
    # let the kernel form R = sum_g s_g g(X) in one o^3v^3 pass. 806 ccsdt
    # triples terms fold to 273 orbits, a 2.67x cut in modelled FLOPs
    # (docs/CCGEN_GENERATED_CC_COST.md #9). Before factorization, so no
    # operator is built for a folded-away term.
    symmetrizers = None
    if spin_adapt and "triples" in eqs and not lambda_:
        from .optimization.permutation import (
            AAB_TRIPLES_GROUP, fold_external_symmetry)
        eqs = dict(eqs)
        eqs["triples"] = fold_external_symmetry(eqs["triples"], AAB_TRIPLES_GROUP)
        symmetrizers = {"triples": AAB_TRIPLES_GROUP}
    # Not for densities: a 1-RDM block has no antisymmetry.
    if ucc and not lambda_ and not density:
        # Same fold on every UCC block whose free indices include two of one
        # (space, spin): same-spin doubles and all four triples blocks. CCSDT
        # 2484 -> 802 terms (docs/CCGEN_UCC_ORBIT_FOLD.md). Exact because
        # UCC amplitudes stay antisymmetric within each same-spin class: they
        # start at zero or from a .ccamp this solver wrote, and Jacobi/DIIS take
        # linear combinations.
        from .optimization.permutation import (
            fold_external_symmetry, spin_class_group)
        eqs = dict(eqs)
        symmetrizers = {}
        for target, terms in eqs.items():
            if not terms or not terms[0].free_indices:
                continue
            group = spin_class_group(terms[0])
            if len(group) > 1:
                eqs[target] = fold_external_symmetry(terms, group)
                symmetrizers[target] = group

    if lambda_:
        symmetrizers = lambda_symmetrizers

    if ucc and include_intermediates:
        # Same reasoning as the spin_adapt force-off above: CSE was built for the
        # raw occ-first spin-orbital layout and is not validated on spin-RESOLVED
        # terms either, and UCC multiplies the term count by the block count, so
        # the compile-time argument is strictly worse here.
        include_intermediates = False

    # V1.2.4: same force-off under dressing. CSE and dressing both materialize through the
    # `intermediates` channel, so running both would need a merge the emitter has no
    # ordering contract for. Kept off (not an error) to mirror the spin_adapt precedent
    # above -- a caller passing the default-ish `include_intermediates` should not have a
    # dressed build fail. V1.1f measured CSE specs clean on both the GCC and spin-adapted
    # paths (23/23), so the remaining reasons are compile time (~1544 build_W_*, ~28 min at
    # -O3) and the absence of a numeric gate, NOT a known index defect.
    if dress_operators and include_intermediates:
        include_intermediates = False

    tau_spec = None
    if factorize_tau:
        # Collapse validated t2 + t1t1 pairs into the tau pseudo-amplitude
        # before CSE. Algebra-preserving by construction (apply_tau only
        # collapses A1.4-validated pairs; A1.6 gates it offline).
        from .optimization.tau import factorize_tau_equations
        eqs, tau_spec = factorize_tau_equations(eqs)

    intermediates = None
    if include_intermediates:
        from .optimization.intermediates import (
            annotate_layout_hints,
            detect_intermediates,
            rewrite_equations,
        )
        detected = detect_intermediates(
            eqs,
            threshold=intermediate_threshold,
            memory_budget_bytes=intermediate_memory_budget_bytes,
            peak_memory_budget_bytes=intermediate_peak_memory_budget_bytes,
        )
        supported = [
            spec for spec in detected
            if spec.rank >= 0
        ]
        intermediates = annotate_layout_hints(supported) if supported else None
        if intermediates:
            eqs = rewrite_equations(eqs, list(intermediates))

    # tau is materialized through the same intermediate machinery; prepend it so
    # its builder is emitted and residual `tau` factors resolve to the local.
    if tau_spec is not None:
        intermediates = [tau_spec] + list(intermediates or [])

    # V1.2.1: the dressed operator specs ride the same `intermediates` channel as CSE
    # and tau, so the emitter's existing builder/local-resolution path handles them
    # unchanged. Dressing and CSE are mutually exclusive (V1.2.4), so there is nothing
    # to merge here -- but assert rather than assume, since a silent overwrite would
    # drop one set of builders and only show up as a link error.
    if dressing == "derived":
        # W3.2: factorize LAST, on whatever manifold the composition above
        # produced (GCC, spin-adapted, or UCC). The factorizer keys on
        # contraction structure and does not care how a factor is named, so it
        # takes the adapted terms directly -- which also means its specs need no
        # adapt_intermediate_spec pass, because they are derived FROM the adapted
        # layout rather than declared against the GCC one. That is the structural
        # difference from `recognized`, and the reason the two run at different
        # points rather than sharing one call site.
        from .optimization.factorize import factorize_equations
        # M4: merge_transposes is ON, not a knob. Transpose-equivalent operators
        # fold onto one shared array; the call sites read it through a permutation
        # rather than each building its own copy. Measured 1.42x (LiH) / 1.52x
        # (CH4) with energies bitwise identical and iteration counts unchanged,
        # and it shrinks the -O1-pinned registry TU 1.5x. No case was found where
        # the unmerged form wins, so it gets no flag. See
        # docs/CCGEN_GENERATED_CC_COST.md.
        eqs, dressed_intermediates = factorize_equations(
            eqs, spatial=spin_adapt, merge_transposes=True)
        if spin_adapt or ucc:
            from .optimization.factorize import merge_operand_reads
            eqs, dressed_intermediates = merge_operand_reads(
                eqs, dressed_intermediates, ucc=ucc)
        dressed_intermediates = dressed_intermediates or None

    if dressed_intermediates is not None:
        assert not intermediates, (
            "dressed operators and CSE/tau intermediates both populated; "
            "V1.2.4's mutual exclusion is not holding")
        intermediates = dressed_intermediates

    return emit_planck_translation_unit(
        method,
        eqs,
        intermediates=intermediates,
        # M3.0 for the route that runs: each derived builder is emitted as its
        # own contraction tree, not one flat n-ary nest. Flat, a t1.t3.v builder
        # ran at o^5v^4 and took 55 % of a C2H6 CCSDT run
        # (docs/CCGEN_GENERATED_CC_COST.md, #10).
        factor_builder_bodies=(dressing == "derived"),
        # UCC terms are already resolved AlgebraTerms, exactly like spin-adapted
        # ones, so the closed-shell relabel-only lowering must not run on them
        # either -- and it would crash on the block-tagged target names.
        force_arbitrary=force_arbitrary or ucc,
        spin_adapted=spin_adapt or ucc,
        # U5.0: prefix the emitted SYMBOLS so a UCC TU can coexist with the RCC
        # one for the same method (they collide otherwise).
        ucc=ucc,
        symmetrizers=symmetrizers,
        lambda_scales=lambda_scales if lambda_ else None,
        density=density,
    )


def print_equations_full(
    method: str,
    include_intermediates: bool = True,
    intermediate_threshold: int = 5,
    intermediate_memory_budget_bytes: int | None = None,
    intermediate_peak_memory_budget_bytes: int | None = None,
    include_legend: bool = True,
    include_stats: bool = True,
    annotate_layout: bool = False,
    **kwargs: Any,
) -> str:
    """Generate and format equations with full Phase 3 pretty printing.

    Includes: intermediate definitions, index/tensor legend,
    section headers, and summary statistics.
    """
    eqs = generate_cc_equations(method, **kwargs)

    intermediates = None
    if include_intermediates:
        from .optimization.intermediates import (
            detect_intermediates,
            annotate_layout_hints,
        )
        intms = detect_intermediates(
            eqs,
            threshold=intermediate_threshold,
            memory_budget_bytes=intermediate_memory_budget_bytes,
            peak_memory_budget_bytes=intermediate_peak_memory_budget_bytes,
        )
        if annotate_layout:
            intms = annotate_layout_hints(intms)
        intermediates = intms if intms else None

    return format_equations_with_intermediates(
        eqs,
        intermediates=intermediates,
        include_legend=include_legend,
        include_stats=include_stats,
    )
