"""R2/R2b: merging terms that read one operand the same way must not change
the residual.

`merge_common_operand_reads` rewrites sum_n c_n A(P) R_n as A(P) Y with
Y = sum_n c_n R_n. R2 runs it on t2, comparing reads up to the spatial
symmetry t2(a,b,i,j) = t2(b,a,j,i); R2b on v, seeing through intermediates
read once, which turns the ladder into tau = t2 + t1 t1
(docs/CCSD_T_SIZE_SCOPE.md). Emit the residual with and without both
passes and require the evaluated arrays to agree, on a fixture whose t2 has
that symmetry (and only that one).
"""
from __future__ import annotations

import re
import unittest

import numpy as np

from ccgen.tests.test_merged_call_sites import _residuals


def _emit(merge: bool, method: str) -> str:
    from ccgen.generate import print_cpp_planck
    from ccgen.optimization import factorize as F
    real = F.merge_common_operand_reads
    if not merge:
        F.merge_common_operand_reads = (
            lambda terms, target, **kw: (list(terms), []))
    try:
        return print_cpp_planck(method, dressing="derived", spin_adapt=True,
                                force_arbitrary=True)
    finally:
        F.merge_common_operand_reads = real


class MergedAmplitudeReadsTests(unittest.TestCase):
    def _check(self, method):
        merged_src, plain_src = _emit(True, method), _emit(False, method)
        n_merge = len(set(re.findall(r"build_(W_t2merge_\w+?)_%s\(" % method,
                                     merged_src)))
        self.assertGreater(n_merge, 0, "no merged t2 reads emitted")
        if method == "ccsd":
            # In ccsdt the t1 v(vvvv) intermediate is also read by the triples,
            # so it is not single-use and the ladder stays unmerged there.
            self.assertIn("build_W_vmerge_", merged_src,
                          "no merged v reads emitted")
        if method == "ccsdt":
            self.assertIn("build_W_t3merge_", merged_src,
                          "P1: no merged t3 reads emitted for ccsdt")
        self.assertNotIn("W_t2merge_", plain_src)
        self.assertNotIn("W_t3merge_", plain_src)
        self.assertNotIn("W_vmerge_", plain_src)
        merged = _residuals(merged_src, method)
        plain = _residuals(plain_src, method)
        self.assertEqual(sorted(merged), sorted(plain))
        for tag in merged:
            a, b = merged[tag], plain[tag]
            scale = max(float(np.abs(b).max()), 1.0)
            self.assertGreater(float(np.abs(b).max()), 1e-8, f"{tag} is zero")
            d = float(np.abs(a - b).max())
            self.assertLess(d, 1e-10 * scale,
                            f"{method} {tag} changed under the t2-read merge: "
                            f"rel={d / scale:.2e}")
        return n_merge

    def test_ccsd(self):
        self._check("ccsd")

    def test_ccsdt(self):
        self._check("ccsdt")

    def test_lambda_ccsd_merge_emitted_and_exact(self):
        from ccgen.generate import print_cpp_planck
        from ccgen.lagrangian import lambda_equations
        from ccgen.optimization.factorize import (
            factorize_equations,
            merge_operand_reads,
        )
        from ccgen.tests.residual_eval import (
            residual_einsum,
            ucc_closed_shell_tensors,
        )

        src = print_cpp_planck("ccsd", dressing="derived", spin_adapt=True,
                               force_arbitrary=True, lambda_=True)
        self.assertIn("build_W_l2merge_", src,
                      "P1: no merged l2 reads emitted for lambda-ccsd")

        # Numeric value gate on asymmetric no=3, nv=4 spatial tensors.
        no, nv = 3, 4
        tensors = dict(ucc_closed_shell_tensors(no, nv, seed=11)[1])
        rng = np.random.default_rng(111)
        tensors["l1"] = rng.standard_normal((no, nv))
        raw_l2 = rng.standard_normal((no, no, nv, nv))
        tensors["l2"] = 0.5 * (raw_l2 + raw_l2.transpose(1, 0, 3, 2))

        raw_eqs = lambda_equations("ccsd", engine="diagram",
                                   canonical_fock=True, spin="rcc")
        rew, sp0 = factorize_equations(raw_eqs, savings_fraction=1.0,
                                       merge_transposes=True, spatial=True)
        merged_eqs, merged_specs = merge_operand_reads(rew, sp0, ucc=False)

        env = dict(tensors)
        remaining = list(merged_specs)
        for _ in range(10):
            if not remaining:
                break
            nxt = []
            for spec in remaining:
                needed = {f.name for d in spec.definition_terms for f in d.factors}
                if needed <= set(env):
                    out = None
                    for dt in spec.definition_terms:
                        arr = residual_einsum(dt, no, nv, tensors=env)
                        ext = ([i for i in dt.free_indices if i.space == "vir"]
                               + [i for i in dt.free_indices if i.space == "occ"])
                        pos = {idx: k for k, idx in enumerate(ext)}
                        arr = np.transpose(arr, [pos[i] for i in spec.indices])
                        out = arr if out is None else out + arr
                    env[spec.name] = out
                else:
                    nxt.append(spec)
            remaining = nxt
        self.assertEqual(remaining, [], "unresolved lambda specs")

        def eval_m(terms, tdict):
            tot, ref_ext = None, None
            for t in terms:
                arr = residual_einsum(t, no, nv, tensors=tdict)
                ext = tuple([i.name for i in t.free_indices if i.space == "vir"]
                            + [i.name for i in t.free_indices if i.space == "occ"])
                if ref_ext is None:
                    ref_ext, tot = ext, arr.copy()
                else:
                    tot = tot + np.transpose(arr, [ext.index(x) for x in ref_ext])
            return tot

        for m in ("singles", "doubles"):
            ref = eval_m(raw_eqs[m], tensors)
            got = eval_m(merged_eqs[m], env)
            rel = float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-30))
            self.assertLess(rel, 1e-12, f"lambda-ccsd {m} drifted: rel={rel:.2e}")

    def test_ccsdt_unsound_s3_spelling_fails_value_gate(self):
        """Mutation check: spatial t3_aab has AAB pair-swap symmetry only,
        NOT full S3. Assuming S3 must fail on an asymmetric physical t3_aab."""
        from ccgen.generate import generate_cc_equations
        from ccgen.spin import spin_adapt_equations
        from ccgen.optimization import factorize as F
        from ccgen.tests.residual_eval import (
            residual_einsum,
            ucc_closed_shell_tensors,
        )

        no, nv = 3, 4
        tensors = dict(ucc_closed_shell_tensors(no, nv, seed=7)[1])
        rng = np.random.default_rng(107)
        raw3 = rng.standard_normal((nv, nv, nv, no, no, no))
        t3 = raw3 - raw3.transpose(1, 0, 2, 3, 4, 5)
        t3 = t3 - t3.transpose(0, 1, 2, 4, 3, 5)
        tensors["t3"] = t3

        raw_eqs = spin_adapt_equations(
            generate_cc_equations("ccsdt", engine="diagram", canonical_fock=True))
        rew, sp0 = F.factorize_equations(raw_eqs, savings_fraction=1.0,
                                         merge_transposes=True, spatial=True)
        real_aab = F._T3_AAB_SPELLINGS
        F._T3_AAB_SPELLINGS = (
            (0, 1, 2, 3, 4, 5), (0, 2, 1, 3, 5, 4),
            (1, 0, 2, 4, 3, 5), (1, 2, 0, 4, 5, 3),
            (2, 0, 1, 5, 3, 4), (2, 1, 0, 5, 4, 3),
        )
        try:
            bad_eqs, bad_specs = F.merge_operand_reads(rew, sp0, ucc=False)
        finally:
            F._T3_AAB_SPELLINGS = real_aab

        env = dict(tensors)
        remaining = list(bad_specs)
        for _ in range(10):
            if not remaining:
                break
            nxt = []
            for spec in remaining:
                needed = {f.name for d in spec.definition_terms for f in d.factors}
                if needed <= set(env):
                    out = None
                    for dt in spec.definition_terms:
                        arr = residual_einsum(dt, no, nv, tensors=env)
                        ext = ([i for i in dt.free_indices if i.space == "vir"]
                               + [i for i in dt.free_indices if i.space == "occ"])
                        pos = {idx: k for k, idx in enumerate(ext)}
                        arr = np.transpose(arr, [pos[i] for i in spec.indices])
                        out = arr if out is None else out + arr
                    env[spec.name] = out
                else:
                    nxt.append(spec)
            remaining = nxt

        def eval_m(terms, tdict):
            tot, ref_ext = None, None
            for t in terms:
                arr = residual_einsum(t, no, nv, tensors=tdict)
                ext = tuple([i.name for i in t.free_indices if i.space == "vir"]
                            + [i.name for i in t.free_indices if i.space == "occ"])
                if ref_ext is None:
                    ref_ext, tot = ext, arr.copy()
                else:
                    tot = tot + np.transpose(arr, [ext.index(x) for x in ref_ext])
            return tot

        ref = eval_m(raw_eqs["triples"], tensors)
        got = eval_m(bad_eqs["triples"], env)
        rel = float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-30))
        self.assertGreater(rel, 0.05, "unsound S3 t3 spelling should fail")

    def test_shared_subbuilders_called_once_in_residual_ops(self):
        """Shared sub-builders: inside build_<struct> and all build_W_* bodies,
        every sub-builder must be called at most once (zero redundant rebuilds)."""
        from ccgen.generate import print_cpp_planck

        for label, kw in (
            ("rccsd", dict(method="ccsd", dressing="derived", spin_adapt=True, force_arbitrary=True)),
            ("rccsdt", dict(method="ccsdt", dressing="derived", spin_adapt=True, force_arbitrary=True)),
            ("lambda-ccsd", dict(method="ccsd", dressing="derived", spin_adapt=True, force_arbitrary=True, lambda_=True)),
            ("uccsd", dict(method="ccsd", dressing="derived", ucc=True, force_arbitrary=True)),
        ):
            src = print_cpp_planck(**kw)
            # No build_W_* body may invoke another build_W_* inline when shared_ops is active.
            for m in re.finditer(
                    r"^(?:Tensor\dD|TensorND) (build_W_[A-Za-z0-9_]+)\(.*?\n\}",
                    src, re.S | re.M):
                body = m.group(0)
                inline_calls = re.findall(r"build_W_[A-Za-z0-9_]+\(", body)[1:]
                self.assertEqual(
                    inline_calls, [],
                    f"{label}: {m.group(1)} still calls sub-builders inline: {inline_calls}")
            # Inside build_*_residual_ops, every build_W_* appears at most once.
            ops_m = re.search(
                r"^static \S+_residual_ops build_\S+_residual_ops\(.*?\n\}",
                src, re.S | re.M)
            self.assertIsNotNone(ops_m, f"{label}: missing build_*_residual_ops")
            ops_calls = re.findall(r"(build_W_[A-Za-z0-9_]+)\(", ops_m.group(0))
            dupes = {c for c in ops_calls if ops_calls.count(c) > 1}
            self.assertEqual(dupes, set(), f"{label}: duplicate calls in residual_ops: {dupes}")


if __name__ == "__main__":
    unittest.main()
