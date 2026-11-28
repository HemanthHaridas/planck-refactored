"""Density step 3d: the emitted density kernels compute ∂L/∂f (docs/CC_LAMBDA_SCOPE.md).

The Python densities are gated against PySCF (test_lambda_density.py). This
gate checks what the emitter RENDERED from them: each emitted block
(`f_oo`, `f_ov`, `f_vo`, `f_vv`), evaluated term by term with numpy, against
the Python ∂L/∂f of the general-Fock Lagrangian on the same tensors.

The reference keeps every term, including those with an f_ov factor; the
fixture has f_ov = 0, as Planck's canonical reference does, so this also
checks that dropping those terms at generation time is exact. f has
off-diagonal oo and vv elements, which the kernels read.
"""
from __future__ import annotations

import string
import unittest

import numpy as np

from ccgen.tests.emitted_cpp_eval import build_emitted_operators, eval_chunks, parse_blocks
from ccgen.tests.test_emitted_builder_matches_spec import _spatial_tensors
from ccgen.tests.test_lambda_emit import NO, NV, _blocks, _amplitudes
from ccgen.tests.test_merged_call_sites import _part_blocks


def _eval_slots(term, tensors):
    """One term to an array in its free indices' own (slot) order."""
    n = NO + NV
    sl = {"occ": slice(0, NO), "vir": slice(NO, n)}
    letters = dict(zip(list(term.free_indices) + list(term.summed_indices), string.ascii_letters))
    subs, ops = [], []
    for f in term.factors:
        subs.append("".join(letters[i] for i in f.indices))
        a = tensors[f.name]
        ops.append(a[tuple(sl[i.space] for i in f.indices)] if f.name in ("v", "f") else a)
    out = "".join(letters[i] for i in term.free_indices)
    return float(term.coeff) * np.einsum(",".join(subs) + "->" + out, *ops, optimize=True)


def _case(method):
    from ccgen.generate import generate_cc_equations
    from ccgen.lagrangian import density_terms, lagrangian_terms
    from ccgen.spin import spin_adapt_equations

    base = _spatial_tensors(NO, NV)
    rng = np.random.default_rng(20261128)
    n = NO + NV
    f = base["f"].copy()
    for blk in (slice(0, NO), slice(NO, n)):
        x = rng.standard_normal((f[blk, blk].shape)) * 0.05
        f[blk, blk] += x + x.T
    py, cpp = _amplitudes(_blocks(method, False), lambda c: NO if c in "ijklmno" else NV,
                          np.random.default_rng(20261126))
    o, w = slice(0, NO), slice(NO, n)
    env = dict(base["_blocks"])
    env.update({"f_oo": f[o, o], "f_vv": f[w, w], "f_ov": f[o, w] * 0.0}, **cpp)
    tensors = {"v": base["v"], "f": f, **py}

    eqs = spin_adapt_equations(generate_cc_equations(method, engine="diagram", canonical_fock=False))
    dens = density_terms(lagrangian_terms(eqs, "rcc"), "rcc")["f"]
    want = {f"f_{b}": sum(_eval_slots(t, tensors) for t in terms) for b, terms in dens.items()}
    return env, want


def _emitted(src, method, env, blocks):
    sizes = {"no": NO, "nv": NV}
    ops = build_emitted_operators(src, "density_" + method, sizes, 0, env.get)

    def resolve(name):
        return env.get(name, ops.get(name))

    out = {}
    for key in blocks:
        shape = tuple(NO if c == "o" else NV for c in key.split("_")[1])
        kernel = f"compute_density_{method}_{key}_residual"
        import re
        parts = sorted(set(re.findall(re.escape(kernel) + r"_part\d+", src)))
        if parts:
            out[key] = sum(eval_chunks(_part_blocks(src, p), shape, resolve) for p in parts)
        else:
            out[key] = eval_chunks(parse_blocks(src, kernel), shape, resolve)
    return out


def _emit(method):
    from ccgen.generate import print_cpp_planck
    return print_cpp_planck(method, dressing="derived", spin_adapt=True, force_arbitrary=True,
                            density=True, engine="diagram")


class DensityEmitTests(unittest.TestCase):
    def _check(self, method, mutate=None):
        env, want = _case(method)
        src = _emit(method)
        if mutate:
            src = mutate(src)
        self.assertEqual(sorted(want), ["f_oo", "f_ov", "f_vo", "f_vv"])
        got = _emitted(src, method, env, want)
        worst = 0.0
        for key in want:
            scale = float(np.abs(want[key]).max())
            self.assertGreater(scale, 1e-3, f"{key}: reference is ~0, gate is vacuous")
            worst = max(worst, float(np.abs(got[key] - want[key]).max()) / scale)
        return worst, src

    def test_rcc_ccsd(self):
        worst, src = self._check("ccsd")
        self.assertLess(worst, 1e-12)
        self.assertIn("make_generated_density_ccsd_kernels", src)
        self.assertNotIn("_lambda_ccsd(", src)    # links beside the Λ TU

    def test_rcc_ccsdt(self):
        self.assertLess(self._check("ccsdt")[0], 1e-12)

    def test_gate_fails_on_a_flipped_term(self):
        """Flipping the sign of the first accumulation in the ov block must fail."""
        def flip(src):
            i = src.index("compute_density_ccsd_f_ov_residual(\n")
            j = src.index("result(", src.index("// Term 1", i))
            return src[:j] + "result(" + src[j + len("result("):].replace(") += ", ") -= ", 1)
        self.assertGreater(self._check("ccsd", mutate=flip)[0], 1e-3)


if __name__ == "__main__":
    unittest.main()
