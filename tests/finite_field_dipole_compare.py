#!/usr/bin/env python3
"""Finite-field gates: -dE/dF equals the analytic dipole, and dmu/dF the
analytic polarizability (--polarizability).

Runs the input at zero field (reading the analytic dipole from the results
JSON) and at +/-h along each axis (`electric_field` in %begin_geom), and
compares mu_k = -(E(+h e_k) - E(-h e_k)) / 2h with the analytic value.
Checks the sign and origin of the field term in H_core and the nuclear
energy (docs/IR_RAMAN_SPECTRA.md step 1). The binary (hartree-fock / planck-dft)
is chosen from the presence of %begin_dft.

The central difference leaves beta*h^2/6 (~1e-8 at h = 1e-4) and SCF noise
~tol_energy/h, so the default tolerance is 2e-6 a.u.

--polarizability (docs/IR_RAMAN_SPECTRA.md step 2) instead compares the analytic
static polarizability (`polarizability .true.`, results JSON
`polarizability_au`) with alpha_kl = (mu_k(+h e_l) - mu_k(-h e_l)) / 2h from
the analytic dipoles: a first difference, leaving gamma*h^2/6 and the
dipole's SCF noise over 2h. Use --step 1e-3 --atol 1e-4 there.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run(binary: Path, text: str, workdir: Path, tag: str) -> dict:
    inp = workdir / f"{tag}.hfinp"
    out = workdir / f"{tag}.json"
    inp.write_text(text, encoding="utf-8")
    proc = subprocess.run([str(binary), str(inp), "--json", str(out)],
                          capture_output=True, text=True, cwd=workdir)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        raise SystemExit(f"{binary.name} failed on {tag} (exit {proc.returncode})")
    return json.loads(out.read_text(encoding="utf-8"))


def with_field(template: str, field: tuple[float, float, float]) -> str:
    line = "    electric_field {:.12e} {:.12e} {:.12e}\n".format(*field)
    new, n = re.subn(r"(%begin_geom[^\n]*\n)", lambda m: m.group(1) + line, template, count=1)
    if n != 1:
        raise SystemExit("input has no %begin_geom section")
    return new


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--build-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "build")
    parser.add_argument("--step", type=float, default=1.0e-4, help="field step h (a.u.)")
    parser.add_argument("--atol", type=float, default=2.0e-6, help="tolerance on each component (a.u.)")
    parser.add_argument("--polarizability", action="store_true",
                        help="gate the analytic polarizability against dipole differences")
    args = parser.parse_args()

    template = args.input.read_text(encoding="utf-8")
    if re.search(r"^\s*electric_field\b", template, re.MULTILINE):
        raise SystemExit("input already sets electric_field")
    # A field turns symmetry off and stays in the input frame; the zero-field
    # run must too, or its dipole is reported in the rotated standard frame.
    template = re.sub(r"^\s*use_symm\s+\S+\s*\n", "", template, flags=re.MULTILINE)
    template = re.sub(r"(%begin_geom[^\n]*\n)", r"\1    use_symm .false.\n", template, count=1)
    binary = args.build_dir / ("planck-dft" if re.search(r"%begin_dft\b", template) else "hartree-fock")
    if not binary.exists():
        raise SystemExit(f"binary not found: {binary}")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        worst = 0.0
        if args.polarizability:
            ref_text = re.sub(r"(%begin_control[^\n]*\n)", r"\1    polarizability .true.\n", template, count=1)
            ref = run(binary, with_field(ref_text, (0.0, 0.0, 0.0)), work, "f0")
            if "polarizability_au" not in ref:
                raise SystemExit("no polarizability_au in the results JSON")
            alpha = ref["polarizability_au"]
            for l in range(3):
                plus = [0.0, 0.0, 0.0]
                plus[l] = args.step
                minus = [0.0, 0.0, 0.0]
                minus[l] = -args.step
                mu_p = run(binary, with_field(template, tuple(plus)), work, f"p{l}")["dipole_au"]
                mu_m = run(binary, with_field(template, tuple(minus)), work, f"m{l}")["dipole_au"]
                for k in range(3):
                    fd = (mu_p[k] - mu_m[k]) / (2.0 * args.step)
                    diff = abs(fd - alpha[k][l])
                    worst = max(worst, diff)
                    print(f"alpha_{'xyz'[k]}{'xyz'[l]}: analytic {alpha[k][l]: .8f}  finite-field {fd: .8f}  |diff| {diff:.2e}")
        else:
            # Zero field through the same code path (symmetry off) as the displaced runs.
            ref = run(binary, with_field(template, (0.0, 0.0, 0.0)), work, "f0")
            if "dipole_au" not in ref:
                raise SystemExit("no dipole_au in the results JSON")
            mu = ref["dipole_au"]
            for k in range(3):
                plus = [0.0, 0.0, 0.0]
                plus[k] = args.step
                minus = [0.0, 0.0, 0.0]
                minus[k] = -args.step
                e_p = run(binary, with_field(template, tuple(plus)), work, f"p{k}")["total_energy"]
                e_m = run(binary, with_field(template, tuple(minus)), work, f"m{k}")["total_energy"]
                fd = -(e_p - e_m) / (2.0 * args.step)
                diff = abs(fd - mu[k])
                worst = max(worst, diff)
                print(f"mu_{'xyz'[k]}: analytic {mu[k]: .10f}  finite-field {fd: .10f}  |diff| {diff:.2e}")

    print(f"max |diff| {worst:.2e} (tol {args.atol:.1e})")
    if worst > args.atol:
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
