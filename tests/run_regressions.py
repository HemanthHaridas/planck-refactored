#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


METRIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "rhf_total_energy": re.compile(r"^\s*Total Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    # The reaction path (docs/IRC_SCOPE.md step 2): the TS energy it starts from
    # and each direction's minimized endpoint, from the IRC report.
    "irc_ts_energy": re.compile(r"GS2 from the TS, E = ([-+0-9Ee\.]+) Eh"),
    "irc_forward_minimum_energy": re.compile(r"IRC Minimum :\s+forward\s+E = ([-+0-9Ee\.]+)"),
    "irc_backward_minimum_energy": re.compile(r"IRC Minimum :\s+backward\s+E = ([-+0-9Ee\.]+)"),
    "mp2_corr_energy": re.compile(r"^\s*Correlation Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "mp2_total_energy": re.compile(r"^\s*Total MP2 Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "rccsd_total_energy": re.compile(r"^\s*Total RCCSD Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "rccsd_t_total_energy": re.compile(r"^\s*Total RCCSD\(T\) Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    # |batched - full-tensor| E(T), printed at verbosity verbose (ccsd_t.cpp).
    "ccsd_t_oracle_diff": re.compile(r"\|batched - full-tensor\| E\(T\) = ([-+0-9Ee\.]+)"),
    "uccsd_total_energy": re.compile(r"^\s*Total UCCSD Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "uccsd_t_total_energy": re.compile(r"^\s*Total UCCSD\(T\) Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "rccsdt_total_energy": re.compile(
        r"^\s*(?:Total RCCSDT Energy|\[INF\]\s+CCSDT Energy)\s+([-+0-9Ee\.]+)",
        re.MULTILINE,
    ),
    "uccsdt_total_energy": re.compile(
        r"^\s*(?:Total UCCSDT Energy|\[INF\]\s+UCCSDT Energy)\s+([-+0-9Ee\.]+)",
        re.MULTILINE,
    ),
    "rccsdtq_total_energy": re.compile(
        r"^\s*Total RCCSDTQ Energy\s+([-+0-9Ee\.]+)",
        re.MULTILINE,
    ),
    # The generated UCC path (correlation ucc2/ucc3/...) reports through the
    # generic label: PostHF::UCCGEN is not in hf_driver.cpp's method_label chain,
    # so it falls through to "Correlated". Kept generic on purpose -- naming it
    # UCC-specifically is a driver change, not a runner one.
    "correlated_total_energy": re.compile(
        r"^\s*Total Correlated Energy\s+([-+0-9Ee\.]+)",
        re.MULTILINE,
    ),
    "casscf_corr_energy": re.compile(r"^\s*CASSCF Correlation Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "casscf_total_energy": re.compile(r"^\s*CASSCF Total Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "fci_total_energy": re.compile(r"^\s*Total FCI Energy\s+([-+0-9Ee\.]+)", re.MULTILINE),
    # FCIQMC reports a MEAN and its blocked error bar. Both are extracted so a
    # case can assert the energy within its own uncertainty (metric_within_sigma)
    # rather than against a hand-picked tolerance -- a stochastic result compared
    # with metric_close would be asserting noise.
    "fciqmc_shift_energy": re.compile(
        r"Shift energy\s+([-+0-9Ee\.]+)\s+\+/-", re.MULTILINE),
    "fciqmc_shift_error": re.compile(
        r"Shift energy\s+[-+0-9Ee\.]+\s+\+/-\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "fciqmc_projected_energy": re.compile(
        r"Projected energy\s+([-+0-9Ee\.]+)\s+\+/-", re.MULTILINE),
    "fciqmc_projected_error": re.compile(
        r"Projected energy\s+[-+0-9Ee\.]+\s+\+/-\s+([-+0-9Ee\.]+)", re.MULTILINE),
    "fciqmc_nuclear_energy": re.compile(r"phase=hamiltonian id=\w+ nuclear_e=([-+0-9Ee\.]+)"),
    "fciqmc_mo_orthogonality_error": re.compile(r"mo_orthogonality_max_error=([-+0-9Ee\.]+)"),
    "dft_total_energy": re.compile(r"^\s*(?:\[INF\]\s+)?DFT Energy\s*:\s*([-+0-9Ee\.]+)\s+Eh", re.MULTILINE),
    "dispersion_energy": re.compile(r"Dispersion Energy\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    # TDDFT table rows have eight numeric columns after the integer root
    # label. Use horizontal whitespace exclusively: `\s` crosses line
    # boundaries and previously let an SCF iteration be mistaken for a root.
    "lr_root1_energy_ev": re.compile(r"^[ \t]*1[ \t]+[-+0-9Ee\.]+[ \t]+([-+0-9Ee\.]+)(?:[ \t]+[-+0-9Ee\.]+){6}[ \t]*$", re.MULTILINE),
    "lr_root2_energy_ev": re.compile(r"^[ \t]*2[ \t]+[-+0-9Ee\.]+[ \t]+([-+0-9Ee\.]+)(?:[ \t]+[-+0-9Ee\.]+){6}[ \t]*$", re.MULTILINE),
    "lr_root3_energy_ev": re.compile(r"^[ \t]*3[ \t]+[-+0-9Ee\.]+[ \t]+([-+0-9Ee\.]+)(?:[ \t]+[-+0-9Ee\.]+){6}[ \t]*$", re.MULTILINE),
    "lr_root4_energy_ev": re.compile(r"^[ \t]*4[ \t]+[-+0-9Ee\.]+[ \t]+([-+0-9Ee\.]+)(?:[ \t]+[-+0-9Ee\.]+){6}[ \t]*$", re.MULTILINE),
    "casscf_converged_via_plateau": re.compile(r"casscf_converged_via_plateau=(true|false)"),
    "casscf_sa_gnorm": re.compile(r"sa_g=([-+0-9Ee\.]+)"),
    "casscf_root_screen_gnorm": re.compile(r"root_screen_g=([-+0-9Ee\.]+)"),
    "casscf_max_root_gnorm": re.compile(r"max_root_g=([-+0-9Ee\.]+)"),
    # Counterpoise report (src/bsse/counterpoise.cpp log_report).
    "cp_dimer_energy": re.compile(r"E\(AB\)\s+dimer basis\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_monomer_a_energy": re.compile(r"E\(A\)\s+monomer basis\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_monomer_b_energy": re.compile(r"E\(B\)\s+monomer basis\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_ghosted_a_energy": re.compile(r"E\(A\)\*\s+dimer basis \(CP\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_ghosted_b_energy": re.compile(r"E\(B\)\*\s+dimer basis \(CP\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_bsse": re.compile(r"BSSE\s+:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_interaction_energy": re.compile(r"Interaction \(CP-corrected\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    # Its SCF and correlation parts, printed for correlated methods (step 3).
    "cp_bsse_scf": re.compile(r"BSSE \(SCF\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_bsse_correlation": re.compile(r"BSSE \(correlation\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_interaction_scf": re.compile(r"Interaction, CP \(SCF\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "cp_interaction_correlation": re.compile(r"Interaction, CP \(corr\.\)\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    "gradient_max": re.compile(r"Gradient max\|g\|\s*:\s*([-+0-9Ee\.]+)\s+Ha/Bohr"),
    "gradient_rms": re.compile(r"Gradient rms\|g\|\s*:\s*([-+0-9Ee\.]+)\s+Ha/Bohr"),
    # Post-geomopt converged force from the "Final max|g|" summary line. Distinct
    # from gradient_max (which catches the per-step "Gradient max|g|" prints; for
    # a geomopt run, last-match is still the step-0 value because subsequent
    # steps print only "Opt Step N : ... max|g| = ..." without the full prefix).
    "geomopt_final_gradient_max": re.compile(r"Final max\|g\|\s*:\s*([-+0-9Ee\.]+)\s+Ha/Bohr"),
    # Converged geomopt energy from the "Final Energy" summary line. For a
    # correlated geomopt (correlation rmp2/ump2) this is the CORRELATED optimized
    # energy — the quantity a PySCF MP2-geomopt reference pins. The post-opt
    # "Final Symmetry SCF" prints only the SCF energy, so rhf_total_energy /
    # uhf_total_energy cannot gate a correlated optimization.
    "geomopt_final_energy": re.compile(r"Final Energy\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    # The transition-state saddle check (docs/IRC_SCOPE.md step 1); the
    # frequency table's imaginary rows carry an "i" that vib_freq_N skips.
    "ts_imaginary_frequency": re.compile(r"First-order saddle point, imaginary frequency\s+([0-9Ee\.]+)i"),
    # Vibrational frequencies from the freq table. The freq output is emitted
    # through the logger so each row carries an "[INF]" prefix; the MO energy
    # table (also indexed N) does NOT carry that prefix, so requiring it here
    # disambiguates the two. The freq table has two formats: 2-col
    # "  N         freq" (no symmetry) and 3-col "  N  Irrep  freq" (with
    # symmetry, e.g. inside a geomopt+freq run); the optional irrep group
    # tolerates both, including "?" for unassigned mixed/degenerate modes.
    # Horizontal whitespace keeps incomplete rows from consuming the next line.
    **{
        f"vib_freq_{n}": re.compile(
            rf"^\[INF\][ \t]+{n}[ \t]+(?:(?:[A-Za-z][A-Za-z0-9_'\"]*|\?)[ \t]+)?([-+0-9Ee\.]+)[ \t]*$",
            re.MULTILINE,
        )
        for n in range(1, 13)
    },
    # IR/Raman table (Freq::log_vibrational_spectrum): "Spectrum Mode N :"
    # rows of frequency, IR (km/mol) and, with raman, the activity (Å⁴/amu)
    # and the depolarization ratio.
    **{
        f"ir_intensity_{n}": re.compile(
            rf"Spectrum Mode\s+{n}\s*:\s+\S+\s+([-+0-9Ee\.]+)", re.MULTILINE)
        for n in range(1, 13)
    },
    **{
        f"raman_activity_{n}": re.compile(
            rf"Spectrum Mode\s+{n}\s*:\s+\S+\s+[-+0-9Ee\.]+\s+([-+0-9Ee\.]+)", re.MULTILINE)
        for n in range(1, 13)
    },
    **{
        f"depolarization_{n}": re.compile(
            rf"Spectrum Mode\s+{n}\s*:\s+\S+\s+[-+0-9Ee\.]+\s+[-+0-9Ee\.]+\s+([-+0-9Ee\.]+)", re.MULTILINE)
        for n in range(1, 13)
    },
    **{
        f"raman_cross_section_{n}": re.compile(
            rf"Spectrum Mode\s+{n}\s*:\s+\S+(?:\s+[-+0-9Ee\.]+){{3}}\s+([-+0-9Ee\.]+)", re.MULTILINE)
        for n in range(1, 13)
    },
    # Analytic Hessian property checks (src/freq/analytic_hessian.cpp):
    # dipole derivatives from the nuclear vs the field responses, and the
    # a/b asymmetry of the 2n+1 polarizability derivatives.
    "dipole_derivative_interchange": re.compile(r"nuclear vs field response: max diff ([-+0-9Ee\.]+)"),
    "alpha_derivative_asymmetry": re.compile(r"max \|d alpha_ab - d alpha_ba\| ([-+0-9Ee\.]+)"),
    # Orbital-gradient norm at a DFT SOSCF step ("DFT SOSCF : step at iter N:
    # |g|=..." for RKS, "DFT UKS SOSCF : ..." for UKS). MULTILINE + last-match
    # => the FINAL SOSCF-window step, so a metric_le on this asserts the window
    # converged the orbital gradient superlinearly (much larger and linear if
    # the RKS kernel weight regresses to 1x, or the c_sr/K term is missing --
    # SOSCF_DFT.md invariants 2 and 3).
    "dft_soscf_last_gradient": re.compile(
        r"DFT (?:UKS )?SOSCF\s*:\s*step at iter \d+:\s*\|g\|=([-+0-9Ee\.]+)", re.MULTILINE),
    # HF SOSCF window (scf.cpp): the last step's orbital gradient.
    "soscf_last_gradient": re.compile(
        r"^\[INF\] SOSCF :\s*step at iter \d+:\s*\|g\|=([-+0-9Ee\.]+)", re.MULTILINE),
    "zero_point_energy_eh": re.compile(r"Zero-point energy\s*:\s*([-+0-9Ee\.]+)\s+Eh"),
    # Static polarizability report (src/populations/polarizability.cpp).
    "polarizability_isotropic": re.compile(r"Isotropic :\s+([-+0-9Ee\.]+) a\.u\."),
    "polarizability_anisotropy": re.compile(r"Anisotropy :\s+([-+0-9Ee\.]+) a\.u\."),
    "point_group": re.compile(r"(?:Point Group\s*:\s*|Detected point group\s+)([A-Za-z0-9_+\-]+)"),
    "stability_real_internal": re.compile(
        r"RHF -> RHF \(real, internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_complex_internal": re.compile(
        r"RHF -> complex RHF \(internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_triplet_external": re.compile(
        r"RHF -> UHF \(triplet, external\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_uhf_internal": re.compile(
        r"UHF -> UHF \(spin-conserving, internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_uks_internal": re.compile(
        r"UKS -> UKS \(spin-conserving, internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_rohf_internal": re.compile(
        r"ROHF -> ROHF \(internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_rks_internal": re.compile(
        r"RKS -> RKS \(real, internal\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
    "stability_rks_triplet": re.compile(
        r"RKS -> UKS \(triplet, external\)\s+λ_min\s*=\s*([-+0-9Ee\.]+)"
    ),
}

COUNT_PATTERNS: dict[str, re.Pattern[str]] = {
    "gradient_atom_lines": re.compile(r"Atom\s+\d+\s*:\s+[-+0-9Ee\.]+\s+[-+0-9Ee\.]+\s+[-+0-9Ee\.]+"),
}

ITER_PATTERNS: dict[str, re.Pattern[str]] = {
    # RHF "SCF Converged after N iterations"; UHF/ROHF "UHF Converged : E = ... after N iterations".
    "scf_converged_iterations": re.compile(r"(?:SCF|UHF|ROHF) Converged\b.*?after\s+(\d+)\s+iterations"),
    "lambda_iterations": re.compile(r"Λ converged in (\d+) iterations"),
}

HOMO_PATTERN = re.compile(
    r"^\s*\d+\s+(?:[A-Za-z0-9_+\-]+\s+)?([-+0-9Ee\.]+)\s+<-- HOMO\b",
    re.MULTILINE,
)

LUMO_PATTERN = re.compile(
    r"^\s*\d+\s+(?:[A-Za-z0-9_+\-]+\s+)?([-+0-9Ee\.]+)\s+<-- LUMO\b",
    re.MULTILINE,
)


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    duration_s: float
    details: list[str]
    metrics: dict[str, Any]
    output: str = ""  # the full output, written by --failure-log-dir when the case fails
    payload: Any = None  # the results JSON, for cases compared with this one


_MISSING = object()


def _json_field(payload: Any, path: str) -> Any:
    """A results-JSON field by dotted path ("fciqmc_shift.energy",
    "excited_states.0.excitation_energy"); _MISSING when absent."""
    node = payload
    for key in path.split("."):
        if isinstance(node, list) and key.isdigit() and int(key) < len(node):
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return _MISSING
    return node


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"non-JSON number {name}")


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_pyscf_references(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload.get("cases", {})


def extract_metrics(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key, pattern in METRIC_PATTERNS.items():
        matches = pattern.findall(output)
        if not matches:
            continue
        value = matches[-1]
        if key in ("point_group", "casscf_converged_via_plateau"):
            metrics[key] = value.strip()
        else:
            # A number column can print "-nan" (glibc), whose "-" the
            # unanchored patterns capture: fail that case by name rather than
            # abort the whole suite.
            try:
                metrics[key] = float(value)
            except ValueError:
                metrics.setdefault("unparsed_metrics", []).append(f"{key}={value!r}")

    # `cc_lambda`: one line per λ block (docs/CC_LAMBDA.md, 3c), e.g.
    # "Lambda rms l2_abab = 5.80e-03" -> metric lambda_rms_l2_abab.
    for name, value in re.findall(r"Lambda rms (l\w+) = ([-+0-9Ee\.]+)", output):
        metrics[f"lambda_rms_{name}"] = float(value)
    # `cc_density` (3d): "CC density rms D_ov = 1.2e-02" -> cc_density_rms_D_ov,
    # "CC natural occupation 3 = 1.98" -> cc_natural_occupation_3. UCC adds a
    # spin suffix: D_ov_a, trace_b, 3_a.
    for name, value in re.findall(r"CC density (rms D_\w+|trace\w*) = ([-+0-9Ee\.]+)", output):
        metrics["cc_density_" + name.replace(" ", "_")] = float(value)
    for k, value in re.findall(r"CC natural occupation (\d+(?:_[ab])?|sum) = ([-+0-9Ee\.]+)", output):
        metrics[f"cc_natural_occupation_{k}"] = float(value)
    for k, value in re.findall(r"CC total natural occupation (\d+) = ([-+0-9Ee\.]+)", output):
        metrics[f"cc_total_natural_occupation_{k}"] = float(value)
    # 3e: "CC dipole (a.u.) x = .. y = .. z = .." and "CC dipole norm = ..".
    m = re.findall(r"CC dipole \(a\.u\.\) x = (\S+)\s+y = (\S+)\s+z = (\S+)", output)
    if m:
        for axis, value in zip("xyz", m[-1]):
            metrics[f"cc_dipole_{axis}"] = float(value)
    for value in re.findall(r"CC dipole norm = ([-+0-9Ee\.]+)", output):
        metrics["cc_dipole_norm"] = float(value)

    for key, pattern in COUNT_PATTERNS.items():
        metrics[key] = len(pattern.findall(output))

    for key, pattern in ITER_PATTERNS.items():
        matches = pattern.findall(output)
        if matches:
            metrics[key] = int(matches[-1])

    homo_matches = HOMO_PATTERN.findall(output)
    lumo_matches = LUMO_PATTERN.findall(output)
    if homo_matches:
        metrics["homo_energy"] = float(homo_matches[-1])
    if lumo_matches:
        metrics["lumo_energy"] = float(lumo_matches[-1])
    if homo_matches and lumo_matches:
        metrics["homo_lumo_gap"] = float(lumo_matches[-1]) - float(homo_matches[-1])

    return metrics


def decode_stream(value: Any) -> str:
    """Return value as str; tolerates None and bytes (from TimeoutExpired)."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def approx_equal(a: float, b: float, atol: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol


def resolve_executable(case: dict[str, Any], repo_root: Path, build_dir: str, default_executable: Path) -> Path:
    executable_value = case.get("executable")
    if executable_value is None:
        return default_executable

    executable_path = Path(str(executable_value))
    if executable_path.is_absolute():
        return executable_path

    if executable_path.parent == Path("."):
        return repo_root / build_dir / executable_path.name

    return repo_root / executable_path


def build_command(
    executable: Path,
    input_path: Path,
    build_dir: Path | None = None,
    args: list[str] | None = None,
) -> list[str]:
    """A binary gets the input only. A .py driver (the engine comparators) also
    gets --build-dir, so it runs the binaries under test rather than its own
    default (./build), plus the case's optional `args` list."""
    if executable.suffix == ".py":
        command = [sys.executable, str(executable), str(input_path)]
        if build_dir is not None:
            command += ["--build-dir", str(build_dir)]
        return command + list(args or [])
    return [str(executable), str(input_path)]


def resolve_metric_expectation(
    case_id: str,
    metric: str,
    check: dict[str, Any],
    pyscf_references: dict[str, Any],
) -> tuple[float, float]:
    override = pyscf_references.get(case_id, {}).get(metric)
    if override is None:
        return float(check["expected"]), float(check.get("atol", 1e-9))
    return float(override["expected"]), float(override.get("atol", check.get("atol", 1e-9)))


def within_sigma_failure(
    value: float | None,
    sigma: float | None,
    expected: float,
    n_sigma: float,
    metric: str,
    sigma_metric: str,
) -> str | None:
    """Return a failure detail string, or None if the value is within n_sigma.

    Split out from the check dispatch so it can be exercised directly: this is
    the only assertion in the runner with arithmetic worth testing, and a
    statistical gate that silently always passes is worse than no gate.
    """
    if value is None:
        return f"missing metric: {metric}"
    if sigma is None:
        return f"missing uncertainty metric: {sigma_metric}"
    if not math.isfinite(float(sigma)) or float(sigma) < 0.0:
        return f"{sigma_metric} is not a usable uncertainty: {sigma}"
    if not math.isfinite(float(value)):
        return f"{metric} is not finite: {value}"
    deviation = abs(float(value) - expected)
    allowed = n_sigma * float(sigma)
    if deviation <= allowed:
        return None
    return (
        f"{metric} outside {n_sigma:g} sigma: got {float(value):.10f}, "
        f"expected {expected:.10f}, deviation {deviation:.3e} "
        f"> {allowed:.3e} ({sigma_metric}={float(sigma):.3e})"
    )


def checkpoint_path_for(input_path: Path, executable: Path) -> Path:
    # Mirror the drivers' rule: parent_dir / stem + ".hfchk" (src/driver.cpp),
    # or ".dftchk" for planck-dft (src/dft/main.cpp).
    return input_path.with_suffix(".dftchk" if executable.name == "planck-dft" else ".hfchk")


def run_setup(
    case: dict[str, Any],
    repo_root: Path,
    executable: Path,
    timeout_s: int,
) -> str | None:
    """Run a case's optional 'setup' step to seed a checkpoint fixture.

    A restart case uses `guess full`, which requires its checkpoint to already
    exist on disk. Because the driver derives the checkpoint path from the input
    stem, a separate producer case cannot write to the consumer's path. The setup
    step bridges that gap on a clean checkout: it runs a `seed_input` (which writes
    its own checkpoint via the default save-on-converge path) and then copies that
    checkpoint to the consumer input's expected path. Returns an error string on
    failure, or None on success.

    Setup schema:
      "setup": { "seed_input": "<path to a guess-sad/hcore input>" }
    The seed input must describe the same system as the case input so the copied
    checkpoint is valid for the `guess full` restart.
    """
    setup = case.get("setup")
    if not setup:
        return None

    seed_input = repo_root / setup["seed_input"]
    if not seed_input.exists():
        return f"setup seed_input not found: {seed_input}"

    proc = subprocess.run(
        build_command(executable, seed_input),
        cwd=repo_root,
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-10:]
        return "setup seed run failed:\n" + "\n".join(tail)

    seed_chk = checkpoint_path_for(seed_input, executable)
    if not seed_chk.exists():
        return f"setup seed did not produce a checkpoint at {seed_chk}"

    target_chk = checkpoint_path_for(repo_root / case["input"], executable)
    if seed_chk != target_chk:
        shutil.copyfile(seed_chk, target_chk)
        # A CC restart also reads the .ccamp sidecar beside the checkpoint.
        seed_ccamp = seed_chk.with_suffix(".ccamp")
        if seed_ccamp.exists():
            shutil.copyfile(seed_ccamp, target_chk.with_suffix(".ccamp"))
    return None


def run_case(
    case: dict[str, Any],
    repo_root: Path,
    build_dir: str,
    default_executable: Path,
    pyscf_references: dict[str, Any],
) -> CaseResult:
    case_id = case["id"]
    input_path = repo_root / case["input"]
    timeout_s = int(case.get("timeout_s", 120))
    executable = resolve_executable(case, repo_root, build_dir, default_executable)

    start = time.perf_counter()

    setup_error = run_setup(case, repo_root, executable, timeout_s)
    if setup_error is not None:
        return CaseResult(
            case_id=case_id,
            passed=False,
            duration_s=time.perf_counter() - start,
            details=[setup_error],
            metrics={},
        )

    try:
        # A case may declare `env`: extra environment variables for this run only.
        # Used for run-time settings such as OMP_NUM_THREADS (the FCIQMC
        # thread-count cases). Layered over the inherited environment so the
        # basis path and toolchain survive.
        case_env = case.get("env")
        run_env = {**os.environ, **case_env} if case_env else None
        command = build_command(executable, input_path, repo_root / build_dir, case.get("args"))
        # `json_checks` asks the binary for its --json results file (the
        # python/planck.py contract) and checks fields of it after the run.
        json_path = None
        if case.get("json_checks"):
            json_path = repo_root / build_dir / f"{case_id}.results.json"
            json_path.unlink(missing_ok=True)
            command += ["--json", str(json_path)]
        proc = subprocess.run(
            command,
            cwd=repo_root,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        duration_s = time.perf_counter() - start
        detail_lines = [f"timed out after {timeout_s}s"]
        # TimeoutExpired.stdout/stderr come back as bytes even when subprocess.run
        # was called with text=True; decode_stream() handles that uniformly.
        partial_output = (decode_stream(exc.stdout) + decode_stream(exc.stderr)).strip()
        if partial_output:
            detail_lines.append("---- captured output ----")
            detail_lines.extend(partial_output.splitlines()[-40:])
        return CaseResult(
            case_id=case_id,
            passed=False,
            duration_s=duration_s,
            details=detail_lines,
            metrics={},
            output=partial_output,
        )
    duration_s = time.perf_counter() - start

    output = proc.stdout + proc.stderr
    metrics = extract_metrics(output)
    details: list[str] = []
    passed = True
    if "unparsed_metrics" in metrics:
        passed = False
        details.append("non-numeric metric values: " + ", ".join(metrics.pop("unparsed_metrics")))

    # A case may declare `skip_if_contains`: if the run's output contains this
    # text, the case is not applicable to this build and is reported as a PASS
    # with a skip note (rather than a failure). Used by the generated-CCSDTQ case,
    # which prints a "reconfigure with -DPLANCK_CC_MAXORDER=4" message when the
    # binary was built at a lower rank — that build simply cannot run it.
    skip_marker = case.get("skip_if_contains")
    if skip_marker and skip_marker in output:
        return CaseResult(
            case_id=case_id,
            passed=True,
            duration_s=duration_s,
            details=[f"skipped: output contained {skip_marker!r}"],
            metrics=metrics,
        )

    expected_exit = int(case.get("expected_exit_code", 0))
    if proc.returncode != expected_exit:
        passed = False
        details.append(
            f"exit code mismatch: expected {expected_exit}, got {proc.returncode}"
        )

    for needle in case.get("contains", []):
        if needle not in output:
            passed = False
            details.append(f"missing required text: {needle!r}")

    for needle in case.get("not_contains", []):
        if needle in output:
            passed = False
            details.append(f"found forbidden text: {needle!r}")

    for check in case.get("checks", []):
        ctype = check["type"]

        if ctype == "metric_present":
            metric = check["metric"]
            if metric not in metrics:
                passed = False
                details.append(f"missing metric: {metric}")

        elif ctype == "metric_close":
            metric = check["metric"]
            expected, atol = resolve_metric_expectation(case_id, metric, check, pyscf_references)
            actual = metrics.get(metric)
            if actual is None or not approx_equal(float(actual), expected, atol):
                passed = False
                details.append(
                    f"{metric} mismatch: expected {expected:.10f} +/- {atol:.2e}, got {actual}"
                )

        elif ctype == "metric_close_any":
            # Several verified answers, e.g. distinct local minima of a
            # nonconvex optimization where roundoff picks the basin.
            metric = check["metric"]
            atol = float(check["atol"])
            actual = metrics.get(metric)
            if actual is None or not any(approx_equal(float(actual), float(e), atol) for e in check["expected"]):
                passed = False
                details.append(
                    f"{metric} mismatch: expected one of {check['expected']} +/- {atol:.2e}, got {actual}"
                )

        elif ctype == "metric_le":
            metric = check["metric"]
            threshold = float(check["value"])
            actual = metrics.get(metric)
            if actual is None or not float(actual) <= threshold:
                passed = False
                details.append(f"{metric} expected <= {threshold}, got {actual}")

        elif ctype == "gradient_close":
            # Every component of the first printed gradient block, so a sign flip or
            # an atom swap fails (gradient_max / gradient_rms cannot see either).
            expected_rows = check["expected"]
            atol = float(check["atol"])
            rows = re.findall(
                r"Atom\s+\d+\s*:\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)\s+([-+0-9Ee\.]+)", output
            )[: len(expected_rows)]
            if len(rows) != len(expected_rows):
                passed = False
                details.append(f"gradient: expected {len(expected_rows)} atom rows, got {len(rows)}")
            else:
                worst = max(
                    abs(float(a) - float(e))
                    for row, exp in zip(rows, expected_rows)
                    for a, e in zip(row, exp)
                )
                if worst > atol:
                    passed = False
                    details.append(f"gradient component off by {worst:.2e} (atol {atol:.2e})")

        elif ctype == "metric_ge":
            metric = check["metric"]
            threshold = float(check["value"])
            actual = metrics.get(metric)
            if actual is None or not float(actual) >= threshold:
                passed = False
                details.append(f"{metric} expected >= {threshold}, got {actual}")

        elif ctype == "metric_within_sigma":
            # Statistical gate: |value - expected| <= n_sigma * uncertainty.
            #
            # Every other check here is an exact-value comparison, which a
            # stochastic estimator cannot satisfy -- its answer is a mean with an
            # error bar. This is the one assertion that can express "consistent
            # with the reference, given the reported uncertainty".
            #
            # The uncertainty MUST come from the run itself (a blocked standard
            # error, not a naive one -- see docs/FCIQMC_RESEARCH_CASE.md G2), so
            # a run that under-reports its error bar fails this check rather than
            # sliding under a hand-picked tolerance.
            metric = check["metric"]
            sigma_metric = check["sigma_metric"]
            n_sigma = float(check.get("n_sigma", 3.0))
            expected, _ = resolve_metric_expectation(case_id, metric, check, pyscf_references)
            failure = within_sigma_failure(
                metrics.get(metric), metrics.get(sigma_metric),
                expected, n_sigma, metric, sigma_metric,
            )
            if failure is not None:
                passed = False
                details.append(failure)

        elif ctype == "metric_lt_metric":
            left = check["left"]
            right = check["right"]
            lv = metrics.get(left)
            rv = metrics.get(right)
            if lv is None or rv is None or not float(lv) < float(rv):
                passed = False
                details.append(f"expected {left} < {right}, got {lv} vs {rv}")

        elif ctype == "metric_le_metric":
            left = check["left"]
            right = check["right"]
            lv = metrics.get(left)
            rv = metrics.get(right)
            if lv is None or rv is None or not float(lv) <= float(rv):
                passed = False
                details.append(f"expected {left} <= {right}, got {lv} vs {rv}")

        elif ctype == "metric_eq":
            metric = check["metric"]
            expected = check["expected"]
            actual = metrics.get(metric)
            if actual != expected:
                passed = False
                details.append(f"{metric} mismatch: expected {expected}, got {actual}")

        elif ctype == "metric_close_case":
            # Resolved after all selected cases have run so we can compare
            # against the referenced case's extracted metrics.
            continue

        else:
            passed = False
            details.append(f"unknown check type: {ctype}")

    if not passed:
        details.append("---- captured output ----")
        details.extend(output.strip().splitlines()[-40:])

    payload = None
    if json_path is not None:
        try:
            # Strict: a bare NaN or Infinity is not JSON (results_json.h writes null).
            payload = json.loads(json_path.read_text(), parse_constant=_reject_json_constant)
        except (OSError, ValueError) as exc:
            passed = False
            details.append(f"results JSON unreadable: {exc}")
        for check in case.get("json_checks", []) if payload is not None else []:
            # {"field": f, "is": v}: a string, boolean or integer field equal to v, or
            # {"field": f, "le": v} or "ge": a numeric field at most or at least v (null fails), or
            # {"field": f, "lt_field": g}: field f below field g, or
            # {"field": f, "expected": x, "sigma_field": e, "n_sigma": n}: within n of the
            # run's own error bar (a fixed tolerance on a stochastic result asserts noise), or
            # {"field": f, "case": id, "atol": t}: the same field of another case
            # (apply_cross_case_checks), or
            # {"field": f, "expected": x, "atol": t}: one field, or
            # {"field": f, "equals_metric": m, "atol": t}: compare with the printed result, or
            # {"sum": [f, ...], "equals": g, "atol": t}: fields add up to field g, or
            # {"matrix": f, "expected": [[...]], "atol": t}: every element of a
            # matrix field (e.g. the Hessian against a PySCF reference).
            atol = float(check.get("atol", 1e-12))
            if "case" in check:
                continue
            if "is" in check:
                label = check["field"]
                value = _json_field(payload, label)
                # Type-strict: in Python 1 == True, and a schema field must not drift between them.
                if type(value) is not type(check["is"]) or value != check["is"]:
                    passed = False
                    shown = "<missing>" if value is _MISSING else repr(value)
                    details.append(f"results JSON {label}: {shown} != {check['is']!r}")
                continue
            if "le" in check or "ge" in check or "lt_field" in check:
                label = check["field"]
                value = _json_field(payload, label)
                if "lt_field" in check:
                    sign, bound = "<", _json_field(payload, check["lt_field"])
                else:
                    sign, bound = ("<=", check["le"]) if "le" in check else (">=", check["ge"])
                if any(v is _MISSING or v is None for v in (value, bound)):
                    holds = False
                else:
                    value, bound = float(value), float(bound)
                    holds = value < bound if sign == "<" else value <= bound if sign == "<=" else value >= bound
                if not holds:
                    passed = False
                    shown = ["<missing>" if v is _MISSING else repr(v) for v in (value, bound)]
                    details.append(f"results JSON {label}: {shown[0]} not {sign} {shown[1]}")
                continue
            if "matrix" in check:
                label = check["matrix"]
                if label not in payload:
                    passed = False
                    details.append(f"results JSON missing field {label!r}")
                    continue
                actual_m, expected_m = payload[label], check["expected"]
                if len(actual_m) != len(expected_m) or any(len(a) != len(e) for a, e in zip(actual_m, expected_m)):
                    passed = False
                    details.append(f"results JSON {label}: shape differs from the reference")
                    continue
                worst = max(abs(float(a) - float(e)) for ra, re in zip(actual_m, expected_m) for a, e in zip(ra, re))
                if worst > atol:
                    passed = False
                    details.append(f"results JSON {label}: max element difference {worst:.3e} > {atol:.2e}")
                continue
            if "sum" in check:
                fields = [*check["sum"], check["equals"]]
                if any(_json_field(payload, f) is _MISSING for f in fields):
                    passed = False
                    details.append(f"results JSON missing one of {fields}")
                    continue
                actual = sum(float(_json_field(payload, f)) for f in check["sum"])
                expected = float(_json_field(payload, check["equals"]))
                label = " + ".join(check["sum"]) + f" == {check['equals']}"
            else:
                label = check["field"]
                value = _json_field(payload, label)
                if value is _MISSING:
                    passed = False
                    details.append(f"results JSON missing field {label!r}")
                    continue
                actual = float(value)
                if "equals_metric" in check:
                    metric = check["equals_metric"]
                    if metric not in metrics:
                        passed = False
                        details.append(f"results JSON {label}: missing output metric {metric!r}")
                        continue
                    expected = float(metrics[metric])
                    label = f"{label} == {metric}"
                else:
                    expected = float(check["expected"])
                if "sigma_field" in check:
                    sigma = _json_field(payload, check["sigma_field"])
                    failure = within_sigma_failure(actual, None if sigma is _MISSING else sigma, expected,
                                                   float(check["n_sigma"]), label, check["sigma_field"])
                    if failure is not None:
                        passed = False
                        details.append(f"results JSON {failure}")
                    continue
            if not approx_equal(actual, expected, atol):
                passed = False
                details.append(f"results JSON {label}: expected {expected} +/- {atol:.2e}, got {actual}")

    return CaseResult(case_id=case_id, passed=passed, duration_s=duration_s, details=details, metrics=metrics,
                      output=output, payload=payload)


def apply_cross_case_checks(
    results: list[CaseResult],
    chosen_cases: list[dict[str, Any]],
) -> None:
    results_by_id = {result.case_id: result for result in results}

    for case in chosen_cases:
        result = results_by_id[case["id"]]
        for check in case.get("json_checks", []):
            if "case" not in check:
                continue
            field, atol = check["field"], float(check.get("atol", 1e-12))
            other = results_by_id.get(check["case"])
            values = [_MISSING if r is None or r.payload is None else _json_field(r.payload, field)
                      for r in (result, other)]
            if any(v is _MISSING or v is None for v in values) or not approx_equal(*map(float, values), atol):
                shown = ["<missing>" if v is _MISSING else repr(v) for v in values]
                result.passed = False
                result.details.append(f"results JSON {field}: {shown[0]} vs {check['case']} {shown[1]} (+/- {atol:.2e})")
        for check in case.get("checks", []):
            if check["type"] != "metric_close_case":
                continue

            metric = check["metric"]
            other_case_id = check["case"]
            other_metric = check.get("other_metric", metric)
            atol = float(check.get("atol", 1e-9))

            actual = result.metrics.get(metric)
            other_result = results_by_id.get(other_case_id)
            other_value = None if other_result is None else other_result.metrics.get(other_metric)

            if actual is None or other_value is None or not approx_equal(float(actual), float(other_value), atol):
                result.passed = False
                result.details.append(
                    f"{metric} mismatch vs {other_case_id}.{other_metric}: "
                    f"expected {other_value} +/- {atol:.2e}, got {actual}"
                )


def cmake_build_options(repo_root: Path, build_dir: str) -> dict[str, str] | None:
    """The BOOL options a build tree was configured with, from its CMakeCache.txt.

    Returns None when there is no cache to read (an --executable pointing outside
    a build tree, say), which callers treat as "cannot tell" rather than "off".

    Used by `requires_build_option` so a case that needs an opt-in feature is
    SKIPPED in a build without it rather than failing. Reading the cache is the
    only honest source: the option is a compile-time define, so the binary's own
    behaviour is what a case would otherwise have to infer from an error string.
    """
    cache = repo_root / build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    options: dict[str, str] = {}
    for line in cache.read_text(errors="replace").splitlines():
        name, sep, value = line.partition(":BOOL=")
        if sep:
            options[name.strip()] = value.strip().upper()
    return options


def missing_build_option(
    case: dict[str, Any],
    build_options: dict[str, str] | None,
) -> str | None:
    """The build option this case needs but the tree does not have, if any.

    Accepts a string or a list for genuine optional build features, such as
    UCC and arbitrary-order lower-rank kernels. RCC spin adaptation is mandatory
    and must not appear here as an optional cache gate.
    """
    required = case.get("requires_build_option")
    names = [required] if isinstance(required, str) else list(required or [])
    if "PLANCK_CC_SPIN_ADAPT" in names:
        raise ValueError("PLANCK_CC_SPIN_ADAPT is mandatory, not a regression build-option gate")
    if not required:
        return None
    if build_options is None:
        return None
    for name in names:
        if build_options.get(name) != "ON":
            return name
    return None


def should_run(case: dict[str, Any], suite: str, selected_cases: set[str]) -> bool:
    if selected_cases and case["id"] not in selected_cases:
        return False
    if suite == "all":
        return True
    return suite in set(case.get("tags", []))


def all_checks(case: dict[str, Any]) -> list[dict[str, Any]]:
    return [*case.get("checks", []), *case.get("json_checks", [])]


def linked_cases(case: dict[str, Any]) -> list[str]:
    """What ties a case to others: the files it reads or writes (an input's checkpoint
    sits beside the input) and the cases it is compared with."""
    setup = case.get("setup") or {}
    return [case["id"], case["input"], *setup.values(),
            *(a for a in case.get("args") or [] if isinstance(a, str) and a.endswith(".hfinp")),
            *(check["case"] for check in all_checks(case) if "case" in check)]


def shard_cases(cases: list[dict[str, Any]], index: int, count: int) -> list[dict[str, Any]]:
    """Shard `index` (from 1) of `count`. Linked cases stay together, so shards can run
    at the same time; groups are dealt largest first to the emptiest shard."""
    group_of: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        links = linked_cases(case)
        merged = [case]
        for old in {id(g): g for g in (group_of.get(link) for link in links) if g}.values():
            merged = old + merged
        for member in merged:
            links += linked_cases(member)
        for link in links:
            group_of[link] = merged
    groups = sorted({id(g): g for g in group_of.values()}.values(), key=len, reverse=True)
    shards: list[list[dict[str, Any]]] = [[] for _ in range(count)]
    for group in groups:
        min(shards, key=len).extend(group)
    wanted = {case["id"] for case in shards[index - 1]}
    return [case for case in cases if case["id"] in wanted]


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError(f"expected i/n with 1 <= i <= n, got {text!r}")
    return int(index), int(count)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Planck regression tests")
    parser.add_argument("--manifest", default="tests/regression_cases.json")
    parser.add_argument("--pyscf-refs", default="tests/pyscf/regression_references.json")
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--executable", default=None)
    parser.add_argument("--suite", default="core", choices=["smoke", "core", "extended", "all"])
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--shard", type=parse_shard, default=None, metavar="I/N",
                        help="run part I of N of the selected cases; parts can run at the same time")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--failure-log-dir", default=None,
                        help="write each failed case's full output to <dir>/<case id>.log")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    # Read basis sets from the source tree, as ctest does (#181). The install
    # prefix may lack files (it had no def2, so every ECP case failed at basis
    # loading). An explicit BASIS_PATH from the caller still wins.
    os.environ.setdefault("BASIS_PATH", str(repo_root / "basis-sets"))
    manifest_path = repo_root / args.manifest
    manifest = load_manifest(manifest_path)
    pyscf_references = load_pyscf_references(repo_root / args.pyscf_refs if args.pyscf_refs else None)
    cases = manifest["cases"]

    if args.list:
        for case in cases:
            tags = ",".join(case.get("tags", []))
            print(f"{case['id']}: {case['input']} [{tags}]")
        return 0

    executable = Path(args.executable) if args.executable else repo_root / args.build_dir / "hartree-fock"
    if not executable.exists():
        print(f"executable not found: {executable}", file=sys.stderr)
        return 2

    selected_cases = set(args.case)
    chosen = [case for case in cases if should_run(case, args.suite, selected_cases)]
    if args.shard:
        chosen = shard_cases(chosen, *args.shard)

    # A case may declare `requires_build_option`: a CMake BOOL that must be ON in
    # the tree under test. Opt-in features (PLANCK_CC_UCC) are OFF by default, so
    # such a case would otherwise FAIL in a default build for a configuration
    # reason rather than a correctness one. Skipped, and reported separately so a
    # skip can never be mistaken for a pass.
    build_options = cmake_build_options(repo_root, args.build_dir)
    skipped = [(case, opt) for case in chosen
               if (opt := missing_build_option(case, build_options)) is not None]
    skipped_ids = {case["id"] for case, _ in skipped}
    chosen = [case for case in chosen if case["id"] not in skipped_ids]

    if not chosen and not skipped:
        print("no cases selected", file=sys.stderr)
        return 2

    print(f"Running {len(chosen)} regression case(s) from {manifest_path}", flush=True)
    for case, option in skipped:
        print(f"[SKIP] {case['id']} (needs -D{option}=ON)", flush=True)
    failures = 0
    total_start = time.perf_counter()
    results: list[CaseResult] = []

    def report(result: CaseResult) -> None:
        nonlocal failures
        status = "PASS" if result.passed else "FAIL"
        lines = [f"[{status}] {result.case_id} ({result.duration_s:.2f}s)", *(f"    {line}" for line in result.details)]
        print("\n".join(lines), flush=True)
        if not result.passed:
            failures += 1
            if args.failure_log_dir:
                log_dir = Path(args.failure_log_dir)
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / f"{result.case_id}.log").write_text(result.output, encoding="utf-8")

    # Each result is printed as its case finishes, so a run that is stopped keeps what it
    # has. A case compared with another waits until every case has run.
    compared = {case["id"] for case in chosen if any("case" in check for check in all_checks(case))}
    for case in chosen:
        result = run_case(case, repo_root, args.build_dir, executable, pyscf_references)
        results.append(result)
        if result.case_id not in compared:
            report(result)

    apply_cross_case_checks(results, chosen)
    for result in results:
        if result.case_id in compared:
            report(result)

    total_duration = time.perf_counter() - total_start
    skip_note = f", {len(skipped)} skipped" if skipped else ""
    print(
        f"Completed {len(chosen)} case(s) in {total_duration:.2f}s: "
        f"{len(chosen) - failures} passed, {failures} failed{skip_note}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
