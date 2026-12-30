"""Python front end for the Planck quantum-chemistry binaries.

Runs an .hfinp input through hartree-fock or planck-dft and returns the
results as a dict. Results come from the binary's own --json dump (a stable
machine contract), NOT from scraping the human log, so log-format changes
cannot break this.

    import planck
    r = planck.run("water.hfinp")
    r["total_energy"]      # -76.02...  (correlated total if post-HF ran, else SCF)
    r["gradient"]          # [[gx,gy,gz], ...] Ha/Bohr, or None if no gradient
    r["log"]               # full stdout+stderr text, for anything not in the JSON

Schema of the returned dict mirrors src/io/results_json.h (docs/RESULTS_SCHEMA.md):
    schema_version (1), program, status ("ok"), calculation, reference,
    method (hartree-fock) or functional (planck-dft), basis, basis_type,
    point_group (C1 when symmetry is off), scf_converged, units,
    natoms, charge, multiplicity, atomic_numbers,
    coordinates_bohr, electronic_energy, nuclear_repulsion,
    dispersion_energy (D3, 0 when off; excluded from electronic_energy),
    solvation_energy (PCM, 0 when off; included in electronic_energy),
    scf_total_energy, total_energy, has_correlation,
    correlation_energy (only when has_correlation),
    gradient (only for gradient workflows),
    dipole_au ([x,y,z]) and quadrupole_au (3x3), when a multipole report ran,
    irc and irc_endpoints, when a reaction path ran (calculation irc/tsirc):
        lists of {direction (+1 forward, -1 backward, 0 the TS), point, arc
        (mass-weighted arc length from the TS, amu^1/2 Bohr), energy,
        grad_max, coordinates_bohr},
    casscf_natural_occupations, casscf_spin_s2, casscf_root_spin_s2 and
        casscf_root_energies (state averaging), when CASSCF/RASSCF ran;
    fciqmc_shift and fciqmc_projected, when FCIQMC ran: {energy, error (blocked
        standard error), plateau (false: the error is underestimated)};
        fciqmc_projected is absent when the run suppressed it,
    excited_states, when linear response ran: every root, ascending, as
        {excitation_energy (Ha), oscillator_strength, transition_dipole_au},
    cc_dipole_au, when cc_density ran,
    plus: log, returncode.

A result that was not computed is absent (None here for gradient, dipole_au
and quadrupole_au); a non-finite number is null in the JSON (None here). A
failed run raises RuntimeError with the binary's failure record (its error
and exit code) and the log.
"""

import json
import subprocess
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1

_ROOT = Path(__file__).resolve().parent.parent
_HF = _ROOT / "build" / "hartree-fock"
_DFT = _ROOT / "build" / "planck-dft"


def run(input_path, binary=None, timeout=None):
    """Run an .hfinp file and return a results dict.

    binary: None -> auto (planck-dft if the input has %begin_dft, else
    hartree-fock), or an explicit path/name.
    """
    input_path = Path(input_path)
    if binary is None:
        binary = _DFT if "%begin_dft" in input_path.read_text() else _HF
    exe = Path(binary)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        json_path = tf.name
    try:
        proc = subprocess.run(
            [str(exe), str(input_path), "--json", json_path],
            capture_output=True, text=True, timeout=timeout,
        )
        log = proc.stdout + proc.stderr
        r = load_results(json_path)
        if proc.returncode != 0 or r.get("status") != "ok":
            why = r.get("error", "") if r else ""
            raise RuntimeError(f"{exe.name} exited {proc.returncode}: {why}\n{log}")
    finally:
        Path(json_path).unlink(missing_ok=True)

    r.setdefault("gradient", None)
    r.setdefault("dipole_au", None)
    r.setdefault("quadrupole_au", None)
    r["log"] = log
    r["returncode"] = proc.returncode
    return r


def _reject_constant(name):
    raise ValueError(f"results JSON holds the non-JSON number {name}")


def load_results(path):
    """Read a results record strictly (no NaN or Infinity tokens) and check its
    schema version. Returns {} for an empty or missing file."""
    try:
        text = Path(path).read_text()
    except OSError:
        return {}
    if not text.strip():
        return {}
    r = json.loads(text, parse_constant=_reject_constant)
    if r.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"results schema_version {r.get('schema_version')!r}, this reader knows {SCHEMA_VERSION}")
    return r


def run_many(input_paths, binary=None, timeout=None, workers=None):
    """Run several inputs in parallel (process pool). Returns a list aligned to
    input_paths; a failed run yields the RuntimeError instead of a dict so one
    bad geometry can't sink the batch."""
    from concurrent.futures import ProcessPoolExecutor

    def _one(p):
        try:
            return run(p, binary=binary, timeout=timeout)
        except Exception as e:  # ponytail: return the error, don't raise — batch survives
            return e

    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, [str(p) for p in input_paths]))


if __name__ == "__main__":
    import sys
    from pprint import pprint

    if len(sys.argv) > 1:
        r = run(sys.argv[1])
        r.pop("log")  # too noisy to print
        pprint(r)
    else:
        print("usage: python planck.py <input.hfinp>")
