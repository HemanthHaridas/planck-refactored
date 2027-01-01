#!/usr/bin/env python3
"""Before/after log gate for code moves (A3, docs/DRIVER_SERVICES.md).

A pure move must leave every output unchanged. Record the selected regression
cases with one build, record them again with the other, and compare:

    python3 tests/log_gate.py record <bin dir> <out dir> [--list]
    python3 tests/log_gate.py compare <baseline dir> <new dir>

record runs every non-MPI case whose input is a gradient, optimization or
frequency workflow, TDDFT, a stability or polarizability request, or a double
hybrid, at one and four threads (or the case's pinned OMP_NUM_THREADS), and
writes each log, without timing lines, its results JSON and any UV-Vis spectrum. ONLY=<regex>
restricts it to inputs matching the regex. HF=1 selects every hartree-fock case
instead, single points and refusals included. compare exits 1 on any difference
that is not a timing.

From A2's validation tooling (CALCULATION_STATE_OWNERSHIP.md), which ran the
same gate on 161 cases.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]

SELECT = re.compile(
    r"^\s*calculation\s+(gradient|geomopt|frequency|freq|geomoptfreq|geomopt_freq|"
    r"imaginaryfollow|imagfollow|optfreq|tddft)\b"
    r"|^\s*(stability_check|polarizability)\s+\.?true"
    r"|^\s*exchange\s+\S*2plyp",
    re.M | re.I)
# Lines dropped at record time: wall-clock and dates.
TIMING_LINE = re.compile(r"(\d+\.\d+\s*(s|sec|seconds|ms)\b|elapsed|wall|cpu time|started|date|time:)", re.I)
# Tokens two logs may differ in at compare time.
# (FCIQMC_PROFILE lines carry <phase>_s= timings and the peak memory.)
TIMING_TOKEN = re.compile(r"^(\d+\.\d{3}s?|seconds=\d+\.\d+|\w+_s=\d+\.\d+|\w*peak_rss_bytes=\d+)$")


def selected_cases(manifest):
    only = os.environ.get("ONLY")
    hf = os.environ.get("HF") == "1"
    for case in manifest["cases"]:
        path = REPO / case["input"]
        text = path.read_text(errors="ignore") if path.exists() else ""
        if hf:
            if case.get("executable", "hartree-fock") != "hartree-fock":
                continue
        elif "mpi" in case["id"] or not SELECT.search(text):
            continue
        if only and not re.search(only, text):
            continue
        yield case


def record(bin_dir, out, list_only):
    sys.path.insert(0, str(REPO / "tests"))
    import run_regressions as rr

    os.environ.setdefault("BASIS_PATH", str(REPO / "basis-sets"))
    cases = list(selected_cases(rr.load_manifest(REPO / "tests/regression_cases.json")))
    runs = [(c, t) for c in cases
            for t in ([(c.get("env") or {}).get("OMP_NUM_THREADS")]
                      if (c.get("env") or {}).get("OMP_NUM_THREADS") else ["1", "4"])]
    print(f"{len(cases)} cases, {len(runs)} runs", flush=True)
    if list_only:
        for c, t in runs:
            print(c["id"], t)
        return 0
    out.mkdir(parents=True, exist_ok=True)

    def run(case_threads):
        case, threads = case_threads
        exe = rr.resolve_executable(case, REPO, bin_dir, REPO / bin_dir / "hartree-fock")
        env = {**os.environ, **(case.get("env") or {}), "OMP_NUM_THREADS": threads}
        timeout = int(case.get("timeout_s", 120))
        stem = f"{case['id']}.omp{threads}"
        # TDDFT writes its broadened spectrum beside the checkpoint.
        spectrum = rr.checkpoint_path_for(REPO / case["input"], exe).with_suffix(".uvvis.dat")
        spectrum.unlink(missing_ok=True)
        try:
            err = rr.run_setup(case, REPO, exe, timeout)
            cmd = rr.build_command(exe, REPO / case["input"], REPO / bin_dir, case.get("args"))
            if exe.suffix != ".py":
                cmd += ["--json", str((out / f"{stem}.json").resolve())]
            proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True,
                                  timeout=4 * timeout)
            rc, text = proc.returncode, proc.stdout + proc.stderr
        except subprocess.TimeoutExpired:
            err, rc, text = None, "timeout", ""
        log = "\n".join(l for l in text.splitlines() if not TIMING_LINE.search(l))
        (out / f"{stem}.log").write_text(f"exit={rc} setup={err}\n{log}\n")
        if spectrum.exists():
            spectrum.replace(out / f"{stem}.uvvis.dat")
        print(case["id"], threads, rc, flush=True)

    # ponytail: one-thread runs two at a time, four-thread runs alone (8 GB host)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, [r for r in runs if r[1] == "1"]))
    for r in runs:
        if r[1] != "1":
            run(r)
    return 0


def compare_logs(a, b):
    """Returns (log count, timing-only lines, other differences)."""
    names = sorted(p.name for p in a.glob("*.log"))
    if names != sorted(p.name for p in b.glob("*.log")):
        return len(names), 0, [("run sets differ",)]
    bad, timing = [], 0
    for name in names:
        la, lb = ([l for l in (d / name).read_text().splitlines() if "Program Planck starts on" not in l]
                  for d in (a, b))
        if len(la) != len(lb):
            bad.append((name, "line count"))
            continue
        for x, y in zip(la, lb):
            if x == y:
                continue
            tx, ty = x.split(), y.split()
            if len(tx) == len(ty) and all(
                    p == q or (TIMING_TOKEN.match(p) and TIMING_TOKEN.match(q)) for p, q in zip(tx, ty)):
                timing += 1
            else:
                bad.append((name, x, y))
    return len(names), timing, bad


def compare_json(a, b):
    """Returns (file count, differences)."""
    names = sorted({p.name for p in a.glob("*.json")} | {p.name for p in b.glob("*.json")})
    bad = []
    for name in names:
        pa, pb = a / name, b / name
        if not (pa.exists() and pb.exists()):
            bad.append((name, "only in", str(a if pa.exists() else b)))
            continue
        ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
        diff = (sorted(ja.keys() - jb.keys()), sorted(jb.keys() - ja.keys()),
                sorted(k for k in ja.keys() & jb.keys() if ja[k] != jb[k]))
        if any(diff):
            bad.append((name, "removed", diff[0], "added", diff[1], "changed", diff[2]))
    return len(names), bad


def compare_spectra(a, b):
    """Returns (file count, names missing on one side or different)."""
    names = sorted({p.name for d in (a, b) for p in d.glob("*.uvvis.dat")})
    return len(names), [(name, "spectrum differs") for name in names
                        if not ((a / name).exists() and (b / name).exists())
                        or (a / name).read_bytes() != (b / name).read_bytes()]


def compare(a, b):
    n_logs, timing, log_bad = compare_logs(a, b)
    n_json, json_bad = compare_json(a, b)
    n_spectra, spectra_bad = compare_spectra(a, b)
    print(f"{n_logs} logs; {timing} lines differ only in timings; {len(log_bad)} other differences")
    print(f"{n_json} JSON files; {len(json_bad)} differ")
    print(f"{n_spectra} UV-Vis spectra; {len(spectra_bad)} differ")
    for item in log_bad + json_bad + spectra_bad:
        print(item)
    return 1 if log_bad or json_bad or spectra_bad else 0


def main(argv):
    if len(argv) >= 3 and argv[0] == "record":
        return record(argv[1], Path(argv[2]), "--list" in argv)
    if len(argv) == 3 and argv[0] == "compare":
        return compare(Path(argv[1]), Path(argv[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
