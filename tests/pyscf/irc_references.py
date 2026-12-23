"""References for the IRC gates (docs/IRC_SCOPE.md step 2).

For an irc or tsirc input: PySCF + geomeTRIC 1.1. The TS comes from
transition=True (GAU_TIGHT) from the input's starting geometry (tsirc) or the
input geometry itself (irc). Then geomeTRIC's IRC (irc=True, PySCF's analytic
Hessian at the TS), and each direction's last frame minimized at GAU_TIGHT.
Planck's GBS file and Bohr; for a %begin_dft input, its functional and grid
level.

The path is compared as E(s), s the arc length from the TS in mass-weighted
Cartesians (amu^1/2 Bohr, Planck's masses), computed the same way from both
codes' geometries: the sum of |x_{k+1} - x_k| over consecutive frames, each
Kabsch-aligned (mass-weighted) onto the one before. geomeTRIC's internal
coordinates take other discrete points, so E is interpolated (cubic) at
Planck's s, within the range both paths cover before either switches to
minimizing.

  tests/pyscf/.venv/bin/python tests/pyscf/irc_references.py INPUT [--planck RESULTS_JSON]
"""
import argparse
import json
import os
import pathlib
import sys
import tempfile

import geometric
import numpy as np
from pyscf import dft, scf
from pyscf.geomopt.geometric_solver import PySCFEngine, _make_hessian, optimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from input_utils import BOHR_ANGSTROM, build_molecule, grid_level, parse_input_file, pyscf_xc  # noqa: E402
from vibrational_spectrum_references import MASS  # noqa: E402


def solver(m, dft_section):
    if not dft_section:
        mf = scf.RHF(m)
    else:
        mf = dft.RKS(m)
        mf.xc = pyscf_xc(dft_section)[0]
        mf.grids.level = grid_level(dft_section.get("grid", dft_section.get("grid_level")))
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.verbose = 0
    return mf


def kabsch(x, ref, w):
    """x (n x 3) rotated and translated onto ref, weights w (masses)."""
    cx, cr = (w[:, None] * x).sum(0) / w.sum(), (w[:, None] * ref).sum(0) / w.sum()
    a, b = x - cx, ref - cr
    u, _, vt = np.linalg.svd((w[:, None] * a).T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return a @ r + cr


def arc_lengths(frames, m):
    """Cumulative mass-weighted arc length (amu^1/2 Bohr) of frames (Bohr)."""
    s, prev = [0.0], frames[0]
    for f in frames[1:]:
        a = kabsch(f, prev, m)
        s.append(s[-1] + np.sqrt((m[:, None] * (a - prev) ** 2).sum()))
        prev = a
    return np.array(s)


def run(path):
    spec = parse_input_file(path)
    mol = build_molecule(spec)
    mol.symmetry = False
    mol.build()
    dft_section = spec.get("dft")
    m = np.array([MASS[e] for e in mol.elements])
    if spec["control"]["calculation"].lower() in ("tsirc", "ts_irc"):
        mol = optimize(solver(mol, dft_section), transition=True, convergence_set="GAU_TIGHT", maxsteps=100)
    mf = solver(mol, dft_section).run()
    e_ts, x_ts = mf.e_tot, mol.atom_coords()

    g = mf.nuc_grad_method().as_scanner()
    engine = PySCFEngine(g)
    engine.mol = mol.copy()
    engine.M.build_topology()  # geomeTRIC's IRC reads M.molecules, which only a bond-order engine builds
    # geomeTRIC's step is trust (Angstrom) x |L sqrt(m)|, L the imaginary mode
    # normalized in Cartesians: trust is set so that it equals Planck's irc_step.
    H = mf.Hessian().kernel().transpose(0, 2, 1, 3).reshape(3 * mol.natm, 3 * mol.natm)
    sq = np.sqrt(np.repeat(m, 3))
    w, v = np.linalg.eigh(H / np.outer(sq, sq))
    L = v[:, 0] / sq
    step = float(spec["geom"].get("irc_step", 0.1))
    trust = step / (np.linalg.norm(L / np.linalg.norm(L) * sq) / BOHR_ANGSTROM)
    with tempfile.TemporaryDirectory() as tmp:
        hess = _make_hessian(g, "first", tmp)
        progress = geometric.optimize.run_optimizer(customengine=engine, input=os.path.join(tmp, "irc"), irc=True,
                                                    coordsys="cart", hessian=hess, trust=trust, tmax=trust,
                                                    convergence_set="GAU_TIGHT", maxiter=400)
    frames = [np.array(xyz) / BOHR_ANGSTROM for xyz in progress.xyzs]
    energies = np.array(progress.qm_energies)
    # geomeTRIC returns one path, minimum to TS to minimum: split at the TS frame.
    t = int(np.argmin([np.abs(kabsch(f, x_ts, m) - x_ts).max() for f in frames]))
    sides = {+1: (frames[t:], energies[t:]), -1: (frames[t::-1], energies[t::-1])}
    out = {"ts_energy": e_ts, "ts_bohr": x_ts.tolist(), "path": {}, "minima": {}}
    for d, (fr, en) in sides.items():
        out["path"][d] = {"s": (d * arc_lengths(fr, m)).tolist(), "energy": en.tolist()}
        end = mol.copy()
        end.set_geom_(fr[-1], unit="Bohr")
        mn = optimize(solver(end, dft_section), convergence_set="GAU_TIGHT", maxsteps=100)
        mmf = solver(mn, dft_section).run()
        out["minima"][d] = {"energy": mmf.e_tot, "bohr": mn.atom_coords().tolist()}
    return out, m


def compare(ref, m, planck):
    # Planck's own path through the same arc-length computation. The two codes
    # name the directions by different sign conventions, so each Planck
    # direction is matched to the geomeTRIC side that ends at the same minimum.
    pts = planck["irc"]
    for d, name in ((+1, "forward"), (-1, "backward")):
        mine = [p for p in pts if p["direction"] == 0] + [p for p in pts if p["direction"] == d]
        mins = [e for e in planck["irc_endpoints"] if e["direction"] == d]
        if len(mine) < 2 or not mins:
            continue
        rd = min((+1, -1), key=lambda k: abs(ref["minima"][k]["energy"] - mins[0]["energy"]))
        s_p = d * arc_lengths([np.array(p["coordinates_bohr"]) for p in mine], m)
        e_p = np.array([p["energy"] for p in mine])
        s_r, e_r = d * rd * np.array(ref["path"][rd]["s"]), np.array(ref["path"][rd]["energy"])
        # Common range, stopping before geomeTRIC's last 20 % (where it switches to minimizing).
        lim = 0.8 * min(abs(s_p[-1]), abs(s_r[-1]))
        keep = np.abs(s_p) <= lim
        order = np.argsort(s_r)
        from scipy.interpolate import CubicSpline
        e_i = CubicSpline(s_r[order], e_r[order])(s_p[keep])
        diff = np.abs(e_p[keep] - e_i)
        print(f"{name}: E(s) at {keep.sum()} common points |s| <= {lim:.3f}: max |dE| = {diff.max():.3e} Eh "
              f"(path ends: Planck s = {s_p[-1]:+.3f}, geomeTRIC s = {s_r[-1]:+.3f})")
        x = np.array(mins[0]["coordinates_bohr"])
        xr = np.array(ref["minima"][rd]["bohr"])
        rmsd = np.sqrt(((kabsch(x, xr, np.ones(len(m))) - xr) ** 2).sum(1).mean()) * BOHR_ANGSTROM
        print(f"{name} minimum: dE = {mins[0]['energy'] - ref['minima'][rd]['energy']:+.3e} Eh, "
              f"RMSD {rmsd:.2e} Angstrom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=pathlib.Path)
    ap.add_argument("--planck", type=pathlib.Path)
    ap.add_argument("--cache", type=pathlib.Path, help="reference JSON: read if present, else written")
    args = ap.parse_args()
    if args.cache and args.cache.exists():
        ref = json.loads(args.cache.read_text())
        ref["path"] = {int(k): v for k, v in ref["path"].items()}
        ref["minima"] = {int(k): v for k, v in ref["minima"].items()}
        spec = parse_input_file(args.input.resolve())
        m = np.array([MASS[e] for e in build_molecule(spec).elements])
    else:
        ref, m = run(args.input.resolve())
        if args.cache:
            args.cache.write_text(json.dumps(ref))
    print(f"E_TS = {ref['ts_energy']:.10f} Eh")
    for d, name in ((+1, "forward"), (-1, "backward")):
        print(f"{name} minimum: E = {ref['minima'][d]['energy']:.10f} Eh "
              f"(geomeTRIC path to s = {ref['path'][d]['s'][-1]:+.4f}, {len(ref['path'][d]['s'])} frames)")
    if args.planck:
        compare(ref, m, json.loads(args.planck.read_text()))


if __name__ == "__main__":
    main()
