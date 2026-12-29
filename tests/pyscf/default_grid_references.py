"""PySCF references for DFT regression cases on Planck's default grid.

Planck's default grid (pyscf-nwchem-2.13, docs/DFT_DEFAULT_GRID_SCOPE.md) is
PySCF's own at the same level, point for point, so every pinned value of a
case that leaves grid_policy at default (and sets no grid_angular_points) has
an independent PySCF reference. This script computes each such pin the case
checks:

  dft_total_energy        RKS/UKS (+ PT2 for double hybrids, DF-MP2 under
                          mp2_use_ri, + C-PCM), after a
                          stability follow when the case follows
  lr_rootN_energy_ev      TDDFT/TDA, singlet, triplet or UKS spin-conserving
  stability_rks_*         lowest A+B eigenvalue (docs/KS_STABILITY.md scaling)
  ESP charges (text)      Planck's Connolly points and constrained fit, ported
                          below, on PySCF's density (and reaction field)

Planck's GBS and CODATA 2018 Bohr (input_utils), input frame (symmetry off).
  tests/pyscf/.venv/bin/python tests/pyscf/default_grid_references.py [case-id ...] [--write]
--write merges the pins into tests/pyscf/regression_references.json, which the
regression runner reads as overrides; text values are printed only.
"""
from __future__ import annotations

import json
import re
import sys
from math import erf
from pathlib import Path

import numpy as np
from pyscf import df, dft, lib, mp, tddft
from pyscf.gto.basis import parse_gaussian
from pyscf.mp import dfmp2, dfump2
from pyscf.scf import stability
from pyscf.soscf import newton_ah

from input_utils import build_molecule, grid_level, parse_bool, parse_input_file, planck_basis_file, pyscf_xc

ROOT = Path(__file__).resolve().parents[2]
REFS = ROOT / "tests/pyscf/regression_references.json"
HARTREE_TO_EV = 27.211386245988  # src/base/tables.h
VDW_RADIUS = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47}  # src/lookup/elements.cpp
BOHR_ANGSTROM = 0.529177210903


def raw_sections(path: Path) -> dict[str, dict[str, str]]:
    # input_utils.parse_input_file keeps only control/scf/geom/dft.
    sections: dict[str, dict[str, str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s.lower().startswith("%begin_"):
            current = sections.setdefault(s.lower()[7:], {})
        elif s.lower().startswith("%end_"):
            current = None
        elif s and current is not None:
            parts = s.split()
            current[parts[0].lower()] = " ".join(parts[1:])
    return sections


def selected_cases() -> list[dict]:
    """Cases on the default grid policy, no angular override, with pins."""
    out = []
    for case in json.loads((ROOT / "tests/regression_cases.json").read_text())["cases"]:
        path = ROOT / case.get("input", "")
        if path.suffix != ".hfinp" or not path.exists():
            continue
        dft_section = raw_sections(path).get("dft")
        if not dft_section or "grid_policy" in dft_section or "grid_angular_points" in dft_section:
            continue
        if any(c.get("type") == "metric_close" for c in case.get("checks", [])):
            out.append(case)
    return out


def lowest(hop, hdiag, nroots=4):
    # spherical_ks_stability_references.py: four starts reach symmetry-breaking modes.
    x0 = np.zeros((nroots, hdiag.size))
    for k, i in enumerate(np.argsort(hdiag)[:nroots]):
        x0[k, i] = 1.0
    e, _ = lib.davidson(hop, x0, lambda dx, e, x0: dx / (hdiag - e + 1e-8),
                        nroots=nroots, tol=1e-12, max_cycle=200)
    return float(min(e))


def connolly_points(coords, symbols, shell_scales, per_shell, radius_scale=1.0):
    """src/populations/esp.cpp connolly_grid, in Bohr."""
    radii = np.array([radius_scale * VDW_RADIUS[s] / BOHR_ANGSTROM for s in symbols])
    centroid = coords.mean(axis=0)

    def farthest(reject=None):
        best, best_n = np.zeros(3), 0.0
        for r in coords:
            v = r - centroid
            if reject is not None:
                v = v - reject * reject.dot(v)
            n = np.linalg.norm(v)
            if n > best_n + 1e-10:
                best, best_n = v, n
        return best / best_n if best_n > 1e-8 else np.zeros(3)

    e1 = farthest()
    if e1 @ e1 < 0.5:
        e1 = np.array([1.0, 0.0, 0.0])
    e2 = farthest(e1)
    if e2 @ e2 < 0.5:
        seed = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e2 = seed - e1 * e1.dot(seed)
        e2 /= np.linalg.norm(e2)
    frame = np.column_stack([e1, e2, np.cross(e1, e2)])

    golden = np.pi * (3.0 - np.sqrt(5.0))  # src/base/sphere.h fibonacci_sphere
    i = np.arange(per_shell)
    z = 1.0 - 2.0 * (i + 0.5) / per_shell
    rad = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    dirs = np.column_stack([rad * np.cos(golden * i), rad * np.sin(golden * i), z]) @ frame.T

    points = []
    for shell in shell_scales:
        for a, center in enumerate(coords):
            for p in center + shell * radii[a] * dirs:
                if not any(b != a and np.sum((p - coords[b]) ** 2) < (shell * radii[b]) ** 2
                           for b in range(len(coords))):
                    points.append(p)
    return np.array(points)


def fit_esp(coords, points, phi, total_charge):
    """src/populations/esp.cpp fit_esp_charges: least squares with sum(q) fixed."""
    A = 1.0 / np.linalg.norm(points[:, None, :] - coords[None, :, :], axis=2)
    n = len(coords)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = 2.0 * A.T @ A
    M[:n, n] = M[n, :n] = 1.0
    rhs = np.append(2.0 * A.T @ phi, total_charge)
    return np.linalg.solve(M, rhs)[:n]


def esp_charges(mol, mf, esp):
    coords = mol.atom_coords()
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    scales = [float(x) for x in esp.get("shell_scales", "1.4 1.6 1.8 2.0").split()]
    points = connolly_points(coords, symbols, scales, int(esp.get("points_per_shell", 200)),
                             float(esp.get("radius_scale", 1.0)))
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    phi = sum(mol.atom_charge(a) / np.linalg.norm(points - coords[a], axis=1)
              for a in range(mol.natm))
    phi = phi - np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=points), dm)
    if parse_bool(esp.get("include_reaction_field", ".false.")):
        surface = mf.with_solvent.surface
        q = mf.with_solvent._intermediates["q"]
        d = np.linalg.norm(points[:, None, :] - surface["grid_coords"][None, :, :], axis=2)
        phi = phi + (q[None, :] * np.vectorize(erf)(surface["charge_exp"][None, :] * d) / d).sum(axis=1)
    return fit_esp(coords, points, phi, mol.charge), len(points)


def follow(mf, unrestricted_from_rks):
    """Planck's stability_follow: rotate along the unstable mode, re-converge."""
    if unrestricted_from_rks:
        # RKS -> UKS triplet: UKS from a HOMO/LUMO-mixed guess
        # (spherical_ks_stability_references.broken_symmetry_follow).
        homo = int(np.count_nonzero(mf.mo_occ)) - 1
        mos = []
        for sign in (1.0, -1.0):
            c = mf.mo_coeff.copy()
            h, l = c[:, homo].copy(), c[:, homo + 1].copy()
            c[:, homo], c[:, homo + 1] = (h + sign * l) / np.sqrt(2), (l - sign * h) / np.sqrt(2)
            mos.append(c)
        uks = dft.UKS(mf.mol, xc=mf.xc)
        uks.grids.level, uks.conv_tol = mf.grids.level, 1e-12
        uks.kernel(uks.make_rdm1(mos, np.array([mf.mo_occ / 2, mf.mo_occ / 2])))
        return uks
    for _ in range(10):
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
    return mf


def run(case: dict) -> tuple[dict[str, float], list[str]]:
    path = ROOT / case["input"]
    spec = parse_input_file(path)
    sections = raw_sections(path)
    mol = build_molecule(spec)
    mol.symmetry = False  # the input frame; Planck's symmetry frame differs only by rotation
    mol.build()
    dft_section, scf_section = spec["dft"], spec["scf"]
    unrestricted = scf_section.get("scf_type", "rhf").lower() in ("uhf", "uks")
    mf = (dft.UKS if unrestricted else dft.RKS)(mol)
    mf.xc, pt2_scale = pyscf_xc(dft_section)
    mf.grids.level = grid_level(dft_section.get("grid", dft_section.get("grid_level")))
    mf.init_guess = "minao" if scf_section.get("guess", "hcore") == "sad" else "1e"
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    aux_elements = {mol.atom_symbol(i) for i in range(mol.natm)}
    def planck_aux():
        aux = str(planck_basis_file(scf_section["mp2_ri_basis"]))
        return {e: parse_gaussian.load(aux, e) for e in aux_elements}
    if parse_bool(scf_section.get("scf_ri_jk", ".false.")):
        # RI-JK with Planck's auxiliary basis (mp2_ri_basis serves both fits).
        mf = mf.density_fit(auxbasis=planck_aux())
    solvation = sections.get("solvation", sections.get("pcm", {}))
    if solvation.get("model", "").lower() == "pcm":
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = 78.3553
        mf.with_solvent.lebedev_order = 29
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{case['id']}: PySCF SCF did not converge")

    metrics: dict[str, float] = {}
    text: list[str] = []
    wanted = {c["metric"] for c in case["checks"] if c.get("type") == "metric_close"}
    stab = parse_bool(scf_section.get("stability_check", ".false."))
    if stab and not unrestricted:
        _, hop, hdiag = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
        metrics["stability_rks_internal"] = lowest(hop, hdiag) / 2
        _, _, hop, hdiag = stability._gen_hop_rhf_external(mf)
        metrics["stability_rks_triplet"] = lowest(hop, hdiag)
    if stab and unrestricted:
        _, hop, hdiag = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
        text.append(f"UKS -> UKS λ_min = {lowest(hop, hdiag):+.6e}")
    if parse_bool(scf_section.get("stability_follow", ".false.")):
        mf = follow(mf, unrestricted_from_rks=not unrestricted)
        text.append(f"Re-converged after follow: E = {mf.e_tot:.10f} Eh")

    energy = mf.e_tot
    if pt2_scale:
        if parse_bool(scf_section.get("mp2_use_ri", ".false.")):
            # RI PT2 on the KS orbitals, the auxiliary basis from Planck's GBS
            # file; it follows mol.cart, as Planck's follows basis_type.
            pt2 = (dfump2.DFUMP2 if unrestricted else dfmp2.DFMP2)(mf)
            pt2.with_df = df.DF(mol, auxbasis=planck_aux())  # else PySCF's own mp2fit set
        else:
            # Conventional PT2 even on a density-fitted mf (scf_ri_jk).
            pt2 = (mp.ump2.UMP2 if unrestricted else mp.mp2.RMP2)(mf)
        energy += pt2_scale * float(pt2.kernel()[0])
    metrics["dft_total_energy"] = float(energy)

    roots = sorted(int(m[len("lr_root"):-len("_energy_ev")]) for m in wanted if m.startswith("lr_root"))
    if roots:
        method = dft_section.get("lr_method", dft_section.get("tddft_method", "casida")).lower()
        td = (tddft.TDA if method == "tda" else tddft.TDDFT)(mf)
        td.nstates = max(roots) + 3  # Davidson margin; Planck solves densely
        td.singlet = dft_section.get("lr_spin", "singlet").lower() != "triplet"
        td.conv_tol = 1e-10
        td.kernel()
        for r in roots:
            metrics[f"lr_root{r}_energy_ev"] = float(td.e[r - 1] * HARTREE_TO_EV)

    esp = sections.get("esp", {})
    if esp.get("grid", "none").lower() in ("connolly", "mk"):
        q, npts = esp_charges(mol, mf, esp)
        text.append(f"ESP grid points: {npts}")
        text += [f"{i + 1}  {mol.atom_symbol(i)}  {qi:.8f}" for i, qi in enumerate(q)]

    missing = wanted - metrics.keys()
    if missing:
        raise RuntimeError(f"{case['id']}: no reference for {sorted(missing)}")
    return {m: metrics[m] for m in sorted(wanted)}, text


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cases = [c for c in selected_cases() if not args or c["id"] in args]
    refs = json.loads(REFS.read_text())
    for case in cases:
        metrics, text = run(case)
        atol = {c["metric"]: c.get("atol", 1e-9) for c in case["checks"] if c.get("type") == "metric_close"}
        print(case["id"])
        for m, v in metrics.items():
            print(f"  {m:28s} {v: .10f}")
            refs["cases"].setdefault(case["id"], {})[m] = {"expected": v, "atol": atol[m]}
        for line in text:
            print(f"  [text] {line}")
    if "--write" in sys.argv:
        REFS.write_text(json.dumps(refs, indent=2, sort_keys=True) + "\n")
        print(f"wrote {len(cases)} case(s) to {REFS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
