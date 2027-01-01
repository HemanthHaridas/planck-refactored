#!/usr/bin/env python3
"""PySCF TDDFT references for the inputs given (docs/TDDFT_MATRIX_FREE_SCOPE.md).

Orbital and auxiliary bases from Planck's GBS files, Planck's CODATA 2018 Bohr,
and the PySCF grid level Planck's `grid` maps to. An input with scf_ri_jk runs
density_fit(). Prints the total energy and, per root, the excitation energy
(Ha) and the oscillator strength.
  tests/pyscf/.venv/bin/python tests/pyscf/tddft_references.py INPUT ...
"""
import pathlib
import re
import sys

from pyscf import dft, gto
from pyscf.gto.basis import parse_gaussian

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)
LEVEL = {"coarse": 1, "normal": 3, "fine": 5, "ultrafine": 7}
XC = {"hyb_gga_xc_cam_b3lyp": "camb3lyp", "hyb_gga_xc_wb97x": "wb97x", "b3lyp": "b3lyp"}


def run(path):
    text = path.read_text()

    def key(name, default=None):
        found = re.search(rf"^\s*{name}\s+(\S+)", text, re.M)
        return found.group(1) if found else default

    def basis(name):
        files = {f.name.lower(): f for f in (ROOT / "basis-sets").iterdir()}
        return {e: parse_gaussian.load(str(files[name.lower()]), e) for e in elements}

    coords = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, mult = map(int, coords[1].split())
    elements = {line.split()[0] for line in coords[2:]}
    mol = gto.M(atom="\n".join(coords[2:]), unit=BOHR_ANGSTROM, cart=key("basis_type") == "cartesian",
                verbose=0, charge=charge, spin=mult - 1, basis=basis(key("basis")), max_memory=2500)
    mf = (dft.RKS if mult == 1 else dft.UKS)(mol)
    mf.xc = XC[key("exchange")]
    mf.grids.level = LEVEL[key("grid")]
    if key("scf_ri_jk") == ".true.":
        mf = mf.density_fit(auxbasis=basis(key("mp2_ri_basis")))
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    energy = mf.kernel()
    assert mf.converged, path.stem
    td = mf.TDA() if key("lr_method") == "tda" else mf.TDDFT()
    if key("lr_spin") == "triplet":
        td.singlet = False
    td.nstates, td.conv_tol = int(key("lr_nstates")), 1e-5  # energies to ~1e-9: the error is quadratic
    td.kernel()
    strengths = [0.0] * td.nstates if key("lr_spin") == "triplet" else td.oscillator_strength()
    print(f"{path.stem}: E = {energy:.10f}")
    for k, (omega, f, done) in enumerate(zip(td.e, strengths, td.converged), 1):
        print(f"  root {k}: {omega:.10f} Ha  f = {f:.6f}" + ("" if done else "  NOT CONVERGED"), flush=True)


for name in sys.argv[1:]:
    run(pathlib.Path(name))
