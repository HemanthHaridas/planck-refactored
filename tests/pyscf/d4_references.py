"""References for the D4 dispersion gates (docs/DISPERSION_D4.md).

PySCF's own D4 (pyscf-dispersion) does not load on macOS arm64, so each
reference is assembled from two independent pieces:
  * PySCF RKS/UKS without dispersion, cart=True, Planck's GBS, CODATA 2018
    Bohr and the input's grid; plus the analytic gradient (grid response)
    for `calculation gradient` inputs;
  * the D4 term from the dftd4 program (v4.3.1, the release Planck pins),
    given the geometry in Bohr as Turbomole $coord, the input's charge and
    the functional's parameter set, with its default ATM three-body term.
The total is the sum. For a geomopt input run it on a `calculation
gradient` copy at Planck's optimum: E_opt there and a gradient at the
stationarity threshold check the optimum.
  DFTD4_EXE=<dftd4 build>/app/dftd4 \\
    tests/pyscf/.venv/bin/python tests/pyscf/d4_references.py INPUT ...
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from pyscf import dft, gto

from vibrational_spectrum_references import field, setup

# Planck exchange keyword -> dftd4 parameter set, as Planck derives it.
D4_NAME = {"b3lyp": "b3lyp", "pbe": "pbe", "mgga_x_r2scan": "r2scan"}


def d4(s, name):
    """D4 energy (Eh) and gradient (Eh/Bohr) from the dftd4 program."""
    with tempfile.TemporaryDirectory() as tmp:
        coord = pathlib.Path(tmp) / "coord"
        coord.write_text("$coord\n" + "".join(f"{x:.12f} {y:.12f} {z:.12f} {e.lower()}\n"
                                              for e, (x, y, z) in zip(s["symbols"], s["xyz"])) + "$end\n")
        out = pathlib.Path(tmp) / "d4.json"
        subprocess.run([os.environ["DFTD4_EXE"], "run", str(coord), "-i", "coord", "--func", name,
                        "--charge", str(s["charge"]), "--grad", str(pathlib.Path(tmp) / "g.txt"),
                        "--json", str(out), "--noedisp"], check=True, cwd=tmp, capture_output=True)
        data = json.loads(out.read_text())
    return data["energy"], np.array(data["gradient"]).reshape(-1, 3)


def run(path):
    s = setup(path)
    name = D4_NAME[field(path.read_text(), "exchange")]
    e_d4, g_d4 = d4(s, name)
    print(path.stem)
    print(f"  D4 alone ({name})  E = {e_d4:.14f}")
    print("  D4 gradient:", np.array2string(g_d4, precision=12, separator=", "))

    mol = gto.M(atom=list(zip(s["symbols"], s["xyz"])), unit="Bohr", verbose=0, cart=s["cart"],
                charge=s["charge"], spin=s["spin"], basis=s["basis"])
    mf = (dft.UKS if s["unrestricted"] else dft.RKS)(mol)
    mf.xc = s["xc"]
    mf.grids.atom_grid = s["grid"]
    mf.grids.prune = None
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    e_ks = mf.kernel()
    assert mf.converged, path.stem
    print(f"  PySCF KS + D4 total E = {e_ks + e_d4:.10f}")
    if s["calc"] == "gradient":
        g = mf.nuc_grad_method()
        g.grid_response = True
        total = g.kernel() + g_d4
        print("  PySCF KS + D4 gradient:", np.array2string(total, precision=10, separator=", "))
        print(f"  max |gradient| = {np.abs(total).max():.3e}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(pathlib.Path(arg))
