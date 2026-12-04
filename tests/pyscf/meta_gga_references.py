"""Meta-GGA references (docs/META_GGA_SCOPE.md steps 1-2): energies, and for
a `calculation gradient` input the analytic gradient with grid response.

PySCF RKS/UKS energies with the input's functional, Planck's GBS and CODATA
2018 Bohr, symmetry off, on Planck's unpruned grid (grid_radial_points x
grid_angular_points), or on the input's default-policy grid (PySCF's level
grid, point for point). Run a GGA control through the same inputs first: its
difference to Planck is the grid floor that sets the meta-GGA tolerance.
  tests/pyscf/.venv/bin/python tests/pyscf/meta_gga_references.py INPUT ...
"""
import pathlib
import sys

from pyscf import dft, gto

from input_utils import grid_level
from vibrational_spectrum_references import field, setup


def energy(path):
    s = setup(path)
    mol = gto.M(atom=list(zip(s["symbols"], s["xyz"])), unit="Bohr", verbose=0, cart=s["cart"],
                charge=s["charge"], spin=s["spin"], basis=s["basis"])
    mf = (dft.UKS if s["unrestricted"] else dft.RKS)(mol)
    # A combined XC functional (hyb_mgga_xc_*) ignores the correlation slot,
    # as Planck does.
    exchange = s["xc"].split(",")[0]
    mf.xc = exchange if "_xc_" in exchange else s["xc"]
    if s["grid"]:
        mf.grids.atom_grid = s["grid"]
        mf.grids.prune = None
    else:
        # Planck's default policy pyscf-nwchem-2.13@<preset> is PySCF's
        # level grid with its default (NWChem) pruning, point for point.
        mf.grids.level = grid_level(field(path.read_text(), "grid"))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    if s["calc"] != "gradient":
        return mf.e_tot, None
    g = mf.nuc_grad_method()
    g.grid_response = True
    return mf.e_tot, g.kernel()


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        e, grad = energy(pathlib.Path(arg))
        print(f"{pathlib.Path(arg).stem}: E = {e:.10f}")
        if grad is not None:
            for i, row in enumerate(grad):
                print(f"  Atom {i + 1}: {row[0]:15.10f} {row[1]:15.10f} {row[2]:15.10f}")
