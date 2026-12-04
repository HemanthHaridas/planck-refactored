"""Meta-GGA references (docs/META_GGA_SCOPE.md steps 1-2): energies, and for
a `calculation gradient` input the analytic gradient with grid response, and
for `geomoptfreq` the geometric_solver optimum (gau_tight) and the harmonic
frequencies of PySCF's analytic Hessian at it, with Planck's atomic masses.
Response inputs (step 3) also print: TDDFT/TDA roots (`calculation tddft`,
lr_method / lr_spin / lr_nstates), the lowest stability eigenvalues
(`stability_check`, Planck's A + B convention), and the polarizability
(`polarizability`, static or at `laser_wavelength`) from pyscf-properties.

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
    mf.max_cycle = 200  # the inputs' max_cycles; PySCF's 50 stalls on the C1 VV10 cation
    mf.kernel()
    assert mf.converged
    if s["calc"] == "geomoptfreq":
        return geomopt_freq(mf, s)
    response(mf, path.read_text(), s)
    if s["calc"] != "gradient":
        return mf.e_tot, None
    g = mf.nuc_grad_method()
    g.grid_response = True
    return mf.e_tot, g.kernel()


HARTREE_TO_EV = 27.211386245988


def lowest(hop, hdiag, nroots=4):
    import numpy as np
    from pyscf import lib
    x0 = np.zeros((nroots, hdiag.size))
    for k, i in enumerate(np.argsort(hdiag)[:nroots]):
        x0[k, i] = 1.0
    e, _ = lib.davidson(hop, x0, lambda dx, e, x0: dx / (hdiag - e + 1e-8), nroots=nroots, tol=1e-12, max_cycle=200)
    return min(e)


def response(mf, text, s):
    import warnings
    warnings.filterwarnings("ignore", message="Module .* is under testing")
    if s["calc"] == "tddft":
        method = field(text, "lr_method") or "casida"
        spin = field(text, "lr_spin") or "singlet"
        nstates = int(field(text, "lr_nstates") or 5)
        td = mf.TDA() if method == "tda" else mf.TDDFT()
        if spin == "triplet":
            td.singlet = False
        td.nstates, td.conv_tol = nstates, 1e-9
        td.kernel()
        print("  roots (eV): " + "  ".join(f"{e * HARTREE_TO_EV:.6f}" for e in td.e))
    if field(text, "stability_check") == ".true.":
        from pyscf.scf import stability
        from pyscf.soscf import newton_ah
        if not s["unrestricted"]:
            _, hop, hdiag = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
            print(f"  RKS -> RKS  (singlet) {lowest(hop, hdiag) / 2:+.7f}")
            _, _, hop, hdiag = stability._gen_hop_rhf_external(mf)
            print(f"  RKS -> UKS  (triplet) {lowest(hop, hdiag):+.7f}")
        else:
            _, hop, hdiag = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ)
            print(f"  UKS -> UKS            {lowest(hop, hdiag):+.7f}")
    if s["raman"]:
        from vibrational_spectrum_references import alpha_of
        from pyscf.prop import polarizability
        a = alpha_of(mf, polarizability.uks if s["unrestricted"] else polarizability.rks, s)
        import numpy as np
        iso = np.trace(a) / 3.0
        aniso = np.sqrt(0.5 * ((a[0, 0] - a[1, 1]) ** 2 + (a[1, 1] - a[2, 2]) ** 2 + (a[2, 2] - a[0, 0]) ** 2 +
                               6.0 * (a[0, 1] ** 2 + a[1, 2] ** 2 + a[0, 2] ** 2)))
        print(f"  alpha isotropic {iso:.8f}  anisotropy {aniso:.8f}")


MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}  # src/lookup/elements.cpp


def geomopt_freq(mf, s):
    import numpy as np
    from pyscf.geomopt.geometric_solver import optimize
    from pyscf.hessian import thermo
    mol_eq = optimize(mf, convergence_set="gau_tight", maxsteps=100)
    mf_eq = mf.__class__(mol_eq)
    mf_eq.xc, mf_eq.conv_tol, mf_eq.conv_tol_grad = mf.xc, 1e-12, 1e-9
    mf_eq.grids.level = mf.grids.level
    mf_eq.kernel()
    assert mf_eq.converged
    mass = np.array([MASS[sym] for sym in s["symbols"]])
    freqs = thermo.harmonic_analysis(mol_eq, mf_eq.Hessian().kernel(), mass=mass)["freq_wavenumber"]
    print(f"  E_opt = {mf_eq.e_tot:.10f}")
    print("  freqs (cm^-1): " + "  ".join(f"{f:.2f}" for f in sorted(np.asarray(freqs).real)))
    return mf_eq.e_tot, None


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        e, grad = energy(pathlib.Path(arg))
        print(f"{pathlib.Path(arg).stem}: E = {e:.10f}")
        if grad is not None:
            for i, row in enumerate(grad):
                print(f"  Atom {i + 1}: {row[0]:15.10f} {row[1]:15.10f} {row[2]:15.10f}")
