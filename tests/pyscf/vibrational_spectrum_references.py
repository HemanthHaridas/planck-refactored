"""IR intensities and Raman activities (docs/IR_RAMAN_SPECTRA.md steps 4-5).

PySCF has no IR or Raman module, so this builds the reference the way Planck
does, from PySCF quantities at the same displaced geometries: central
differences (h = 5e-3 Bohr, Planck's _hessian_step) of PySCF's analytic
gradient (with grid response for KS), its dipole (origin 0, a.u.) and, for
`raman .true.` inputs, pyscf.prop.polarizability's static α. Then the same
double-harmonic analysis: mass-weighted Hessian with Planck's masses
(src/lookup/elements.cpp), Eckart translations and rotations projected out,
dp/dQ = dp/dx · L / √m, IR = N_A e² / (12 ε₀ c² amu) |dμ/dQ|² in km/mol,
Raman activity 45a'² + 7γ'² in Å⁴/amu and the depolarization ratio
3γ'² / (45a'² + 4γ'²). Planck's GBS and CODATA 2018 Bohr; symmetry off (the
input frame, as the gated inputs use); KS on Planck's grid (unpruned when the
input sets grid_radial_points / grid_angular_points); RI-JK inputs through
density_fit with the input's fitting set. ROHF inputs: PySCF's analytic ROHF
gradient and dipole, and α from the common-orbital ROHF response of
tests/pyscf/rohf_dynamic_response_prototype.py (PySCF has no ROHF α; the
prototype's static limit equals a finite field of PySCF's ROHF dipole, and
its α(ω) the determinant-space response; docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md).

With laser_wavelength (nm): α at ω = 1e7/λ cm⁻¹ from polarizability_with_freq
(step 6), and for a frequency run the Stokes cross-section
(2π)⁴/45 (ν̃₀ − ν̃)⁴ h/(8π² c ν̃) S / (1 − e^(−hcν̃/kT)), cgs, 298.15 K, in
1e-30 cm²/sr. A `calculation energy` input with `polarizability .true.`
prints α (static or at ω) only.
  tests/pyscf/.venv/bin/python tests/pyscf/vibrational_spectrum_references.py INPUT ...
"""
import pathlib
import re
import sys
import warnings

import numpy as np
from pyscf import dft, gto, scf

warnings.filterwarnings("ignore", message="Module .* is under testing")
from pyscf.gto.basis import parse_gaussian  # noqa: E402
from input_utils import grid_level  # noqa: E402
from pyscf.prop import polarizability  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)
H_STEP = 5e-3  # Bohr, Planck's Calculator::_hessian_step
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998}  # src/lookup/elements.cpp
N_A, E, EPS0, C, AMU = 6.02214076e23, 1.602176634e-19, 8.8541878128e-12, 299792458.0, 1.66053906660e-27
IR_KM_MOL = N_A * E * E / (12.0 * EPS0 * C * C * AMU) / 1000.0
HESSIAN_TO_WAVENUMBER = 5140.487  # src/freq/hessian.cpp
CM_INV_TO_HARTREE = 4.556335252912e-6
COMBINED = {"b3lyp": "b3lyp", "pbe0": "pbe0", "hse06": "hse06", "hyb_gga_xc_cam_b3lyp": "camb3lyp"}


def field(text, key):
    m = re.search(rf"^\s*{key}\s+(\S+)", text, re.M)
    return m.group(1) if m else None


def setup(path):
    text = path.read_text()
    coords = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, mult = map(int, coords[1].split())
    symbols = [line.split()[0] for line in coords[2:]]
    xyz = np.array([[float(v) for v in line.split()[1:4]] for line in coords[2:]]) / BOHR_ANGSTROM
    gbs = str(ROOT / "basis-sets" / field(text, "basis"))
    basis = {e: parse_gaussian.load(gbs, e) for e in set(symbols)}
    cart = field(text, "basis_type") != "spherical"
    exchange = field(text, "exchange")
    xc = (COMBINED.get(exchange) or f"{exchange},{field(text, 'correlation')}") if exchange else None
    grid = (field(text, "grid_radial_points"), field(text, "grid_angular_points"))
    lam = field(text, "laser_wavelength")
    aux = field(text, "mp2_ri_basis") if field(text, "scf_ri_jk") == ".true." else None
    return dict(lam=float(lam) if lam else 0.0,
                omega=1.0e7 / float(lam) * CM_INV_TO_HARTREE if lam else 0.0,
                aux={e: parse_gaussian.load(str(ROOT / "basis-sets" / aux), e) for e in set(symbols)} if aux else None,
                calc=field(text, "calculation"),symbols=symbols, xyz=xyz, basis=basis, cart=cart, charge=charge, spin=mult - 1,
                unrestricted=field(text, "scf_type") == "uhf", xc=xc,
                rohf=field(text, "scf_type") == "rohf",
                grid=tuple(map(int, grid)) if all(grid) else None,
                level=grid_level(field(text, "grid")),
                raman=field(text, "raman") == ".true." or field(text, "polarizability") == ".true.")


def evaluate(s, xyz, dm0=None):
    mol = gto.M(atom=list(zip(s["symbols"], xyz)), unit="Bohr", verbose=0, cart=s["cart"],
                charge=s["charge"], spin=s["spin"], basis=s["basis"])
    if s["xc"]:
        mf = (dft.UKS if s["unrestricted"] else dft.RKS)(mol)
        mf.xc = s["xc"]
        if s["grid"]:
            mf.grids.atom_grid = s["grid"]
            mf.grids.prune = None
        else:
            # Planck's default policy pyscf-nwchem-2.13@<preset> is PySCF's level
            # grid with its default pruning, point for point.
            mf.grids.level = s["level"]
        module = polarizability.uks if s["unrestricted"] else polarizability.rks
    elif s["rohf"]:
        mf = scf.ROHF(mol)
        module = "rohf"
    else:
        mf = (scf.UHF if s["unrestricted"] else scf.RHF)(mol)
        module = polarizability.uhf if s["unrestricted"] else polarizability.rhf
    if s["aux"]:
        mf = mf.density_fit(auxbasis=s["aux"])
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel(dm0=dm0)
    assert mf.converged
    if s["calc"] == "energy":
        return None, alpha_of(mf, module, s), None, mf.e_tot
    g = mf.nuc_grad_method()
    if s["xc"]:
        g.grid_response = True
    grad = g.kernel()
    props = list(mf.dip_moment(unit="AU", verbose=0))
    if s["raman"]:
        a = alpha_of(mf, module, s)
        props += [a[0, 0], a[0, 1], a[0, 2], a[1, 1], a[1, 2], a[2, 2]]
    return grad.ravel(), np.array(props), mf.make_rdm1(), mf.e_tot


def alpha_of(mf, module, s):
    if module == "rohf":
        from rohf_dynamic_response_prototype import CommonOrbitalResponse
        return CommonOrbitalResponse(mf.mol, mf, tol=1e-11).build().alpha(s["omega"])
    pol = module.Polarizability(mf)
    pol.max_cycle_cphf = 200
    pol.conv_tol = 1e-11
    a = pol.polarizability_with_freq(freq=s["omega"]) if s["omega"] > 0 else pol.polarizability()
    return 0.5 * (a + a.T)


def eckart_vib_basis(xyz, m):
    sq = np.sqrt(m)
    com = (m[:, None] * xyz).sum(0) / m.sum()
    D = np.zeros((3 * len(m), 6))
    for a, (s, r) in enumerate(zip(sq, xyz - com)):
        i = 3 * a
        D[i:i + 3, 0:3] = s * np.eye(3)
        D[i:i + 3, 3] = s * np.array([0.0, -r[2], r[1]])
        D[i:i + 3, 4] = s * np.array([r[2], 0.0, -r[0]])
        D[i:i + 3, 5] = s * np.array([-r[1], r[0], 0.0])
    U, sv, _ = np.linalg.svd(D, full_matrices=False)
    Q_tr = U[:, sv > 1e-10 * sv[0]]
    P = np.eye(3 * len(m)) - Q_tr @ Q_tr.T
    return np.linalg.svd(P)[0][:, :3 * len(m) - Q_tr.shape[1]]


def run(path):
    s = setup(path)
    n3 = 3 * len(s["symbols"])
    if s["calc"] == "energy":
        _, a, _, e0 = evaluate(s, s["xyz"])
        iso = np.trace(a) / 3.0
        aniso = np.sqrt(0.5 * ((a[0, 0] - a[1, 1]) ** 2 + (a[1, 1] - a[2, 2]) ** 2 + (a[2, 2] - a[0, 0]) ** 2
                               + 6.0 * (a[0, 1] ** 2 + a[1, 2] ** 2 + a[0, 2] ** 2)))
        print(f"{path.stem}: E = {e0:.10f}  omega = {s['omega']:.6f} a.u.")
        for row in a:
            print("  " + " ".join(f"{v:16.8f}" for v in row))
        print(f"  isotropic {iso:.8f}  anisotropy {aniso:.8f}")
        return
    _, _, dm0, e0 = evaluate(s, s["xyz"])
    H = np.zeros((n3, n3))
    dP = None
    for j in range(n3):
        out = []
        for sign in (+1, -1):
            x = s["xyz"].copy()
            x[j // 3, j % 3] += sign * H_STEP
            out.append(evaluate(s, x, dm0))
        H[:, j] = (out[0][0] - out[1][0]) / (2 * H_STEP)
        col = (out[0][1] - out[1][1]) / (2 * H_STEP)
        dP = np.zeros((col.size, n3)) if dP is None else dP
        dP[:, j] = col
    H = 0.5 * (H + H.T)
    m = np.array([MASS[e] for e in s["symbols"]])
    mvec = np.repeat(m, 3)
    Q_vib = eckart_vib_basis(s["xyz"], m)
    w, v = np.linalg.eigh(Q_vib.T @ (H / np.sqrt(np.outer(mvec, mvec))) @ Q_vib)
    L = Q_vib @ v
    freq = np.sign(w) * HESSIAN_TO_WAVENUMBER * np.sqrt(np.abs(w))
    dPdQ = dP @ (L / np.sqrt(mvec)[:, None])
    print(f"{path.stem}: E = {e0:.10f}")
    print("  mode  freq(cm-1)       IR(km/mol)" + ("     Raman(A^4/amu)  depol" if s["raman"] else ""))
    for k in range(freq.size):
        ir = IR_KM_MOL * np.sum(dPdQ[:3, k] ** 2)
        line = f"  {k + 1:4d}  {freq[k]:10.2f}  {ir:16.6f}"
        if s["raman"]:
            xx, xy, xz, yy, yz, zz = dPdQ[3:, k]
            a = (xx + yy + zz) / 3.0
            g2 = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2 + 6.0 * (xy ** 2 + xz ** 2 + yz ** 2))
            act = (45.0 * a * a + 7.0 * g2) * BOHR_ANGSTROM ** 4
            depol = 3.0 * g2 / (45.0 * a * a + 4.0 * g2) if 45.0 * a * a + 4.0 * g2 > 0 else 0.0
            line += f"  {act:16.6f}  {depol:9.6f}"
            if s["lam"] > 0 and 0 < freq[k] < 1.0e7 / s["lam"]:
                h, c, kB, T = 6.62607015e-27, 2.99792458e10, 1.380649e-16, 298.15
                nu0, nu = 1.0e7 / s["lam"], freq[k]
                xs = ((2 * np.pi) ** 4 / 45.0 * (nu0 - nu) ** 4 * h / (8 * np.pi ** 2 * c * nu)
                      * act * 1.0e-32 / 1.66053906660e-24 / (1 - np.exp(-h * c * nu / (kB * T)))) * 1e30
                line += f"  {xs:14.6e}"
        print(line)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(pathlib.Path(p).resolve())
