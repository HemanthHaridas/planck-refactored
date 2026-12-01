"""Static polarizability references (docs/IR_RAMAN_SPECTRA.md steps 2-3).

pyscf.prop.polarizability (pyscf-properties 0.1.0) on each
tests/inputs/regression/finite_field/*.hfinp input: Planck's GBS, its
CODATA 2018 Bohr, cart following basis_type, symmetry off (the input frame,
as Planck's finite-field runs use). DFT on an unpruned 150 x 590 grid.
Prints the tensor and the isotropic mean in a.u.
  tests/pyscf/.venv/bin/python tests/pyscf/polarizability_references.py [name-filter]
"""
import pathlib
import re
import sys
import warnings

from pyscf import dft, gto, scf
from pyscf.gto.basis import parse_gaussian

warnings.filterwarnings("ignore", message="Module .* is under testing")
from pyscf.prop import polarizability  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)


def field(text, key):
    m = re.search(rf"^\s*{key}\s+(\S+)", text, re.M)
    return m.group(1) if m else None


def run(path):
    text = path.read_text()
    basis, scf_type, exchange = field(text, "basis"), field(text, "scf_type"), field(text, "exchange")
    coords = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, mult = map(int, coords[1].split())
    gbs = str(ROOT / "basis-sets" / basis)
    elements = {line.split()[0] for line in coords[2:]}
    mol = gto.M(atom="\n".join(coords[2:]), unit=BOHR_ANGSTROM, verbose=0,
                cart=field(text, "basis_type") != "spherical", charge=charge, spin=mult - 1,
                basis={e: parse_gaussian.load(gbs, e) for e in elements})
    unrestricted = scf_type == "uhf"
    if exchange:
        mf = (dft.UKS if unrestricted else dft.RKS)(mol)
        # Planck takes exchange and correlation separately; combined
        # functionals ignore the correlation slot (CLAUDE.md, Hybrid XC).
        combined = {"b3lyp": "b3lyp", "pbe0": "pbe0", "hse06": "hse06",
                    "hyb_gga_xc_cam_b3lyp": "camb3lyp"}
        mf.xc = combined.get(exchange) or f"{exchange},{field(text, 'correlation')}"
        mf.grids.atom_grid = (150, 590)
        mf.grids.prune = None
        module = polarizability.uks if unrestricted else polarizability.rks
    else:
        mf = (scf.UHF if unrestricted else scf.RHF)(mol)
        module = polarizability.uhf if unrestricted else polarizability.rhf
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    alpha = module.Polarizability(mf).polarizability()
    print(f"{path.stem}: E = {mf.e_tot:.10f}")
    for row in alpha:
        print("  " + " ".join(f"{v:16.8f}" for v in row))
    print(f"  isotropic {alpha.trace() / 3.0:.8f}")


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    for path in sorted((ROOT / "tests/inputs/regression/finite_field").glob("*.hfinp")):
        if pattern in path.stem and "rejected" not in path.stem and not path.stem.endswith("_polarizability"):
            run(path)


if __name__ == "__main__":
    main()
