"""Reference D3 Hessian block for the analytic KS+D3 Hessian (Open Work item 12a).

The block Planck adds is central differences of its analytic D3 gradient
(DFT::Dispersion::hessian). Two references, written as the 3N x 3N block
(Eh/Bohr^2, atom-major) for analytic_hessian_references.py --add-hessian:

- default: simple-dftd3's analytical Hessian (dftd3_get_dispersion_hessian)
  through pyscf-dispersion 1.7.0, a separate build and version from Planck's.
  Its macOS arm64 wheel is the one built by pyscf/dispersion#14 (until it is
  on PyPI: `gh run download 46216849673 -R HemanthHaridas/dispersion -n
  wheel-arm64`, then `pip install pyscf==2.15.0 <wheel>` in its own venv, not
  tests/pyscf/.venv, because `import pyscf` loads pyscf-dispersion eagerly).
- --energy-fd: second differences of the D3 *energy* from planck-dft single
  points at displaced geometries (results JSON `dispersion_energy`): five-point
  on the diagonal, four-point mixed elsewhere, at --step. It never touches the
  gradient, but it shares Planck's library.

    python tests/pyscf/d3_hessian_references.py INPUT OUT.json [--energy-fd [--step 1e-3] [--build-dir build]]
"""
import argparse
import json
import pathlib
import re
import subprocess
import tempfile

import numpy as np

BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--build-dir", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parents[2] / "build")
    ap.add_argument("--step", type=float, default=1e-3, help="Bohr (--energy-fd)")
    ap.add_argument("--energy-fd", action="store_true", help="planck-dft energy differences instead of the library")
    args = ap.parse_args()
    text = args.input.read_text()
    if not args.energy_fd:
        return library_hessian(text, args.out)
    assert re.search(r"^\s*coord_units\s+angstrom", text, re.M), "the script writes Angstrom coordinates"
    head, rest = text.split("%begin_coords")
    block = rest.split("%end_coords")[0].strip().splitlines()
    atoms = [line.split()[0] for line in block[2:]]
    x0 = np.array([[float(v) for v in line.split()[1:4]] for line in block[2:]]) / BOHR_ANGSTROM
    head = re.sub(r"^(\s*calculation\s+)\S+", r"\1energy", head, flags=re.M)
    head = re.sub(r"^\s*hessian\s+\S+\n", "", head, flags=re.M)
    h, n3 = args.step, x0.size
    exe = str(args.build_dir / "planck-dft")
    cache = {}

    def energy(disp):
        key = tuple(sorted(disp.items()))
        if key not in cache:
            x = x0.copy()
            for j, k in disp.items():
                x.flat[j] += k * h
            coords = "\n".join(f"{a} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}" for a, r in zip(atoms, x * BOHR_ANGSTROM))
            with tempfile.TemporaryDirectory() as tmp:
                inp = pathlib.Path(tmp) / "d.hfinp"
                inp.write_text(head + "%begin_coords\n" + "\n".join(block[:2]) + "\n" + coords + "\n%end_coords\n")
                out = pathlib.Path(tmp) / "d.json"
                subprocess.run([exe, str(inp), "--json", str(out)], cwd=tmp, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
                cache[key] = json.loads(out.read_text())["dispersion_energy"]
        return cache[key]

    H = np.zeros((n3, n3))
    e0 = energy({})
    for i in range(n3):
        e = [energy({i: k}) for k in (-2, -1, 1, 2)]
        H[i, i] = (-e[0] + 16 * e[1] - 30 * e0 + 16 * e[2] - e[3]) / (12 * h * h)
        for j in range(i + 1, n3):
            H[i, j] = H[j, i] = (energy({i: 1, j: 1}) - energy({i: 1, j: -1}) - energy({i: -1, j: 1})
                                 + energy({i: -1, j: -1})) / (4 * h * h)
    print(f"E_D3 = {e0:.14f} Eh; max |H| = {np.abs(H).max():.3e} Eh/Bohr^2; {len(cache)} single points")
    args.out.write_text(json.dumps(H.tolist()))


def library_hessian(text, out):
    from pyscf import gto
    from pyscf.dispersion import dftd3

    field = lambda key: re.search(rf"^\s*{key}\s+(\S+)", text, re.M).group(1)  # noqa: E731
    exchange, variant = field("exchange"), field("dispersion")
    if variant.startswith("d4"):
        raise SystemExit("D4: use --energy-fd (this script calls the D3 interface)")
    coords = text.split("%begin_coords")[1].split("%end_coords")[0].strip().splitlines()
    charge, mult = map(int, coords[1].split())
    mol = gto.M(atom="\n".join(coords[2:]), unit=BOHR_ANGSTROM, basis="sto-3g", verbose=0,
                charge=charge, spin=mult - 1)
    version, atm = variant.replace("-atm", ""), variant.endswith("-atm")
    r = dftd3.DFTD3Dispersion(mol, xc=exchange, version=version, atm=atm).get_hessian()
    H = np.array(r["hessian"])
    print(f"E_D3 = {float(r['energy']):.14f} Eh; max |H| = {np.abs(H).max():.3e} Eh/Bohr^2 (simple-dftd3, analytical)")
    out.write_text(json.dumps(H.tolist()))


if __name__ == "__main__":
    main()
