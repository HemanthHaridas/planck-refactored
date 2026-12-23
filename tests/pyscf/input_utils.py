from __future__ import annotations

from pathlib import Path
from typing import Any

from pyscf import gto
from pyscf.gto.basis import parse_gaussian


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {".true.", "true", "yes", "1"}


def parse_input_file(path: Path) -> dict[str, Any]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower.startswith("%begin_"):
            current = lower[len("%begin_") :]
            sections[current] = []
            continue
        if lower.startswith("%end_"):
            current = None
            continue
        if current is not None:
            sections[current].append(stripped)

    parsed: dict[str, Any] = {}
    for name in ("control", "scf", "geom", "dft"):
        values: dict[str, str] = {}
        for entry in sections.get(name, []):
            parts = entry.split()
            if parts:
                values[parts[0].lower()] = " ".join(parts[1:])
        parsed[name] = values

    coords_lines = sections.get("coords", [])
    if len(coords_lines) < 2:
        raise ValueError(f"{path} is missing a valid coords section")
    natoms = int(coords_lines[0].split()[0])
    charge, multiplicity = (int(x) for x in coords_lines[1].split()[:2])
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for entry in coords_lines[2 : 2 + natoms]:
        symbol, x, y, z = entry.split()[:4]
        atoms.append((symbol, (float(x), float(y), float(z))))
    parsed["coords"] = {
        "natoms": natoms,
        "charge": charge,
        "multiplicity": multiplicity,
        "atoms": atoms,
    }
    return parsed


BASIS_DIR = Path(__file__).resolve().parents[2] / "basis-sets"
BOHR_ANGSTROM = 0.529177210903  # Planck's CODATA 2018 (src/base/tables.h)


def planck_basis_file(name: str) -> Path:
    # Planck matches basis file names case-insensitively.
    for path in BASIS_DIR.iterdir():
        if path.name.lower() == name.lower():
            return path
    raise FileNotFoundError(f"no basis file '{name}' in {BASIS_DIR}")


def build_molecule(spec: dict[str, Any]) -> gto.Mole:
    # Planck's own GBS and CODATA 2018 Bohr: PySCF's built-in basis sets and
    # Bohr constant leave 1e-8-scale offsets that look like Planck defects.
    control = spec["control"]
    geom = spec["geom"]
    coords = spec["coords"]
    gbs = str(planck_basis_file(control["basis"]))

    mol = gto.Mole()
    mol.atom = "\n".join(
        f"{symbol} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}"
        for symbol, xyz in coords["atoms"]
    )
    mol.basis = {symbol: parse_gaussian.load(gbs, symbol) for symbol, _ in coords["atoms"]}
    # ECP blocks from the same GBS file; PySCF's Gaussian94 reader skips them,
    # and a missing ECP gives an all-electron atom with the wrong core.
    from def2_ecp_references import load_ecp  # noqa: E402 (sibling module)
    ecp = {symbol: load_ecp(gbs, symbol) for symbol, _ in coords["atoms"]}
    mol.ecp = {symbol: v for symbol, v in ecp.items() if v}
    mol.charge = coords["charge"]
    mol.spin = coords["multiplicity"] - 1
    mol.cart = control.get("basis_type", "cartesian").lower() == "cartesian"
    mol.symmetry = parse_bool(geom.get("use_symm", ".false."))
    mol.unit = "Bohr" if geom.get("coord_units", "angstrom").lower() == "bohr" else BOHR_ANGSTROM
    mol.verbose = 0
    mol.build()
    return mol


def pyscf_xc(dft_section: dict[str, str]) -> tuple[str, float]:
    """Planck's exchange/correlation pair as (PySCF xc string, PT2 scale).

    Combined functionals ignore Planck's correlation slot (CLAUDE.md, Hybrid
    XC); a libxc XC id names the combined functional directly."""
    exchange = dft_section["exchange"].strip().lower()
    correlation = dft_section.get("correlation", "").strip().lower()
    combined = {"b3lyp": "b3lyp", "pbe0": "pbe0", "pbeh": "pbe0", "hse06": "hse06",
                "hyb_gga_xc_cam_b3lyp": "camb3lyp", "hyb_gga_xc_wb97x": "wb97x",
                "hyb_gga_xc_hjs_pbe": "hyb_gga_xc_hjs_pbe"}
    if exchange == "b2plyp":
        return "0.53*HF + 0.47*B88, 0.73*LYP", 0.27
    if exchange in combined:
        return combined[exchange], 0.0
    exchange = {"lda": "slater"}.get(exchange, exchange)
    correlation = {"vwn": "vwn5"}.get(correlation, correlation)
    return f"{exchange},{correlation}", 0.0


def grid_level(name: str | None) -> int:
    # Planck's presets are PySCF levels 1/3/5/7 (RAD_GRIDS in src/dft/base/radial.h);
    # with grid_policy pyscf-nwchem-2.13 (the default) the two grids are
    # point-for-point equal. None is Planck's default quality, fine.
    if name is None:
        name = "fine"
    return {
        "coarse": 1,
        "normal": 3,
        "fine": 5,
        "ultrafine": 7,
    }[name.lower()]
