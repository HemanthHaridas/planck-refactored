"""Gaussian .cube file parser returning metadata + Float32 volumetric grid bytes."""

from __future__ import annotations

import array
from pathlib import Path
from typing import Any

from ..chemistry import BOHR_TO_ANGSTROM


def read_cube(path: str | Path) -> tuple[dict[str, Any], bytes]:
    """Parse a Gaussian .cube file.

    Returns (metadata_dict, float32_little_endian_bytes) where grid values are
    ordered (ix, iy, iz) with iz varying fastest, matching standard cube layout.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        title = f.readline().strip()
        comment = f.readline().strip()

        parts = f.readline().split()
        raw_natoms = int(parts[0])
        has_dset_ids = raw_natoms < 0
        natoms = abs(raw_natoms)
        origin_bohr = [float(parts[1]), float(parts[2]), float(parts[3])]

        dims: list[int] = []
        axes_bohr: list[list[float]] = []
        for _ in range(3):
            ap = f.readline().split()
            n_pts = int(ap[0])
            scale = 1.0 if n_pts > 0 else (1.0 / BOHR_TO_ANGSTROM)
            dims.append(abs(n_pts))
            axes_bohr.append([float(ap[1]) * scale, float(ap[2]) * scale, float(ap[3]) * scale])

        atomic_numbers: list[int] = []
        coords_bohr: list[list[float]] = []
        for _ in range(natoms):
            ap = f.readline().split()
            atomic_numbers.append(int(ap[0]))
            coords_bohr.append([float(ap[2]), float(ap[3]), float(ap[4])])

        if has_dset_ids:
            # Skip optional orbital/dataset ID header line(s)
            id_tokens = f.readline().split()
            n_ids = int(id_tokens[0]) if id_tokens else 0
            read_ids = len(id_tokens) - 1
            while read_ids < n_ids:
                more = f.readline().split()
                if not more:
                    break
                read_ids += len(more)

        raw_values = [float(tok) for tok in f.read().split()]

    nx, ny, nz = dims
    expected = nx * ny * nz
    if len(raw_values) < expected:
        raise ValueError(f"Cube file {p} truncated: got {len(raw_values)} values, expected {expected}")
    if len(raw_values) > expected:
        raw_values = raw_values[:expected]

    vmin = min(raw_values) if raw_values else 0.0
    vmax = max(raw_values) if raw_values else 0.0

    arr = array.array("f", raw_values)
    if arr.itemsize != 4:
        raise RuntimeError("Platform float array is not 32-bit")

    meta = {
        "name": p.name,
        "path": str(p),
        "title": title,
        "comment": comment,
        "dims": [nx, ny, nz],
        "origin_ang": [v * BOHR_TO_ANGSTROM for v in origin_bohr],
        "axes_ang": [[c * BOHR_TO_ANGSTROM for c in ax] for ax in axes_bohr],
        "atomic_numbers": atomic_numbers,
        "coordinates_ang": [[c * BOHR_TO_ANGSTROM for c in xyz] for xyz in coords_bohr],
        "min": vmin,
        "max": vmax,
        "signed": vmin < -1e-6 and vmax > 1e-6,
    }
    return meta, arr.tobytes()
