"""Pure-Python binary reader for Planck .hfchk checkpoint files (versions 1–9).

Mirrors src/io/checkpoint.h and tools/chkdump.cpp without any third-party deps.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

_MAGIC = b"PLNKCHK\x00"


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes from checkpoint (got {len(buf)})")
    return buf


def _read_matrix(f, *, read_values: bool = False) -> dict[str, Any]:
    rows, cols = struct.unpack("<qq", _read_exact(f, 16))
    count = rows * cols
    byte_len = count * 8
    if read_values:
        values = list(struct.unpack(f"<{count}d", _read_exact(f, byte_len))) if count else []
        return {"rows": rows, "cols": cols, "values": values}
    f.seek(byte_len, 1)
    return {"rows": rows, "cols": cols}


def read_hfchk(path: str | Path) -> dict[str, Any]:
    """Read metadata, geometry, MO energies, and orbital inventory from .hfchk."""
    p = Path(path)
    with p.open("rb") as f:
        magic = _read_exact(f, 8)
        if magic != _MAGIC:
            raise ValueError(f"Not a Planck checkpoint file (bad magic {magic!r})")

        (version,) = struct.unpack("<I", _read_exact(f, 4))
        (nbasis,) = struct.unpack("<Q", _read_exact(f, 8))
        is_uhf, is_converged = struct.unpack("<BB", _read_exact(f, 2))
        (last_iter,) = struct.unpack("<I", _read_exact(f, 4))
        total_energy, nuclear_repulsion = struct.unpack("<dd", _read_exact(f, 16))
        (natoms,) = struct.unpack("<Q", _read_exact(f, 8))
        charge, multiplicity = struct.unpack("<iI", _read_exact(f, 8))

        atomic_numbers = list(struct.unpack(f"<{natoms}i", _read_exact(f, natoms * 4)))
        if version >= 8:
            ecp_core_electrons = list(struct.unpack(f"<{natoms}i", _read_exact(f, natoms * 4)))
        else:
            ecp_core_electrons = [0] * natoms

        raw_coords = struct.unpack(f"<{natoms * 3}d", _read_exact(f, natoms * 3 * 8))
        coordinates_bohr = [
            [raw_coords[3 * i], raw_coords[3 * i + 1], raw_coords[3 * i + 2]]
            for i in range(natoms)
        ]

        (basis_len,) = struct.unpack("<I", _read_exact(f, 4))
        basis_name = _read_exact(f, basis_len).decode("utf-8", errors="replace")

        basis_type = "cartesian"
        if version >= 7:
            (btype_byte,) = struct.unpack("<B", _read_exact(f, 1))
            basis_type = "spherical" if btype_byte == 1 else "cartesian"

        (has_opt_coords,) = struct.unpack("<B", _read_exact(f, 1))

        # One-electron matrices: overlap, hcore
        _read_matrix(f, read_values=False)  # overlap
        _read_matrix(f, read_values=False)  # hcore

        # Alpha channel: density, fock, mo_energies, mo_coefficients
        _read_matrix(f, read_values=False)  # density
        _read_matrix(f, read_values=False)  # fock
        mo_alpha_mat = _read_matrix(f, read_values=True)
        mo_energies_alpha = mo_alpha_mat["values"]
        _read_matrix(f, read_values=False)  # mo_coefficients

        mo_energies_beta: list[float] | None = None
        if is_uhf:
            _read_matrix(f, read_values=False)
            _read_matrix(f, read_values=False)
            mo_beta_mat = _read_matrix(f, read_values=True)
            mo_energies_beta = mo_beta_mat["values"]
            _read_matrix(f, read_values=False)

        has_casscf_mos = False
        has_basis_shells = False
        nshells = 0
        casscf_active_occs: list[float] = []
        casscf_active_start: int | None = None
        casscf_active_count: int | None = None
        natural_orbitals: dict[str, Any] | None = None

        # Version 3+: CASSCF MOs
        if version >= 3:
            flag_bytes = f.read(1)
            if flag_bytes:
                has_casscf_mos = bool(flag_bytes[0])
                if has_casscf_mos:
                    _read_matrix(f, read_values=False)

        # Version 4+: Basis shells (required for cube generation via chkdump)
        if version >= 4:
            flag_bytes = f.read(1)
            if flag_bytes:
                has_basis_shells = bool(flag_bytes[0])
                if has_basis_shells:
                    (nshells,) = struct.unpack("<Q", _read_exact(f, 8))
                    for _ in range(nshells):
                        _shell_type, nprim = struct.unpack("<iI", _read_exact(f, 8))
                        f.seek(24 + nprim * 24, 1)  # center(3d) + alpha + coeff + norm
                    (nbf,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(nbf * (8 + 12 + 8), 1)  # shell_idx(Q) + lx,ly,lz(3i) + norm(d)

        # Version 5+: CASSCF active natural occupations
        if version >= 5:
            flag_bytes = f.read(1)
            if flag_bytes and flag_bytes[0]:
                casscf_active_occs = _read_matrix(f, read_values=True)["values"]

        # Version 6+: CASSCF active orbital range
        if version >= 6:
            flag_bytes = f.read(1)
            if flag_bytes and flag_bytes[0]:
                casscf_active_start, casscf_active_count = struct.unpack("<ii", _read_exact(f, 8))

        # Version 9+: Correlated natural orbitals
        if version >= 9:
            flag_bytes = f.read(1)
            if flag_bytes and flag_bytes[0]:
                (lbl_len,) = struct.unpack("<I", _read_exact(f, 4))
                label = _read_exact(f, lbl_len).decode("utf-8", errors="replace")
                _read_matrix(f, read_values=False)  # C_nat
                nat_occs = _read_matrix(f, read_values=True)["values"]
                natural_orbitals = {
                    "label": label,
                    "occupations": nat_occs,
                    "count": len(nat_occs),
                }

        # Electron count (accounting for ECP cores and charge)
        valence_z = sum(atomic_numbers) - sum(ecp_core_electrons)
        n_electrons = valence_z - charge
        n_unpaired = max(0, int(multiplicity) - 1)
        n_alpha = (n_electrons + n_unpaired) // 2
        n_beta = (n_electrons - n_unpaired) // 2

        return {
            "path": str(p),
            "version": version,
            "nbasis": nbasis,
            "is_uhf": bool(is_uhf),
            "is_converged": bool(is_converged),
            "last_iter": last_iter,
            "total_energy": total_energy,
            "nuclear_repulsion": nuclear_repulsion,
            "natoms": natoms,
            "charge": charge,
            "multiplicity": int(multiplicity),
            "n_electrons": n_electrons,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
            "atomic_numbers": atomic_numbers,
            "ecp_core_electrons": ecp_core_electrons,
            "coordinates_bohr": coordinates_bohr,
            "basis": basis_name,
            "basis_type": basis_type,
            "has_opt_coords": bool(has_opt_coords),
            "mo_energies_alpha": mo_energies_alpha,
            "mo_energies_beta": mo_energies_beta,
            "has_casscf_mos": has_casscf_mos,
            "has_basis_shells": has_basis_shells,
            "nshells": nshells,
            "casscf_active_occs": casscf_active_occs,
            "casscf_active_start": casscf_active_start,
            "casscf_active_count": casscf_active_count,
            "natural_orbitals": natural_orbitals,
        }
