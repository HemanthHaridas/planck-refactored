"""RunBundle — artifact-first aggregation of Planck outputs (.json, .hfchk, .log, .cube)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chemistry import (
    AU_TO_DEBYE,
    BOHR_TO_ANGSTROM,
    HARTREE_TO_EV,
    HC_EV_NM,
    cpk_color,
    detect_bonds,
    element_symbol,
    formula_from_z,
    sphere_radius,
    vdw_radius,
)
from .hfinp import parse_hfinp_geometry
from .parser import ParsedRun, parse_log
from .readers.hfchk import read_hfchk
from .readers.results_json import read_results_json

PLANCK_EXTENSIONS = {".json", ".hfchk", ".log", ".out", ".cube", ".xyz", ".hfinp"}


def _run_id_for_path(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


@dataclass
class RunBundle:
    """Unified view of a Planck calculation assembled from sibling artifacts."""

    run_id: str
    name: str
    root_dir: Path
    json_path: Path | None = None
    chk_path: Path | None = None
    log_path: Path | None = None
    hfinp_path: Path | None = None
    cube_paths: list[Path] = field(default_factory=list)
    xyz_path: Path | None = None

    results_json: dict[str, Any] | None = None
    chk_data: dict[str, Any] | None = None
    parsed_log: ParsedRun | None = None
    raw_log_text: str | None = None
    errors: list[str] = field(default_factory=list)

    @classmethod
    def from_path(cls, path: str | Path) -> "RunBundle":
        p = Path(path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")

        root_dir = p.parent
        stem = p.stem
        bundle = cls(run_id=_run_id_for_path(p), name=stem, root_dir=root_dir)

        ext = p.suffix.lower()
        if ext == ".json":
            bundle.json_path = p
        elif ext == ".hfchk":
            bundle.chk_path = p
        elif ext in (".log", ".out"):
            bundle.log_path = p
        elif ext == ".cube":
            bundle.cube_paths.append(p)
        elif ext == ".xyz":
            bundle.xyz_path = p
        elif ext == ".hfinp":
            bundle.hfinp_path = p
        else:
            # Treat unknown text file as log
            bundle.log_path = p

        # Auto-discover sibling artifacts sharing the same stem
        for cand_ext, attr in (
            (".json", "json_path"),
            (".hfchk", "chk_path"),
            (".log", "log_path"),
            (".out", "log_path"),
            (".hfinp", "hfinp_path"),
        ):
            if getattr(bundle, attr) is None:
                cand = root_dir / f"{stem}{cand_ext}"
                if cand.is_file():
                    setattr(bundle, attr, cand)

        # Auto-discover sibling cube files (e.g., water_mo5.cube, water_density.cube)
        if root_dir.is_dir():
            for c in sorted(root_dir.glob(f"{stem}*.cube")):
                if c not in bundle.cube_paths:
                    bundle.cube_paths.append(c)

        bundle.reload()
        return bundle

    def reload(self) -> None:
        self.errors.clear()
        self.results_json = None
        self.chk_data = None
        self.parsed_log = None
        self.raw_log_text = None

        if self.json_path and self.json_path.is_file():
            try:
                self.results_json = read_results_json(self.json_path)
            except Exception as exc:
                self.errors.append(f"json: {exc}")

        if self.chk_path and self.chk_path.is_file():
            try:
                self.chk_data = read_hfchk(self.chk_path)
            except Exception as exc:
                self.errors.append(f"hfchk: {exc}")

        if self.log_path and self.log_path.is_file():
            try:
                self.raw_log_text = self.log_path.read_text(encoding="utf-8", errors="replace")
                self.parsed_log = parse_log(self.log_path)
            except Exception as exc:
                self.errors.append(f"log: {exc}")

    def _extract_geometry(self) -> tuple[list[int], list[list[float]], list[int]]:
        """Return (atomic_numbers, coords_ang, ecp_core_electrons)."""
        ecp_cores: list[int] = []
        if self.chk_data:
            ecp_cores = list(self.chk_data.get("ecp_core_electrons") or [])

        if self.results_json and self.results_json.get("atomic_numbers") and self.results_json.get("coordinates_bohr"):
            zs = [int(z) for z in self.results_json["atomic_numbers"]]
            coords_ang = [
                [c[0] * BOHR_TO_ANGSTROM, c[1] * BOHR_TO_ANGSTROM, c[2] * BOHR_TO_ANGSTROM]
                for c in self.results_json["coordinates_bohr"]
            ]
            if not ecp_cores:
                ecp_cores = list(self.results_json.get("ecp_core_electrons") or [0] * len(zs))
            return zs, coords_ang, ecp_cores

        if self.chk_data:
            zs = [int(z) for z in self.chk_data["atomic_numbers"]]
            coords_ang = [
                [c[0] * BOHR_TO_ANGSTROM, c[1] * BOHR_TO_ANGSTROM, c[2] * BOHR_TO_ANGSTROM]
                for c in self.chk_data["coordinates_bohr"]
            ]
            return zs, coords_ang, ecp_cores or [0] * len(zs)

        if self.parsed_log:
            atoms = self.parsed_log.opt_atoms or self.parsed_log.standard_atoms or self.parsed_log.input_atoms
            if atoms:
                zs = [int(a.Z) for a in atoms]
                coords_ang = [[float(a.x), float(a.y), float(a.z)] for a in atoms]
                return zs, coords_ang, [0] * len(zs)

        # Fallback: sibling .hfinp or the input path logged by hartree-fock / planck-dft
        hfinp_candidates: list[Path] = []
        if self.hfinp_path and self.hfinp_path.is_file():
            hfinp_candidates.append(self.hfinp_path)
        if self.parsed_log and self.parsed_log.input_file_path:
            p_in = Path(self.parsed_log.input_file_path)
            if p_in.is_file() and p_in not in hfinp_candidates:
                hfinp_candidates.append(p_in)
        for cand in hfinp_candidates:
            try:
                g = parse_hfinp_geometry(cand)
                if g.get("atomic_numbers"):
                    return g["atomic_numbers"], g["coords_ang"], [0] * len(g["atomic_numbers"])
            except Exception as exc:
                self.errors.append(f"hfinp: {exc}")

        if self.xyz_path and self.xyz_path.is_file():
            from .chemistry import symbol_to_z

            lines = self.xyz_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) >= 3:
                try:
                    nat = int(lines[0].strip())
                    zs, coords_ang = [], []
                    for line in lines[2 : 2 + nat]:
                        parts = line.split()
                        if len(parts) >= 4:
                            z = int(parts[0]) if parts[0].isdigit() else symbol_to_z(parts[0])
                            zs.append(z)
                            coords_ang.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    return zs, coords_ang, [0] * len(zs)
                except Exception as exc:
                    self.errors.append(f"xyz: {exc}")

        if self.cube_paths and self.cube_paths[0].is_file():
            from .readers.cube import read_cube

            try:
                meta, _ = read_cube(self.cube_paths[0])
                zs = [int(z) for z in meta.get("atomic_numbers", [])]
                coords_ang = meta.get("coordinates_ang", [])
                return zs, coords_ang, [0] * len(zs)
            except Exception as exc:
                self.errors.append(f"cube: {exc}")

        return [], [], []

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize the merged RunBundle to the frontend API schema."""
        rj = self.results_json or {}
        ck = self.chk_data or {}
        lg = self.parsed_log

        zs, coords_ang, ecp_cores = self._extract_geometry()
        if len(ecp_cores) != len(zs):
            ecp_cores = [0] * len(zs)

        charge = rj.get("charge", ck.get("charge", lg.charge if lg and lg.charge is not None else 0))
        mult = rj.get(
            "multiplicity",
            ck.get("multiplicity", lg.multiplicity if lg and lg.multiplicity is not None else 1),
        )
        valence_z = sum(zs) - sum(ecp_cores)
        n_elec = max(0, valence_z - int(charge))
        n_unpaired = max(0, int(mult) - 1)
        n_alpha = (n_elec + n_unpaired) // 2
        n_beta = (n_elec - n_unpaired) // 2

        bonds = detect_bonds(zs, coords_ang)
        if rj.get("mayer_bond_orders"):
            order_map: dict[tuple[int, int], float] = {}
            for entry in rj["mayer_bond_orders"]:
                if len(entry) == 3:
                    a, b, val = int(entry[0]), int(entry[1]), float(entry[2])
                    order_map[(min(a, b), max(a, b))] = val
            for b in bonds:
                key = (min(b["i"], b["j"]), max(b["i"], b["j"]))
                if key in order_map:
                    b["order"] = round(order_map[key], 3)

        molecule = {
            "natoms": len(zs),
            "formula": formula_from_z(zs) if zs else "",
            "atomic_numbers": zs,
            "symbols": [element_symbol(z) for z in zs],
            "coords_ang": coords_ang,
            "cpk_colors": [cpk_color(z) for z in zs],
            "sphere_radii": [sphere_radius(z) for z in zs],
            "vdw_radii": [vdw_radius(z) for z in zs],
            "ecp_core_electrons": ecp_cores,
            "bonds": bonds,
            "charge": int(charge),
            "multiplicity": int(mult),
            "n_electrons": n_elec,
            "n_alpha": n_alpha,
            "n_beta": n_beta,
        }

        # Identity
        is_dft_log = bool(lg and ((lg.reference or "").upper() in ("RKS", "UKS") or lg.exchange))
        program = rj.get("program") or ("planck-dft" if is_dft_log else "hartree-fock")
        reference = (
            rj.get("reference")
            or (lg.reference.lower() if lg and lg.reference else None)
            or (lg.scf_type.lower() if lg and lg.scf_type else ("uhf" if ck.get("is_uhf") else "rhf"))
        )
        functional = rj.get("functional")
        if functional is None and is_dft_log and lg:
            functional = {
                "exchange": (lg.exchange or "custom").lower(),
                "correlation": (lg.dft_correlation or "none").lower(),
            }
        method = rj.get("method")
        basis = rj.get("basis") or ck.get("basis") or (lg.basis if lg else None) or "unknown"
        basis_type = rj.get("basis_type") or ck.get("basis_type") or "cartesian"
        calculation = rj.get("calculation") or (lg.calculation_type if lg else None) or "single_point"
        point_group = rj.get("point_group") or (lg.point_group if lg else None)
        status = rj.get("status", "ok")

        # Energies
        energies: dict[str, Any] = {}
        for k in (
            "electronic_energy",
            "nuclear_repulsion",
            "dispersion_energy",
            "solvation_energy",
            "scf_total_energy",
            "correlation_energy",
            "total_energy",
        ):
            if k in rj and rj[k] is not None:
                energies[k] = rj[k]
        if not energies and ck:
            energies["total_energy"] = ck.get("total_energy")
            energies["nuclear_repulsion"] = ck.get("nuclear_repulsion")
        if lg:
            energies.setdefault("electronic_energy", lg.electronic_energy)
            energies.setdefault("nuclear_repulsion", lg.nuclear_repulsion_energy)
            energies.setdefault("scf_total_energy", lg.total_energy)
            if lg.mp2_total_energy is not None:
                energies.setdefault("total_energy", lg.mp2_total_energy)
                energies.setdefault("correlation_energy", lg.mp2_corr_energy)
            elif lg.casscf_total_energy is not None:
                energies.setdefault("total_energy", lg.casscf_total_energy)
                energies.setdefault("correlation_energy", lg.casscf_corr_energy)
            else:
                energies.setdefault("total_energy", lg.total_energy)
        # Drop None entries
        energies = {k: v for k, v in energies.items() if v is not None}

        # Counterpoise / BSSE
        counterpoise = None
        if "bsse_energy" in rj or "interaction_energy_cp" in rj:
            counterpoise = {
                k: rj[k]
                for k in (
                    "dimer_energy",
                    "monomer_a_energy",
                    "monomer_b_energy",
                    "ghost_a_energy",
                    "ghost_b_energy",
                    "bsse_energy",
                    "interaction_energy_raw",
                    "interaction_energy_cp",
                )
                if k in rj
            }

        # SCF convergence
        scf = None
        if lg and lg.scf_iters:
            scf = {
                "converged": bool(rj.get("scf_converged", lg.total_energy is not None)),
                "iterations": len(lg.scf_iters),
                "history": [
                    {
                        "iter": it.iteration,
                        "energy": it.energy,
                        "delta_e": it.delta_e,
                        "rms_d": it.rms_d,
                        "max_d": it.max_d,
                        "diis_err": it.diis_err,
                        "damping": it.damping,
                        "time_s": it.time_s,
                    }
                    for it in lg.scf_iters
                ],
            }
        elif "scf_converged" in rj or "is_converged" in ck:
            scf = {
                "converged": bool(rj.get("scf_converged", ck.get("is_converged", False))),
                "iterations": ck.get("last_iter", 0),
                "history": [],
            }

        # Orbitals (from .hfchk, results_json, or log MO table)
        orbitals = None
        mo_a = rj.get("mo_energies_alpha") or ck.get("mo_energies_alpha") or (lg.mo_energies_alpha if lg and lg.mo_energies_alpha else None)
        mo_b = rj.get("mo_energies_beta") or ck.get("mo_energies_beta") or (lg.mo_energies_beta if lg and lg.mo_energies_beta else None)
        if mo_a:
            orbitals = {
                "unrestricted": mo_b is not None,
                "n_alpha": n_alpha,
                "n_beta": n_beta,
                "energies_alpha_eh": mo_a,
                "energies_alpha_ev": [e * HARTREE_TO_EV for e in mo_a],
                "energies_beta_eh": mo_b,
                "energies_beta_ev": [e * HARTREE_TO_EV for e in mo_b] if mo_b else None,
                "can_generate_cubes": bool(ck.get("has_basis_shells")),
                "has_casscf_mos": bool(ck.get("has_casscf_mos")),
                "casscf_active_start": ck.get("casscf_active_start"),
                "casscf_active_count": ck.get("casscf_active_count"),
                "natural_orbitals": ck.get("natural_orbitals"),
            }

        # Gradient
        gradient = None
        if rj.get("gradient"):
            gradient = {
                "vectors_au": rj["gradient"],
                "max": rj.get("gradient_max"),
                "rms": rj.get("gradient_rms"),
            }
        elif lg and lg.gradient_atoms:
            gradient = {
                "vectors_au": [[g.dx, g.dy, g.dz] for g in lg.gradient_atoms],
                "max": lg.gradient_max,
                "rms": lg.gradient_rms,
            }

        # Geometry optimization trajectory
        geopt = None
        if lg and lg.opt_steps:
            step_geoms = {
                str(step): [[a.x, a.y, a.z] for a in atoms]
                for step, atoms in sorted(lg.opt_step_geometries.items())
            }
            geopt = {
                "converged": lg.opt_converged,
                "steps": [
                    {
                        "step": s.step,
                        "energy": s.energy,
                        "grad_max": s.grad_max,
                        "grad_rms": s.grad_rms,
                        "coords_ang": step_geoms.get(str(s.step)),
                    }
                    for s in lg.opt_steps
                ],
            }

        # IRC / TS-IRC reaction path
        irc = None
        if rj.get("irc"):
            def _conv_irc(pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
                out = []
                for pt in pts:
                    out.append({
                        "direction": pt["direction"],
                        "point": pt["point"],
                        "arc": pt["arc"],
                        "energy": pt["energy"],
                        "grad_max": pt.get("grad_max"),
                        "coords_ang": [
                            [c[0] * BOHR_TO_ANGSTROM, c[1] * BOHR_TO_ANGSTROM, c[2] * BOHR_TO_ANGSTROM]
                            for c in pt["coordinates_bohr"]
                        ],
                    })
                return out

            irc_pts = sorted(_conv_irc(rj["irc"]), key=lambda p: p["arc"])
            irc = {
                "points": irc_pts,
                "endpoints": _conv_irc(rj.get("irc_endpoints") or []),
            }

        # Vibrations (IR + Raman + normal modes)
        vibrations = None
        if rj.get("frequencies_cm1"):
            freqs = rj["frequencies_cm1"]
            raw_modes = rj.get("normal_modes") or []
            # results_json stores normal_modes as (3*natoms x nmodes) or (nmodes x 3*natoms)
            modes_3d: list[list[list[float]]] = []
            nat = len(zs)
            if raw_modes and nat > 0:
                if len(raw_modes) == 3 * nat and len(raw_modes[0]) == len(freqs):
                    # Column-per-mode: (3*nat) x nmodes
                    for m in range(len(freqs)):
                        modes_3d.append([
                            [raw_modes[3 * a][m], raw_modes[3 * a + 1][m], raw_modes[3 * a + 2][m]]
                            for a in range(nat)
                        ])
                elif len(raw_modes) == len(freqs) and len(raw_modes[0]) == 3 * nat:
                    for m in range(len(freqs)):
                        modes_3d.append([
                            [raw_modes[m][3 * a], raw_modes[m][3 * a + 1], raw_modes[m][3 * a + 2]]
                            for a in range(nat)
                        ])
            vibrations = {
                "frequencies_cm1": freqs,
                "n_imaginary": sum(1 for f in freqs if f < 0),
                "zpe_hartree": rj.get("zpe_hartree"),
                "ir_intensities_km_mol": rj.get("ir_intensities_km_mol"),
                "raman_activities_A4_amu": rj.get("raman_activities_A4_amu"),
                "depolarization_ratios": rj.get("depolarization_ratios"),
                "raman_cross_sections": rj.get("raman_cross_sections_1e-30_cm2_sr"),
                "normal_modes": modes_3d,
            }
        elif lg and lg.freq_modes:
            vibrations = {
                "frequencies_cm1": [m.frequency for m in lg.freq_modes],
                "symmetries": [m.symmetry for m in lg.freq_modes],
                "n_imaginary": lg.n_imaginary,
                "zpe_hartree": lg.zpe_hartree,
                "ir_intensities_km_mol": None,
                "raman_activities_A4_amu": None,
                "depolarization_ratios": None,
                "raman_cross_sections": None,
                "normal_modes": lg.normal_modes,
            }

        # Excited states / TDDFT / UV-Vis
        excited_states = None
        if rj.get("excited_states"):
            roots = []
            for idx, st in enumerate(rj["excited_states"], start=1):
                eh = st["excitation_energy"]
                ev = eh * HARTREE_TO_EV if eh is not None else 0.0
                wl = HC_EV_NM / ev if ev > 1e-9 else 0.0
                roots.append({
                    "root": idx,
                    "omega_eh": eh,
                    "omega_ev": ev,
                    "wavelength_nm": wl,
                    "oscillator_strength": st.get("oscillator_strength", 0.0),
                    "transition_dipole_au": st.get("transition_dipole_au"),
                })
            excited_states = {"roots": roots}
        elif lg and lg.tddft_roots:
            excited_states = {
                "roots": [
                    {
                        "root": r.root,
                        "omega_eh": r.omega_eh,
                        "omega_ev": r.omega_ev,
                        "wavelength_nm": r.wavelength_nm,
                        "oscillator_strength": r.oscillator_strength,
                    }
                    for r in lg.tddft_roots
                ],
                "sigma_ev": lg.uvvis_sigma_ev,
            }

        # Multipoles & Polarizability
        properties: dict[str, Any] = {}
        dip_au = rj.get("dipole_au") or (lg.dipole_au if lg else None)
        if dip_au:
            d = dip_au
            mag_au = math.sqrt(sum(v * v for v in d))
            properties["dipole_au"] = d
            properties["dipole_debye"] = [v * AU_TO_DEBYE for v in d]
            properties["dipole_mag_debye"] = mag_au * AU_TO_DEBYE
        if rj.get("cc_dipole_au"):
            d = rj["cc_dipole_au"]
            mag_au = math.sqrt(sum(v * v for v in d))
            properties["cc_dipole_au"] = d
            properties["cc_dipole_debye"] = [v * AU_TO_DEBYE for v in d]
            properties["cc_dipole_mag_debye"] = mag_au * AU_TO_DEBYE
        if rj.get("quadrupole_au"):
            properties["quadrupole_au"] = rj["quadrupole_au"]
        if rj.get("polarizability_au"):
            properties["polarizability_au"] = rj["polarizability_au"]
            properties["polarizability_isotropic_au"] = rj.get("polarizability_isotropic_au")
            properties["polarizability_anisotropy_au"] = rj.get("polarizability_anisotropy_au")
        for ck_key in ("mulliken_charges", "lowdin_charges", "esp_charges", "resp_charges"):
            if rj.get(ck_key):
                properties[ck_key] = rj[ck_key]
        if rj.get("mayer_bond_orders"):
            properties["mayer_bond_orders"] = rj["mayer_bond_orders"]

        # Multireference (CASSCF / FCI / FCIQMC)
        multiref = None
        if (
            rj.get("casscf_natural_occupations")
            or rj.get("fciqmc_shift")
            or rj.get("fciqmc_projected")
            or rj.get("fci_root_spin_s2")
            or (lg and (lg.casscf_iters or lg.casscf_total_energy is not None))
        ):
            multiref = {
                "active_space": lg.casscf_active_space if lg else None,
                "natural_occupations": rj.get("casscf_natural_occupations")
                or ck.get("casscf_active_occs")
                or (lg.casscf_natural_occs if lg else []),
                "casscf_spin_s2": rj.get("casscf_spin_s2"),
                "casscf_root_energies": rj.get("casscf_root_energies"),
                "casscf_root_spin_s2": rj.get("casscf_root_spin_s2"),
                "fci_root_spin_s2": rj.get("fci_root_spin_s2"),
                "fciqmc_shift": rj.get("fciqmc_shift"),
                "fciqmc_projected": rj.get("fciqmc_projected"),
                "casscf_iters": [
                    {"iter": it.iteration, "energy": it.energy, "sa_grad": it.sa_grad}
                    for it in (lg.casscf_iters if lg else [])
                ],
            }

        return {
            "run_id": self.run_id,
            "name": self.name,
            "status": status,
            "error": rj.get("error"),
            "errors": self.errors,
            "artifacts": {
                "json": str(self.json_path) if self.json_path else None,
                "hfchk": str(self.chk_path) if self.chk_path else None,
                "log": str(self.log_path) if self.log_path else None,
                "cubes": [{"name": c.name, "path": str(c)} for c in self.cube_paths],
            },
            "identity": {
                "program": program,
                "calculation": calculation,
                "reference": reference,
                "method": method,
                "functional": functional,
                "basis": basis,
                "basis_type": basis_type,
                "point_group": point_group,
            },
            "molecule": molecule,
            "energies": energies,
            "counterpoise": counterpoise,
            "scf": scf,
            "orbitals": orbitals,
            "gradient": gradient,
            "geopt": geopt,
            "irc": irc,
            "vibrations": vibrations,
            "excited_states": excited_states,
            "properties": properties or None,
            "multiref": multiref,
            "has_raw_log": self.raw_log_text is not None,
        }
