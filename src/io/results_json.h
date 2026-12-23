#pragma once

// Machine-readable results serializer — the stable contract for the Python
// front end (python/planck.py). Keep the schema here in sync with that file,
// NOT with the human log output, which is free to change.
//
// Hand-written (no JSON dependency): the payload is a handful of scalars plus
// two N×3 arrays. Both binaries (hartree-fock, planck-dft) write the same shape.

#include <expected>
#include <format>
#include <fstream>
#include <string>

#include <Eigen/Dense>

#include "base/types.h"

namespace HartreeFock::IO
{
    inline std::expected<void, std::string>
    dump_results_json(const HartreeFock::Calculator &calc, const std::string &path)
    {
        std::ofstream out(path);
        if (!out)
            return std::unexpected("Failed to open JSON output file: " + path);

        const auto &mol = calc._molecule;
        // Round-trip double precision is needed for molecular energy finite
        // differences; use the normal results API rather than debug logs.
        auto num = [](double v) { return std::format("{:.17g}", v); };
        auto mat_rows = [&](const Eigen::MatrixXd &m) -> std::string
        {
            std::string s = "[";
            for (Eigen::Index i = 0; i < m.rows(); ++i)
            {
                s += (i ? ",[" : "[");
                for (Eigen::Index j = 0; j < m.cols(); ++j)
                    s += (j ? "," : "") + num(m(i, j));
                s += "]";
            }
            return s + "]";
        };
        auto vec = [&](const Eigen::VectorXd &v) -> std::string
        {
            std::string s = "[";
            for (Eigen::Index i = 0; i < v.size(); ++i)
                s += (i ? "," : "") + num(v(i));
            return s + "]";
        };

        out << "{\n";
        out << "  \"natoms\": " << mol.natoms << ",\n";
        out << "  \"charge\": " << mol.charge << ",\n";
        out << "  \"multiplicity\": " << mol.multiplicity << ",\n";
        out << "  \"atomic_numbers\": [";
        for (Eigen::Index a = 0; a < mol.atomic_numbers.size(); ++a)
            out << (a ? "," : "") << mol.atomic_numbers(a);
        out << "],\n";
        // Geometry in Bohr — the frame gradients/energies are consistent with.
        out << "  \"coordinates_bohr\": " << mat_rows(mol._standard) << ",\n";
        // electronic_energy excludes D3 (a nuclear-coordinate-only term) but
        // keeps the PCM solvation energy, which is part of the SCF functional.
        // Both are also reported on their own, zero when off.
        out << "  \"electronic_energy\": "
            << num(calc._results.total_energy - calc._nuclear_repulsion - calc._results.dispersion_energy) << ",\n";
        out << "  \"nuclear_repulsion\": " << num(calc._nuclear_repulsion) << ",\n";
        out << "  \"dispersion_energy\": " << num(calc._results.dispersion_energy) << ",\n";
        out << "  \"solvation_energy\": " << num(calc._results.solvation_energy) << ",\n";
        out << "  \"scf_total_energy\": " << num(calc._results.total_energy) << ",\n";
        out << "  \"total_energy\": " << num(calc.current_total_energy()) << ",\n";
        out << "  \"has_correlation\": " << (calc._results.have_correlated_total_energy ? "true" : "false");
        // Gradient (Ha/Bohr), natoms×3 — only present when a gradient ran.
        if (calc._results.gradient.size() != 0)
            out << ",\n  \"gradient\": " << mat_rows(calc._results.gradient);
        // Semi-numerical frequency results, in the same atom-major frame.
        if (calc._results.hessian.size() != 0)
        {
            out << ",\n  \"hessian\": " << mat_rows(calc._results.hessian);
            out << ",\n  \"hessian_step_bohr\": " << num(calc._hessian_step);
            out << ",\n  \"frequencies_cm1\": " << vec(calc._results.frequencies);
            out << ",\n  \"normal_modes\": " << mat_rows(calc._results.normal_modes);
            out << ",\n  \"zpe_hartree\": " << num(calc._results.zpe);
            if (calc._results.ir_intensities.size() != 0)
                out << ",\n  \"ir_intensities_km_mol\": " << vec(calc._results.ir_intensities);
            if (calc._results.raman_activities.size() != 0)
            {
                out << ",\n  \"raman_activities_A4_amu\": " << vec(calc._results.raman_activities);
                out << ",\n  \"depolarization_ratios\": " << vec(calc._results.depolarization_ratios);
                if (calc._results.raman_cross_sections.size() != 0)
                    out << ",\n  \"raman_cross_sections_1e-30_cm2_sr\": " << vec(calc._results.raman_cross_sections);
            }
        }
        // The reaction path (docs/IRC_SCOPE.md step 2): every point with its
        // direction (+1 forward, −1 backward, 0 the TS), signed mass-weighted
        // arc length (amu^½·Bohr), energy and geometry (Bohr); and each
        // direction's minimum (point = its IC-BFGS steps).
        if (!calc._results.irc.empty())
        {
            const auto points = [&](const auto &list)
            {
                std::string s = "[";
                for (std::size_t i = 0; i < list.size(); ++i)
                {
                    const auto &p = list[i];
                    s += std::format("{}\n    {{\"direction\": {}, \"point\": {}, \"arc\": {}, \"energy\": {}, "
                                     "\"grad_max\": {}, \"coordinates_bohr\": {}}}",
                                     i ? "," : "", p.direction, p.point, num(p.arc), num(p.energy),
                                     num(p.grad_max), mat_rows(p.coords));
                }
                return s + "\n  ]";
            };
            out << ",\n  \"irc\": " << points(calc._results.irc);
            out << ",\n  \"irc_endpoints\": " << points(calc._results.irc_endpoints);
        }
        // Multipole moments (au), only when the multipole report ran. Dipole is
        // a length-3 vector; quadrupole the traceless 3×3 Cartesian tensor.
        if (calc._results.have_multipole)
        {
            const auto &m = calc._results.multipole;
            out << ",\n  \"dipole_au\": " << vec(m.total_dipole);
            out << ",\n  \"quadrupole_au\": " << mat_rows(m.total_quadrupole);
        }
        if (calc._results.have_polarizability)
            out << ",\n  \"polarizability_au\": " << mat_rows(calc._results.polarizability);
        // Gated on this geometry's CASSCF run, not on _cas_nat_occ, which a
        // checkpoint can restore without one.
        if (calc._results.have_cas_spin_s2)
        {
            out << ",\n  \"casscf_natural_occupations\": " << vec(calc._cas_nat_occ);
            out << ",\n  \"casscf_spin_s2\": " << num(calc._results.cas_spin_s2);
            if (calc._results.cas_root_spin_s2.size() > 0)
                out << ",\n  \"casscf_root_spin_s2\": " << vec(calc._results.cas_root_spin_s2);
            if (calc._cas_root_energies.size() > 0)
                out << ",\n  \"casscf_root_energies\": " << vec(calc._cas_root_energies);
        }
        if (calc._results.fci_root_spin_s2.size() > 0)
            out << ",\n  \"fci_root_spin_s2\": " << vec(calc._results.fci_root_spin_s2);
        out << "\n}\n";

        if (!out)
            return std::unexpected("Failed while writing JSON output file: " + path);
        return {};
    }
}
