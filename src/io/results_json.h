#pragma once

// Machine-readable results serializer — the stable contract for the Python
// front end (python/planck.py). Keep the schema here in sync with that file,
// NOT with the human log output, which is free to change.
//
// Hand-written (no JSON dependency). Both binaries (hartree-fock, planck-dft)
// write the same shape (B8, docs/RESULTS_SCHEMA.md):
//   - schema_version, program and status ("ok" or "failed") on every record;
//   - on "ok", the calculation's identity (workflow, reference, method,
//     basis) and a units block, then the results;
//   - a result that was not computed is absent, never zero;
//   - a non-finite number is written as null (JSON has no NaN or Inf).
// A failed run writes only the failure record (dump_failure_json).

#include <cmath>
#include <expected>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

#include <Eigen/Dense>

#include "base/types.h"
#include "io/logging.h"

namespace HartreeFock::IO
{
    // Bump on a change a reader must know about: a field renamed, removed or
    // given a new meaning or unit. Adding a field does not need it.
    inline constexpr int kResultsSchemaVersion = 1;

    // Round-trip double precision (energy finite differences need it); a
    // non-finite value is null, which every JSON parser reads.
    inline std::string json_number(double v)
    {
        return std::isfinite(v) ? std::format("{:.17g}", v) : std::string("null");
    }

    inline std::string json_string(std::string_view text)
    {
        std::string s = "\"";
        for (const char c : text)
        {
            if (c == '"' || c == '\\')
                s += '\\', s += c;
            else if (c == '\n')
                s += "\\n";
            else if (static_cast<unsigned char>(c) < 0x20)
                s += std::format("\\u{:04x}", static_cast<unsigned>(static_cast<unsigned char>(c)));
            else
                s += c;
        }
        return s + "\"";
    }

    // Stable machine tokens, not the log's labels (which may change). Each
    // switch covers its enum, so a new value is a compiler warning here.
    inline std::string_view token(HartreeFock::CalculationType c)
    {
        using C = HartreeFock::CalculationType;
        switch (c)
        {
        case C::SinglePoint: return "single_point";
        case C::Gradient: return "gradient";
        case C::GeomOpt: return "geomopt";
        case C::Frequency: return "frequency";
        case C::GeomOptFrequency: return "geomopt_frequency";
        case C::ImaginaryFollow: return "imaginary_follow";
        case C::LinearResponse: return "linear_response";
        case C::TransitionState: return "transition_state";
        case C::Irc: return "irc";
        case C::TsIrc: return "tsirc";
        }
        return "unknown";
    }
    inline std::string_view token(HartreeFock::PostHF m)
    {
        using M = HartreeFock::PostHF;
        switch (m)
        {
        case M::None: return "none";
        case M::RMP2: return "rmp2";
        case M::UMP2: return "ump2";
        case M::RCCSD: return "rccsd";
        case M::UCCSD: return "uccsd";
        case M::RCCSDT: return "rccsdt";
        case M::UCCSDT: return "uccsdt";
        case M::RCCGEN: return "rccgen";
        case M::UCCGEN: return "uccgen";
        case M::CASSCF: return "casscf";
        case M::RASSCF: return "rasscf";
        case M::FCI: return "fci";
        case M::FCIQMC: return "fciqmc";
        }
        return "unknown";
    }
    inline std::string_view token(HartreeFock::XCExchangeFunctional x)
    {
        using X = HartreeFock::XCExchangeFunctional;
        switch (x)
        {
        case X::Custom: return "custom";
        case X::Slater: return "slater";
        case X::B88: return "b88";
        case X::PW91: return "pw91";
        case X::PBE: return "pbe";
        case X::B3LYP: return "b3lyp";
        case X::PBE0: return "pbe0";
        }
        return "unknown";
    }
    inline std::string_view token(HartreeFock::XCCorrelationFunctional x)
    {
        using X = HartreeFock::XCCorrelationFunctional;
        switch (x)
        {
        case X::Custom: return "custom";
        case X::VWN5: return "vwn5";
        case X::LYP: return "lyp";
        case X::P86: return "p86";
        case X::PW91: return "pw91";
        case X::PBE: return "pbe";
        }
        return "unknown";
    }

    // The record's head: schema version, program and status, then, for a
    // calculation that ran, what it was and the units every unsuffixed field
    // uses. Each line ends with ",\n".
    inline std::string results_identity(const HartreeFock::Calculator &calc, std::string_view program)
    {
        const bool dft = program == "planck-dft";
        const bool unrestricted = calc._scf._scf == HartreeFock::SCFType::UHF;
        const std::string reference =
            dft ? (unrestricted ? "uks" : "rks")
                : (calc._scf._scf == HartreeFock::SCFType::UHF    ? "uhf"
                   : calc._scf._scf == HartreeFock::SCFType::ROHF ? "rohf"
                                                                  : "rhf");
        std::string method;
        if (dft)
            method = std::format("{{\"exchange\": {}, \"exchange_id\": {}, \"correlation\": {}, \"correlation_id\": {}}}",
                                 json_string(token(calc._dft._exchange)), calc._dft._exchange_id,
                                 json_string(token(calc._dft._correlation)), calc._dft._correlation_id);
        else
            method = json_string(token(calc._correlation));
        std::string s;
        s += std::format("  \"schema_version\": {},\n", kResultsSchemaVersion);
        s += std::format("  \"program\": {},\n", json_string(program));
        s += "  \"status\": \"ok\",\n";
        s += std::format("  \"calculation\": {},\n", json_string(token(calc._calculation)));
        s += std::format("  \"reference\": {},\n", json_string(reference));
        s += std::format("  \"{}\": {},\n", dft ? "functional" : "method", method);
        s += std::format("  \"basis\": {},\n", json_string(calc._basis._basis_name));
        s += std::format("  \"basis_type\": {},\n",
                         json_string(calc._shells._spherical ? "spherical" : "cartesian"));
        // The group the calculation ran in: C1 when symmetry is off.
        s += std::format("  \"point_group\": {},\n", json_string(calc._molecule._point_group));
        s += std::format("  \"scf_converged\": {},\n", calc._info._is_converged ? "true" : "false");
        s += "  \"units\": {\"energy\": \"hartree\", \"length\": \"bohr\", \"gradient\": \"hartree/bohr\", "
             "\"hessian\": \"hartree/bohr^2\", \"multipole\": \"atomic\", \"polarizability\": \"atomic\", "
             "\"irc_arc\": \"amu^1/2 bohr\"},\n";
        return s;
    }

    // A run that did not finish: what failed and with which exit code. No
    // results, so a reader cannot take a partial run for a finished one.
    inline std::expected<void, std::string> dump_failure_json(const std::string &path, std::string_view program,
                                                              int exit_code, std::string_view error)
    {
        std::ofstream out(path);
        if (!out)
            return std::unexpected("Failed to open JSON output file: " + path);
        out << "{\n";
        out << std::format("  \"schema_version\": {},\n", kResultsSchemaVersion);
        out << std::format("  \"program\": {},\n", json_string(program));
        out << "  \"status\": \"failed\",\n";
        out << std::format("  \"exit_code\": {},\n", exit_code);
        out << std::format("  \"error\": {}\n", json_string(error));
        out << "}\n";
        if (!out)
            return std::unexpected("Failed while writing JSON output file: " + path);
        return {};
    }

    // Writes the failure record when the binary exits without having written
    // its results: every early return of main() included. Arm it once the
    // --json path is known; call finished() when the results are written.
    class FailureRecord
    {
    public:
        FailureRecord(std::string path, std::string_view program) : path_(std::move(path)), program_(program) {}
        FailureRecord(const FailureRecord &) = delete;
        FailureRecord &operator=(const FailureRecord &) = delete;
        void finished() noexcept { finished_ = true; }
        // The exit code main() returns, so the record carries it.
        int exit(int code) noexcept
        {
            code_ = code;
            if (code == 0)
                finished_ = true;
            return code;
        }
        ~FailureRecord()
        {
            if (!finished_ && !path_.empty() && HartreeFock::Logger::process_rank == 0)
                (void)dump_failure_json(path_, program_, code_, HartreeFock::Logger::last_error);
        }

    private:
        std::string path_;
        std::string_view program_;
        int code_ = 1;
        bool finished_ = false;
    };

    inline std::expected<void, std::string>
    dump_results_json(const HartreeFock::Calculator &calc, const std::string &path, std::string_view program)
    {
        std::ofstream out(path);
        if (!out)
            return std::unexpected("Failed to open JSON output file: " + path);

        const auto &mol = calc._molecule;
        const auto num = json_number;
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
        out << results_identity(calc, program);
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
        if (calc._results.have_correlated_total_energy)
            out << ",\n  \"correlation_energy\": " << num(calc._results.correlation_energy);
        // Gradient (Ha/Bohr), natoms×3 — only present when a gradient ran.
        if (calc._results.gradient.size() != 0)
        {
            const auto &g = calc._results.gradient;
            out << ",\n  \"gradient\": " << mat_rows(g);
            // The log's max|g| and rms|g| of the same gradient.
            out << ",\n  \"gradient_max\": " << num(g.cwiseAbs().maxCoeff());
            out << ",\n  \"gradient_rms\": " << num(std::sqrt(g.squaredNorm() / static_cast<double>(g.size())));
        }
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
        {
            out << ",\n  \"polarizability_au\": " << mat_rows(calc._results.polarizability);
            out << ",\n  \"polarizability_isotropic_au\": " << num(calc._results.polarizability_isotropic());
            out << ",\n  \"polarizability_anisotropy_au\": " << num(calc._results.polarizability_anisotropy());
        }
        if (calc._results.have_cas_spin_s2)
        {
            out << ",\n  \"casscf_natural_occupations\": " << vec(calc._results.cas_natural_occupations);
            out << ",\n  \"casscf_spin_s2\": " << num(calc._results.cas_spin_s2);
            if (calc._results.cas_root_spin_s2.size() > 0)
                out << ",\n  \"casscf_root_spin_s2\": " << vec(calc._results.cas_root_spin_s2);
            if (calc._results.cas_root_energies.size() > 0)
                out << ",\n  \"casscf_root_energies\": " << vec(calc._results.cas_root_energies);
        }
        if (calc._results.fci_root_spin_s2.size() > 0)
            out << ",\n  \"fci_root_spin_s2\": " << vec(calc._results.fci_root_spin_s2);
        // FCIQMC: each estimator's mean, blocked standard error, and whether
        // blocking reached a plateau (false: the error is underestimated).
        const auto estimate = [&](const HartreeFock::Calculator::Results::Estimate &e)
        {
            return std::format("{{\"energy\": {}, \"error\": {}, \"plateau\": {}}}", num(e.value), num(e.error),
                               e.plateau ? "true" : "false");
        };
        if (calc._results.fciqmc_shift)
            out << ",\n  \"fciqmc_shift\": " << estimate(*calc._results.fciqmc_shift);
        if (calc._results.fciqmc_projected)
            out << ",\n  \"fciqmc_projected\": " << estimate(*calc._results.fciqmc_projected);
        // Linear response: every solved root, ascending; energies in Ha.
        if (!calc._results.excited_states.empty())
        {
            out << ",\n  \"excited_states\": [";
            for (std::size_t i = 0; i < calc._results.excited_states.size(); ++i)
            {
                const auto &x = calc._results.excited_states[i];
                out << std::format("{}\n    {{\"excitation_energy\": {}, \"oscillator_strength\": {}, "
                                   "\"transition_dipole_au\": {}}}",
                                   i ? "," : "", num(x.excitation_energy), num(x.oscillator_strength),
                                   vec(x.transition_dipole));
            }
            out << "\n  ]";
        }
        if (calc._results.cc_dipole)
            out << ",\n  \"cc_dipole_au\": " << vec(*calc._results.cc_dipole);
        if (calc._results.mulliken_charges.size() != 0)
            out << ",\n  \"mulliken_charges\": " << vec(calc._results.mulliken_charges);
        if (calc._results.lowdin_charges.size() != 0)
            out << ",\n  \"lowdin_charges\": " << vec(calc._results.lowdin_charges);
        if (calc._results.mayer_bond_orders.rows() > 0 && calc._results.mayer_bond_orders.cols() > 0)
        {
            const auto &B = calc._results.mayer_bond_orders;
            out << ",\n  \"mayer_bond_orders\": [";
            bool first = true;
            for (Eigen::Index i = 0; i < B.rows(); ++i)
            {
                for (Eigen::Index j = i + 1; j < B.cols(); ++j)
                {
                    if (std::abs(B(i, j)) >= 0.05)
                    {
                        out << (first ? "" : ",") << "[" << i << "," << j << "," << num(B(i, j)) << "]";
                        first = false;
                    }
                }
            }
            out << "]";
        }
        out << "\n}\n";

        if (!out)
            return std::unexpected("Failed while writing JSON output file: " + path);
        return {};
    }
}
