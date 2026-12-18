#include "report.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "base/tables.h"
#include "bsse/counterpoise.h"
#include "driver.h"
#include "integrals/multipole.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "io/results_json.h"
#include "populations/esp.h"
#include "solvation/pcm.h"

namespace DFT::Driver
{

    namespace
    {
        struct UVVisSpectrumPoint
        {
            double energy_ev = 0.0;
            double wavelength_nm = 0.0;
            double intensity = 0.0;
        };

        constexpr double UVVIS_BROADENING_EV = 0.15;
        constexpr int UVVIS_SPECTRUM_POINTS = 400;

        std::vector<UVVisSpectrumPoint> build_uvvis_spectrum(
            const std::vector<LinearResponseRoot> &roots,
            double sigma_ev = UVVIS_BROADENING_EV,
            int npoints = UVVIS_SPECTRUM_POINTS)
        {
            std::vector<UVVisSpectrumPoint> spectrum;
            if (roots.empty() || sigma_ev <= 0.0 || npoints < 2)
                return spectrum;

            double min_energy = std::numeric_limits<double>::infinity();
            double max_energy = 0.0;
            for (const LinearResponseRoot &root : roots)
            {
                if (root.excitation_energy_ev <= 1.0e-8)
                    continue;
                min_energy = std::min(min_energy, root.excitation_energy_ev);
                max_energy = std::max(max_energy, root.excitation_energy_ev);
            }

            if (!std::isfinite(min_energy) || max_energy <= 0.0)
                return spectrum;

            const double start_ev = std::max(0.05, min_energy - 4.0 * sigma_ev);
            const double end_ev = std::max(start_ev + 8.0 * sigma_ev, max_energy + 4.0 * sigma_ev);
            const double step_ev = (end_ev - start_ev) / static_cast<double>(npoints - 1);

            spectrum.reserve(static_cast<std::size_t>(npoints));
            for (int point = 0; point < npoints; ++point)
            {
                const double energy_ev = start_ev + step_ev * static_cast<double>(point);
                double intensity = 0.0;
                for (const LinearResponseRoot &root : roots)
                {
                    if (root.excitation_energy_ev <= 1.0e-8)
                        continue;
                    const double delta = (energy_ev - root.excitation_energy_ev) / sigma_ev;
                    intensity += root.oscillator_strength * std::exp(-0.5 * delta * delta);
                }

                spectrum.push_back(
                    UVVisSpectrumPoint{
                        .energy_ev = energy_ev,
                        .wavelength_nm = energy_ev_to_wavelength_nm(energy_ev),
                        .intensity = intensity});
            }

            return spectrum;
        }

        std::vector<UVVisSpectrumPoint> extract_uvvis_peaks(
            const std::vector<UVVisSpectrumPoint> &spectrum,
            std::size_t max_peaks = 5,
            double min_separation_ev = UVVIS_BROADENING_EV / 4.0)
        {
            std::vector<UVVisSpectrumPoint> peaks;
            if (spectrum.size() < 3)
                return peaks;

            for (std::size_t i = 1; i + 1 < spectrum.size(); ++i)
            {
                if (spectrum[i].intensity >= spectrum[i - 1].intensity &&
                    spectrum[i].intensity >= spectrum[i + 1].intensity &&
                    spectrum[i].intensity > 1.0e-12)
                {
                    peaks.push_back(spectrum[i]);
                }
            }

            std::ranges::sort(
                peaks,
                [](const UVVisSpectrumPoint &lhs, const UVVisSpectrumPoint &rhs)
                {
                    return lhs.intensity > rhs.intensity;
                });

            std::vector<UVVisSpectrumPoint> unique_peaks;
            unique_peaks.reserve(std::min(max_peaks, peaks.size()));
            for (const UVVisSpectrumPoint &peak : peaks)
            {
                const bool too_close = std::ranges::any_of(
                    unique_peaks,
                    [&](const UVVisSpectrumPoint &accepted)
                    {
                        return std::abs(accepted.energy_ev - peak.energy_ev) < min_separation_ev;
                    });
                if (too_close)
                    continue;

                unique_peaks.push_back(peak);
                if (unique_peaks.size() >= max_peaks)
                    break;
            }
            std::ranges::sort(
                unique_peaks,
                [](const UVVisSpectrumPoint &lhs, const UVVisSpectrumPoint &rhs)
                {
                    return lhs.energy_ev < rhs.energy_ev;
                });
            return unique_peaks;
        }

        std::expected<std::filesystem::path, std::string> write_uvvis_spectrum_file(
            const HartreeFock::Calculator &calculator,
            const std::vector<UVVisSpectrumPoint> &spectrum,
            double sigma_ev = UVVIS_BROADENING_EV)
        {
            if (spectrum.empty())
                return std::unexpected("no UV-Vis spectrum points were generated");

            std::filesystem::path path = calculator._checkpoint_path;
            path.replace_extension(".uvvis.dat");
            std::ofstream out(path);
            if (!out)
                return std::unexpected("failed to open UV-Vis spectrum output file");

            out << "# Gaussian-broadened UV-Vis spectrum\n";
            out << std::format("# sigma_eV = {:.6f}\n", sigma_ev);
            out << "# Energy_eV Wavelength_nm Intensity_arb\n";
            out << std::fixed << std::setprecision(8);
            for (const UVVisSpectrumPoint &point : spectrum)
            {
                out << std::setw(14) << point.energy_ev
                    << std::setw(16) << point.wavelength_nm
                    << std::setw(18) << point.intensity
                    << "\n";
            }

            return path;
        }

        void print_uvvis_spectrum_report(
            const HartreeFock::Calculator &calculator,
            const std::vector<LinearResponseRoot> &roots)
        {
            const std::vector<UVVisSpectrumPoint> spectrum = build_uvvis_spectrum(roots);
            if (spectrum.empty())
                return;

            auto spectrum_path = write_uvvis_spectrum_file(calculator, spectrum);
            if (spectrum_path)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "UV-Vis Spectrum :",
                    std::format(
                        "Wrote {} Gaussian-broadened points to {} (sigma = {:.3f} eV)",
                        spectrum.size(),
                        spectrum_path->string(),
                        UVVIS_BROADENING_EV));
            }
            else
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "UV-Vis Spectrum :",
                    "Spectrum file write failed: " + spectrum_path.error());
            }

            const std::vector<UVVisSpectrumPoint> peaks = extract_uvvis_peaks(spectrum);
            if (peaks.empty())
                return;

            std::cout << std::string(66, '-') << "\n"
                      << std::setw(14) << "Peak (eV)"
                      << std::setw(16) << "Lambda (nm)"
                      << std::setw(18) << "Intensity (arb)"
                      << "\n"
                      << std::string(66, '-') << "\n";
            for (const UVVisSpectrumPoint &peak : peaks)
            {
                std::cout << std::setw(14) << std::fixed << std::setprecision(6) << peak.energy_ev
                          << std::setw(16) << std::fixed << std::setprecision(3) << peak.wavelength_nm
                          << std::setw(18) << std::fixed << std::setprecision(6) << peak.intensity
                          << "\n";
            }
            std::cout << std::string(66, '-') << "\n";
            HartreeFock::Logger::blank();
        }

        void print_root_table(
            const std::vector<LinearResponseRoot> &roots,
            const std::string &method_label,
            const std::string &spin_label,
            bool includes_semilocal_xc,
            double exact_exchange_coefficient,
            double short_range_exchange_coefficient)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Linear Response :",
                short_range_exchange_coefficient == 0.0
                    ? std::format(
                          "{} {} solver with {:.6f} exact-exchange kernel coefficient",
                          method_label,
                          spin_label,
                          exact_exchange_coefficient)
                    : std::format(
                          "{} {} solver with {:.6f} full-range + {:.6f} short-range exact-exchange kernel coefficients",
                          method_label,
                          spin_label,
                          exact_exchange_coefficient,
                          short_range_exchange_coefficient));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Linear Response :",
                includes_semilocal_xc
                    ? "Semilocal XC response kernels are included"
                    : "Semilocal XC response kernels are not included");
            HartreeFock::Logger::blank();

            std::cout << std::string(132, '-') << "\n"
                      << std::setw(6) << "Root"
                      << std::setw(16) << "Omega (Eh)"
                      << std::setw(14) << "Omega (eV)"
                      << std::setw(14) << "Lambda (nm)"
                      << std::setw(14) << "f"
                      << std::setw(16) << "mu_x (au)"
                      << std::setw(16) << "mu_y (au)"
                      << std::setw(16) << "mu_z (au)"
                      << std::setw(20) << "|mu| (Debye)"
                      << "\n"
                      << std::string(132, '-') << "\n";

            for (const LinearResponseRoot &root : roots)
            {
                const double mu_norm_debye = root.transition_dipole.norm() * AU_TO_DEBYE;
                std::cout << std::setw(6) << root.root
                          << std::setw(16) << std::fixed << std::setprecision(8) << root.excitation_energy
                          << std::setw(14) << std::fixed << std::setprecision(7) << root.excitation_energy_ev
                          << std::setw(14) << std::fixed << std::setprecision(3) << root.wavelength_nm
                          << std::setw(14) << std::fixed << std::setprecision(6) << root.oscillator_strength
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.x()
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.y()
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.z()
                          << std::setw(20) << std::fixed << std::setprecision(6) << mu_norm_debye
                          << "\n";
            }

            std::cout << std::string(132, '-') << "\n";

            for (const LinearResponseRoot &root : roots)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format("  Root {:2d} dominant configurations:", root.root));

                for (const LinearResponseContribution &contribution : root.dominant_contributions)
                {
                    const std::string occupied_label =
                        contribution.occupied_symmetry.empty()
                            ? std::format("{} MO{}", contribution.spin_label, contribution.occupied)
                            : std::format("{} MO{} ({})", contribution.spin_label, contribution.occupied, contribution.occupied_symmetry);
                    const std::string virtual_label =
                        contribution.virtual_symmetry.empty()
                            ? std::format("{} MO{}", contribution.spin_label, contribution.virtual_orbital)
                            : std::format("{} MO{} ({})", contribution.spin_label, contribution.virtual_orbital, contribution.virtual_symmetry);

                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "",
                        std::format("    {:<18} -> {:<18} weight = {:.6f}",
                                    occupied_label,
                                    virtual_label,
                                    contribution.weight));
                }
            }
            HartreeFock::Logger::blank();
        }

    } // namespace

    void log_stability_report(const HartreeFock::SCF::StabilityReport &report)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                     "Wavefunction stability analysis:");
        for (const auto &ch : report.channels)
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Stability :",
                std::format("  {:<48}  λ_min = {:+.6e}  [{}]", ch.label, ch.lowest_eigenvalue,
                            ch.is_unstable ? "UNSTABLE" : "stable"));
    }

    void print_gradient_report(const Eigen::Ref<const Eigen::MatrixXd> &gradient)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Nuclear Gradient (Ha/Bohr) :",
            "");
        for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                std::format(
                    // This report is also consumed by the molecular
                    // finite-difference harness.  Eight decimal places
                    // quantize a Cartesian component at 1e-8 Ha/Bohr,
                    // which is too coarse for its 5e-8 Ha/Bohr
                    // acceptance criterion after component-wise
                    // subtraction.  Keep the human-readable fixed-point
                    // layout, but retain sufficient numerical precision
                    // for that machine consumer.
                    "  Atom {:3d}: {:20.12f}  {:20.12f}  {:20.12f}",
                    static_cast<int>(atom + 1),
                    gradient(atom, 0),
                    gradient(atom, 1),
                    gradient(atom, 2)));
        }

        const double gmax = gradient.cwiseAbs().maxCoeff();
        const double grms =
            std::sqrt(gradient.squaredNorm() / static_cast<double>(gradient.size()));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Gradient max|g| :",
            std::format("{:.6e} Ha/Bohr", gmax));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Gradient rms|g| :",
            std::format("{:.6e} Ha/Bohr", grms));
        HartreeFock::Logger::blank();
    }

    void store_frequency_result(
        HartreeFock::Calculator &calculator,
        const HartreeFock::Freq::HessianResult &freq_result)
    {
        calculator._results.hessian = freq_result.hessian;
        calculator._results.frequencies = freq_result.frequencies;
        calculator._results.normal_modes = freq_result.normal_modes;
        calculator._results.vibrational_symmetry = freq_result.mode_symmetry;
        calculator._results.zpe = freq_result.zpe;
        calculator._results.ir_intensities = freq_result.ir_intensities;
        calculator._results.raman_activities = freq_result.raman_activities;
        calculator._results.depolarization_ratios = freq_result.depolarization;
        calculator._results.raman_cross_sections = freq_result.raman_cross_sections;
    }

    void print_frequency_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Freq::HessianResult &freq_result)
    {
        HartreeFock::Logger::blank();
        const int n_vib = freq_result.n_vib;
        const int n_tr = static_cast<int>(calculator._molecule.natoms * 3) - n_vib;
        const std::string geo_label = freq_result.is_linear ? "linear" : "non-linear";

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Vibrational Frequencies :",
            "");
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "",
            std::format(
                "  Molecule: {} ({} T+R modes removed, {} vibrational modes)",
                geo_label,
                n_tr,
                n_vib));
        const bool have_mode_symmetry =
            freq_result.mode_symmetry.size() == static_cast<std::size_t>(n_vib) &&
            !freq_result.mode_symmetry.empty();
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "",
            have_mode_symmetry
                ? "  ─────────────────────────────────────────────────────"
                : "  ──────────────────────────────────────────");
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "",
            have_mode_symmetry
                ? "    Mode    Symmetry    Frequency (cm⁻¹)"
                : "    Mode    Frequency (cm⁻¹)");
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "",
            have_mode_symmetry
                ? "  ─────────────────────────────────────────────────────"
                : "  ────────────────────────────────────────────");

        for (int i = 0; i < n_vib; ++i)
        {
            const double freq = freq_result.frequencies[i];
            if (freq < 0.0)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    have_mode_symmetry
                        ? std::format(
                              "  {:6d}  {:10s}  {:14.2f}i  (imaginary)",
                              i + 1,
                              freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                              -freq)
                        : std::format(
                              "  {:6d}  {:14.2f}i  (imaginary)",
                              i + 1,
                              -freq));
            }
            else
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    have_mode_symmetry
                        ? std::format(
                              "  {:6d}  {:10s}  {:14.2f}",
                              i + 1,
                              freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                              freq)
                        : std::format("  {:6d}  {:14.2f}", i + 1, freq));
            }
        }

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "",
            have_mode_symmetry
                ? "  ─────────────────────────────────────────────────────"
                : "  ────────────────────────────────────────────");

        if (freq_result.n_imaginary > 0)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning,
                "Frequency :",
                std::format(
                    "{} imaginary frequency(ies) — structure may be a saddle point",
                    freq_result.n_imaginary));
        }

        const double zpe_kcal = freq_result.zpe * HARTREE_TO_KCALMOL;
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Zero-point energy :",
            std::format("{:.6f} Eh  ({:.2f} kcal/mol)", freq_result.zpe, zpe_kcal));
        HartreeFock::Freq::log_vibrational_spectrum(freq_result);
        HartreeFock::Logger::blank();
    }

    void print_geometry_optimization_report(
        const HartreeFock::Calculator &calculator,
        const HartreeFock::Opt::GeomOptResult &opt_result)
    {
        HartreeFock::Logger::blank();
        HartreeFock::Logger::logging(
            opt_result.converged ? HartreeFock::LogLevel::Info : HartreeFock::LogLevel::Warning,
            "Geometry Optimization :",
            opt_result.converged
                ? std::format("Converged in {} steps", opt_result.iterations)
                : std::format("Did NOT converge after {} steps", opt_result.iterations));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Final Energy :",
            std::format("{:.10f} Eh", opt_result.energy));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Final max|g| :",
            std::format("{:.6e} Ha/Bohr", opt_result.grad_max));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Optimized Geometry (Angstrom) :",
            "");
        for (std::size_t atom = 0; atom < calculator._molecule.natoms; ++atom)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                std::format(
                    "  Atom {:3d}:  {:14d}  {:14.8f}  {:14.8f}  {:14.8f}",
                    static_cast<int>(atom + 1),
                    static_cast<int>(calculator._molecule.atomic_numbers[atom]),
                    opt_result.final_coords(static_cast<Eigen::Index>(atom), 0) * BOHR_TO_ANGSTROM,
                    opt_result.final_coords(static_cast<Eigen::Index>(atom), 1) * BOHR_TO_ANGSTROM,
                    opt_result.final_coords(static_cast<Eigen::Index>(atom), 2) * BOHR_TO_ANGSTROM));
        }
        HartreeFock::Logger::blank();
    }

    void print_linear_response_report(
        const HartreeFock::Calculator &calculator,
        const LinearResponseResult &response)
    {
        print_root_table(
            response.reported_roots,
            response.method_label,
            response.spin_label,
            true,
            response.full_range_exchange_coefficient,
            response.short_range_exchange_coefficient);
        print_uvvis_spectrum_report(calculator, response.roots);
    }

    // ── CLI entry (peer of HartreeFock::Driver::run) ──────────────────────────
    namespace
    {
        using CliSystemClock = std::chrono::system_clock;

        std::string cli_format_time(CliSystemClock::time_point tp)
        {
            const std::time_t t = CliSystemClock::to_time_t(tp);
            std::tm tm{};
#if defined(_WIN32)
            localtime_s(&tm, &t);
#else
            localtime_r(&t, &tm);
#endif
            std::ostringstream os;
            os << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
            return os.str();
        }

        std::string dft_reference_label(HartreeFock::SCFType scf_type)
        {
            switch (scf_type)
            {
            case HartreeFock::SCFType::RHF:
                return "RKS";
            case HartreeFock::SCFType::ROHF:
                return "ROKS";
            case HartreeFock::SCFType::UHF:
                return "UKS";
            }
            return "Unknown";
        }

        // Converged KS orbital energies, in the same table the HF driver prints
        // (Logger::mo_header / mo_energies / mo_energies_uhf, reused as-is so the
        // two binaries' output stays identical). planck-dft previously printed no
        // orbital energies at ANY verbosity, which made an SCF convergence stall
        // impossible to attribute without patching the source -- diagnosing the
        // h2o2-cation UKS stall needed a temporary probe for exactly this.
        void log_mo_energy_report(HartreeFock::Calculator &calculator)
        {
            int n_elec = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            if (n_elec <= 0)
                return;

            const auto &alpha = calculator._info._scf.alpha;
            if (alpha.mo_energies.size() == 0)
                return;
            const bool have_symm = !alpha.mo_symmetry.empty();

            if (calculator._scf._scf != HartreeFock::SCFType::UHF)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "RKS MOs :", "");
                HartreeFock::Logger::mo_header(have_symm);
                HartreeFock::Logger::mo_energies(
                    alpha.mo_energies, static_cast<std::size_t>(n_elec), alpha.mo_symmetry);
                HartreeFock::Logger::blank();
                return;
            }

            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            const std::size_t n_alpha = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
            const std::size_t n_beta = static_cast<std::size_t>((n_elec - n_unpaired) / 2);
            const auto &beta = calculator._info._scf.beta;

            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Alpha MOs :", "");
            HartreeFock::Logger::mo_header(have_symm);
            HartreeFock::Logger::mo_energies_uhf(alpha.mo_energies, n_alpha, alpha.mo_symmetry);
            HartreeFock::Logger::blank();

            if (beta.mo_energies.size() == 0)
                return;
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Beta MOs :", "");
            HartreeFock::Logger::mo_header(!beta.mo_symmetry.empty());
            HartreeFock::Logger::mo_energies_uhf(beta.mo_energies, n_beta, beta.mo_symmetry);
            HartreeFock::Logger::blank();
        }

        // ESP/RESP report. The reporter itself is shared with hartree-fock
        // (src/populations/esp.cpp); what is driver-specific is obtaining its
        // two inputs, because `prepared` -- which held both the shell pairs and
        // the PCM state -- is local to the inner run() and already dead here.
        //
        // Both are therefore rebuilt, the shell pairs exactly as
        // log_multipole_report does. Rebuilding the cavity is the more
        // expensive of the two (it precomputes one AO matrix per tessera), but
        // it happens once, post-SCF, and only when %begin_esp actually asks for
        // the reaction field.
        //
        // Measured rather than assumed, because the scope for this work named
        // the cost as the one thing that would justify restructuring run() to
        // carry `prepared` out instead: water/STO-3G B3LYP with 24 points/atom
        // goes 0.3473 s -> 0.3621 s (mean of 5), so the rebuild plus the PCM
        // solve plus phi_rxn together cost ~15 ms, about 4% of the run. That is
        // milliseconds against a converged DFT calculation, so the simple
        // rebuild stands. Worth re-measuring before trusting it on a much
        // larger cavity, where the per-tessera AO matrices dominate.
        void log_esp_report_dft(HartreeFock::Calculator &calculator)
        {
            if (!calculator._esp._enabled)
                return;

            auto shell_pairs = build_shellpairs(calculator._shells);

            std::optional<HartreeFock::Solvation::PCMState> pcm_state;
            std::optional<Eigen::VectorXd> apparent_charges;
            if (calculator._solvation._model != HartreeFock::SolvationModel::None &&
                calculator._esp._include_reaction_field)
            {
                auto state =
                    HartreeFock::Solvation::build_pcm_state(calculator);
                if (!state)
                    // Degrade to the solute potential rather than failing the
                    // run; log_esp_report labels whichever it actually printed.
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning, "ESP Reaction Field :",
                        "PCM cavity rebuild failed: " + state.error());
                else if (state->enabled())
                {
                    pcm_state = std::move(*state);

                    const Eigen::MatrixXd pcm_density =
                        HartreeFock::Solvation::pcm_total_density(calculator);

                    auto pcm = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                        calculator, shell_pairs, *pcm_state, pcm_density);
                    if (!pcm)
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Warning, "ESP Reaction Field :",
                            "unavailable: " + pcm.error());
                    else
                        apparent_charges = std::move(pcm->apparent_charges);
                }
            }

            HartreeFock::SCF::log_esp_report(
                calculator, shell_pairs,
                pcm_state ? &pcm_state->surface_points : nullptr,
                apparent_charges ? &*apparent_charges : nullptr);
        }

        void log_multipole_report(HartreeFock::Calculator &calculator)
        {
            auto shell_pairs = build_shellpairs(calculator._shells);
            auto moments = HartreeFock::ObaraSaika::_compute_multipole_moments(
                calculator, shell_pairs, Eigen::Vector3d::Zero());
            if (!moments)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, "Multipole Moments :",
                    "Unavailable: " + moments.error());
                HartreeFock::Logger::blank();
                return;
            }
            calculator._results.multipole = *moments; // cache for the JSON results dump
            calculator._results.have_multipole = true;
            HartreeFock::Logger::multipole_moments(*moments);
            HartreeFock::Logger::blank();
        }
    } // namespace

    std::expected<int, std::string> run(
        HartreeFock::Calculator &calculator,
        [[maybe_unused]] const std::string &input_file,
        const std::string &json_path)
    {
        const auto program_start = CliSystemClock::now();

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Input Parsing :", "Successful");

        // RI-JK: the workflow checks live in validate_ri_jk_support, which runs
        // once the functional is known. Counterpoise is refused here, before the
        // sub-calculations (ghost atoms carry no fitting functions yet).
        if (calculator._scf._ri_jk && calculator._bsse._enabled)
            return std::unexpected(
                "RI-JK SCF (scf_ri_jk) does not support counterpoise in planck-dft yet. "
                "Disable RI-JK (scf_ri_jk false).");

        // Counterpoise: the shared five-calculation driver, each sub-calculation
        // a KS single point (docs/DFT_COUNTERPOISE.md §1).
        if (calculator._bsse._enabled)
        {
            if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return std::unexpected("counterpoise in planck-dft supports single-point energies only");
            calculator.prepare_coordinates(); // the sub-calculation builder needs Bohr
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :",
                                         "BSSE counterpoise correction requested (Kohn-Sham)");
            auto cp = HartreeFock::BSSE::run_counterpoise(
                calculator, [](HartreeFock::Calculator &sub) -> std::expected<double, std::string> {
                    auto r = run(sub);
                    if (!r)
                        return std::unexpected(r.error());
                    if (!r->converged)
                        return std::unexpected("KS SCF did not converge");
                    return r->total_energy;
                });
            if (!cp)
                return std::unexpected("counterpoise failed: " + cp.error());
            return EXIT_SUCCESS;
        }
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Calculation Type :", map_enum(calculator._calculation));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Theory :", "Kohn-Sham DFT");
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Reference :", dft_reference_label(calculator._scf._scf));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Basis :", calculator._basis._basis_name);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "DFT Grid :", map_enum(calculator._dft._grid));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Exchange :", map_enum(calculator._dft._exchange));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Correlation :", map_enum(calculator._dft._correlation));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Charge :", calculator._molecule.charge);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Multiplicity :", calculator._molecule.multiplicity);
        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Solvation :",
                std::format("PCM (epsilon = {:.4f}, points/atom = {})",
                            calculator._solvation._dielectric,
                            calculator._solvation._surface_points_per_atom));
        }
        HartreeFock::Logger::blank();

        const auto result = run(calculator);
        if (!result)
            return std::unexpected(result.error());

        if (result->converged)
        {
            log_mo_energy_report(calculator);
            // Same rebuild log_multipole_report does, and for the same reason:
            // `prepared` is local to the inner run() and already dead here.
            log_esp_report_dft(calculator);
            log_multipole_report(calculator);
        }

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "DFT Energy :",
            // Energy-only displaced calculations feed the molecular
            // finite-difference gradient harness.  Ten fractional places
            // induce a 1e-7 Ha/Bohr quantization error at its 5e-4 Bohr
            // stencil; retain enough digits for a 5e-8 comparison.
            std::format("{:.14f} Eh", result->total_energy));
        if (calculator._dft._dispersion != "none")
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Dispersion Energy :",
                std::format("{:.14f} Eh ({}, included above)", result->dispersion_energy,
                            calculator._dft._dispersion));
        }
        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "PCM Solvation Energy :",
                std::format("{:.10f} Eh", result->solvation_energy));
        }
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Converged :",
            result->converged ? "true" : "false");
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Wall Time :",
            std::format("{} ({} seconds)",
                        cli_format_time(CliSystemClock::now()),
                        std::chrono::duration<double>(CliSystemClock::now() - program_start).count()));

        if (!json_path.empty())
        {
            // The DFT total lives in the driver Result, not on the Calculator;
            // copy it in so the shared serializer reports the log's energy.
            // _total_energy is the KS total: a double hybrid's PT2 belongs to
            // the correlated total, which the correction already set.
            calculator._results.total_energy = result->total_energy - result->pt2_energy;
            // _dispersion_energy and _solvation_energy are set by the KS SCF
            // itself, so they belong to the last SCF (the optimized geometry
            // after geomopt, the reference after frequencies).
            if (auto res = HartreeFock::IO::dump_results_json(calculator, json_path); !res)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Error, "JSON Output Failed :", res.error());
                return EXIT_FAILURE;
            }
        }

        return EXIT_SUCCESS;
    }

} // namespace DFT::Driver
