#include "driver.h"

#include "analytic_hessian.h"
#include "capabilities.h"
#include "bsse/counterpoise.h"
#include "post_hf/ri/ri_eri.h"
#include "dispersion.h"
#include "ks_evaluator.h"
#include "ks_response.h"

#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>

#include "base/mpi_env.h"
#include "base/wrapper.h"
#include "basis/basis.h"
#include "dft_gradient.h"
#include "freq/hessian.h"
#include "gradient/gradient.h"
#include "integrals/base.h"
#include "integrals/os.h"
#include "io/checkpoint.h"
#include "io/logging.h"
#include "io/results_json.h"
#include "opt/geomopt.h"
#include "populations/esp.h"
#include "integrals/multipole.h"
#include "populations/polarizability.h"
#include "post_hf/integrals.h"
#include "post_hf/mp2.h"
#include "basis/spherical.h"
#include "scf/sad.h"
#include "scf/stability.h"
#include "scf/working_state.h"
#include "scf/scf.h"
#include "symmetry/integral_symmetry.h"
#include "symmetry/mo_symmetry.h"
#include "symmetry/symmetry.h"

namespace DFT::Driver
{

    namespace
    {
        Eigen::MatrixXd rotate_gradient_rows(
            const Eigen::Ref<const Eigen::MatrixXd> &gradient,
            const Eigen::Matrix3d &rotation)
        {
            return (gradient * rotation).eval();
        }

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

        std::expected<Result, std::string> run_initial_single_point(
            HartreeFock::Calculator &calculator,
            const Options &options,
            InitializedFunctionals &functionals)
        {
            auto prepared = prepare(calculator, options);
            if (!prepared)
                return std::unexpected(prepared.error());

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Driver :",
                "Preparation complete; entering KS-SCF");
            HartreeFock::SCF::warn_open_shell_hcore_guess(calculator);

            auto result = run_ks_scf_scaffold(
                calculator,
                *prepared,
                functionals.exchange,
                functionals.correlation);
            if (!result)
                return result;

            if (calculator._scf._stability_check && result->converged)
            {
                const auto analyze = [&]
                {
                    return calculator._scf._scf == HartreeFock::SCFType::UHF
                               ? analyze_uks_stability(calculator, *prepared, functionals)
                               : analyze_rks_stability(calculator, *prepared, functionals);
                };
                auto report = analyze();
                if (!report)
                    return std::unexpected(report.error());
                log_stability_report(*report);
                if (report->any_unstable && calculator._scf._stability_follow)
                {
                    // Follow the most negative channel once, as HF does: rotate (or,
                    // for RKS -> UKS, promote to UKS), re-converge, re-check.
                    const auto &ch = *std::min_element(
                        report->channels.begin(), report->channels.end(),
                        [](const auto &x, const auto &y) { return x.lowest_eigenvalue < y.lowest_eigenvalue; });
                    auto moved = ch.label.find("RKS -> UKS") != std::string::npos
                                     ? HartreeFock::SCF::promote_rhf_to_uhf_along_triplet_mode(calculator, ch)
                                     : HartreeFock::SCF::rotate_along_internal_mode(calculator, ch);
                    if (!moved)
                        return std::unexpected("KS stability follow: " + moved.error());
                    if (ch.label.find("RKS -> UKS") != std::string::npos)
                    {
                        // Now UKS for the rest of the run: polarized handles, and the
                        // workflow re-validated for a UKS reference.
                        auto polarized = initialize_functionals(calculator);
                        if (!polarized)
                            return std::unexpected("KS stability follow: " + polarized.error());
                        functionals = std::move(*polarized);
                        if (auto ok = validate_workflow_support(calculator, functionals, options); !ok)
                            return std::unexpected("after the RKS -> UKS stability follow: " + ok.error());
                    }
                    result = run_ks_scf_scaffold(calculator, *prepared, functionals.exchange,
                                                 functionals.correlation);
                    if (!result)
                        return result;
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "Stability :",
                        std::format("Re-converged after follow: E = {:.10f} Eh", result->total_energy));
                    if (result->converged)
                    {
                        if (auto again = analyze(); again)
                            log_stability_report(*again);
                    }
                }
                else if (report->any_unstable)
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning, "Stability :",
                        "Wavefunction is unstable. Set 'stability_follow true' to follow the lowest mode.");
            }

            if (calculator._output._polarizability && result->converged)
                HartreeFock::Properties::log_polarizability(
                    calculator, compute_ks_polarizability(calculator, *prepared, functionals), "KS (CPKS)");

            if (auto correction = apply_post_ks_double_hybrid_correction(
                    calculator,
                    prepared->shell_pairs,
                    functionals,
                    *result);
                !correction)
            {
                return std::unexpected(correction.error());
            }

            if ((calculator._dft._save_checkpoint || options.save_checkpoint) && result->converged)
            {
                if (auto save = HartreeFock::Checkpoint::save(calculator, calculator._checkpoint_path); !save)
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning,
                        "DFT Checkpoint :",
                        std::format("Save failed: {}", save.error()));
            }

            return result;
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

        Eigen::MatrixXd rotate_gradient_to_requested_frame_if_needed(
            HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &gradient_standard_frame,
            const Eigen::Ref<const Eigen::MatrixXd> &requested_frame_bohr)
        {
            if (!calculator._geometry._use_symm || !calculator._molecule._symmetry)
                return gradient_standard_frame;

            (void)requested_frame_bohr;
            return rotate_gradient_rows(
                gradient_standard_frame,
                calculator._molecule._symmetry_alignment_transform);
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

        std::expected<HartreeFock::Freq::HessianResult, std::string> run_frequency_analysis(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Frequency :",
                std::format(
                    "Computing numerical Hessian via analytic {} gradients (central differences, step = {:.4f} Bohr)",
                    functionals.has_double_hybrid_pt2 ? "double-hybrid" : "KS",
                    calculator._hessian_step));

            auto runner = make_displacement_runner(functionals);

            const Eigen::MatrixXd reference_geometry = calculator._molecule._standard;
            auto result = HartreeFock::Freq::compute_hessian(calculator, runner);
            calculator._molecule.set_standard_from_bohr(reference_geometry);
            calculator.sync_coordinate_frames_from_standard();
            if (!result)
                return std::unexpected(result.error());
            // compute_hessian rebuilds the reference wavefunction, energy and
            // gradient before returning.
            store_frequency_result(calculator, *result);
            print_frequency_report(calculator, *result);
            return result;
        }

        std::expected<Result, std::string> run_geometry_optimization(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            calculator.prepare_coordinates();
            calculator._molecule.set_standard_from_bohr(calculator._molecule._coordinates);

            if (!calculator._constraints.empty())
            {
                if (calculator._opt_coords != HartreeFock::OptCoords::Internal)
                {
                    return std::unexpected(
                        "Constrained optimization requires opt_coords internal");
                }
                if (calculator._geometry._type != HartreeFock::CoordType::ZMatrix)
                {
                    return std::unexpected(
                        "Constrained optimization requires coord_type zmatrix");
                }
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "Constraints :",
                    std::format("{} constraint(s) active", calculator._constraints.size()));
            }

            const bool use_internal_coordinates =
                calculator._opt_coords == HartreeFock::OptCoords::Internal;
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Geometry Optimization :",
                std::format("Starting {} optimizer with analytic {} gradients",
                    use_internal_coordinates ? "IC-BFGS" : "L-BFGS",
                    functionals.has_double_hybrid_pt2 ? "double-hybrid" : "KS"));
            HartreeFock::Logger::blank();

            auto gradient_runner = make_gradient_runner(functionals);

            auto opt_result = use_internal_coordinates
                                  ? HartreeFock::Opt::run_geomopt_ic(calculator, gradient_runner)
                                  : HartreeFock::Opt::run_geomopt(calculator, gradient_runner);
            if (!opt_result)
                return std::unexpected(opt_result.error());

            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                opt_result->converged ? HartreeFock::LogLevel::Info : HartreeFock::LogLevel::Warning,
                "Geometry Optimization :",
                opt_result->converged
                    ? std::format("Converged in {} steps", opt_result->iterations)
                    : std::format("Did NOT converge after {} steps", opt_result->iterations));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Final Energy :",
                std::format("{:.10f} Eh", opt_result->energy));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Final max|g| :",
                std::format("{:.6e} Ha/Bohr", opt_result->grad_max));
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
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 0) * BOHR_TO_ANGSTROM,
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 1) * BOHR_TO_ANGSTROM,
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 2) * BOHR_TO_ANGSTROM));
            }
            HartreeFock::Logger::blank();

            // The optimizer's last SCF is at the optimized geometry and set
            // these on the calculator (as the results JSON already assumes).
            return Result{
                .total_energy = opt_result->energy,
                .xc_energy = 0.0,
                .integrated_electrons = 0.0,
                .solvation_energy = calculator._results.solvation_energy,
                .dispersion_energy = calculator._results.dispersion_energy,
                .converged = opt_result->converged};
        }

    } // namespace

    std::expected<Result, std::string>
    run(HartreeFock::Calculator &calculator, const Options &options)
    {
        if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
            return std::unexpected("ROKS/ROHF DFT references are not implemented; use UKS for open-shell DFT");

        auto functionals = initialize_functionals(calculator);
        if (!functionals)
            return std::unexpected(functionals.error());
        if (auto spherical = validate_spherical_support(calculator, *functionals); !spherical)
            return std::unexpected(spherical.error());
        if (auto meta = validate_meta_gga_support(calculator, *functionals); !meta)
            return std::unexpected(meta.error());
        if (auto vv10 = validate_vv10_support(calculator, *functionals); !vv10)
            return std::unexpected(vv10.error());

        if(options.udh_gradient_validation && options.udh_pt2_scale_validation)
        {
            if(!functionals->has_double_hybrid_pt2 || !std::isfinite(*options.udh_pt2_scale_validation))
                return std::unexpected("UDH coefficient sweep requires a finite scale and a double-hybrid parent functional.");
            functionals->perturbative_correlation_coefficient=*options.udh_pt2_scale_validation;
        }

        if (auto workflow_support = validate_workflow_support(calculator, *functionals,options); !workflow_support)
            return std::unexpected(workflow_support.error());
        if (auto ri = validate_ri_jk_support(calculator, *functionals); !ri)
            return std::unexpected(ri.error());

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Libxc :",
            std::format(
                "Using {} with {} + {}",
                DFT::XC::version_string(),
                functionals->exchange.name(),
                functionals->correlation.name()));
        if (functionals->exchange.uses_wpbeh_exchange() || functionals->correlation.uses_wpbeh_exchange())
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Libxc :",
                "wPBEh exchange: the energy is discontinuous at reduced gradient s = 1 "
                "(libxc s_scaling_2), so energy finite differences cannot validate gradients "
                "(docs/WPBEH_S_SCALING_SCOPE.md)");

        // All higher-level DFT workflows start from the same converged KS
        // reference.  Gradient, optimization, and frequency branches then build
        // their derivative-specific machinery on top of that shared entry step.
        switch (calculator._calculation)
        {
        case HartreeFock::CalculationType::SinglePoint:
            return run_initial_single_point(calculator, options, *functionals);

        case HartreeFock::CalculationType::LinearResponse:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto response = run_linear_response(
                calculator,
                options,
                functionals->exchange,
                functionals->correlation);
            if (!response)
                return std::unexpected(response.error());
            return *result;
        }

        case HartreeFock::CalculationType::Gradient:
        {
            const Eigen::MatrixXd requested_gradient_frame_bohr =
                calculator._molecule._coordinates;
            if (functionals->has_double_hybrid_pt2)
            {
                if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                    return std::unexpected("DFT double-hybrid analytic gradients do not implement solvent response.");
                auto prepared = prepare(calculator, options);
                if (!prepared)
                    return std::unexpected(prepared.error());
                auto result = run_ks_scf_scaffold(
                    calculator, *prepared, functionals->exchange, functionals->correlation);
                if (!result)
                    return std::unexpected(result.error());
                if (!result->converged)
                    return *result;
                if(calculator._scf._scf==HartreeFock::SCFType::UHF)
                {
                    HartreeFock::Correlation::UMP2Result pt2;
                    if(auto applied=apply_post_ks_double_hybrid_correction(calculator,prepared->shell_pairs,
                        *functionals,*result,nullptr,&pt2); !applied) return std::unexpected(applied.error());
                    auto correction=compute_analytic_udh_gradient(calculator,*prepared,*functionals,pt2);
                    if(!correction) return std::unexpected(correction.error());
                    calculator._results.gradient=rotate_gradient_to_requested_frame_if_needed(
                        calculator,correction->total,requested_gradient_frame_bohr);
                    if (options.udh_gradient_validation)
                        *options.udh_gradient_validation=std::move(*correction);
                    print_gradient_report(calculator._results.gradient);
                    return *result;
                }
                HartreeFock::Correlation::RMP2Result pt2_result;
                if (auto correction = apply_post_ks_double_hybrid_correction(
                        calculator, prepared->shell_pairs, *functionals, *result, &pt2_result);
                    !correction)
                    return std::unexpected(correction.error());
                auto total_gradient = compute_analytic_dh_gradient(
                    calculator, *prepared, *functionals, pt2_result);
                if (!total_gradient)
                    return std::unexpected(total_gradient.error());
                calculator._results.gradient = rotate_gradient_to_requested_frame_if_needed(
                    calculator, *total_gradient, requested_gradient_frame_bohr);
                print_gradient_report(calculator._results.gradient);
                return *result;
            }
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Gradient :",
                "Computing analytic nuclear gradient (Kohn-Sham + grid XC)");

            auto prepared_grad = prepare_quadrature_for_calculator(calculator);
            if (!prepared_grad)
                return std::unexpected("DFT analytic gradient quadrature preparation failed: " +
                                       prepared_grad.error());

            auto gradient = compute_analytic_ks_gradient(calculator, *prepared_grad, *functionals);
            if (!gradient)
                return std::unexpected("DFT analytic gradient failed: " + gradient.error());

            calculator._results.gradient = rotate_gradient_to_requested_frame_if_needed(
                calculator,
                *gradient,
                requested_gradient_frame_bohr);
            print_gradient_report(calculator._results.gradient);
            return *result;
        }

        case HartreeFock::CalculationType::GeomOpt:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            return run_geometry_optimization(calculator, *functionals);
        }

        case HartreeFock::CalculationType::Frequency:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto frequency = run_frequency_analysis(calculator, *functionals);
            if (!frequency)
                return std::unexpected("DFT frequency analysis failed: " + frequency.error());
            return *result;
        }

        case HartreeFock::CalculationType::GeomOptFrequency:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto geomopt = run_geometry_optimization(calculator, *functionals);
            if (!geomopt)
                return std::unexpected(geomopt.error());
            if (!geomopt->converged)
                return *geomopt;

            auto frequency = run_frequency_analysis(calculator, *functionals);
            if (!frequency)
                return std::unexpected("DFT frequency analysis failed: " + frequency.error());
            return *geomopt;
        }

        case HartreeFock::CalculationType::ImaginaryFollow:
            return std::unexpected("DFT imaginary-mode following is not implemented yet");
        }

        return std::unexpected("Unsupported DFT calculation type");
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
