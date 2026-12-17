#include "driver.h"

#include "analytic_hessian.h"
#include "capabilities.h"
#include "report.h"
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

            print_geometry_optimization_report(calculator, *opt_result);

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
            print_linear_response_report(calculator, *response);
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

} // namespace DFT::Driver
