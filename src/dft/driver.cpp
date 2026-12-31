#include "driver.h"

#include "capabilities.h"
#include "ks_evaluator.h"
#include "ks_response.h"
#include "report.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

#include "base/wrapper.h"
#include "freq/hessian.h"
#include "io/checkpoint.h"
#include "io/logging.h"
#include "opt/geomopt.h"
#include "opt/irc.h"
#include "populations/polarizability.h"
#include "post_hf/mp2.h"
#include "scf/scf.h"
#include "scf/stability.h"
#include "scf/working_state.h"

namespace DFT::Driver
{

    namespace
    {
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
                    // Follow the most negative channel once, both ways, as HF does:
                    // rotate (or, for RKS -> UKS, promote to UKS), re-converge, keep
                    // the lower solution, re-check.
                    const auto &ch = *std::min_element(
                        report->channels.begin(), report->channels.end(),
                        [](const auto &x, const auto &y) { return x.lowest_eigenvalue < y.lowest_eigenvalue; });
                    const bool promote = ch.label.find("RKS -> UKS") != std::string::npos;
                    std::vector<Result> converged; // of the directions, in order
                    auto outcome = HartreeFock::SCF::follow_both_directions(
                        calculator, ch,
                        [&](const HartreeFock::SCF::StabilityChannel &direction) -> std::expected<double, std::string>
                        {
                            converged.emplace_back();
                            auto moved = promote
                                             ? HartreeFock::SCF::promote_rhf_to_uhf_along_triplet_mode(calculator, direction)
                                             : HartreeFock::SCF::rotate_along_internal_mode(calculator, direction);
                            if (!moved)
                                return std::unexpected(moved.error());
                            if (promote)
                            {
                                // Now UKS for the rest of the run: polarized handles, and
                                // the workflow re-validated for a UKS reference.
                                auto polarized = initialize_functionals(calculator);
                                if (!polarized)
                                    return std::unexpected(polarized.error());
                                functionals = std::move(*polarized);
                                if (auto ok = validate_functional_support(calculator, functionals, options); !ok)
                                    return std::unexpected("after the RKS -> UKS stability follow: " + ok.error());
                            }
                            auto run = run_ks_scf_scaffold(calculator, *prepared, functionals.exchange,
                                                           functionals.correlation);
                            if (!run)
                                return std::unexpected(run.error());
                            converged.back() = std::move(*run);
                            return converged.back().total_energy;
                        });
                    if (!outcome)
                        return std::unexpected("KS stability follow: " + outcome.error());
                    result = std::move(converged[outcome->mirrored ? 1 : 0]);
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

        // The `hessian` keyword's choice, as HF's compute_selected_hessian:
        // analytic for `analytic` (refused before the SCF if it cannot run), and
        // for `auto` unless analytic_ks_hessian_refusal names a reason.
        // Restores the geometry it was called at.
        std::expected<HartreeFock::Freq::HessianResult, std::string> compute_selected_ks_hessian(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            const std::string &label)
        {
            using HessianMethod = HartreeFock::OptionsGeometry::HessianMethod;
            const HessianMethod method = calculator._geometry._hessian;
            const auto refusal = analytic_ks_hessian_refusal(calculator, functionals);
            const bool analytic = method == HessianMethod::Analytic || (method == HessianMethod::Auto && !refusal);
            if (analytic)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, label, "Computing analytic Hessian");
            else
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    label,
                    std::format(
                        "Computing numerical Hessian via analytic {} gradients (central differences, step = {:.4f} Bohr)",
                        functionals.has_double_hybrid_pt2 ? "double-hybrid" : "KS",
                        calculator._hessian_step));
            if (method == HessianMethod::Auto && refusal)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, label,
                                             "hessian auto: semi-numerical, since " + *refusal);

            const Eigen::MatrixXd reference_geometry = calculator._molecule._standard;
            auto result = analytic ? compute_analytic_ks_hessian(calculator, functionals)
                                   : HartreeFock::Freq::compute_hessian(calculator, make_displacement_runner(functionals));
            calculator._molecule.set_standard_from_bohr(reference_geometry);
            calculator.sync_coordinate_frames_from_standard();
            return result;
        }

        std::expected<HartreeFock::Freq::HessianResult, std::string> run_frequency_analysis(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            HartreeFock::Logger::blank();
            auto result = compute_selected_ks_hessian(calculator, functionals, "Frequency :");
            if (!result)
                return std::unexpected(result.error());
            // The reference is the calculator's on return: the analytic Hessian
            // uses it in place, compute_hessian rebuilds it after displacing.
            HartreeFock::Freq::store_hessian_result(calculator, *result);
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

        // Transition-state search (docs/IRC_SCOPE.md step 1): the semi-numerical
        // Hessian at the start, P-RFO, then a frequency run that must find
        // exactly one imaginary mode.
        // The reaction path (docs/IRC_SCOPE.md step 2) from the saddle at the
        // current geometry, whose frequency run is `ts`. run_irc publishes the
        // path, the TS frequencies and the endpoints, and ends at the TS.
        std::expected<Result, std::string> run_reaction_path(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            const HartreeFock::Freq::HessianResult &ts)
        {
            HartreeFock::Logger::blank();
            auto path = HartreeFock::Opt::run_irc(calculator, make_gradient_runner(functionals), ts);
            if (!path)
                return std::unexpected("IRC: " + path.error());
            return Result{
                .total_energy = path->ts_energy,
                .xc_energy = 0.0,
                .integrated_electrons = 0.0,
                .solvation_energy = calculator._results.solvation_energy,
                .dispersion_energy = calculator._results.dispersion_energy,
                .converged = true};
        }

        std::expected<Result, std::string> run_transition_state(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            HartreeFock::Logger::blank();
            auto start = compute_selected_ks_hessian(calculator, functionals, "Transition State :");
            if (!start)
                return std::unexpected("transition-state starting Hessian failed: " + start.error());
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Transition State :",
                std::format("P-RFO from a starting Hessian with {} imaginary mode(s)", start->n_imaginary));
            HartreeFock::Logger::blank();

            auto ts = HartreeFock::Opt::run_tsopt(calculator, make_gradient_runner(functionals), start->hessian);
            if (!ts)
                return std::unexpected(ts.error());
            print_geometry_optimization_report(calculator, *ts);
            if (!ts->converged)
                return std::unexpected("the transition-state search did not converge; no frequency check was run.");

            auto frequency = run_frequency_analysis(calculator, functionals);
            if (!frequency)
                return std::unexpected("DFT frequency analysis failed: " + frequency.error());
            if (auto mode = HartreeFock::Opt::saddle_mode(*frequency); !mode)
                return std::unexpected("the stationary point " + mode.error());
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Transition State :",
                std::format("First-order saddle point, imaginary frequency {:.2f}i cm\u207b\u00b9",
                            -frequency->frequencies.minCoeff()));
            if (calculator._calculation == HartreeFock::CalculationType::TsIrc)
                return run_reaction_path(calculator, functionals, *frequency);
            return Result{
                .total_energy = ts->energy,
                .xc_energy = 0.0,
                .integrated_electrons = 0.0,
                .solvation_energy = calculator._results.solvation_energy,
                .dispersion_energy = calculator._results.dispersion_energy,
                .converged = true};
        }

    } // namespace

    std::expected<Result, std::string>
    run(HartreeFock::Calculator &calculator, const Options &options)
    {
        if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
            return std::unexpected("ROKS/ROHF DFT references are not implemented; use UKS for open-shell DFT");
        // It would be ignored: the result would be the plain KS energy.
        if (calculator._correlation != HartreeFock::PostHF::None)
            return std::unexpected("planck-dft runs no post-HF method: remove correlation from %begin_scf "
                                   "(a double-hybrid functional brings its own PT2), or run hartree-fock without %begin_dft.");

        auto functionals = initialize_functionals(calculator);
        if (!functionals)
            return std::unexpected(functionals.error());

        if(options.udh_gradient_validation && options.udh_pt2_scale_validation)
        {
            if(!functionals->has_double_hybrid_pt2 || !std::isfinite(*options.udh_pt2_scale_validation))
                return std::unexpected("UDH coefficient sweep requires a finite scale and a double-hybrid parent functional.");
            functionals->perturbative_correlation_coefficient=*options.udh_pt2_scale_validation;
        }

        if (auto support = validate_functional_support(calculator, *functionals, options); !support)
            return std::unexpected(support.error());
        if (HartreeFock::uses_hessian(calculator._calculation) &&
            calculator._geometry._hessian == HartreeFock::OptionsGeometry::HessianMethod::Analytic)
            if (auto why = analytic_ks_hessian_refusal(calculator, *functionals))
                return std::unexpected("hessian analytic: " + *why + "; use hessian numerical.");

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
            calculator._results.excited_states.clear();
            for (const auto &r : response->roots)
                calculator._results.excited_states.push_back(
                    {r.excitation_energy, r.oscillator_strength, r.transition_dipole});
            print_linear_response_report(calculator, *response);
            return *result;
        }

        case HartreeFock::CalculationType::Gradient:
        {
            const Eigen::MatrixXd requested_gradient_frame_bohr =
                calculator._molecule._coordinates;
            if (functionals->has_double_hybrid_pt2)
            {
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

        case HartreeFock::CalculationType::TransitionState:
        case HartreeFock::CalculationType::TsIrc:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;
            return run_transition_state(calculator, *functionals);
        }

        case HartreeFock::CalculationType::Irc:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;
            auto ts = run_frequency_analysis(calculator, *functionals);
            if (!ts)
                return std::unexpected("DFT frequency analysis failed: " + ts.error());
            return run_reaction_path(calculator, *functionals, *ts);
        }
        }

        return std::unexpected("Unsupported DFT calculation type");
    }

} // namespace DFT::Driver
