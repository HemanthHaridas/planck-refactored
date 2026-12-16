#include "driver.h"

#include "analytic_hessian.h"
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
        // UKS global-double-hybrid gradients are qualified only on the fixed
        // V4 physical-radius quadrature.  Requiring the explicit radial
        // override and no angular override prevents a superficially similar
        // input from silently selecting a different grid in displaced runs.
        std::expected<void, std::string> validate_qualified_uks_dh_grid(
            const HartreeFock::Calculator &calculator)
        {
            const auto grid = resolve_calculator_grid_spec(calculator);
            if (!grid)
                return std::unexpected("UKS double-hybrid gradient grid resolution failed: " + grid.error());
            if (grid->pruning_policy != DFT::GridPruningPolicy::G43V4QualifiedV1 ||
                grid->request.radial_points != 135 || grid->request.angular_points != 0)
            {
                return std::unexpected(
                    "UKS double-hybrid gradients require grid_policy g4-3-v4, "
                    "grid_radial_points 135, and no grid_angular_points override.");
            }
            return {};
        }

        // Meta-GGA analytic gradients (docs/META_GGA_SCOPE.md step 2): the
        // orientation audit passed the default tier (3e-5 Ha/Bohr) on every
        // fixture only at pyscf-nwchem-2.13@ultrafine (worst: benzene M06-L
        // 9.8e-6). The default @fine fails it (benzene M06-L 4.9e-5), and so
        // does an unpruned 590 grid on the default radial count (H2O2+ M06-L
        // 3.8e-5). A tau-aware pruning rule is the long-term replacement.
        std::expected<void, std::string> validate_qualified_meta_gga_grid(
            const HartreeFock::Calculator &calculator)
        {
            const auto grid = resolve_calculator_grid_spec(calculator);
            if (!grid)
                return std::unexpected("meta-GGA gradient grid resolution failed: " + grid.error());
            if (grid->pruning_policy != DFT::GridPruningPolicy::PySCFNWChem213 ||
                grid->request.level != DFT::GridLevel::UltraFine ||
                grid->request.radial_points != 0 || grid->request.angular_points != 0)
            {
                return std::unexpected(
                    "meta-GGA analytic gradients require grid ultrafine with the default grid_policy "
                    "(pyscf-nwchem-2.13) and no grid_radial_points / grid_angular_points override: "
                    "only that grid passed the gradient orientation audit for meta-GGAs "
                    "(docs/META_GGA_SCOPE.md step 2).");
            }
            return {};
        }

        Eigen::MatrixXd rotate_gradient_rows(
            const Eigen::Ref<const Eigen::MatrixXd> &gradient,
            const Eigen::Matrix3d &rotation)
        {
            return (gradient * rotation).eval();
        }


        std::expected<int, std::string> resolve_functional_id(
            HartreeFock::XCExchangeFunctional functional,
            int explicit_id)
        {
            // The input layer can name a functional symbolically (PBE, B3LYP,
            // ...) or pass a raw libxc id.  Normalize both cases here so the
            // rest of the driver only deals with resolved libxc identifiers.
            if (explicit_id > 0)
                return explicit_id;

            const char *functional_name = nullptr;
            switch (functional)
            {
            case HartreeFock::XCExchangeFunctional::Custom:
                return std::unexpected("No explicit libxc exchange functional id was provided for Custom exchange");
            case HartreeFock::XCExchangeFunctional::Slater:
                functional_name = "lda_x";
                break;
            case HartreeFock::XCExchangeFunctional::B88:
                functional_name = "gga_x_b88";
                break;
            case HartreeFock::XCExchangeFunctional::PW91:
                functional_name = "gga_x_pw91";
                break;
            case HartreeFock::XCExchangeFunctional::PBE:
                functional_name = "gga_x_pbe";
                break;
            case HartreeFock::XCExchangeFunctional::B3LYP:
                functional_name = "hyb_gga_xc_b3lyp";
                break;
            case HartreeFock::XCExchangeFunctional::PBE0:
                functional_name = "hyb_gga_xc_pbeh";
                break;
            }

            return DFT::XC::functional_id(functional_name);
        }

        std::expected<int, std::string> resolve_functional_id(
            HartreeFock::XCCorrelationFunctional functional,
            int explicit_id)
        {
            if (explicit_id > 0)
                return explicit_id;

            const char *functional_name = nullptr;
            switch (functional)
            {
            case HartreeFock::XCCorrelationFunctional::Custom:
                return std::unexpected("No explicit libxc correlation functional id was provided for Custom correlation");
            case HartreeFock::XCCorrelationFunctional::VWN5:
                // libxc names VWN5 plain "lda_c_vwn" (id 7); "lda_c_vwn_5"
                // does not exist in libxc's functional table at all (verified
                // against src/external/libxc/install/include/xc_funcs.h --
                // VWN1-4 are lda_c_vwn_{1,2,3,4}, VWN5 has no numeric suffix).
                // Found while building the F3.1 verification probe
                // (docs/DFT_ANALYTIC_FXC_HESSIAN.md): `correlation vwn5`
                // has never resolved to a real functional, and nothing in the
                // regression suite exercises VWN5 to have caught it.
                functional_name = "lda_c_vwn";
                break;
            case HartreeFock::XCCorrelationFunctional::LYP:
                functional_name = "gga_c_lyp";
                break;
            case HartreeFock::XCCorrelationFunctional::P86:
                functional_name = "gga_c_p86";
                break;
            case HartreeFock::XCCorrelationFunctional::PW91:
                functional_name = "gga_c_pw91";
                break;
            case HartreeFock::XCCorrelationFunctional::PBE:
                functional_name = "gga_c_pbe";
                break;
            }

            return DFT::XC::functional_id(functional_name);
        }

        std::expected<DFT::XC::Functional, std::string> initialize_functional(
            int functional_id,
            DFT::XC::Spin spin)
        {
            return DFT::XC::Functional::create(functional_id, spin);
        }

        std::string workflow_label(HartreeFock::CalculationType calculation)
        {
            switch (calculation)
            {
            case HartreeFock::CalculationType::SinglePoint:
                return "single-point energies";
            case HartreeFock::CalculationType::LinearResponse:
                return "linear-response / TDDFT";
            case HartreeFock::CalculationType::Gradient:
                return "analytic gradients";
            case HartreeFock::CalculationType::GeomOpt:
                return "geometry optimization";
            case HartreeFock::CalculationType::Frequency:
                return "frequency analysis";
            case HartreeFock::CalculationType::GeomOptFrequency:
                return "geometry optimization + frequency analysis";
            case HartreeFock::CalculationType::ImaginaryFollow:
                return "imaginary-mode following";
            }

            return "this workflow";
        }

        // Spherical (basis_type spherical) KS runs: what is wired and gated so far
        // (docs/SPHERICAL_DFT.md). Everything else is refused by name.
        std::expected<void, std::string> validate_spherical_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (calculator._basis._basis != HartreeFock::BasisType::Spherical)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected(what + " is not yet supported by planck-dft with basis_type spherical "
                                              "(docs/SPHERICAL_DFT.md); spherical RKS/UKS single points (double "
                                              "hybrids included), gradients, geometry optimization, frequencies, "
                                              "TDDFT, SOSCF, stability analysis, checkpoint restart and PCM single points are. Use basis_type cartesian for this calculation.");
            };
            if (calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow)
                return refuse(workflow_label(calculator._calculation));
            if (functionals.has_double_hybrid_pt2 &&
                calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return refuse("A double-hybrid functional with " + workflow_label(calculator._calculation));
            return {};
        }

        // Meta-GGA (docs/META_GGA_SCOPE.md): τ and V^τ in the KS SCF (step 1),
        // the τ term of the XC nuclear gradient (step 2) and the τ response
        // kernel (step 3, prepare_uks_xc_kernel). The gradient and the
        // workflows built on it (geomopt, frequencies from FD of the gradient)
        // run only on the qualified grid (validate_qualified_meta_gga_grid).
        // Double hybrids with meta-GGA parts are refused by name.
        // VV10 (docs/META_GGA_SCOPE.md step 4): the energy and potential are
        // in the KS SCF (add_vv10) and the gradient carries the VV10 terms
        // (compute_analytic_ks_gradient), so geomopt and frequencies follow.
        // The response kernels do not carry VV10 yet: those workflows are
        // refused by name rather than run without it.
        std::expected<void, std::string> validate_vv10_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!functionals.has_vv10)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected("VV10 functionals (e.g. wB97M-V) support RKS/UKS single points, gradients, "
                                       "geometry optimization and frequencies only (docs/META_GGA_SCOPE.md step 4), "
                                       "not " + what + ".");
            };
            const auto calc = calculator._calculation;
            if (calc == HartreeFock::CalculationType::LinearResponse ||
                calc == HartreeFock::CalculationType::ImaginaryFollow)
                return refuse(workflow_label(calc));
            const auto &scf = calculator._scf;
            if (scf._scf_soscf_diis_tol > 0.0 || scf._scf_soscf_start > 0 || scf._scf_soscf_auto_stall > 0)
                return refuse("SOSCF");
            if (scf._stability_check || scf._stability_follow)
                return refuse("stability analysis");
            if (calculator._output._polarizability || calculator._output._raman)
                return refuse("polarizability or Raman");
            return {};
        }

        std::expected<void, std::string> validate_meta_gga_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!functionals.has_meta_gga)
                return {};
            const auto calc = calculator._calculation;
            if (calc == HartreeFock::CalculationType::Gradient || calc == HartreeFock::CalculationType::GeomOpt ||
                calc == HartreeFock::CalculationType::Frequency ||
                calc == HartreeFock::CalculationType::GeomOptFrequency)
            {
                if (auto qualified = validate_qualified_meta_gga_grid(calculator); !qualified)
                    return qualified;
            }
            if (functionals.has_double_hybrid_pt2)
                return std::unexpected("meta-GGA parts in a double-hybrid functional are not supported "
                                       "(docs/META_GGA_SCOPE.md, out of scope).");
            return {};
        }

        // RI-JK in planck-dft (docs/RI_JK_ROUTINE.md steps 12-17): the
        // fitted J and K replace the direct ones for pure, global-hybrid and
        // range-separated functionals.
        // Everything that would still build exact J or K is refused by name.
        std::expected<void, std::string> validate_ri_jk_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!calculator._scf._ri_jk)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected("RI-JK (scf_ri_jk) in planck-dft supports pure, global-hybrid and "
                                       "range-separated functionals, derivatives, SOSCF and stability, not " + what +
                                       ". Disable RI-JK (scf_ri_jk false).");
            };
            if (calculator._mp2.ri_basis_name.empty())
                return std::unexpected("RI-JK SCF (scf_ri_jk) needs an auxiliary basis: set mp2_ri_basis.");
            if (functionals.has_double_hybrid_pt2)
                return refuse("a double-hybrid functional");
            // Gradients, geomopt and frequencies: the KS gradient takes the
            // fitted 2e term under RI (steps 15-17), Cartesian or spherical,
            // each exchange term in its own (attenuated) fit.
            const auto calc = calculator._calculation;
            const bool derivative =
                calc == HartreeFock::CalculationType::Gradient ||
                calc == HartreeFock::CalculationType::GeomOpt ||
                calc == HartreeFock::CalculationType::Frequency ||
                calc == HartreeFock::CalculationType::GeomOptFrequency;
            if (calc != HartreeFock::CalculationType::SinglePoint && !derivative)
                return refuse(workflow_label(calc));
            // SOSCF and stability: the KS orbital Hessian takes the fitted J/K
            // under RI (KsOrbitalHessianInputs::ri, step 14).
            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                return refuse("PCM");
            return {};
        }

        // The DH gradient Lagrangian (RKS and UKS) is all-active, conventional,
        // unshifted PT2 with stored T2. Any other PT2 option changes the energy
        // but not the gradient: frozen core missed its own energy FD by 6.2e-5
        // Ha/Bohr and RI by 4.8e-7 on water/STO-3G B2PLYP before this check.
        std::expected<void, std::string> validate_dh_gradient_pt2_options(
            const HartreeFock::Calculator &calculator, std::string_view label)
        {
            const auto &mp2 = calculator._mp2;
            const char *reason = !mp2.frozen.empty()       ? "mp2_frozen (frozen-core PT2)"
                                 : mp2.use_ri              ? "mp2_use_ri (RI PT2)"
                                 : mp2.level_shift != 0.0  ? "mp2_level_shift"
                                 : !mp2.with_t2            ? "mp2_with_t2 .false."
                                                           : nullptr;
            if (reason == nullptr)
                return {};
            return std::unexpected(std::format(
                "{} double-hybrid analytic gradients do not support {}; they require "
                "all-active conventional unshifted PT2 with stored T2.",
                label, reason));
        }

        std::expected<void, std::string> validate_workflow_support(
            const HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,const Options &options)
        {
            // A double-hybrid polarizability needs the PT2 response, not CPKS.
            if ((calculator._output._polarizability || calculator._output._raman) && functionals.has_double_hybrid_pt2)
                return std::unexpected("polarizability and raman are not available for double-hybrid functionals "
                                       "(they need the PT2 response; only the KS CPKS part exists).");
            if (calculator._calculation == HartreeFock::CalculationType::SinglePoint)
                return {};

            // Analytic gradients and gradient-driven workflows for
            // range-separated (non-double-hybrid) functionals are validated
            // end-to-end against PySCF on water/STO-3G HSE06:
            //   - Gradient components agree at <1e-6 Ha/Bohr for HF-2e-Exchange-LR
            //     (water STO-3G + 6-31G*); FD self-consistency <3e-7 Ha/Bohr.
            //   - Freq @ input geometry: max |Δ| = 2.17 cm^-1 vs PySCF analytic Hessian.
            //   - GeomOpt: final geometry within ~7e-4 Å, final energy within ~2e-5 Eh.
            //   - GeomOptFreq @ optimized geometry: max |Δ| = 6.78 cm^-1.
            // LinearResponse (RKS singlet/triplet, UKS spin-conserving, TDA
            // and Casida) agrees with PySCF 2.13.0 within 1e-4 eV per root on
            // water/STO-3G for HSE06, CAM-B3LYP and wB97X
            // (docs/RS_TDDFT.md, tests/pyscf/rs_tddft_references.py).
            // Double-hybrid PT2 paths and ImaginaryFollow for range-separated
            // functionals remain unvalidated.
            if (functionals.has_range_separation &&
                !functionals.has_double_hybrid_pt2)
            {
                switch (calculator._calculation)
                {
                case HartreeFock::CalculationType::LinearResponse:
                case HartreeFock::CalculationType::Gradient:
                case HartreeFock::CalculationType::Frequency:
                case HartreeFock::CalculationType::GeomOpt:
                case HartreeFock::CalculationType::GeomOptFrequency:
                    return {};
                default:
                    break;
                }
            }

            if (!functionals.has_range_separation &&
                !functionals.has_double_hybrid_pt2)
                return {};

            // U10 access is programmatic and Gradient-only. Neither normal
            // CLI supplies this ledger pointer; U11 acceptance precedes promotion.
            if(options.udh_gradient_validation && functionals.has_double_hybrid_pt2 &&
                !functionals.has_range_separation && calculator._scf._scf==HartreeFock::SCFType::UHF &&
                calculator._calculation==HartreeFock::CalculationType::Gradient)
            {
                if(calculator._solvation._model!=HartreeFock::SolvationModel::None)
                    return std::unexpected("UDH validation does not implement solvent response.");
                if(!calculator._mp2.frozen.empty() || calculator._mp2.use_ri ||
                    calculator._mp2.level_shift!=0.0 || !calculator._mp2.with_t2)
                    return std::unexpected("UDH validation requires all-active conventional unshifted PT2 with stored T2.");
                return {};
            }

            // Production UKS global-double-hybrid gradients are deliberately
            // narrower than the validation sidecar: only the conventional,
            // all-active UMP2 implementation and the independently qualified
            // V4 grid are admitted, for the gradient and the geometry
            // optimization and frequency workflows built on it.
            const bool gradient_workflow =
                calculator._calculation == HartreeFock::CalculationType::Gradient ||
                calculator._calculation == HartreeFock::CalculationType::GeomOpt ||
                calculator._calculation == HartreeFock::CalculationType::Frequency ||
                calculator._calculation == HartreeFock::CalculationType::GeomOptFrequency;
            if (functionals.has_double_hybrid_pt2 && !functionals.has_range_separation &&
                calculator._scf._scf == HartreeFock::SCFType::UHF && gradient_workflow)
            {
                if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                    return std::unexpected("UKS double-hybrid analytic gradients do not implement solvent response.");
                if (auto pt2 = validate_dh_gradient_pt2_options(calculator, "UKS"); !pt2)
                    return pt2;
                return validate_qualified_uks_dh_grid(calculator);
            }

            // Restricted global-double-hybrid Cartesian derivatives use the
            // validated literal Eq. (47) RHS/overlap and hybrid Eq. (46)
            // complement. Range-separated and UKS variants remain excluded.
            if (functionals.has_double_hybrid_pt2 && !functionals.has_range_separation &&
                calculator._scf._scf != HartreeFock::SCFType::UHF)
            {
                switch (calculator._calculation)
                {
                case HartreeFock::CalculationType::Gradient:
                case HartreeFock::CalculationType::GeomOpt:
                case HartreeFock::CalculationType::Frequency:
                case HartreeFock::CalculationType::GeomOptFrequency:
                    if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                        return std::unexpected("DFT double-hybrid analytic gradients do not implement solvent response.");
                    return validate_dh_gradient_pt2_options(calculator, "RKS");
                default:
                    break;
                }
            }

            return std::unexpected(
                std::format(
                    "{} currently supports only single-point energies for range-separated and double-hybrid functionals",
                    workflow_label(calculator._calculation)));
        }

        std::expected<InitializedFunctionals, std::string> initialize_functionals(
            HartreeFock::Calculator &calculator)
        {
            const DFT::XC::Spin spin = (calculator._scf._scf == HartreeFock::SCFType::UHF)
                                           ? DFT::XC::Spin::Polarized
                                           : DFT::XC::Spin::Unpolarized;

            const auto exchange_id = resolve_functional_id(
                calculator._dft._exchange,
                calculator._dft._exchange_id);
            if (!exchange_id)
                return std::unexpected("DFT exchange functional resolution failed: " + exchange_id.error());
            calculator._dft._exchange_id = *exchange_id;

            const auto correlation_id = resolve_functional_id(
                calculator._dft._correlation,
                calculator._dft._correlation_id);
            if (!correlation_id)
                return std::unexpected("DFT correlation functional resolution failed: " + correlation_id.error());
            calculator._dft._correlation_id = *correlation_id;

            auto exchange = initialize_functional(calculator._dft._exchange_id, spin);
            if (!exchange)
                return std::unexpected("DFT exchange functional initialization failed: " + exchange.error());

            auto correlation = initialize_functional(calculator._dft._correlation_id, spin);
            if (!correlation)
                return std::unexpected("DFT correlation functional initialization failed: " + correlation.error());

            // cam_coefficients() would fold these into the erf short-range
            // term, which is a different functional from the one named.
            if (exchange->has_non_erf_short_range_exchange())
                return std::unexpected(std::format(
                    "{} uses Yukawa or Gaussian screened exchange; "
                    "only erf range separation is implemented",
                    exchange->name()));

            const bool has_range_separation = exchange->is_range_separated();
            // Read before exchange is moved into the result below.
            const bool has_vv10 = exchange->has_vv10();
            const bool has_meta_gga = exchange->is_meta_gga_like() ||
                                      (!exchange->is_combined_exchange_correlation() && correlation->is_meta_gga_like());
            const double implemented_exact_exchange_coefficient =
                exchange->fock_exchange_coefficient();
            const double perturbative_correlation_coefficient =
                exchange->perturbative_correlation_coefficient();

            if (exchange->is_global_hybrid())
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format("{} exact exchange coefficient = {:.6f}",
                                exchange->name(),
                                exchange->exact_exchange_coefficient()));
            }
            else if (exchange->is_range_separated())
            {
                const auto cam = exchange->cam_coefficients();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format(
                        "{} range-separated exchange uses alpha(full-range) = {:.6f}, beta(short-range) = {:.6f}, omega = {:.6f}",
                        exchange->name(),
                        cam.alpha,
                        cam.beta,
                        cam.omega));
            }
            else if (std::abs(implemented_exact_exchange_coefficient) > 1.0e-14)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format("{} exact exchange coefficient = {:.6f}",
                                exchange->name(),
                                implemented_exact_exchange_coefficient));
            }

            if (std::abs(perturbative_correlation_coefficient) > 1.0e-14)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Double Hybrid :",
                    std::format("{} PT2 correlation coefficient = {:.6f}",
                                exchange->name(),
                                perturbative_correlation_coefficient));
            }

            if (exchange->is_combined_exchange_correlation())
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Correlation :",
                    std::format("Using {} as a combined XC functional; configured correlation is ignored",
                                exchange->name()));
            }

            return InitializedFunctionals{
                .exchange = std::move(*exchange),
                .correlation = std::move(*correlation),
                .implemented_exact_exchange_coefficient = implemented_exact_exchange_coefficient,
                .perturbative_correlation_coefficient = perturbative_correlation_coefficient,
                .has_range_separation = has_range_separation,
                .has_double_hybrid_pt2 = std::abs(perturbative_correlation_coefficient) > 1.0e-14,
                .has_meta_gga = has_meta_gga,
                .has_vv10 = has_vv10};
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
