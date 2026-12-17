#include "capabilities.h"

#include <cmath>
#include <format>
#include <string>
#include <string_view>

#include "io/logging.h"
#include "prepared_system.h"

// What each KS workflow supports, checked before any computation (A3 S6,
// docs/DRIVER_SERVICES_SCOPE.md). Moved unchanged from driver.cpp.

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
    } // namespace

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

    namespace
    {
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
    } // namespace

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

} // namespace DFT::Driver
