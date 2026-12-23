#include "capabilities.h"

#include <cmath>
#include <format>
#include <string>

#include "io/logging.h"
#include "prepared_system.h"

// What each KS workflow supports, checked before any computation (A3 S6,
// docs/DRIVER_SERVICES_SCOPE.md). The rules that do not depend on the functional
// are in scf/capabilities.cpp.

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
            case HartreeFock::CalculationType::TransitionState:
                return "transition-state optimization";
            case HartreeFock::CalculationType::Irc:
                return "the IRC";
            case HartreeFock::CalculationType::TsIrc:
                return "transition-state optimization + IRC";
            }

            return "this workflow";
        }
    } // namespace

    namespace
    {
        // The DH gradient Lagrangian (RKS and UKS) is all-active, conventional,
        // unshifted PT2 with stored T2. Any other PT2 option changes the energy
        // but not the gradient: frozen core missed its own energy FD by 6.2e-5
        // Ha/Bohr and RI by 4.8e-7 on water/STO-3G B2PLYP before this check.
        std::expected<void, std::string> validate_dh_gradient_pt2_options(
            const HartreeFock::Calculator &calculator)
        {
            const auto &mp2 = calculator._mp2;
            // RKS runs frozen-core PT2 in the full KS frame
            // (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md step 2); UKS not yet.
            const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
            const char *reason = uks && !mp2.frozen.empty() ? "mp2_frozen (frozen-core PT2) with UKS"
                                 : mp2.use_ri              ? "mp2_use_ri (RI PT2)"
                                 : mp2.level_shift != 0.0  ? "mp2_level_shift"
                                 : !mp2.with_t2            ? "mp2_with_t2 .false."
                                                           : nullptr;
            if (reason == nullptr)
                return {};
            return std::unexpected(std::format(
                "Double-hybrid analytic gradients do not support {}; they require "
                "all-active conventional unshifted PT2 with stored T2.",
                reason));
        }

        // B2 (docs/CAPABILITIES.md): what each functional feature restricts. A
        // functional can have several (wB97M-V is a range-separated VV10
        // meta-GGA); a request runs when every row it matches allows it. A
        // feature without restrictions needs no row.
        struct FunctionalSupport
        {
            const char *name;
            bool (*matches)(const InitializedFunctionals &);
            bool gradient;       // and geometry optimization and frequencies
            bool tddft;
            bool orbital_hessian; // SOSCF and stability analysis
            bool polarizability; // and Raman
            bool spherical_gradient;
            bool pcm_gradient;
            bool ri_jk;
            const char *why;
        };

        constexpr FunctionalSupport FUNCTIONAL_SUPPORT[] = {
            // name, matches,
            //  gradient tddft  orb.Hess. polar. sph.grad. pcm.grad. ri_jk
            {"VV10", [](const InitializedFunctionals &f) { return f.has_vv10; },
             true, false, false, false, true, true, true,
             "the response kernels have no VV10 term"},
            {"Global double-hybrid",
             [](const InitializedFunctionals &f) { return f.has_double_hybrid_pt2 && !f.has_range_separation; },
             true, false, true, false, true, false, false,
             "the PT2 part is not implemented there"},
            {"Range-separated double-hybrid",
             [](const InitializedFunctionals &f) { return f.has_double_hybrid_pt2 && f.has_range_separation; },
             false, false, true, false, false, false, false,
             "only their single-point energies are implemented"},
        };
    } // namespace

    std::expected<void, std::string> validate_functional_support(
        const HartreeFock::Calculator &calculator,
        const InitializedFunctionals &functionals, const Options &options)
    {
        using HartreeFock::CalculationType;
        const auto calc = calculator._calculation;
        if (calc == CalculationType::ImaginaryFollow)
            return std::unexpected("DFT imaginary-mode following is not implemented yet");
        if (functionals.has_meta_gga && functionals.has_double_hybrid_pt2)
            return std::unexpected("meta-GGA parts in a double-hybrid functional are not supported "
                                   "(docs/META_GGA_SCOPE.md, out of scope).");

        const auto &scf = calculator._scf;
        const bool tddft = calc == CalculationType::LinearResponse;
        const bool gradient = calc != CalculationType::SinglePoint && !tddft;
        const bool spherical = calculator._basis._basis == HartreeFock::BasisType::Spherical;
        const bool pcm = calculator._solvation._model != HartreeFock::SolvationModel::None;

        // What the input asks for, and the column that has to allow it.
        const struct
        {
            bool requested;
            bool FunctionalSupport::*allowed;
            std::string what;
        } requests[] = {
            {gradient, &FunctionalSupport::gradient, workflow_label(calc)},
            {tddft, &FunctionalSupport::tddft, workflow_label(calc)},
            {scf._scf_soscf_diis_tol > 0.0 || scf._scf_soscf_start > 0 || scf._scf_soscf_auto_stall > 0,
             &FunctionalSupport::orbital_hessian, "SOSCF"},
            {scf._stability_check || scf._stability_follow, &FunctionalSupport::orbital_hessian, "stability analysis"},
            {calculator._output._polarizability || calculator._output._raman,
             &FunctionalSupport::polarizability, "polarizability or Raman"},
            {gradient && spherical, &FunctionalSupport::spherical_gradient,
             workflow_label(calc) + " with basis_type spherical"},
            {gradient && pcm, &FunctionalSupport::pcm_gradient, workflow_label(calc) + " with PCM"},
            {scf._ri_jk, &FunctionalSupport::ri_jk, "RI-JK (scf_ri_jk)"},
        };
        for (const FunctionalSupport &row : FUNCTIONAL_SUPPORT)
            if (row.matches(functionals))
                for (const auto &request : requests)
                    if (request.requested && !(row.*request.allowed))
                        return std::unexpected(std::format("{} functionals do not support {}: {}.",
                                                           row.name, request.what, row.why));

        // RI-JK (docs/RI_JK_ROUTINE.md steps 12-18): whatever would still build
        // exact J or K is refused.
        if (scf._ri_jk)
        {
            if (calculator._mp2.ri_basis_name.empty())
                return std::unexpected("RI-JK SCF (scf_ri_jk) needs an auxiliary basis: set mp2_ri_basis.");
            if (tddft || pcm)
                return std::unexpected("RI-JK (scf_ri_jk) in planck-dft does not support " +
                                       (tddft ? workflow_label(calc) : std::string("PCM")) +
                                       ". Disable RI-JK (scf_ri_jk false).");
        }

        // Numerical preconditions of the gradients the table admits.
        if (gradient && functionals.has_meta_gga)
            if (auto grid = validate_qualified_meta_gga_grid(calculator); !grid)
                return grid;
        if (gradient && functionals.has_double_hybrid_pt2)
        {
            if (auto pt2 = validate_dh_gradient_pt2_options(calculator); !pt2)
                return pt2;
            // The validation sidecar compares grids, so it may run on any.
            const bool validation = options.udh_gradient_validation && calc == CalculationType::Gradient;
            if (scf._scf == HartreeFock::SCFType::UHF && !validation)
                return validate_qualified_uks_dh_grid(calculator);
        }
        return {};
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
