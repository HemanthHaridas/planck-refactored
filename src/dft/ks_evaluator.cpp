// The KS evaluator (A3 S4, docs/DRIVER_SERVICES.md): one geometry,
// prepare -> KS SCF -> corrections -> energy and gradient. Moved unchanged from
// driver.cpp.
#include "ks_evaluator.h"

#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "basis/spherical.h"
#include "dft_gradient.h"
#include "dh_integrals.h"
#include "dh_pt2_gradient.h"
#include "dh_zvector.h"
#include "dft/analytic_hessian.h"
#include "freq/analytic_hessian.h"
#include "dispersion.h"
#include "gradient/gradient.h"
#include "io/logging.h"
#include "ks_potential.h"
#include "ks_response.h"
#include "ks_scf.h"
#include "post_hf/integrals.h"
#include "xc_grid.h"

namespace DFT::Driver
{
    namespace
    {

        bool dft_gradient_debug_enabled()
        {
            const char *value = std::getenv("PLANCK_DFT_GRADIENT_DEBUG");
            return value != nullptr && std::string(value) != "0";
        }

        void print_gradient_component_report(
            const std::string &label,
            const Eigen::Ref<const Eigen::MatrixXd> &gradient)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Gradient Debug :",
                std::format("{} component (Ha/Bohr)", label));
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format(
                        "  Atom {:3d}: {:14.8f}  {:14.8f}  {:14.8f}",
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
                "DFT Gradient Debug :",
                std::format("{} max|g| = {:.6e} Ha/Bohr", label, gmax));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Gradient Debug :",
                std::format("{} rms|g| = {:.6e} Ha/Bohr", label, grms));
            HartreeFock::Logger::blank();
        }

        Eigen::VectorXd flatten_gradient_atom_major(const Eigen::Ref<const Eigen::MatrixXd> &gradient)
        {
            Eigen::VectorXd flattened(gradient.rows() * gradient.cols());
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
                for (Eigen::Index axis = 0; axis < gradient.cols(); ++axis)
                    flattened(atom * gradient.cols() + axis) = gradient(atom, axis);
            return flattened;
        }

        // Restricted-KS Eq. (41)/(27) portion of the double-hybrid driver. The
        // returned direct J/K callbacks borrow `prepared`'s shell pairs, so that
        // storage must outlive the result; XC owns an immutable snapshot. This helper does not assemble derivative
        // integrals or a final nuclear gradient.
        struct DHEq41ZVectorProducts : Gradient::DHStationaryProducts
        {
            Gradient::DHEq41ResponseOperator response_operator;
            Eigen::MatrixXd z_ai;
            double residual_max_abs = 0.0;
            Gradient::DHZVectorStatistics solver;
        };

        [[nodiscard]] std::expected<DHEq41ZVectorProducts, std::string>
        build_dh_eq41_response_and_solve_zvector(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const RankGrid &rank_grid,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional,
            double exact_exchange_coefficient,
            const HartreeFock::Correlation::RMP2Result &pt2_result,
            const Eigen::MatrixXd &mo_coeff_cart,
            const Eigen::MatrixXd &density_cart,
            double c_pt2,
            const Gradient::DHZVectorOptions &solver_options = {});

        Eigen::MatrixXd rotate_gradient_rows(
            const Eigen::Ref<const Eigen::MatrixXd> &gradient,
            const Eigen::Matrix3d &rotation)
        {
            return (gradient * rotation).eval();
        }
    } // namespace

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


        // The KS SCF with its caller-owned inputs (A3 S3, decisions 2 and 3):
        // the dispersion energy and whether PT2 needs a stationary state.
        std::expected<Result, std::string> run_ks_scf_scaffold(
            HartreeFock::Calculator &calculator,
            PreparedSystem &prepared,
            const DFT::XC::Functional &x_functional,
            const DFT::XC::Functional &c_functional)
        {
            auto dispersion = DFT::Dispersion::compute(calculator);
            if (!dispersion)
                return std::unexpected(dispersion.error());
            return run_ks_scf(calculator, prepared, x_functional, c_functional,
                              KsScfInputs{
                                  .dispersion_energy = dispersion->energy,
                                  .require_pt2_stationarity =
                                      std::abs(x_functional.perturbative_correlation_coefficient()) > 1e-14});
        }

        std::expected<void, std::string> apply_post_ks_double_hybrid_correction(
            HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const InitializedFunctionals &functionals,
            Result &result,
            HartreeFock::Correlation::RMP2Result *restricted_pt2_result,
            HartreeFock::Correlation::UMP2Result *unrestricted_pt2_result)
        {
            if (std::abs(functionals.perturbative_correlation_coefficient) <= 1.0e-14 &&
                restricted_pt2_result==nullptr && unrestricted_pt2_result==nullptr)
                return {};

            std::expected<void, std::string> correction =
                calculator._scf._scf == HartreeFock::SCFType::UHF
                    ? [&]() -> std::expected<void, std::string>
                      {
                          if (restricted_pt2_result != nullptr)
                              return std::unexpected("DFT double-hybrid gradients support RKS only.");
                          auto mp2_res = HartreeFock::Correlation::ump2_kernel(calculator, shell_pairs, calculator._mp2);
                          if(mp2_res && unrestricted_pt2_result)
                              *unrestricted_pt2_result=*mp2_res;
                          return mp2_res
                                     ? HartreeFock::Correlation::apply_ump2_result(calculator, *mp2_res)
                                     : std::unexpected(mp2_res.error());
                      }()
                    : [&]() -> std::expected<void, std::string>
                      {
                          auto mp2_options=calculator._mp2;
                          mp2_options.compact_t2_storage=restricted_pt2_result!=nullptr;
                          auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calculator, shell_pairs, mp2_options);
                          if (!mp2_res) return std::unexpected(mp2_res.error());
                          auto applied=HartreeFock::Correlation::apply_rmp2_result(
                              calculator,*mp2_res,restricted_pt2_result==nullptr);
                          if (!applied) return std::unexpected(applied.error());
                          // Transfer rather than copy the sole amplitude owner
                          // into the gradient snapshot after its energy fields
                          // have been recorded on Calculator.
                          if (restricted_pt2_result != nullptr)
                              *restricted_pt2_result=std::move(*mp2_res);
                          return {};
                      }();
            if (!correction)
            {
                return std::unexpected(
                    "DFT double-hybrid perturbative correction failed: " + correction.error());
            }

            const double bare_pt2 = calculator._results.correlation_energy;
            const double scaled_pt2 =
                functionals.perturbative_correlation_coefficient * bare_pt2;

            calculator._results.correlation_energy = scaled_pt2;
            calculator._results.correlated_total_energy = calculator._results.total_energy + scaled_pt2;
            calculator._results.have_correlated_total_energy = true;

            result.total_energy += scaled_pt2;
            result.xc_energy += scaled_pt2;
            result.pt2_energy += scaled_pt2;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Double Hybrid :",
                std::format(
                    "{} PT2 coefficient = {:.6f}; bare MP2-like correction = {:.10f} Eh; scaled contribution = {:.10f} Eh",
                    functionals.exchange.name(),
                    functionals.perturbative_correlation_coefficient,
                    bare_pt2,
                    scaled_pt2));

            return {};
        }

        std::expected<Eigen::MatrixXd, std::string> compute_analytic_ks_gradient(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals)
        {
            const HartreeFock::Gradient::ExchangeGradientKernel exchange_kernel{
                .full_range_exchange_coefficient = functionals.exchange.fock_exchange_coefficient(),
                .short_range_exchange_coefficient = functionals.exchange.short_range_exchange_coefficient(),
                .range_separation_omega = functionals.exchange.range_separation_omega()};

            // Assemble the KS gradient as HF-like derivative terms plus the XC
            // grid derivative. Range separation only changes the exchange-kernel
            // metadata passed into the HF-like piece.
            const bool with_breakdown = dft_gradient_debug_enabled();
            auto wf_grad =
                calculator._scf._scf == HartreeFock::SCFType::UHF
                    ? HartreeFock::Gradient::compute_uks_gradient(calculator, prepared.shell_pairs, exchange_kernel, with_breakdown)
                    : HartreeFock::Gradient::compute_rks_gradient(calculator, prepared.shell_pairs, exchange_kernel, with_breakdown);
            if (!wf_grad)
                return std::unexpected("DFT Coulomb/exchange gradient failed: " + wf_grad.error());

            if (dft_gradient_debug_enabled())
            {
                if (const auto &breakdown = HartreeFock::Gradient::last_wavefunction_gradient_breakdown();
                    breakdown)
                {
                    print_gradient_component_report("HF-core+Pulay", breakdown->core_pulay);
                    print_gradient_component_report("HF-2e-Coulomb", breakdown->coulomb_two_electron);
                    print_gradient_component_report("HF-2e-Exchange-Full", breakdown->exchange_full_range);
                    print_gradient_component_report("HF-2e-Exchange-LR", breakdown->exchange_long_range_correction);
                    print_gradient_component_report("HF-2e-Exchange", breakdown->exchange_two_electron);
                    print_gradient_component_report("HF-2e", breakdown->two_electron);
                    print_gradient_component_report("HF-nuclear", breakdown->nuclear_repulsion);
                }
            }

            // The XC derivative runs on the Cartesian grid AOs: lift the stored
            // working-basis densities (identity in a Cartesian basis).
            auto P_alpha = HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                     calculator._info._scf.alpha.density);
            const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
            auto P_beta = uks ? HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                          calculator._info._scf.beta.density)
                              : std::expected<Eigen::MatrixXd, std::string>(Eigen::MatrixXd());
            if (!P_alpha || !P_beta)
                return std::unexpected("DFT XC nuclear gradient: " +
                                       (P_alpha ? P_beta.error() : P_alpha.error()));
            // The density, the XC values and the gradient on this rank's points.
            const RankGrid rank_grid(prepared);
            auto xc_grid = uks ? evaluate_xc_on_grid(*rank_grid.grid, *rank_grid.ao, *P_alpha, *P_beta,
                                                     functionals.exchange, functionals.correlation)
                               : evaluate_xc_on_grid(*rank_grid.grid, *rank_grid.ao, *P_alpha,
                                                     functionals.exchange, functionals.correlation);
            auto xc_grad =
                !xc_grid ? std::expected<Eigen::MatrixXd, std::string>(
                               std::unexpected("XC evaluation failed: " + xc_grid.error()))
                : uks ? DFT::Gradient::compute_xc_nuclear_gradient_uks(
                          calculator._molecule,
                          calculator._shells,
                          *rank_grid.grid,
                          *rank_grid.ao,
                          *xc_grid,
                          *P_alpha,
                          *P_beta)
                    : DFT::Gradient::compute_xc_nuclear_gradient_rks(
                          calculator._molecule,
                          calculator._shells,
                          *rank_grid.grid,
                          *rank_grid.ao,
                          *xc_grid,
                          *P_alpha);
            if (auto summed = rank_grid.reduce(xc_grad ? "" : xc_grad.error(), {xc_grad ? &*xc_grad : nullptr}); !summed)
                return std::unexpected("DFT XC nuclear gradient failed: " + summed.error());

            // VV10 (docs/META_GGA_SCOPE.md step 4) on its own grid, for the
            // total density: the ordinary XC nuclear gradient with the VV10
            // vrho / vsigma (basis-function motion, density at the moving
            // points, grid weights with dE/dw_i = rho_i (beta + F_i) =
            // rho_i (2 exc_i - beta)), plus the kernel's explicit dependence on
            // the point positions.
            if (prepared.vv10)
            {
                const auto &vv = *prepared.vv10;
                const Eigen::MatrixXd P_total = uks ? Eigen::MatrixXd(*P_alpha + *P_beta) : *P_alpha;
                auto density = evaluate_density_on_grid(vv.ao, P_total);
                if (!density)
                    return std::unexpected("VV10 gradient density: " + density.error());
                auto nlc = evaluate_vv10(vv.grid, density->total, vv.b, vv.C);
                if (!nlc)
                    return std::unexpected(nlc.error());
                const double beta = std::pow(3.0 / (vv.b * vv.b), 0.75) / 32.0;
                XCGridEvaluation shaped;
                shaped.density = *density;
                shaped.vrho = nlc->vrho;
                shaped.vsigma = nlc->vsigma;
                shaped.vtau.resize(vv.grid.points.rows(), 0);
                shaped.energy_density =
                    (density->total.rho.array() * (2.0 * nlc->exc.array() - beta)).matrix();
                // Points below the VV10 density threshold carry no VV10 energy.
                for (Eigen::Index p = 0; p < shaped.energy_density.size(); ++p)
                    if (density->total.rho(p) < 1e-8)
                        shaped.energy_density(p) = 0.0;
                auto basis_term = DFT::Gradient::compute_xc_nuclear_gradient_rks(
                    calculator._molecule, calculator._shells, vv.grid, vv.ao, shaped, P_total);
                if (!basis_term)
                    return std::unexpected("VV10 gradient: " + basis_term.error());
                auto coordinate_term = DFT::Gradient::compute_vv10_coordinate_gradient(
                    calculator._molecule, vv.grid, density->total, vv.b, vv.C);
                if (!coordinate_term)
                    return std::unexpected(coordinate_term.error());
                if (dft_gradient_debug_enabled())
                {
                    print_gradient_component_report("VV10-basis+weights", *basis_term);
                    print_gradient_component_report("VV10-coordinates", *coordinate_term);
                }
                *xc_grad += *basis_term + *coordinate_term;
            }

            if (dft_gradient_debug_enabled())
            {
                print_gradient_component_report("HF-like", *wf_grad);
                print_gradient_component_report("XC-grid", *xc_grad);
            }

            auto dispersion = DFT::Dispersion::compute(calculator);
            if (!dispersion)
                return std::unexpected(dispersion.error());
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("D3", dispersion->gradient);

            // C-PCM geometry response (docs/PCM_GEOMETRY.md step 4).
            auto pcm_grad = HartreeFock::Gradient::pcm_gradient(
                calculator, prepared.shell_pairs, prepared.pcm ? &*prepared.pcm : nullptr);
            if (!pcm_grad)
                return std::unexpected(pcm_grad.error());
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("PCM", *pcm_grad);

            calculator._results.gradient = *wf_grad + *xc_grad + dispersion->gradient + *pcm_grad;
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("KS-total", calculator._results.gradient);

            return calculator._results.gradient;
        }

        // One converged geometry, one PT2 amplitude snapshot. Returns rows in
        // the current working frame; only the standalone gradient caller rotates.
        std::expected<Eigen::MatrixXd, std::string> compute_analytic_dh_gradient(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            const HartreeFock::Correlation::RMP2Result &active_pt2)
        {
            // Frozen-core PT2 (mp2_frozen): the PT2 result spans the active
            // orbitals only, so run the gradient in the full KS frame with the
            // amplitudes embedded (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md step 2).
            const auto &scf = calculator._info._scf.alpha;
            std::optional<HartreeFock::Correlation::RMP2Result> full;
            if (active_pt2.n_occ + active_pt2.n_virt < scf.mo_coefficients.cols())
            {
                const auto &mol = calculator._molecule;
                auto embedded = Gradient::embed_dh_pt2_in_full_frame(active_pt2, scf.mo_coefficients,
                    scf.mo_energies, (mol.total_nuclear_charge() - mol.charge) / 2);
                if (!embedded)
                    return std::unexpected("DFT double-hybrid frozen-core frame: " + embedded.error());
                full = std::move(*embedded);
            }
            const HartreeFock::Correlation::RMP2Result &pt2_result = full ? *full : active_pt2;
            // Every DH term runs on Cartesian AOs: the grid, the direct J/K
            // response and the derivative integrals. In a spherical basis the
            // MO coefficients and the KS density are lifted once, here
            // (C_cart = Tᵀ C, P_cart = Tᵀ P T; the identity in Cartesian mode).
            // MO-space quantities are invariant, C_cartᵀ X_cart C_cart = Cᵀ X C,
            // and every AO quantity the PT2 part builds is a product of C
            // columns, so it is the exact lift (docs/DH_GRADIENT_EXTENSIONS_SCOPE.md
            // step 1). Only the MO ERI blocks, read from the working-basis AO
            // tensor, keep the working C.
            const Eigen::MatrixXd C = HartreeFock::BasisFunctions::mos_to_cartesian(
                calculator._shells, pt2_result.mo_coeff);
            auto P = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.alpha.density);
            if (!P)
                return std::unexpected("DFT double-hybrid density lift failed: " + P.error());
            // Default options: matrix-free GMRES. The dense backend is a test oracle only.
            const Gradient::DHZVectorOptions z_options;
            const RankGrid rank_grid(prepared);
            auto zvector = build_dh_eq41_response_and_solve_zvector(
                calculator, prepared, rank_grid, functionals.exchange, functionals.correlation,
                functionals.implemented_exact_exchange_coefficient,
                pt2_result, C, *P, functionals.perturbative_correlation_coefficient, z_options);
            if (!zvector)
                return std::unexpected("DFT double-hybrid Z-vector construction failed: " + zvector.error());
            auto derivatives = build_dh_eq33_derivative_integrals(calculator);
            if (!derivatives)
                return std::unexpected("DFT double-hybrid derivative-integral construction failed: " + derivatives.error());
            // XC-II runs per AO block, each with its own AO Hessian.
            const Gradient::DHEq33XCFixedDensityInputs xc_inputs{
                &calculator._molecule, &calculator._shells, rank_grid.grid.get(),
                rank_grid.ao.get(), *P,
                &functionals.exchange, &functionals.correlation};
            const auto workspace = std::make_shared<const Gradient::DHGradientGeometryWorkspace>(
                Gradient::DHGradientGeometryWorkspace{{}, std::move(*derivatives)});
            const Gradient::DHGradientDriverInputs contract_inputs{
                &pt2_result, functionals.perturbative_correlation_coefficient,
                C, pt2_result.mo_energy, workspace,
                zvector->response_operator, zvector->z_ai, xc_inputs, pt2_result.mo_coeff};
            auto contract = Gradient::build_dh_gradient_driver_contract(contract_inputs,
                std::move(static_cast<Gradient::DHStationaryProducts &>(*zvector)));
            // XC-II, the contract's last term, holds this rank's grid points only.
            auto *xc_ii = contract ? &contract->xc_ii_gradient : nullptr;
            auto summed = xc_ii
                ? rank_grid.reduce("", {&xc_ii->p_side_fixed, &xc_ii->d_side_ao, &xc_ii->becke_partition,
                                        &xc_ii->point_translation, &xc_ii->total})
                : rank_grid.reduce(contract.error(), {});
            if (!summed)
                return std::unexpected("DFT double-hybrid gradient contract failed: " + summed.error());
            const auto contract_action = Gradient::apply_dh_eq27_hessian(
                zvector->z_ai, C.leftCols(pt2_result.n_occ),
                C.rightCols(pt2_result.n_virt), pt2_result.mo_energy,
                zvector->response_operator);
            if (!contract_action) return std::unexpected(contract_action.error());
            const double contract_residual = (contract_action->total_ai +
                contract->lagrangian_rhs.total_ai).cwiseAbs().maxCoeff();
            if (!std::isfinite(contract_residual) || contract_residual > 1e-9)
                return std::unexpected("DH contract Z residual failure.");
            const auto pt2_correction = Gradient::build_dh_eq33_pt2_correction_gradient(*contract);
            if (!pt2_correction)
                return std::unexpected("DFT double-hybrid Eq. 33 correction assembly failed: " + pt2_correction.error());
            auto ks_gradient = compute_analytic_ks_gradient(calculator, prepared, functionals);
            if (!ks_gradient)
                return std::unexpected("DFT double-hybrid KS gradient failed: " + ks_gradient.error());
            if (ks_gradient->rows() != pt2_correction->total.rows() ||
                ks_gradient->cols() != 3 || pt2_correction->total.cols() != 3 ||
                !ks_gradient->allFinite() || !pt2_correction->total.allFinite())
                return std::unexpected("DFT double-hybrid gradient has invalid dimensions or values.");
            return Eigen::MatrixXd(*ks_gradient + pt2_correction->total);
        }

        // UKS counterpart of compute_analytic_dh_gradient: KS gradient plus the
        // UMP2 correction, both in the current working frame. Returns the whole
        // result because the validation sidecar reads its pieces.
        std::expected<UDHGradientResult, std::string> compute_analytic_udh_gradient(
            HartreeFock::Calculator &calculator,
            PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            const HartreeFock::Correlation::UMP2Result &pt2)
        {
            auto correction = build_udh_gradient_correction(calculator, prepared, functionals.exchange,
                functionals.correlation, pt2, functionals.perturbative_correlation_coefficient);
            if (!correction) return std::unexpected(correction.error());
            auto ks = compute_analytic_ks_gradient(calculator, prepared, functionals);
            if (!ks) return std::unexpected(ks.error());
            if (ks->rows() != correction->correction.rows() || ks->cols() != 3 || !ks->allFinite())
                return std::unexpected("UDH driver: invalid KS/correction result shape");
            correction->ks = *ks;
            correction->total = *ks + correction->correction;
            return correction;
        }

        // Optimizers read current_total_energy() after this callback. Keep the
        // scaled PT2 energy and its full derivative at exactly the same geometry.
        // No C, epsilon, amplitudes, Z or derivative arrays survive a displacement.

        // `properties` non-null: also the IR/Raman property vector of this
        // SCF (Freq::vibrational_properties: the dipole, plus the CPKS α when
        // `raman`), left empty for a double hybrid, whose dipole needs the PT2
        // relaxed density (docs/IR_RAMAN_SPECTRA.md).
        std::expected<Eigen::MatrixXd, std::string> run_analytic_gradient_current_geometry(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            Eigen::VectorXd *properties)
        {
            auto prepared = prepare_current_geometry(calculator, true);
            if (!prepared)
                return std::unexpected(prepared.error());
            auto result = run_ks_scf_scaffold(
                calculator, *prepared, functionals.exchange, functionals.correlation);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return std::unexpected("KS-SCF did not converge during analytic gradient evaluation");

            if (functionals.has_double_hybrid_pt2 &&
                calculator._scf._scf == HartreeFock::SCFType::UHF)
            {
                HartreeFock::Correlation::UMP2Result pt2;
                if (auto applied = apply_post_ks_double_hybrid_correction(
                        calculator, prepared->shell_pairs, functionals, *result, nullptr, &pt2);
                    !applied)
                    return std::unexpected(applied.error());
                auto udh = compute_analytic_udh_gradient(calculator, *prepared, functionals, pt2);
                if (!udh)
                    return std::unexpected(udh.error());
                calculator._results.gradient = udh->total;
                return udh->total;
            }

            HartreeFock::Correlation::RMP2Result pt2_result;
            if (auto correction = apply_post_ks_double_hybrid_correction(
                    calculator, prepared->shell_pairs, functionals, *result,
                    functionals.has_double_hybrid_pt2 ? &pt2_result : nullptr);
                !correction)
                return std::unexpected(correction.error());

            auto gradient = functionals.has_double_hybrid_pt2
                ? compute_analytic_dh_gradient(calculator, *prepared, functionals, pt2_result)
                : compute_analytic_ks_gradient(calculator, *prepared, functionals);
            if (!gradient)
                return std::unexpected(gradient.error());
            calculator._results.gradient = *gradient;
            if (properties && !functionals.has_double_hybrid_pt2)
            {
                const std::function<std::expected<Eigen::Matrix3d, std::string>()> alpha = [&]
                { return compute_ks_polarizability(calculator, *prepared, functionals); };
                auto p = HartreeFock::Freq::vibrational_properties(
                    calculator, calculator._output._raman ? &alpha : nullptr);
                if (!p)
                    return std::unexpected(p.error());
                *properties = std::move(*p);
            }
            return gradient;
        }

        HartreeFock::Opt::GradientRunner make_gradient_runner(const InitializedFunctionals &functionals)
        {
            return [&](HartreeFock::Calculator &inner) -> std::expected<Eigen::VectorXd, std::string>
            {
                auto gradient = run_analytic_gradient_current_geometry(inner, functionals);
                if (!gradient)
                    return std::unexpected(gradient.error());
                return flatten_gradient_atom_major(*gradient);
            };
        }

        HartreeFock::Freq::DisplacementRunner make_displacement_runner(const InitializedFunctionals &functionals)
        {
            return [&](HartreeFock::Calculator &inner)
                -> std::expected<HartreeFock::Freq::DisplacedResult, std::string>
            {
                HartreeFock::Freq::DisplacedResult r;
                auto g = run_analytic_gradient_current_geometry(inner, functionals, &r.properties);
                if (!g)
                    return std::unexpected(g.error());
                r.gradient = std::move(*g);
                return r;
            };
        }

    namespace
    {
    std::expected<DHEq41ZVectorProducts, std::string>
    build_dh_eq41_response_and_solve_zvector(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const RankGrid &rank_grid,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        double exact_exchange_coefficient,
        const HartreeFock::Correlation::RMP2Result &pt2_result,
        const Eigen::MatrixXd &mo_coeff_cart,
        const Eigen::MatrixXd &density_cart,
        double c_pt2,
        const Gradient::DHZVectorOptions &solver_options)
    {
        if (calculator._scf._scf == HartreeFock::SCFType::UHF || calculator._info._scf.is_uhf ||
            !calculator._info._is_converged || !std::isfinite(exact_exchange_coefficient) ||
            exact_exchange_coefficient < 0.0 || !std::isfinite(c_pt2))
            return std::unexpected("DH Eq. 41/Z-vector: converged restricted KS inputs are required.");
        // Cartesian AOs (the caller's lift); the working-basis C only for the
        // MO ERI blocks below.
        const Eigen::MatrixXd &density = density_cart;
        const Eigen::Index nao = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const Eigen::Index nwork = static_cast<Eigen::Index>(calculator.working_nbasis());
        const int nocc = pt2_result.n_occ;
        const int nvirt = pt2_result.n_virt;
        if (nocc <= 0 || nvirt <= 0 || density.rows() != nao || density.cols() != nao ||
            mo_coeff_cart.rows() != nao || mo_coeff_cart.cols() != nocc + nvirt ||
            pt2_result.mo_coeff.rows() != nwork || pt2_result.mo_coeff.cols() != nocc + nvirt ||
            pt2_result.mo_energy.size() != nocc + nvirt)
            return std::unexpected(std::format(
                "DH Eq. 41/Z-vector: inconsistent KS density or PT2 orbital dimensions (nocc {}, nvirt {}, "
                "density {}x{}, Cartesian C {}x{}, working C {}x{}, eps {}; Cartesian {}, working {}).",
                nocc, nvirt, density.rows(), density.cols(), mo_coeff_cart.rows(), mo_coeff_cart.cols(),
                pt2_result.mo_coeff.rows(), pt2_result.mo_coeff.cols(), pt2_result.mo_energy.size(), nao, nwork));

        const Gradient::DHEq41XCInputs xc_inputs{
            rank_grid.grid.get(), rank_grid.ao, density,
            &exchange_functional, &correlation_functional};
        auto xc_part = Gradient::make_dh_eq41_xc_response_callback(xc_inputs);
        if (auto ready = rank_grid.reduce(xc_part ? "" : xc_part.error(), {}); !ready)
            return std::unexpected("DH Eq. 41/Z-vector: XC response construction failed: " + ready.error());
        const Gradient::DHResponseFn xc_response = [rank_grid, part = std::move(*xc_part)](
            const Eigen::Ref<const Eigen::MatrixXd> &d) -> std::expected<Eigen::MatrixXd, std::string>
        {
            auto v = part(d);
            if (auto summed = rank_grid.reduce(v ? "" : v.error(), {v ? &*v : nullptr}); !summed)
                return std::unexpected(summed.error());
            return v;
        };
        // Under RI-JK the fitted operator the SCF used.
        auto fitted = make_dh_fitted_response(calculator);
        if (!fitted)
            return std::unexpected("DH Eq. 41/Z-vector: " + fitted.error());
        const auto response = Gradient::make_dh_eq41_direct_eri_response_operator({
            &prepared.shell_pairs, static_cast<std::size_t>(nao), calculator._integral._engine,
            calculator._integral._tol_eri,
            calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr,
            exact_exchange_coefficient, xc_response, fitted->coulomb, fitted->exchange});
        if (!response)
            return std::unexpected("DH Eq. 41/Z-vector: direct response construction failed: " + response.error());

        DHEq41ZVectorProducts out;
        out.response_operator = *response;

        // The integrals the PT2 energy used: fitted under mp2_use_ri.
        std::vector<double> eri_local;
        auto eq40_source = dh_eq40_integral_source(calculator, prepared.shell_pairs, eri_local);
        if (!eq40_source) return std::unexpected(eq40_source.error());
        if (eq40_source->nao != static_cast<std::size_t>(nwork))
            return std::unexpected("DH Eq. 40: integral source is not in the working basis.");
        auto direct_blocks=build_dh_eq40_mo_eri_blocks(*eq40_source,
            pt2_result.mo_coeff.leftCols(nocc),pt2_result.mo_coeff.rightCols(nvirt),
            pt2_result.mo_coeff.leftCols(nocc),pt2_result.mo_coeff.rightCols(nvirt));
        if(!direct_blocks) return std::unexpected("DH Eq. 40 direct MO sector construction failed.");
        auto stationary = Gradient::build_dh_stationary_products(
            pt2_result, c_pt2, mo_coeff_cart, out.response_operator, *direct_blocks);
        if (!stationary) return std::unexpected(stationary.error());
        // The production compact path must transfer amplitudes through the
        // non-resident canonical tile source. Keep this guard at the driver
        // boundary: lower-level stationary builders also support deliberately
        // noncanonical raw tensors used by algebraic component tests.
        const auto amplitude_ownership=Gradient::audit_dh_amplitude_ownership(
            pt2_result,stationary->amplitudes);
        if (!amplitude_ownership.passes_production())
            return std::unexpected("DH amplitude ownership contract failed: canonical compact "
                                   "PT2 data must not retain raw, packed, or tilde amplitudes.");
        static_cast<Gradient::DHStationaryProducts &>(out) = std::move(*stationary);
        // Eq. (40)'s compressed external plus internal form is equivalent to
        // the literal four-coefficient Eq. (47) derivative.  The builder
        // above returns that literal derivative in `three_external`; adding
        // `three_internal` once more double-counts it. The production call
        // skips that excluded bracket and uses the validated literal RHS.
        const Eigen::MatrixXd c_occ = mo_coeff_cart.leftCols(nocc);
        const Eigen::MatrixXd c_virt = mo_coeff_cart.rightCols(nvirt);

        auto solved=Gradient::solve_dh_zvector(out.lagrangian_rhs.total_ai,
            c_occ,c_virt,pt2_result.mo_energy,out.response_operator,solver_options);
        if (!solved) return std::unexpected(solved.error());
        out.z_ai=std::move(solved->z_ai);
        out.residual_max_abs=solved->residual_max_abs;
        out.solver=std::move(static_cast<Gradient::DHZVectorStatistics &>(*solved));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,"DH Z-vector :",
            std::format("GMRES pairs={} iterations={} actions={} restarts={} residual={:.3e} "
                        "krylov_matrix_bytes={} seconds={:.6f}",
                nocc*nvirt,out.solver.iterations,out.solver.action_count,out.solver.restarts,
                out.residual_max_abs,out.solver.krylov_matrix_bytes,out.solver.elapsed_seconds));
        return out;
    }

    } // namespace

    std::optional<std::string> analytic_ks_hessian_refusal(
        const HartreeFock::Calculator &calc, const InitializedFunctionals &f)
    {
        if (calc._scf._scf != HartreeFock::SCFType::RHF && calc._scf._scf != HartreeFock::SCFType::UHF)
            return "the analytic KS Hessian is RKS and UKS only";
        if (f.has_double_hybrid_pt2)
            return "double hybrids need second-order response";
        if (f.has_meta_gga || f.has_vv10)
            return "meta-GGA and VV10 functionals are not implemented";
        if (calc._solvation._model != HartreeFock::SolvationModel::None)
            return "PCM is not implemented";
        if (calc._scf._ri_jk)
            return "RI-JK is not implemented";
        if (calc._output._raman)
            return "Raman activities are not implemented";
        // The grid-weight derivatives are left out (scope decision (a)): on the
        // default grid that costs ≤ 0.1 cm⁻¹, on `coarse` up to 19 cm⁻¹, and
        // `normal`, the other policies and the overrides are unmeasured.
        const auto grid = resolve_calculator_grid_spec(calc);
        if (!grid)
            return "grid resolution failed: " + grid.error();
        if (grid->pruning_policy != DFT::GridPruningPolicy::PySCFNWChem213 ||
            (grid->request.level != DFT::GridLevel::Fine && grid->request.level != DFT::GridLevel::UltraFine) ||
            grid->request.radial_points != 0 || grid->request.angular_points != 0)
            return "it needs grid fine or ultrafine with the default grid_policy (pyscf-nwchem-2.13) and no "
                   "grid_radial_points / grid_angular_points override: it leaves out the grid-weight "
                   "derivatives, which are measured to be negligible only there "
                   "(docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md)";
        return std::nullopt;
    }

    std::expected<HartreeFock::Freq::HessianResult, std::string> compute_analytic_ks_hessian(
        HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
    {
        if (auto why = analytic_ks_hessian_refusal(calculator, functionals))
            return std::unexpected("hessian analytic: " + *why + "; use hessian numerical.");
        // On the converged reference in place, as the HF analytic Hessian and
        // the analytic KS gradient: only the quadrature is rebuilt, so the
        // wavefunction, the frame, the symmetry and the published results stay.
        // Every caller arrives from a converged single point or from an
        // optimizer whose last SCF is at the current geometry.
        if (!calculator._info._is_converged)
            return std::unexpected("analytic KS Hessian: needs a converged KS reference at this geometry");
        auto prepared = prepare_quadrature_for_calculator(calculator);
        if (!prepared)
            return std::unexpected(prepared.error());

        // The grid layer works on Cartesian AOs (as the KS potential): the
        // density goes there, matrices come back to the working basis.
        const auto &shells = calculator._shells;
        const auto &mol = calculator._molecule;
        const auto &grid = prepared->molecular_grid;
        const auto &ao = prepared->ao_blocks_shared();
        const auto fail = [](const std::string &e) { return std::unexpected("analytic KS Hessian: " + e); };
        // RKS: the total density with unpolarized functionals; UKS: α and β
        // with polarized ones (steps 2.2 and 3.2).
        const bool uks = calculator._info._scf.is_uhf;
        std::vector<Eigen::MatrixXd> P_cart;
        for (const auto *ch : {&calculator._info._scf.alpha, &calculator._info._scf.beta})
        {
            if (!uks && ch == &calculator._info._scf.beta)
                break;
            auto Pc = HartreeFock::BasisFunctions::to_cartesian(shells, ch->density);
            if (!Pc)
                return fail(Pc.error());
            P_cart.push_back(std::move(*Pc));
        }
        auto atoms_bf = Gradient::atom_bf_lists(mol, shells);
        if (!atoms_bf)
            return fail(atoms_bf.error());
        std::vector<int> ao_atom(static_cast<std::size_t>(ao->nbasis()));
        for (std::size_t a = 0; a < atoms_bf->size(); ++a)
            for (const int mu : (*atoms_bf)[a])
                ao_atom[static_cast<std::size_t>(mu)] = static_cast<int>(a);
        // Per screened AO block: the AO Hessian and third derivatives are never
        // held for the whole grid (they were 10 GB on 9-atom ethanol / 6-31G*).
        auto xc = ks_xc_nuclear_terms(grid, prepared->ao_blocks(), shells, ao_atom, mol.natoms, P_cart,
                                      functionals.exchange, functionals.correlation);
        if (!xc)
            return fail(xc.error());
        std::optional<RKSXCKernel> rks_kernel;
        std::optional<UKSXCKernel> uks_kernel;
        if (uks)
        {
            auto k = prepare_uks_xc_kernel(grid, ao, P_cart[0], P_cart[1], functionals.exchange, functionals.correlation);
            if (!k)
                return fail(k.error());
            uks_kernel = std::move(*k);
        }
        else
        {
            auto k = prepare_rks_xc_kernel(grid, ao, P_cart[0], functionals.exchange, functionals.correlation);
            if (!k)
                return fail(k.error());
            rks_kernel = std::move(*k);
        }

        HartreeFock::Freq::KSHessianTerms ks;
        ks.exact_exchange = functionals.implemented_exact_exchange_coefficient;
        ks.short_range_exchange = functionals.exchange.short_range_exchange_coefficient();
        ks.omega = functionals.exchange.range_separation_omega();
        ks.xc_hessian = std::move(xc->hessian);
        for (const auto &V : xc->fock)
        {
            auto W = HartreeFock::BasisFunctions::to_working(shells, V);
            if (!W)
                return fail(W.error());
            ks.xc_fock.push_back(std::move(*W));
        }
        // RKS: one total density per perturbation; UKS: (α, β) pairs at 2m, 2m + 1;
        // either way all of them in one threaded grid pass (apply_batch).
        ks.fxc = [&](const std::vector<Eigen::MatrixXd> &D) -> std::expected<std::vector<Eigen::MatrixXd>, std::string>
        {
            std::vector<Eigen::MatrixXd> Dc, out;
            for (const auto &d : D)
            {
                auto dc = HartreeFock::BasisFunctions::to_cartesian(shells, d);
                if (!dc)
                    return std::unexpected(dc.error());
                Dc.push_back(std::move(*dc));
            }
            std::vector<Eigen::MatrixXd> V;
            if (uks)
            {
                std::vector<Eigen::MatrixXd> Da, Db;
                for (std::size_t m = 0; m + 1 < Dc.size(); m += 2)
                {
                    Da.push_back(std::move(Dc[m]));
                    Db.push_back(std::move(Dc[m + 1]));
                }
                auto v = uks_kernel->apply_batch(Da, Db);
                if (!v)
                    return std::unexpected(v.error());
                for (auto &[va, vb] : *v)
                {
                    V.push_back(std::move(va));
                    V.push_back(std::move(vb));
                }
            }
            else
            {
                auto v = rks_kernel->apply_batch(Dc);
                if (!v)
                    return std::unexpected(v.error());
                V = std::move(*v);
            }
            for (const auto &v : V)
            {
                auto w = HartreeFock::BasisFunctions::to_working(shells, v);
                if (!w)
                    return std::unexpected(w.error());
                out.push_back(std::move(*w));
            }
            return out;
        };

        HartreeFock::Freq::AnalyticHessianExtras extras;
        auto H = HartreeFock::Freq::analytic_rhf_hessian(calculator, prepared->shell_pairs, &extras, &ks);
        if (!H)
            return std::unexpected(H.error());
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                     std::format("max |H - H^T| before symmetrizing {:.3e} Ha/Bohr^2", extras.asymmetry));
        if (extras.dipole_interchange >= 0.0)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                         std::format("dipole derivatives, nuclear vs field response: max diff {:.3e} a.u.",
                                                     extras.dipole_interchange));
        // D3/D4 depend on the nuclei alone: their Hessian is an additive block
        // with no orbital response (Open Work item 12a).
        auto H_disp = Dispersion::hessian(calculator);
        if (!H_disp)
            return fail(H_disp.error());
        HartreeFock::Freq::HessianResult result;
        result.hessian = std::move(*H) + *H_disp;
        result.property_derivatives = std::move(extras.property_derivatives);
        HartreeFock::Freq::vibrational_analysis(result, calculator);
        HartreeFock::Freq::vibrational_intensities(result, calculator);
        return result;
    }
} // namespace DFT::Driver
