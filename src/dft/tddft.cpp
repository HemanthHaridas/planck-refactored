#include "tddft.h"

#include "analytic_hessian.h"
#include "ks_orbital_hessian.h"
#include "ks_potential.h"
#include "ks_response.h"
#include "tddft_exchange.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <string>

#include "base/rotation_block.h"
#include "integrals/base.h"
#include "integrals/multipole.h"
#include "io/logging.h"
#include "post_hf/integrals.h"
#include "basis/spherical.h"

namespace DFT
{

    namespace
    {
        // Defined further down in this anonymous namespace (A3 S0: no caller
        // outside driver.cpp). ResponseExcitationSpace and ResponseEigenpair
        // stay in driver.h for response_packing.h and its test.
        Eigen::MatrixXd transition_density_matrix(
            const Eigen::Ref<const Eigen::VectorXd> &occupied,
            const Eigen::Ref<const Eigen::VectorXd> &virtual_orbital);

        // TDDFT XC kernel blocks: the analytic f_xc (prepare_uks_xc_kernel) applied
        // to each (occ,virt) transition density in `spaces`, projected onto every
        // target space. Expects polarized functionals and Cartesian AO quantities.
        // It used to be a central difference of V_xc, which broke on the
        // discontinuous wPBEh (HSE) potential (docs/WPBEH_S_SCALING_SCOPE.md).
        std::expected<std::vector<std::vector<Eigen::MatrixXd>>, std::string> build_unrestricted_xc_kernel_blocks(
            const PreparedSystem &prepared,
            const std::vector<ResponseExcitationSpace> &spaces,
            const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
            const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional);

        std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_closed_shell_xc_kernel_blocks(
            const PreparedSystem &prepared,
            const ResponseExcitationSpace &space,
            const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional);

        std::string linear_response_method_label(HartreeFock::LinearResponseMethod method)
        {
            switch (method)
            {
            case HartreeFock::LinearResponseMethod::TDA:
                return "TDA";
            case HartreeFock::LinearResponseMethod::Casida:
                return "full Casida";
            }

            return "unknown";
        }

        std::string linear_response_spin_label(HartreeFock::LinearResponseSpin spin)
        {
            switch (spin)
            {
            case HartreeFock::LinearResponseSpin::Auto:
                return "auto";
            case HartreeFock::LinearResponseSpin::Singlet:
                return "singlet";
            case HartreeFock::LinearResponseSpin::Triplet:
                return "triplet";
            case HartreeFock::LinearResponseSpin::SpinConserving:
                return "spin-conserving";
            }

            return "unknown";
        }

    // Declared at the top of this anonymous namespace.
    Eigen::MatrixXd transition_density_matrix(
        const Eigen::Ref<const Eigen::VectorXd> &occupied,
        const Eigen::Ref<const Eigen::VectorXd> &virtual_orbital)
    {
        const Eigen::MatrixXd unsymmetrized = occupied * virtual_orbital.transpose();
        return (0.5 * (unsymmetrized + unsymmetrized.transpose())).eval();
    }

    std::expected<std::vector<std::vector<Eigen::MatrixXd>>, std::string> build_unrestricted_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const std::vector<ResponseExcitationSpace> &spaces,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        const int nspaces = static_cast<int>(spaces.size());
        std::vector<std::vector<Eigen::MatrixXd>> blocks(
            static_cast<std::size_t>(nspaces),
            std::vector<Eigen::MatrixXd>(static_cast<std::size_t>(nspaces)));

        for (int target = 0; target < nspaces; ++target)
            for (int source = 0; source < nspaces; ++source)
                blocks[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)] =
                    Eigen::MatrixXd::Zero(spaces[static_cast<std::size_t>(target)].nov(),
                                          spaces[static_cast<std::size_t>(source)].nov());

        // Analytic f_xc (libxc second derivatives), not a finite difference of
        // V_xc: wPBEh-based functionals (HSE family) have a discontinuous V_xc at
        // reduced gradient s = 1 (libxc s_scaling_2), and a central difference
        // straddling it put a spurious jump/(2 step) into the kernel, shifting
        // spherical water/6-31G* HSE06 roots by up to 4.4e-4 eV
        // (docs/WPBEH_S_SCALING_SCOPE.md).
        auto kernel = prepare_uks_xc_kernel(prepared.molecular_grid, prepared.ao_blocks_shared(), ground_alpha_density,
                                            ground_beta_density, exchange_functional, correlation_functional);
        if (!kernel)
            return std::unexpected("TDDFT XC kernel: " + kernel.error());
        const Eigen::Index nao = ground_alpha_density.rows();
        const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(nao, nao);

        // Batch transition densities into UKSXCKernel::apply_batch (up to 64 pairs
        // per grid pass) instead of running n_occ * n_virt separate grid passes.
        struct TrialMeta
        {
            int source;
            int source_column;
        };
        constexpr std::size_t kBatchSize = 64;
        std::vector<Eigen::MatrixXd> batch_alpha, batch_beta;
        std::vector<TrialMeta> batch_meta;
        batch_alpha.reserve(kBatchSize);
        batch_beta.reserve(kBatchSize);
        batch_meta.reserve(kBatchSize);

        auto flush_batch = [&]() -> std::expected<void, std::string>
        {
            if (batch_meta.empty())
                return {};
            auto responses = kernel->apply_batch(batch_alpha, batch_beta);
            if (!responses)
                return std::unexpected("TDDFT XC kernel: " + responses.error());
            for (std::size_t idx = 0; idx < batch_meta.size(); ++idx)
            {
                const int source = batch_meta[idx].source;
                const int source_column = batch_meta[idx].source_column;
                const Eigen::MatrixXd &delta_v_alpha = (*responses)[idx].first;
                const Eigen::MatrixXd &delta_v_beta = (*responses)[idx].second;
                for (int target = 0; target < nspaces; ++target)
                {
                    const ResponseExcitationSpace &target_space = spaces[static_cast<std::size_t>(target)];
                    const Eigen::MatrixXd &delta_v = (target == 0) ? delta_v_alpha : delta_v_beta;
                    const Eigen::MatrixXd projected =
                        target_space.C_occ.transpose() * delta_v * target_space.C_virt;

                    for (int i = 0; i < target_space.n_occ; ++i)
                        for (int a = 0; a < target_space.n_virt; ++a)
                            blocks[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                target_space.flat_index(i, a),
                                source_column) = projected(i, a);
                }
            }
            batch_alpha.clear();
            batch_beta.clear();
            batch_meta.clear();
            return {};
        };

        for (int source = 0; source < nspaces; ++source)
        {
            const ResponseExcitationSpace &source_space = spaces[static_cast<std::size_t>(source)];
            for (int j = 0; j < source_space.n_occ; ++j)
                for (int b = 0; b < source_space.n_virt; ++b)
                {
                    Eigen::MatrixXd delta_density =
                        transition_density_matrix(source_space.C_occ.col(j), source_space.C_virt.col(b));
                    if (source == 0)
                    {
                        batch_alpha.push_back(std::move(delta_density));
                        batch_beta.push_back(zero);
                    }
                    else
                    {
                        batch_alpha.push_back(zero);
                        batch_beta.push_back(std::move(delta_density));
                    }
                    batch_meta.push_back({source, source_space.flat_index(j, b)});
                    if (batch_meta.size() == kBatchSize)
                    {
                        if (auto ok = flush_batch(); !ok)
                            return std::unexpected(ok.error());
                    }
                }
        }
        if (auto ok = flush_batch(); !ok)
            return std::unexpected(ok.error());

        return blocks;
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_closed_shell_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const ResponseExcitationSpace &space,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        const Eigen::MatrixXd ground_alpha = 0.5 * restricted_density;
        const Eigen::MatrixXd ground_beta = 0.5 * restricted_density;
        const std::vector<ResponseExcitationSpace> duplicated_spaces = {space, space};

        auto blocks = build_unrestricted_xc_kernel_blocks(
            prepared,
            duplicated_spaces,
            ground_alpha,
            ground_beta,
            exchange_functional,
            correlation_functional);
        if (!blocks)
            return std::unexpected(blocks.error());

        return std::make_pair(
            (*blocks)[0][0],
            (*blocks)[0][1]);
    }

    // The dense A and B, kept only to check the matrix-free route
    // (docs/TDDFT_MATRIX_FREE_SCOPE.md step 3 deletes them).
    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_dense_response_matrices(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const std::vector<ResponseExcitationSpace> &spaces,
        int total_dimension,
        HartreeFock::LinearResponseSpin spin_mode,
        const Eigen::MatrixXd &P_alpha,
        const Eigen::MatrixXd &P_beta,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        const bool unrestricted = calculator._scf._scf == HartreeFock::SCFType::UHF;
        const bool spherical = calculator._shells._spherical;
        const auto nbasis = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const auto &shell_pairs = prepared.shell_pairs;
        // ensure_eri returns the working-basis (spherical) tensor; the lifted
        // MOs need the Cartesian one.
        std::vector<double> eri_local;
        if (spherical)
            eri_local = _compute_2e(
                shell_pairs, static_cast<std::size_t>(nbasis), calculator._integral._engine,
                HartreeFock::ERIKernel::Coulomb, 0.0, calculator._integral._tol_eri,
                calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
        const std::vector<double> &eri =
            spherical ? eri_local
                      : HartreeFock::Correlation::ensure_eri(calculator, shell_pairs, eri_local,
                                                             "TDDFT / Linear Response :");

        // Same coefficient source as the SCF (xc_grid.cpp): c_fr K[Coulomb]
        // + c_sr K[erf short-range, omega].  For a global hybrid c_sr = 0
        // and c_fr == exact_exchange_coefficient().
        const double full_range_exchange_coefficient = exchange_functional.fock_exchange_coefficient();
        const double short_range_exchange_coefficient = exchange_functional.short_range_exchange_coefficient();

        // ponytail: a second dense nb^4 AO tensor, matching the dense response design.
        std::vector<double> eri_short_range;
        if (short_range_exchange_coefficient != 0.0)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "TDDFT / Linear Response :",
                std::format("Building short-range AO ERI tensor (omega = {:.4f})",
                            exchange_functional.range_separation_omega()));
            eri_short_range = _compute_2e(
                shell_pairs, static_cast<std::size_t>(nbasis), calculator._integral._engine,
                HartreeFock::ERIKernel::ShortRange, exchange_functional.range_separation_omega(),
                calculator._integral._tol_eri,
                calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
        }


        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(total_dimension, total_dimension);
        Eigen::MatrixXd B = Eigen::MatrixXd::Zero(total_dimension, total_dimension);

        const auto add_exact_exchange = [&](const ResponseExcitationSpace &space)
        {
            const auto add_term = [&](const std::vector<double> &ao_eri, double coefficient)
            {
                if (coefficient == 0.0)
                    return;
                const std::vector<double> k_a = HartreeFock::Correlation::transform_eri(
                    ao_eri, static_cast<std::size_t>(nbasis),
                    space.C_occ, space.C_occ, space.C_virt, space.C_virt);
                const std::vector<double> k_b = HartreeFock::Correlation::transform_eri(
                    ao_eri, static_cast<std::size_t>(nbasis),
                    space.C_occ, space.C_virt, space.C_virt, space.C_occ);
                DFT::LinearResponse::add_same_spin_exact_exchange(
                    A, B, space.mo_offset, space.n_occ, space.n_virt, coefficient, k_a, k_b);
            };
            add_term(eri, full_range_exchange_coefficient);
            add_term(eri_short_range, short_range_exchange_coefficient);
        };

        const auto fill_diagonal_gap = [&](const ResponseExcitationSpace &space)
        {
            for (int i = 0; i < space.n_occ; ++i)
                for (int a = 0; a < space.n_virt; ++a)
                    A(space.mo_offset + space.flat_index(i, a), space.mo_offset + space.flat_index(i, a)) =
                        space.virt_energies(a) - space.occ_energies(i);
        };

        if (!unrestricted)
        {
            const ResponseExcitationSpace &space = spaces.front();
            fill_diagonal_gap(space);

            const std::vector<double> j_a = HartreeFock::Correlation::transform_eri(
                eri,
                static_cast<std::size_t>(nbasis),
                space.C_occ,
                space.C_virt,
                space.C_occ,
                space.C_virt);
            const std::vector<double> j_b = HartreeFock::Correlation::transform_eri(
                eri,
                static_cast<std::size_t>(nbasis),
                space.C_occ,
                space.C_virt,
                space.C_virt,
                space.C_occ);

            auto response_exchange = DFT::XC::Functional::create(
                calculator._dft._exchange_id,
                DFT::XC::Spin::Polarized);
            if (!response_exchange)
                return std::unexpected("TDDFT response exchange-functional initialization failed: " + response_exchange.error());

            auto response_correlation = DFT::XC::Functional::create(
                calculator._dft._correlation_id,
                DFT::XC::Spin::Polarized);
            if (!response_correlation)
                return std::unexpected("TDDFT response correlation-functional initialization failed: " + response_correlation.error());

            auto kxc_blocks = build_closed_shell_xc_kernel_blocks(
                prepared,
                space,
                P_alpha,
                *response_exchange,
                *response_correlation);
            if (!kxc_blocks)
                return std::unexpected(kxc_blocks.error());
            auto [kxc_same, kxc_cross] = *kxc_blocks;

            const Eigen::MatrixXd kxc =
                (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                    ? (kxc_same - kxc_cross).eval()
                    : (kxc_same + kxc_cross).eval();
            const double coulomb_factor =
                (spin_mode == HartreeFock::LinearResponseSpin::Triplet) ? 0.0 : 2.0;

            auto idx_j = [&](int i, int a, int j, int b) -> std::size_t
            {
                return ((static_cast<std::size_t>(i) * space.n_virt + a) * space.n_occ + j) * space.n_virt + b;
            };
            // j_b / k_b are transform_eri(...,C_virt,C_occ) so they have shape
            // (nocc, nv, nv, nocc); index (i,a,b,j) uses nv as the third stride
            // and nocc as the fourth.
            auto idx_j_b = [&](int i, int a, int b, int j) -> std::size_t
            {
                return ((static_cast<std::size_t>(i) * space.n_virt + a) * space.n_virt + b) * space.n_occ + j;
            };
            for (int i = 0; i < space.n_occ; ++i)
                for (int a = 0; a < space.n_virt; ++a)
                {
                    const int ia = space.mo_offset + space.flat_index(i, a);
                    for (int j = 0; j < space.n_occ; ++j)
                        for (int b = 0; b < space.n_virt; ++b)
                        {
                            const int jb = space.mo_offset + space.flat_index(j, b);
                            A(ia, jb) += coulomb_factor * j_a[idx_j(i, a, j, b)];
                            B(ia, jb) += coulomb_factor * j_b[idx_j_b(i, a, b, j)];
                            A(ia, jb) += kxc(space.flat_index(i, a), space.flat_index(j, b));
                            B(ia, jb) += kxc(space.flat_index(i, a), space.flat_index(j, b));
                        }
                }
            add_exact_exchange(space);
        }
        else
        {
            for (const ResponseExcitationSpace &space : spaces)
                fill_diagonal_gap(space);

            auto kxc_blocks = build_unrestricted_xc_kernel_blocks(
                prepared,
                spaces,
                P_alpha,
                P_beta,
                exchange_functional,
                correlation_functional);
            if (!kxc_blocks)
                return std::unexpected(kxc_blocks.error());

            for (int target = 0; target < static_cast<int>(spaces.size()); ++target)
            {
                const ResponseExcitationSpace &target_space = spaces[static_cast<std::size_t>(target)];
                for (int source = 0; source < static_cast<int>(spaces.size()); ++source)
                {
                    const ResponseExcitationSpace &source_space = spaces[static_cast<std::size_t>(source)];
                    const std::vector<double> j_a = HartreeFock::Correlation::transform_eri(
                        eri,
                        static_cast<std::size_t>(nbasis),
                        target_space.C_occ,
                        target_space.C_virt,
                        source_space.C_occ,
                        source_space.C_virt);
                    const std::vector<double> j_b = HartreeFock::Correlation::transform_eri(
                        eri,
                        static_cast<std::size_t>(nbasis),
                        target_space.C_occ,
                        target_space.C_virt,
                        source_space.C_virt,
                        source_space.C_occ);

                    auto idx_j = [&](int i, int a, int j, int b) -> std::size_t
                    {
                        return ((static_cast<std::size_t>(i) * target_space.n_virt + a) * source_space.n_occ + j) * source_space.n_virt + b;
                    };
                    // j_b is transform_eri(C_occ_t, C_virt_t, C_virt_s, C_occ_s)
                    // so its shape is (nocc_t, nv_t, nv_s, nocc_s); index (i,a,b,j)
                    // uses nv_s as the third stride and nocc_s as the fourth.
                    auto idx_j_b = [&](int i, int a, int b, int j) -> std::size_t
                    {
                        return ((static_cast<std::size_t>(i) * target_space.n_virt + a) * source_space.n_virt + b) * source_space.n_occ + j;
                    };
                    for (int i = 0; i < target_space.n_occ; ++i)
                        for (int a = 0; a < target_space.n_virt; ++a)
                        {
                            const int ia = target_space.mo_offset + target_space.flat_index(i, a);
                            for (int j = 0; j < source_space.n_occ; ++j)
                                for (int b = 0; b < source_space.n_virt; ++b)
                                {
                                    const int jb = source_space.mo_offset + source_space.flat_index(j, b);
                                    A(ia, jb) += j_a[idx_j(i, a, j, b)];
                                    B(ia, jb) += j_b[idx_j_b(i, a, b, j)];
                                    A(ia, jb) += (*kxc_blocks)[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                        target_space.flat_index(i, a),
                                        source_space.flat_index(j, b));
                                    B(ia, jb) += (*kxc_blocks)[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                        target_space.flat_index(i, a),
                                        source_space.flat_index(j, b));
                                }
                        }
                    if (target == source)
                        add_exact_exchange(target_space);
                }
            }
        }

        A = 0.5 * (A + A.transpose());
        B = 0.5 * (B + B.transpose());
        return std::pair{std::move(A), std::move(B)};
    }

    // The lowest roots from the KS orbital-Hessian products, no integral tensor
    // and no A or B (docs/TDDFT_MATRIX_FREE_SCOPE.md).
    std::expected<std::vector<ResponseEigenpair>, std::string> solve_matrix_free(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const std::vector<ResponseExcitationSpace> &spaces,
        HartreeFock::LinearResponseSpin spin_mode,
        int nroots,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        auto hessian = build_spin_conserving_ks_hessian(calculator, prepared, exchange_functional,
                                                        correlation_functional);
        if (!hessian)
            return std::unexpected("TDDFT: " + hessian.error());
        const bool restricted = spaces.size() == 1;
        const Eigen::Index dimension = spaces.back().mo_offset + spaces.back().nov();
        const UksPairOp pair = restricted
                                   ? closed_shell_pair(hessian->spin_pair,
                                                       spin_mode == HartreeFock::LinearResponseSpin::Triplet ? -1.0 : 1.0)
                                   : hessian->pair;

        // f_xc holds each trial vector's density and gradient, both spins, on
        // the whole grid: at most 512 MB of them per pass.
        const Eigen::Index per_pass = std::max<Eigen::Index>(
            1, (Eigen::Index{512} << 20) /
                   (8 * static_cast<Eigen::Index>(sizeof(double)) *
                    std::max<Eigen::Index>(prepared.molecular_grid.points.rows(), 1)));
        const ResponsePairAction action = [&](const Eigen::MatrixXd &X, const Eigen::MatrixXd &Y)
        {
            std::pair<Eigen::MatrixXd, Eigen::MatrixXd> out{Eigen::MatrixXd(X.rows(), X.cols()),
                                                            Eigen::MatrixXd(Y.rows(), Y.cols())};
            for (Eigen::Index c = 0; c < X.cols(); c += per_pass)
            {
                const Eigen::Index k = std::min(per_pass, X.cols() - c);
                const auto part = pair(X.middleCols(c, k), Y.middleCols(c, k));
                out.first.middleCols(c, k) = part.first;
                out.second.middleCols(c, k) = part.second;
            }
            return out;
        };

        const auto start = std::chrono::steady_clock::now();
        auto solution = solve_response_iteratively(action, hessian->diagonal.head(dimension),
                                                   calculator._dft._lr_method, nroots);
        if (!solution)
            return std::unexpected("TDDFT: " + solution.error());
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "TDDFT / Solve :",
            std::format("{} iterations, {} operator products, {:.2f} s", solution->iterations, solution->products,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()));
        if (solution->unstable_reference)
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning, "TDDFT / Solve :",
                "The KS reference is unstable, so these excitation energies are not reliable and any root with "
                "an imaginary energy is left out. Check it with stability_check .true.");

        // The operator packs (a, i) with the virtual slowest; the analysis of the
        // roots uses flat_index, with the occupied slowest.
        for (ResponseEigenpair &root : solution->roots)
            for (Eigen::VectorXd *amplitudes : {&root.x, &root.y})
            {
                const Eigen::VectorXd packed = *amplitudes;
                for (const ResponseExcitationSpace &space : spaces)
                {
                    const HartreeFock::RotationBlock block{space.n_occ, space.n_virt, space.mo_offset};
                    for (int i = 0; i < space.n_occ; ++i)
                        for (int a = 0; a < space.n_virt; ++a)
                            (*amplitudes)(space.mo_offset + space.flat_index(i, a)) = packed(block.index(a, i));
                }
            }
        return std::move(solution->roots);
    }
    } // namespace

    double energy_ev_to_wavelength_nm(double energy_ev)
    {
        constexpr double EV_NM_CONVERSION = 1239.8419843320026;
        if (energy_ev <= 1.0e-12)
            return 0.0;
        return EV_NM_CONVERSION / energy_ev;
    }

        std::expected<LinearResponseResult, std::string> run_linear_response(
            HartreeFock::Calculator &calculator,
            const Options &options,
            const DFT::XC::Functional &exchange_functional,
            const DFT::XC::Functional &correlation_functional,
            bool dense)
        {
            if (!calculator._info._is_converged)
                return std::unexpected("TDDFT / linear response requires a converged KS reference");

            PreparedSystem prepared;
            prepared.shell_pairs = build_shellpairs(calculator._shells);
            if (auto grids = build_prepared_grids(calculator, prepared); !grids)
                return std::unexpected("TDDFT: " + grids.error());

            const bool unrestricted = calculator._scf._scf == HartreeFock::SCFType::UHF;
            if (!unrestricted && calculator._scf._scf != HartreeFock::SCFType::RHF)
                return std::unexpected("TDDFT / linear response currently supports RKS and UKS references only");

            HartreeFock::LinearResponseSpin spin_mode = calculator._dft._lr_spin;
            if (spin_mode == HartreeFock::LinearResponseSpin::Auto)
                spin_mode = unrestricted ? HartreeFock::LinearResponseSpin::SpinConserving
                                         : HartreeFock::LinearResponseSpin::Singlet;

            if (unrestricted &&
                (spin_mode == HartreeFock::LinearResponseSpin::Singlet ||
                 spin_mode == HartreeFock::LinearResponseSpin::Triplet))
            {
                return std::unexpected(
                    "UKS linear response currently supports spin-conserving roots only; singlet/triplet spin adaptation is restricted to closed-shell RKS");
            }

            // The response runs entirely in the Cartesian AO basis (grid, ERIs,
            // dipoles). In a spherical basis the MO coefficients are lifted once,
            // C_cart = T^T C (T = _cart_to_sph), and the densities with
            // to_cartesian; MO counts come from the coefficient columns.
            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator._shells.nbasis());
            const auto cartesian_mos = [&](const Eigen::MatrixXd &C)
            { return HartreeFock::BasisFunctions::mos_to_cartesian(calculator._shells, C); };
            auto P_alpha = HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                     calculator._info._scf.alpha.density);
            if (!P_alpha)
                return std::unexpected("TDDFT: " + P_alpha.error());
            auto P_beta = unrestricted ? HartreeFock::BasisFunctions::to_cartesian(
                                             calculator._shells, calculator._info._scf.beta.density)
                                       : std::expected<Eigen::MatrixXd, std::string>(Eigen::MatrixXd());
            if (!P_beta)
                return std::unexpected("TDDFT: " + P_beta.error());
            std::vector<ResponseExcitationSpace> spaces;
            spaces.reserve(unrestricted ? 2 : 1);

            if (!unrestricted)
            {
                const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);
                if (n_electrons % 2 != 0)
                    return std::unexpected("Closed-shell RKS TDDFT / linear response requires an even number of electrons");

                const Eigen::MatrixXd coefficients = cartesian_mos(calculator._info._scf.alpha.mo_coefficients);
                const int n_occ = n_electrons / 2;
                const int n_virt = static_cast<int>(coefficients.cols()) - n_occ;
                if (n_occ <= 0 || n_virt <= 0)
                    return std::unexpected("TDDFT / linear response requires at least one occupied and one virtual orbital");

                const Eigen::VectorXd &energies = calculator._info._scf.alpha.mo_energies;
                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = (spin_mode == HartreeFock::LinearResponseSpin::Triplet) ? "T" : "S",
                        .n_occ = n_occ,
                        .n_virt = n_virt,
                        .mo_offset = 0,
                        .C_occ = coefficients.leftCols(n_occ),
                        .C_virt = coefficients.middleCols(n_occ, n_virt),
                        .occ_energies = energies.head(n_occ),
                        .virt_energies = energies.tail(n_virt),
                        .mo_symmetry = calculator._info._scf.alpha.mo_symmetry});
            }
            else
            {
                const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);
                const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
                const int n_alpha = (n_electrons + n_unpaired) / 2;
                const int n_beta = (n_electrons - n_unpaired) / 2;
                const Eigen::MatrixXd coeff_alpha = cartesian_mos(calculator._info._scf.alpha.mo_coefficients);
                const Eigen::MatrixXd coeff_beta = cartesian_mos(calculator._info._scf.beta.mo_coefficients);
                const int n_virt_alpha = static_cast<int>(coeff_alpha.cols()) - n_alpha;
                const int n_virt_beta = static_cast<int>(coeff_beta.cols()) - n_beta;
                if (n_alpha <= 0 || n_beta < 0 || n_virt_alpha <= 0 || n_virt_beta <= 0)
                    return std::unexpected("UKS TDDFT / linear response requires occupied and virtual alpha/beta spaces");

                const Eigen::VectorXd &eps_alpha = calculator._info._scf.alpha.mo_energies;
                const Eigen::VectorXd &eps_beta = calculator._info._scf.beta.mo_energies;

                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = "alpha",
                        .n_occ = n_alpha,
                        .n_virt = n_virt_alpha,
                        .mo_offset = 0,
                        .C_occ = coeff_alpha.leftCols(n_alpha),
                        .C_virt = coeff_alpha.middleCols(n_alpha, n_virt_alpha),
                        .occ_energies = eps_alpha.head(n_alpha),
                        .virt_energies = eps_alpha.tail(n_virt_alpha),
                        .mo_symmetry = calculator._info._scf.alpha.mo_symmetry});
                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = "beta",
                        .n_occ = n_beta,
                        .n_virt = n_virt_beta,
                        .mo_offset = 0,
                        .C_occ = coeff_beta.leftCols(n_beta),
                        .C_virt = coeff_beta.middleCols(n_beta, n_virt_beta),
                        .occ_energies = eps_beta.head(n_beta),
                        .virt_energies = eps_beta.tail(n_virt_beta),
                        .mo_symmetry = calculator._info._scf.beta.mo_symmetry});
            }

            const int total_dimension = std::accumulate(
                spaces.begin(),
                spaces.end(),
                0,
                [](int acc, const ResponseExcitationSpace &space)
                { return acc + space.nov(); });
            if (total_dimension <= 0)
                return std::unexpected("TDDFT / linear response built an empty excitation space");

            int offset = 0;
            for (ResponseExcitationSpace &space : spaces)
            {
                space.mo_offset = offset;
                offset += space.nov();
            }

            const int requested_nroots = std::max(calculator._dft._lr_nstates, 1);
            const int requested_root = calculator._dft._lr_root;
            if (requested_root > 0 && requested_root > total_dimension)
            {
                return std::unexpected(std::format(
                    "Requested TDDFT root {} exceeds the excitation-space dimension {}",
                    requested_root,
                    total_dimension));
            }

            const int nroots = std::min(
                std::max(requested_nroots, std::max(requested_root, 1)),
                total_dimension);
            // Same coefficient source as the SCF (xc_grid.cpp).
            const double full_range_exchange_coefficient = exchange_functional.fock_exchange_coefficient();
            const double short_range_exchange_coefficient = exchange_functional.short_range_exchange_coefficient();

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Solve :",
                std::format(
                    "Building {} {} response with {} solved roots in a {}-dimensional excitation space",
                    linear_response_method_label(calculator._dft._lr_method),
                    linear_response_spin_label(spin_mode),
                    nroots,
                    total_dimension));

            std::expected<std::vector<ResponseEigenpair>, std::string> eigenpairs;
            if (dense)
            {
                auto matrices = build_dense_response_matrices(
                    calculator, prepared, spaces, total_dimension, spin_mode, *P_alpha, *P_beta,
                    exchange_functional, correlation_functional);
                if (!matrices)
                    return std::unexpected(matrices.error());
                eigenpairs = solve_response_problem(matrices->first, matrices->second,
                                                    calculator._dft._lr_method, nroots);
            }
            else
                eigenpairs = solve_matrix_free(calculator, prepared, spaces, spin_mode, nroots,
                                               exchange_functional, correlation_functional);
            if (!eigenpairs)
                return std::unexpected(eigenpairs.error());

            const HartreeFock::MultipoleMatrices multipoles =
                HartreeFock::ObaraSaika::_compute_multipole_matrices(
                    prepared.shell_pairs,
                    static_cast<std::size_t>(nbasis),
                    Eigen::Vector3d::Zero());

            std::vector<std::array<Eigen::MatrixXd, 3>> mo_dipole_ov;
            mo_dipole_ov.reserve(spaces.size());
            for (const ResponseExcitationSpace &space : spaces)
            {
                mo_dipole_ov.push_back(
                    {space.C_occ.transpose() * multipoles.dipole[0] * space.C_virt,
                     space.C_occ.transpose() * multipoles.dipole[1] * space.C_virt,
                     space.C_occ.transpose() * multipoles.dipole[2] * space.C_virt});
            }

            std::vector<LinearResponseRoot> roots;
            roots.reserve(eigenpairs->size());

            for (int root_index = 0; root_index < static_cast<int>(eigenpairs->size()); ++root_index)
            {
                const ResponseEigenpair &pair = (*eigenpairs)[static_cast<std::size_t>(root_index)];
                const Eigen::VectorXd transition_amplitudes = pair.x + pair.y;
                Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
                std::vector<LinearResponseContribution> contributions;
                contributions.reserve(static_cast<std::size_t>(total_dimension));

                for (std::size_t space_index = 0; space_index < spaces.size(); ++space_index)
                {
                    const ResponseExcitationSpace &space = spaces[space_index];
                    const auto &dipoles = mo_dipole_ov[space_index];
                    for (int i = 0; i < space.n_occ; ++i)
                        for (int a = 0; a < space.n_virt; ++a)
                        {
                            const int flat = space.mo_offset + space.flat_index(i, a);
                            const double amplitude = transition_amplitudes(flat);
                            if (!unrestricted)
                            {
                                if (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                                {
                                    // Electric dipole transitions vanish in the spin-adapted triplet block.
                                }
                                else
                                {
                                    transition_dipole.x() += std::sqrt(2.0) * amplitude * dipoles[0](i, a);
                                    transition_dipole.y() += std::sqrt(2.0) * amplitude * dipoles[1](i, a);
                                    transition_dipole.z() += std::sqrt(2.0) * amplitude * dipoles[2](i, a);
                                }
                            }
                            else
                            {
                                transition_dipole.x() += amplitude * dipoles[0](i, a);
                                transition_dipole.y() += amplitude * dipoles[1](i, a);
                                transition_dipole.z() += amplitude * dipoles[2](i, a);
                            }

                            const double contribution_weight = pair.x(flat) * pair.x(flat) + pair.y(flat) * pair.y(flat);
                            contributions.push_back(
                                LinearResponseContribution{
                                    .occupied = i + 1,
                                    .virtual_orbital = space.n_occ + a + 1,
                                    .weight = contribution_weight,
                                    .spin_label = space.spin_label,
                                    .occupied_symmetry =
                                        (static_cast<std::size_t>(i) < space.mo_symmetry.size()) ? space.mo_symmetry[static_cast<std::size_t>(i)] : "",
                                    .virtual_symmetry =
                                        (static_cast<std::size_t>(space.n_occ + a) < space.mo_symmetry.size()) ? space.mo_symmetry[static_cast<std::size_t>(space.n_occ + a)] : ""});
                        }
                }

                const double total_weight = std::accumulate(
                    contributions.begin(),
                    contributions.end(),
                    0.0,
                    [](double acc, const LinearResponseContribution &contribution)
                    { return acc + contribution.weight; });
                if (total_weight > 1.0e-12)
                {
                    for (LinearResponseContribution &contribution : contributions)
                        contribution.weight /= total_weight;
                }

                std::ranges::sort(
                    contributions,
                    [](const LinearResponseContribution &lhs, const LinearResponseContribution &rhs)
                    {
                        return lhs.weight > rhs.weight;
                    });
                if (contributions.size() > 3)
                    contributions.resize(3);

                const double oscillator_strength =
                    (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                        ? 0.0
                        : std::max(0.0, (2.0 / 3.0) * pair.omega * transition_dipole.squaredNorm());

                roots.push_back(
                    LinearResponseRoot{
                        .root = root_index + 1,
                        .excitation_energy = pair.omega,
                        .excitation_energy_ev = pair.omega * HARTREE_TO_EV,
                        .wavelength_nm = energy_ev_to_wavelength_nm(pair.omega * HARTREE_TO_EV),
                        .transition_dipole = transition_dipole,
                        .oscillator_strength = oscillator_strength,
                        .dominant_contributions = std::move(contributions)});
            }

            std::vector<LinearResponseRoot> reported_roots = roots;
            if (requested_root > 0)
            {
                if (requested_root > static_cast<int>(roots.size()))
                {
                    return std::unexpected(std::format(
                        "Requested TDDFT root {} was not found among the {} solved roots",
                        requested_root,
                        roots.size()));
                }

                reported_roots = {roots[static_cast<std::size_t>(requested_root - 1)]};
            }

            return LinearResponseResult{
                .roots = std::move(roots),
                .reported_roots = std::move(reported_roots),
                .method_label = linear_response_method_label(calculator._dft._lr_method),
                .spin_label = linear_response_spin_label(spin_mode),
                .full_range_exchange_coefficient = full_range_exchange_coefficient,
                .short_range_exchange_coefficient = short_range_exchange_coefficient};
        }

} // namespace DFT
