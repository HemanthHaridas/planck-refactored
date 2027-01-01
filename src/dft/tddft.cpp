#include "tddft.h"

#include "ks_orbital_hessian.h"
#include "ks_response.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <numeric>
#include <string>

#include "base/rotation_block.h"
#include "integrals/base.h"
#include "integrals/multipole.h"
#include "io/logging.h"
#include "basis/spherical.h"

namespace DFT
{

    namespace
    {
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

        // Two things grow with the vectors in a pass, and each may use 512 MB:
        // f_xc holds every vector's density and gradient, both spins, on the
        // whole grid; the Fock build holds at least 8 partial sums of every
        // channel, two channels per vector and spin.
        const Eigen::Index nb = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const Eigen::Index doubles_per_vector = std::max<Eigen::Index>(
            8 * prepared.molecular_grid.points.rows(),
            8 * 2 * static_cast<Eigen::Index>(spaces.size()) * nb * nb);
        const Eigen::Index per_pass = std::max<Eigen::Index>(
            1, (Eigen::Index{512} << 20) /
                   (static_cast<Eigen::Index>(sizeof(double)) * std::max<Eigen::Index>(doubles_per_vector, 1)));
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
            const DFT::XC::Functional &correlation_functional)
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

            // The transition dipoles are built in the Cartesian AO basis. In a
            // spherical basis the MO coefficients are lifted once, C_cart = T^T C
            // (T = _cart_to_sph); MO counts come from the coefficient columns.
            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator._shells.nbasis());
            const auto cartesian_mos = [&](const Eigen::MatrixXd &C)
            { return HartreeFock::BasisFunctions::mos_to_cartesian(calculator._shells, C); };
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

            auto eigenpairs = solve_matrix_free(calculator, prepared, spaces, spin_mode, nroots,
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
