#include "ks_response.h"

#include "analytic_hessian.h"
#include "ks_orbital_hessian.h"
#include "ks_potential.h"

#include <Eigen/QR>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <memory>
#include <numeric>
#include <string>

#include "io/logging.h"
#include "populations/polarizability.h"

namespace DFT
{

    namespace
    {
        struct DavidsonEigenpairResult
        {
            Eigen::VectorXd eigenvalues;
            Eigen::MatrixXd eigenvectors;
            Eigen::VectorXd residual_norms;
            int iterations = 0;
            bool converged = false;
        };

        template <typename Apply>
        std::expected<DavidsonEigenpairResult, std::string> davidson_lowest_eigenpairs(
            int dimension,
            int nroots,
            const Eigen::VectorXd &diagonal,
            Apply &&apply,
            double tolerance,
            int max_iterations,
            int max_subspace_dimension)
        {
            if (dimension <= 0 || nroots <= 0)
            {
                return DavidsonEigenpairResult{
                    .eigenvalues = Eigen::VectorXd(),
                    .eigenvectors = Eigen::MatrixXd(dimension, 0),
                    .residual_norms = Eigen::VectorXd(),
                    .iterations = 0,
                    .converged = true};
            }

            if (diagonal.size() != dimension)
                return std::unexpected("Davidson solver received a diagonal with inconsistent dimension");

            const int nr = std::min(nroots, dimension);
            const int initial_subspace = std::min(dimension, std::max(2 * nr, 4));
            const int subspace_limit = std::max(initial_subspace + 1, max_subspace_dimension);

            Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(dimension, initial_subspace);
            std::vector<int> order(static_cast<std::size_t>(dimension));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int lhs, int rhs)
                             { return diagonal(lhs) < diagonal(rhs); });
            for (int col = 0; col < initial_subspace; ++col)
                basis(order[static_cast<std::size_t>(col)], col) = 1.0;

            {
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(basis);
                basis = qr.householderQ() * Eigen::MatrixXd::Identity(dimension, initial_subspace);
            }

            DavidsonEigenpairResult result{
                .eigenvalues = Eigen::VectorXd::Zero(nr),
                .eigenvectors = Eigen::MatrixXd::Zero(dimension, nr),
                .residual_norms = Eigen::VectorXd::Constant(nr, std::numeric_limits<double>::infinity()),
                .iterations = 0,
                .converged = false};

            // sigma_basis caches apply(basis) column by column: a basis vector,
            // once added, is never modified until a restart, so only new columns
            // cost an operator application (one per vector, not one per vector
            // per iteration).
            Eigen::MatrixXd sigma_basis(dimension, 0);
            for (int iteration = 0; iteration < max_iterations; ++iteration)
            {
                const int m = static_cast<int>(basis.cols());
                const int have = static_cast<int>(sigma_basis.cols());
                sigma_basis.conservativeResize(Eigen::NoChange, m);
                for (int col = have; col < m; ++col)
                    sigma_basis.col(col) = apply(basis.col(col));

                const Eigen::MatrixXd projected = basis.transpose() * sigma_basis;
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> projected_solver(projected);
                if (projected_solver.info() != Eigen::Success)
                    return std::unexpected("TDDFT / Davidson projected diagonalization failed");

                result.iterations = iteration + 1;
                result.eigenvalues = projected_solver.eigenvalues().head(nr);
                const Eigen::MatrixXd projected_vectors = projected_solver.eigenvectors().leftCols(nr);
                result.eigenvectors = basis * projected_vectors;

                double max_residual = 0.0;
                std::vector<Eigen::VectorXd> corrections;
                corrections.reserve(static_cast<std::size_t>(nr));

                for (int root = 0; root < nr; ++root)
                {
                    Eigen::VectorXd residual =
                        sigma_basis * projected_vectors.col(root) -
                        result.eigenvalues(root) * result.eigenvectors.col(root);
                    result.residual_norms(root) = residual.norm();
                    max_residual = std::max(max_residual, result.residual_norms(root));
                    if (result.residual_norms(root) <= tolerance)
                        continue;

                    for (int idx = 0; idx < dimension; ++idx)
                    {
                        double denom = result.eigenvalues(root) - diagonal(idx);
                        if (std::abs(denom) < 1e-10)
                            denom = (denom >= 0.0) ? 1e-10 : -1e-10;
                        residual(idx) /= denom;
                    }

                    for (int col = 0; col < m; ++col)
                        residual -= basis.col(col).dot(residual) * basis.col(col);
                    for (const Eigen::VectorXd &accepted : corrections)
                        residual -= accepted.dot(residual) * accepted;

                    const double norm = residual.norm();
                    if (norm > 1e-12)
                        corrections.push_back(residual / norm);
                }

                if (max_residual <= tolerance)
                {
                    result.converged = true;
                    return result;
                }

                if (corrections.empty())
                    return result;

                int first_new = m; // columns before this keep their cached sigma
                if (m + static_cast<int>(corrections.size()) > subspace_limit)
                {
                    sigma_basis.resize(dimension, 0); // restart: basis changes, recompute
                    first_new = 0;
                    basis = result.eigenvectors.leftCols(nr);
                    for (int col = 0; col < static_cast<int>(basis.cols()); ++col)
                    {
                        for (int prev = 0; prev < col; ++prev)
                            basis.col(col) -= basis.col(prev).dot(basis.col(col)) * basis.col(prev);
                        const double norm = basis.col(col).norm();
                        if (norm > 1e-12)
                            basis.col(col) /= norm;
                    }
                    const int restart_cols = static_cast<int>(basis.cols());
                    basis.conservativeResize(Eigen::NoChange, restart_cols + static_cast<int>(corrections.size()));
                    for (int idx = 0; idx < static_cast<int>(corrections.size()); ++idx)
                        basis.col(restart_cols + idx) = corrections[static_cast<std::size_t>(idx)];
                }
                else
                {
                    const int old_cols = m;
                    basis.conservativeResize(Eigen::NoChange, old_cols + static_cast<int>(corrections.size()));
                    for (int idx = 0; idx < static_cast<int>(corrections.size()); ++idx)
                        basis.col(old_cols + idx) = corrections[static_cast<std::size_t>(idx)];
                }

                // Re-orthogonalize only the new columns; the cached ones are
                // already orthonormal and must not change.
                for (int col = first_new; col < static_cast<int>(basis.cols()); ++col)
                {
                    for (int prev = 0; prev < col; ++prev)
                        basis.col(col) -= basis.col(prev).dot(basis.col(col)) * basis.col(prev);
                    const double norm = basis.col(col).norm();
                    if (norm < 1e-12)
                    {
                        if (col + 1 < static_cast<int>(basis.cols()))
                            basis.col(col) = basis.col(basis.cols() - 1);
                        basis.conservativeResize(Eigen::NoChange, basis.cols() - 1);
                        --col;
                    }
                    else
                    {
                        basis.col(col) /= norm;
                    }
                }
            }

            return result;
        }

        // Lowest eigenpair of a stability operator by matrix-free Davidson.
        // Several roots: a symmetry-breaking mode is reached only from start
        // vectors that touch it, and the lowest few orbital-gap sectors do.
        std::expected<std::pair<double, Eigen::VectorXd>, std::string> lowest_hessian_root(
            const std::string &tag, int dim, const Eigen::VectorXd &diagonal,
            const std::function<Eigen::VectorXd(const Eigen::VectorXd &)> &h_op)
        {
            const int nroots = std::min(4, dim);
            int products = 0;
            const auto t0 = std::chrono::steady_clock::now();
            const auto counted = [&](const Eigen::VectorXd &x)
            {
                ++products;
                return h_op(x);
            };
            auto eig = davidson_lowest_eigenpairs(dim, nroots, diagonal, counted, 1e-4, 100,
                                                  std::min(dim, 20 * nroots));
            if (!eig)
                return std::unexpected(eig.error());
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Stability :",
                std::format("{} Davidson: {} iterations, {} Hessian products, {:.2f} s ({:.3f} s per product)",
                            tag, eig->iterations, products, seconds, products ? seconds / products : 0.0));
            if (!eig->converged)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Stability :",
                                             tag + " Davidson did not reach 1e-4; reporting its lowest estimate");
            Eigen::Index k = 0;
            eig->eigenvalues.minCoeff(&k);
            return std::pair<double, Eigen::VectorXd>{eig->eigenvalues(k), eig->eigenvectors.col(k)};
        }
    } // namespace

        std::expected<SpinConservingKsHessian, std::string> build_spin_conserving_ks_hessian(
            const HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional)
        {
            const auto &scf = calculator._info._scf;
            const bool restricted = calculator._scf._scf != HartreeFock::SCFType::UHF;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            if (restricted && n_electrons % 2 != 0)
                return std::unexpected("closed-shell reference required.");
            SpinConservingKsHessian h;
            h.n_alpha = (n_electrons + n_unpaired) / 2;
            h.n_beta = (n_electrons - n_unpaired) / 2;
            if (h.n_alpha <= 0 || h.n_beta < 0)
                return std::unexpected("needs at least one alpha electron.");
            const auto &Ca = scf.alpha.mo_coefficients;
            const auto &Cb = restricted ? scf.alpha.mo_coefficients : scf.beta.mo_coefficients;
            const auto &ea = scf.alpha.mo_energies;
            const auto &eb = restricted ? scf.alpha.mo_energies : scf.beta.mo_energies;
            h.nva = static_cast<int>(Ca.cols()) - h.n_alpha;
            h.nvb = static_cast<int>(Cb.cols()) - h.n_beta;
            if (h.nva * h.n_alpha + h.nvb * h.n_beta == 0)
                return h;

            auto xc_grid = evaluate_current_density_and_xc(
                calculator, prepared, exchange_functional, correlation_functional);
            if (!xc_grid)
                return std::unexpected("XC evaluation failed: " + xc_grid.error());

            UksOrbitalHessianInputs h_in;
            if (restricted)
            {
                // The polarized kernel needs polarized libxc handles (as RKS TDDFT).
                auto x_pol = DFT::XC::Functional::create(calculator._dft._exchange_id, DFT::XC::Spin::Polarized);
                auto c_pol = DFT::XC::Functional::create(calculator._dft._correlation_id, DFT::XC::Spin::Polarized);
                if (!x_pol || !c_pol)
                    return std::unexpected("polarized functional initialization failed: " +
                                           (x_pol ? c_pol.error() : x_pol.error()));
                h.x_pol = std::make_unique<DFT::XC::Functional>(std::move(*x_pol));
                h.c_pol = std::make_unique<DFT::XC::Functional>(std::move(*c_pol));
                h_in.alpha_density = 0.5 * scf.alpha.density; // RKS stores the total density
                h_in.beta_density = h_in.alpha_density;
                h_in.x_functional = h.x_pol.get();
                h_in.c_functional = h.c_pol.get();
            }
            else
            {
                h_in.alpha_density = scf.alpha.density;
                h_in.beta_density = scf.beta.density;
                h_in.x_functional = &exchange_functional;
                h_in.c_functional = &correlation_functional;
            }
            h_in.basis = &calculator._shells;
            h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
            h_in.shell_pairs = &prepared.shell_pairs;
            h_in.molecular_grid = &prepared.molecular_grid;
            h_in.ao_grid = prepared.ao_blocks_shared();
            h_in.Ca_occ = Ca.leftCols(h.n_alpha);
            h_in.Ca_virt = Ca.rightCols(h.nva);
            h_in.Cb_occ = Cb.leftCols(h.n_beta);
            h_in.Cb_virt = Cb.rightCols(h.nvb);
            h_in.eps_a = ea;
            h_in.eps_b = eb;
            h_in.engine = calculator._integral._engine;
            h_in.tol_eri = calculator._integral._tol_eri;
            h_in.sym_ops = calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr;
            h_in.full_range_exchange_coefficient = xc_grid->full_range_exchange_coefficient;
            h_in.short_range_exchange_coefficient = xc_grid->short_range_exchange_coefficient;
            h_in.range_separation_omega = xc_grid->range_separation_omega;
            if (prepared.vv10)
            {
                h_in.vv10_molecule = &calculator._molecule;
                h_in.vv10_b = prepared.vv10->b;
                h_in.vv10_C = prepared.vv10->C;
                h_in.vv10_pyscf_level = 1;
            }
            // One prepared kernel behind every form.
            auto spin_pair = build_uks_orbital_hessian_spin_pair_op(h_in);
            if (!spin_pair)
                return std::unexpected(spin_pair.error());
            h.spin_pair = std::move(*spin_pair);
            h.pair = closed_shell_pair(h.spin_pair, 0.0); // both spins, untied
            h.op_batch = [pair = h.pair](const Eigen::MatrixXd &X) { return pair(X, Eigen::MatrixXd(X.rows(), 0)).first; };
            h.op = [batch = h.op_batch](const Eigen::VectorXd &x) -> Eigen::VectorXd
            { return batch(Eigen::MatrixXd(x)).col(0); };
            h.diagonal.resize(h.nva * h.n_alpha + h.nvb * h.n_beta);
            h.diagonal << orbital_energy_difference_diagonal(ea, h.n_alpha),
                orbital_energy_difference_diagonal(eb, h.n_beta);
            return h;
        }

        UksPairOp closed_shell_pair(UksSpinPairOp spin_pair, double beta_sign)
        {
            return [op = std::move(spin_pair), beta_sign](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
            { return op(Xp, Xm, beta_sign); };
        }

        // Static KS polarizability by CPKS (docs/IR_RAMAN_SPECTRA.md step 3): the
        // same assembly as the SCF path (Properties::polarizability_from_response)
        // with the spin-conserving KS (A + B), solved by GMRES. The operator has
        // the HF orbital Hessian's convention (first-order Fock = A U), so
        // A U = -(D_l)_vo here too. RKS solves the stacked system with equal
        // right-hand sides, so U^alpha = U^beta.
        std::expected<Eigen::Matrix3d, std::string> compute_ks_polarizability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals)
        {
            auto h = build_spin_conserving_ks_hessian(calculator, prepared, functionals.exchange,
                                                      functionals.correlation);
            if (!h)
                return std::unexpected("KS response: " + h.error());
            if (!h->op)
                return std::unexpected("no occupied-virtual rotations.");
            // Stacked α/β even for RKS, where the right-hand sides are equal and
            // so are both halves of every vector: the action is built for α
            // and repeated. Every action covers all field directions: one XC grid pass and one
            // integral pass per kernel (ANALYTIC_HESSIAN step 4).
            const auto finite = [](Eigen::MatrixXd Y) -> std::expected<Eigen::MatrixXd, std::string>
            {
                if (!Y.allFinite())
                    return std::unexpected("KS orbital Hessian action failed");
                return Y;
            };
            if (h->x_pol)
                h->pair = [op = closed_shell_pair(h->spin_pair, 1.0)](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
                {
                    const auto [p, m] = op(Xp.topRows(Xp.rows() / 2), Xm.topRows(Xm.rows() / 2));
                    return std::pair{p.replicate(2, 1).eval(), m.replicate(2, 1).eval()};
                };
            HartreeFock::Properties::ResponsePair pair;
            pair.plus = [op = h->pair, finite](const Eigen::MatrixXd &X) { return finite(op(X, Eigen::MatrixXd(X.rows(), 0)).first); };
            pair.paired = [op = h->pair](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
                -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
            {
                auto Y = op(Xp, Xm);
                if (!Y.first.allFinite() || !Y.second.allFinite())
                    return std::unexpected("KS orbital Hessian action failed");
                return Y;
            };
            pair.diagonal = h->diagonal;
            pair.n_occ_a = h->n_alpha, pair.n_virt_a = h->nva, pair.n_occ_b = h->n_beta, pair.n_virt_b = h->nvb;
            const double omega = HartreeFock::Properties::laser_frequency(calculator);
            return HartreeFock::Properties::polarizability_from_response(
                calculator, prepared.shell_pairs,
                omega > 0.0 ? HartreeFock::Properties::frequency_response_solver(pair, omega)
                            : HartreeFock::Properties::static_response_solver(pair));
        }

        // UKS internal (spin-conserving) stability: lowest eigenvalue of the UKS
        // orbital Hessian (A + B), the operator UKS SOSCF uses, by Davidson.
        // Same convention as the UHF analysis (SCF::analyze_uhf_stability).
        std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_uks_stability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            double tol)
        {
            const auto &scf = calculator._info._scf;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            const int n_alpha = (n_electrons + n_unpaired) / 2;
            const int n_beta = (n_electrons - n_unpaired) / 2;
            const int nmo_a = static_cast<int>(scf.alpha.mo_coefficients.cols());
            const int nmo_b = static_cast<int>(scf.beta.mo_coefficients.cols());
            const int nva = nmo_a - n_alpha, nvb = nmo_b - n_beta;
            if (n_alpha <= 0 || n_beta < 0)
                return std::unexpected("UKS stability: needs at least one alpha electron.");
            if (nva * n_alpha + nvb * n_beta == 0)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                             "No occupied-virtual rotations; nothing to analyze.");
                return HartreeFock::SCF::StabilityReport{};
            }

            auto h = build_spin_conserving_ks_hessian(calculator, prepared, functionals.exchange,
                                                      functionals.correlation);
            if (!h)
                return std::unexpected("UKS stability: " + h.error());
            const auto &h_op = h->op;
            const int nova = nva * n_alpha, novb = nvb * n_beta;
            const Eigen::VectorXd &diagonal = h->diagonal;
            auto root = lowest_hessian_root("UKS", nova + novb, diagonal, h_op);
            if (!root)
                return std::unexpected("UKS stability: " + root.error());
            const auto &[lambda, v] = *root;
            HartreeFock::SCF::StabilityChannel ch;
            ch.label = "UKS -> UKS (spin-conserving, internal)";
            ch.lowest_eigenvalue = lambda;
            ch.is_unstable = ch.lowest_eigenvalue < -tol;
            ch.lowest_mode = Eigen::Map<const Eigen::MatrixXd>(v.head(nova).data(), n_alpha, nva).transpose();
            ch.lowest_mode_beta = Eigen::Map<const Eigen::MatrixXd>(v.tail(novb).data(), n_beta, nvb).transpose();
            HartreeFock::SCF::StabilityReport report;
            report.any_unstable = ch.is_unstable;
            report.channels.push_back(std::move(ch));
            return report;
        }

        // RKS stability, both channels from the UKS operator at the closed-shell
        // reference (C_a = C_b = C, P_a = P_b = P/2): on [k, k] its alpha block is
        // the singlet A + B (RKS -> RKS), on [k, -k] the triplet A + B (RKS -> UKS),
        // in the HF analysis's convention (SCF::analyze_rhf_stability).
        std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_rks_stability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            double tol)
        {
            const auto &scf = calculator._info._scf;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int nocc = n_electrons / 2;
            const int nvirt = static_cast<int>(scf.alpha.mo_coefficients.cols()) - nocc;
            if (n_electrons % 2 != 0 || nocc <= 0)
                return std::unexpected("RKS stability: closed-shell reference required.");
            if (nvirt <= 0)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                             "No occupied-virtual rotations; nothing to analyze.");
                return HartreeFock::SCF::StabilityReport{};
            }

            auto uks_op = build_spin_conserving_ks_hessian(calculator, prepared, functionals.exchange,
                                                          functionals.correlation);
            if (!uks_op)
                return std::unexpected("RKS stability: " + uks_op.error());
            const int nov = nocc * nvirt;
            const Eigen::VectorXd diagonal = orbital_energy_difference_diagonal(scf.alpha.mo_energies, nocc);
            HartreeFock::SCF::StabilityReport report;
            for (const double beta_sign : {1.0, -1.0})
            {
                const auto channel_op = [pair = closed_shell_pair(uks_op->spin_pair, beta_sign)](const Eigen::VectorXd &x)
                { return Eigen::VectorXd(pair(x, Eigen::MatrixXd(x.size(), 0)).first); };
                const bool singlet = beta_sign > 0.0;
                auto root = lowest_hessian_root(singlet ? "RKS singlet" : "RKS triplet", nov, diagonal, channel_op);
                if (!root)
                    return std::unexpected("RKS stability: " + root.error());
                HartreeFock::SCF::StabilityChannel ch;
                // "RKS -> UKS" selects the triplet follow in run_initial_single_point.
                ch.label = singlet ? "RKS -> RKS (real, internal)" : "RKS -> UKS (triplet, external)";
                ch.lowest_eigenvalue = root->first;
                ch.is_unstable = ch.lowest_eigenvalue < -tol;
                ch.lowest_mode = Eigen::Map<const Eigen::MatrixXd>(root->second.data(), nocc, nvirt).transpose();
                report.any_unstable = report.any_unstable || ch.is_unstable;
                report.channels.push_back(std::move(ch));
            }
            return report;
        }

} // namespace DFT
