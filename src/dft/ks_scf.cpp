#include "ks_scf.h"

#include "ks_orbital_hessian.h"
#include "ks_potential.h"
#include "uks_level_shift.h"
#include "io/logging.h"
#include "scf/aug_hessian.h"
#include "scf/orbital_rotation.h"
#include "scf/scf.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <numeric>

namespace DFT::Driver
{

    namespace
    {
        // DIIS-residual stall floor for the KS SCF (SCF::is_converged). Above
        // HF's 1e-10: the pure-SOSCF deadband stops at a KS residual of 4.1e-10
        // (water_rks_pbe_soscf_puredeadband_631g); the lone-He hcore stall it
        // must catch sits at ~1e-3 (he2_rks_b3lyp_cp_ccpvdz).
        constexpr double kKsDiisStallFloor = 1E-8;

        struct DiagonalizationResult
        {
            Eigen::MatrixXd coefficients;
            Eigen::VectorXd energies;
            std::vector<std::string> mo_symmetry;
        };

        std::expected<DiagonalizationResult, std::string> diagonalize_in_ao_basis(
            const HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &orthogonalizer,
            const Eigen::Ref<const Eigen::MatrixXd> &fock,
            const std::string &label)
        {
            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator.working_nbasis());
            const bool sao_active = calculator._use_sao_blocking &&
                                    calculator._sao_transform.rows() == nbasis &&
                                    calculator._sao_transform.cols() == nbasis &&
                                    !calculator._sao_block_sizes.empty();

            if (!sao_active)
            {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
                    orthogonalizer.transpose() * fock * orthogonalizer);
                if (solver.info() != Eigen::Success)
                    return std::unexpected(label + " Fock diagonalization failed");

                return DiagonalizationResult{
                    .coefficients = orthogonalizer * solver.eigenvectors(),
                    .energies = solver.eigenvalues(),
                    .mo_symmetry = {}};
            }

            const Eigen::MatrixXd fock_sao =
                calculator._sao_transform.transpose() * fock * calculator._sao_transform;
            const int n_blocks = static_cast<int>(calculator._sao_block_sizes.size());

            Eigen::VectorXd energies_sao(nbasis);
            Eigen::MatrixXd coefficients_sao = Eigen::MatrixXd::Zero(nbasis, nbasis);
            std::vector<int> mo_irrep_index(static_cast<std::size_t>(nbasis), 0);

            for (int block = 0; block < n_blocks; ++block)
            {
                const int offset = calculator._sao_block_offsets[block];
                const int size = calculator._sao_block_sizes[block];
                if (size == 0)
                    continue;

                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
                    fock_sao.block(offset, offset, size, size));
                if (solver.info() != Eigen::Success)
                    return std::unexpected(std::format(
                        "{} SAO block diagonalization failed (block {})",
                        label,
                        block));

                energies_sao.segment(offset, size) = solver.eigenvalues();
                coefficients_sao.block(offset, offset, size, size) = solver.eigenvectors();
                for (int column = 0; column < size; ++column)
                    mo_irrep_index[static_cast<std::size_t>(offset + column)] =
                        calculator._sao_irrep_index[static_cast<std::size_t>(offset + column)];
            }

            std::vector<int> order(static_cast<std::size_t>(nbasis));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int left, int right)
                             { return energies_sao[left] < energies_sao[right]; });

            Eigen::VectorXd energies_sorted(nbasis);
            Eigen::MatrixXd coefficients_sao_sorted(nbasis, nbasis);
            std::vector<std::string> mo_symmetry(static_cast<std::size_t>(nbasis));

            for (Eigen::Index column = 0; column < nbasis; ++column)
            {
                const int source = order[static_cast<std::size_t>(column)];
                energies_sorted[column] = energies_sao[source];
                coefficients_sao_sorted.col(column) = coefficients_sao.col(source);
                mo_symmetry[static_cast<std::size_t>(column)] =
                    calculator._sao_irrep_names[static_cast<std::size_t>(mo_irrep_index[static_cast<std::size_t>(source)])];
            }

            return DiagonalizationResult{
                .coefficients = calculator._sao_transform * coefficients_sao_sorted,
                .energies = energies_sorted,
                .mo_symmetry = std::move(mo_symmetry)};
        }

        Eigen::MatrixXd density_from_orbitals(
            const Eigen::Ref<const Eigen::MatrixXd> &coefficients,
            std::size_t n_occ,
            double occupancy)
        {
            const Eigen::MatrixXd occupied = coefficients.leftCols(static_cast<Eigen::Index>(n_occ));
            return occupancy * occupied * occupied.transpose();
        }

    } // namespace

    std::expected<Result, std::string> run_ks_scf(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const DFT::XC::Functional &x_functional,
        const DFT::XC::Functional &c_functional,
        const KsScfInputs &inputs)
    {
        // This routine is the shared KS-SCF engine used for the initial
        // single-point, displaced geometries in numerical derivatives, and
        // repeated geometry-optimization/frequency evaluations.
        if (prepared.ao_blocks.npoints() != prepared.molecular_grid.points.rows())
            return std::unexpected("DFT KS-SCF scaffold reached with inconsistent AO/grid dimensions");

        if (prepared.ao_blocks.nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
            return std::unexpected("DFT KS-SCF scaffold reached with inconsistent AO/basis dimensions");

        const std::size_t nbasis = calculator.working_nbasis();
        const bool unrestricted = calculator._scf._scf == HartreeFock::SCFType::UHF;
        const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);

        if (!unrestricted && (n_electrons % 2 != 0))
            return std::unexpected("RKS requires an even number of electrons; use UKS for open-shell systems");

        const auto orthogonalizer = HartreeFock::SCF::build_orthogonalizer(calculator._overlap);
        if (!orthogonalizer)
            return std::unexpected("DFT orthogonalizer build failed inside KS loop: " + orthogonalizer.error());
        const Eigen::MatrixXd X = *orthogonalizer;

        calculator._info._is_converged = false;

        // Geometry-only, like nuclear repulsion: computed by the caller
        // (D3/D4 live in the workflow library, A3 decision 3).
        const double dispersion_energy = inputs.dispersion_energy;

        const unsigned int max_iter = calculator._scf.get_max_cycles(nbasis);
        HartreeFock::Logger::scf_header();

        Result result;
        result.dispersion_energy = dispersion_energy;
        calculator._results.dispersion_energy = dispersion_energy; // results JSON

        if (!unrestricted)
        {
            const std::size_t n_occ = static_cast<std::size_t>(n_electrons / 2);
            Eigen::MatrixXd density = calculator._info._scf.alpha.density;
            if (density.rows() != static_cast<Eigen::Index>(nbasis) ||
                density.cols() != static_cast<Eigen::Index>(nbasis))
                density = HartreeFock::SCF::initial_density(calculator._hcore, X, n_occ);

            HartreeFock::DIISState diis;
            const double restart_factor = calculator._scf._diis_restart_factor;
            double diis_err_prev = std::numeric_limits<double>::max();
            diis.max_vecs = calculator._scf._DIIS_dim;
            const bool use_diis = calculator._scf._use_DIIS;
            double previous_total_energy = 0.0;

            // SOSCF (D2.2.3, docs/SOSCF_DFT.md): reference
            // orbitals persisted across iterations, mirroring RHF's
            // C_soscf_prev/eps_soscf_prev (src/scf/scf.cpp) exactly --
            // the orbital gradient/Hessian at a SOSCF iteration are
            // evaluated in the PREVIOUS iteration's MO basis against
            // THIS iteration's Fock, which is what is actually
            // stationary at convergence.
            Eigen::MatrixXd C_soscf_prev;
            Eigen::VectorXd eps_soscf_prev;
            unsigned int soscf_window_start = 0;
            // SOSCF_DFT.md invariant 3 (RKS hybrids): RKS hybrids -- global (B3LYP,
            // PBE0) and range-separated (HSE06, CAM-B3LYP) -- are now
            // supported. The exact-exchange (K) response is one more
            // linear-in-density term in h_op (c_fr*Coulomb + c_sr*ShortRange,
            // scaled -0.5 like the KS build); verified to ratio 1.000000 by
            // the scale probe (LDA + combined-XC hard assertion). The only
            // remaining RKS scope cuts are PCM and SAO, handled below.
            // D2.2.4: a user requesting SOSCF (either trigger keyword)
            // must be told when the request cannot be honored, rather
            // than silently running plain DIIS the whole time -- the
            // exact failure mode this step exists to close. Emitted
            // once, before the loop, so it is not spammy per-iteration.
            if ((calculator._scf._scf_soscf_diis_tol > 0.0 ||
                 calculator._scf._scf_soscf_start > 0))
            {
                std::string reason;
                if (prepared.pcm)
                    reason = "PCM solvation (not yet wired through DFT SOSCF)";
                else if (calculator._use_sao_blocking)
                    reason = "SAO/symmetry blocking (not yet wired through DFT SOSCF)";
                if (!reason.empty())
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning,
                        "DFT SOSCF :",
                        std::format(
                            "scf_soscf_start/scf_soscf_diis_tol requested but disabled for this "
                            "run: {} -- running with plain DIIS only",
                            reason));
            }

            for (unsigned int iter = 1; iter <= max_iter; ++iter)
            {
                const auto iter_start = std::chrono::steady_clock::now();
                calculator._info._scf.alpha.density = density;

                // DFT replaces the HF Coulomb/exchange build with a grid
                // loop that evaluates the current density, queries libxc
                // for the semilocal derivatives, and assembles the AO-space
                // KS potential for the present density matrix.
                // MPI: this rank's grid-point slice, shared by the density/XC
                // eval and the XC matrix assembly. Serial => whole grid.
                const auto [xc_lo, xc_hi] =
                    mpi_grid_slice(prepared.molecular_grid.points.rows());

                auto xc_grid = evaluate_current_density_and_xc(
                    calculator,
                    prepared,
                    x_functional,
                    c_functional,
                    xc_lo, xc_hi);
                if (!xc_grid)
                    return std::unexpected("DFT density/XC evaluation failed: " + xc_grid.error());

                // xc_grid's energy/electron scalars are this rank's slice
                // only; sum them across ranks before they feed the SCF energy
                // and the electron-count check below.
                reduce_partial_xc_scalars(*xc_grid);

                auto ks_potential =
                    assemble_current_ks_potential(calculator, prepared, *xc_grid, xc_lo, xc_hi);
                if (!ks_potential)
                    return std::unexpected("DFT KS potential assembly failed: " + ks_potential.error());

                Eigen::MatrixXd pcm_potential = Eigen::MatrixXd::Zero(nbasis, nbasis);
                double pcm_energy = 0.0;
                if (prepared.pcm && prepared.pcm->enabled())
                {
                    auto pcm_result = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                        calculator,
                        prepared.shell_pairs,
                        *prepared.pcm,
                        density);
                    if (!pcm_result)
                        return std::unexpected("DFT PCM reaction-field build failed: " + pcm_result.error());
                    pcm_potential = std::move(pcm_result->reaction_potential);
                    pcm_energy = pcm_result->solvation_energy;
                }

                const Eigen::MatrixXd fock = calculator._hcore + ks_potential->alpha + pcm_potential;
                const double electronic_energy_gas =
                    (density.array() * calculator._hcore.array()).sum() +
                    0.5 * (density.array() * ks_potential->coulomb.array()).sum() +
                    xc_grid->total_energy +
                    ks_potential->exact_exchange_energy;
                const double electronic_energy = electronic_energy_gas + pcm_energy;
                const double total_energy = electronic_energy + calculator._nuclear_repulsion + dispersion_energy;

                double diis_error = 0.0;
                if (use_diis)
                {
                    // Reuse the standard commutator error in the orthogonal
                    // AO basis so KS and HF share the same convergence
                    // acceleration machinery.
                    const Eigen::MatrixXd error =
                        X.transpose() *
                        (fock * density * calculator._overlap - calculator._overlap * density * fock) *
                        X;
                    // DIIS restart, matching run_rhf/run_uhf (src/scf/scf.cpp).
                    // A subspace that has accumulated bad vectors extrapolates
                    // away from the solution; clearing it is the only escape.
                    // planck-dft had no restart at all, so the KS SCF could
                    // not recover from a poisoned subspace the way HF does.
                    const double cur_err = std::sqrt(
                        error.squaredNorm() / static_cast<double>(error.size()));
                    if (restart_factor > 0.0 && iter > 2 &&
                        cur_err > diis_err_prev * restart_factor)
                    {
                        diis.clear();
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DIIS :",
                            std::format("Subspace restarted at iter {} (error grew {:.1f}x)",
                                        iter, cur_err / diis_err_prev));
                    }
                    diis.push(fock, error);
                    diis_error = diis.error_norm();
                    diis_err_prev = cur_err;
                }

                // SOSCF (D2.2.3): same criterion-or-fixed-iteration gate
                // RHF/UHF already use (src/scf/scf.cpp), sharing the
                // scf_soscf_* keywords. SAO-active and PCM are excluded
                // exactly like RHF/UHF's own guard (neither is wired
                // through this Hessian yet); hybrids are excluded per
                // D2.2's own scope cut, enforced separately at D2.2.4.
                const bool sao_active_rks = calculator._use_sao_blocking &&
                                            calculator._sao_transform.rows() ==
                                                static_cast<Eigen::Index>(nbasis) &&
                                            calculator._sao_transform.cols() ==
                                                static_cast<Eigen::Index>(nbasis) &&
                                            !calculator._sao_block_sizes.empty();
                const bool soscf_enabled =
                    (calculator._scf._scf_soscf_diis_tol > 0.0 ||
                     calculator._scf._scf_soscf_start > 0) &&
                    !sao_active_rks && !prepared.pcm;
                if (soscf_enabled && soscf_window_start == 0)
                {
                    const bool criterion_fires =
                        calculator._scf._scf_soscf_diis_tol > 0.0
                            ? (use_diis && diis_error > 0.0 &&
                               diis_error < calculator._scf._scf_soscf_diis_tol &&
                               iter >= calculator._scf._scf_soscf_min_iter)
                            : (iter >= calculator._scf._scf_soscf_start);
                    if (criterion_fires)
                        soscf_window_start = iter;
                }
                const bool soscf_active =
                    soscf_enabled && soscf_window_start > 0 &&
                    iter < soscf_window_start + calculator._scf._scf_soscf_cycles &&
                    C_soscf_prev.size() > 0;
                if (soscf_window_start > 0 &&
                    iter == soscf_window_start + calculator._scf._scf_soscf_cycles)
                {
                    // Subspace dropped: reset the growth tracker too, or the next
                    // (legitimately large) error reads as a restart trigger.
                    diis.clear();
                    diis_err_prev = std::numeric_limits<double>::max();
                }
                const bool do_diis = use_diis && diis.ready() && !soscf_active;
                const Eigen::MatrixXd fock_for_diagonalization =
                    do_diis ? diis.extrapolate() : fock;

                Eigen::MatrixXd C_new;
                Eigen::VectorXd eps_new;
                if (soscf_active)
                {
                    // ── SOSCF (D2.2.3) ──────────────────────────────────
                    // Closed-shell RKS. The exact Newton step is
                    // -H_true^-1 g_true with, in the kappa parametrization
                    // (occupancy-2 density, dP/dkappa = [R,P0] = 2*dP):
                    //   g_true      = 4 * F_mo(a,i)
                    //   H_true * x  = 4 * diag(eps_a-eps_i) .* x
                    //               + 8 * (J + V_xc + K)[dP]
                    // Dividing both by 4: g = F_mo (unscaled, as before) and
                    //   h_op(x) = diag .* x + 2 * (J + V_xc + K)[dP].
                    // The old code used a bare (J+V_xc), i.e. the kernel was
                    // half-weighted relative to the diagonal -- the Newton
                    // DIRECTION was slightly wrong (magnitude was fine because
                    // the diagonal dominates). See
                    // docs/SOSCF_DFT.md (invariant 2); LDA-verified
                    // to ratio 1.000000 by the S1 probe.
                    // (UKS is unaffected -- occupancy-1 makes diag and kernel
                    // scale identically there; do NOT add a 2x to UKS.)
                    const int n_occ_i = static_cast<int>(n_occ);
                    const int n_virt_i = static_cast<int>(nbasis) - n_occ_i;
                    const Eigen::MatrixXd C_occ_prev = C_soscf_prev.leftCols(n_occ_i);
                    const Eigen::MatrixXd C_virt_prev = C_soscf_prev.rightCols(n_virt_i);

                    const Eigen::MatrixXd F_mo = C_soscf_prev.transpose() * fock * C_soscf_prev;
                    Eigen::VectorXd g(n_virt_i * n_occ_i);
                    for (int a = 0; a < n_virt_i; ++a)
                        for (int i = 0; i < n_occ_i; ++i)
                            g(a * n_occ_i + i) = F_mo(n_occ_i + a, i);

                    // The KS orbital Hessian h_op is lifted into its own TU
                    // (src/dft/ks_orbital_hessian.{h,cpp}) so the analytic
                    // double-hybrid gradient's Z-vector solve uses the exact
                    // same operator. This branch is a pure caller: same
                    // diag + s*(J + xc + K) with s = 2 for RKS
                    // (docs/SOSCF_DFT.md invariant 2/3).
                    DFT::Driver::KsOrbitalHessianInputs h_in;
                    h_in.basis = &calculator._shells;
                    h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
                    h_in.shell_pairs = &prepared.shell_pairs;
                    h_in.molecular_grid = &prepared.molecular_grid;
                    h_in.ao_grid = &prepared.dense_ao();
                    h_in.density = density;
                    h_in.C_occ = C_occ_prev;
                    h_in.C_virt = C_virt_prev;
                    h_in.eps = eps_soscf_prev;
                    h_in.x_functional = &x_functional;
                    h_in.c_functional = &c_functional;
                    h_in.engine = calculator._integral._engine;
                    h_in.tol_eri = calculator._integral._tol_eri;
                    h_in.sym_ops = calculator._use_integral_symmetry
                                       ? &calculator._integral_symmetry_ops
                                       : nullptr;
                    h_in.full_range_exchange_coefficient =
                        xc_grid->full_range_exchange_coefficient;
                    h_in.short_range_exchange_coefficient =
                        xc_grid->short_range_exchange_coefficient;
                    h_in.range_separation_omega = xc_grid->range_separation_omega;
                    h_in.kernel_scale = 2.0; // RKS
                    auto h_op_res = DFT::Driver::build_ks_orbital_hessian_op(h_in);
                    if (!h_op_res)
                        return std::unexpected("DFT RKS SOSCF: " + h_op_res.error());
                    const auto &h_op = *h_op_res;
                    const auto g_op = [&g]() -> Eigen::VectorXd
                    { return g; };

                    HartreeFock::SCF::AugHessianOptions ah_opts;
                    ah_opts.ah_start_tol = std::max(1e-8, 0.1 * g.norm());
                    Eigen::VectorXd x0 = -g;
                    const double x0_norm = x0.norm();
                    if (std::isfinite(x0_norm) && x0_norm > 0.0)
                        x0 /= x0_norm;
                    const HartreeFock::SCF::AugHessianResult ah =
                        HartreeFock::SCF::solve_augmented_hessian(
                            h_op, g_op, nullptr, x0, ah_opts);

                    // Deadband: once the Newton step is at the density-tolerance
                    // scale, applying it just cycles the density at ~1e-10 (the
                    // AH solve returns a nonzero step for any g != 0, and a
                    // full-convergence SOSCF window has no DIIS to damp it).
                    // Pass the reference orbitals through unchanged so
                    // next_density == density and is_converged can fire. The
                    // DIIS-handoff mode never reaches this -- it hands back
                    // long before. See SOSCF_DFT.md invariant 2.
                    if (ah.x.allFinite() &&
                        ah.x.cwiseAbs().maxCoeff() < calculator._scf._tol_density)
                    {
                        C_new = C_soscf_prev;
                        eps_new = eps_soscf_prev;
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DFT SOSCF :",
                            std::format("step at iter {}: |g|={:.3e} step below tol_density "
                                        "-- holding orbitals (deadband)",
                                        iter, g.norm()));
                    }
                    else
                    {

                    // Trust-region cap, same constant RHF/UHF SOSCF use.
                    constexpr double kSoscfMaxRot = 0.20;
                    Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(nbasis, nbasis);
                    bool cap_fired = false;
                    if (ah.x.size() == n_virt_i * n_occ_i && ah.x.allFinite())
                    {
                        Eigen::VectorXd step = ah.x;
                        const double max_elem = step.cwiseAbs().maxCoeff();
                        if (max_elem > kSoscfMaxRot)
                        {
                            step *= kSoscfMaxRot / max_elem;
                            cap_fired = true;
                        }
                        for (int a = 0; a < n_virt_i; ++a)
                            for (int i = 0; i < n_occ_i; ++i)
                            {
                                const double v = step(a * n_occ_i + i);
                                kappa(n_occ_i + a, i) = v;
                                kappa(i, n_occ_i + a) = -v;
                            }
                    }
                    C_new = HartreeFock::SCF::apply_orbital_rotation(
                        C_soscf_prev, kappa, calculator._overlap);
                    if (!C_new.allFinite())
                        return std::unexpected(std::format(
                            "DFT SOSCF: orbital rotation produced non-finite coefficients at "
                            "iteration {}",
                            iter));

                    // Semicanonicalize occ-occ/virt-virt blocks separately
                    // -- pure gauge freedom, same as RHF/UHF SOSCF.
                    const Eigen::MatrixXd F_mo_new = C_new.transpose() * fock * C_new;
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> occ_solver(
                        F_mo_new.topLeftCorner(n_occ_i, n_occ_i));
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> virt_solver(
                        F_mo_new.bottomRightCorner(n_virt_i, n_virt_i));
                    if (occ_solver.info() != Eigen::Success || virt_solver.info() != Eigen::Success)
                        return std::unexpected(std::format(
                            "DFT SOSCF: semicanonicalization eigensolve failed at iteration {}",
                            iter));

                    Eigen::MatrixXd C_canon(nbasis, nbasis);
                    C_canon.leftCols(n_occ_i) = C_new.leftCols(n_occ_i) * occ_solver.eigenvectors();
                    C_canon.rightCols(n_virt_i) = C_new.rightCols(n_virt_i) * virt_solver.eigenvectors();
                    C_new = C_canon;

                    eps_new.resize(nbasis);
                    eps_new.head(n_occ_i) = occ_solver.eigenvalues();
                    eps_new.tail(n_virt_i) = virt_solver.eigenvalues();

                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "DFT SOSCF :",
                        std::format(
                            "step at iter {}: |g|={:.3e} v0={:.4f} eig={:.4e} converged={} "
                            "ah_iters={} ah_residual={:.3e} cap_fired={}",
                            iter, g.norm(), ah.v0, ah.eigenvalue, ah.converged, ah.iterations,
                            ah.residual_norm, cap_fired));
                    } // end deadband else
                }
                else
                {
                    auto diagonalization = diagonalize_in_ao_basis(
                        calculator,
                        X,
                        fock_for_diagonalization,
                        "KS");
                    if (!diagonalization)
                        return std::unexpected(diagonalization.error());
                    C_new = diagonalization->coefficients;
                    eps_new = diagonalization->energies;
                    calculator._info._scf.alpha.mo_symmetry = diagonalization->mo_symmetry;
                }

                const Eigen::MatrixXd next_density = density_from_orbitals(C_new, n_occ, 2.0);
                auto metrics = HartreeFock::SCF::restricted_iteration_metrics(
                    density,
                    next_density,
                    previous_total_energy,
                    total_energy);
                // Gate convergence on the DIIS residual as run_rhf does: a lone
                // He from hcore otherwise stops at a stalled step (dP = 0,
                // FPS-SPF ~1e-3), 6.2e-7 Eh above the minimum.
                metrics.diis_error = diis_error;

                const double iter_time = std::chrono::duration<double>(
                                             std::chrono::steady_clock::now() - iter_start)
                                             .count();
                HartreeFock::Logger::scf_iteration(
                    iter,
                    total_energy,
                    metrics.delta_energy,
                    metrics.delta_density_rms,
                    metrics.delta_density_max,
                    diis_error,
                    0.0,
                    iter_time);

                density = next_density;
                previous_total_energy = total_energy;
                // SOSCF: keep the reference basis current every
                // iteration (not just while active), so the switch
                // iteration always has a valid C_soscf_prev the moment
                // it fires -- same discipline RHF/UHF SOSCF use.
                C_soscf_prev = C_new;
                eps_soscf_prev = eps_new;

                HartreeFock::SCF::store_restricted_iteration(
                    calculator,
                    HartreeFock::SCF::RestrictedIterationData{
                        .density = density,
                        .fock = fock,
                        .mo_energies = eps_new,
                        .mo_coefficients = C_new,
                        .electronic_energy = electronic_energy,
                        .total_energy = total_energy},
                    metrics);

                result.total_energy = total_energy;
                result.xc_energy = xc_grid->total_energy + ks_potential->exact_exchange_energy;
                result.integrated_electrons = xc_grid->integrated_electrons;
                // PLANCK_DEBUG_GRID_ACC: absolute grid-accuracy probe.
                // int rho dr must equal the electron count EXACTLY, so the
                // deviation is a reference-free measure of the quadrature's
                // own error -- no PySCF, no FD, no fitting.
                if (std::getenv("PLANCK_DEBUG_GRID_ACC"))
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "Grid Accuracy :",
                        std::format("integrated_electrons = {:.10f}, deviation = {:.3e}",
                                    xc_grid->integrated_electrons,
                                    std::abs(xc_grid->integrated_electrons -
                                             static_cast<double>(calculator._molecule.total_nuclear_charge() -
                                                                 calculator._molecule.charge))));
                result.solvation_energy = pcm_energy;
                calculator._results.solvation_energy = pcm_energy; // results JSON

                if (HartreeFock::SCF::is_converged(calculator._scf, metrics, iter, kKsDiisStallFloor))
                {
                    // Store orbitals of the true KS matrix, not the DIIS
                    // extrapolation (same reason as run_rhf: with ~0 error
                    // vectors the extrapolated eigenvalues are arbitrary,
                    // and the gradient's W is built from them).
                    if (do_diis)
                    {
                        auto final_diag = diagonalize_in_ao_basis(calculator, X, fock, "KS");
                        if (!final_diag)
                            return std::unexpected(final_diag.error());
                        auto &alpha = calculator._info._scf.alpha;
                        alpha.mo_coefficients = final_diag->coefficients;
                        alpha.mo_energies = final_diag->energies;
                        alpha.mo_symmetry = final_diag->mo_symmetry;
                        alpha.density = density_from_orbitals(alpha.mo_coefficients, n_occ, 2.0);
                    }
                    calculator._info._is_converged = true;
                    result.converged = true;
                    HartreeFock::Logger::scf_footer();
                    HartreeFock::Logger::blank();
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "RKS Converged :",
                        std::format("E = {:.10f} Eh after {} iterations", total_energy, iter));
                    HartreeFock::Logger::blank();

                    return result;
                }
            }

            HartreeFock::Logger::scf_footer();
            return std::unexpected(std::format("RKS did not converge in {} iterations", max_iter));
        }

        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        if (n_unpaired < 0 || n_unpaired > n_electrons)
            return std::unexpected("Invalid multiplicity for UKS");
        if ((n_electrons - n_unpaired) % 2 != 0)
            return std::unexpected("Multiplicity inconsistent with electron count parity for UKS");

        const std::size_t n_alpha = static_cast<std::size_t>((n_electrons + n_unpaired) / 2);
        const std::size_t n_beta = static_cast<std::size_t>((n_electrons - n_unpaired) / 2);

        const double requested_level_shift = calculator._scf._level_shift;
        if (!std::isfinite(requested_level_shift) || requested_level_shift < 0.0)
            return std::unexpected("UKS level_shift must be finite and nonnegative (Hartree)");
        double active_level_shift = requested_level_shift;
        bool unshifted_polish = false;
        // The shifted fixed point is NOT the answer -- the shift is a
        // convergence aid, and removing it moves the density a long way
        // (measured: dP jumps to 1.4 on water-triplet/PBE the iteration the
        // shift comes off). Converging the shifted phase to the user's full
        // tol_density is therefore wasted work on a result about to be
        // discarded: on that case it spent 56 of its 70 shifted iterations
        // polishing below dP 1e-5, then had only 10 of an 80-iteration
        // budget left for the real, unshifted solve -- so the run failed
        // while converging correctly. Release the shift once the shifted
        // phase is merely STABLE and spend the budget where it counts.
        const double shift_release_tol =
            std::max(calculator._scf._tol_density * 1E3, 1E-6);

        if (requested_level_shift > 0.0)
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                std::format("Applying {:.6f} Eh to the iteration virtual spaces; physical energy is unchanged",
                            requested_level_shift));

        Eigen::MatrixXd alpha_density = calculator._info._scf.alpha.density;
        Eigen::MatrixXd beta_density = calculator._info._scf.beta.density;
        const Eigen::MatrixXd hcore_prime = X.transpose() * calculator._hcore * X;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> hcore_solver(hcore_prime);
        if (hcore_solver.info() != Eigen::Success)
            return std::unexpected("UKS initial HCore diagonalization failed");
        const Eigen::MatrixXd hcore_coefficients = X * hcore_solver.eigenvectors();
        if (alpha_density.rows() != static_cast<Eigen::Index>(nbasis) ||
            alpha_density.cols() != static_cast<Eigen::Index>(nbasis))
            alpha_density = density_from_orbitals(hcore_coefficients, n_alpha, 1.0);
        if (beta_density.rows() != static_cast<Eigen::Index>(nbasis) ||
            beta_density.cols() != static_cast<Eigen::Index>(nbasis))
            beta_density = density_from_orbitals(hcore_coefficients, n_beta, 1.0);

        // J and polarized XC couple both spins: extrapolate each physical
        // Fock pair with ONE coefficient vector, as in the UHF baseline.
        HartreeFock::UHFDIISState diis;
        const double restart_factor = calculator._scf._diis_restart_factor;
        double diis_err_prev = std::numeric_limits<double>::max();
        diis.max_vecs = calculator._scf._DIIS_dim;
        const bool use_diis = calculator._scf._use_DIIS;
        double previous_total_energy = 0.0;

        // Both energy and gradient DH calls must hand the same stationary
        // physical KS state to PT2. A small DIIS step alone is insufficient.
        const bool require_pt2_stationarity = inputs.require_pt2_stationarity;

        // SOSCF (D3.2, docs/SOSCF_DFT.md): the UKS analogue of
        // the RKS branch above, generalized to the coupled alpha/beta
        // step exactly the way U2 generalized S2 for UHF. Per-spin
        // reference orbitals persisted every iteration; the (a,i)
        // gradient/Hessian are evaluated in the PREVIOUS iteration's MO
        // basis against THIS iteration's Fock. Packing convention:
        // OrbitalHessian's UHF [0,nova) alpha + [nova,nova+novb)
        // beta, virtual-major (a*n_occ + i) within each block -- NOT a
        // third convention.
        Eigen::MatrixXd Ca_soscf_prev, Cb_soscf_prev;
        Eigen::VectorXd epsa_soscf_prev, epsb_soscf_prev;
        unsigned int soscf_window_start = 0;
        unsigned int soscf_stall_streak = 0;
        double soscf_auto_prev_err = std::numeric_limits<double>::max();
        // SOSCF_DFT.md invariant 3 (UKS hybrids): UKS hybrids -- global and
        // range-separated -- are now supported. The polarized h_op gains
        // the spin-resolved K response (-1*(c_fr*K_C + c_sr*K_SR) per
        // spin, from _compute_2e_k_uhf_direct); UKS h_op stays uniform 1x
        // (no RKS-style 2x on the kernel). PCM, SAO and an explicitly
        // requested level shift exclude SOSCF; do not mix a shifted
        // iteration with the unshifted SOSCF Hessian.
        // D3.2.1: same one-time diagnostic D2.2.4 built for RKS -- a
        // user requesting SOSCF (either trigger keyword) is told when
        // the request cannot be honored rather than silently running
        // plain DIIS.
        if ((calculator._scf._scf_soscf_diis_tol > 0.0 ||
             calculator._scf._scf_soscf_start > 0))
        {
            std::string reason;
            if (prepared.pcm)
                reason = "PCM solvation (not yet wired through DFT SOSCF)";
            else if (calculator._use_sao_blocking)
                reason = "SAO/symmetry blocking (not yet wired through DFT SOSCF)";
            else if (requested_level_shift > 0.0)
                reason = "UKS level shifting (SOSCF is deferred until physical-Fock polishing)";
            if (!reason.empty())
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "DFT SOSCF :",
                    std::format(
                        "scf_soscf_start/scf_soscf_diis_tol requested but disabled for this "
                        "run: {} -- running with plain DIIS only",
                        reason));
        }

        for (unsigned int iter = 1; iter <= max_iter; ++iter)
        {
            const auto iter_start = std::chrono::steady_clock::now();
            calculator._info._scf.alpha.density = alpha_density;
            calculator._info._scf.beta.density = beta_density;

            const auto [xc_lo, xc_hi] =
                mpi_grid_slice(prepared.molecular_grid.points.rows());

            auto xc_grid = evaluate_current_density_and_xc(
                calculator,
                prepared,
                x_functional,
                c_functional,
                xc_lo, xc_hi);
            if (!xc_grid)
                return std::unexpected("DFT density/XC evaluation failed: " + xc_grid.error());

            reduce_partial_xc_scalars(*xc_grid);

            auto ks_potential =
                assemble_current_ks_potential(calculator, prepared, *xc_grid, xc_lo, xc_hi);
            if (!ks_potential)
                return std::unexpected("DFT KS potential assembly failed: " + ks_potential.error());

            const Eigen::MatrixXd total_density = alpha_density + beta_density;
            Eigen::MatrixXd pcm_potential = Eigen::MatrixXd::Zero(nbasis, nbasis);
            double pcm_energy = 0.0;
            if (prepared.pcm && prepared.pcm->enabled())
            {
                auto pcm_result = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                    calculator,
                    prepared.shell_pairs,
                    *prepared.pcm,
                    total_density);
                if (!pcm_result)
                    return std::unexpected("DFT PCM reaction-field build failed: " + pcm_result.error());
                pcm_potential = std::move(pcm_result->reaction_potential);
                pcm_energy = pcm_result->solvation_energy;
            }

            const Eigen::MatrixXd fock_alpha = calculator._hcore + ks_potential->alpha + pcm_potential;
            const Eigen::MatrixXd fock_beta = calculator._hcore + ks_potential->beta + pcm_potential;

            const double electronic_energy_gas =
                (total_density.array() * calculator._hcore.array()).sum() +
                0.5 * (total_density.array() * ks_potential->coulomb.array()).sum() +
                xc_grid->total_energy +
                ks_potential->exact_exchange_energy;
            const double electronic_energy = electronic_energy_gas + pcm_energy;
            const double total_energy = electronic_energy + calculator._nuclear_repulsion + dispersion_energy;

            // Keep physical F/energy untouched. Shift the iteration
            // matrices before DIIS, separately for occupancy-one spins.
            Eigen::MatrixXd fock_alpha_iteration = fock_alpha;
            Eigen::MatrixXd fock_beta_iteration = fock_beta;
            if (active_level_shift > 0.0)
            {
                const auto shift_a = build_uks_level_shift_matrix(
                    calculator._overlap, alpha_density, active_level_shift);
                const auto shift_b = build_uks_level_shift_matrix(
                    calculator._overlap, beta_density, active_level_shift);
                if (!shift_a) return std::unexpected(shift_a.error());
                if (!shift_b) return std::unexpected(shift_b.error());
                fock_alpha_iteration += *shift_a;
                fock_beta_iteration += *shift_b;
            }

            double diis_error = 0.0;
            if (use_diis || requested_level_shift > 0.0 || require_pt2_stationarity)
            {
                const Eigen::MatrixXd error_alpha =
                    X.transpose() *
                    (fock_alpha * alpha_density * calculator._overlap - calculator._overlap * alpha_density * fock_alpha) * X;
                const Eigen::MatrixXd error_beta =
                    X.transpose() *
                    (fock_beta * beta_density * calculator._overlap - calculator._overlap * beta_density * fock_beta) * X;
                // `unshifted_polish` means only that the old shifted
                // history was discarded.  It must not suppress a new DIIS
                // history built from physical-Fock iterations: after the
                // transient SOSCF window ends, plain Roothaan updates can
                // otherwise enter a two-cycle.
                if (use_diis)
                {
                    // DIIS restart, matching run_uhf (src/scf/scf.cpp): one
                    // combined RMS over both spins, so the two channels are
                    // restarted together and keep a common history length.
                    const double cur_err = std::sqrt(
                        (error_alpha.squaredNorm() + error_beta.squaredNorm()) /
                        static_cast<double>(error_alpha.size() + error_beta.size()));
                    if (restart_factor > 0.0 && iter > 2 &&
                        cur_err > diis_err_prev * restart_factor)
                    {
                        diis.clear();
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DIIS :",
                            std::format("Subspace restarted at iter {} (error grew {:.1f}x)",
                                        iter, cur_err / diis_err_prev));
                    }
                    diis.push(fock_alpha_iteration, fock_beta_iteration, error_alpha, error_beta);
                    diis_err_prev = cur_err;
                }
                // Keep the stricter maximum-spin physical residual for
                // convergence/SOSCF gates; the combined RMS is only DIIS's
                // minimization/restart objective, not a relaxed SCF limit.
                diis_error = std::max(error_alpha.norm(), error_beta.norm()) / static_cast<double>(nbasis);
            }

            // ── SOSCF window selection (D3.2) ────────────────────────
            // Structural copy of the RKS branch's own gate, which is
            // itself a copy of RHF/UHF's -- same scf_soscf_* keywords,
            // same criterion-or-fixed-iteration logic, same three
            // exclusions (hybrid / PCM / SAO).
            const bool sao_active_uks = calculator._use_sao_blocking &&
                                        calculator._sao_transform.rows() ==
                                            static_cast<Eigen::Index>(nbasis) &&
                                        calculator._sao_transform.cols() ==
                                            static_cast<Eigen::Index>(nbasis) &&
                                        !calculator._sao_block_sizes.empty();
            const bool soscf_enabled =
                (calculator._scf._scf_soscf_diis_tol > 0.0 ||
                 calculator._scf._scf_soscf_start > 0 ||
                 calculator._scf._scf_soscf_auto_stall > 0) &&
                !sao_active_uks && !prepared.pcm && active_level_shift == 0.0;

            // Auto-SOSCF stagnation counter: consecutive iterations whose
            // DIIS error failed to improve by the required factor.
            if (diis_error > 0.0)
            {
                if (diis_error > soscf_auto_prev_err * calculator._scf._scf_soscf_auto_factor)
                    ++soscf_stall_streak;
                else
                    soscf_stall_streak = 0;
                soscf_auto_prev_err = diis_error;
            }

            if (soscf_enabled && soscf_window_start == 0)
            {
                const bool criterion_fires =
                    calculator._scf._scf_soscf_diis_tol > 0.0
                        ? (use_diis && diis_error > 0.0 &&
                           diis_error < calculator._scf._scf_soscf_diis_tol &&
                           iter >= calculator._scf._scf_soscf_min_iter)
                        : (calculator._scf._scf_soscf_start > 0 &&
                           iter >= calculator._scf._scf_soscf_start);
                const bool auto_fires =
                    calculator._scf._scf_soscf_auto_stall > 0 &&
                    soscf_stall_streak >= calculator._scf._scf_soscf_auto_stall &&
                    iter >= calculator._scf._scf_soscf_min_iter;
                if (criterion_fires || auto_fires)
                {
                    soscf_window_start = iter;
                    if (auto_fires && !criterion_fires)
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DFT UKS SOSCF :",
                            std::format("Auto-engaged at iter {} after {} stagnant "
                                        "iterations (DIIS error {:.3e})",
                                        iter, soscf_stall_streak, diis_error));
                }
            }
            const bool soscf_active =
                soscf_enabled && soscf_window_start > 0 &&
                iter < soscf_window_start + calculator._scf._scf_soscf_cycles &&
                Ca_soscf_prev.size() > 0;
            if (soscf_window_start > 0 &&
                iter == soscf_window_start + calculator._scf._scf_soscf_cycles)
            {
                diis.clear();
                diis_err_prev = std::numeric_limits<double>::max();
            }

            const bool do_diis_uks = use_diis && !soscf_active;
            const bool uks_extrapolated = do_diis_uks && diis.ready();
            const auto fock_pair_diag = uks_extrapolated
                ? diis.extrapolate() : std::make_pair(fock_alpha_iteration, fock_beta_iteration);
            const Eigen::MatrixXd &fock_alpha_diag = fock_pair_diag.first;
            const Eigen::MatrixXd &fock_beta_diag = fock_pair_diag.second;

            Eigen::MatrixXd Ca_new, Cb_new;
            Eigen::VectorXd epsa_new, epsb_new;
            std::vector<std::string> mo_sym_a_new, mo_sym_b_new;
            if (soscf_active)
            {
                // ── SOSCF (D3.2) ────────────────────────────────────
                // g_ai^sigma = F_mo^sigma(a,i), paired with the composed
                // polarized h_op UNSCALED. D3.1 measured the scale
                // convention against the true UKS E(kappa):
                // d2E_total/dkappa2 = 2 * H_bare_polarized with the
                // UHF-convention unscaled dP = C_a*C_i^T + C_i*C_a^T
                // (no closed-shell 2x). Since a Newton step depends only
                // on the ratio g/H and g_true = 2*g_bare, using
                // g = F_mo against the unscaled h_op reproduces the true
                // step -- exactly UHF's own conclusion.
                const int n_alpha_i = static_cast<int>(n_alpha);
                const int n_beta_i = static_cast<int>(n_beta);
                const int n_virt_a_i = static_cast<int>(nbasis) - n_alpha_i;
                const int n_virt_b_i = static_cast<int>(nbasis) - n_beta_i;
                const int nova = n_virt_a_i * n_alpha_i;
                const int novb = n_virt_b_i * n_beta_i;

                const Eigen::MatrixXd Ca_occ = Ca_soscf_prev.leftCols(n_alpha_i);
                const Eigen::MatrixXd Ca_virt = Ca_soscf_prev.rightCols(n_virt_a_i);
                const Eigen::MatrixXd Cb_occ = Cb_soscf_prev.leftCols(n_beta_i);
                const Eigen::MatrixXd Cb_virt = Cb_soscf_prev.rightCols(n_virt_b_i);

                const Eigen::MatrixXd Fa_mo =
                    Ca_soscf_prev.transpose() * fock_alpha * Ca_soscf_prev;
                const Eigen::MatrixXd Fb_mo =
                    Cb_soscf_prev.transpose() * fock_beta * Cb_soscf_prev;
                Eigen::VectorXd g(nova + novb);
                for (int a = 0; a < n_virt_a_i; ++a)
                    for (int i = 0; i < n_alpha_i; ++i)
                        g(a * n_alpha_i + i) = Fa_mo(n_alpha_i + a, i);
                for (int a = 0; a < n_virt_b_i; ++a)
                    for (int i = 0; i < n_beta_i; ++i)
                        g(nova + a * n_beta_i + i) = Fb_mo(n_beta_i + a, i);

                DFT::Driver::UksOrbitalHessianInputs h_in;
                h_in.basis = &calculator._shells;
                h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
                h_in.shell_pairs = &prepared.shell_pairs;
                h_in.molecular_grid = &prepared.molecular_grid;
                h_in.ao_grid = &prepared.dense_ao();
                h_in.alpha_density = alpha_density;
                h_in.beta_density = beta_density;
                h_in.Ca_occ = Ca_occ;
                h_in.Ca_virt = Ca_virt;
                h_in.Cb_occ = Cb_occ;
                h_in.Cb_virt = Cb_virt;
                h_in.eps_a = epsa_soscf_prev;
                h_in.eps_b = epsb_soscf_prev;
                h_in.x_functional = &x_functional;
                h_in.c_functional = &c_functional;
                h_in.engine = calculator._integral._engine;
                h_in.tol_eri = calculator._integral._tol_eri;
                h_in.sym_ops = calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr;
                h_in.full_range_exchange_coefficient = xc_grid->full_range_exchange_coefficient;
                h_in.short_range_exchange_coefficient = xc_grid->short_range_exchange_coefficient;
                h_in.range_separation_omega = xc_grid->range_separation_omega;
                auto h_op_res = DFT::Driver::build_uks_orbital_hessian_op(h_in);
                if (!h_op_res)
                    return std::unexpected("DFT UKS SOSCF: " + h_op_res.error());
                const auto &h_op = *h_op_res;
                const auto g_op = [&g]() -> Eigen::VectorXd
                { return g; };

                HartreeFock::SCF::AugHessianOptions ah_opts;
                ah_opts.ah_start_tol = std::max(1e-8, 0.1 * g.norm());
                Eigen::VectorXd x0 = -g;
                const double x0_norm = x0.norm();
                if (std::isfinite(x0_norm) && x0_norm > 0.0)
                    x0 /= x0_norm;
                const HartreeFock::SCF::AugHessianResult ah =
                    HartreeFock::SCF::solve_augmented_hessian(
                        h_op, g_op, nullptr, x0, ah_opts);

                constexpr double kSoscfMaxRot = 0.20;
                Eigen::MatrixXd kappa_a = Eigen::MatrixXd::Zero(nbasis, nbasis);
                Eigen::MatrixXd kappa_b = Eigen::MatrixXd::Zero(nbasis, nbasis);
                bool cap_fired = false;
                if (ah.x.size() == nova + novb && ah.x.allFinite())
                {
                    Eigen::VectorXd step = ah.x;
                    const double max_elem = step.cwiseAbs().maxCoeff();
                    if (max_elem > kSoscfMaxRot)
                    {
                        step *= kSoscfMaxRot / max_elem;
                        cap_fired = true;
                    }
                    for (int a = 0; a < n_virt_a_i; ++a)
                        for (int i = 0; i < n_alpha_i; ++i)
                        {
                            const double v = step(a * n_alpha_i + i);
                            kappa_a(n_alpha_i + a, i) = v;
                            kappa_a(i, n_alpha_i + a) = -v;
                        }
                    for (int a = 0; a < n_virt_b_i; ++a)
                        for (int i = 0; i < n_beta_i; ++i)
                        {
                            const double v = step(nova + a * n_beta_i + i);
                            kappa_b(n_beta_i + a, i) = v;
                            kappa_b(i, n_beta_i + a) = -v;
                        }
                }
                Ca_new = HartreeFock::SCF::apply_orbital_rotation(
                    Ca_soscf_prev, kappa_a, calculator._overlap);
                Cb_new = HartreeFock::SCF::apply_orbital_rotation(
                    Cb_soscf_prev, kappa_b, calculator._overlap);
                if (!Ca_new.allFinite() || !Cb_new.allFinite())
                    return std::unexpected(std::format(
                        "DFT UKS SOSCF: orbital rotation produced non-finite coefficients at "
                        "iteration {}",
                        iter));

                // Semicanonicalize each spin channel separately -- pure
                // gauge freedom, same as RHF/UHF/RKS SOSCF.
                auto semicanon = [&](const Eigen::MatrixXd &C_in, const Eigen::MatrixXd &F_in,
                                     int n_occ_s, int n_virt_s, const char *tag)
                    -> std::expected<std::pair<Eigen::MatrixXd, Eigen::VectorXd>, std::string>
                {
                    const Eigen::MatrixXd F_mo_new = C_in.transpose() * F_in * C_in;
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> occ_solver(
                        F_mo_new.topLeftCorner(n_occ_s, n_occ_s));
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> virt_solver(
                        F_mo_new.bottomRightCorner(n_virt_s, n_virt_s));
                    if (occ_solver.info() != Eigen::Success || virt_solver.info() != Eigen::Success)
                        return std::unexpected(std::format(
                            "DFT UKS SOSCF: {} semicanonicalization eigensolve failed at "
                            "iteration {}",
                            tag, iter));
                    Eigen::MatrixXd C_canon(nbasis, nbasis);
                    C_canon.leftCols(n_occ_s) = C_in.leftCols(n_occ_s) * occ_solver.eigenvectors();
                    C_canon.rightCols(n_virt_s) = C_in.rightCols(n_virt_s) * virt_solver.eigenvectors();
                    Eigen::VectorXd eps_out(nbasis);
                    eps_out.head(n_occ_s) = occ_solver.eigenvalues();
                    eps_out.tail(n_virt_s) = virt_solver.eigenvalues();
                    return std::make_pair(C_canon, eps_out);
                };
                auto canon_a = semicanon(Ca_new, fock_alpha, n_alpha_i, n_virt_a_i, "alpha");
                if (!canon_a)
                    return std::unexpected(canon_a.error());
                Ca_new = std::move(canon_a->first);
                epsa_new = std::move(canon_a->second);
                auto canon_b = semicanon(Cb_new, fock_beta, n_beta_i, n_virt_b_i, "beta");
                if (!canon_b)
                    return std::unexpected(canon_b.error());
                Cb_new = std::move(canon_b->first);
                epsb_new = std::move(canon_b->second);

                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "DFT UKS SOSCF :",
                    std::format(
                        "step at iter {}: |g|={:.3e} v0={:.4f} eig={:.4e} converged={} "
                        "ah_iters={} ah_residual={:.3e} cap_fired={}",
                        iter, g.norm(), ah.v0, ah.eigenvalue, ah.converged, ah.iterations,
                        ah.residual_norm, cap_fired));
            }
            else
            {
                auto alpha_diagonalization = diagonalize_in_ao_basis(
                    calculator,
                    X,
                    fock_alpha_diag,
                    "Alpha KS");
                if (!alpha_diagonalization)
                    return std::unexpected(alpha_diagonalization.error());
                auto beta_diagonalization = diagonalize_in_ao_basis(
                    calculator,
                    X,
                    fock_beta_diag,
                    "Beta KS");
                if (!beta_diagonalization)
                    return std::unexpected(beta_diagonalization.error());
                Ca_new = std::move(alpha_diagonalization->coefficients);
                epsa_new = std::move(alpha_diagonalization->energies);
                Cb_new = std::move(beta_diagonalization->coefficients);
                epsb_new = std::move(beta_diagonalization->energies);
                mo_sym_a_new = std::move(alpha_diagonalization->mo_symmetry);
                mo_sym_b_new = std::move(beta_diagonalization->mo_symmetry);
            }

            const Eigen::MatrixXd next_alpha_density =
                density_from_orbitals(Ca_new, n_alpha, 1.0);
            const Eigen::MatrixXd next_beta_density =
                density_from_orbitals(Cb_new, n_beta, 1.0);
            auto metrics = HartreeFock::SCF::unrestricted_iteration_metrics(
                alpha_density,
                beta_density,
                next_alpha_density,
                next_beta_density,
                previous_total_energy,
                total_energy);
            metrics.diis_error = diis_error; // stalled-step guard, as run_uhf
            if (requested_level_shift > 0.0 || require_pt2_stationarity)
            {
                // Opposite alpha/beta changes must not cancel in the
                // total-density convergence metric during this handoff.
                const Eigen::MatrixXd da = next_alpha_density - alpha_density;
                const Eigen::MatrixXd db = next_beta_density - beta_density;
                metrics.delta_density_max = std::max(da.cwiseAbs().maxCoeff(), db.cwiseAbs().maxCoeff());
                metrics.delta_density_rms = std::max(da.norm(), db.norm()) / static_cast<double>(nbasis);
            }

            const double iter_time = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - iter_start)
                                         .count();
            HartreeFock::Logger::scf_iteration(
                iter,
                total_energy,
                metrics.delta_energy,
                metrics.delta_density_rms,
                metrics.delta_density_max,
                diis_error,
                0.0,
                iter_time);

            alpha_density = next_alpha_density;
            beta_density = next_beta_density;
            previous_total_energy = total_energy;
            // SOSCF (D3.2): keep the per-spin reference basis current
            // every iteration so the switch iteration always has a valid
            // Ca_soscf_prev/Cb_soscf_prev the moment it fires -- same
            // discipline RHF/UHF/RKS SOSCF use.
            Ca_soscf_prev = Ca_new;
            Cb_soscf_prev = Cb_new;
            epsa_soscf_prev = epsa_new;
            epsb_soscf_prev = epsb_new;

            HartreeFock::SCF::store_unrestricted_iteration(
                calculator,
                HartreeFock::SCF::UnrestrictedIterationData{
                    .alpha_density = alpha_density,
                    .beta_density = beta_density,
                    .alpha_fock = fock_alpha,
                    .beta_fock = fock_beta,
                    .alpha_mo_energies = epsa_new,
                    .beta_mo_energies = epsb_new,
                    .alpha_mo_coefficients = Ca_new,
                    .beta_mo_coefficients = Cb_new,
                    .electronic_energy = electronic_energy,
                    .total_energy = total_energy},
                metrics);
            calculator._info._scf.alpha.mo_symmetry = mo_sym_a_new;
            calculator._info._scf.beta.mo_symmetry = mo_sym_b_new;

            result.total_energy = total_energy;
            result.xc_energy = xc_grid->total_energy + ks_potential->exact_exchange_energy;
            result.integrated_electrons = xc_grid->integrated_electrons;
            result.solvation_energy = pcm_energy;
            calculator._results.solvation_energy = pcm_energy; // results JSON

            // Release the shift on a loose stability test, well before the
            // full convergence gate: see shift_release_tol above.
            //
            // Deliberately NOT also released on stagnation. That was tried:
            // on the h2o2 cation the shifted phase never reaches
            // shift_release_tol, so a stall-based release looks like the
            // obvious fix -- but releasing there DIVERGES the run, walking a
            // nearly-converged -148.90347 out to -142.36 over ~20 iterations
            // into a period-2 limit cycle. Measured both ways: with the
            // stall release the run ends at -142.36 |dP| 1.68; without it,
            // at -148.9035 |dP| 7e-6, still converging. The shift is doing
            // load-bearing work on this system and must not be dropped early.
            if (active_level_shift > 0.0 && iter > 1 &&
                metrics.delta_density_max < shift_release_tol)
            {
                // A shifted fixed point is not a post-KS handoff.
                // Rebuild physical F at the new density next iteration,
                // diagonalize it without extrapolation, and reconverge.
                active_level_shift = 0.0;
                unshifted_polish = true;
                diis.clear();
                diis_err_prev = std::numeric_limits<double>::max();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                    std::format("Shift released at dP {:.3e}; reconverging physical Fock "
                                "before post-KS handoff", metrics.delta_density_max));
                continue;
            }

            if (HartreeFock::SCF::is_converged(calculator._scf, metrics, iter, kKsDiisStallFloor))
            {
                if (active_level_shift > 0.0)
                {
                    // Fallback: converged while still shifted (a tol_density
                    // looser than shift_release_tol). Same handoff.
                    active_level_shift = 0.0;
                    unshifted_polish = true;
                    diis.clear();
                    diis_err_prev = std::numeric_limits<double>::max();
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                        "Shift removed; reconverging physical Fock before post-KS handoff");
                    continue;
                }
                if(require_pt2_stationarity)
                {
                    // DIIS's extrapolated F may reproduce P while retaining
                    // nonphysical oo/vv energies. If necessary finish with
                    // the existing unshifted physical-Fock iteration path,
                    // within the user's original max_iter budget.
                    const double canonical_error=std::max(
                        (Ca_new.transpose()*fock_alpha*Ca_new-Eigen::MatrixXd(epsa_new.asDiagonal())).cwiseAbs().maxCoeff(),
                        (Cb_new.transpose()*fock_beta*Cb_new-Eigen::MatrixXd(epsb_new.asDiagonal())).cwiseAbs().maxCoeff());
                    if(!std::isfinite(canonical_error))
                        return std::unexpected("UKS PT2 handoff: nonfinite physical canonical residual.");
                    if(canonical_error>1e-9)
                    {
                        if(!unshifted_polish)
                            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,"DFT UKS PT2 handoff :",
                                std::format("Physical canonical residual {:.3e}; continuing unshifted SCF within max_cycles",canonical_error));
                        unshifted_polish=true;
                        diis.clear();
                        diis_err_prev=std::numeric_limits<double>::max();
                        continue;
                    }
                }
                if (unshifted_polish)
                {
                    const auto canonical_a = validate_uks_unshifted_orbitals(
                        fock_alpha, calculator._overlap, Ca_new, epsa_new);
                    const auto canonical_b = validate_uks_unshifted_orbitals(
                        fock_beta, calculator._overlap, Cb_new, epsb_new);
                    if (!canonical_a) return std::unexpected(canonical_a.error());
                    if (!canonical_b) return std::unexpected(canonical_b.error());
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                        "Unshifted canonical orbitals verified for post-KS handoff");
                }
                // Store orbitals of the true KS matrices, not the DIIS
                // extrapolation (same reason as run_uhf; the PT2 check above
                // guards the same defect for double hybrids only).
                if (uks_extrapolated)
                {
                    auto final_a = diagonalize_in_ao_basis(calculator, X, fock_alpha, "Alpha KS");
                    if (!final_a)
                        return std::unexpected(final_a.error());
                    auto final_b = diagonalize_in_ao_basis(calculator, X, fock_beta, "Beta KS");
                    if (!final_b)
                        return std::unexpected(final_b.error());
                    auto &alpha = calculator._info._scf.alpha;
                    auto &beta = calculator._info._scf.beta;
                    alpha.mo_coefficients = std::move(final_a->coefficients);
                    alpha.mo_energies = std::move(final_a->energies);
                    alpha.mo_symmetry = std::move(final_a->mo_symmetry);
                    beta.mo_coefficients = std::move(final_b->coefficients);
                    beta.mo_energies = std::move(final_b->energies);
                    beta.mo_symmetry = std::move(final_b->mo_symmetry);
                    alpha.density = density_from_orbitals(alpha.mo_coefficients, n_alpha, 1.0);
                    beta.density = density_from_orbitals(beta.mo_coefficients, n_beta, 1.0);
                }
                calculator._info._is_converged = true;
                result.converged = true;
                HartreeFock::Logger::scf_footer();
                HartreeFock::Logger::blank();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "UKS Converged :",
                    std::format("E = {:.10f} Eh after {} iterations", total_energy, iter));
                HartreeFock::Logger::blank();

                return result;
            }
        }

        HartreeFock::Logger::scf_footer();
        return std::unexpected(std::format("UKS did not converge in {} iterations{}", max_iter,
            unshifted_polish ? " (unshifted level-shift handoff incomplete)" : ""));
    }

} // namespace DFT::Driver
