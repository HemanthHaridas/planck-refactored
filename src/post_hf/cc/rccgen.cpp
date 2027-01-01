#include "post_hf/cc/rccgen.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <format>
#include <optional>

#include "io/logging.h"
#include "post_hf/cc/cc_amplitude_checkpoint.h"
#include "post_hf/cc/ccsd_t.h"
#include "post_hf/cc/generated_arbitrary_runtime.h"
#include "post_hf/cc/generated_kernel_registry.h"
#include "post_hf/integrals.h"
#include "integrals/multipole.h"

#include <Eigen/Eigenvalues>

#ifndef PLANCK_CC_ARBITRARY_LOWER_RANKS
#define PLANCK_CC_ARBITRARY_LOWER_RANKS 0
#endif

namespace HartreeFock::Correlation::CC
{
    namespace
    {
        // Solve the generated arbitrary-order RCC path at `rank`, returning the
        // full solve result (state carries the converged amplitudes). When
        // `warm_start` and a lower generated rank exists (the registry floors at
        // 4, so this fires for rank >= 5), recurse to rank-1 first and seed
        // T1..T(rank-1) from its converged amplitudes; the rank-`rank` loop then
        // mostly iterates the top block. cc4 (rank 4) always cold-starts: the
        // generated arbitrary registry has no rank-3 kernel to seed from.
        // ponytail: cc4-from-CCSDT seeding needs the rank-3 kernel re-emitted with
        // ArbitraryOrderRCCAmplitudes (today's ccsdt TU targets RCCSDTAmplitudes
        // for tensor_backend); wire that when cc4 cold-start time actually bites.
        // Try to seed `state` from a .ccamp sidecar next to the run's checkpoint.
        // Returns true iff a usable sidecar was found and applied. Any problem
        // (absent, stale, dim-mismatch, corrupt) logs and returns false so the
        // caller falls through to the cold / W6 path — a restart is an
        // optimization, never a correctness gate.
        bool try_restart_from_sidecar(
            HartreeFock::Calculator &calculator,
            ArbitraryOrderTensorCCState<RCCReference> &state,
            int rank,
            const std::string &tag,
            std::optional<ArbitraryOrderRCCAmplitudes> &lambda_seed)
        {
            const bool restart_requested =
                calculator._scf._guess == HartreeFock::SCFGuess::ReadDensity ||
                calculator._scf._guess == HartreeFock::SCFGuess::ReadFull;
            if (!restart_requested || calculator._checkpoint_path.empty())
                return false;

            const std::string ccamp_path =
                std::filesystem::path(calculator._checkpoint_path).replace_extension(".ccamp").string();
            if (!std::filesystem::exists(ccamp_path))
                return false;

            auto chk = load_cc_amplitudes(ccamp_path);
            if (!chk)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, tag,
                    std::format("Ignoring CC amplitude checkpoint '{}': {}", ccamp_path, chk.error()));
                return false;
            }

            // C1: load_cc_amplitudes deliberately does not validate against a
            // live reference (its own header says so) -- it defers to the
            // seed hook's per-rank DIM check. That catches a wrong SHAPE, not
            // a wrong MEANING: two different bases (or two different
            // molecules/geometries under the same basis) can produce
            // identical n_occ/n_virt, in which case a stale-but-same-shaped
            // sidecar seeds a wrong basin SILENTLY -- the seed hook has no
            // way to tell that apart from a legitimate restart, and the
            // energy from a wrong-basin warm start is still a plausible
            // number, not an obvious failure.
            //
            // basis_name and n_occ/n_virt are exactly the metadata
            // save_cc_amplitudes already writes from the SAME live sources
            // compared here (calculator._basis._basis_name,
            // state.reference.orbital_partition.n_occ/n_virt in the write
            // site above) -- checking them is comparing a sidecar's own
            // declared provenance against the run it is about to seed, not
            // inventing new metadata. A mismatch degrades to cold-start with
            // a warning, the same policy every other sidecar problem here
            // uses -- restart is an optimization, never a correctness gate.
            if (chk->meta.basis_name != calculator._basis._basis_name)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, tag,
                    std::format(
                        "Ignoring CC amplitude checkpoint '{}': basis '{}' does not match "
                        "this run's basis '{}'; cold-starting.",
                        ccamp_path, chk->meta.basis_name, calculator._basis._basis_name));
                return false;
            }
            if (chk->meta.n_occ != static_cast<std::uint64_t>(state.reference.orbital_partition.n_occ) ||
                chk->meta.n_virt != static_cast<std::uint64_t>(state.reference.orbital_partition.n_virt))
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, tag,
                    std::format(
                        "Ignoring CC amplitude checkpoint '{}': n_occ/n_virt "
                        "{}/{} does not match this run's {}/{}; cold-starting.",
                        ccamp_path, chk->meta.n_occ, chk->meta.n_virt,
                        state.reference.orbital_partition.n_occ,
                        state.reference.orbital_partition.n_virt));
                return false;
            }

            // SCF phases (and rotations within degenerate sets) differ between
            // runs; rotate t and λ onto this run's orbitals.
            {
                const auto &part = state.reference.orbital_partition;
                const Eigen::MatrixXd C = calculator._info._scf.alpha.mo_coefficients.leftCols(
                    part.n_occ + part.n_virt);
                if (auto aligned = align_checkpoint_to_orbitals(*chk, {C}, calculator._overlap, {part.n_occ});
                    !aligned)
                {
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning, tag,
                        std::format("Ignoring CC amplitude checkpoint '{}': {}; cold-starting.",
                                    ccamp_path, aligned.error()));
                    return false;
                }
            }

            // The seed hook validates per-rank dims; a sidecar carrying more ranks
            // than this solve would over-fill, so cap it. Fewer ranks (e.g. a
            // ccsdt sidecar seeding a cc4 run) is exactly the intended partial seed.
            if (chk->amplitudes.by_rank.size() > static_cast<std::size_t>(rank))
                chk->amplitudes.by_rank.resize(static_cast<std::size_t>(rank));

            auto applied = seed_arbitrary_order_amplitudes(state, chk->amplitudes);
            if (!applied)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, tag,
                    std::format("CC amplitude checkpoint '{}' does not fit this run ({}); cold-starting.",
                                ccamp_path, applied.error()));
                return false;
            }

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, tag,
                std::format("Warm-started rank {} from CC amplitude checkpoint '{}' (seeded {} rank(s), method '{}').",
                            rank, ccamp_path, chk->amplitudes.by_rank.size(), chk->meta.method));
            // λ was solved at the stored t, which just seeded this run.
            if (chk->lambdas)
            {
                lambda_seed = std::move(chk->lambdas);
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, tag,
                    std::format("Read λ from CC amplitude checkpoint '{}'.", ccamp_path));
            }
            return true;
        }

        std::expected<GeneratedArbitraryOrderSolveResult<RCCReference>, std::string>
        solve_generated_rcc(
            HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            int rank,
            bool warm_start,
            bool try_restart,
            const std::string &tag,
            std::optional<ArbitraryOrderRCCAmplitudes> &lambda_seed,
            std::optional<TensorCCBlockCache> blocks = std::nullopt)
        {
            auto state_res = prepare_generated_arbitrary_order_state(
                calculator, shell_pairs, rank, tag, std::move(blocks));
            if (!state_res)
                return std::unexpected(state_res.error());

            auto kernels_res = make_generated_rcc_kernels(rank);
            if (!kernels_res)
                return std::unexpected(kernels_res.error());

            // Gap B4: allocate the higher Sz sector amplitude blocks the bundle
            // declares (prepare ran before the bundle was known). No-op for
            // methods without sectors (<= CCSDT).
            ensure_amplitude_sectors(*state_res, *kernels_res);

            // A sidecar restart supersedes the W6 in-memory recursion: if the file
            // already supplied the lower-rank amplitudes there is no point solving
            // rank-1 again in memory.
            const bool seeded_from_disk =
                try_restart && try_restart_from_sidecar(calculator, *state_res, rank, tag, lambda_seed);

            // The lowest generated rank the registry can supply. With the rank-3
            // arbitrary companion built it is 3 (cc4 warm-starts from a generated
            // cc3); otherwise 4 (only cc5+ can recurse).
            constexpr int generated_floor = PLANCK_CC_ARBITRARY_LOWER_RANKS ? 3 : 4;
            if (!seeded_from_disk && warm_start && rank - 1 >= generated_floor)
            {
                // The integral blocks do not depend on the rank: lend them to the
                // lower solve and take them back, so there is one set of them.
                std::optional<ArbitraryOrderRCCAmplitudes> unused;
                auto seed_res = solve_generated_rcc(
                    calculator, shell_pairs, rank - 1, warm_start, false, tag, unused,
                    std::move(state_res->mo_blocks));
                if (!seed_res)
                    return std::unexpected(std::format(
                        "warm-start rank-{} seed failed: {}", rank - 1, seed_res.error()));
                state_res->mo_blocks = std::move(seed_res->state.mo_blocks);
                auto applied = seed_arbitrary_order_amplitudes(
                    *state_res, seed_res->state.amplitudes);
                if (!applied)
                    return std::unexpected(applied.error());
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, tag,
                    std::format("Warm-started rank {} from converged rank {} (seeded T1..T{}).",
                                rank, rank - 1, rank - 1));
            }

            const unsigned int max_iter =
                std::max(calculator._scf.get_max_cycles(calculator._shells.nbasis()), 100u);
            const double tol_energy = calculator._scf._tol_energy;
            const double tol_residual = calculator._scf._tol_density;
            const double damping = calculator._scf._cc_damping;
            if (tol_energy <= 0.0)
                return std::unexpected("tol_energy must be positive.");
            if (tol_residual <= 0.0)
                return std::unexpected("tol_density must be positive.");
            if (damping < 0.0 || damping > 1.0)
                return std::unexpected("cc_damping must be between 0 and 1.");

            return run_generated_arbitrary_order_iterations(
                std::move(*state_res),
                *kernels_res,
                max_iter,
                tol_energy,
                tol_residual,
                damping,
                calculator._scf._use_DIIS,
                static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)),
                std::format("{}(rank {})", tag, rank));
        }
    } // namespace

    std::string rcc_method_label(int rank)
    {
        switch (rank)
        {
        case 2:
            return "RCCSD";
        case 3:
            return "RCCSDT";
        case 4:
            return "RCCSDTQ";
        default:
            return std::format("RCC{}", rank);
        }
    }

    std::expected<void, std::string> report_cc_density_properties(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const std::vector<Eigen::MatrixXd> &D_mo,
        const std::vector<Eigen::MatrixXd> &C,
        const std::string &method,
        const std::string &tag)
    {
        const Eigen::MatrixXd &S = calculator._overlap;
        Eigen::MatrixXd P = Eigen::MatrixXd::Zero(S.rows(), S.cols());
        for (std::size_t s = 0; s < D_mo.size(); ++s)
        {
            if (C[s].rows() != S.rows() || C[s].cols() != D_mo[s].rows())
                return std::unexpected("CC density: MO coefficients do not match the density.");
            P += C[s] * D_mo[s] * C[s].transpose();
        }

        auto moments = HartreeFock::ObaraSaika::_compute_multipole_moments_for_density(calculator, shell_pairs, P);
        if (!moments)
            return std::unexpected("CC density: " + moments.error());
        const Eigen::Vector3d &mu = moments->total_dipole;
        calculator._results.cc_dipole = mu;
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, tag,
            std::format("CC dipole (a.u.) x = {:.10f}  y = {:.10f}  z = {:.10f}", mu.x(), mu.y(), mu.z()));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, tag,
                                     std::format("CC dipole norm = {:.10f}", mu.norm()));

        // Natural orbitals of the total density in the AO metric.
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(S * P * S, S);
        if (es.info() != Eigen::Success)
            return std::unexpected("CC density: natural-orbital diagonalization failed.");
        calculator._natural_occupations = es.eigenvalues().reverse();
        calculator._natural_orbitals = es.eigenvectors().rowwise().reverse();
        calculator._natural_orbital_method = method + " unrelaxed";
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, tag,
            std::format("CC natural occupation sum = {:.10f}", calculator._natural_occupations.sum()));
        for (Eigen::Index k = 0; k < calculator._natural_occupations.size(); ++k)
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, tag,
                std::format("CC total natural occupation {} = {:.10f}", k + 1,
                            calculator._natural_occupations(k)));
        return {};
    }

    std::expected<void, std::string> run_rccgen(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
            return std::unexpected(
                "run_rccgen: the generated RCC path is currently available only for "
                "single-point calculations.");

        // The generated RCC kernels (ccsd(t), cc2..cc6, ccsdt_gen) are correct
        // only as the spatial spin-adapted emit; OFF emits the historical
        // spin-orbital defect, which converges to a wrong energy.
#ifndef PLANCK_CC_SPIN_ADAPT
#define PLANCK_CC_SPIN_ADAPT 1 // CMake always defines it; ON is its default.
#endif
        if (!PLANCK_CC_SPIN_ADAPT)
            return std::unexpected(
                "run_rccgen: this build emitted the generated RCC kernels without spin "
                "adaptation (-DPLANCK_CC_SPIN_ADAPT=OFF), which gives wrong energies. "
                "Reconfigure with -DPLANCK_CC_SPIN_ADAPT=ON.");

        calculator._have_ccsd_reference_energy = false;
        calculator._ccsd_reference_correlation_energy = 0.0;

        // Excitation rank for the generated arbitrary-order RCC path (cc4=4,
        // cc5=5, cc6=6, and cc3/ccsdt_gen=3 when the rank-3 companion is built),
        // set from the %posthf `correlation` keyword. The runtime solver and the
        // registry are both rank-generic, so a single call site serves every rank
        // the build generated. Rank 3 through this path (Route B) is what lets a
        // ccsdt_gen run write a SPATIAL .ccamp that a later cc4 run seeds from.
        // Rank 2 is generated in every build; the registry refuses ranks this
        // build did not generate (rank 3 without the companion, rank > MAXORDER).
        const int rank = calculator._scf._cc_generated_rank;
        if (rank < 2)
            return std::unexpected(std::format(
                "run_rccgen: generated arbitrary-order RCC path requires rank >= 2, got {}.",
                rank));

        const std::string method = rcc_method_label(rank);
        const std::string tag = method + " :";

        const bool warm_start = calculator._scf._cc_warm_start;
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            tag,
            std::format(
                "Running generated arbitrary-order RCC tensor kernels (rank={}, warm_start={}).",
                rank, warm_start ? "on" : "off"));

        std::optional<ArbitraryOrderRCCAmplitudes> lambda_seed;
        auto solve_res = solve_generated_rcc(
            calculator, shell_pairs, rank, warm_start, /*try_restart=*/true,
            method + "[TENSOR] :", lambda_seed);
        if (!solve_res)
            return std::unexpected("run_rccgen: " + solve_res.error());

        HartreeFock::Logger::blank();
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            tag,
            std::format(
                "Generated {} iterations ran {} steps, E_corr={:.10f}, dE={:+.3e}, rms(res)={:.3e}, rms(step)={:.3e}.",
                method,
                solve_res->iterations,
                solve_res->correlation_energy,
                solve_res->energy_change,
                solve_res->metrics.residual_rms,
                solve_res->metrics.update_rms));

        if (!solve_res->converged)
        {
            return std::unexpected(
                std::format(
                    "Generated {} kernels did not converge within {} iterations (last dE={:+.3e}, rms(res)={:.3e}).",
                    method,
                    solve_res->iterations,
                    solve_res->energy_change,
                    solve_res->metrics.residual_rms));
        }

        calculator._results.correlation_energy = solve_res->correlation_energy;

        // (T) on the converged spatial t1/t2 (correlation ccsd(t), docs/CCSD_T_SCOPE.md).
        if (calculator._scf._cc_triples)
        {
            if (rank != 2)
                return std::unexpected(std::format(
                    "RCCSD(T): (T) follows CCSD only (rank 2), got rank {}.", rank));
            const auto t_start = std::chrono::steady_clock::now();
            auto e_t = compute_rccsd_t_energy(calculator, solve_res->state);
            if (!e_t)
                return std::unexpected("RCCSD(T): " + e_t.error());
            const double t_sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "RCCSD(T) :",
                std::format("E_corr(CCSD) = {:.10f}  E(T) = {:.10f}  t={:.3f}s",
                            solve_res->correlation_energy, *e_t, t_sec));
            calculator._results.correlation_energy += *e_t;
        }

        std::optional<GeneratedLambdaSolveResult> lam_res;
        if (calculator._scf._cc_lambda || calculator._scf._cc_density)
        {
            auto lam = solve_lambda_after_t(calculator, solve_res->state,
                                            make_generated_lambda_kernels(rank), tag,
                                            lambda_seed ? &*lambda_seed : nullptr);
            if (!lam)
                return std::unexpected("run_rccgen: " + lam.error());
            if (calculator._scf._cc_density)
            {
                auto D = cc_one_particle_density(solve_res->state, lam->lambdas,
                                                 make_generated_density_kernels(rank));
                if (!D)
                    return std::unexpected("run_rccgen: " + D.error());
                const auto &part = solve_res->state.reference.orbital_partition;
                log_cc_one_particle_density(D->front(), part.n_occ, "", tag);
                const Eigen::MatrixXd C = calculator._info._scf.alpha.mo_coefficients.leftCols(
                    part.n_occ + part.n_virt);
                if (auto props = report_cc_density_properties(calculator, shell_pairs, *D, {C}, method, tag);
                    !props)
                    return std::unexpected("run_rccgen: " + props.error());
            }
            lam_res = std::move(*lam);
        }

        // Persist the converged amplitudes to a .ccamp sidecar so a later run can
        // warm-start from them (X3). Gated on the same _save_checkpoint flag as the
        // SCF checkpoint; a write failure is a warning, never a run failure — the
        // energy is already in hand.
        if (calculator._scf._save_checkpoint && !calculator._checkpoint_path.empty())
        {
            const std::string ccamp_path =
                std::filesystem::path(calculator._checkpoint_path).replace_extension(".ccamp").string();
            CCAmplitudeCheckpointMeta meta{
                .max_rank = rank,
                .method = std::format("cc{}", rank),
                .basis_name = calculator._basis._basis_name,
                .n_occ = static_cast<std::uint64_t>(solve_res->state.reference.orbital_partition.n_occ),
                .n_virt = static_cast<std::uint64_t>(solve_res->state.reference.orbital_partition.n_virt),
                .mo_coefficients = {calculator._info._scf.alpha.mo_coefficients.leftCols(
                    solve_res->state.reference.orbital_partition.n_occ +
                    solve_res->state.reference.orbital_partition.n_virt)},
            };
            auto saved = save_cc_amplitudes(ccamp_path, solve_res->state.amplitudes, meta,
                                            lam_res ? &lam_res->lambdas : nullptr);
            if (!saved)
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, tag,
                    std::format("Could not write CC amplitude checkpoint: {}", saved.error()));
            else
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, tag,
                    std::format("Wrote CC amplitude checkpoint '{}' (rank {}).", ccamp_path, rank));
        }

        return {};
    }
} // namespace HartreeFock::Correlation::CC
