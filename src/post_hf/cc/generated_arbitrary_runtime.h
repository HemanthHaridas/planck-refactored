#ifndef HF_POSTHF_CC_GENERATED_ARBITRARY_RUNTIME_H
#define HF_POSTHF_CC_GENERATED_ARBITRARY_RUNTIME_H

#include <Eigen/Core>

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "post_hf/cc/solver_arbitrary.h"
#include "post_hf/cc/tensor_backend.h"

namespace HartreeFock::Correlation::CC
{
    // The generated-kernel runtime is shared by the two families and templated
    // on the reference type (RCCReference or UCCReference,
    // docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md B1): a kernel bundle and a state
    // of different families do not compile together. Explicitly instantiated
    // for both in generated_arbitrary_runtime.cpp.
    template <class Reference>
    struct ArbitraryOrderTensorCCState
    {
        Reference reference;
        TensorCCBlockCache mo_blocks;
        ArbitraryOrderDenominatorCache denominators;
        ArbitraryOrderRCCAmplitudes amplitudes;
        int max_excitation_rank = 0;
    };

    template <class Reference>
    struct GeneratedArbitraryOrderKernels
    {
        using EnergyKernel = std::function<double(
            const Reference &,
            const TensorCCBlockCache &,
            const ArbitraryOrderDenominatorCache &,
            const ArbitraryOrderRCCAmplitudes &)>;
        using ResidualKernel = std::function<TensorND(
            const Reference &,
            const TensorCCBlockCache &,
            const ArbitraryOrderDenominatorCache &,
            const ArbitraryOrderRCCAmplitudes &)>;

        // R3.1.3d / Gap B3: a residual kernel for a higher independent Sz sector
        // of a rank-2n amplitude (n >= 4). `residuals_by_rank` holds the reference
        // sector per rank; `sector_residuals` holds the extra sectors, each tagged
        // (excitation_rank, tag) so B4 updates the matching amplitude block
        // (`ArbitraryOrderRCCAmplitudes::sector_tensor`). Empty for <= CCSDT.
        struct SectorResidual
        {
            int excitation_rank = 0;
            std::string tag;
            ResidualKernel kernel;
        };

        int max_excitation_rank = 0;
        EnergyKernel energy;

        // rank r at [r-1] -- the per-rank REFERENCE residual (RCC / CCSDTQ).
        //
        // U4.0: may be EMPTY, which declares an ALL-SECTORS bundle: every residual
        // this method carries is block-tagged and lives in `sector_residuals`. That
        // is the UCC case, where there is no privileged reference sector to occupy
        // this slot -- `ucc_adapt_equations` tags every target (`doubles_aaaa`,
        // never a bare `doubles`), so the emitter pushes nothing here.
        //
        // Promoting one block per rank into this vector was considered and does
        // NOT work: the slot is sized by `rank_dims`, which yields one shape per
        // rank, while UCC blocks of a single rank have DIFFERENT shapes under UHF
        // (`aaaa` is (noa,noa,nva,nva), `abab` is (noa,nob,nva,nvb)). Promoting
        // one would silently mis-size the others.
        //
        // A partially-filled vector is rejected: either every rank has a reference
        // residual or none does. Half-filled means a bundle lost a kernel, which
        // would otherwise evaluate as a silent zero contribution.
        std::vector<ResidualKernel> residuals_by_rank;

        // True when this bundle carries no per-rank reference residuals and drives
        // every excitation through `sector_residuals` instead.
        [[nodiscard]] bool is_all_sectors() const noexcept
        {
            return residuals_by_rank.empty();
        }

        // The independent Sz sectors this method carries, (excitation_rank, tag).
        // Feeds make_zero_rcc_amplitudes so the state allocates the sector blocks
        // (Gap B1) that `sector_residuals` evaluate and B4 updates.
        std::vector<std::pair<int, std::string>> sector_tags;
        std::vector<SectorResidual> sector_residuals;

        // U3a (docs/CCSD_T_SIZE_SCOPE.md): every residual from one set of
        // intermediates, built once, in the order residuals_by_rank then
        // sector_residuals. Optional: the evaluation uses it when set, and the
        // per-kernel entries above otherwise. Generated bundles set it; each
        // per-kernel entry then builds the intermediates on its own.
        using AllResidualsKernel = std::function<std::vector<TensorND>(
            const Reference &,
            const TensorCCBlockCache &,
            const ArbitraryOrderDenominatorCache &,
            const ArbitraryOrderRCCAmplitudes &)>;
        AllResidualsKernel all_residuals;
    };

    // Λ (left-hand) residual kernels (docs/CC_LAMBDA_SCOPE.md, 3b): read the
    // converged t and the multipliers λ, return every Λ residual in λ's layout
    // (occ..., vir...): the per-rank reference residuals by rank (rank r at
    // [r-1]; none for UCC), then one per `sector_tags` entry, in that order.
    // λ uses the amplitude container with t's ranks and sectors.
    template <class Reference>
    struct GeneratedLambdaKernels
    {
        using ResidualsKernel = std::function<std::vector<TensorND>(
            const Reference &,
            const TensorCCBlockCache &,
            const ArbitraryOrderDenominatorCache &,
            const ArbitraryOrderRCCAmplitudes &amplitudes,
            const ArbitraryOrderRCCAmplitudes &lambdas)>;

        int max_excitation_rank = 0;
        std::vector<std::pair<int, std::string>> sector_tags;
        ResidualsKernel residuals;

        // One per output, same order: the Λ residual's diagonal is
        // -c·D (D the T denominator), so the Jacobi step divides by c·D.
        // Derived at generation time (ccgen lagrangian.lambda_diagonal_scale).
        std::vector<double> diagonal_scale;
    };

    // Unrelaxed one-particle density blocks (docs/CC_LAMBDA_SCOPE.md, 3d):
    // ∂L/∂f per space block, `blocks` naming each output in order ("f_oo",
    // ..., or UCC "f_aa_oo", ..., "f_bb_vv"), each an array in its block's
    // slot order.
    template <class Reference>
    struct GeneratedDensityKernels
    {
        int max_excitation_rank = 0;
        std::vector<std::string> blocks;
        typename GeneratedLambdaKernels<Reference>::ResidualsKernel compute;
    };

    struct GeneratedLambdaSolveResult
    {
        ArbitraryOrderRCCAmplitudes lambdas; // t's ranks and sectors
        unsigned int iterations = 0;
        bool converged = false;
        ArbitraryOrderIterationMetrics metrics;
    };

    template <class Reference>
    struct GeneratedArbitraryOrderSolveResult
    {
        ArbitraryOrderTensorCCState<Reference> state;
        double correlation_energy = 0.0;
        double energy_change = 0.0;
        unsigned int iterations = 0;
        bool converged = false;
        ArbitraryOrderIterationMetrics metrics;
    };

    [[nodiscard]] TensorND to_tensor_nd(const Tensor2D &tensor);
    [[nodiscard]] TensorND to_tensor_nd(const Tensor4D &tensor);
    [[nodiscard]] TensorND to_tensor_nd(const Tensor6D &tensor);
    [[nodiscard]] TensorND to_tensor_nd(const TensorND &tensor);

    // Rebind a chemists' (pq|rs) block cache to the physicist <pq|rs> convention that
    // ccgen-generated kernels index. EVERY consumer of a generated kernel needs this: the
    // arbitrary-order path has always called it, and the plain rank-3 path did not, which
    // is why `compute_ccsdt_triples_residual` read the wrong integrals the first time it
    // was ever executed. Exposed rather than duplicated so there is one definition of the
    // convention -- the oovv<->ovov sources cross, so a re-derivation is easy to get wrong.
    //
    // Returns a NEW cache; the caller's chemists' cache is left untouched, because the
    // hand-written RCCSDT[TENSOR] path reads it and expects chemists' order.
    [[nodiscard]] TensorCCBlockCache rebind_physicist(TensorCCBlockCache chem);

    // `blocks`: integral blocks already built for this reference, in physicist
    // order (another rank's state.mo_blocks). Without them the blocks are built
    // here, which frees the AO ERI tensor.
    std::expected<ArbitraryOrderTensorCCState<RCCReference>, std::string>
    prepare_generated_arbitrary_order_state(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        int max_excitation_rank,
        const std::string &tag = "CC[GENERATED] :",
        std::optional<TensorCCBlockCache> blocks = std::nullopt);

    // U5.1b: prepare an ALL-SECTORS (UCC) state from an unrestricted reference.
    //
    // A SIBLING of prepare_generated_arbitrary_order_state, not a flag on it:
    // every one of its four steps differs (UHF reference, spin-blocked ERIs,
    // per-block denominators, sector-only amplitudes), so sharing one function
    // would mean a branch at every line.
    //
    // NO BLOCK VOCABULARY IS PASSED, matching how RCC does it:
    // build_tensor_cc_block_cache takes no block list either -- its set IS the
    // struct's seven named members, built unconditionally, and it over-builds
    // (measured: ccsd and ccsdt read 6 of the 7, `ovvo` never touched). Nothing
    // is negotiated with the emitter, so nothing can drift. The UCC ERI set comes
    // from ucc_canonical_blocks() (24 arrays, U5.1a) and the amplitude/denominator
    // tags from ucc_amplitude_blocks(rank) -- both derived, both gated against
    // ccgen.
    //
    // U5.2c: the ERI cache is REBOUND to the physicist <pq|rs| the generated
    // kernels index, so the state is consumable by a solve. (It was deliberately
    // left in chemists order between U5.1b and U5.2b, because the RCC
    // `rebind_physicist` cannot be reused here -- it builds a fresh cache from the
    // seven named members and never copies `spin_blocks`, so it would silently
    // discard all 24 UCC blocks.)
    //
    // The returned state has `by_rank` EMPTY on amplitudes and denominators (a
    // UCC method has no privileged reference sector) and NO amplitude sectors:
    // like the RCC path, prepare runs before the kernel bundle is known, so
    // `ensure_amplitude_sectors` fills those afterwards. It can, because the
    // denominators ARE already populated here and it sizes each amplitude block
    // from its own denominator (U2.2) -- that ordering is forced, not incidental.
    std::expected<ArbitraryOrderTensorCCState<UCCReference>, std::string>
    prepare_generated_ucc_state(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const UHFReference &uhf,
        int max_excitation_rank,
        const std::string &tag = "UCC[GENERATED] :");

    // Warm-start seed (W6.0): overwrite the lowest `seed.by_rank.size()` ranks of
    // the state's zero amplitudes with converged lower-rank amplitudes. Ranks not
    // covered by the seed stay zero. Each seeded rank's dims must match the state's
    // slot for that rank (occ/virt shape); a mismatch is an error, not silent.
    template <class Reference>
    std::expected<void, std::string>
    seed_arbitrary_order_amplitudes(
        ArbitraryOrderTensorCCState<Reference> &state,
        const ArbitraryOrderRCCAmplitudes &seed);

    // The same seed on a bare amplitude container (t or λ).
    std::expected<void, std::string>
    seed_amplitudes(
        ArbitraryOrderRCCAmplitudes &target,
        const ArbitraryOrderRCCAmplitudes &seed);

    // Gap B4: allocate the higher Sz sector amplitude blocks the kernel bundle
    // declares (`kernels.sector_tags`) onto an already-prepared state. `prepare`
    // runs before the bundle is known, so the state starts with no sectors; this
    // reconciles them (zero-init) so evaluate/update can drive each sector. A
    // no-op when the bundle has no sectors (<= CCSDT).
    template <class Reference>
    void ensure_amplitude_sectors(
        ArbitraryOrderTensorCCState<Reference> &state,
        const GeneratedArbitraryOrderKernels<Reference> &kernels);

    template <class Reference>
    std::expected<ArbitraryOrderResiduals, std::string>
    evaluate_generated_arbitrary_order_residuals(
        const ArbitraryOrderTensorCCState<Reference> &state,
        const GeneratedArbitraryOrderKernels<Reference> &kernels);

    // Λ with T frozen (docs/CC_LAMBDA_SCOPE.md, 3c): the Λ equations are
    // linear in λ, solved by the T solver's Jacobi/DIIS update against
    // denominators scaled by `diagonal_scale`. λ starts at zero, so the first
    // step is the perturbative λ, unless `initial_lambdas` (a λ from the
    // .ccamp file) seeds it; blocks it lacks or misshapes stay zero. Converged when the residual rms is below
    // `tol_residual`. `state` holds the converged t.
    template <class Reference>
    std::expected<GeneratedLambdaSolveResult, std::string>
    run_generated_lambda_iterations(
        const ArbitraryOrderTensorCCState<Reference> &state,
        const GeneratedLambdaKernels<Reference> &kernels,
        unsigned int max_iterations,
        double tol_residual,
        double damping,
        bool use_diis,
        int diis_dim,
        const std::string &log_tag,
        const ArbitraryOrderRCCAmplitudes *initial_lambdas = nullptr);

    // The `cc_lambda` step after a converged generated T solve, with the T
    // solver's settings, and the rms of each λ block logged. Fails if Λ does
    // not converge. The caller passes the kernels
    // (make_generated_lambda_kernels), as it does the T kernels, so this TU
    // needs no registry.
    template <class Reference>
    std::expected<GeneratedLambdaSolveResult, std::string>
    solve_lambda_after_t(
        HartreeFock::Calculator &calculator,
        const ArbitraryOrderTensorCCState<Reference> &state,
        const std::expected<GeneratedLambdaKernels<Reference>, std::string> &kernels,
        const std::string &tag,
        const ArbitraryOrderRCCAmplitudes *initial_lambdas = nullptr);

    // The unrelaxed MO 1-RDM at converged t and λ, in PySCF's convention
    // (E = Σ h D + ...), symmetrized, over the CC orbitals (occupied then
    // virtual). RCC: one spin-summed D = ∂L/∂f + 2 on the occupied diagonal.
    // UCC: {D_α, D_β}, each ∂L/∂f_ss + 1 on its occupied diagonal, in its own
    // spin's MO basis.
    template <class Reference>
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    cc_one_particle_density(const ArbitraryOrderTensorCCState<Reference> &state,
                            const ArbitraryOrderRCCAmplitudes &lambdas,
                            const std::expected<GeneratedDensityKernels<Reference>, std::string> &kernels);

    // Logs the rms of each block of D, its trace and its natural occupations;
    // `suffix` ("", "_a", "_b") labels the spin.
    void log_cc_one_particle_density(const Eigen::MatrixXd &D, int n_occ, const std::string &suffix,
                                     const std::string &tag);

    template <class Reference>
    std::expected<GeneratedArbitraryOrderSolveResult<Reference>, std::string>
    run_generated_arbitrary_order_iterations(
        ArbitraryOrderTensorCCState<Reference> state,
        const GeneratedArbitraryOrderKernels<Reference> &kernels,
        unsigned int max_iterations,
        double tol_energy,
        double tol_residual,
        double damping,
        bool use_diis,
        int diis_dim,
        const std::string &log_tag = "CC[GENERATED] :");
} // namespace HartreeFock::Correlation::CC

#endif // HF_POSTHF_CC_GENERATED_ARBITRARY_RUNTIME_H
