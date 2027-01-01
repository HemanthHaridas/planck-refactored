#ifndef HF_POSTHF_INTEGRALS_H
#define HF_POSTHF_INTEGRALS_H

#include <Eigen/Core>
#include <expected>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::Correlation
{

    // ── AO ERI availability ────────────────────────────────────────────────────
    //
    // Ensure calc._eri is populated. If it is already non-empty (for example from
    // a conventional SCF run), this is a no-op. Otherwise the full AO ERI tensor
    // is computed via ObaraSaika and stored in eri_local; a reference to whichever
    // tensor is valid is returned.
    //
    // Parameters:
    //   calc        - Calculator (may already own _eri)
    //   shell_pairs - shell pairs for on-the-fly ERI computation
    //   eri_local   - caller-owned storage used when _eri is empty
    //   tag         - log prefix (e.g. "RMP2 :", "CASSCF :")
    //
    // The caller keeps ownership of eri_local, but the returned reference may
    // alias either calc._eri or eri_local depending on whether a cached tensor was
    // already available.
    const std::vector<double> &ensure_eri(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<double> &eri_local,
        const std::string &tag);

    // Free the cached AO ERI tensor (calc._eri). For a caller that has built
    // everything it needs from it, such as the CC integral blocks (1.38 GB on
    // the water dimer in cc-pVTZ, otherwise alive through the whole CC). A
    // later ensure_eri rebuilds it, so this costs time, never correctness.
    void release_eri(HartreeFock::Calculator &calc, const std::string &tag);

    // ── 4-index AO→MO transformation ──────────────────────────────────────────
    //
    // Performs successive quarter transforms:
    //   T1[i,ν,λ,σ]   = Σ_μ  C1(μ,i) * eri[μνλσ]
    //   T2[i,a,λ,σ]   = Σ_ν  C2(ν,a) * T1[i,ν,λ,σ]
    //   T3[i,a,j,σ]   = Σ_λ  C3(λ,j) * T2[i,a,λ,σ]
    //   out[i,a,j,b]  = Σ_σ  C4(σ,b) * T3[i,a,j,σ]
    //
    // Returns a flat vector of size n1*n2*n3*n4 indexed row-major:
    //   out[i*n2*n3*n4 + a*n3*n4 + j*n4 + b]
    //
    // Each coefficient matrix must have nb rows so the transform reads directly
    // from the AO basis without any hidden reshaping or padding.
    std::vector<double> transform_eri(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C1,  // nb × n1
        const Eigen::MatrixXd &C2,  // nb × n2
        const Eigen::MatrixXd &C3,  // nb × n3
        const Eigen::MatrixXd &C4); // nb × n4

    // ── (ac|bd) in two halves (vvvv of the CC blocks) ─────────────────────────
    //
    // For C1 == C2 and C3 == C4 the transform splits into two halves that use the
    // symmetry of both pairs, and the AO tensor is needed only by the first:
    //   half(λσ, ac) = Σ_μν C(μ,a) C(ν,c) eri[λσμν],  λ >= σ, a >= c (packed)
    //   out[a,c,b,d] = Σ_λσ C_ket(λ,b) C_ket(σ,d) half(λσ, ac)
    // So a caller can free the tensor in between and never holds it beside an
    // n^4 block. out has transform_eri's layout and equals
    // transform_eri(eri, nb, C, C, C_ket, C_ket) to rounding. eri must carry the
    // 8-fold permutational symmetry of real orbitals.
    using PairHalf = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    PairHalf transform_eri_pair_half(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C);
    std::vector<double> transform_eri_from_pair_half(
        const PairHalf &half,
        std::size_t n_bra, // columns of the C that built `half`
        const Eigen::MatrixXd &C_ket);

    // Same-bra 2-ket variant: shares Quarter 1 and Quarter 2 (C1, C2) across
    // two ket pairs (C3_a, C4_a) and (C3_b, C4_b).
    std::pair<std::vector<double>, std::vector<double>> transform_eri_shared_bra(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C1,
        const Eigen::MatrixXd &C2,
        const Eigen::MatrixXd &C3_a,
        const Eigen::MatrixXd &C4_a,
        const Eigen::MatrixXd &C3_b,
        const Eigen::MatrixXd &C4_b);
    //
    // Same output contract and layout as transform_eri:
    //   out[i,a,j,b] = (i a | j b) = Σ_Q B_{(ia),Q} B_{(jb),Q}
    // but assembled from the cached RI 3-center factors instead of a dense AO
    // ERI tensor, so it never materializes the nb^4 buffer. The Calculator must
    // carry a ready RI cache (ensure_ri_3c_ready + _ri_metric_factor); on error
    // (e.g. RI not enabled / cache missing) returns std::unexpected.
    //
    // Step 2 seam: this is the drop-in RI substitute for transform_eri that the
    // conventional post-HF paths will opt into from Step 3. It is currently only
    // reached by the RI-vs-dense equivalence unit test.
    std::expected<std::vector<double>, std::string> transform_eri_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C1,  // nb × n1
        const Eigen::MatrixXd &C2,  // nb × n2
        const Eigen::MatrixXd &C3,  // nb × n3
        const Eigen::MatrixXd &C4); // nb × n4

    // RI substitutes for the two CASSCF/FCI transform entry points. Same output
    // layout as their dense counterparts (transform_eri_internal / _active_cache),
    // assembled from the RI cache. Both are transform_eri_ri with the appropriate
    // legs, so the RI-vs-dense equivalence gate covers them too.
    std::expected<std::vector<double>, std::string> transform_eri_internal_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C_int); // nb × n_int

    std::expected<std::vector<double>, std::string> transform_eri_active_cache_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C,       // nb × nb (full MO)
        const Eigen::MatrixXd &C_act);  // nb × n_act

    // ── Mixed-basis active-cache transform (CASSCF) ────────────────────────────
    //
    // Dedicated entry point for the cache used by the orbital-gradient and
    // response code. The output layout is row-major `(p,u,v,w)`:
    //   out[((p * n_act + u) * n_act + v) * n_act + w]
    // where `p` spans the full MO basis and `u,v,w` span the active-space block.
    std::vector<double> transform_eri_active_cache(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C,      // nb × nb
        const Eigen::MatrixXd &C_act); // nb × n_act

    // ── Full internal-space transform (CASSCF) ────────────────────────────────
    //
    // Convenience wrapper: all four legs use C_int.
    // Returns a flat vector of size n_int^4 indexed row-major:
    //   out[p*ni3 + q*ni2 + r*ni + s]  =  (pq|rs)  in MO basis
    // where p,q,r,s ∈ 0..n_int-1.
    //
    // This is the layout consumed by the CASSCF active-space code, so callers can
    // use the result directly when building Q matrices or response intermediates.
    std::vector<double> transform_eri_internal(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C_int); // nb × n_int

} // namespace HartreeFock::Correlation

#endif // HF_POSTHF_INTEGRALS_H
