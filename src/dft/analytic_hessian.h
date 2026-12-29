#ifndef DFT_ANALYTIC_HESSIAN_H
#define DFT_ANALYTIC_HESSIAN_H

#include <expected>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "base/grid.h"
#include "base/wrapper.h"
#include "xc_grid.h"

namespace DFT
{
    struct RKSXCKernelData;
    class RKSXCKernel
    {
        std::shared_ptr<const RKSXCKernelData> data_;
        explicit RKSXCKernel(std::shared_ptr<const RKSXCKernelData> data) : data_(std::move(data)) {}
        friend std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
            const MolecularGrid &, std::shared_ptr<const ScreenedAOGrid>, const Eigen::Ref<const Eigen::MatrixXd> &,
            const XC::Functional &, const XC::Functional &);
    public:
        // Immutable, owning per-geometry snapshot. Copies share the cache.
        // No Libxc or ground-density evaluation occurs during apply().
        [[nodiscard]] std::expected<Eigen::MatrixXd,std::string>
        apply(const Eigen::Ref<const Eigen::MatrixXd> &trial_density) const;
        // The same for k trial densities in one threaded grid pass (apply is
        // k = 1), identical at any thread count.
        [[nodiscard]] std::expected<std::vector<Eigen::MatrixXd>,std::string>
        apply_batch(const std::vector<Eigen::MatrixXd> &trial_densities) const;
        [[nodiscard]] std::size_t storage_bytes() const;
    };

    // The kernel shares the screened AO blocks (no copy) and works on each
    // block's kept AOs (docs/DFT_DENSE_AO_RETIREMENT.md).
    [[nodiscard]] std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
        const MolecularGrid &grid, std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_density,
        const XC::Functional &exchange, const XC::Functional &correlation);
    // Dense arrays, every AO kept on every block (as_blocks): for tests.
    [[nodiscard]] std::expected<RKSXCKernel,std::string> prepare_rks_xc_kernel(
        const MolecularGrid &grid, const AOGridEvaluation &ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_density,
        const XC::Functional &exchange, const XC::Functional &correlation);

    // The polarized (UKS) counterpart: ground densities and Libxc second
    // derivatives evaluated once; apply() is one trial-density evaluation plus
    // GEMM contractions over point blocks. compute_analytic_xc_hessian_vector_
    // product_polarized below is prepare + one apply.
    struct UKSXCKernelData;
    class UKSXCKernel
    {
        std::shared_ptr<const UKSXCKernelData> data_;
        explicit UKSXCKernel(std::shared_ptr<const UKSXCKernelData> data) : data_(std::move(data)) {}
        friend std::expected<UKSXCKernel,std::string> prepare_uks_xc_kernel(
            const MolecularGrid &, std::shared_ptr<const ScreenedAOGrid>, const Eigen::Ref<const Eigen::MatrixXd> &,
            const Eigen::Ref<const Eigen::MatrixXd> &, const XC::Functional &, const XC::Functional &);
    public:
        // (delta_V_xc^a, delta_V_xc^b) for trial (dP^a, dP^b).
        [[nodiscard]] std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
        apply(const Eigen::Ref<const Eigen::MatrixXd> &trial_alpha,
              const Eigen::Ref<const Eigen::MatrixXd> &trial_beta) const;
        // The same for k trial pairs in one grid pass (apply is k = 1),
        // threaded over point blocks in fixed bins, so independent of the
        // thread count.
        [[nodiscard]] std::expected<std::vector<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>, std::string>
        apply_batch(const std::vector<Eigen::MatrixXd> &trial_alpha,
                    const std::vector<Eigen::MatrixXd> &trial_beta) const;
    };

    [[nodiscard]] std::expected<UKSXCKernel,std::string> prepare_uks_xc_kernel(
        const MolecularGrid &grid, std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta,
        const XC::Functional &exchange, const XC::Functional &correlation);
    [[nodiscard]] std::expected<UKSXCKernel,std::string> prepare_uks_xc_kernel(
        const MolecularGrid &grid, const AOGridEvaluation &ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta,
        const XC::Functional &exchange, const XC::Functional &correlation);

    // D2.0 (docs/SOSCF_DFT.md): promotes the analytic XC
    // Hessian-vector product derived and point-level-verified in
    // docs/DFT_ANALYTIC_FXC_HESSIAN.md (F3.1 LDA, F3.3.1-F3.3.3 GGA
    // T1+T2+T3) into a real, callable production function. RKS, LDA and
    // GGA, unpolarized only -- UKS/polarized is D3's job (F3.4's own
    // T1..T5 algebra).
    //
    // Given the ground-state density P and a trial response density dP
    // (both AO-basis, dP built the same C_virt*x*C_occ^T + h.c. way U1/U2
    // and F3's own probes did), returns delta_V_xc in the AO basis:
    //
    //   LDA:  delta_V_xc = sum_r w_r * v2rho2(r) * drho(r) * phi(r)phi(r)^T
    //   GGA:  delta_V_xc = T1*AA + (T2+T3 bundled into one projected
    //         gradient term), exactly F3.3.3's own verified decomposition,
    //         built on the grid the same way accumulate_local_potential
    //         (src/dft/ks_matrix.cpp) builds the ordinary first-derivative
    //         V_xc: a rank-1 update from the coefficient term plus a
    //         symmetric rank-2 update from the gradient-coupling term.
    //
    // Kept out of driver.cpp, in its own small translation unit depending
    // only on xc_grid.h (Eigen + the functional wrapper + AO/grid types),
    // not the whole KS-loop driver -- the same reasoning response_packing.h
    // (F3.5) used, so a later test does not have to link SCF/post-HF/
    // gradient machinery it does not need.
    [[nodiscard]] std::expected<Eigen::MatrixXd, std::string> compute_analytic_xc_hessian_vector_product(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

    // D2.2.0 (docs/SOSCF_DFT.md): the orbital-energy-difference
    // diagonal eps(n_occ+a) - eps(i), flattened into the SAME (a,i)
    // virtual-major order pack_hessian_vector_product_cphf_order (F3.5)
    // already uses -- idx(a,i) = a*n_occ + i. This is the RKS analogue of
    // the single line `A(ai,ai) += eps(a) - eps(i)` inside
    // HartreeFock::Correlation::OrbitalHessian
    // (src/post_hf/rhf_response.cpp) -- it has no XC-functional dependence
    // at all (it is pure orbital-energy bookkeeping), so it is correct for
    // RHF and RKS alike given the same C/eps. Pure plumbing: no grid, no
    // functional, kept here only because D2.2's h_op composes it alongside
    // this file's other piece.
    [[nodiscard]] Eigen::VectorXd orbital_energy_difference_diagonal(
        const Eigen::Ref<const Eigen::VectorXd> &eps,
        int n_occ);

    // D3.0 (docs/SOSCF_DFT.md): the polarized (UKS) analogue of
    // compute_analytic_xc_hessian_vector_product above, promoting
    // tests/dft_gga_polarized_hessian_selfcheck.cpp's own verified T1..T5
    // point-level algebra (F3.4.2-F3.4.4,
    // docs/DFT_ANALYTIC_FXC_HESSIAN.md) into a real production
    // function. LDA and GGA polarized both handled (LDA path added
    // alongside GGA -- see below), same is_lda_like()/is_gga_like()
    // dispatch compute_analytic_xc_hessian_vector_product already uses.
    //
    // Given ground-state (P^a, P^b) and trial (dP^a, dP^b), both AO-basis,
    // returns (delta_V_xc^a, delta_V_xc^b) in the AO basis:
    //
    //   LDA: delta_V_xc^a = sum_r w_r * [v2rho2_aa(r)*drho_a(r) +
    //                                    v2rho2_ab(r)*drho_b(r)] * phi(r)phi(r)^T
    //        delta_V_xc^b = sum_r w_r * [v2rho2_ab(r)*drho_a(r) +
    //                                    v2rho2_bb(r)*drho_b(r)] * phi(r)phi(r)^T
    //        -- the polarized analogue of F3.1's LDA formula: no gradient
    //        terms at all (V_xc^sigma = vrho_sigma alone for LDA), so the
    //        only cross-spin coupling is the single v2rho2_ab slot shared
    //        by both channels' formulas (symmetric there, unlike GGA's
    //        distinct T4/T4' cross terms).
    //
    //   GGA: delta_V_xc^a = T1*AA + (T2+T3 bundled: SELF gradient term, grad_rho_a)
    //                             + (T4+T5 bundled: CROSS gradient term, grad_rho_b)
    //        delta_V_xc^b = T1'*AA + (T2'+T3' bundled: SELF term, grad_rho_b)
    //                              + (T4'+T5' bundled: CROSS term, grad_rho_a)
    //
    // exactly the test file's own check_mixed/check_beta decomposition,
    // ported into whole-molecule AO-projection form the same way D2.0's
    // restricted GGA branch was ported from F3.3.3's probe. The "aa"-rooted
    // v2rhosigma/v2sigma2 slots become "bb" for the beta channel; the "ab"
    // cross slot is READ FROM THE SAME libxc output for both channels (one
    // shared cross-spin sigma channel, not a mirrored pair) -- exactly the
    // test file's own header-comment warning.
    [[nodiscard]] std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
    compute_analytic_xc_hessian_vector_product_polarized(
        const MolecularGrid &molecular_grid,
        const AOGridEvaluation &ao_grid,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &trial_beta_density,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional);

} // namespace DFT

namespace DFT
{
    // The XC terms of the analytic KS nuclear Hessian at fixed density
    // (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md steps 2.1, 2.3 and 3.1), on a grid
    // fixed in space: its points and weights do not move with the atoms, only
    // the basis functions do (no grid-weight derivatives, as PySCF). With ρ^x
    // and ρ^{xy} the densities' derivatives with P held and the basis moved,
    //   hessian(x, y)   = ∫ w [Σ_s v_s ρ_s^{xy} + Σ_st f_st ρ_s^x ρ_t^y]   (3N × 3N)
    //   fock[ns·x + s]  = ∫ w [v_s ∂_x(φ_μ φ_ν) + Σ_t f_st ρ_t^x φ_μ φ_ν]  (ns · 3N matrices)
    // (GGA: the same in the variables ρ_s and σ, plus the ∇ρ terms). One
    // density, the total, for RKS with unpolarized functionals (ns = 1); two,
    // α and β, for UKS with polarized ones (ns = 2). x = 3·atom + direction;
    // ao_atom[μ] is the atom of AO μ (the AO basis of `ao`, working or
    // Cartesian). LDA and GGA; GGA needs the AO third derivatives (ao_third),
    // LDA ignores them.
    struct KSXCNuclearTerms
    {
        Eigen::MatrixXd hessian;
        std::vector<Eigen::MatrixXd> fock;
    };
    [[nodiscard]] std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms(
        const MolecularGrid &grid, const AOGridEvaluation &ao, const AOGridHessian &ao_hessian,
        const AOGridThird *ao_third, const std::vector<int> &ao_atom, std::size_t natoms,
        const std::vector<Eigen::MatrixXd> &densities, const XC::Functional &exchange,
        const XC::Functional &correlation);

    // The same terms, one AO block of points at a time: each block's AO
    // Hessian and third derivatives are evaluated for its points and kept AOs
    // only, so memory is O(block × nbasis), not O(grid × nbasis). Blocks go
    // into fixed bins (fixed_bin_count) summed in bin order, identical at any
    // thread count. AOGrid is ScreenedAOGrid (production) or AOGridEvaluation.
    template <class AOGrid>
    [[nodiscard]] std::expected<KSXCNuclearTerms, std::string> ks_xc_nuclear_terms(
        const MolecularGrid &grid, const AOGrid &ao, const HartreeFock::Basis &basis,
        const std::vector<int> &ao_atom, std::size_t natoms, const std::vector<Eigen::MatrixXd> &densities,
        const XC::Functional &exchange, const XC::Functional &correlation);
} // namespace DFT

#endif // DFT_ANALYTIC_HESSIAN_H
