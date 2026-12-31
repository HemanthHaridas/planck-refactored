#ifndef HF_POST_HF_RI_ERI_H
#define HF_POST_HF_RI_ERI_H

// 2-center and 3-center ERI routines for the RI / density-fitting subsystem.
//
// Conventions:
//   * Auxiliary shells are loaded as Cartesian (matches AuxBasis::cartesian).
//   * The Coulomb metric V_{PQ} = (P|Q) is symmetric positive-semidefinite by
//     construction; small linearly-dependent tails are dropped at the Cholesky
//     step (Step 3), not here.
//   * Normalization follows the same contract as the orbital basis:
//     contracted norm pre-folded into Shell._coefficients, primitive norms
//     held separately on Shell._normalizations. See the Norm Factors gotcha.

#include <Eigen/Core>
#include <array>
#include <expected>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "base/types.h"
#include "basis/rifit.h"
#include "integrals/fock_accumulate.h"

namespace HartreeFock::Correlation::RI
{
    struct MetricFactorization
    {
        enum class Method
        {
            Cholesky,
            Eigen
        };

        Method method = Method::Cholesky;
        // Cholesky: lower-triangular L with V = L L^T.
        // Eigen fallback: X = diag(w_kept^-1/2) U_kept^T, so X V X^T = I.
        Eigen::MatrixXd transform;
        Eigen::VectorXd eigenvalues_kept;
        Eigen::VectorXi kept_indices;
    };

    // V_{PQ} = (P|Q) Coulomb metric matrix on the auxiliary basis.
    // Returns an (nfunctions × nfunctions) symmetric positive-semidefinite
    // matrix indexed by aux function (not shell). The Cartesian function
    // ordering within a shell matches the orbital basis convention.
    // `kernel`/`omega` select an attenuated metric (erf or erfc of ω r12),
    // as PySCF's range_coulomb does for range-separated exchange.
    std::expected<Eigen::MatrixXd, std::string> compute_2c_eri(
        const AuxBasis &aux,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0);

    // Factor the 2-center metric in the same spirit as PySCF's df.incore:
    // attempt a Cholesky factorization first, then fall back to an eigenvalue
    // decomposition that drops linearly dependent modes below `lindep`.
    std::expected<MetricFactorization, std::string> factorize_2c_metric(
        const Eigen::MatrixXd &metric,
        double lindep);

    // Load, build, and factor the RI metric on Calculator when MP2 RI is
    // enabled. This only prepares the cache; later MP2 code will consume it.
    std::expected<void, std::string> ensure_ri_metric_ready(
        HartreeFock::Calculator &calculator);

    // Packed 3-center AO integrals in chemists' notation: rows index the
    // unique AO pair (μ ≥ ν) via μ(μ+1)/2 + ν, columns index auxiliary
    // functions P. In spherical mode the packed pair space follows the
    // spherical AO ordering after a Cartesian→spherical transform on both AO
    // legs; the auxiliary basis remains Cartesian.
    std::expected<Eigen::MatrixXd, std::string> compute_3c_eri(
        const HartreeFock::Calculator &calculator,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0);

    // Analytic nuclear derivative of one contracted 3-center Cartesian element
    // (μ ν | Q) w.r.t. the three centers it sits on. Layout: [center][axis],
    // center 0 = μ (orbital A), 1 = ν (orbital B), 2 = aux (Q); axis 0/1/2 = x/y/z,
    // so index = center*3 + axis. Contracted over the μν primitive pairs and the
    // aux shell primitives at the given Cartesian momenta. `kernel`/`omega`
    // select an attenuated integral, as in compute_3c_eri.
    //
    // Uses the Gaussian translational identity, same as the 4-center
    // ObaraSaika::_compute_eri_deriv_elem:
    //   d/dX_q = 2 ζ_X · I(l_X + ê_q)  −  l_Xq · I(l_X − ê_q).
    //
    // RG1a.1: only the μ-center (A) block is populated; ν and aux blocks are
    // filled by RG1a.2. The unpopulated blocks are left zero.
    std::array<double, 9> compute_3c_deriv_elem(
        const HartreeFock::ShellPair &spAB,
        int lAx, int lAy, int lAz,
        int lBx, int lBy, int lBz,
        const HartreeFock::Shell &shellC,
        int lCx, int lCy, int lCz,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0);

    // Packed nuclear derivative of the full 3-center tensor: assembles
    // compute_3c_deriv_elem over the same loop as compute_3c_eri and scatters
    // each element's 9 components to the (≤3) atoms its μ/ν/aux legs sit on.
    // Returns natoms*3 matrices, index = atom*3 + axis, each [npair × naux]
    // (packed AO pair × aux function) — d/dR_{atom,axis} of the packed tensor,
    // directly comparable to a finite difference of compute_3c_eri. Cartesian
    // AO basis only for now (spherical lift, if ever needed, follows
    // compute_3c_eri's transform at the skin — out of scope until a consumer
    // needs it).
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv(const HartreeFock::Calculator &calculator);

    // Analytic nuclear derivative of one contracted 2-center metric element
    // (P|Q) w.r.t. its two aux centers. Layout: [center][axis], center 0 = P,
    // 1 = Q; index = center*3 + axis. Same 2ζ·raise − l·lower identity as the
    // 3-center helper. Both legs are aux functions, so BOTH Cartesian norms are
    // fixed at their original momenta (the RG1a.3 normC lesson, doubled).
    std::array<double, 6> compute_2c_deriv_elem(
        const HartreeFock::Shell &shellP, int lPx, int lPy, int lPz,
        const HartreeFock::Shell &shellQ, int lQx, int lQy, int lQz,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0);

    // Packed nuclear derivative of the full 2-center metric V_{PQ}. Assembles
    // compute_2c_deriv_elem over the compute_2c_eri shell-pair loop and scatters
    // each element's 6 components to the (≤2) atoms its P/Q legs sit on. Returns
    // natoms*3 matrices, index = atom*3 + axis, each [naux × naux] — d/dR of V.
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_2c_eri_deriv(const HartreeFock::Calculator &calculator);

    // Second nuclear derivatives of the packed 3-center tensor and of the
    // metric (docs/RI_JK_HESSIAN.md, second-derivative loops), whole-tensor oracles for
    // the FD gate: (3N)² matrices, index (3·atom_x + axis_x)·3N + 3·atom_y +
    // axis_y, each shaped as compute_3c_eri_deriv's / compute_2c_eri_deriv's.
    // Cartesian AO and aux legs, Coulomb kernel only; a shell block beyond the
    // second-derivative kernel's L limit is an error.
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv2(const HartreeFock::Calculator &calculator);
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_2c_eri_deriv2(const HartreeFock::Calculator &calculator);

    // compute_3c_eri_deriv rebuilt from the ip1 block pass (docs/RI_JK_HESSIAN.md, the ip1 block):
    // orbital legs from ip1(μ,ν) and ip1(ν,μ), the aux leg by translational
    // invariance. The oracle that gates the pass; Cartesian, Coulomb.
    std::expected<std::vector<Eigen::MatrixXd>, std::string>
    compute_3c_eri_deriv_from_ip1(const HartreeFock::Calculator &calculator);

    // Fitted 3-index 2-particle density for the RI-MP2 gradient:
    //   Γ3_{(ia),Q} = Σ_{jb} D_{(ia),(jb)} · B_{(jb),Q}
    // where D is the MP2 amplitude 2-particle density in the occupied-virtual ×
    // occupied-virtual space (rows/cols indexed i*nvirt+a) and b_ov is the
    // fitted ov factors (rows i*nvirt+a, cols Q) from build_ri_mo_block. This is
    // the 3-index analog of the dense nao⁴ pair_dm2; it stays in the npair×naux
    // RI working set. Pure D·B_ov — the gradient contraction (RG2.2) consumes it.
    Eigen::MatrixXd build_ri_gamma3_ov(
        const Eigen::MatrixXd &D_ovov,
        const Eigen::MatrixXd &b_ov);

    // RI two-electron gradient term (Step RG2.2). Contracts the fitted 3-index
    // 2-particle density against the RG1 derivative tensors, producing the same
    // per-atom two_e_terms the dense 4-center path builds — without ever forming
    // nao⁴. The fitted ERI is (μν|λσ) = J V^{-1} Jᵀ, so BOTH gradient terms
    // couple through V^{-1} (not V^{-1/2}). Inputs, packed (μ≥ν) pair × aux:
    //   gamma3_{(μν),P} = Σ_{λσ} Γ_{(μν),(λσ)} · X_{(λσ),P}   (X = J V^{-1})
    //   x_proj_{(μν),P} = X_{(μν),P}                          (raw fitted factors)
    // The builder applies the bra pair weight (μ==ν?1:2) — the same off-diagonal
    // doubling build_ri_j uses.
    //
    //   E2(atom,q) = Σ_{(μν),P} w·gamma3·dJ_{(μν),P}  −  ½ Σ_{PQ} γ_{PQ}·dV_{PQ}
    // with γ_{PQ} = Σ_{(μν)} w·x_proj_{(μν),P}·gamma3_{(μν),Q} — the metric-
    // derivative correction that has no dense analog (it exists only because RI
    // factors through V). The derivative integrals dJ and dV are streamed:
    // each element is contracted as it is computed, so the 3·natoms × npair ×
    // naux tensor compute_3c_eri_deriv returns is never stored. Cartesian
    // orbital and aux bases only. Returns natoms×3.
    // bra_prefolded: false (default) — gamma3's bra is a single μ≥ν ordering and
    // off-diagonal pairs are doubled internally (bra-symmetric density, RG2.2
    // synthetic gate). true — gamma3 already sums both (μν)+(νμ) orderings
    // (general non-bra-symmetric dm2buf, RG3.4), so no internal doubling.
    // `kernel`/`omega`: an attenuated fit (x_proj from that kernel's J_ω and
    // V_ω) takes the attenuated dJ and dV.
    std::expected<Eigen::MatrixXd, std::string> build_ri_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &gamma3,
        const Eigen::MatrixXd &x_proj,
        bool bra_prefolded = false,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0);

    // One fitted exact-exchange term: coefficient · K[kernel, ω].
    struct RIExchangeTerm
    {
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb;
        double coefficient = 0.0;
        double omega = 0.0;
    };

    // Planck's exact exchange c_fr K[1/r] + c_sr K[erfc, ω] as the fitted
    // terms PySCF uses under density fitting (dft/rks.py get_veff,
    // DF.range_coulomb), docs/RI_JK_ROUTINE.md step 17:
    //   global hybrid (c_sr = 0)        c_fr K[1/r]
    //   erfc only (c_fr = 0, HSE)       c_sr K[erfc]
    //   erf only (c_fr + c_sr = 0, LC)  c_fr K[erf]
    //   both (CAM, ωB97X)               (c_fr + c_sr) K[1/r] − c_sr K[erf]
    // Each fit differs, so this split decides the RI energy; the Fock build,
    // the gradient and the orbital Hessian all take it from here.
    std::vector<RIExchangeTerm> ri_exchange_terms(double c_fr, double c_sr, double omega);

    // Two-electron term of an RI-JK SCF gradient (docs/RI_JK_ROUTINE.md
    // steps 9, 17): ¼ Σ Γ_μνλσ d(μν|λσ)_fit/dR with the SCF Γ every reference
    // shares, Γ = 2 Pt⊗Pt − 2 Σ_t c_t (Pa·Pa + Pb·Pb)[kernel_t] (Pt = Pa + Pb;
    // RHF passes Pa = Pb = P/2; HF is one Coulomb term with c = 1). Each
    // exchange term is differentiated in its own fit. The same quantity
    // two_electron_gradient computes with exact integrals. Working-basis
    // densities (spherical when the run is; the derivative contraction lifts
    // to Cartesian); needs the RI caches primed at the current geometry,
    // attenuated ones included (the SCF's Fock build primes them).
    std::expected<Eigen::MatrixXd, std::string> build_ri_scf_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &Pa,
        const Eigen::MatrixXd &Pb,
        const std::vector<RIExchangeTerm> &exchange = {{HartreeFock::ERIKernel::Coulomb, 1.0, 0.0}});

    // One exchange term of a bilinear two-particle density: factor · D(μλ) P(νσ).
    struct RIBilinearExchange
    {
        Eigen::MatrixXd d, p;
        double factor = 0.0;
    };

    // Σ over ordered quartets of [D(μν) P(λσ) + Σ_x f_x D_x(μλ) P_x(νσ)]
    // d(μν|λσ)_fit/dR on the Coulomb fit: a term linear in each of two different
    // densities (the double-hybrid Eq. 46), in one derivative pass. All densities
    // symmetric and in the working basis. Natoms × 3.
    std::expected<Eigen::MatrixXd, std::string> build_ri_bilinear_two_electron_gradient(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &coulomb_d,
        const Eigen::MatrixXd &coulomb_p,
        const std::vector<RIBilinearExchange> &exchange);

    // Explicit two-electron term of the RHF RI-JK Hessian
    // (docs/RI_JK_HESSIAN.md, explicit RI Hessian): ∂²/∂x∂y of
    // ½ Σ P P (μν|λσ)_fit − ¼ Σ P P (μλ|νσ)_fit at fixed P, 3N × 3N, the
    // fitted twin of ObaraSaika::_compute_eri_hessian(P, 1.0). Frozen-fit term
    // (the gradient's own contraction against second-derivative integrals)
    // plus the fit response Σ_t w_t r_tᵀ V⁻¹ r_t. P is the total density in
    // the working basis; Coulomb fit only; needs the RI caches primed at the
    // current geometry.
    std::expected<Eigen::MatrixXd, std::string> build_ri_scf_two_electron_hessian(
        const HartreeFock::Calculator &calculator, const Eigen::MatrixXd &P);

    // Fitted derivative Fock (docs/RI_JK_HESSIAN.md), the twin of
    // the multi-density ObaraSaika::_compute_derivative_fock(.., 1.0, ..):
    // G^x[D_m] = J^x − ½ K^x of the RI-JK Fock build at fixed D_m with the
    // basis and the fit moved. Densities and output are Cartesian AO (the
    // caller lifts in and takes the output to the working basis, as on the
    // exact path); output x·nd + m. Densities must be symmetric; Coulomb fit
    // only; needs the RI metric primed at the current geometry.
    std::expected<std::vector<Eigen::MatrixXd>, std::string> build_ri_derivative_fock(
        const HartreeFock::Calculator &calculator, const std::vector<const Eigen::MatrixXd *> &densities);

    // The general form the one above wraps: one output per FockChannel,
    // cj J^x[Pj] + ck K^x[Pk], as the exact channel _compute_derivative_fock.
    // Pj symmetric; Pk symmetric or antisymmetric (raw K^x of an
    // antisymmetric density for dynamic Raman); anything else is refused.
    std::expected<std::vector<Eigen::MatrixXd>, std::string> build_ri_derivative_fock(
        const HartreeFock::Calculator &calculator, const std::vector<HartreeFock::Integrals::FockChannel> &channels);

    // One block of an MP2 AO pair density, kept in factored form:
    //   B[p,q,r,s] = Σ L_o(p,i) L_v(q,a) t[(ia),(jb)] R_v(r,b) R_o(s,j)
    // (t rows i*n_a+a, columns j*n_b+b). The pair density is
    //   dm2[p,q,r,s] = Σ_blocks weight · (B[p,q,r,s] + B[q,p,r,s]),
    // the p<->q image always included. It is only ever contracted over its
    // ket (r,s) with a symmetric factor, so an r<->s image is a factor 2 in
    // weight, and a block read bra<->ket is the block with L and R swapped and
    // t transposed. RMP2: one block, t = 4T - 2T^T, weight 1. UMP2: αα, ββ
    // (½(T - T^T)) and αβ, weight 2 (mp2_gradient.cpp).
    struct PairDensityBlock
    {
        Eigen::MatrixXd bra_occ, bra_virt; // L_o (nao × n_i), L_v (nao × n_a)
        Eigen::MatrixXd ket_occ, ket_virt; // R_o (nao × n_j), R_v (nao × n_b)
        Eigen::MatrixXd t;                 // (n_i·n_a) × (n_j·n_b)
        double weight = 1.0;
        // In place of a resident t: fill(i_begin, i_count, out) writes the
        // rows of t for i_count occupied i from i_begin, row-major
        // [local i, a, j, b]. The contractions read t one occupied tile at a
        // time, so no (n_i n_a) × (n_j n_b) copy exists (the DH amplitude
        // channels). Valid only for the synchronous call that reads it.
        std::function<void(int i_begin, int i_count, double *out)> fill;
        // The block's density is not symmetric under bra <-> ket (different
        // bra and ket orbitals, or amplitudes without the (ia) <-> (jb)
        // symmetry): contract half of it and half of its bra <-> ket image,
        // which is what a contraction with the bra <-> ket symmetric
        // (mu nu|lambda sigma) sees. The RI gradient differentiates the bra
        // leg only and doubles it, which needs that symmetry.
        bool symmetrize = false;
    };

    // Packed 3-index density and raw X factors for the RI 2e-gradient term,
    // from the factored pair density (never the nao⁴ AO buffer):
    //   gamma3[(μν),Q] = Σ_{rs} (dm2[μ,ν,r,s] + dm2[ν,μ,r,s]) X[Q](r,s)  (μ≥ν packed)
    //   x_proj[(μν),Q] = X[(μν),Q]                                       (J V^{-1})
    // both feeding build_ri_two_electron_gradient with bra_prefolded = true.
    // Working memory is ov·naux and npair·naux.
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> build_ri_gamma3_from_pair_blocks(
        const HartreeFock::Calculator &calculator,
        const std::vector<PairDensityBlock> &blocks);

    // RI Lagrangian for the MP2 gradients, from the same factored density:
    //   imat(q,v) = Σ_{p,r,s} (pq|rs)_fit · dm2[p,v,r,s] = Σ_Q (B[Q]^T W[Q])(q,v),
    //   W[Q](p,v) = Σ_{rs} B[Q](r,s) dm2[p,v,r,s],
    // with B the fitted factors (pq|rs)_fit = Σ_Q B[Q](p,q) B[Q](r,s). Before
    // the caller's sign flip. Requires a ready RI cache.
    Eigen::MatrixXd build_ri_imat_from_pair_blocks(
        const HartreeFock::Calculator &calculator,
        const std::vector<PairDensityBlock> &blocks);

    std::expected<void, std::string> ensure_ri_3c_ready(
        HartreeFock::Calculator &calculator);

    // Fitted AO-pair factors B_{(μν),Q} = _ri_j3c with V^{-1/2} applied
    // (Cholesky solve or the eigen-pruned transform). Rows index the packed AO
    // pair (μ≥ν), columns the fitting-metric space. Built once per geometry by
    // ensure_ri_3c_ready and cached on the Calculator (_ri_pair_factors); this
    // returns that cache, so it needs ensure_ri_3c_ready first.
    const Eigen::MatrixXd &build_ri_pair_factors(const HartreeFock::Calculator &calculator);

    // Fitted pair factors for `kernel` at `omega`: the Coulomb cache above, or
    // J_ω V_ω^{-1/2} with both the 3-center integrals and the metric
    // attenuated (erf: LongRange, erfc: ShortRange), as PySCF's
    // range_coulomb fits range-separated exchange. Built once per geometry
    // and cached on the Calculator; the pointer stays valid until the RI
    // caches are invalidated.
    std::expected<const Eigen::MatrixXd *, std::string> ensure_ri_pair_factors(
        HartreeFock::Calculator &calculator,
        HartreeFock::ERIKernel kernel,
        double omega);

    // The cached fit for `kernel` at `omega` (factors and the metric they
    // were fitted in), without building: null members when
    // ensure_ri_pair_factors has not run at this geometry.
    struct RIFit
    {
        const Eigen::MatrixXd *factors = nullptr;
        const MetricFactorization *metric = nullptr;
    };
    RIFit find_ri_fit(const HartreeFock::Calculator &calculator, HartreeFock::ERIKernel kernel, double omega);

    // Contract the packed-pair fitted factors into an MO block B_{(pq),Q},
    // rows indexed p*ncol_q + q over the columns of C_row / C_col. The AO-pair
    // packing (μ≥ν with the off-diagonal doubling) is unfolded here. Reused by
    // MP2 (o/v block) and, from Step 3 on, by the conventional post-HF paths.
    Eigen::MatrixXd build_ri_mo_block(
        const Eigen::MatrixXd &pair_factors,
        const Eigen::MatrixXd &C_row,
        const Eigen::MatrixXd &C_col);

    // (pq|rs) from two fitted blocks: left · rightᵀ = Σ_Q left[:,Q] right[:,Q]ᵀ.
    // Under MPI each rank takes its own Q and the result is summed over ranks
    // (docs/RI_MPI_SCOPE.md); serial is the plain product.
    Eigen::MatrixXd fitted_gram(const Eigen::MatrixXd &left, const Eigen::MatrixXd &right);

    // RI Coulomb matrix J_{μν} = Σ_Q B_{(μν),Q} c_Q, with the fitted charge
    // c_Q = Σ_{λσ} B_{(λσ),Q} D_{λσ}. Both use the packed (μ≥ν) pair factors, so
    // off-diagonal pairs carry an explicit factor 2 in the c_Q accumulation and
    // the J scatter fills both (μ,ν) and (ν,μ). D must be symmetric. Requires a
    // ready RI cache (build_ri_pair_factors); the AO dimension nb is inferred
    // from the packed pair count.
    Eigen::MatrixXd build_ri_j(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D);

    // Unpack the fitted pair factors B_{(μν),Q} (packed μ≥ν) into the full
    // symmetric per-aux matrices B[Q](μ,ν) = B[Q](ν,μ). Returned as naux
    // matrices of size nb×nb — the nb²·naux working set the RI exchange build
    // needs (still far below nb⁴). This is fitted (metric already applied), not
    // the raw 3-center tensor.
    std::vector<Eigen::MatrixXd> build_ri_3index_unpacked(
        const HartreeFock::Calculator &calculator);

    // The same for given pair factors (e.g. ensure_ri_pair_factors').
    std::vector<Eigen::MatrixXd> build_ri_3index_unpacked(
        const HartreeFock::Calculator &calculator, const Eigen::MatrixXd &pair_factors);

    // RI exchange K_{μν} = Σ_Q Σ_{λσ} B_{μλ,Q} B_{νσ,Q} D_{λσ}, via the two-step
    // H[Q] = B[Q] D ; K = Σ_Q H[Q] B[Q]ᵀ, using the unpacked per-aux matrices.
    // D symmetric. Optionally pass a prebuilt unpacked tensor to avoid rebuilding
    // it when J and K share one (e.g. build_ri_fock_rhf).
    Eigen::MatrixXd build_ri_k(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D,
        const std::vector<Eigen::MatrixXd> *unpacked = nullptr);

    // Closed-shell RI Fock contribution G = J - 1/2 K, matching
    // ObaraSaika::_compute_fock_rhf(eri, D) to density-fitting accuracy.
    Eigen::MatrixXd build_ri_fock_rhf(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &D);

    // Unrestricted RI Fock contribution {G_alpha, G_beta} (Step RG4.1), matching
    // _compute_2e_fock_uhf(Pa, Pb) to density-fitting accuracy:
    //
    //   G_sigma = J(Pa + Pb) - K(P_sigma)
    //
    // Coulomb is built once from the TOTAL density (spin-agnostic); exchange is
    // per-spin. There is NO factor 1/2 on K here — the closed-shell J - 1/2 K
    // carries that ½ only because RHF's P is doubly occupied. Both Pa and Pb must
    // be symmetric (every caller symmetrizes). J and K share one unpacked
    // 3-index tensor, so the nb²·naux build happens once per call.
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> build_ri_fock_uhf(
        const HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &Pa,
        const Eigen::MatrixXd &Pb);
} // namespace HartreeFock::Correlation::RI

#endif // HF_POST_HF_RI_ERI_H
