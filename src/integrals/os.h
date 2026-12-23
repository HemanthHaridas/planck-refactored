#ifndef HF_OS_H
#define HF_OS_H

#include <Eigen/Core>
#include <array>
#include <expected>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "base/types.h"
#include "fock_accumulate.h"
#include "shellpair.h"

namespace HartreeFock
{
    namespace ObaraSaika
    {
        double _os_1d(const double gamma, const double distPA, const double distPB, const int lA, const int lB);
        std::tuple<double, double> _compute_3d_overlap_kinetic(const HartreeFock::ShellPair &shell_pair);
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> _compute_1e(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::size_t nbasis,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);
        Eigen::MatrixXd _compute_nuclear_attraction(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::size_t nbasis,
            const HartreeFock::Molecule &molecule,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);
        // Build the AO matrix V_munu = -sum_c q_c <mu | 1/|r - r_c| | nu>
        // for an arbitrary list of point charges. Same Obara-Saika kernel
        // as _compute_nuclear_attraction; nuclear attraction is in fact a
        // thin wrapper that builds the charge list from the molecule and
        // calls into this routine. Used by the C-PCM module to assemble
        // one matrix per cavity tessera (see src/solvation/pcm.cpp).
        Eigen::MatrixXd _compute_external_charge_attraction(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::size_t nbasis,
            const std::vector<HartreeFock::ExternalCharge> &charges,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);
        // Electronic electrostatic potential at each of `points` (Bohr):
        //
        //   phi_el(r_k) = sum_munu P_munu <mu| 1/|r - r_k| |nu>
        //
        // Returned POSITIVE (i.e. the raw contraction, before the electron's
        // negative charge is applied); the caller owns the sign. Same
        // Obara-Saika kernel as _compute_external_charge_attraction.
        //
        // Why this exists rather than calling that routine per point: it sums
        // its whole charge list into ONE AO matrix, which is what C-PCM's
        // per-tessera setup wants but not what ESP fitting wants -- a fit needs
        // phi at each point SEPARATELY. Getting that from the existing entry
        // means one call per point, each allocating an nbasis^2 matrix that is
        // contracted once and discarded, or storing one matrix per point, which
        // a ~10k-point CHELPG grid cannot afford. Here the density contraction
        // is fused into the sweep, so the cost is O(npoints * npairs) time in
        // O(npoints) memory with no nbasis^2 temporary.
        //
        // No sym_ops overload: symmetry folding reconstructs AO-pair orbits,
        // which is a property of the MATRIX, not of a contraction already
        // reduced against a full (unfolded) density.
        //
        // `exponents`, when given (one per point), makes each point a
        // normalized Gaussian charge exp(-eta r^2): the operator is
        // erf(sqrt(eta) r)/r. The SWIG C-PCM cavity uses this (pcm.cpp).
        Eigen::VectorXd _compute_electronic_potential(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density,
            const std::vector<Eigen::Vector3d> &points,
            const std::vector<double> *exponents = nullptr);
        // Nuclear gradient (natoms x 3) of E = sum_k weights_k * (P : V^k),
        // V^k the operator of _compute_electronic_potential at points[k]. The
        // AO centres move with ao_atom[mu]; charge k moves rigidly with atom
        // point_atom[k] (a PCM tessera with its sphere). Refuses shell pairs
        // with L_A + L_B + 1 > 2 MAX_L (i-shell pairs).
        std::expected<Eigen::MatrixXd, std::string> _compute_electronic_potential_gradient(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density,
            const std::vector<Eigen::Vector3d> &points,
            const std::vector<double> *exponents,
            const Eigen::VectorXd &weights,
            const std::vector<std::size_t> &point_atom,
            const std::vector<int> &ao_atom,
            std::size_t natoms);
        // Build the full AO ERI tensor. Applies Schwarz screening:
        // quartets with Q(i,j)·Q(k,l) < tol_eri are skipped.
        std::vector<double> _compute_2e(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                        std::size_t nbasis,
                                        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                                        double omega = 0.0,
                                        double tol_eri = 1e-10,
                                        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);

        // Free the calling thread's grow-only ERI scratch (see release in base.h).
        void release_thread_scratch() noexcept;

        // Contracted shell-quartet ERI for explicit angular-momentum components.
        double _contracted_eri_elem(
            const HartreeFock::ShellPair &spAB,
            const HartreeFock::ShellPair &spCD,
            int lAx, int lAy, int lAz,
            int lBx, int lBy, int lBz,
            int lCx, int lCy, int lCz,
            int lDx, int lDy, int lDz,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0);

        // Shell-quartet block kernel (H-10 step 2a). Fills `block` with every
        // Cartesian-component ERI of the quartet (A B | C D) in [a][b][c][d]
        // row-major order (d fastest). `block` must hold at least
        // gA.n_components * gB.n_components * gC.n_components * gD.n_components
        // doubles. Bitwise-identical to per-component _contracted_eri_elem; not
        // yet wired into the production entry points (see os.cpp).
        void _contracted_eri_block(
            const HartreeFock::Basis &basis,
            const ShellGroup &gA, const ShellGroup &gB,
            const ShellGroup &gC, const ShellGroup &gD,
            HartreeFock::ERIKernel kernel,
            double omega,
            double *block);

        Eigen::MatrixXd _compute_fock_rhf(const std::vector<double> &_eri,
                                          const Eigen::MatrixXd &density,
                                          const std::size_t nbasis);

        std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
        _compute_fock_uhf(const std::vector<double> &_eri,
                          const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb,
                          std::size_t nbasis);

        // Build the two-electron Fock contribution G = J - 0.5*K (direct SCF).
        // Applies Schwarz screening before each _contracted_eri call.
        Eigen::MatrixXd _compute_2e_fock(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                         const Eigen::MatrixXd &density,
                                         std::size_t nbasis,
                                         HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                                         double omega = 0.0,
                                         double tol_eri = 1e-10,
                                         const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);

        // UHF direct-SCF variant: returns {G_alpha, G_beta}.
        // Applies Schwarz screening; builds the ERI tensor once per call.
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
        _compute_2e_fock_uhf(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                             const Eigen::MatrixXd &Pa,
                             const Eigen::MatrixXd &Pb,
                             std::size_t nbasis,
                             HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                             double omega = 0.0,
                             double tol_eri = 1e-10,
                             const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);

        // ── Memory-direct Fock builders ─────────────────────────────────────
        //
        // Same result as _compute_2e_fock / _compute_2e_fock_uhf above, but each
        // canonical quartet is contracted straight into G (nb^2) rather than
        // scattered into an nb^4 tensor that is then contracted in a second
        // sweep. The nb^4 array is never allocated — which is the whole point:
        // the two-phase builders above allocate it on EVERY SCF iteration
        // (0.8 GB at nb=100, 500 GB at nb=500), so "direct" mode currently costs
        // more memory than conventional, not less.
        //
        // Equal to the two-phase builders to summation-order noise (~1e-14), not
        // bitwise: the fused orbit accumulates in a different order than the nb^4
        // sweep. Gated by planck-fock-accumulate and planck-fused-fock.
        //
        // Integral symmetry (sym_ops) is handled natively: the ERI is computed
        // once per symmetry-orbit representative and replicated across the orbit
        // with the accumulated AO sign. See the dedup argument in
        // src/integrals/quartet_orbit.h.
        Eigen::MatrixXd _compute_2e_fock_direct(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density,
            std::size_t nbasis,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0,
            double tol_eri = 1e-10,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr,
            HartreeFock::Integrals::FusedTerm term =
                HartreeFock::Integrals::FusedTerm::Combined,
            bool density_screen = true);

        // Several densities in one quartet traversal: one output per channel,
        // out_c = cj J[Pj] + ck K[Pk] (fock_accumulate.h, FockChannel).
        std::vector<Eigen::MatrixXd> _compute_2e_fock_batch_direct(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            std::span<const HartreeFock::Integrals::FockChannel> channels,
            std::size_t nbasis,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0,
            double tol_eri = 1e-10,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr,
            bool density_screen = true);

        // One memory-direct quartet traversal returning raw {J, K} for a
        // restricted density. Coefficients and signs remain the caller's job.
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> _compute_2e_jk_direct(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &density,
            std::size_t nbasis,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0,
            double tol_eri = 1e-10,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr);

        std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
        _compute_2e_fock_uhf_direct(
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &Pa,
            const Eigen::MatrixXd &Pb,
            std::size_t nbasis,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0,
            double tol_eri = 1e-10,
            const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr,
            HartreeFock::Integrals::FusedTerm term =
                HartreeFock::Integrals::FusedTerm::Combined,
            bool density_screen = true);

        // ── Gradient derivative integrals ──────────────────────────────────────────

        // Returns {dS/dAx, dS/dAy, dS/dAz, dT/dAx, dT/dAy, dT/dAz}
        // GTO-centre derivative of one contracted (μ,ν) shell pair (AM shift rule).
        std::array<double, 6> _compute_1e_deriv_A(const HartreeFock::ShellPair &sp);

        // Returns {dV/dAx, dV/dAy, dV/dAz}
        // Nuclear-attraction GTO-centre derivative (sums over all nuclei in mol).
        std::array<double, 3> _compute_nuclear_deriv_A_elem(
            const HartreeFock::ShellPair &sp,
            const HartreeFock::Molecule &mol);

        // Returns contracted dV_μν/dC_{direction} for one nucleus at C with charge Z.
        // direction: 0=x, 1=y, 2=z
        double _compute_nuclear_deriv_C_elem(
            const HartreeFock::ShellPair &sp,
            const Eigen::Vector3d &C, double Z, int direction);

        // All three directions of the above; one Boys/VRR pass per primitive.
        std::array<double, 3> _compute_nuclear_deriv_C_xyz(
            const HartreeFock::ShellPair &sp,
            const Eigen::Vector3d &C, double Z);

        // ── Analytic Hessian, 1e terms (docs/ANALYTIC_HESSIAN.md step 5) ──

        // d²S/dA_p dA_q [0..8] and d²T/dA_p dA_q [9..17] of one contracted pair,
        // both derivatives on the bra centre, row-major (p, q). S and T depend
        // on A − B only, so the AB block is the negative and BB the same.
        std::array<double, 18> _compute_1e_deriv2_AA(const HartreeFock::ShellPair &sp);

        // The nuclear attraction of one nucleus (charge Z at C, the −Z included)
        // differentiated twice on the basis centres: AA [0..8], AB [9..17]
        // (∂A_p ∂B_q), BB [18..26]. The operator centre follows from
        // ∂_C = −(∂_A + ∂_B).
        std::array<double, 27> _compute_nuclear_deriv2(
            const HartreeFock::ShellPair &sp, const Eigen::Vector3d &C, double Z);

        // S^x and h^x = T^x + V^x for every nuclear coordinate x = 3·atom + dir,
        // Cartesian AO basis, full symmetric matrices. ao_atom[μ] is the atom of
        // AO μ. No ECP term.
        struct OneElectronFirstDerivatives
        {
            std::vector<Eigen::MatrixXd> S, h;
        };
        OneElectronFirstDerivatives _compute_1e_first_derivatives(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t nbasis,
            const HartreeFock::Molecule &mol, const std::vector<int> &ao_atom);

        // The explicit 1e Hessian Σ_μν P_μν h^{xy}_μν − Σ_μν W_μν S^{xy}_μν
        // (3N × 3N) for the AO density P and energy-weighted density W, the
        // gradient's 1e terms differentiated once more at fixed P and W.
        Eigen::MatrixXd _compute_1e_hessian(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, const HartreeFock::Molecule &mol,
            const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, const Eigen::MatrixXd &W);

        // ── Analytic Hessian, ERI terms (docs/ANALYTIC_HESSIAN.md step 6) ──

        // Second derivatives of one contracted Coulomb quartet (AB|CD) with
        // respect to the centres A, B, C: 9 × 9, row-major, index 3·centre + dir.
        // The ERI depends on relative positions only, so ∂_D = −(∂_A + ∂_B + ∂_C).
        std::array<double, 81> _compute_eri_deriv2_elem(
            const HartreeFock::ShellPair &spAB, const HartreeFock::ShellPair &spCD,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0);

        // ¼ Σ_pqrs Γ(p,q,r,s) ∂²(pq|rs)/∂x∂y (3N × 3N) over ordered AO quartets,
        // Γ = 2 P_pq P_rs − exchange_scale · P_pr P_qs: the gradient's 2e term
        // (two_electron_gradient.h) differentiated once more at fixed P. RHF is
        // exchange_scale = 1. Cartesian AOs. A non-Coulomb kernel (the
        // short-range exchange of a range-separated hybrid) gives the exchange
        // term alone: J is never attenuated.
        Eigen::MatrixXd _compute_eri_hessian(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
            const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, double exchange_scale, double tol_eri,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0);

        // The same for UHF spin densities Pα, Pβ: Γ = 2 Pt_pq Pt_rs − 2c (Pα_pr Pα_qs + Pβ_pr Pβ_qs),
        // Pt = Pα + Pβ, the UHF gradient's Γ. Equal to the RHF form at Pα = Pβ = P/2.
        Eigen::MatrixXd _compute_eri_hessian(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
            const std::vector<int> &ao_atom, const Eigen::MatrixXd &Pa, const Eigen::MatrixXd &Pb,
            double exchange_scale, double tol_eri,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0);

        // ── Analytic Hessian, derivative Fock matrices (scope step 7) ──────────

        // G^x[P]_μν = Σ_λσ P_λσ [(μν|λσ)^x − ½ c (μλ|νσ)^x] for every nuclear
        // coordinate x = 3·atom + dir (3N matrices, Cartesian AOs, fixed P):
        // the derivative of the RHF two-electron Fock build J − ½ K at fixed
        // density with the basis moved (c = exchange_scale, 1 for RHF). One
        // pass over derivative quartets on the gradient's derivative block
        // chain (AutoDerivKernel); each quartet's 12 derivatives go through the
        // 8-fold orbit accumulator into their coordinates' outputs.
        std::vector<Eigen::MatrixXd> _compute_derivative_fock(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
            const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, double exchange_scale, double tol_eri);

        // The same for several symmetric densities in one integral pass
        // (analytic Raman): output x·nd + m holds G^x[P_m], nd = densities.size().
        std::vector<Eigen::MatrixXd> _compute_derivative_fock(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
            const std::vector<int> &ao_atom, const std::vector<const Eigen::MatrixXd *> &densities,
            double exchange_scale, double tol_eri);

        // The general form the two above wrap: one output per FockChannel,
        // cj J^x[Pj] + ck K^x[Pk] at fixed densities, output x·nd + m. Pj must
        // be symmetric; Pk may be symmetric or antisymmetric (raw K^x of an
        // antisymmetric density: dynamic Raman, docs/ANALYTIC_DYNAMIC_RAMAN.md).
        // `kernel` attenuates every integral (the short-range exchange pass).
        std::vector<Eigen::MatrixXd> _compute_derivative_fock(
            const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t natoms,
            const std::vector<int> &ao_atom, const std::vector<HartreeFock::Integrals::FockChannel> &channels,
            double tol_eri, HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0);

        // Returns flat array of ERI derivatives for one (μν|λσ) contracted quartet.
        // Layout: [cen*3 + dir], cen∈{0=A,1=B,2=C,3=D}, dir∈{0,1,2}
        std::array<double, 12> _compute_eri_deriv_elem(
            const HartreeFock::ShellPair &spAB,
            const HartreeFock::ShellPair &spCD,
            const HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0);

        // Test hook: return the weighted AM-raising term used by the ERI
        // derivative assembly for one specified centre (0=A, 1=B, 2=C, 3=D).
        double _contracted_eri_elem_weighted_test(
            const HartreeFock::ShellPair &spAB,
            const HartreeFock::ShellPair &spCD,
            int lAx, int lAy, int lAz,
            int lBx, int lBy, int lBz,
            int lCx, int lCy, int lCz,
            int lDx, int lDy, int lDz,
            int weight_center,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0);

        // Compute the cross-overlap matrix S_cross(μ, ν) = <χ_μ^large | χ_ν^small>
        // between two basis sets centered on the same molecule.
        // Result has dimensions nbasis_large × nbasis_small.
        Eigen::MatrixXd _compute_cross_overlap(const HartreeFock::Basis &large_basis,
                                               const HartreeFock::Basis &small_basis);
    } // namespace ObaraSaika
} // namespace HartreeFock

#endif // !HF_OS_H
