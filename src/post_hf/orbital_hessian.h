#ifndef HF_POST_HF_ORBITAL_HESSIAN_H
#define HF_POST_HF_ORBITAL_HESSIAN_H

#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"

namespace HartreeFock::Correlation
{
    // The HF orbital Hessian (real rotations, A + B) as an operator: one Fock
    // build per action, through SCF::two_electron_fock{,_uhf}, the SCF's own
    // two-electron operator (fitted under scf_ri_jk, exact otherwise). The one
    // implementation behind the MP2 Z-vector (solve_rhf_cphf, solve_uhf_cphf)
    // and HF SOSCF (docs/SCF_ORBITAL_HESSIAN_OPERATOR.md).
    //
    // Rotations are packed a-major, x(a*nocc + i); UHF stacks [alpha | beta].
    //   RHF: (A x)_ai = (e_a - e_i) x_ai + [Cvᵀ · 2 G(D + Dᵀ) · Co]_ai,
    //        D = Cv x Coᵀ, G = J − ½K
    //        (= (e_a - e_i)δ + 4(ai|jb) − (ab|ji) − (aj|bi) applied to x).
    //   UHF: (A x)^σ_ai = (e_a - e_i) x^σ_ai + [Cv_σᵀ · G_σ · Co_σ]_ai,
    //        G_σ = J(Dα_s + Dβ_s) − K(Dσ_s), Dσ_s = Dσ + Dσᵀ.
    // Densities and MOs are in the working basis. The Calculator and shell
    // pairs are held by reference and must outlive the operator.
    class OrbitalHessian
    {
    public:
        static OrbitalHessian rhf(const HartreeFock::Calculator &calculator,
                                  const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                  const Eigen::MatrixXd &C, const Eigen::VectorXd &eps, int n_occ);
        static OrbitalHessian uhf(const HartreeFock::Calculator &calculator,
                                  const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                  const Eigen::MatrixXd &Ca, const Eigen::MatrixXd &Cb,
                                  const Eigen::VectorXd &eps_a, const Eigen::VectorXd &eps_b,
                                  int n_occ_a, int n_occ_b);
        // ROHF (docs/ROHF_CORRELATION_SCOPE.md step 2b): one real rotation κ of
        // the common orbitals C (closed | open | virtual) for both spins, over
        // the three nonredundant blocks. Packed [alpha | closed→open]: alpha is
        // RotationBlock{n_closed + n_open, n_virt} (virtual ← closed, open),
        // then RotationBlock{n_closed, n_open, alpha.size()} (open ← closed).
        // A = ½ ∂²E/∂x∂x of E(C e^κ), the UHF convention. In the MO basis, per
        // spin (n_σ the occupation, F_σ = Cᵀ F^AO_σ C with all its blocks):
        //   d_σ = [κ, n_σ],  G_σ = Cᵀ (J(Dα + Dβ) − K(Dσ)) C,  Dσ = C d_σ Cᵀ,
        //   Y = Σ_σ ½([d_σ, F_σ] + [n_σ, [F_σ, κ]]) + [n_σ, G_σ],
        //   (A x)_pq = ½ (Y_qp − Y_pq).
        // With no open shell and diagonal F it is the UHF operator on [x, x],
        // summed over spins. F_alpha, F_beta: the converged AO spin Focks.
        // (A − B) = ½ ∂²E/∂y∂y along an imaginary rotation C e^{iλ}, λ real
        // symmetric over the same blocks and packing (apply_pair): the
        // densities are i[λ, n_σ], G_σ = −K(Dσ), and the packed result is
        // −½(Y_qp + Y_pq). The dynamic metric of this pair is
        // n_p − n_q: 2 virtual ← closed, 1 virtual ← open, 1 open ← closed
        // (metric()).
        static OrbitalHessian rohf(const HartreeFock::Calculator &calculator,
                                   const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                   const Eigen::MatrixXd &C, const Eigen::MatrixXd &F_alpha,
                                   const Eigen::MatrixXd &F_beta, int n_closed, int n_open);

        // A x. A failed Fock build returns NaN, which poisons the caller's
        // solve visibly rather than silently.
        Eigen::VectorXd operator()(const Eigen::VectorXd &x) const;
        // A on every column of X in one integral pass (SCF::fock_batch); the
        // single-vector form is its one-column case.
        Eigen::MatrixXd apply(const Eigen::MatrixXd &X) const;
        // (A + B) Xp and (A − B) Xm in one integral pass: the two halves of
        // the dynamic response (docs/IR_RAMAN_SPECTRA.md step 6); apply is
        // its Xp-only case. Coulomb cancels in (A − B); per spin (RHF the one
        // block):
        //   ((A − B) x)^σ_ai = (e_a − e_i) x^σ_ai − [Cv_σᵀ K(Dσ − Dσᵀ) Co_σ]_ai,
        // K the raw exchange build of the antisymmetric density
        //   (= (e_a − e_i)δ − (ab|ij) + (aj|ib) applied to x).
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> apply_pair(const Eigen::MatrixXd &Xp,
                                                               const Eigen::MatrixXd &Xm) const;
        // The time-derivative metric of the dynamic pair in this packing:
        // empty for RHF and UHF (the identity), n_p − n_q for ROHF.
        Eigen::VectorXd metric() const;
        // The orbital-gap diagonal (e_a - e_i), the GMRES preconditioner.
        const Eigen::VectorXd &diagonal() const { return diagonal_; }
        Eigen::Index size() const { return diagonal_.size(); }
        // A, one action per column. Tests and debug dumps only.
        Eigen::MatrixXd materialize() const;

    private:
        OrbitalHessian(const HartreeFock::Calculator &calculator,
                       const std::vector<HartreeFock::ShellPair> &shell_pairs)
            : calculator_(calculator), shell_pairs_(shell_pairs) {}

        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> apply_rohf_pair(const Eigen::MatrixXd &Xp,
                                                                    const Eigen::MatrixXd &Xm) const;

        const HartreeFock::Calculator &calculator_;
        const std::vector<HartreeFock::ShellPair> &shell_pairs_;
        bool restricted_ = true;
        Eigen::MatrixXd Ca_occ_, Ca_virt_, Cb_occ_, Cb_virt_;
        Eigen::VectorXd diagonal_;
        // ROHF only (n_closed_ < 0 otherwise).
        int n_closed_ = -1, n_open_ = 0;
        Eigen::MatrixXd C_, Fa_mo_, Fb_mo_;
    };
} // namespace HartreeFock::Correlation

#endif // HF_POST_HF_ORBITAL_HESSIAN_H
