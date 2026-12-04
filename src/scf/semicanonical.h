#ifndef HF_SCF_SEMICANONICAL_H
#define HF_SCF_SEMICANONICAL_H

#include <Eigen/Dense>

#include <expected>
#include <string>

namespace HartreeFock::SCF
{
    // One spin channel of a semicanonical ROHF reference.
    struct SemicanonicalSpin
    {
        int nocc = 0;
        Eigen::MatrixXd mo_coefficients; // nb × nmo, occupied columns first
        Eigen::VectorXd mo_energies;     // diagonal of Cᵀ F_σ C
        Eigen::MatrixXd f_ov;            // nocc × nvir block of Cᵀ F_σ C; nonzero for ROHF
    };

    struct SemicanonicalROHF
    {
        SemicanonicalSpin alpha;
        SemicanonicalSpin beta;
    };

    // Semicanonicalize ROHF orbitals (Knowles, Andrews, Amos, Handy, Pople,
    // CPL 186, 130 (1991); PySCF mp/romp2.py semi_canonicalize). For each spin
    // σ, F_σ is diagonalized separately within that spin's occupied block (the
    // first n_occ_σ columns of C: doubly + singly occupied for alpha, doubly
    // occupied only for beta) and its virtual block. Afterwards f_oo and f_vv
    // are diagonal per spin, the occupied spaces (so both densities and the
    // ROHF energy) are unchanged, and f_ov is in general NOT zero: the ROHF
    // condition makes only the effective Roothaan Fock's ov block vanish.
    //
    // C: the common ROHF spatial orbitals (nb × nmo), Aufbau order (closed,
    // open, virtual). F_alpha, F_beta: the converged spin Fock matrices in the
    // same AO basis.
    std::expected<SemicanonicalROHF, std::string> semicanonicalize_rohf(
        const Eigen::MatrixXd &C,
        const Eigen::MatrixXd &F_alpha,
        const Eigen::MatrixXd &F_beta,
        int n_alpha,
        int n_beta);
} // namespace HartreeFock::SCF

#endif // HF_SCF_SEMICANONICAL_H
