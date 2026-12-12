#include "scf/orbital_rotation.h"

#include <Eigen/Dense>

namespace HartreeFock::SCF
{

    Eigen::MatrixXd apply_orbital_rotation(
        const Eigen::MatrixXd &C_old,
        const Eigen::MatrixXd &kappa,
        const Eigen::MatrixXd &S)
    {
        const int nb = static_cast<int>(C_old.rows());
        const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(nb, nb);
        // Apply the antisymmetric orbital step with a Cayley transform, then
        // restore S-orthonormality with a symmetric Löwdin-like cleanup.
        Eigen::MatrixXd rotated_coefficients =
            C_old * (I - 0.5 * kappa).colPivHouseholderQr().solve(I + 0.5 * kappa);

        Eigen::MatrixXd ovlp = rotated_coefficients.transpose() * S * rotated_coefficients;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(ovlp);
        Eigen::VectorXd inv_sqrt = eig.eigenvalues().array().max(1e-12).sqrt().inverse();
        return rotated_coefficients *
               (eig.eigenvectors() * inv_sqrt.asDiagonal() * eig.eigenvectors().transpose());
    }

} // namespace HartreeFock::SCF
