#ifndef HF_SCF_ORBITAL_ROTATION_H
#define HF_SCF_ORBITAL_ROTATION_H

#include <Eigen/Core>

namespace HartreeFock::SCF
{
    // Apply the antisymmetric orbital rotation to the coefficient matrix and then
    // restore orthonormality in the current AO metric. Shared by RHF/UHF/RKS/UKS
    // SOSCF and by CASSCF.
    Eigen::MatrixXd apply_orbital_rotation(
        const Eigen::MatrixXd &C_old,
        const Eigen::MatrixXd &kappa,
        const Eigen::MatrixXd &S);

} // namespace HartreeFock::SCF

#endif // HF_SCF_ORBITAL_ROTATION_H
