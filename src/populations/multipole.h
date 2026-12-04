#ifndef HF_POPULATIONS_MULTIPOLE_H
#define HF_POPULATIONS_MULTIPOLE_H

#include <Eigen/Core>

#include <array>
#include <expected>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::ObaraSaika
{
    HartreeFock::MultipoleMatrices _compute_multipole_matrices(
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::size_t nbasis,
        const Eigen::Vector3d &origin = Eigen::Vector3d::Zero());

    // The nuclear first derivatives of the dipole integrals, Cartesian AO:
    // dD[k][x] = d<mu|(r - O)_k|nu>/dx for x = 3 atom + dir (analytic IR,
    // docs/ANALYTIC_PROPERTY_DERIVATIVES.md step 1). ao_atom maps each
    // Cartesian AO to its atom.
    std::array<std::vector<Eigen::MatrixXd>, 3> _compute_dipole_first_derivatives(
        const std::vector<HartreeFock::ShellPair> &shell_pairs, std::size_t nbasis, std::size_t natoms,
        const std::vector<int> &ao_atom, const Eigen::Vector3d &origin = Eigen::Vector3d::Zero());

    std::expected<HartreeFock::MultipoleMoments, std::string> _compute_multipole_moments(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::Vector3d &origin = Eigen::Vector3d::Zero());

    // The same moments for a given spin-summed AO density (working basis).
    std::expected<HartreeFock::MultipoleMoments, std::string> _compute_multipole_moments_for_density(
        const HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const Eigen::MatrixXd &total_density,
        const Eigen::Vector3d &origin = Eigen::Vector3d::Zero());
} // namespace HartreeFock::ObaraSaika

#endif // HF_POPULATIONS_MULTIPOLE_H
