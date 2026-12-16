#ifndef DFT_DH_INTEGRALS_H
#define DFT_DH_INTEGRALS_H

// The double-hybrid gradient's derivative and MO integrals, shared by the RKS
// and UKS DH gradients (A3 S1, docs/DRIVER_SERVICES_SCOPE.md).

#include <cstddef>
#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "dh_pt2_gradient.h"

namespace DFT::Driver
{

    // Correction-only Eq. (33) derivative producer. The normal production
    // result supplies direct h/S and ERI contractions rather than retaining
    // all-coordinate AO derivative arrays; dense arrays remain available to
    // the typed reference/test adapter. Coordinates are atom-major:
    // index = 3 * atom + Cartesian component.
    [[nodiscard]] std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator);

    // The five Eq. 40 MO-ERI sectors from the conventional AO tensor, with
    // electron 1 in (c_occ, c_virt) and electron 2 in (c_occ_2, c_virt_2).
    // RKS passes one frame twice; UKS passes each spin pair. Empty frames
    // give empty sectors.
    [[nodiscard]] std::expected<Gradient::DHMolecularERIBlocks, std::string>
    build_dh_eq40_mo_eri_blocks_direct(const std::vector<double> &eri_ao, std::size_t nao,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ_2,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt_2);
} // namespace DFT::Driver

#endif // DFT_DH_INTEGRALS_H
