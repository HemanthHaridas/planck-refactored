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

namespace DFT
{

    // Correction-only Eq. (33) derivative producer. The normal production
    // result supplies direct h/S and ERI contractions rather than retaining
    // all-coordinate AO derivative arrays; dense arrays remain available to
    // the typed reference/test adapter. Coordinates are atom-major:
    // index = 3 * atom + Cartesian component.
    [[nodiscard]] std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator);

    // Where the Eq. 40 sectors come from: the conventional AO tensor, or,
    // under mp2_use_ri, the fitted pair factors B, (pq|rs) = sum_Q B_pq,Q B_rs,Q
    // (packed mu >= nu AO pairs, build_ri_pair_factors). Exactly one is set;
    // both are in the working basis. Non-owning.
    struct DHEq40IntegralSource
    {
        const std::vector<double> *eri_ao = nullptr;
        const Eigen::MatrixXd *pair_factors = nullptr;
        std::size_t nao = 0;
    };

    // The source the PT2 energy used: the fitted factors under mp2_use_ri
    // (the RI cache primed here; no AO tensor is built), else the
    // conventional tensor (ensure_eri, which may fill `storage`).
    [[nodiscard]] std::expected<DHEq40IntegralSource, std::string>
    dh_eq40_integral_source(HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs, std::vector<double> &storage);

    // The five Eq. 40 MO-ERI sectors, with electron 1 in (c_occ, c_virt) and
    // electron 2 in (c_occ_2, c_virt_2). RKS passes one frame twice; UKS
    // passes each spin pair. Empty frames give empty sectors. Under RI each
    // sector is one product of two fitted MO blocks; no AO tensor exists.
    [[nodiscard]] std::expected<Gradient::DHMolecularERIBlocks, std::string>
    build_dh_eq40_mo_eri_blocks(const DHEq40IntegralSource &source,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ_2,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt_2);
} // namespace DFT

#endif // DFT_DH_INTEGRALS_H
