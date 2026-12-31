#ifndef DFT_DH_INTEGRALS_H
#define DFT_DH_INTEGRALS_H

// The double-hybrid gradient's derivative and MO integrals, shared by the RKS
// and UKS DH gradients (A3 S1, docs/DRIVER_SERVICES_SCOPE.md).

#include <cstddef>
#include <memory>
#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "dh_pt2_gradient.h"

namespace DFT
{

    // Fitted J and K under scf_ri_jk (docs/RI_DH_GRADIENT.md step 6) on the
    // Cartesian AO matrices the DH response and Eq. 33 work on, every one of
    // them lifted from the working basis, M_cart = C^T M_w C (C the working
    // transform; the identity in a Cartesian basis). With G = C C^T,
    // D_w = G^-1 C D_cart C^T G^-1 recovers the working matrix exactly, and a
    // working result maps back as C^T G^-1 M_w G^-1 C: every contraction with a
    // lifted matrix then sees the fitted working-basis operator, the one the
    // RI-JK SCF used. Global hybrids (one Coulomb-kernel exchange fit). Needs
    // the RI caches the RI-JK SCF primed at this geometry.
    class DHFittedJK
    {
    public:
        [[nodiscard]] static std::expected<DHFittedJK, std::string> make(const HartreeFock::Calculator &calculator);
        [[nodiscard]] Eigen::MatrixXd working(const Eigen::MatrixXd &cartesian) const;
        [[nodiscard]] Eigen::MatrixXd cartesian(const Eigen::MatrixXd &working) const;
        // J and unscaled K of a lifted density, as lifted matrices.
        [[nodiscard]] Eigen::MatrixXd coulomb(const Eigen::MatrixXd &density_cartesian) const;
        [[nodiscard]] Eigen::MatrixXd exchange(const Eigen::MatrixXd &density_cartesian) const;
        // Eq. (46) on the fitted derivative: sum over ordered AO quartets of
        // D_c(mu nu) P_c(kappa tau) + sum_x f_x D_x(mu kappa) P_x(nu tau), atom-major.
        [[nodiscard]] std::expected<Eigen::VectorXd, std::string>
        separable_gradient(const Gradient::DHEq33TwoParticleSource &source) const;

    private:
        const HartreeFock::Calculator *calculator_ = nullptr;
        Eigen::MatrixXd to_working_; // G^-1 C; empty in a Cartesian basis
        std::shared_ptr<const std::vector<Eigen::MatrixXd>> unpacked_;
    };

    // The fitted J and unscaled K as the response callbacks the RKS and UKS DH
    // response operators take (fitted_coulomb, fitted_exchange); they share one
    // DHFittedJK. Both empty unless scf_ri_jk.
    struct DHFittedResponse
    {
        Gradient::DHResponseFn coulomb, exchange;
    };
    [[nodiscard]] std::expected<DHFittedResponse, std::string>
    make_dh_fitted_response(const HartreeFock::Calculator &calculator);

    // Correction-only Eq. (33) derivative producer. The normal production
    // result supplies direct h/S and ERI contractions rather than retaining
    // all-coordinate AO derivative arrays; dense arrays remain available to
    // the typed reference/test adapter. Coordinates are atom-major:
    // index = 3 * atom + Cartesian component. pair_density_bytes bounds the
    // conventional Eq. 47 pair density held at once (at least one bra shell's);
    // it does not change the result beyond roundoff.
    [[nodiscard]] std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator,
        std::size_t pair_density_bytes = std::size_t{256} << 20);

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
