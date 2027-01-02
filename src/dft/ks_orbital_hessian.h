#ifndef DFT_KS_ORBITAL_HESSIAN_H
#define DFT_KS_ORBITAL_HESSIAN_H

#include <expected>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "base/types.h"
#include "base/wrapper.h"
#include "base/grid.h"
#include "ao_grid.h"
#include "vv10_kernel.h"

namespace DFT
{
    // Both builders take the density and MO coefficients in the SCF's working
    // basis. When `basis` is spherical they lift them to Cartesian once (density
    // C^T P C, MOs C^T C_mo), so every trial density, J/K/XC response and the
    // MO packing run in the Cartesian integral/grid basis with no further
    // transform: (C^T C_mo)^T M_cart (C^T C_mo) = C_mo^T to_working(M_cart) C_mo.
    // `basis` null means Cartesian. The operators keep their own copy of the
    // inputs; only the pointed-to objects must outlive them.

    // Shared RKS SOSCF orbital Hessian.
    struct KsOrbitalHessianInputs
    {
        const HartreeFock::Basis *basis = nullptr;
        const std::vector<HartreeFock::ShellPair> *shell_pairs = nullptr;
        const MolecularGrid *molecular_grid = nullptr;
        std::shared_ptr<const ScreenedAOGrid> ao_grid; // shared screened AO blocks
        Eigen::MatrixXd density, C_occ, C_virt;
        Eigen::VectorXd eps;
        const XC::Functional *x_functional = nullptr;
        const XC::Functional *c_functional = nullptr;
        HartreeFock::IntegralMethod engine = HartreeFock::IntegralMethod::ObaraSaika;
        double tol_eri = 1e-10;
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr;
        double full_range_exchange_coefficient = 0.0;
        double short_range_exchange_coefficient = 0.0;
        double range_separation_omega = 0.0;
        double kernel_scale = 2.0;
        // RI-JK (docs/RI_JK_ROUTINE.md step 14): non-null means the J and
        // K responses come from the fitted operator, built in the working basis
        // from the working MOs, as the RI-JK SCF does, range-separated exchange
        // included (step 17). Needs the RI caches the SCF primed.
        const HartreeFock::Calculator *ri = nullptr;
        // Optional VV10 response kernel (docs/VV10_RESPONSE_SCOPE.md Part B).
        // When vv10_kernel is set it is used directly; otherwise, when
        // vv10_b > 0 and vv10_molecule != nullptr, a consistent coarse grid at
        // vv10_pyscf_level is built and prepared automatically on the lifted
        // Cartesian ground density.
        VV10Kernel vv10_kernel;
        const HartreeFock::Molecule *vv10_molecule = nullptr;
        double vv10_b = 0.0, vv10_C = 0.0;
        int vv10_pyscf_level = 0;
        VV10KernelOptions vv10_options{};
    };

    [[nodiscard]] std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
    build_ks_orbital_hessian_op(const KsOrbitalHessianInputs &in);

    // UKS spin-conserving orbital Hessian (A + B) acting on packed rotations
    // [alpha (a*n_occ_a + i) | beta (a*n_occ_b + i)]: orbital-energy
    // differences plus J from the total trial density, the polarized XC kernel
    // and -(c_fr K + c_sr K_SR) per spin, with dP_s = C_v x_s C_o^T + transpose.
    // d2E/dkappa2 = 2 * this (docs/SOSCF_DFT.md). Shared by UKS SOSCF and
    // UKS stability analysis.
    struct UksOrbitalHessianInputs
    {
        const HartreeFock::Basis *basis = nullptr;
        const std::vector<HartreeFock::ShellPair> *shell_pairs = nullptr;
        const MolecularGrid *molecular_grid = nullptr;
        std::shared_ptr<const ScreenedAOGrid> ao_grid; // shared screened AO blocks
        Eigen::MatrixXd alpha_density, beta_density;
        Eigen::MatrixXd Ca_occ, Ca_virt, Cb_occ, Cb_virt;
        Eigen::VectorXd eps_a, eps_b;
        const XC::Functional *x_functional = nullptr;
        const XC::Functional *c_functional = nullptr;
        HartreeFock::IntegralMethod engine = HartreeFock::IntegralMethod::ObaraSaika;
        double tol_eri = 1e-10;
        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr;
        double full_range_exchange_coefficient = 0.0;
        double short_range_exchange_coefficient = 0.0;
        double range_separation_omega = 0.0;
        const HartreeFock::Calculator *ri = nullptr; // as KsOrbitalHessianInputs::ri
        // Optional VV10 response kernel (docs/VV10_RESPONSE_SCOPE.md Part B).
        VV10Kernel vv10_kernel;
        const HartreeFock::Molecule *vv10_molecule = nullptr;
        double vv10_b = 0.0, vv10_C = 0.0;
        int vv10_pyscf_level = 1;
        VV10KernelOptions vv10_options{};
    };

    // The same operators on every column of a matrix at once: the XC kernel
    // for all columns in one grid pass (UKSXCKernel::apply_batch), J and K in
    // one integral pass per kernel (_compute_2e_fock_batch). The
    // single-vector builders below are their one-column case.
    using UksBatchOp = std::function<Eigen::MatrixXd(const Eigen::MatrixXd &)>;
    [[nodiscard]] std::expected<UksBatchOp, std::string>
    build_uks_orbital_hessian_batch_op(const UksOrbitalHessianInputs &in);
    // (A + B) on the first argument and (A − B) on the second, in one integral
    // pass per kernel: the dynamic response's two halves (docs/IR_RAMAN_SPECTRA.md
    // step 6). (A − B) is the orbital gaps minus (c_fr K + c_sr K_SR) of the
    // antisymmetric density per spin (no Coulomb, no XC kernel). The batch op
    // above is its (A + B)-only case. A failed pass returns NaN.
    using UksPairOp = std::function<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>(const Eigen::MatrixXd &X_plus,
                                                                                const Eigen::MatrixXd &X_minus)>;
    [[nodiscard]] std::expected<UksPairOp, std::string>
    build_uks_orbital_hessian_pair_op(const UksOrbitalHessianInputs &in);
    // The pair op with the spins tied, for a closed-shell reference given as
    // equal alpha and beta inputs. X holds the alpha rotations only, beta is
    // beta_sign times alpha (+1 singlet, -1 triplet), and the alpha half comes
    // back: one exchange per column instead of two, and no Coulomb term for
    // the triplet. beta_sign 0 is the pair op above, on stacked rotations.
    using UksSpinPairOp = std::function<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>(
        const Eigen::MatrixXd &X_plus, const Eigen::MatrixXd &X_minus, double beta_sign)>;
    [[nodiscard]] std::expected<UksSpinPairOp, std::string>
    build_uks_orbital_hessian_spin_pair_op(const UksOrbitalHessianInputs &in);

    // The XC kernel is prepared once here (the ground densities are fixed), so
    // each product costs one trial-density grid pass, not a Libxc evaluation.
    [[nodiscard]] std::expected<std::function<Eigen::VectorXd(const Eigen::VectorXd &)>, std::string>
    build_uks_orbital_hessian_op(const UksOrbitalHessianInputs &in);
}
#endif
