#ifndef HF_INTEGRALS_H
#define HF_INTEGRALS_H

#include <expected>
#include <limits>
#include <string>
#include <utility>

#include "base/types.h"
#include "basis/spherical.h"
#include "ecp.h"
#include "hgp.h"
#include "os.h"
#include "populations/multipole.h"
#include "rys.h"

// Thin dispatch layer shared by SCF, DFT, gradients, and post-HF code. Callers
// ask for "the integral" they need and choose an engine policy here, while the
// concrete OS/Rys implementations stay behind one stable interface.

inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd> _compute_1e(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::IntegralMethod &engine,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return HartreeFock::ObaraSaika::_compute_1e(shell_pairs, nbasis, sym_ops);
}

inline Eigen::MatrixXd _compute_nuclear_attraction(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::Molecule &molecule,
    const HartreeFock::IntegralMethod &engine,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return HartreeFock::ObaraSaika::_compute_nuclear_attraction(shell_pairs, nbasis, molecule, sym_ops);
}

// The one-electron potential that goes into H_core: nuclear attraction (with
// Z - n_core on ECP atoms) plus the ECP operator itself.
inline Eigen::MatrixXd _compute_potential(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const HartreeFock::Basis &basis,
    const HartreeFock::Molecule &molecule,
    const HartreeFock::IntegralMethod &engine,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    Eigen::MatrixXd V = _compute_nuclear_attraction(shell_pairs, basis.nbasis(), molecule, engine, sym_ops);
    if (!basis._ecps.empty())
        V += HartreeFock::ECP::_compute_ecp(basis);
    if (molecule.has_electric_field())
    {
        // +F·r per electron, about the origin of the printed dipole. A field
        // turns symmetry off (Molecule::symmetry_blocker), so no sym_ops here.
        const auto D = HartreeFock::ObaraSaika::_compute_multipole_matrices(shell_pairs, basis.nbasis());
        for (int k = 0; k < 3; ++k)
            V += molecule._electric_field[k] * D.dipole[static_cast<std::size_t>(k)];
    }
    return V;
}

inline Eigen::MatrixXd _compute_external_charge_attraction(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const std::vector<HartreeFock::ExternalCharge> &charges,
    const HartreeFock::IntegralMethod &engine,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return HartreeFock::ObaraSaika::_compute_external_charge_attraction(shell_pairs, nbasis, charges, sym_ops);
}

// The engines keep grow-only thread-local scratch sized by the largest
// quartet seen (~140 MiB over six threads in cc-pVTZ). A one-shot tensor build
// is not followed by more quartets on these threads, so the builds below free
// it: each thread of a fresh team frees its own. The pool reuses the build's
// threads; a thread missed here only keeps its scratch. Direct Fock builds do
// not come through here and keep their scratch across SCF iterations.
inline void _release_eri_thread_scratch()
{
#pragma omp parallel
    {
        HartreeFock::ObaraSaika::release_thread_scratch();
        HartreeFock::HeadGordonPople::release_thread_scratch();
        HartreeFock::RysQuad::release_thread_scratch();
    }
}

inline std::vector<double> _compute_2e(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis,
    const HartreeFock::IntegralMethod &engine,
    HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
    double omega = 0.0,
    double tol_eri = 1e-10,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    // Rys handles the higher-angular-momentum and range-separated paths more
    // robustly, while OS remains the default explicit recurrence engine. Auto
    // keeps that choice centralized instead of scattered across callers.
    std::vector<double> eri;
    switch (engine)
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        eri = HartreeFock::RysQuad::_compute_2e(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
        break;
    case HartreeFock::IntegralMethod::HeadGordonPople:
        eri = HartreeFock::HeadGordonPople::_compute_2e(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
        break;
    case HartreeFock::IntegralMethod::Auto:
        eri = HartreeFock::RysQuad::_compute_2e_auto(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
        break;
    default:
        eri = HartreeFock::ObaraSaika::_compute_2e(shell_pairs, nbasis, kernel, omega, tol_eri, sym_ops);
        break;
    }
    _release_eri_thread_scratch();
    return eri;
}

// The spherical AO ERI tensor without materializing the Cartesian one (see
// RysQuad::_compute_2e_spherical). Integral-symmetry operations act on
// Cartesian AOs, so with them this builds Cartesian and transforms.
inline std::expected<std::vector<double>, std::string> _compute_2e_spherical(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const std::size_t nbasis_cart,
    const Eigen::MatrixXd &cart_to_sph,
    const HartreeFock::IntegralMethod &engine,
    double tol_eri = 1e-10,
    const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    if (sym_ops != nullptr && sym_ops->size() > 1) // identity alone is no symmetry
        return HartreeFock::BasisFunctions::transform_eri_cart_to_sph(
            _compute_2e(shell_pairs, nbasis_cart, engine, HartreeFock::ERIKernel::Coulomb, 0.0,
                        tol_eri, sym_ops),
            cart_to_sph, nbasis_cart, std::numeric_limits<std::size_t>::max());
    auto eri = HartreeFock::RysQuad::_compute_2e_spherical(
        shell_pairs, nbasis_cart, cart_to_sph, engine,
        HartreeFock::ERIKernel::Coulomb, 0.0, tol_eri);
    _release_eri_thread_scratch();
    return eri;
}

inline Eigen::MatrixXd _compute_2e_fock(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                        const Eigen::MatrixXd &density,
                                        const std::size_t nbasis,
                                        const HartreeFock::IntegralMethod &engine,
                                        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                                        double omega = 0.0,
                                        double tol_eri = 1e-10,
                                        const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr,
                                        HartreeFock::Integrals::FusedTerm term =
                                            HartreeFock::Integrals::FusedTerm::Combined,
                                        bool density_screen = true)
{
    // The Fock-build wrappers follow the same dispatch policy as the raw ERI
    // tensor path so higher layers can swap engines without changing algebra.
    switch (engine)
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        return HartreeFock::RysQuad::_compute_2e_fock_direct(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    case HartreeFock::IntegralMethod::HeadGordonPople:
        return HartreeFock::HeadGordonPople::_compute_2e_fock_direct(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    case HartreeFock::IntegralMethod::Auto:
        return HartreeFock::RysQuad::_compute_2e_fock_auto_direct(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    default:
        // OS (the default engine) uses the MEMORY-DIRECT builder: it contracts
        // each quartet straight into G and never allocates the nb^4 tensor. The
        // two-phase ObaraSaika::_compute_2e_fock allocated the full tensor on
        // every SCF iteration (0.8 GB at nb=100, 500 GB at nb=500), so "direct"
        // mode cost more memory than conventional, not less.
        //
        // Every case above is memory-direct too: Rys / HGP / Auto gained fused
        // builders in 2b23971, and 802168b made the fused entry handle integral
        // symmetry (sym_ops) natively rather than delegating back to two-phase.
        // So all four engines share one loop here — the switch selects only the
        // per-quartet ERI kernel.
        return HartreeFock::ObaraSaika::_compute_2e_fock_direct(shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    }
}

inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
_compute_2e_fock_uhf(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                     const Eigen::MatrixXd &Pa,
                     const Eigen::MatrixXd &Pb,
                     const std::size_t nbasis,
                     const HartreeFock::IntegralMethod &engine,
                     HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                     double omega = 0.0,
                     double tol_eri = 1e-10,
                     const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr,
                     HartreeFock::Integrals::FusedTerm term =
                         HartreeFock::Integrals::FusedTerm::Combined,
                     bool density_screen = true)
{
    // UHF reuses the same engine selection, but returns separate alpha/beta
    // effective Fock contributions from one spin-coupled density pair.
    switch (engine)
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        return HartreeFock::RysQuad::_compute_2e_fock_uhf_direct(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    case HartreeFock::IntegralMethod::HeadGordonPople:
        return HartreeFock::HeadGordonPople::_compute_2e_fock_uhf_direct(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    case HartreeFock::IntegralMethod::Auto:
        return HartreeFock::RysQuad::_compute_2e_fock_uhf_auto_direct(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    default:
        // Memory-direct: see the RHF dispatcher above.
        return HartreeFock::ObaraSaika::_compute_2e_fock_uhf_direct(shell_pairs, Pa, Pb, nbasis, kernel, omega, tol_eri, sym_ops, term, density_screen);
    }
}

// ── Single-term memory-direct builds (the DFT entries) ──────────────────────
//
// HF wants G = J - 0.5K and calls the dispatchers above. DFT cannot: it needs J
// alone, K alone scaled by exact_exchange_coefficient, and — for range-separated
// functionals — two K's at different omega added to one J.
//
// These are the same dispatchers with the term selected, so DFT inherits the
// whole fused loop: block-level Schwarz, the fixed-order OpenMP reduction, the
// MPI bra-stripe, and native sym_ops handling. No nb^4 tensor is allocated.
//
// Both return RAW J / RAW K — no coefficient, no sign. The caller applies its
// own (DFT: -0.5 for RKS, -1 for UKS, times the exchange coefficient). See the
// prefactor contract in fock_accumulate.h.

inline Eigen::MatrixXd
_compute_2e_j_direct(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                     const Eigen::MatrixXd &density,
                     const std::size_t nbasis,
                     const HartreeFock::IntegralMethod &engine,
                     HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                     double omega = 0.0,
                     double tol_eri = 1e-10,
                     const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return _compute_2e_fock(shell_pairs, density, nbasis, engine, kernel, omega,
                            tol_eri, sym_ops,
                            HartreeFock::Integrals::FusedTerm::CoulombOnly);
}

inline Eigen::MatrixXd
_compute_2e_k_direct(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                     const Eigen::MatrixXd &density,
                     const std::size_t nbasis,
                     const HartreeFock::IntegralMethod &engine,
                     HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                     double omega = 0.0,
                     double tol_eri = 1e-10,
                     const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return _compute_2e_fock(shell_pairs, density, nbasis, engine, kernel, omega,
                            tol_eri, sym_ops,
                            HartreeFock::Integrals::FusedTerm::ExchangeOnly);
}

// Several densities from one direct quartet traversal: one output per channel,
// out_c = cj J[Pj] + ck K[Pk] in raw orbit units (fock_accumulate.h,
// FockChannel). Every integral is computed once for all channels, which is
// what a block response solve needs (docs/ANALYTIC_HESSIAN_SCOPE.md step 1).
inline std::vector<Eigen::MatrixXd>
_compute_2e_fock_batch(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                       std::span<const HartreeFock::Integrals::FockChannel> channels,
                       const std::size_t nbasis,
                       const HartreeFock::IntegralMethod &engine,
                       HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                       double omega = 0.0,
                       double tol_eri = 1e-10,
                       const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    switch (engine)
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        return HartreeFock::RysQuad::_compute_2e_fock_batch_direct(
            shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops);
    case HartreeFock::IntegralMethod::HeadGordonPople:
        return HartreeFock::HeadGordonPople::_compute_2e_fock_batch_direct(
            shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops);
    case HartreeFock::IntegralMethod::Auto:
        return HartreeFock::RysQuad::_compute_2e_fock_batch_auto_direct(
            shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops);
    default:
        return HartreeFock::ObaraSaika::_compute_2e_fock_batch_direct(
            shell_pairs, channels, nbasis, kernel, omega, tol_eri, sym_ops);
    }
}

// Restricted raw {J, K} from one direct quartet traversal.  This is the
// hybrid-response primitive: callers retain responsibility for every
// closed-shell factor, sign, and range-separation coefficient.
inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
_compute_2e_jk_direct(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                      const Eigen::MatrixXd &density,
                      const std::size_t nbasis,
                      const HartreeFock::IntegralMethod &engine,
                      HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                      double omega = 0.0,
                      double tol_eri = 1e-10,
                      const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    switch (engine)
    {
    case HartreeFock::IntegralMethod::RysQuadrature:
        return HartreeFock::RysQuad::_compute_2e_jk_direct(
            shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops);
    case HartreeFock::IntegralMethod::HeadGordonPople:
        return HartreeFock::HeadGordonPople::_compute_2e_jk_direct(
            shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops);
    case HartreeFock::IntegralMethod::Auto:
        return HartreeFock::RysQuad::_compute_2e_jk_auto_direct(
            shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops);
    default:
        return HartreeFock::ObaraSaika::_compute_2e_jk_direct(
            shell_pairs, density, nbasis, kernel, omega, tol_eri, sym_ops);
    }
}

// Spin-resolved exchange: K_alpha and K_beta from ONE quartet sweep, which is
// what a UKS hybrid needs (the RKS path can just call _compute_2e_k_direct
// twice, but UKS would then pay the sweep twice for no reason).
inline std::pair<Eigen::MatrixXd, Eigen::MatrixXd>
_compute_2e_k_uhf_direct(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                         const Eigen::MatrixXd &Pa,
                         const Eigen::MatrixXd &Pb,
                         const std::size_t nbasis,
                         const HartreeFock::IntegralMethod &engine,
                         HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
                         double omega = 0.0,
                         double tol_eri = 1e-10,
                         const std::vector<HartreeFock::SignedAOSymOp> *sym_ops = nullptr)
{
    return _compute_2e_fock_uhf(shell_pairs, Pa, Pb, nbasis, engine, kernel,
                                omega, tol_eri, sym_ops,
                                HartreeFock::Integrals::FusedTerm::ExchangeOnly);
}

#endif // !HF_INTEGRALS_H
