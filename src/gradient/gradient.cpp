#include "gradient.h"
#include "two_electron_gradient.h"

#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "basis/basis.h"
#include "basis/spherical.h"
#include "integrals/base.h"
#include "integrals/ecp.h"
#include "integrals/hgp.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "post_hf/mp2.h"
#include "post_hf/mp2_gradient.h"
#include "post_hf/ri/ri_eri.h"
#include "scf/scf.h"
#include "symmetry/integral_symmetry.h"

namespace
{
    std::optional<HartreeFock::Gradient::WavefunctionGradientBreakdown> g_last_wavefunction_gradient_breakdown;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

// The SCF's density and W live in the working basis (spherical when
// basis._spherical); the derivative integrals are Cartesian, so every AO matrix
// is lifted with BasisFunctions::to_cartesian (a no-op in Cartesian mode).

std::expected<std::vector<int>, std::string> HartreeFock::Gradient::detail::build_shell_atom_map(
    const HartreeFock::Calculator &calc)
{
    const auto &shells = calc._shells._shells;
    const auto &mol = calc._molecule;
    const std::size_t nshells = shells.size();

    std::vector<int> map(nshells, -1);
    for (std::size_t s = 0; s < nshells; ++s)
    {
        const Eigen::Vector3d &sc = shells[s]._center;
        for (std::size_t a = 0; a < mol.natoms; ++a)
        {
            const double dx = sc[0] - mol._standard(a, 0);
            const double dy = sc[1] - mol._standard(a, 1);
            const double dz = sc[2] - mol._standard(a, 2);
            if (dx * dx + dy * dy + dz * dz < 1e-10)
            { // 1e-5 Bohr tolerance squared
                map[s] = static_cast<int>(a);
                break;
            }
        }
        if (map[s] < 0)
            return std::unexpected(std::string("Gradient: shell does not match any atom"));
    }
    return map;
}

std::expected<std::vector<int>, std::string> HartreeFock::Gradient::detail::build_ao_atom_map(
    const HartreeFock::Calculator &calc)
{
    auto shell_atom = build_shell_atom_map(calc);
    if (!shell_atom)
        return std::unexpected(shell_atom.error());
    const auto &shells = calc._shells._shells;
    const auto &bfs = calc._shells._basis_functions;
    std::unordered_map<const HartreeFock::Shell *, int> atom_of_shell; // _shells is a deque
    for (std::size_t s = 0; s < shells.size(); ++s)
        atom_of_shell[&shells[s]] = (*shell_atom)[s];
    std::vector<int> ao_atom(bfs.size());
    for (std::size_t mu = 0; mu < bfs.size(); ++mu)
        ao_atom[mu] = atom_of_shell.at(bfs[mu]._shell);
    return ao_atom;
}

static std::size_t idx_dm2_grad(int p, int q, int r, int s, int nbf)
{
    return ((static_cast<std::size_t>(p) * nbf + q) * nbf + r) * nbf + s;
}

static Eigen::MatrixXd compute_nuclear_repulsion_gradient(
    const HartreeFock::Calculator &calc)
{
    const auto &mol = calc._molecule;
    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(mol.natoms, 3);
    for (std::size_t a = 0; a < mol.natoms; ++a)
    {
        for (std::size_t b = 0; b < mol.natoms; ++b)
        {
            if (a == b)
                continue;
            const double Za = mol.nuclear_charge(a);
            const double Zb = mol.nuclear_charge(b);
            const double dx = mol._standard(a, 0) - mol._standard(b, 0);
            const double dy = mol._standard(a, 1) - mol._standard(b, 1);
            const double dz = mol._standard(a, 2) - mol._standard(b, 2);
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double r3 = r * r * r;
            const double fac = Za * Zb / r3;
            grad(a, 0) -= fac * dx;
            grad(a, 1) -= fac * dy;
            grad(a, 2) -= fac * dz;
        }
    }
    return grad;
}

const std::optional<HartreeFock::Gradient::WavefunctionGradientBreakdown> &
HartreeFock::Gradient::last_wavefunction_gradient_breakdown()
{
    return g_last_wavefunction_gradient_breakdown;
}

Eigen::MatrixXd HartreeFock::Gradient::detail::build_pair_schwarz_table(
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    std::size_t nbasis)
{
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nbasis, nbasis);
    for (const auto &sp : shell_pairs)
    {
        const std::size_t i = sp.A._index;
        const std::size_t j = sp.B._index;
        const int lAx = sp.A._cartesian[0], lAy = sp.A._cartesian[1], lAz = sp.A._cartesian[2];
        const int lBx = sp.B._cartesian[0], lBy = sp.B._cartesian[1], lBz = sp.B._cartesian[2];
        const double diag = HartreeFock::ObaraSaika::_contracted_eri_elem(
            sp, sp, lAx, lAy, lAz, lBx, lBy, lBz, lAx, lAy, lAz, lBx, lBy, lBz);
        const double q = std::sqrt(std::abs(diag));
        Q(i, j) = q;
        Q(j, i) = q;
    }
    return Q;
}

std::expected<HartreeFock::Gradient::OneElectronGradient, std::string>
HartreeFock::Gradient::one_electron_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &ao_pairs,
    const Eigen::MatrixXd &D_in,
    const Eigen::MatrixXd &W_in)
{
    const auto &mol = calc._molecule;
    const Eigen::Index natoms = static_cast<Eigen::Index>(mol.natoms);
    const Eigen::MatrixXd D = 0.5 * (D_in + D_in.transpose());
    const Eigen::MatrixXd W = W_in.size() ? Eigen::MatrixXd(0.5 * (W_in + W_in.transpose()))
                                          : Eigen::MatrixXd::Zero(D.rows(), D.cols());

    auto shell_atom = detail::build_shell_atom_map(calc);
    if (!shell_atom)
        return std::unexpected(shell_atom.error());
    auto ao_atom_res = detail::build_ao_atom_map(calc);
    if (!ao_atom_res)
        return std::unexpected(ao_atom_res.error());
    const std::vector<int> &ao_atom = *ao_atom_res;
    std::vector<Eigen::Vector3d> centers(mol.natoms);
    for (std::size_t a = 0; a < mol.natoms; ++a)
        centers[a] = mol._standard.row(static_cast<Eigen::Index>(a)).transpose();

    // Each unordered pair (i,j) stands for both orderings: dh_ij/dR gets the
    // bra derivative on i's atom and, for i != j, the bra derivative of (j,i)
    // on j's atom; the pair weight is 2·D_ij (D_ii once on the diagonal).
    constexpr std::size_t kBins = 64;
    const std::size_t npairs = ao_pairs.size();
    std::vector<OneElectronGradient> bins(kBins, OneElectronGradient{
        Eigen::MatrixXd::Zero(natoms, 3), Eigen::MatrixXd::Zero(natoms, 3),
        Eigen::MatrixXd::Zero(natoms, 3), Eigen::MatrixXd::Zero(natoms, 3),
        Eigen::MatrixXd::Zero(natoms, 3)});
#pragma omp parallel for schedule(dynamic)
    for (std::size_t bin = 0; bin < kBins; ++bin)
    {
        auto &g = bins[bin];
        for (std::size_t k = bin; k < npairs; k += kBins)
        {
            const auto &sp = ao_pairs[k];
            const std::size_t i = sp.A._index, j = sp.B._index;
            const double d = 2.0 * D(i, j), w = 2.0 * W(i, j);
            const auto bra = [&](const HartreeFock::ShellPair &pair, int atom)
            {
                const auto dST = HartreeFock::ObaraSaika::_compute_1e_deriv_A(pair);
                const auto dV = HartreeFock::ObaraSaika::_compute_nuclear_deriv_A_elem(pair, mol);
                for (int q = 0; q < 3; ++q)
                {
                    g.kinetic(atom, q) += d * dST[q + 3];
                    g.nuc_a(atom, q) += d * dV[q];
                    g.overlap(atom, q) += w * dST[q];
                }
            };
            bra(sp, ao_atom[i]);
            if (i != j)
                bra(HartreeFock::ShellPair(sp.B, sp.A), ao_atom[j]);

            const double dc = (i == j) ? D(i, j) : d;
            for (Eigen::Index a = 0; a < natoms; ++a)
            {
                const auto dV = HartreeFock::ObaraSaika::_compute_nuclear_deriv_C_xyz(
                    sp, centers[a], mol.nuclear_charge(a));
                for (int q = 0; q < 3; ++q)
                    g.nuc_c(a, q) += dc * dV[q];
            }
        }
    }
    OneElectronGradient out = bins[0];
    for (std::size_t bin = 1; bin < kBins; ++bin)
    {
        out.kinetic += bins[bin].kinetic;
        out.nuc_a += bins[bin].nuc_a;
        out.nuc_c += bins[bin].nuc_c;
        out.overlap += bins[bin].overlap;
    }
    out.ecp = HartreeFock::ECP::_compute_ecp_gradient(calc._shells, *shell_atom, mol.natoms, D);
    return out;
}

std::array<double, 12> HartreeFock::Gradient::compute_eri_deriv_dispatch(
    const HartreeFock::Calculator &calc,
    const HartreeFock::ShellPair &spAB,
    const HartreeFock::ShellPair &spCD,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    // Auto resolves to HGP, the faster per-component derivative engine
    // (4 H2O / 6-31G*, one thread: HGP 47.0 s, OS 71.4 s); same precedent as
    // full_symmetry_engine in scf.cpp. Rys has no derivative kernel and stays
    // on OS.
    const auto engine = calc._integral._engine;
    if (engine == HartreeFock::IntegralMethod::HeadGordonPople ||
        engine == HartreeFock::IntegralMethod::Auto)
    {
        return HartreeFock::HeadGordonPople::_compute_eri_deriv_elem(
            spAB, spCD, kernel, omega);
    }

    return HartreeFock::ObaraSaika::_compute_eri_deriv_elem(
        spAB, spCD, kernel, omega);
}

// File-scope alias so the SCF/KS gradient assembly below can keep calling the
// dispatcher unqualified.
using HartreeFock::Gradient::compute_eri_deriv_dispatch;
using HartreeFock::Gradient::two_electron_gradient;
using HartreeFock::Gradient::detail::accumulate_shell_pair_eri_gradient;
using HartreeFock::Gradient::detail::build_pair_schwarz_table;
using HartreeFock::Gradient::detail::build_shell_atom_map;

template <typename GammaFn>
static std::expected<Eigen::MatrixXd, std::string> compute_closed_shell_gradient_from_density(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &P,
    const Eigen::MatrixXd &W,
    GammaFn &&gamma_fn,
    HartreeFock::Gradient::WavefunctionGradientBreakdown *breakdown = nullptr,
    const std::vector<HartreeFock::Correlation::RI::RIExchangeTerm> &ri_exchange =
        {{HartreeFock::ERIKernel::Coulomb, 1.0, 0.0}})
{
    // Shared restricted-reference gradient builder:
    //   core/Pulay + nucleus-position attraction + 2e contraction + Vnn.
    // RHF and RKS differ only in the Gamma contraction used for the 2e term.
    const auto &mol = calc._molecule;
    const auto &basis = calc._shells;
    const std::size_t natoms = mol.natoms;
    const std::size_t nb = basis.nbasis();

    Eigen::MatrixXd core_pulay = Eigen::MatrixXd::Zero(natoms, 3);
    Eigen::MatrixXd two_electron = Eigen::MatrixXd::Zero(natoms, 3);

    auto shell_atom_res = build_shell_atom_map(calc);
    if (!shell_atom_res)
        return std::unexpected(shell_atom_res.error());
    const std::vector<int> shell_atom = std::move(*shell_atom_res);
    const auto &shells = basis._shells;
    const auto &bfs = basis._basis_functions;
    const std::size_t nshells = shells.size();
    const Eigen::MatrixXd schwarz_q = build_pair_schwarz_table(shell_pairs, nb);

    std::vector<int> bf_shell(nb, -1);
    for (std::size_t s = 0; s < nshells; ++s)
    {
        for (std::size_t mu = 0; mu < nb; ++mu)
            if (bfs[mu]._shell == &shells[s])
                bf_shell[mu] = static_cast<int>(s);
    }

    {
        auto one_e = HartreeFock::Gradient::one_electron_gradient(calc, shell_pairs, P, W);
        if (!one_e)
            return std::unexpected(one_e.error());
        core_pulay += one_e->total();
    }

    if (calc._scf._ri_jk)
    {
        // RI-JK: the fitted operator's 2e term for the same Γ, with the stored
        // working-basis P split into equal spin halves (steps 9, 16 of
        // docs/RI_JK_ROUTINE.md; P here is the Cartesian lift).
        const Eigen::MatrixXd half = 0.5 * calc._info._scf.alpha.density;
        auto ri = HartreeFock::Correlation::RI::build_ri_scf_two_electron_gradient(
            calc, half, half, ri_exchange);
        if (!ri)
            return std::unexpected(ri.error());
        two_electron = *ri;
    }
    else
        accumulate_shell_pair_eri_gradient(
            calc,
            shell_pairs,
            shell_atom,
            bf_shell,
            schwarz_q,
            two_electron,
            gamma_fn);
    const Eigen::MatrixXd nuclear_repulsion = compute_nuclear_repulsion_gradient(calc);
    const Eigen::MatrixXd total = core_pulay + two_electron + nuclear_repulsion;
    if (breakdown)
    {
        breakdown->core_pulay = core_pulay;
        breakdown->two_electron = two_electron;
        breakdown->nuclear_repulsion = nuclear_repulsion;
        breakdown->total = total;
    }
    return total;
}

static std::expected<Eigen::MatrixXd, std::string> compute_closed_shell_exchange_kernel_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const Eigen::MatrixXd &P,
    double exchange_coefficient,
    HartreeFock::ERIKernel kernel,
    double omega)
{
    // Isolate one exchange-only kernel contribution so RKS can add the
    // long-range correction term on top of the already-assembled full-range
    // closed-shell gradient.
    auto gamma_fn = [&P, exchange_coefficient](std::size_t ii, std::size_t jj,
                                               std::size_t kk, std::size_t ll) -> double
    {
        return -exchange_coefficient * P(ii, kk) * P(jj, ll);
    };
    return two_electron_gradient(
        calc,
        shell_pairs,
        gamma_fn,
        kernel,
        omega);
}

// ─── RHF Gradient ─────────────────────────────────────────────────────────────
//
// g[A,x] = 2 Σ_{μ∈A,ν} P_μν (dT_μν/dA_x + dV_μν/dA_x)  [1e GTO-centre]
//        + Σ_{μν}       P_μν dV_μν^{C=A}/dR_{A,x}         [nucleus-position V]
//        + ½ Σ_{μνλσ}   Γ_μνλσ d(μν|λσ)/dA_x              [2e ERI]
//        - 2 Σ_{μ∈A,ν}  W_μν dS_μν/dA_x                   [Pulay]
//        + Σ_{B≠A}      Z_A Z_B (R_A-R_B)/|R_A-R_B|³      [nuclear repulsion]

Eigen::MatrixXd HartreeFock::Gradient::build_rohf_energy_weighted_density(
    const Eigen::MatrixXd &density_alpha,
    const Eigen::MatrixXd &density_beta,
    const Eigen::MatrixXd &fock_alpha,
    const Eigen::MatrixXd &fock_beta)
{
    // W = Pa Fa Pa + Pb Fb Pb  (see header). Both terms are individually
    // symmetric (Pa, Fa symmetric ⇒ Pa Fa Pa symmetric), so W is symmetric.
    return density_alpha * fock_alpha * density_alpha +
           density_beta * fock_beta * density_beta;
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_rhf_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    g_last_wavefunction_gradient_breakdown.reset();
    // In spherical mode the stored density lives in the (2L+1)-per-shell
    // spherical AO basis; lift it back to the Cartesian basis (Cᵀ P_sph C) so
    // the Cartesian derivative-integral kernel below can contract against it
    // with shell-pair offsets. In Cartesian mode this is a value copy of P.
    auto P_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.alpha.density);
    if (!P_lifted)
        return std::unexpected(P_lifted.error());
    const Eigen::MatrixXd P = std::move(*P_lifted); // already has factor 2

    int n_elec = calc._molecule.total_nuclear_charge();
    n_elec -= calc._molecule.charge;
    const int n_occ = n_elec / 2;

    const Eigen::MatrixXd C_occ = calc._info._scf.alpha.mo_coefficients.leftCols(n_occ);
    const Eigen::VectorXd eps = calc._info._scf.alpha.mo_energies.head(n_occ);
    // W is assembled from MO coefficients, so it inherits whichever AO basis
    // the stored MOs use (spherical when _spherical, Cartesian otherwise); the
    // same Cartesian lift applies.
    const Eigen::MatrixXd W_native = 2.0 * C_occ * eps.asDiagonal() * C_occ.transpose();
    auto W_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W_native);
    if (!W_lifted)
        return std::unexpected(W_lifted.error());
    const Eigen::MatrixXd W = std::move(*W_lifted);

    auto gamma_fn = [&P](std::size_t ii, std::size_t jj, std::size_t kk, std::size_t ll) -> double
    {
        return 2.0 * P(ii, jj) * P(kk, ll) - P(ii, kk) * P(jj, ll);
    };
    return compute_closed_shell_gradient_from_density(calc, shell_pairs, P, W, gamma_fn);
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_rks_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const ExchangeGradientKernel &exchange_kernel,
    bool with_breakdown)
{
    g_last_wavefunction_gradient_breakdown.reset();
    int n_elec = calc._molecule.total_nuclear_charge();
    n_elec -= calc._molecule.charge;
    const int n_occ = n_elec / 2;

    // P and W are built in the working basis and lifted once, as in the RHF path.
    const Eigen::MatrixXd C_occ = calc._info._scf.alpha.mo_coefficients.leftCols(n_occ);
    const Eigen::VectorXd eps = calc._info._scf.alpha.mo_energies.head(n_occ);
    auto P_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.alpha.density);
    auto W_lifted = HartreeFock::BasisFunctions::to_cartesian(
        calc._shells, 2.0 * C_occ * eps.asDiagonal() * C_occ.transpose());
    if (!P_lifted || !W_lifted)
        return std::unexpected("RKS gradient: " + (!P_lifted ? P_lifted.error() : W_lifted.error()));
    const Eigen::MatrixXd &P = *P_lifted;
    const Eigen::MatrixXd &W = *W_lifted;
    const double cx_total =
        exchange_kernel.full_range_exchange_coefficient +
        exchange_kernel.short_range_exchange_coefficient;
    // The base restricted KS build treats the full-range and short-range exact
    // exchange fractions as one combined exchange scale. If a short-range term
    // is present we add back the explicit long-range correction immediately
    // afterward.
    auto gamma_fn = [&P, cx_total](std::size_t ii, std::size_t jj, std::size_t kk, std::size_t ll) -> double
    {
        return 2.0 * P(ii, jj) * P(kk, ll) - cx_total * P(ii, kk) * P(jj, ll);
    };
    // Under RI-JK every exchange term, range-separated included, is
    // differentiated in its own fit (docs/RI_JK_ROUTINE.md step 17).
    const auto ri_exchange = HartreeFock::Correlation::RI::ri_exchange_terms(
        exchange_kernel.full_range_exchange_coefficient, exchange_kernel.short_range_exchange_coefficient,
        exchange_kernel.range_separation_omega);
    WavefunctionGradientBreakdown breakdown;
    auto grad = compute_closed_shell_gradient_from_density(
        calc, shell_pairs, P, W, gamma_fn, &breakdown, ri_exchange);
    if (!grad)
        return grad;

    Eigen::MatrixXd long_range = Eigen::MatrixXd::Zero(calc._molecule.natoms, 3);
    const double cx_short = exchange_kernel.short_range_exchange_coefficient;
    if (std::abs(cx_short) > 1.0e-14 && !calc._scf._ri_jk)
    {
        auto long_range_exchange = compute_closed_shell_exchange_kernel_gradient(
            calc,
            shell_pairs,
            P,
            -cx_short,
            HartreeFock::ERIKernel::LongRange,
            exchange_kernel.range_separation_omega);
        if (!long_range_exchange)
            return std::unexpected(long_range_exchange.error());
        long_range = *long_range_exchange;
        *grad += long_range;
    }

    // The Coulomb/exchange split costs a second full derivative sweep and only
    // feeds the DFT gradient debug report.
    if (with_breakdown)
    {
        auto coulomb_gamma = [&P](std::size_t ii, std::size_t jj, std::size_t kk, std::size_t ll) -> double
        {
            return 2.0 * P(ii, jj) * P(kk, ll);
        };
        auto coulomb_two_electron = two_electron_gradient(
            calc,
            shell_pairs,
            coulomb_gamma);
        if (!coulomb_two_electron)
            return std::unexpected(coulomb_two_electron.error());
        breakdown.coulomb_two_electron = *coulomb_two_electron;
        breakdown.exchange_full_range = breakdown.two_electron - breakdown.coulomb_two_electron;
        breakdown.exchange_long_range_correction = long_range;
        breakdown.exchange_two_electron = breakdown.exchange_full_range + long_range;
        breakdown.two_electron = breakdown.coulomb_two_electron + breakdown.exchange_two_electron;
        breakdown.total = breakdown.core_pulay + breakdown.two_electron + breakdown.nuclear_repulsion;
        g_last_wavefunction_gradient_breakdown = breakdown;
    }
    return grad;
}

// ─── UHF Gradient ─────────────────────────────────────────────────────────────

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_uhf_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    g_last_wavefunction_gradient_breakdown.reset();
    const auto &mol = calc._molecule;
    const auto &basis = calc._shells;
    const std::size_t natoms = mol.natoms;
    // nb is the Cartesian basis-function count (sized off shells), which is what
    // schwarz_q, bf_shell, and the derivative integral blocks are indexed by —
    // even in spherical mode, where the densities themselves are lifted below.
    const std::size_t nb = basis.nbasis();

    // UHF densities (already without factor 2). In spherical mode these come
    // from SCF in the (2L+1)-per-shell basis; lift each spin block back to the
    // Cartesian basis (Cᵀ P_sph C) so the Cartesian derivative kernel indexing
    // (sp.A._index, sp.B._index) lines up. In Cartesian mode the lift is a copy.
    auto Pa_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.alpha.density);
    if (!Pa_lifted)
        return std::unexpected(Pa_lifted.error());
    auto Pb_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.beta.density);
    if (!Pb_lifted)
        return std::unexpected(Pb_lifted.error());
    const Eigen::MatrixXd P_a = std::move(*Pa_lifted);
    const Eigen::MatrixXd P_b = std::move(*Pb_lifted);
    const Eigen::MatrixXd P_t = P_a + P_b; // total density

    // Electron counts
    int n_elec = mol.total_nuclear_charge();
    n_elec -= mol.charge;
    const int n_unpaired = static_cast<int>(mol.multiplicity) - 1;
    const int n_alpha = (n_elec + n_unpaired) / 2;
    const int n_beta = (n_elec - n_unpaired) / 2;

    const Eigen::MatrixXd Ca_occ = calc._info._scf.alpha.mo_coefficients.leftCols(n_alpha);
    const Eigen::VectorXd ea = calc._info._scf.alpha.mo_energies.head(n_alpha);
    const Eigen::MatrixXd Cb_occ = calc._info._scf.beta.mo_coefficients.leftCols(n_beta);
    const Eigen::VectorXd eb = calc._info._scf.beta.mo_energies.head(n_beta);

    // Energy-weighted density (no factor 2 for UHF). Built from MOs in whichever
    // basis SCF used (spherical or Cartesian); lifted the same way as P_a/P_b.
    const Eigen::MatrixXd W_native = Ca_occ * ea.asDiagonal() * Ca_occ.transpose() + Cb_occ * eb.asDiagonal() * Cb_occ.transpose();
    auto W_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W_native);
    if (!W_lifted)
        return std::unexpected(W_lifted.error());
    const Eigen::MatrixXd W = std::move(*W_lifted);

    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(natoms, 3);

    auto shell_atom_res = build_shell_atom_map(calc);
    if (!shell_atom_res)
        return std::unexpected(shell_atom_res.error());
    const std::vector<int> shell_atom = std::move(*shell_atom_res);
    const auto &shells = basis._shells;
    const auto &bfs = basis._basis_functions;
    const std::size_t nshells = shells.size();
    const Eigen::MatrixXd schwarz_q = build_pair_schwarz_table(shell_pairs, nb);

    std::vector<int> bf_shell(nb, -1);
    for (std::size_t s = 0; s < nshells; ++s)
        for (std::size_t mu = 0; mu < nb; ++mu)
            if (bfs[mu]._shell == &shells[s])
                bf_shell[mu] = static_cast<int>(s);

    {
        auto one_e = HartreeFock::Gradient::one_electron_gradient(calc, shell_pairs, P_t, W);
        if (!one_e)
            return std::unexpected(one_e.error());
        grad += one_e->total();
    }

    // ── Term 3: ERI gradient ──────────────────────────────────────────────────
    // Γ_μνλσ = 2*P_t_μν*P_t_λσ - 2*P_a_μλ*P_a_νσ - 2*P_b_μλ*P_b_νσ
    auto gamma_fn = [&P_t, &P_a, &P_b](std::size_t ii, std::size_t jj,
                                       std::size_t kk, std::size_t ll) -> double
    {
        return 2.0 * P_t(ii, jj) * P_t(kk, ll) -
               2.0 * P_a(ii, kk) * P_a(jj, ll) -
               2.0 * P_b(ii, kk) * P_b(jj, ll);
    };

    if (calc._scf._ri_jk)
    {
        // RI-JK: the fitted operator's 2e term for the same Γ
        // (docs/RI_JK_ROUTINE.md steps 9-10).
        auto ri = HartreeFock::Correlation::RI::build_ri_scf_two_electron_gradient(
            calc, calc._info._scf.alpha.density, calc._info._scf.beta.density); // working basis
        if (!ri)
            return std::unexpected(ri.error());
        grad += *ri;
    }
    else
        accumulate_shell_pair_eri_gradient(
            calc, shell_pairs, shell_atom, bf_shell, schwarz_q, grad, gamma_fn);

    // ── Term 4: nuclear repulsion ─────────────────────────────────────────────
    for (std::size_t a = 0; a < natoms; ++a)
    {
        for (std::size_t b = 0; b < natoms; ++b)
        {
            if (a == b)
                continue;
            const double Za = mol.nuclear_charge(a);
            const double Zb = mol.nuclear_charge(b);
            const double dx = mol._standard(a, 0) - mol._standard(b, 0);
            const double dy = mol._standard(a, 1) - mol._standard(b, 1);
            const double dz = mol._standard(a, 2) - mol._standard(b, 2);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-24)
            {
                return std::unexpected(
                    std::format("Gradient: atoms {} and {} are coincident or too close for nuclear-repulsion differentiation",
                                static_cast<int>(a + 1),
                                static_cast<int>(b + 1)));
            }
            const double r3 = std::pow(r2, 1.5);
            grad(a, 0) -= Za * Zb * dx / r3;
            grad(a, 1) -= Za * Zb * dy / r3;
            grad(a, 2) -= Za * Zb * dz / r3;
        }
    }

    return grad;
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_rohf_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    // Clone of compute_uhf_gradient: every term (Hellmann-Feynman + Pulay, the
    // nucleus-position V term, the 2e ERI term, and Vnn) is identical because
    // ROHF supplies valid alpha/beta densities exactly like UHF. The one
    // difference is the energy-weighted density W — see the W block below.
    g_last_wavefunction_gradient_breakdown.reset();
    const auto &mol = calc._molecule;
    const auto &basis = calc._shells;
    const std::size_t natoms = mol.natoms;
    const std::size_t nb = basis.nbasis();

    auto Pa_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.alpha.density);
    if (!Pa_lifted)
        return std::unexpected(Pa_lifted.error());
    auto Pb_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, calc._info._scf.beta.density);
    if (!Pb_lifted)
        return std::unexpected(Pb_lifted.error());
    const Eigen::MatrixXd P_a = std::move(*Pa_lifted);
    const Eigen::MatrixXd P_b = std::move(*Pb_lifted);
    const Eigen::MatrixXd P_t = P_a + P_b;

    // ── ROHF energy-weighted density ─────────────────────────────────────────
    // W = Pa Fa Pa + Pb Fb Pb, built from the converged spin densities/Fock the
    // ROHF SCF persists into the alpha/beta channels. This replaces the UHF
    // W = Σ_i ε_i C_i C_iᵀ, which is only exact when the orbitals diagonalize
    // their own spin Fock — true for UHF, false for ROHF (its orbitals are
    // canonical for the effective Roothaan Fock, so Cᵀ Fa C is not diagonal).
    //
    // W is built in the SCF's own AO basis (spherical when _spherical) from the
    // stored matrices, then lifted ONCE — exactly like the RHF/UHF W. It must
    // NOT be assembled from separately-lifted factors: the lift Cᵀ(·)C is
    // Cᵀ M C with C the non-square (n_sph × n_cart) transform, so C Cᵀ ≠ I and
    // lift(Pa Fa Pa) ≠ lift(Pa) lift(Fa) lift(Pa). In Cartesian mode the lift is
    // the identity, so build-then-lift and lift-then-build coincide and this is
    // byte-identical to the pre-S1 form.
    const Eigen::MatrixXd W_native = build_rohf_energy_weighted_density(
        calc._info._scf.alpha.density, calc._info._scf.beta.density,
        calc._info._scf.alpha.fock, calc._info._scf.beta.fock);
    auto W_lifted = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W_native);
    if (!W_lifted)
        return std::unexpected(W_lifted.error());
    const Eigen::MatrixXd W = std::move(*W_lifted);

    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(natoms, 3);

    auto shell_atom_res = build_shell_atom_map(calc);
    if (!shell_atom_res)
        return std::unexpected(shell_atom_res.error());
    const std::vector<int> shell_atom = std::move(*shell_atom_res);
    const auto &shells = basis._shells;
    const auto &bfs = basis._basis_functions;
    const std::size_t nshells = shells.size();
    const Eigen::MatrixXd schwarz_q = build_pair_schwarz_table(shell_pairs, nb);

    std::vector<int> bf_shell(nb, -1);
    for (std::size_t s = 0; s < nshells; ++s)
        for (std::size_t mu = 0; mu < nb; ++mu)
            if (bfs[mu]._shell == &shells[s])
                bf_shell[mu] = static_cast<int>(s);

    {
        auto one_e = HartreeFock::Gradient::one_electron_gradient(calc, shell_pairs, P_t, W);
        if (!one_e)
            return std::unexpected(one_e.error());
        grad += one_e->total();
    }

    // ── Term 3: ERI gradient ──────────────────────────────────────────────────
    // Γ_μνλσ = 2*P_t_μν*P_t_λσ - 2*P_a_μλ*P_a_νσ - 2*P_b_μλ*P_b_νσ
    auto gamma_fn = [&P_t, &P_a, &P_b](std::size_t ii, std::size_t jj,
                                       std::size_t kk, std::size_t ll) -> double
    {
        return 2.0 * P_t(ii, jj) * P_t(kk, ll) -
               2.0 * P_a(ii, kk) * P_a(jj, ll) -
               2.0 * P_b(ii, kk) * P_b(jj, ll);
    };

    if (calc._scf._ri_jk)
    {
        // RI-JK: the fitted operator's 2e term for the same Γ
        // (docs/RI_JK_ROUTINE.md steps 9-10).
        auto ri = HartreeFock::Correlation::RI::build_ri_scf_two_electron_gradient(
            calc, calc._info._scf.alpha.density, calc._info._scf.beta.density); // working basis
        if (!ri)
            return std::unexpected(ri.error());
        grad += *ri;
    }
    else
        accumulate_shell_pair_eri_gradient(
            calc, shell_pairs, shell_atom, bf_shell, schwarz_q, grad, gamma_fn);

    // ── Term 4: nuclear repulsion ─────────────────────────────────────────────
    for (std::size_t a = 0; a < natoms; ++a)
    {
        for (std::size_t b = 0; b < natoms; ++b)
        {
            if (a == b)
                continue;
            const double Za = mol.nuclear_charge(a);
            const double Zb = mol.nuclear_charge(b);
            const double dx = mol._standard(a, 0) - mol._standard(b, 0);
            const double dy = mol._standard(a, 1) - mol._standard(b, 1);
            const double dz = mol._standard(a, 2) - mol._standard(b, 2);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-24)
            {
                return std::unexpected(
                    std::format("Gradient: atoms {} and {} are coincident or too close for nuclear-repulsion differentiation",
                                static_cast<int>(a + 1),
                                static_cast<int>(b + 1)));
            }
            const double r3 = std::pow(r2, 1.5);
            grad(a, 0) -= Za * Zb * dx / r3;
            grad(a, 1) -= Za * Zb * dy / r3;
            grad(a, 2) -= Za * Zb * dz / r3;
        }
    }

    return grad;
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_uks_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const ExchangeGradientKernel &exchange_kernel,
    bool with_breakdown)
{
    g_last_wavefunction_gradient_breakdown.reset();
    const auto &mol = calc._molecule;
    const auto &basis = calc._shells;
    const std::size_t natoms = mol.natoms;
    const std::size_t nb = basis.nbasis();

    auto Pa_lifted = HartreeFock::BasisFunctions::to_cartesian(basis, calc._info._scf.alpha.density);
    auto Pb_lifted = HartreeFock::BasisFunctions::to_cartesian(basis, calc._info._scf.beta.density);
    if (!Pa_lifted || !Pb_lifted)
        return std::unexpected("UKS gradient: " + (!Pa_lifted ? Pa_lifted.error() : Pb_lifted.error()));
    const Eigen::MatrixXd &P_a = *Pa_lifted;
    const Eigen::MatrixXd &P_b = *Pb_lifted;
    const Eigen::MatrixXd P_t = P_a + P_b;

    int n_elec = mol.total_nuclear_charge();
    n_elec -= mol.charge;
    const int n_unpaired = static_cast<int>(mol.multiplicity) - 1;
    const int n_alpha = (n_elec + n_unpaired) / 2;
    const int n_beta = (n_elec - n_unpaired) / 2;

    const Eigen::MatrixXd Ca_occ = calc._info._scf.alpha.mo_coefficients.leftCols(n_alpha);
    const Eigen::VectorXd ea = calc._info._scf.alpha.mo_energies.head(n_alpha);
    const Eigen::MatrixXd Cb_occ = calc._info._scf.beta.mo_coefficients.leftCols(n_beta);
    const Eigen::VectorXd eb = calc._info._scf.beta.mo_energies.head(n_beta);

    auto W_lifted = HartreeFock::BasisFunctions::to_cartesian(
        basis, Ca_occ * ea.asDiagonal() * Ca_occ.transpose() + Cb_occ * eb.asDiagonal() * Cb_occ.transpose());
    if (!W_lifted)
        return std::unexpected("UKS gradient: " + W_lifted.error());
    const Eigen::MatrixXd &W = *W_lifted;

    Eigen::MatrixXd core_pulay = Eigen::MatrixXd::Zero(natoms, 3);
    Eigen::MatrixXd two_electron = Eigen::MatrixXd::Zero(natoms, 3);

    auto shell_atom_res = build_shell_atom_map(calc);
    if (!shell_atom_res)
        return std::unexpected(shell_atom_res.error());
    const std::vector<int> shell_atom = std::move(*shell_atom_res);
    const auto &shells = basis._shells;
    const auto &bfs = basis._basis_functions;
    const std::size_t nshells = shells.size();
    const Eigen::MatrixXd schwarz_q = build_pair_schwarz_table(shell_pairs, nb);

    std::vector<int> bf_shell(nb, -1);
    for (std::size_t s = 0; s < nshells; ++s)
        for (std::size_t mu = 0; mu < nb; ++mu)
            if (bfs[mu]._shell == &shells[s])
                bf_shell[mu] = static_cast<int>(s);

    {
        auto one_e = HartreeFock::Gradient::one_electron_gradient(calc, shell_pairs, P_t, W);
        if (!one_e)
            return std::unexpected(one_e.error());
        core_pulay += one_e->total();
    }

    const double cx_total =
        exchange_kernel.full_range_exchange_coefficient +
        exchange_kernel.short_range_exchange_coefficient;
    // UKS follows the UHF partitioning: Coulomb sees the total density, while
    // exchange remains same-spin and is scaled by the hybrid/range-separated
    // exchange coefficients.
    auto gamma_fn = [&P_t, &P_a, &P_b, cx_total](std::size_t ii, std::size_t jj,
                                                 std::size_t kk, std::size_t ll) -> double
    {
        return 2.0 * P_t(ii, jj) * P_t(kk, ll) -
               cx_total * (2.0 * P_a(ii, kk) * P_a(jj, ll) + 2.0 * P_b(ii, kk) * P_b(jj, ll));
    };
    if (calc._scf._ri_jk)
    {
        // RI-JK: the fitted operator's 2e term for the same Gamma, each
        // exchange term in its own fit (docs/RI_JK_ROUTINE.md steps 15, 17).
        auto ri = HartreeFock::Correlation::RI::build_ri_scf_two_electron_gradient(
            calc, calc._info._scf.alpha.density, calc._info._scf.beta.density, // working basis
            HartreeFock::Correlation::RI::ri_exchange_terms(
                exchange_kernel.full_range_exchange_coefficient,
                exchange_kernel.short_range_exchange_coefficient, exchange_kernel.range_separation_omega));
        if (!ri)
            return std::unexpected(ri.error());
        two_electron = *ri;
    }
    else
        accumulate_shell_pair_eri_gradient(
            calc,
            shell_pairs,
            shell_atom,
            bf_shell,
            schwarz_q,
            two_electron,
            gamma_fn);

    Eigen::MatrixXd exchange_long_range_correction =
        Eigen::MatrixXd::Zero(natoms, 3);

    const double cx_short = exchange_kernel.short_range_exchange_coefficient;
    if (std::abs(cx_short) > 1.0e-14 && !calc._scf._ri_jk) // RI: in its own fit above
    {
        auto long_range_gamma = [&P_a, &P_b, cx_short](std::size_t ii, std::size_t jj,
                                                       std::size_t kk, std::size_t ll) -> double
        {
            return cx_short *
                   (2.0 * P_a(ii, kk) * P_a(jj, ll) + 2.0 * P_b(ii, kk) * P_b(jj, ll));
        };
        accumulate_shell_pair_eri_gradient(
            calc,
            shell_pairs,
            shell_atom,
            bf_shell,
            schwarz_q,
            exchange_long_range_correction,
            long_range_gamma,
            HartreeFock::ERIKernel::LongRange,
            exchange_kernel.range_separation_omega);
        two_electron += exchange_long_range_correction;
    }

    const Eigen::MatrixXd nuclear_repulsion = compute_nuclear_repulsion_gradient(calc);
    Eigen::MatrixXd grad = core_pulay + two_electron + nuclear_repulsion;

    // The Coulomb/exchange split costs a second full derivative sweep and only
    // feeds the DFT gradient debug report.
    if (with_breakdown)
    {
        auto coulomb_gamma = [&P_t](std::size_t ii, std::size_t jj,
                                    std::size_t kk, std::size_t ll) -> double
        {
            return 2.0 * P_t(ii, jj) * P_t(kk, ll);
        };
        auto coulomb_two_electron = two_electron_gradient(
            calc,
            shell_pairs,
            coulomb_gamma);
        if (!coulomb_two_electron)
            return std::unexpected(coulomb_two_electron.error());
        const Eigen::MatrixXd exchange_two_electron = two_electron - *coulomb_two_electron;
        g_last_wavefunction_gradient_breakdown =
            WavefunctionGradientBreakdown{
                .core_pulay = core_pulay,
                .coulomb_two_electron = *coulomb_two_electron,
                .exchange_full_range = exchange_two_electron - exchange_long_range_correction,
                .exchange_long_range_correction = exchange_long_range_correction,
                .exchange_two_electron = exchange_two_electron,
                .two_electron = two_electron,
                .nuclear_repulsion = nuclear_repulsion,
                .total = grad};
    }
    return grad;
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_rmp2_gradient(
    HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    if (calc._correlation != HartreeFock::PostHF::RMP2)
        return std::unexpected(std::string("RMP2 gradient requested without correlation = RMP2"));
    if (calc._scf._scf != HartreeFock::SCFType::RHF || calc._info._scf.is_uhf)
        return std::unexpected(std::string("RMP2 gradient requires an RHF reference"));

    auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calc, shell_pairs, calc._mp2);
    if (!mp2_res)
        return std::unexpected(std::string("RMP2 gradient MP2 kernel failed: ") + mp2_res.error());
    auto grad_res = HartreeFock::Correlation::build_rmp2_gradient_intermediates(calc, shell_pairs, *mp2_res);
    if (!grad_res)
        return std::unexpected(std::string("RMP2 gradient build failed: ") + grad_res.error());
    return grad_res->electronic_gradient + compute_nuclear_repulsion_gradient(calc);
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::compute_ump2_gradient(
    HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    if (calc._correlation != HartreeFock::PostHF::UMP2)
        return std::unexpected(std::string("UMP2 gradient requested without correlation = UMP2"));
    if (calc._scf._scf != HartreeFock::SCFType::UHF || !calc._info._scf.is_uhf)
        return std::unexpected(std::string("UMP2 gradient requires a UHF reference"));

    auto mp2_res = HartreeFock::Correlation::ump2_kernel(calc, shell_pairs, calc._mp2);
    if (!mp2_res)
        return std::unexpected(std::string("UMP2 gradient MP2 kernel failed: ") + mp2_res.error());
    auto grad_res = HartreeFock::Correlation::build_ump2_gradient_intermediates(calc, shell_pairs, *mp2_res);
    if (!grad_res)
        return std::unexpected(std::string("UMP2 gradient build failed: ") + grad_res.error());
    return grad_res->electronic_gradient + compute_nuclear_repulsion_gradient(calc);
}

std::expected<Eigen::MatrixXd, std::string> HartreeFock::Gradient::pcm_gradient(
    const HartreeFock::Calculator &calc,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const HartreeFock::Solvation::PCMState *pcm)
{
    const auto natoms = static_cast<Eigen::Index>(calc._molecule.natoms);
    if (!pcm || !pcm->enabled())
        return Eigen::MatrixXd::Zero(natoms, 3);

    const Eigen::MatrixXd density = HartreeFock::Solvation::pcm_total_density(calc);
    auto field = HartreeFock::Solvation::evaluate_pcm_reaction_field(calc, shell_pairs, *pcm, density);
    if (!field)
        return std::unexpected("PCM gradient: " + field.error());
    const Eigen::VectorXd &q = field->apparent_charges;

    auto ao_atom = detail::build_ao_atom_map(calc);
    if (!ao_atom)
        return std::unexpected(ao_atom.error());
    const auto t0 = std::chrono::steady_clock::now();
    auto qv = HartreeFock::Solvation::pcm_grad_qv(calc, shell_pairs, *pcm, density, q, *ao_atom);
    if (!qv)
        return std::unexpected(qv.error());
    const auto t1 = std::chrono::steady_clock::now();
    const Eigen::MatrixXd nuc = HartreeFock::Solvation::pcm_grad_nuc(calc._molecule, *pcm, q);
    const auto t2 = std::chrono::steady_clock::now();
    const Eigen::MatrixXd solver = HartreeFock::Solvation::pcm_grad_solver(calc._molecule, *pcm, q);
    const auto t3 = std::chrono::steady_clock::now();

    if (calc._output._verbosity >= HartreeFock::Verbosity::Verbose)
    {
        const auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "PCM Gradient Timing :",
            std::format("grad_qv {:.3f} s, grad_nuc {:.3f} s, grad_solver {:.3f} s",
                        sec(t0, t1), sec(t1, t2), sec(t2, t3)));
        const auto print = [&](const char *label, const Eigen::MatrixXd &g)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::string("PCM Gradient ") + label + " :", "");
            for (Eigen::Index a = 0; a < natoms; ++a)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                             std::format("  Atom {:3d}: {:16.10f}  {:16.10f}  {:16.10f}",
                                                         static_cast<int>(a + 1), g(a, 0), g(a, 1), g(a, 2)));
        };
        print("grad_nuc", nuc);
        print("grad_qv", *qv);
        print("grad_solver", solver);
    }
    return Eigen::MatrixXd(nuc + *qv + solver);
}
