// ─────────────────────────────────────────────────────────────────────────────
// C-PCM implementation. See pcm.h for the physics summary.
//
// Two entry points:
//   build_pcm_state            — one-shot cavity + density-independent setup
//   evaluate_pcm_reaction_field — per-SCF-iteration density-dependent solve
//
// Everything that depends only on the geometry (tesserae, the LDLT factor of
// the influence matrix, the nuclear potential at the surface) is built once
// in build_pcm_state. Each SCF iteration then does:
//   1. one fused sweep for the electronic potential at every tessera,
//   2. one back-substitution with the stored factor,
//   3. one attraction build over all the tessera charges for V_rxn.
// No per-tessera AO matrix is stored: memory is O(n_tess^2), not
// O(n_tess * nbasis^2), at the cost of two integral sweeps per iteration
// (as PySCF does).
// ─────────────────────────────────────────────────────────────────────────────

#include "pcm.h"

#include <chrono>
#include <cmath>
#include <format>
#include <map>
#include <numbers>

#include <Eigen/Cholesky>

#include "basis/spherical.h"
#include "base/angular.h"
#include "integrals/base.h"
#include "io/logging.h"
#include "lookup/elements.h"

namespace
{
    // zeta_N of the SWIG Gaussian width xi_i = zeta_N / (R sqrt(w_i)), per
    // Lebedev size (York and Karplus, J. Phys. Chem. A 103, 11060 (1999),
    // Table 1, as tabulated in PySCF solvent/pcm.py). A Lebedev size missing
    // here (74, 230, 266) has no published zeta and is rejected.
    const std::map<int, double> SWIG_ZETA = {
        {6, 4.84566077868}, {14, 4.86458714334}, {26, 4.85478226219},
        {38, 4.90105812685}, {50, 4.89250673295}, {86, 4.89741372580},
        {110, 4.90101060987}, {146, 4.89825187392}, {170, 4.90685517725},
        {194, 4.90337644248}, {302, 4.90498088169}, {350, 4.86879474832},
        {434, 4.90567349080}, {590, 4.90624071359}, {770, 4.90656435779},
        {974, 4.90685167998}, {1202, 4.90704098216}, {1454, 4.90721023869},
        {1730, 4.90733270691}, {2030, 4.90744499142}, {2354, 4.90753082825},
        {2702, 4.90760972766}, {3074, 4.90767282394}, {3470, 4.90773141371},
        {3890, 4.90777965981}, {4334, 4.90782469526}, {4802, 4.90749125553},
        {5294, 4.90762073452}, {5810, 4.90792902522}};

    // Smoothstep h(x) = x^3 (10 - 15x + 6x^2), clamped to [0, 1]
    // (Lange and Herbert, J. Chem. Phys. 133, 244111 (2010), Eq. 3.19).
    double switch_h(double x)
    {
        if (x <= 0.0)
            return 0.0;
        if (x >= 1.0)
            return 1.0;
        return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);
    }

    // h'(x) = 30 x^2 (1 - x)^2 inside (0, 1), zero outside.
    double switch_dh(double x)
    {
        if (x <= 0.0 || x >= 1.0)
            return 0.0;
        return 30.0 * x * x * (1.0 - x) * (1.0 - x);
    }

    // d/dr [erf(xi r) / r], the radial derivative of the Gaussian-charge
    // Coulomb kernel.
    double erf_kernel_dr(double xi, double r)
    {
        return 2.0 * xi / std::sqrt(std::numbers::pi) * std::exp(-xi * xi * r * r) / r -
               std::erf(xi * r) / (r * r);
    }
} // namespace

// One-shot cavity + density-independent precomputation. After this returns,
// PCMState contains everything the per-iteration evaluator needs.
//
// SWIG discretization (Lange and Herbert 2010), the scheme PySCF's C-PCM uses
// by default, so the two agree tightly:
//   - each atom J carries a sphere of radius R_J = cavity_scale * R_J^vdW
//     (modified Bondi: Bondi with H = 1.1 A), sampled by an N-point Lebedev
//     grid with weights w_i (sum 4 pi);
//   - a point i on atom A's sphere is faded out as it is buried in another
//     sphere J by F_i = prod_{J != A} h((r_iJ - R_in,J) / R_sw,J), with
//     R_sw = R sqrt(14/N), alpha = 1/2 + R/R_sw - sqrt((R/R_sw)^2 - 1/28),
//     R_in = R - alpha R_sw. F is smooth in the geometry, so tesserae fade
//     in and out instead of appearing and vanishing;
//   - each tessera carries a normalized Gaussian charge of width
//     xi_i = zeta_N / (R sqrt(w_i)), which makes every Coulomb element finite
//     (erf(xi_ij r)/r between tesserae, erf(xi r)/r against the solute).
// The self term S_ii = xi_i sqrt(2/pi) / F_i diverges as F_i -> 0, so a
// fading tessera's charge goes smoothly to zero.
std::expected<HartreeFock::Solvation::PCMState, std::string>
HartreeFock::Solvation::build_pcm_state(const HartreeFock::Calculator &calculator)
{
    PCMState state;
    // Solvation off → return an "enabled() == false" state. Callers can pass
    // this around freely; evaluate_pcm_reaction_field short-circuits to a zero
    // operator.
    if (calculator._solvation._model == HartreeFock::SolvationModel::None)
        return state;
    const auto t_setup = std::chrono::steady_clock::now();

    const int ngrid = calculator._solvation._surface_points_per_atom;
    const auto zeta = SWIG_ZETA.find(ngrid);
    if (zeta == SWIG_ZETA.end())
        return std::unexpected(std::format(
            "PCM surface_points_per_atom {} is not a supported Lebedev size "
            "(6, 14, 26, 38, 50, 86, 110, 146, 170, 194, 302, 350, 434, 590, ...)",
            ngrid));
    const auto lebedev = HartreeFock::Lebedev::MakeLebedevGrid(ngrid);
    if (!lebedev)
        return std::unexpected("PCM cavity setup failed: " + lebedev.error());

    const auto &molecule = calculator._molecule;
    const std::size_t natoms = molecule.natoms;

    std::vector<double> radius(natoms), r_sw(natoms), r_in(natoms);
    for (std::size_t atom = 0; atom < natoms; ++atom)
    {
        const auto element = element_from_z(static_cast<std::uint64_t>(
            molecule.atomic_numbers(static_cast<Eigen::Index>(atom))));
        if (!element)
            return std::unexpected("PCM cavity setup failed: " + element.error());

        // Modified Bondi: H is 1.1 A for continuum cavities (Rowland and
        // Taylor), not the 1.2 A of the general vdW table.
        const double vdw = element->Z == 1 ? 1.1 : element->radius;
        radius[atom] = calculator._solvation._cavity_scale * vdw * ANGSTROM_TO_BOHR;
        r_sw[atom] = radius[atom] * std::sqrt(14.0 / ngrid);
        const double ratio = radius[atom] / r_sw[atom];
        r_in[atom] = radius[atom] - (0.5 + ratio - std::sqrt(ratio * ratio - 1.0 / 28.0)) * r_sw[atom];
    }

    for (std::size_t atom = 0; atom < natoms; ++atom)
    {
        const Eigen::Vector3d center = molecule._standard.row(static_cast<Eigen::Index>(atom));
        for (Eigen::Index g = 0; g < lebedev->rows(); ++g)
        {
            const Eigen::Vector3d direction = lebedev->row(g).head<3>().transpose();
            const double weight = (*lebedev)(g, 3);
            const Eigen::Vector3d point = center + radius[atom] * direction;

            double switching = 1.0;
            for (std::size_t other = 0; other < natoms && switching > 0.0; ++other)
            {
                if (other == atom)
                    continue;
                const Eigen::Vector3d other_center = molecule._standard.row(static_cast<Eigen::Index>(other));
                double x = ((point - other_center).norm() - r_in[other]) / r_sw[other];
                if (x < 1e-8) // PySCF's cutoff, kept so both prune the same points
                    x = 0.0;
                switching *= switch_h(x);
            }

            // Same pruning threshold as PySCF: a tessera whose weight has
            // faded below 1e-16 contributes nothing but a near-singular row.
            if (weight * switching <= 1e-16)
                continue;

            state.surface_points.push_back(PCMSurfacePoint{
                .position = point,
                .area = weight * radius[atom] * radius[atom] * switching,
                .exponent = zeta->second / (radius[atom] * std::sqrt(weight)),
                .switching = switching,
                .atom_index = atom});
        }
    }

    if (state.surface_points.empty())
        return std::unexpected("PCM cavity generation failed: all surface points were buried");

    // ── Density-independent precomputation ───────────────────────────────────
    // For each tessera i:
    //   - phi_nuc_i = sum_A Z_A erf(xi_i r_iA) / r_iA
    //   - S_ij = erf(xi_ij r_ij) / r_ij, xi_ij = xi_i xi_j / sqrt(xi_i^2 + xi_j^2);
    //     S_ii = xi_i sqrt(2/pi) / F_i, factored once here.
    // No AO integrals: the electronic potential and V_rxn are fused sweeps in
    // evaluate_pcm_reaction_field, so nothing n_tess x nbasis^2 is stored.
    const Eigen::Index npoints = static_cast<Eigen::Index>(state.surface_points.size());
    state.nuclear_potential = Eigen::VectorXd::Zero(npoints);
    state.switch_inner = std::move(r_in);
    state.switch_width = std::move(r_sw);

    for (Eigen::Index i = 0; i < npoints; ++i)
    {
        const auto &site = state.surface_points[static_cast<std::size_t>(i)];
        for (std::size_t atom = 0; atom < natoms; ++atom)
        {
            const Eigen::Vector3d nucleus = molecule._standard.row(static_cast<Eigen::Index>(atom));
            const double distance = (site.position - nucleus).norm();
            state.nuclear_potential(i) +=
                molecule.nuclear_charge(atom) * std::erf(site.exponent * distance) / distance;
        }
    }

    const Eigen::MatrixXd influence = pcm_influence_matrix(state.surface_points);
    const auto t_factor = std::chrono::steady_clock::now();
    state.influence_factor.compute(influence);
    if (state.influence_factor.info() != Eigen::Success)
        return std::unexpected("PCM surface linear system factorization failed");
    if (calculator._output._verbosity >= HartreeFock::Verbosity::Verbose)
    {
        const auto t_end = std::chrono::steady_clock::now();
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "PCM Setup Timing :",
            std::format("cavity + S {:.3f} s, LDLT {:.3f} s",
                        std::chrono::duration<double>(t_factor - t_setup).count(),
                        std::chrono::duration<double>(t_end - t_factor).count()));
    }

    // C-PCM: f(eps) = (eps - 1) / eps (Barone and Cossi 1998; PySCF's
    // 'C-PCM'). Klamt's COSMO uses (eps - 1) / (eps + 1/2); this code used
    // that factor under the C-PCM name until the SWIG cavity landed.
    const double epsilon = calculator._solvation._dielectric;
    state.dielectric_factor = (epsilon - 1.0) / epsilon;

    HartreeFock::Logger::logging(
        HartreeFock::LogLevel::Info,
        "PCM :",
        std::format(
            "C-PCM (SWIG) cavity with {} surface points, epsilon = {:.4f}, scale = {:.3f}",
            state.surface_points.size(),
            epsilon,
            calculator._solvation._cavity_scale));
    if (!calculator._solvation._solvent.empty())
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "PCM Solvent :",
            calculator._solvation._solvent);
    }
    HartreeFock::Logger::blank();

    return state;
}

// Per-SCF-iteration density-dependent step. Called from run_rhf, run_uhf, and
// the KS-DFT driver inside the SCF loop. The total_density argument is the
// AO-basis density that drives the electronic potential — for UHF/UKS this
// must be P_alpha + P_beta (the spin densities cancel in the reaction field
// because V_rxn is built from the total electron density, not the spin density).
std::expected<HartreeFock::Solvation::PCMResult, std::string>
HartreeFock::Solvation::evaluate_pcm_reaction_field(
    const HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const PCMState &state,
    const Eigen::MatrixXd &total_density)
{
    PCMResult result;
    // The density arrives and V_rxn leaves in the SCF's working basis; the
    // integrals run in Cartesian. Both lifts are the identity in Cartesian mode.
    const auto nbasis = calculator._shells.nbasis();
    // Solvation off → hand back a zero reaction field so the caller can
    // unconditionally do F = F_gas + V_rxn without branching.
    if (!state.enabled())
    {
        const auto nwork = static_cast<Eigen::Index>(calculator.working_nbasis());
        result.reaction_potential = Eigen::MatrixXd::Zero(nwork, nwork);
        return result;
    }
    auto cart_density = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, total_density);
    if (!cart_density)
        return std::unexpected("PCM density lift failed: " + cart_density.error());

    std::vector<Eigen::Vector3d> positions;
    std::vector<double> exponents;
    positions.reserve(state.surface_points.size());
    exponents.reserve(state.surface_points.size());
    for (const auto &site : state.surface_points)
    {
        positions.push_back(site.position);
        exponents.push_back(site.exponent * site.exponent);
    }

    const auto t0 = std::chrono::steady_clock::now();
    // ── 1. phi_tot at each tessera = phi_nuc - P : <mu| erf(xi r)/r |nu> ─────
    // One fused sweep over the shell pairs, parallel over tesserae. It returns
    // the positive contraction; the electron's charge is applied here.
    result.total_potential =
        state.nuclear_potential -
        HartreeFock::ObaraSaika::_compute_electronic_potential(
            shell_pairs, *cart_density, positions, &exponents);

    const auto t1 = std::chrono::steady_clock::now();
    // ── 2. Solve S q = -f(eps) phi_tot with the factor from build_pcm_state ──
    result.apparent_charges =
        state.influence_factor.solve(-state.dielectric_factor * result.total_potential);
    if (state.influence_factor.info() != Eigen::Success)
        return std::unexpected("PCM surface linear system solve failed");

    const auto t2 = std::chrono::steady_clock::now();
    // ── 3. V_rxn_munu = -sum_i q_i <mu| erf(xi_i r)/r |nu> ───────────────────
    // One attraction build over all the Gaussian charges: the operator that
    // feeds the dielectric polarization back into the Fock / KS matrix.
    std::vector<HartreeFock::ExternalCharge> charges;
    charges.reserve(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i)
        charges.push_back(HartreeFock::ExternalCharge{
            .position = positions[i],
            .charge = result.apparent_charges(static_cast<Eigen::Index>(i)),
            .exponent = exponents[i]});
    auto working_potential = HartreeFock::BasisFunctions::to_working(
        calculator._shells,
        _compute_external_charge_attraction(
            shell_pairs, nbasis, charges, calculator._integral._engine, nullptr));
    if (!working_potential)
        return std::unexpected("PCM reaction-field transform failed: " + working_potential.error());
    result.reaction_potential = std::move(*working_potential);
    if (calculator._output._verbosity >= HartreeFock::Verbosity::Verbose)
    {
        const auto t3 = std::chrono::steady_clock::now();
        const auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "PCM Timing :",
            std::format("phi_el {:.3f} s, solve {:.3f} s, V_rxn {:.3f} s",
                        sec(t0, t1), sec(t1, t2), sec(t2, t3)));
    }

    // ── 4. Solvation energy contribution G_rxn = (1/2) q . phi_tot ───────────
    // The 1/2 is what prevents double counting when V_rxn is also added to F:
    // tr[P V_rxn] = q . phi_el (twice the electronic interaction with the
    // surface), so adding the full q . phi_tot to E would over-count. The
    // factor of 1/2 makes the total energy stationary at convergence.
    result.solvation_energy = 0.5 * result.apparent_charges.dot(result.total_potential);
    return result;
}

Eigen::MatrixXd HartreeFock::Solvation::pcm_influence_matrix(const std::vector<PCMSurfacePoint> &points)
{
    const Eigen::Index n = static_cast<Eigen::Index>(points.size());
    Eigen::MatrixXd influence(n, n);
    const double sqrt_2_pi = std::sqrt(2.0 / std::numbers::pi);
#pragma omp parallel for schedule(dynamic, 16)
    for (Eigen::Index i = 0; i < n; ++i)
    {
        const auto &site = points[static_cast<std::size_t>(i)];
        const double ei = site.exponent;
        const double ei2 = ei * ei;
        influence(i, i) = ei * sqrt_2_pi / site.switching;
        for (Eigen::Index j = 0; j < i; ++j)
        {
            const auto &other = points[static_cast<std::size_t>(j)];
            const double ej = other.exponent;
            const double xi_ij = (ei * ej) / std::sqrt(ei2 + ej * ej);
            const double distance = (site.position - other.position).norm();
            influence(i, j) = influence(j, i) = std::erf(xi_ij * distance) / distance;
        }
    }
    return influence;
}

// q . dphi_nuc. phi_nuc_i depends on r = s_i - R_J only; s_i moves with its
// owning atom A, so each (i, J) term adds k'(r) r_hat to A and subtracts it
// from J (the J = A term cancels, as it must: that distance is the radius).
Eigen::MatrixXd HartreeFock::Solvation::pcm_grad_nuc(const HartreeFock::Molecule &molecule,
                                                     const PCMState &state, const Eigen::VectorXd &q)
{
    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(molecule.natoms), 3);
    for (std::size_t i = 0; i < state.surface_points.size(); ++i)
    {
        const auto &site = state.surface_points[i];
        const double qi = q(static_cast<Eigen::Index>(i));
        for (std::size_t atom = 0; atom < molecule.natoms; ++atom)
        {
            if (atom == site.atom_index)
                continue;
            const Eigen::Vector3d d =
                site.position - molecule._standard.row(static_cast<Eigen::Index>(atom)).transpose();
            const double r = d.norm();
            const Eigen::RowVector3d v =
                (qi * molecule.nuclear_charge(atom) * erf_kernel_dr(site.exponent, r) / r) * d.transpose();
            grad.row(static_cast<Eigen::Index>(site.atom_index)) += v;
            grad.row(static_cast<Eigen::Index>(atom)) -= v;
        }
    }
    return grad;
}

// q^T dS q / (2 f).
//   off-diagonal: S_ij = k(|s_i - s_j|), both orderings, so 2 q_i q_j k' r_hat
//     onto A_i and off A_j;
//   diagonal: S_ii = xi_i sqrt(2/pi) / F_i, F_i = prod_{J != A} h(x_iJ),
//     x_iJ = (|s_i - R_J| - R_in,J) / R_sw,J, so
//     dS_ii = -S_ii sum_J (h'(x)/h(x)) dx_iJ, dx_iJ = +-r_hat / R_sw,J on A / J.
//     Every kept tessera has h(x_iJ) > 0 for all J (else F_i = 0 and it was
//     pruned), so the division is safe.
// ponytail: serial O(n_tess^2) pair loop (~2.3M erf/exp on naphthalene, once
// per gradient); thread it with fixed-order per-thread partials if it shows up.
Eigen::MatrixXd HartreeFock::Solvation::pcm_grad_solver(const HartreeFock::Molecule &molecule,
                                                        const PCMState &state, const Eigen::VectorXd &q)
{
    const auto &pts = state.surface_points;
    const std::size_t npts = pts.size();
    const Eigen::Index natoms = static_cast<Eigen::Index>(molecule.natoms);
    const double sqrt_2_pi = std::sqrt(2.0 / std::numbers::pi);
    constexpr std::size_t nbins = 16;
    std::vector<Eigen::MatrixXd> bins(nbins, Eigen::MatrixXd::Zero(natoms, 3));
    const std::size_t chunk = (npts + nbins - 1) / nbins;

#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t bin = 0; bin < nbins; ++bin)
    {
        Eigen::MatrixXd &grad = bins[bin];
        const std::size_t i_begin = bin * chunk;
        const std::size_t i_end = std::min(npts, i_begin + chunk);
        for (std::size_t i = i_begin; i < i_end; ++i)
        {
            const double qi = q(static_cast<Eigen::Index>(i));
            const auto Ai = static_cast<Eigen::Index>(pts[i].atom_index);
            const double ei = pts[i].exponent;
            const double ei2 = ei * ei;
            for (std::size_t j = 0; j < i; ++j)
            {
                const auto Aj = static_cast<Eigen::Index>(pts[j].atom_index);
                if (Ai == Aj)
                    continue; // same sphere: the distance is rigid
                const double ej = pts[j].exponent;
                const double xi_ij = (ei * ej) / std::sqrt(ei2 + ej * ej);
                const Eigen::Vector3d d = pts[i].position - pts[j].position;
                const double r = d.norm();
                const Eigen::RowVector3d v =
                    (2.0 * qi * q(static_cast<Eigen::Index>(j)) * erf_kernel_dr(xi_ij, r) / r) * d.transpose();
                grad.row(Ai) += v;
                grad.row(Aj) -= v;
            }

            const double s_ii = ei * sqrt_2_pi / pts[i].switching;
            for (std::size_t atom = 0; atom < molecule.natoms; ++atom)
            {
                if (atom == pts[i].atom_index)
                    continue;
                const Eigen::Vector3d d =
                    pts[i].position - molecule._standard.row(static_cast<Eigen::Index>(atom)).transpose();
                const double r = d.norm();
                const double x = (r - state.switch_inner[atom]) / state.switch_width[atom];
                const double dh = switch_dh(x);
                if (dh == 0.0)
                    continue;
                const Eigen::RowVector3d v =
                    (-qi * qi * s_ii * dh / switch_h(x) / (state.switch_width[atom] * r)) * d.transpose();
                grad.row(Ai) += v;
                grad.row(static_cast<Eigen::Index>(atom)) -= v;
            }
        }
    }
    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(natoms, 3);
    for (std::size_t bin = 0; bin < nbins; ++bin)
        grad += bins[bin];
    return grad / (2.0 * state.dielectric_factor);
}

// q . dphi_el at fixed density and charges: phi_el,k = -P : V^k, so this is
// -dE/dR of sum_k q_k (P : V^k) from the shell-block kernel, with the
// working-basis density lifted to Cartesian as in evaluate_pcm_reaction_field.
std::expected<Eigen::MatrixXd, std::string> HartreeFock::Solvation::pcm_grad_qv(
    const HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs,
    const PCMState &state,
    const Eigen::MatrixXd &total_density,
    const Eigen::VectorXd &q,
    const std::vector<int> &ao_atom)
{
    auto cart_density = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, total_density);
    if (!cart_density)
        return std::unexpected("PCM gradient density lift failed: " + cart_density.error());

    std::vector<Eigen::Vector3d> positions;
    std::vector<double> exponents;
    std::vector<std::size_t> owners;
    for (const auto &site : state.surface_points)
    {
        positions.push_back(site.position);
        exponents.push_back(site.exponent * site.exponent);
        owners.push_back(site.atom_index);
    }
    auto grad = HartreeFock::ObaraSaika::_compute_electronic_potential_gradient(
        shell_pairs, *cart_density, positions, &exponents, q, owners, ao_atom,
        calculator._molecule.natoms);
    if (!grad)
        return std::unexpected("PCM gradient: " + grad.error());
    return Eigen::MatrixXd(-*grad);
}

Eigen::MatrixXd HartreeFock::Solvation::pcm_total_density(const HartreeFock::Calculator &calculator)
{
    Eigen::MatrixXd density = calculator._info._scf.alpha.density;
    if (calculator._scf._scf != HartreeFock::SCFType::RHF &&
        calculator._info._scf.beta.density.rows() == density.rows())
        density += calculator._info._scf.beta.density;
    return density;
}
