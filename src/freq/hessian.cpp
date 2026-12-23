#include "hessian.h"

#include <cmath>
#include <numeric>
#include <numbers>
#include <expected>
#include <format>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include "base/tables.h"
#include "base/mpi_env.h"
#include "base/types.h"
#include "basis/basis.h"
#include "gradient/gradient.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "lookup/elements.h"
#include "opt/geomopt.h"
#include "integrals/multipole.h"
#include "populations/polarizability.h"
#include "scf/scf.h"
#include "scf/working_state.h"
#include "solvation/pcm.h"
#include "symmetry/integral_symmetry.h"
#include "symmetry/vibrational_symmetry.h"

// ─── Physical constants ────────────────────────────────────────────────────────
//
// HESSIAN_TO_WAVENUMBER: sqrt(Eₕ / (amu · a₀²)) → cm⁻¹
//   = sqrt(Eₕ/amu) / a₀ / (100 · 2π·c)
//   Numerical value matches the Python planck reference (5140.487).
//
// CM_INV_TO_HARTREE: 1 cm⁻¹ in Hartree = hc / (Eₕ · 100 m)
static constexpr double HESSIAN_TO_WAVENUMBER = 5140.487;
static constexpr double CM_INV_TO_HARTREE = 4.5563352527e-6;

// ─── Eckart translation+rotation basis ───────────────────────────────────────
//
// Builds an orthonormal basis for the translation+rotation subspace
// (6 vectors for non-linear, 5 for linear) following the Eckart conditions.
// Uses SVD to discard any near-zero singular values that arise for linear
// molecules (where one rotation is degenerate).
//
// Returns Q (3N × n_tr) with orthonormal columns.

static Eigen::MatrixXd _eckart_basis(const HartreeFock::Calculator &calc)
{
    const std::size_t N = calc._molecule.natoms;
    const int n3 = static_cast<int>(3 * N);

    // Masses and sqrt-masses
    Eigen::VectorXd m(N), sq(N);
    for (std::size_t a = 0; a < N; ++a)
    {
        m[a] = calc._molecule.atomic_masses[a];
        sq[a] = std::sqrt(m[a]);
    }

    // Centre of mass (Bohr)
    const double M_tot = m.sum();
    Eigen::Vector3d r_cm = Eigen::Vector3d::Zero();
    for (std::size_t a = 0; a < N; ++a)
        r_cm += m[a] * calc._molecule._standard.row(a).transpose();
    r_cm /= M_tot;

    // Build 6 T+R vectors
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n3, 6);
    for (std::size_t a = 0; a < N; ++a)
    {
        const int i = static_cast<int>(a) * 3;
        const double s = sq[a];
        Eigen::Vector3d d =
            calc._molecule._standard.row(a).transpose() - r_cm;

        // Translations: T_α[3a+α] = sqrt(m_a)
        D(i + 0, 0) = s;
        D(i + 1, 1) = s;
        D(i + 2, 2) = s;

        // Rotations R_0 = e_x × d, R_1 = e_y × d, R_2 = e_z × d
        // (each weighted by sqrt(m_a))
        //   e_x × d = ( 0,  dz, -dy)
        //   e_y × d = (-dz,  0,  dx)
        //   e_z × d = ( dy,-dx,   0)
        D(i + 0, 3) = 0.0;
        D(i + 1, 3) = -s * d[2];
        D(i + 2, 3) = s * d[1];
        D(i + 0, 4) = s * d[2];
        D(i + 1, 4) = 0.0;
        D(i + 2, 4) = -s * d[0];
        D(i + 0, 5) = -s * d[1];
        D(i + 1, 5) = s * d[0];
        D(i + 2, 5) = 0.0;
    }

    // Orthonormalise via thin SVD; discard near-zero singular values. Jacobi,
    // not BDCSVD: Eigen 3.4's divide-and-conquer SVD can return NaN singular
    // vectors when singular values coincide (see vibrational_analysis).
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(D,
                                          Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd &sv = svd.singularValues();
    const double tol = 1e-10 * sv[0];
    int n_tr = 0;
    for (int k = 0; k < sv.size(); ++k)
        if (sv[k] > tol)
            ++n_tr;

    return svd.matrixU().leftCols(n_tr); // (3N, n_tr)
}

void HartreeFock::Freq::store_hessian_result(HartreeFock::Calculator &calc, const HessianResult &result)
{
    auto &r = calc._results;
    r.hessian = result.hessian;
    r.frequencies = result.frequencies;
    r.normal_modes = result.normal_modes;
    r.vibrational_symmetry = result.mode_symmetry;
    r.zpe = result.zpe;
    r.ir_intensities = result.ir_intensities;
    r.raman_activities = result.raman_activities;
    r.depolarization_ratios = result.depolarization;
    r.raman_cross_sections = result.raman_cross_sections;
}

// ─── Vibrational analysis ─────────────────────────────────────────────────────

void HartreeFock::Freq::vibrational_analysis(
    HessianResult &result,
    const HartreeFock::Calculator &calc)
{
    const std::size_t N = calc._molecule.natoms;
    const int n3 = static_cast<int>(3 * N);

    // Mass vector (amu), one entry per Cartesian DOF
    Eigen::VectorXd mass_vec(n3);
    for (std::size_t a = 0; a < N; ++a)
    {
        const double m = calc._molecule.atomic_masses[a];
        mass_vec[static_cast<int>(a) * 3 + 0] = m;
        mass_vec[static_cast<int>(a) * 3 + 1] = m;
        mass_vec[static_cast<int>(a) * 3 + 2] = m;
    }

    // Mass-weighted Hessian: H_mw[i,j] = H[i,j] / sqrt(m_i * m_j)
    Eigen::MatrixXd H_mw =
        result.hessian.array() /
        (mass_vec * mass_vec.transpose()).array().sqrt();

    // Build Eckart T+R basis Q (3N × n_tr)
    const Eigen::MatrixXd Q_tr = _eckart_basis(calc);
    const int n_tr = static_cast<int>(Q_tr.cols());
    const int n_vib = n3 - n_tr;

    result.n_vib = n_vib;
    result.is_linear = (n_tr == 5);

    // The vibrational subspace is the orthogonal complement of the T+R one:
    // the last n_vib columns of the full Q of a Householder QR of Q_tr. This
    // replaced the left singular vectors of the projector I − Q_tr Q_trᵀ, whose
    // singular values are exactly 1 and 0: on such a matrix Eigen 3.4's BDCSVD
    // returned NaN singular vectors for some geometries (a CI transition
    // state, tests/workflow_seams.cpp), and every frequency came out NaN.
    const Eigen::MatrixXd Q_full = Eigen::HouseholderQR<Eigen::MatrixXd>(Q_tr).householderQ();
    const Eigen::MatrixXd Q_vib = Q_full.rightCols(n_vib); // (3N, n_vib)

    // Reduced mass-weighted Hessian in vibrational subspace
    const Eigen::MatrixXd H_vib = Q_vib.transpose() * H_mw * Q_vib;

    // Diagonalise (symmetric)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H_vib);
    const Eigen::VectorXd &eigenvalues = es.eigenvalues();   // ascending
    const Eigen::MatrixXd evecs = Q_vib * es.eigenvectors(); // (3N, n_vib)

    // Convert eigenvalues to cm⁻¹ (imaginary → negative)
    result.mass_weighted_modes = evecs;
    result.frequencies.resize(n_vib);
    for (int i = 0; i < n_vib; ++i)
    {
        const double ev = eigenvalues[i];
        result.frequencies[i] = (ev >= 0.0)
                                    ? HESSIAN_TO_WAVENUMBER * std::sqrt(ev)
                                    : -HESSIAN_TO_WAVENUMBER * std::sqrt(-ev);
    }

    // Un-mass-weight eigenvectors and normalise columns in Cartesian space
    const Eigen::VectorXd M_sqrt = mass_vec.array().sqrt();
    Eigen::MatrixXd L_cart = evecs.array().colwise() / M_sqrt.array();
    for (int c = 0; c < n_vib; ++c)
    {
        const double norm = L_cart.col(c).norm();
        if (norm > 1e-12)
            L_cart.col(c) /= norm;
    }
    result.normal_modes = std::move(L_cart);

    // Symmetry labels are assigned after the translational/rotational projection and
    // un-mass-weighting, so the classifier sees the same unit-norm Cartesian normal
    // modes that are later printed/stored. For non-Abelian groups the labeling layer
    // may intentionally fall back to an Abelian subgroup; assign_vibrational_symmetry
    // logs that decision when it happens.
    auto mode_symmetry = HartreeFock::Symmetry::assign_vibrational_symmetry(
        calc, result.normal_modes);
    if (!mode_symmetry)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning,
            "Vibrational Symmetry :",
            "Unavailable: " + mode_symmetry.error());
        result.mode_symmetry.clear();
    }
    else
    {
        result.mode_symmetry = std::move(*mode_symmetry);
    }

    // Zero-point energy (sum over real modes only)
    result.zpe = 0.0;
    result.n_imaginary = 0;
    for (int i = 0; i < n_vib; ++i)
    {
        if (result.frequencies[i] > 0.0)
            result.zpe += 0.5 * result.frequencies[i] * CM_INV_TO_HARTREE;
        else
            ++result.n_imaginary;
    }
}

// ─── IR and Raman intensities (docs/IR_RAMAN_SPECTRA.md steps 4-5) ────────────────
//
// The derivatives with respect to the mass-weighted normal coordinate Q_k
// (a₀·amu^½) are dp/dQ_k = Σ_j dp/dx_j L_jk / √m_j, with L the orthonormal
// eigenvectors of the mass-weighted Hessian (x = M^{-1/2} L Q).
//
// IR: the integrated absorption coefficient of a fundamental in the
// harmonic, double-harmonic approximation,
//   A_k = N_A / (12 ε₀ c²) |dμ/dQ_k|²
// (Wilson, Decius & Cross, Molecular Vibrations, 1955, ch. 7; the SI form of
// N_A π/(3c²) in Gaussian units). With dμ/dQ in e/amu^½ that is
// N_A e² / (12 ε₀ c² amu) per (e²/amu): 974.88 km/mol from CODATA 2018,
// the same as the customary 42.2561 km/mol per (D/Å)²/amu after
// 1 e·a₀/a₀ = 4.8032 D/Å.
//
// Raman: per mode, from dα/dQ_k (a₀²/amu^½), the isotropic invariant
//   a' = (α'xx + α'yy + α'zz) / 3,
// the anisotropy
//   γ'² = ½[(α'xx−α'yy)² + (α'yy−α'zz)² + (α'zz−α'xx)² + 6(α'xy² + α'xz² + α'yz²)],
// the activity S = 45 a'² + 7 γ'² reported in Å⁴/amu (Long, The Raman
// Effect, 2002, §5.5; the convention Gaussian, ORCA and PySCF users report),
// and the plane-polarized depolarization ratio ρ = 3γ'² / (45a'² + 4γ'²).
namespace
{
    double ir_km_per_mol_per_e2_amu()
    {
        constexpr double N_A = 6.02214076e23, e = 1.602176634e-19, eps0 = 8.8541878128e-12;
        constexpr double c = 299792458.0, amu = 1.66053906660e-27;
        return N_A * e * e / (12.0 * eps0 * c * c * amu) / 1000.0; // m/mol → km/mol
    }

    // The 6-component α (xx, xy, xz, yy, yz, zz) as a symmetric 3×3 and back.
    Eigen::Matrix3d alpha_matrix(const Eigen::VectorXd &v, Eigen::Index o)
    {
        Eigen::Matrix3d a;
        a << v(o), v(o + 1), v(o + 2), v(o + 1), v(o + 3), v(o + 4), v(o + 2), v(o + 4), v(o + 5);
        return a;
    }

}

// How the property vector transforms under a symmetry operation R of the
// nuclear frame: μ → R μ, α → R α Rᵀ. The derivative columns then obey
// dp/dx_b = T_R (dp/dx_a) Rᵀ for b = R(a), the Hessian's own relation
// with D_R replaced by T_R.
Eigen::MatrixXd HartreeFock::Freq::property_transform(const Eigen::Matrix3d &R, Eigen::Index np)
{
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(np, np);
    T.topLeftCorner<3, 3>() = R;
    if (np == HartreeFock::Freq::kDipolePolarizabilityProperties)
        for (Eigen::Index k = 0; k < 6; ++k)
        {
            Eigen::VectorXd e = Eigen::VectorXd::Zero(6);
            e(k) = 1.0;
            const Eigen::Matrix3d m = R * alpha_matrix(e, 0) * R.transpose();
            T.block<6, 1>(3, 3 + k) << m(0, 0), m(0, 1), m(0, 2), m(1, 1), m(1, 2), m(2, 2);
        }
    return T;
}

std::expected<Eigen::VectorXd, std::string> HartreeFock::Freq::vibrational_properties(
    HartreeFock::Calculator &calc,
    const std::function<std::expected<Eigen::Matrix3d, std::string>()> *alpha)
{
    const auto shell_pairs = build_shellpairs(calc._shells);
    auto moments = HartreeFock::ObaraSaika::_compute_multipole_moments(calc, shell_pairs);
    if (!moments)
        return std::unexpected("vibrational dipole: " + moments.error());
    Eigen::VectorXd p(alpha ? kDipolePolarizabilityProperties : kDipoleProperties);
    p.head<3>() = moments->total_dipole;
    if (alpha)
    {
        auto a = (*alpha)();
        if (!a)
            return std::unexpected("vibrational polarizability: " + a.error());
        const Eigen::Matrix3d s = 0.5 * (*a + a->transpose());
        p.tail<6>() << s(0, 0), s(0, 1), s(0, 2), s(1, 1), s(1, 2), s(2, 2);
    }
    return p;
}

void HartreeFock::Freq::vibrational_intensities(HessianResult &result, const HartreeFock::Calculator &calc)
{
    const Eigen::Index np = result.property_derivatives.rows();
    if (np < kDipoleProperties || result.mass_weighted_modes.size() == 0)
        return;
    const std::size_t N = calc._molecule.natoms;
    Eigen::VectorXd inv_sqrt_m(3 * N);
    for (std::size_t a = 0; a < N; ++a)
        inv_sqrt_m.segment<3>(3 * static_cast<Eigen::Index>(a)).setConstant(1.0 / std::sqrt(calc._molecule.atomic_masses[a]));
    const Eigen::MatrixXd dx_dQ = result.mass_weighted_modes.array().colwise() * inv_sqrt_m.array();
    const Eigen::MatrixXd dp_dQ = result.property_derivatives * dx_dQ; // np × n_vib
    const int n_vib = result.n_vib;

    result.ir_intensities.resize(n_vib);
    const double k_ir = ir_km_per_mol_per_e2_amu();
    for (int k = 0; k < n_vib; ++k)
        result.ir_intensities(k) = k_ir * dp_dQ.col(k).head<3>().squaredNorm();

    if (np != kDipolePolarizabilityProperties)
        return;
    const double a0_4 = std::pow(BOHR_TO_ANGSTROM, 4); // a₀⁴/amu → Å⁴/amu
    result.raman_activities.resize(n_vib);
    result.depolarization.resize(n_vib);
    for (int k = 0; k < n_vib; ++k)
    {
        const Eigen::Matrix3d d = alpha_matrix(dp_dQ.col(k), 3);
        const double a = d.trace() / 3.0;
        const double g2 = 0.5 * ((d(0, 0) - d(1, 1)) * (d(0, 0) - d(1, 1)) + (d(1, 1) - d(2, 2)) * (d(1, 1) - d(2, 2)) +
                                 (d(2, 2) - d(0, 0)) * (d(2, 2) - d(0, 0)) +
                                 6.0 * (d(0, 1) * d(0, 1) + d(0, 2) * d(0, 2) + d(1, 2) * d(1, 2)));
        result.raman_activities(k) = (45.0 * a * a + 7.0 * g2) * a0_4;
        const double denom = 45.0 * a * a + 4.0 * g2;
        result.depolarization(k) = denom > 0.0 ? 3.0 * g2 / denom : 0.0;
    }

    // Stokes differential cross-section at the laser wavenumber ν̃₀ (the
    // activities above then come from α(ω₀)), for a real mode ν̃_k:
    //   dσ/dΩ = (2π)⁴/45 (ν̃₀ − ν̃_k)⁴ · h/(8π² c ν̃_k) · S_k / (1 − e^{−hcν̃_k/kT})
    // in cgs (Polavarapu, J. Phys. Chem. 94, 8106 (1990), eq. 2), with S_k in
    // cm⁴/g (1 Å⁴/amu = 1e-32 cm⁴ / 1.66053906660e-24 g). T = 298.15 K.
    // ponytail: fixed temperature; a keyword when someone needs another T.
    const double lambda = calc._output._laser_wavelength_nm;
    if (lambda <= 0.0)
        return;
    constexpr double h = 6.62607015e-27, c = 2.99792458e10, kB = 1.380649e-16, T = 298.15; // erg s, cm/s, erg/K
    constexpr double A4_AMU_TO_CM4_G = 1.0e-32 / 1.66053906660e-24;
    const double nu0 = 1.0e7 / lambda; // cm⁻¹
    const double pi = std::numbers::pi;
    result.raman_cross_sections = Eigen::VectorXd::Zero(n_vib);
    for (int k = 0; k < n_vib; ++k)
    {
        const double nu = result.frequencies(k);
        if (nu <= 0.0 || nu >= nu0)
            continue; // imaginary, zero or above the laser: no Stokes line
        const double boltzmann = 1.0 - std::exp(-h * c * nu / (kB * T));
        result.raman_cross_sections(k) = std::pow(2.0 * pi, 4) / 45.0 * std::pow(nu0 - nu, 4) *
                                         h / (8.0 * pi * pi * c * nu) *
                                         result.raman_activities(k) * A4_AMU_TO_CM4_G / boltzmann * 1.0e30;
    }
}

void HartreeFock::Freq::log_vibrational_spectrum(const HessianResult &result)
{
    if (result.ir_intensities.size() == 0)
        return;
    const bool raman = result.raman_activities.size() != 0;
    const bool cross = result.raman_cross_sections.size() != 0;
    HartreeFock::Logger::blank();
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Vibrational Spectrum :",
                                 !raman  ? "IR intensities (double harmonic)"
                                 : cross ? "IR intensities and Raman activities (double harmonic, α at the laser "
                                           "frequency); dσ/dΩ Stokes, 298.15 K"
                                         : "IR intensities and Raman activities (double harmonic, static α)");
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 !raman  ? "    Mode    Frequency (cm⁻¹)    IR (km/mol)"
                                 : cross ? "    Mode    Frequency (cm⁻¹)    IR (km/mol)    Raman (Å⁴/amu)    Depol.    dσ/dΩ (1e-30 cm²/sr)"
                                         : "    Mode    Frequency (cm⁻¹)    IR (km/mol)    Raman (Å⁴/amu)    Depol.");
    for (int k = 0; k < result.n_vib; ++k)
    {
        const double f = result.frequencies(k);
        const std::string freq = f < 0.0 ? std::format("{:.2f}i", -f) : std::format("{:.2f}", f);
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, std::format("Spectrum Mode {:4d} :", k + 1),
            !raman  ? std::format("{:>12s}  {:14.6f}", freq, result.ir_intensities(k))
            : cross ? std::format("{:>12s}  {:14.6f}  {:16.6f}  {:9.6f}  {:14.6e}", freq, result.ir_intensities(k),
                                  result.raman_activities(k), result.depolarization(k), result.raman_cross_sections(k))
                    : std::format("{:>12s}  {:14.6f}  {:16.6f}  {:9.6f}", freq, result.ir_intensities(k),
                                  result.raman_activities(k), result.depolarization(k)));
    }
}

HartreeFock::Freq::SymmetryOrbits HartreeFock::Freq::symmetry_orbits(const HartreeFock::Calculator &calc)
{
    // ponytail: atoms only; the site stabilizer could also drop directions
    // within a unique atom (e.g. the O of water), add if it shows in a profile.
    const std::size_t N = calc._molecule.natoms;
    SymmetryOrbits o;
    o.ops = HartreeFock::Symmetry::cartesian_symmetry_operations(calc);
    o.source_atom.assign(N, -1);
    o.source_op.assign(N, -1);
    for (std::size_t a = 0; a < N; ++a)
    {
        if (o.source_atom[a] >= 0)
            continue;
        o.unique_atoms.push_back(a);
        o.source_atom[a] = static_cast<int>(a);
        for (std::size_t r = 0; r < o.ops.size(); ++r)
            for (std::size_t b = 0; b < N; ++b)
                if (o.source_atom[b] < 0 &&
                    o.ops[r].block<3, 3>(3 * static_cast<int>(b), 3 * static_cast<int>(a)).norm() > 0.5)
                {
                    o.source_atom[b] = static_cast<int>(a);
                    o.source_op[b] = static_cast<int>(r);
                }
    }
    return o;
}

void HartreeFock::Freq::fill_symmetry_images(
    Eigen::MatrixXd &M, const SymmetryOrbits &orbits,
    const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &, const Eigen::Matrix3d &)> &row_transform)
{
    for (std::size_t b = 0; b < orbits.source_op.size(); ++b)
    {
        if (orbits.source_op[b] < 0)
            continue;
        const int a = orbits.source_atom[b];
        const Eigen::MatrixXd &D = orbits.ops[static_cast<std::size_t>(orbits.source_op[b])];
        const Eigen::Matrix3d R = D.block<3, 3>(3 * static_cast<int>(b), 3 * a);
        M.middleCols<3>(3 * static_cast<int>(b)) = row_transform(D, R) * M.middleCols<3>(3 * a) * R.transpose();
    }
}

// ─── Compute semi-numerical Hessian ──────────────────────────────────────────

std::expected<HartreeFock::Freq::HessianResult, std::string>
HartreeFock::Freq::compute_hessian(HartreeFock::Calculator &calc)
{
    // The SCF dipole is the method's dipole only for an HF reference; a
    // correlated gradient's IR needs its relaxed density (not here).
    return compute_hessian(calc, [](HartreeFock::Calculator &c) -> std::expected<DisplacedResult, std::string>
    {
        auto g = HartreeFock::Opt::run_scf_gradient(c, true);
        if (!g)
            return std::unexpected(g.error());
        DisplacedResult r{std::move(*g), {}};
        if (c._correlation != HartreeFock::PostHF::None)
            return r;
        const std::function<std::expected<Eigen::Matrix3d, std::string>()> alpha = [&c]
        { return HartreeFock::Properties::compute_scf_polarizability(c, build_shellpairs(c._shells)); };
        auto p = vibrational_properties(c, c._output._raman ? &alpha : nullptr);
        if (!p)
            return std::unexpected(p.error());
        r.properties = std::move(*p);
        return r;
    });
}

std::expected<HartreeFock::Freq::HessianResult, std::string>
HartreeFock::Freq::compute_hessian(
    HartreeFock::Calculator &calc,
    const DisplacementRunner &runner,
    DisplacedAtoms atoms)
{
    const std::size_t N = calc._molecule.natoms;
    const int n3 = static_cast<int>(3 * N);
    const double h = calc._hessian_step;

    HessianResult result;
    result.hessian = Eigen::MatrixXd::Zero(n3, n3);

    // Displace one atom per symmetry orbit; the images' columns are filled
    // after the loop. Built on the reference geometry (the runner moves the
    // frames).
    SymmetryOrbits orbits;
    if (atoms == DisplacedAtoms::SymmetryUnique)
        orbits = symmetry_orbits(calc);
    else
    {
        orbits.unique_atoms.resize(N);
        std::iota(orbits.unique_atoms.begin(), orbits.unique_atoms.end(), std::size_t{0});
        orbits.source_atom.assign(N, -1);
        orbits.source_op.assign(N, -1);
    }
    const auto &unique_atoms = orbits.unique_atoms;

    const int n_disp = static_cast<int>(3 * unique_atoms.size());
    const HartreeFock::Mpi::Stripe stripe; // over displacements, taken on the outer communicator
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Hessian :",
                                 std::format("Semi-numerical (central differences, h = {:.4f} Bohr, {} evaluations, {} of {} atoms symmetry-unique{})",
                                             h, 2 * n_disp, unique_atoms.size(), N,
                                             stripe.size > 1 ? std::format(", split over {} ranks", stripe.size) : ""));

    // Warm start every displacement from the converged reference density,
    // restored before each call. Never chain from the previous displacement:
    // the +h and -h SCFs must start from the same density, and under MPI each
    // rank sees a different sequence of displacements.
    // Published at the reference before the displacements, which clear it.
    const HartreeFock::Calculator::Results reference_results = calc._results;
    const Eigen::MatrixXd reference_alpha = calc._info._scf.alpha.density;
    const Eigen::MatrixXd reference_beta = calc._info._scf.beta.density;
    auto run_from_reference = [&]()
    {
        calc._info._scf.alpha.density = reference_alpha;
        calc._info._scf.beta.density = reference_beta;
        return runner(calc);
    };

    // dp/dx columns, sized by the first displacement's property vector (np
    // is the same for every displacement; 0 = no properties).
    Eigen::MatrixXd dprop;

    // Under MPI each rank runs whole displacements alone (ScopedLocal) and one
    // allreduce assembles the columns. A failure must not return before that
    // reduce, or the other ranks hang in it: carry it as a flag.
    // ponytail: round-robin over displacements; ranks beyond 2·(unique atoms)·3
    // idle, and the per-gradient stripe would use them. Split ranks into
    // groups only if a profile wants both.
    std::string failure;
    {
        const HartreeFock::Mpi::ScopedLocal local;
        for (int jd = 0; jd < n_disp && failure.empty(); ++jd)
        {
            if (!stripe.owns(static_cast<std::size_t>(jd)))
                continue;
            const std::size_t atom = unique_atoms[static_cast<std::size_t>(jd / 3)];
            const int j = static_cast<int>(atom) * 3 + jd % 3;
            const int dir = j % 3;
            const double x_orig = calc._molecule._standard(atom, dir);

            calc._molecule._standard(atom, dir) = x_orig + h;
            auto g_fwd = run_from_reference();
            calc._molecule._standard(atom, dir) = x_orig - h;
            auto g_bck = g_fwd ? run_from_reference() : g_fwd;
            calc._molecule._standard(atom, dir) = x_orig;
            if (!g_bck)
            {
                failure = g_bck.error();
                break;
            }
            // A non-finite gradient would make the whole Hessian NaN silently.
            for (const auto *g : {&*g_fwd, &*g_bck})
                if (!g->gradient.allFinite())
                {
                    failure = std::format("the gradient at displacement {} {}{} is not finite",
                                          atom + 1, "xyz"[dir], g == &*g_fwd ? "+h" : "-h");
                    break;
                }
            if (!failure.empty())
                break;

            // Central difference: H[:,j] = (g_fwd - g_bck) / (2h), atom-major
            for (std::size_t a = 0; a < N; ++a)
                for (int k = 0; k < 3; ++k)
                    result.hessian(static_cast<int>(a) * 3 + k, j) =
                        (g_fwd->gradient(static_cast<int>(a), k) - g_bck->gradient(static_cast<int>(a), k)) / (2.0 * h);
            // The same central difference for the property vector.
            if (g_fwd->properties.size() != 0)
            {
                if (dprop.size() == 0)
                    dprop = Eigen::MatrixXd::Zero(g_fwd->properties.size(), n3);
                dprop.col(j) = (g_fwd->properties - g_bck->properties) / (2.0 * h);
            }

            if ((jd + 1) % std::max(1, n_disp / 5) == 0 || jd + 1 == n_disp)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Hessian :",
                                             std::format("  {}/{} displacements done", jd + 1, n_disp));
        }
    }
    double failed = failure.empty() ? 0.0 : 1.0;
    HartreeFock::Mpi::allreduce_inplace(&failed, 1);
    if (failed > 0.0)
        return std::unexpected(failure.empty() ? std::string("Hessian displacement failed on another rank") : failure);
    HartreeFock::Mpi::allreduce_inplace(result.hessian.data(), static_cast<std::size_t>(result.hessian.size()));

    // Property columns: a rank that ran no displacement has no np; every rank
    // that ran one has the same np, so np = Σ np / Σ (ran one). Then one sum.
    double np_info[2] = {static_cast<double>(dprop.rows()), dprop.size() ? 1.0 : 0.0};
    HartreeFock::Mpi::allreduce_inplace(np_info, 2);
    const auto np = static_cast<Eigen::Index>(np_info[1] > 0.0 ? std::lround(np_info[0] / np_info[1]) : 0);
    if (np > 0)
    {
        if (dprop.size() == 0)
            dprop = Eigen::MatrixXd::Zero(np, n3);
        HartreeFock::Mpi::allreduce_inplace(dprop.data(), static_cast<std::size_t>(dprop.size()));
    }

    fill_symmetry_images(result.hessian, orbits,
                         [](const Eigen::MatrixXd &D, const Eigen::Matrix3d &) { return D; });
    if (np > 0)
        fill_symmetry_images(dprop, orbits, [np](const Eigen::MatrixXd &, const Eigen::Matrix3d &R)
                             { return property_transform(R, np); });
    result.property_derivatives = std::move(dprop);

    // Symmetrise to remove numerical noise
    result.hessian = (0.5 * (result.hessian + result.hessian.transpose())).eval();

    // Restore coordinate frames, then rebuild the reference state. The last
    // callback left the final -h displacement's wavefunction, energy and
    // gradient on calc, and every caller (results JSON, properties) reads
    // those as the reference. One extra gradient out of 2·3N.
    calc.sync_coordinate_frames_from_standard();
    if (auto reference = run_from_reference(); !reference)
        return std::unexpected("Hessian reference restoration failed: " + reference.error());
    calc._results.keep_properties_from(reference_results);

    // Run vibrational analysis, then the intensities on its normal modes.
    vibrational_analysis(result, calc);
    vibrational_intensities(result, calc);

    return result;
}
