#include "hessian.h"

#include <cmath>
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

    // Orthonormalise via thin SVD; discard near-zero singular values
    Eigen::BDCSVD<Eigen::MatrixXd> svd(D,
                                       Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd &sv = svd.singularValues();
    const double tol = 1e-10 * sv[0];
    int n_tr = 0;
    for (int k = 0; k < sv.size(); ++k)
        if (sv[k] > tol)
            ++n_tr;

    return svd.matrixU().leftCols(n_tr); // (3N, n_tr)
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

    // Project T+R modes out of the mass-weighted Hessian.
    // P = I - Q Q^T is the projector onto the vibrational subspace.
    // Its rank-n_vib column space is spanned by the leading n_vib left
    // singular vectors of P.
    const Eigen::MatrixXd P =
        Eigen::MatrixXd::Identity(n3, n3) - Q_tr * Q_tr.transpose();

    Eigen::BDCSVD<Eigen::MatrixXd> svd_p(P,
                                         Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::MatrixXd Q_vib =
        svd_p.matrixU().leftCols(n_vib); // (3N, n_vib)

    // Reduced mass-weighted Hessian in vibrational subspace
    const Eigen::MatrixXd H_vib = Q_vib.transpose() * H_mw * Q_vib;

    // Diagonalise (symmetric)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H_vib);
    const Eigen::VectorXd &eigenvalues = es.eigenvalues();   // ascending
    const Eigen::MatrixXd evecs = Q_vib * es.eigenvectors(); // (3N, n_vib)

    // Convert eigenvalues to cm⁻¹ (imaginary → negative)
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

// ─── Compute semi-numerical Hessian ──────────────────────────────────────────

std::expected<HartreeFock::Freq::HessianResult, std::string>
HartreeFock::Freq::compute_hessian(HartreeFock::Calculator &calc)
{
    return compute_hessian(calc, [](HartreeFock::Calculator &c)
                           { return HartreeFock::Opt::run_scf_gradient(c, true); });
}

std::expected<HartreeFock::Freq::HessianResult, std::string>
HartreeFock::Freq::compute_hessian(
    HartreeFock::Calculator &calc,
    const GradientMatrixRunner &gradient_runner)
{
    const std::size_t N = calc._molecule.natoms;
    const int n3 = static_cast<int>(3 * N);
    const double h = calc._hessian_step;

    HessianResult result;
    result.hessian = Eigen::MatrixXd::Zero(n3, n3);

    // Displace one atom per symmetry orbit. Every other atom b = R(a) gets its
    // columns from H = D_R H D_Rᵀ: H[:, b] = D_R H[:, a] Rᵀ. Built before the
    // loop, on the reference geometry (the runner moves the frames).
    // ponytail: atoms only; the site stabilizer could also drop directions
    // within a unique atom (e.g. the O of water), add if it shows in a profile.
    const std::vector<Eigen::MatrixXd> ops =
        HartreeFock::Symmetry::cartesian_symmetry_operations(calc);
    std::vector<int> source_atom(N, -1), source_op(N, -1);
    std::vector<std::size_t> unique_atoms;
    for (std::size_t a = 0; a < N; ++a)
    {
        if (source_atom[a] >= 0)
            continue;
        unique_atoms.push_back(a);
        source_atom[a] = static_cast<int>(a);
        for (std::size_t r = 0; r < ops.size(); ++r)
            for (std::size_t b = 0; b < N; ++b)
                if (source_atom[b] < 0 &&
                    ops[r].block<3, 3>(3 * static_cast<int>(b), 3 * static_cast<int>(a)).norm() > 0.5)
                {
                    source_atom[b] = static_cast<int>(a);
                    source_op[b] = static_cast<int>(r);
                }
    }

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
    const Eigen::MatrixXd reference_alpha = calc._info._scf.alpha.density;
    const Eigen::MatrixXd reference_beta = calc._info._scf.beta.density;
    auto run_from_reference = [&]()
    {
        calc._info._scf.alpha.density = reference_alpha;
        calc._info._scf.beta.density = reference_beta;
        return gradient_runner(calc);
    };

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

            // Central difference: H[:,j] = (g_fwd - g_bck) / (2h), atom-major
            for (std::size_t a = 0; a < N; ++a)
                for (int k = 0; k < 3; ++k)
                    result.hessian(static_cast<int>(a) * 3 + k, j) =
                        ((*g_fwd)(static_cast<int>(a), k) - (*g_bck)(static_cast<int>(a), k)) / (2.0 * h);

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

    for (std::size_t b = 0; b < N; ++b)
    {
        if (source_op[b] < 0)
            continue;
        const int a = source_atom[b];
        const Eigen::MatrixXd &D = ops[static_cast<std::size_t>(source_op[b])];
        const Eigen::Matrix3d R = D.block<3, 3>(3 * static_cast<int>(b), 3 * a);
        result.hessian.middleCols<3>(3 * static_cast<int>(b)) =
            D * result.hessian.middleCols<3>(3 * a) * R.transpose();
    }

    // Symmetrise to remove numerical noise
    result.hessian = (0.5 * (result.hessian + result.hessian.transpose())).eval();

    // Restore coordinate frames, then rebuild the reference state. The last
    // callback left the final -h displacement's wavefunction, energy and
    // gradient on calc, and every caller (results JSON, properties) reads
    // those as the reference. One extra gradient out of 2·3N.
    calc.sync_coordinate_frames_from_standard();
    if (auto reference = run_from_reference(); !reference)
        return std::unexpected("Hessian reference restoration failed: " + reference.error());

    // Run vibrational analysis
    vibrational_analysis(result, calc);

    return result;
}
