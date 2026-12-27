#include "geomopt.h"
#include "intcoords.h"

#include <cmath>
#include <Eigen/Dense>
#include <deque>
#include <expected>
#include <format>
#include <numbers>
#include <optional>

#include "base/tables.h"
#include "basis/basis.h"
#include "gradient/gradient.h"
#include "post_hf/mp2_gradient.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "post_hf/mp2.h"
#include "scf/scf.h"
#include "scf/working_state.h"
#include "solvation/pcm.h"
#include "symmetry/integral_symmetry.h"

// ─── Single-point helper ─────────────────────────────────────────────────────
//
// The one per-geometry SCF (+ MP2) + gradient step, shared by geometry
// optimization and the semi-numerical Hessian (src/freq/hessian.cpp).

std::expected<HartreeFock::Opt::ScfAtGeometry, std::string>
HartreeFock::Opt::run_scf_at_geometry(HartreeFock::Calculator &calc, bool warm_start)
{
    auto move = HartreeFock::SCF::move_to_geometry(
        calc, warm_start ? HartreeFock::SCF::DensityReuse::IfCompatible
                         : HartreeFock::SCF::DensityReuse::None);
    if (!move)
        return std::unexpected("Gradient step: " + move.error());
    std::vector<HartreeFock::ShellPair> shell_pairs = std::move(move->shell_pairs);

    // A carried-over density is the guess. Save and restore _scf._guess so this
    // warm start doesn't leak into later SCFs (Hessian, post-opt symmetry SCF).
    const auto saved_guess = calc._scf._guess;
    if (move->density_reused)
        calc._scf._guess = HartreeFock::SCFGuess::ReadDensity;

    // The PCM cavity moves with the atoms, so it is rebuilt at every geometry
    // (a disabled state without solvation). Its gradient term is added below.
    auto pcm = HartreeFock::Solvation::build_pcm_state(calc);
    if (!pcm)
        return std::unexpected("Gradient step: PCM setup failed: " + pcm.error());

    // SCF
    std::expected<void, std::string> scf_res;
    if (calc._scf._scf == HartreeFock::SCFType::UHF)
        scf_res = HartreeFock::SCF::run_uhf(calc, shell_pairs, &*pcm);
    else if (calc._scf._scf == HartreeFock::SCFType::ROHF)
        scf_res = HartreeFock::SCF::run_rohf(calc, shell_pairs, &*pcm);
    else
        scf_res = HartreeFock::SCF::run_rhf(calc, shell_pairs, &*pcm);

    // Restore the original guess mode so it doesn't contaminate subsequent SCF calls.
    calc._scf._guess = saved_guess;

    if (!scf_res)
        return std::unexpected("Gradient step: SCF failed: " + scf_res.error());
    return ScfAtGeometry{std::move(shell_pairs), std::move(*pcm)};
}

std::expected<Eigen::MatrixXd, std::string>
HartreeFock::Opt::run_scf_gradient(HartreeFock::Calculator &calc, bool warm_start)
{
    auto scf = run_scf_at_geometry(calc, warm_start);
    if (!scf)
        return std::unexpected(scf.error());
    const auto &[shell_pairs, pcm] = *scf;

    // Post-HF correction / gradient
    Eigen::MatrixXd grad_mat;
    const bool mp2 = calc._correlation == HartreeFock::PostHF::RMP2 || calc._correlation == HartreeFock::PostHF::UMP2;
    if (mp2 && calc._scf._scf == HartreeFock::SCFType::ROHF)
    {
        auto mp2_res = HartreeFock::Correlation::romp2_kernel(calc, shell_pairs, calc._mp2);
        if (!mp2_res)
            return std::unexpected("Gradient step: ROMP2 failed: " + mp2_res.error());
        if (auto corr_res = HartreeFock::Correlation::apply_ump2_result(calc, *mp2_res); !corr_res)
            return std::unexpected("Gradient step: ROMP2 failed: " + corr_res.error());
        calc._results.correlated_total_energy = calc._results.total_energy + calc._results.correlation_energy;
        calc._results.have_correlated_total_energy = true;
        auto grad_res = HartreeFock::Gradient::compute_romp2_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: ROMP2 gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }
    else if (calc._correlation == HartreeFock::PostHF::RMP2)
    {
        auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calc, shell_pairs, calc._mp2);
        if (!mp2_res)
            return std::unexpected("Gradient step: RMP2 failed: " + mp2_res.error());
        if (auto corr_res = HartreeFock::Correlation::apply_rmp2_result(calc, *mp2_res); !corr_res)
            return std::unexpected("Gradient step: RMP2 failed: " + corr_res.error());
        calc._results.correlated_total_energy = calc._results.total_energy + calc._results.correlation_energy;
        calc._results.have_correlated_total_energy = true;
        auto grad_res = HartreeFock::Gradient::compute_rmp2_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: RMP2 gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }
    else if (calc._correlation == HartreeFock::PostHF::UMP2)
    {
        auto mp2_res = HartreeFock::Correlation::ump2_kernel(calc, shell_pairs, calc._mp2);
        if (!mp2_res)
            return std::unexpected("Gradient step: UMP2 failed: " + mp2_res.error());
        if (auto corr_res = HartreeFock::Correlation::apply_ump2_result(calc, *mp2_res); !corr_res)
            return std::unexpected("Gradient step: UMP2 failed: " + corr_res.error());
        calc._results.correlated_total_energy = calc._results.total_energy + calc._results.correlation_energy;
        calc._results.have_correlated_total_energy = true;
        auto grad_res = HartreeFock::Gradient::compute_ump2_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: UMP2 gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }
    else if (calc._correlation != HartreeFock::PostHF::None)
    {
        // Never fall through to the SCF gradient below. CASSCF brings its own
        // runner (post_hf/casscf/follow.h).
        return std::unexpected("Gradient step: this post-HF method cannot be followed across geometries");
    }
    else if (calc._scf._scf == HartreeFock::SCFType::ROHF)
    {
        auto grad_res = HartreeFock::Gradient::compute_rohf_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: ROHF gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }
    else if (calc._scf._scf == HartreeFock::SCFType::UHF)
    {
        auto grad_res = HartreeFock::Gradient::compute_uhf_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: UHF gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }
    else
    {
        auto grad_res = HartreeFock::Gradient::compute_rhf_gradient(calc, shell_pairs);
        if (!grad_res)
            return std::unexpected("Gradient step: RHF gradient failed: " + grad_res.error());
        grad_mat = std::move(*grad_res);
    }

    auto pcm_grad = HartreeFock::Gradient::pcm_gradient(calc, shell_pairs, &pcm);
    if (!pcm_grad)
        return std::unexpected("Gradient step: PCM gradient failed: " + pcm_grad.error());
    grad_mat += *pcm_grad;

    calc._results.gradient = grad_mat;
    return grad_mat;
}

static std::expected<Eigen::VectorXd, std::string> _run_sp_gradient_hf(HartreeFock::Calculator &calc)
{
    auto grad = HartreeFock::Opt::run_scf_gradient(calc, true);
    if (!grad)
        return std::unexpected(grad.error());
    const Eigen::MatrixXd &grad_mat = *grad;
    const std::size_t natoms = calc._molecule.natoms;

    // Return flat gradient vector (natoms*3) in atom-major order [x0,y0,z0, x1,y1,z1,...]
    // (consistent with how _standard is flattened: x[a*3+k])
    Eigen::VectorXd g_am(natoms * 3);
    for (std::size_t a = 0; a < natoms; ++a)
        for (int k = 0; k < 3; ++k)
            g_am[a * 3 + k] = grad_mat(a, k);
    return g_am;
}

// ─── Per-step geometry logger ─────────────────────────────────────────────────
//
// Logs the current geometry (Angstrom) using the same
// {Z:5d}{x:10.3f}{y:10.3f}{z:10.3f} format as "Input Coordinates" /
// "Standard Coordinates" in the driver, so the parser can read it.

static void _log_step_geometry(const HartreeFock::Calculator &calc)
{
    const std::size_t natoms = calc._molecule.natoms;
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Step Geometry :", "");
    for (std::size_t a = 0; a < natoms; ++a)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                     std::format("{:5d}{:10.3f}{:10.3f}{:10.3f}",
                                                 static_cast<int>(calc._molecule.atomic_numbers[a]),
                                                 calc._molecule._standard(a, 0) * BOHR_TO_ANGSTROM,
                                                 calc._molecule._standard(a, 1) * BOHR_TO_ANGSTROM,
                                                 calc._molecule._standard(a, 2) * BOHR_TO_ANGSTROM));
    }
}

// ─── Two-loop L-BFGS search direction ────────────────────────────────────────
//
// Given current gradient g and stored (s_i, y_i, rho_i) history,
// returns the L-BFGS search direction p = -H_k * g.
static Eigen::VectorXd _lbfgs_direction(
    const Eigen::VectorXd &g,
    const std::deque<Eigen::VectorXd> &s_hist,
    const std::deque<Eigen::VectorXd> &y_hist,
    const std::deque<double> &rho_hist)
{
    const int m = static_cast<int>(s_hist.size());
    Eigen::VectorXd q = g;
    std::vector<double> alpha(m);

    // First loop: reverse order
    for (int i = m - 1; i >= 0; --i)
    {
        alpha[i] = rho_hist[i] * s_hist[i].dot(q);
        q -= alpha[i] * y_hist[i];
    }

    // Initial Hessian scaling: γ = (s_{k-1}·y_{k-1}) / (y_{k-1}·y_{k-1})
    double gamma = 1.0;
    if (m > 0)
    {
        const double sy = s_hist.back().dot(y_hist.back());
        const double yy = y_hist.back().squaredNorm();
        if (yy > 1e-30)
            gamma = sy / yy;
    }
    Eigen::VectorXd r = gamma * q;

    // Second loop: forward order
    for (int i = 0; i < m; ++i)
    {
        const double beta = rho_hist[i] * y_hist[i].dot(r);
        r += (alpha[i] - beta) * s_hist[i];
    }

    return -r;
}

// ─── Main geometry optimizer ──────────────────────────────────────────────────

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_geomopt(
    HartreeFock::Calculator &calc)
{
    return run_geomopt(calc, _run_sp_gradient_hf);
}

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_geomopt(
    HartreeFock::Calculator &calc,
    const GradientRunner &gradient_runner)
{
    const std::size_t natoms = calc._molecule.natoms;
    const int max_iter = calc._geomopt_max_iter;
    const double grad_tol = calc._geomopt_grad_tol;
    const int lbfgs_m = calc._geomopt_lbfgs_m;

    GeomOptResult result;
    result.energies.reserve(max_iter + 1);

    // Current geometry as flat Bohr vector (3*natoms)
    Eigen::VectorXd x(natoms * 3);
    for (std::size_t a = 0; a < natoms; ++a)
    {
        x[a * 3 + 0] = calc._molecule._standard(a, 0);
        x[a * 3 + 1] = calc._molecule._standard(a, 1);
        x[a * 3 + 2] = calc._molecule._standard(a, 2);
    }

    // Run initial SCF + gradient
    auto g_res = gradient_runner(calc);
    if (!g_res)
        return std::unexpected(g_res.error());
    Eigen::VectorXd g = std::move(*g_res);
    double E = calc.current_total_energy();
    result.energies.push_back(E);

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Opt Step 0 :",
                                 std::format("E = {:.10f} Eh   max|g| = {:.3e}   rms|g| = {:.3e}",
                                             E,
                                             g.cwiseAbs().maxCoeff(),
                                             std::sqrt(g.squaredNorm() / static_cast<double>(g.size()))));
    _log_step_geometry(calc);

    // L-BFGS history
    std::deque<Eigen::VectorXd> s_hist, y_hist;
    std::deque<double> rho_hist;

    for (int iter = 0; iter < max_iter; ++iter)
    {
        // Check convergence
        const double gmax = g.cwiseAbs().maxCoeff();
        if (gmax < grad_tol)
        {
            result.converged = true;
            break;
        }

        // Compute L-BFGS search direction
        const Eigen::VectorXd p = _lbfgs_direction(g, s_hist, y_hist, rho_hist);

        // ── Strong Wolfe line search ──────────────────────────────────────────────
        //
        // Strategy: try α=1 first (the natural quasi-Newton step).
        //   • If Armijo+curvature (strong Wolfe) both hold → accept, sy>0 guaranteed.
        //   • If only Armijo holds → accept; guard L-BFGS update with sy>0 check.
        //   • If Armijo fails at α=1 → zoom bisection on [0, 1] to find an Armijo
        //     point, then fall back to pure backtracking if zoom cannot converge.
        //
        // This design limits each iteration to O(zoom_iter + backtrack_iter) SCF
        // calls regardless of curvature, which is important for expensive systems.
        const double c1_w = 1e-4; // sufficient decrease (Armijo)
        const double c2_w = 0.9;  // curvature (standard for L-BFGS)
        const double phi0 = E;
        const double dphi0 = p.dot(g); // < 0 for a descent direction

        // State at one trial step
        struct LSState
        {
            double alpha = 0.0;
            double f = 0.0;
            double df = 0.0; // p · g (directional derivative)
            Eigen::VectorXd g;
            Eigen::VectorXd x;
        };

        // Run SCF+gradient at step size a; returns an error on SCF/gradient failure.
        auto ls_eval = [&](double a) -> std::expected<LSState, std::string>
        {
            Eigen::VectorXd x_try = x + a * p;
            for (std::size_t aa = 0; aa < natoms; ++aa)
            {
                calc._molecule._standard(aa, 0) = x_try[aa * 3 + 0];
                calc._molecule._standard(aa, 1) = x_try[aa * 3 + 1];
                calc._molecule._standard(aa, 2) = x_try[aa * 3 + 2];
            }
            auto g_try_res = gradient_runner(calc);
            if (!g_try_res)
                return std::unexpected(g_try_res.error());
            Eigen::VectorXd g_try = std::move(*g_try_res);
            return LSState{a, calc.current_total_energy(), g_try.dot(p), g_try, x_try};
        };

        bool step_accepted = false;
        bool wolfe_curvature_met = false;
        LSState accepted_state;

        // ── Step 1: try α = 1 ─────────────────────────────────────────────────
        auto st1 = ls_eval(1.0);
        if (st1 && st1->f <= phi0 + c1_w * dphi0)
        {
            accepted_state = *st1;
            step_accepted = true;
            wolfe_curvature_met = (std::abs(st1->df) <= -c2_w * dphi0);
        }

        // ── Step 2: zoom bisection on (0, 1) when Armijo fails at α=1 ─────────
        if (!step_accepted)
        {
            LSState state_lo{0.0, phi0, dphi0, g, x};
            double alpha_hi = 1.0;

            for (int j = 0; j < 20 && !step_accepted; ++j)
            {
                const double a_j = 0.5 * (state_lo.alpha + alpha_hi);
                auto st = ls_eval(a_j);
                if (!st)
                {
                    alpha_hi = a_j;
                    continue;
                } // SCF failed → shrink hi

                if (st->f > phi0 + c1_w * a_j * dphi0 || st->f >= state_lo.f)
                {
                    alpha_hi = a_j; // Armijo violated or not improving → shrink hi
                }
                else
                {
                    if (std::abs(st->df) <= -c2_w * dphi0)
                    {
                        // Strong Wolfe — ideal
                        accepted_state = *st;
                        step_accepted = true;
                        wolfe_curvature_met = true;
                    }
                    else
                    {
                        // Armijo satisfied; accept even without curvature
                        accepted_state = *st;
                        step_accepted = true;
                    }
                    if (st->df * (alpha_hi - state_lo.alpha) >= 0.0)
                        alpha_hi = state_lo.alpha;
                    state_lo = *st;
                }
            }
            // Fallback: accept best lo found in zoom if it satisfies Armijo
            if (!step_accepted && state_lo.alpha > 0.0 &&
                state_lo.f <= phi0 + c1_w * state_lo.alpha * dphi0)
            {
                accepted_state = state_lo;
                step_accepted = true;
            }
        }

        // ── Step 3: pure Armijo backtracking if zoom also failed ──────────────
        if (!step_accepted)
        {
            for (double a = 0.5; a > 1e-10 && !step_accepted; a *= 0.5)
            {
                auto st = ls_eval(a);
                if (st && st->f <= phi0 + c1_w * a * dphi0)
                {
                    accepted_state = *st;
                    step_accepted = true;
                }
            }
        }

        // ── Accept or give up ─────────────────────────────────────────────────
        if (step_accepted)
        {
            const Eigen::VectorXd s = accepted_state.x - x;
            const Eigen::VectorXd y = accepted_state.g - g;
            const double sy = s.dot(y);

            x = accepted_state.x;
            g = accepted_state.g;
            E = accepted_state.f;
            result.energies.push_back(E);

            // Only update L-BFGS history when curvature is positive.
            // With strong Wolfe this is guaranteed; otherwise use the guard.
            const double curvature_floor = 1.0e-8 * s.norm() * y.norm();
            if (wolfe_curvature_met || sy > curvature_floor)
            {
                s_hist.push_back(s);
                y_hist.push_back(y);
                rho_hist.push_back(1.0 / sy);
                if (static_cast<int>(s_hist.size()) > lbfgs_m)
                {
                    s_hist.pop_front();
                    y_hist.pop_front();
                    rho_hist.pop_front();
                }
            }

            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                         std::format("Opt Step {} :", iter + 1),
                                         std::format("E = {:.10f} Eh   max|g| = {:.3e}   rms|g| = {:.3e}",
                                                     E,
                                                     g.cwiseAbs().maxCoeff(),
                                                     std::sqrt(g.squaredNorm() / static_cast<double>(g.size()))));
            _log_step_geometry(calc);
        }
        else
        {
            // All line search strategies failed — restore geometry and stop
            for (std::size_t a = 0; a < natoms; ++a)
            {
                calc._molecule._standard(a, 0) = x[a * 3 + 0];
                calc._molecule._standard(a, 1) = x[a * 3 + 1];
                calc._molecule._standard(a, 2) = x[a * 3 + 2];
            }
            auto restore_res = gradient_runner(calc);
            if (!restore_res)
                return std::unexpected("GeomOpt line search failed and geometry restore failed: " + restore_res.error());
            return std::unexpected("GeomOpt line search failed: unable to find an acceptable step");
        }
    }

    // Final convergence check
    const double gmax = g.cwiseAbs().maxCoeff();
    if (gmax < grad_tol)
        result.converged = true;

    result.energy = E;
    result.iterations = static_cast<int>(result.energies.size()) - 1;
    result.grad_max = gmax;
    result.grad_rms = std::sqrt(g.squaredNorm() / static_cast<double>(g.size()));
    result.gradient = calc._results.gradient;

    // Store final coordinates (natoms × 3)
    result.final_coords = calc._molecule._standard;

    return result;
}

// ─── IC-based BFGS geometry optimizer ────────────────────────────────────────
//
// Algorithm:
//   1. Build redundant GIC system (bonds, bends, torsions).
//   2. At each step, compute IC gradient g_q = G⁺ B g_x.
//   3. Take BFGS quasi-Newton step Δq = -H_IC⁻¹ g_q with step limiting.
//   4. Back-transform Δq → Δx via microiterations.
//   5. Run SCF+gradient at new geometry; BFGS update of H_IC.
//   6. Convergence on max Cartesian gradient component.
//
// Initial diagonal Hessian (Schlegel 1984):
//   H_ii = 0.5 (stretch), 0.2 (bend), 0.1 (torsion)  [Ha/Bohr² or Ha/rad²]

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_geomopt_ic(
    HartreeFock::Calculator &calc)
{
    return run_geomopt_ic(calc, _run_sp_gradient_hf);
}

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_geomopt_ic(
    HartreeFock::Calculator &calc,
    const GradientRunner &gradient_runner)
{
    const std::size_t natoms = calc._molecule.natoms;
    const int max_iter = calc._geomopt_max_iter;
    const double grad_tol = calc._geomopt_grad_tol;

    GeomOptResult result;
    result.energies.reserve(max_iter + 1);

    // ── Build IC system ───────────────────────────────────────────────────────
    auto ics = IntCoordSystem::build(calc._molecule._standard,
                                     calc._molecule.atomic_numbers);
    int nq = ics.nics();

    if (nq == 0)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                     "IC System :", "No internal coordinates found — falling back to Cartesian optimizer");
        return run_geomopt(calc, gradient_runner);
    }

    // Count each type for the log message
    int n_stretch = 0, n_bend = 0, n_torsion = 0;
    for (const auto &ic : ics.coords)
    {
        if (ic.type == ICType::Stretch)
            ++n_stretch;
        else if (ic.type == ICType::Bend)
            ++n_bend;
        else
            ++n_torsion;
    }
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "IC System :",
                                 std::format("{} stretches, {} bends, {} torsions ({} total)",
                                             n_stretch, n_bend, n_torsion, nq));

    // ── Constraint setup ──────────────────────────────────────────────────────
    std::vector<bool> ic_frozen(nq, false);
    std::vector<bool> atom_frozen(natoms, false);

    for (const auto &con : calc._constraints)
    {
        const int a0 = con.atoms[0] - 1;
        const int a1 = (con.atoms[1] >= 0) ? con.atoms[1] - 1 : -1;
        const int a2 = (con.atoms[2] >= 0) ? con.atoms[2] - 1 : -1;
        const int a3 = (con.atoms[3] >= 0) ? con.atoms[3] - 1 : -1;

        if (con.type == HartreeFock::GeomConstraint::Type::FrozenAtom)
        {
            if (a0 >= 0 && a0 < (int)natoms)
                atom_frozen[a0] = true;
            continue;
        }

        InternalCoord ic;
        if (con.type == HartreeFock::GeomConstraint::Type::Bond)
        {
            ic.type = ICType::Stretch;
            ic.atoms = {a0, a1, -1, -1};
        }
        else if (con.type == HartreeFock::GeomConstraint::Type::Angle)
        {
            ic.type = ICType::Bend;
            ic.atoms = {a0, a1, a2, -1};
        }
        else
        {
            ic.type = ICType::Torsion;
            ic.atoms = {a0, a1, a2, a3};
        }
        const int idx = ics.add_coord(ic);
        if (idx >= (int)ic_frozen.size())
            ic_frozen.resize(idx + 1, false);
        ic_frozen[idx] = true;
    }
    nq = ics.nics();

    if (!calc._constraints.empty())
    {
        int n_frozen_ic = 0, n_frozen_atom = 0;
        for (bool f : ic_frozen)
            if (f)
                ++n_frozen_ic;
        for (bool f : atom_frozen)
            if (f)
                ++n_frozen_atom;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Constraints :",
                                     std::format("{} IC(s) frozen, {} atom(s) frozen", n_frozen_ic, n_frozen_atom));
    }

    // ── Initial SCF + gradient ────────────────────────────────────────────────
    Eigen::MatrixXd xyz = calc._molecule._standard;
    auto g_cart_res = gradient_runner(calc);
    if (!g_cart_res)
        return std::unexpected(g_cart_res.error());
    Eigen::VectorXd g_cart = std::move(*g_cart_res);
    // Zero frozen-atom gradient contributions
    for (std::size_t a = 0; a < natoms; ++a)
        if (atom_frozen[a])
            g_cart.segment(static_cast<int>(a) * 3, 3).setZero();
    double E = calc.current_total_energy();
    result.energies.push_back(E);

    Eigen::VectorXd g_ic = ics.cart_to_ic_grad(xyz, g_cart);
    const double g_rms = std::sqrt(g_cart.squaredNorm() /
                                   static_cast<double>(g_cart.size()));
    const double g_ic_rms = std::sqrt(g_ic.squaredNorm() /
                                      static_cast<double>(nq));

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Opt Step 0 :",
                                 std::format("E = {:.10f} Eh   max|g| = {:.3e}   rms|g| = {:.3e}   rms|g_ic| = {:.3e}",
                                             E,
                                             g_cart.cwiseAbs().maxCoeff(),
                                             g_rms,
                                             g_ic_rms));
    _log_step_geometry(calc);

    // ── Initial diagonal Hessian ──────────────────────────────────────────────
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(nq, nq);
    for (int i = 0; i < nq; ++i)
    {
        switch (ics.coords[i].type)
        {
        case ICType::Stretch:
            H(i, i) = 0.5;
            break;
        case ICType::Bend:
            H(i, i) = 0.2;
            break;
        case ICType::Torsion:
            H(i, i) = 0.1;
            break;
        }
    }

    for (int iter = 0; iter < max_iter; ++iter)
    {
        // ── Convergence check ─────────────────────────────────────────────────
        const double gmax = g_cart.cwiseAbs().maxCoeff();
        if (gmax < grad_tol)
        {
            result.converged = true;
            break;
        }

        // Zero constrained IC gradient components before solve
        for (int c = 0; c < nq; ++c)
            if (ic_frozen[c])
                g_ic[c] = 0.0;

        // ── Quasi-Newton step in IC space ─────────────────────────────────────
        // Use LDLt for the (possibly indefinite after BFGS) matrix.
        // If LDLT fails or gives a bad direction, fall back to negative gradient.
        Eigen::VectorXd dq = -H.ldlt().solve(g_ic);

        // Guard: if step doesn't look like descent, use steepest descent in IC
        if (dq.dot(g_ic) > 0.0)
            dq = -g_ic;

        // ── Step limiting (trust-radius style) ────────────────────────────────
        // Max displacement: 0.3 Bohr for stretches, 0.3 rad for angles
        double scale = 1.0;
        for (int i = 0; i < nq; ++i)
        {
            const double limit = (ics.coords[i].type == ICType::Stretch)
                                     ? 0.3
                                     : 0.3;
            if (std::abs(dq[i]) > limit)
                scale = std::max(scale, std::abs(dq[i]) / limit);
        }
        if (scale > 1.0)
            dq /= scale;

        // Zero constrained IC step components
        for (int c = 0; c < nq; ++c)
            if (ic_frozen[c])
                dq[c] = 0.0;

        // ── Back-transform to Cartesian + energy-decrease line search ─────────
        // Halve the IC step until energy decreases, with a minimum-alpha fallback.
        const Eigen::VectorXd dq_full = dq;

        Eigen::MatrixXd xyz_trial;
        Eigen::VectorXd g_cart_trial;
        double trial_energy = E + 1.0;
        bool step_ok = false;
        double alpha = 1.0;

        for (int ls = 0; ls < 20 && !step_ok; ++ls)
        {
            Eigen::VectorXd dq_try = alpha * dq_full;
            xyz_trial = ics.ic_to_cart_step(xyz, dq_try);

            for (std::size_t a = 0; a < natoms; ++a)
            {
                calc._molecule._standard(a, 0) = xyz_trial(a, 0);
                calc._molecule._standard(a, 1) = xyz_trial(a, 1);
                calc._molecule._standard(a, 2) = xyz_trial(a, 2);
            }
            auto g_cart_trial_res = gradient_runner(calc);
            if (!g_cart_trial_res)
            {
                alpha *= 0.5;
                continue;
            }
            g_cart_trial = std::move(*g_cart_trial_res);
            // Zero frozen-atom gradient contributions
            for (std::size_t a = 0; a < natoms; ++a)
                if (atom_frozen[a])
                    g_cart_trial.segment(static_cast<int>(a) * 3, 3).setZero();
            trial_energy = calc.current_total_energy();
            if (trial_energy < E)
                step_ok = true;
            else if (alpha < GEOMOPT_LINE_SEARCH_MIN_ALPHA)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                             std::format("Opt Step {} :", iter + 1),
                                             "line search hit alpha floor without decreasing the energy");
                break;
            }
            else
                alpha *= 0.5;
        }

        if (!step_ok)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         std::format("Opt Step {} :", iter + 1), "line search failed; restoring geometry");
            for (std::size_t a = 0; a < natoms; ++a)
            {
                calc._molecule._standard(a, 0) = xyz(a, 0);
                calc._molecule._standard(a, 1) = xyz(a, 1);
                calc._molecule._standard(a, 2) = xyz(a, 2);
            }
            return std::unexpected("GeomOpt line search failed in internal coordinates");
        }

        Eigen::VectorXd g_ic_trial = ics.cart_to_ic_grad(xyz_trial, g_cart_trial);
        // Zero constrained IC gradient components
        for (int c = 0; c < nq; ++c)
            if (ic_frozen[c])
                g_ic_trial[c] = 0.0;

        // ── BFGS Hessian update in IC space ───────────────────────────────────
        // s_bfgs = actual IC displacement; y_bfgs = gradient change
        Eigen::VectorXd q_old = ics.values(xyz);
        Eigen::VectorXd q_trial = ics.values(xyz_trial);
        Eigen::VectorXd s_bfgs(nq);
        for (int i = 0; i < nq; ++i)
        {
            s_bfgs[i] = q_trial[i] - q_old[i];
            if (ics.coords[i].type == ICType::Torsion)
            {
                while (s_bfgs[i] > std::numbers::pi)
                    s_bfgs[i] -= 2.0 * std::numbers::pi;
                while (s_bfgs[i] < -std::numbers::pi)
                    s_bfgs[i] += 2.0 * std::numbers::pi;
            }
        }
        Eigen::VectorXd y_bfgs = g_ic_trial - g_ic;
        // Zero constrained IC components before BFGS update
        for (int c = 0; c < nq; ++c)
        {
            if (ic_frozen[c])
            {
                s_bfgs[c] = 0.0;
                y_bfgs[c] = 0.0;
            }
        }
        const double sy = s_bfgs.dot(y_bfgs);

        // BFGS update: H_new = H - (H s sᵀ H)/(sᵀ H s) + (y yᵀ)/(sᵀ y)
        // Only update when curvature condition holds (sy > 0)
        if (sy > 1e-10)
        {
            const Eigen::VectorXd Hs = H * s_bfgs;
            const double sHs = s_bfgs.dot(Hs);
            H += (y_bfgs * y_bfgs.transpose()) / sy - (Hs * Hs.transpose()) / sHs;
        }

        // ── Accept step ───────────────────────────────────────────────────────
        xyz = xyz_trial;
        g_cart = g_cart_trial;
        g_ic = g_ic_trial;
        E = trial_energy;
        result.energies.push_back(E);
        const double g_rms_step = std::sqrt(g_cart.squaredNorm() /
                                            static_cast<double>(g_cart.size()));
        const double g_ic_rms_step = std::sqrt(g_ic.squaredNorm() /
                                               static_cast<double>(nq));

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                     std::format("Opt Step {} :", iter + 1),
                                     std::format("E = {:.10f} Eh   max|g| = {:.3e}   rms|g| = {:.3e}   rms|g_ic| = {:.3e}",
                                                 E,
                                                 g_cart.cwiseAbs().maxCoeff(),
                                                 g_rms_step,
                                                 g_ic_rms_step));
        _log_step_geometry(calc);
    }

    // Final convergence check
    const double gmax = g_cart.cwiseAbs().maxCoeff();
    if (gmax < grad_tol)
        result.converged = true;

    result.energy = E;
    result.iterations = static_cast<int>(result.energies.size()) - 1;
    result.grad_max = gmax;
    result.grad_rms = std::sqrt(g_cart.squaredNorm() /
                                static_cast<double>(natoms * 3));
    result.gradient = calc._results.gradient;
    result.final_coords = calc._molecule._standard;

    return result;
}

// ─── Transition-state search (docs/IRC_SCOPE.md step 1) ─────────────────────

void HartreeFock::Opt::bofill_update(Eigen::MatrixXd &H, const Eigen::VectorXd &s, const Eigen::VectorXd &y)
{
    const Eigen::VectorXd xi = y - H * s;
    const double xs = xi.dot(s);
    const double xx = xi.squaredNorm();
    const double ss = s.squaredNorm();
    if (ss < 1e-20 || xx < 1e-20)
        return; // no step, or the model already predicts y exactly
    // φ·ΔH_MS = φ ξξᵀ/(ξᵀs) written without dividing by ξᵀs, which may vanish.
    const double phi = xs * xs / (xx * ss);
    const Eigen::MatrixXd psb = (xi * s.transpose() + s * xi.transpose()) / ss -
                                (xs / (ss * ss)) * (s * s.transpose());
    H += (xs / (xx * ss)) * (xi * xi.transpose()) + (1.0 - phi) * psb;
}

HartreeFock::Opt::GradientRunner HartreeFock::Opt::scf_gradient_runner()
{
    return _run_sp_gradient_hf;
}

Eigen::MatrixXd HartreeFock::Opt::internal_displacement_basis(const Eigen::MatrixXd &xyz,
                                                              const Eigen::VectorXd &masses)
{
    const Eigen::Index n = xyz.rows();
    const Eigen::VectorXd m = masses.size() == n ? masses : Eigen::VectorXd::Ones(n);
    const Eigen::RowVector3d centre = (m.asDiagonal() * xyz).colwise().sum() / m.sum();
    Eigen::MatrixXd tr = Eigen::MatrixXd::Zero(3 * n, 6);
    for (Eigen::Index a = 0; a < n; ++a)
    {
        const double w = std::sqrt(m(a));
        const Eigen::RowVector3d r = xyz.row(a) - centre;
        for (int k = 0; k < 3; ++k)
            tr(3 * a + k, k) = w;
        // Infinitesimal rotations about x, y and z: e_k × r.
        tr(3 * a + 1, 3) = -w * r(2);
        tr(3 * a + 2, 3) = w * r(1);
        tr(3 * a + 0, 4) = w * r(2);
        tr(3 * a + 2, 4) = -w * r(0);
        tr(3 * a + 0, 5) = -w * r(1);
        tr(3 * a + 1, 5) = w * r(0);
    }
    // The pivoted QR's rank drops the rotation about a linear molecule's axis.
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(tr);
    qr.setThreshold(1e-8);
    const Eigen::MatrixXd q = qr.householderQ();
    return q.rightCols(3 * n - qr.rank());
}

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_tsopt(
    HartreeFock::Calculator &calc,
    const Eigen::MatrixXd &hessian0)
{
    return run_tsopt(calc, _run_sp_gradient_hf, hessian0);
}

std::expected<HartreeFock::Opt::GeomOptResult, std::string> HartreeFock::Opt::run_tsopt(
    HartreeFock::Calculator &calc,
    const GradientRunner &gradient_runner,
    const Eigen::MatrixXd &hessian0)
{
    const Eigen::Index natoms = static_cast<Eigen::Index>(calc._molecule.natoms);
    const Eigen::Index n3 = 3 * natoms;
    const int max_iter = calc._geomopt_max_iter;
    const double grad_tol = calc._geomopt_grad_tol;
    const double disp_tol = 4.0 * grad_tol; // Bohr; Gaussian's force:displacement ratio
    if (hessian0.rows() != n3 || hessian0.cols() != n3)
        return std::unexpected("TS search: the Hessian is not 3N × 3N");

    // ponytail: trust radius in Bohr on the whole step; every step is accepted.
    // Reject steps with a bad ratio if a search is seen to wander.
    constexpr double trust_max = 0.3, trust_min = 1e-3;
    double trust = 0.1;

    const auto set_geometry = [&](const Eigen::VectorXd &x) {
        for (Eigen::Index a = 0; a < natoms; ++a)
            for (int k = 0; k < 3; ++k)
                calc._molecule._standard(a, k) = x[3 * a + k];
    };
    Eigen::VectorXd x(n3);
    for (Eigen::Index a = 0; a < natoms; ++a)
        for (int k = 0; k < 3; ++k)
            x[3 * a + k] = calc._molecule._standard(a, k);

    auto g_res = gradient_runner(calc);
    if (!g_res)
        return std::unexpected(g_res.error());
    Eigen::VectorXd g = std::move(*g_res);
    double E = calc.current_total_energy();

    GeomOptResult result;
    result.energies.push_back(E);
    Eigen::MatrixXd H = 0.5 * (hessian0 + hessian0.transpose());
    Eigen::VectorXd previous_mode;
    double last_step_max = 0.0; // a start that is already stationary converges at once

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "TS Step 0 :",
                                 std::format("E = {:.10f} Eh   max|g| = {:.3e}", E, g.cwiseAbs().maxCoeff()));
    _log_step_geometry(calc);

    const auto converged = [&] { return g.cwiseAbs().maxCoeff() < grad_tol && last_step_max < disp_tol; };
    for (int iter = 0; iter < max_iter && !converged(); ++iter)
    {
        // Hessian eigenvectors in the internal displacements, as Cartesian columns.
        const Eigen::MatrixXd V = internal_displacement_basis(x.reshaped<Eigen::RowMajor>(natoms, 3));
        if (V.cols() == 0)
            return std::unexpected("TS search: the molecule has no internal coordinates");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(V.transpose() * H * V);
        const Eigen::VectorXd b = es.eigenvalues();
        const Eigen::MatrixXd U = V * es.eigenvectors();
        const Eigen::VectorXd F = U.transpose() * g;
        const Eigen::Index m = b.size();

        // The mode to climb: the lowest at the start, then the previous one's successor.
        Eigen::Index k = 0;
        if (previous_mode.size() == n3)
            (U.transpose() * previous_mode).cwiseAbs().maxCoeff(&k);

        // Maximize along k (the upper root of its 2×2 RFO matrix); minimize along
        // the rest (the lowest root of their augmented Hessian).
        const double lambda_p = 0.5 * b[k] + 0.5 * std::sqrt(b[k] * b[k] + 4.0 * F[k] * F[k]);
        Eigen::MatrixXd aug = Eigen::MatrixXd::Zero(m, m);
        for (Eigen::Index i = 0, j = 0; i < m; ++i)
        {
            if (i == k)
                continue;
            aug(j, j) = b[i];
            aug(j, m - 1) = aug(m - 1, j) = F[i];
            ++j;
        }
        const double lambda_n = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(aug, Eigen::EigenvaluesOnly).eigenvalues()[0];

        Eigen::VectorXd step = Eigen::VectorXd::Zero(n3);
        for (Eigen::Index i = 0; i < m; ++i)
            if (std::abs(F[i]) > 1e-14) // a zero force leaves its mode alone (and keeps symmetry)
                step -= F[i] / (b[i] - (i == k ? lambda_p : lambda_n)) * U.col(i);
        if (const double norm = step.norm(); norm > trust)
            step *= trust / norm;
        const double predicted = g.dot(step) + 0.5 * step.dot(H * step);

        set_geometry(x + step);
        auto g_new_res = gradient_runner(calc);
        if (!g_new_res)
        {
            set_geometry(x);
            trust *= 0.5;
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, std::format("TS Step {} :", iter + 1),
                                         std::format("gradient failed ({}); trust radius {:.4f} Bohr",
                                                     g_new_res.error(), trust));
            if (trust < trust_min)
                return std::unexpected("TS search: " + g_new_res.error());
            continue;
        }
        const double E_new = calc.current_total_energy();
        // The ratio test means nothing once the predicted change is at the
        // noise of the energy: near convergence it collapsed the radius (HCN).
        if (std::abs(predicted) > 1e-6)
        {
            const double ratio = (E_new - E) / predicted;
            if (ratio > 0.75 && ratio < 1.25 && step.norm() > 0.9 * trust)
                trust = std::min(2.0 * trust, trust_max);
            else if (ratio < 0.25 || ratio > 1.75)
                trust = std::max(0.5 * trust, trust_min);
        }

        bofill_update(H, step, *g_new_res - g);
        previous_mode = U.col(k);
        x += step;
        g = std::move(*g_new_res);
        E = E_new;
        last_step_max = step.cwiseAbs().maxCoeff();
        result.energies.push_back(E);

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, std::format("TS Step {} :", iter + 1),
                                     std::format("E = {:.10f} Eh   max|g| = {:.3e}   max|dx| = {:.3e}   "
                                                 "climbing mode {} (eigenvalue {:+.4e})   trust {:.4f}",
                                                 E, g.cwiseAbs().maxCoeff(), last_step_max, k + 1, b[k], trust));
        _log_step_geometry(calc);
    }

    result.converged = converged();
    result.energy = E;
    result.iterations = static_cast<int>(result.energies.size()) - 1;
    result.grad_max = g.cwiseAbs().maxCoeff();
    result.grad_rms = std::sqrt(g.squaredNorm() / static_cast<double>(n3));
    result.gradient = calc._results.gradient;
    result.final_coords = calc._molecule._standard;
    return result;
}
