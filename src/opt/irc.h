#ifndef HF_OPT_IRC_H
#define HF_OPT_IRC_H

// The intrinsic reaction coordinate (docs/IRC_SCOPE.md step 2): the
// steepest-descent path in mass-weighted Cartesians from a first-order saddle,
// by the Gonzalez–Schlegel second-order method (GS2, 1989/1990).

#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "freq/hessian.h"
#include "opt/geomopt.h"

namespace HartreeFock::Opt
{
    // The one saddle check (step 0), for the transition-state search's result
    // and the IRC's start: the normalized imaginary mode in mass-weighted
    // Cartesians (3N) of a Hessian whose vibrational analysis has exactly one
    // imaginary frequency, or why not, as a predicate ("has 2 imaginary
    // frequencies, …") for the caller to name its subject. Sign rule: forward is the direction in
    // which the mode's largest-magnitude component is positive (on a tie, the
    // lower index wins).
    std::expected<Eigen::VectorXd, std::string> saddle_mode(const HartreeFock::Freq::HessianResult &hessian);

    struct IrcResult
    {
        double ts_energy = 0.0;
        // The TS (direction 0), then each direction's points in path order.
        std::vector<HartreeFock::Calculator::Results::IrcPoint> points;
        // Each direction's last point minimized (point = the optimizer's
        // iterations; converged as GeomOptResult).
        std::vector<HartreeFock::Calculator::Results::IrcPoint> endpoints;
        std::vector<bool> endpoint_converged;
    };

    // GS2 from the saddle at calc's geometry, whose Cartesian Hessian (3N × 3N,
    // Ha/Bohr²) and vibrational analysis are `ts`. Per point: a pivot half a
    // step down the path (along the imaginary mode for the first point, along
    // −g after it), then the energy minimized on the hypersphere of radius
    // irc_step/2 about it, on a quadratic model with a Lagrange multiplier and
    // Bofill updates of the mass-weighted Hessian. Translations and rotations
    // are projected out of every step. A direction stops when max|g| <
    // geomopt_grad_tol, when the energy rises, when the path turns back (the
    // minimum lies within one step), or after irc_max_points. Its last point
    // is then minimized by the optimizer opt_coords selects, as an
    // optimization's is. calc ends back at the TS, with its energy, gradient
    // and frequencies published, and the path and the minima.
    std::expected<IrcResult, std::string> run_irc(HartreeFock::Calculator &calc, const GradientRunner &gradient_runner,
                                                  const HartreeFock::Freq::HessianResult &ts);
} // namespace HartreeFock::Opt

#endif // HF_OPT_IRC_H
