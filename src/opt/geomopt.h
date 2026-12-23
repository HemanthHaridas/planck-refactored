#ifndef HF_GEOMOPT_H
#define HF_GEOMOPT_H

#include "base/types.h"
#include "solvation/pcm.h"
#include <Eigen/Core>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace HartreeFock
{
    namespace Opt
    {
        using GradientRunner = std::function<std::expected<Eigen::VectorXd, std::string>(HartreeFock::Calculator &)>;

        struct ScfAtGeometry
        {
            std::vector<HartreeFock::ShellPair> shell_pairs;
            HartreeFock::Solvation::PCMState pcm; // disabled without solvation
        };

        // Moves calc to the geometry in calc._molecule._standard, rebuilding
        // basis, working state and PCM cavity, and converges the SCF there.
        // warm_start seeds it with the previous converged density.
        std::expected<ScfAtGeometry, std::string> run_scf_at_geometry(HartreeFock::Calculator &calc,
                                                                      bool warm_start);

        // SCF (+ MP2 when requested) and analytic gradient at the geometry in
        // calc._molecule._standard: rebuilds basis, working state and PCM cavity.
        // Returns natoms × 3 (Ha/Bohr) and stores it in calc._results.gradient.
        // warm_start seeds the SCF with the previous converged density.
        std::expected<Eigen::MatrixXd, std::string> run_scf_gradient(HartreeFock::Calculator &calc,
                                                                     bool warm_start);

        struct GeomOptResult
        {
            bool converged = false;
            double energy = 0.0;
            double grad_max = 0.0;
            double grad_rms = 0.0;
            int iterations = 0;
            Eigen::MatrixXd final_coords; // natoms × 3, Bohr
            Eigen::MatrixXd gradient;     // natoms × 3, Ha/Bohr at final geometry
            std::vector<double> energies; // per-step total energies
        };

        // Run geometry optimization starting from the initial geometry in calc.
        // Uses two-loop L-BFGS with Armijo backtracking line search.
        // On return, calc._molecule._standard holds the optimized geometry,
        // calc._results.gradient holds the gradient at the optimized geometry, and
        // calc._results.total_energy holds the final energy.
        std::expected<GeomOptResult, std::string> run_geomopt(HartreeFock::Calculator &calc);
        std::expected<GeomOptResult, std::string> run_geomopt(HartreeFock::Calculator &calc,
                                                              const GradientRunner &gradient_runner);

        // Run geometry optimization in generalized internal coordinates (GIC).
        // Uses BFGS Hessian update in redundant IC space with iterative
        // Cartesian back-transform.  Same return semantics as run_geomopt.
        std::expected<GeomOptResult, std::string> run_geomopt_ic(HartreeFock::Calculator &calc);
        std::expected<GeomOptResult, std::string> run_geomopt_ic(HartreeFock::Calculator &calc,
                                                                 const GradientRunner &gradient_runner);

        // Bofill's update of a Hessian that may be indefinite: the
        // Murtagh–Sargent (SR1) and Powell (PSB) updates mixed by
        // φ = (ξᵀs)² / (ξᵀξ sᵀs), ξ = y − H s. Unlike BFGS it keeps a negative
        // eigenvalue, so saddle searches and reaction paths use it.
        void bofill_update(Eigen::MatrixXd &H, const Eigen::VectorXd &s, const Eigen::VectorXd &y);

        // Orthonormal basis (3N × 3N−6, or 3N−5 when linear) of the Cartesian
        // displacements that are neither translations nor rotations of xyz
        // (natoms × 3, Bohr). With masses (amu, one per atom) the same in
        // mass-weighted Cartesians x = M^½ R, rotations about the centre of mass.
        Eigen::MatrixXd internal_displacement_basis(const Eigen::MatrixXd &xyz,
                                                    const Eigen::VectorXd &masses = Eigen::VectorXd());

        // The SCF (+ MP2) gradient runner every optimizer uses by default: the
        // flat atom-major gradient (3N, Ha/Bohr) at calc's geometry, warm-started.
        GradientRunner scf_gradient_runner();

        // Transition-state search (docs/IRC_SCOPE.md step 1): partitioned
        // rational-function optimization (Baker 1986) in Cartesians with
        // translations and rotations projected out. It maximizes along one
        // Hessian eigenvector (the lowest at the start, then the one overlapping
        // most with the previous step's) and minimizes along the rest, from the
        // exact Cartesian Hessian hessian0 (3N × 3N, Ha/Bohr²) at the current
        // geometry, updated with Bofill. Trust radius with a ratio test; every
        // step is taken. Converged when max|g| < geomopt_grad_tol and the last
        // step's largest component is below 4 × geomopt_grad_tol Bohr. Same
        // return semantics as run_geomopt; checking the result is a first-order
        // saddle is the caller's (a frequency run).
        std::expected<GeomOptResult, std::string> run_tsopt(HartreeFock::Calculator &calc,
                                                            const Eigen::MatrixXd &hessian0);
        std::expected<GeomOptResult, std::string> run_tsopt(HartreeFock::Calculator &calc,
                                                            const GradientRunner &gradient_runner,
                                                            const Eigen::MatrixXd &hessian0);
    } // namespace Opt
} // namespace HartreeFock

#endif // !HF_GEOMOPT_H
