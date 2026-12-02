// RI 3c/2c second derivatives against finite differences
// (docs/RI_JK_HESSIAN.md, second-derivative loops).
//
// compute_3c_eri_deriv2 / compute_2c_eri_deriv2 run the second-derivative
// block kernel on the unit-function RI requests. Each (x, y) block must equal
// the five-point difference along x of the analytic first derivative along y
// (compute_3c_eri_deriv / compute_2c_eri_deriv, gated in
// planck-ri-3c-derivative-fd), every element. Also: translational invariance
// (Σ_atoms over either index vanishes) and x ↔ y symmetry.
//
// Water, distorted to C1 so no block vanishes by symmetry, cc-pVDZ (d on O)
// against two aux sets: cc-pVDZ-RIFIT and def2-universal-JKFIT.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "base/types.h"
#include "basis/basis.h"
#include "basis/rifit.h"
#include "post_hf/ri/ri_eri.h"
#include "require_boys_library.h"

namespace
{
    namespace RI = HartreeFock::Correlation::RI;
    using Tensors = std::vector<Eigen::MatrixXd>;

    bool g_ok = true;
    void fail(const std::string &m)
    {
        std::cerr << "FAIL: " << m << '\n';
        g_ok = false;
    }

    std::filesystem::path repo_root()
    {
        if (const char *env = std::getenv("BASIS_PATH"); env && *env)
            return std::filesystem::path(env).parent_path();
        return std::filesystem::current_path();
    }

    HartreeFock::Calculator make_calc(const std::filesystem::path &root, const std::string &aux_name,
                                      const Eigen::MatrixXd &geom)
    {
        HartreeFock::Molecule mol;
        mol.natoms = 3;
        mol.atomic_numbers.resize(3);
        mol.atomic_numbers << 8, 1, 1;
        mol._standard = geom;
        mol._standard_is_bohr = true;
        HartreeFock::Calculator calc;
        calc._molecule = mol;
        const auto dir = root / "basis-sets";
        if (auto b = HartreeFock::BasisFunctions::read_gbs_basis((dir / "cc-pVDZ").string(), mol,
                                                                 HartreeFock::BasisType::Cartesian))
            calc._shells = std::move(*b);
        if (auto a = HartreeFock::BasisFunctions::read_ri_basis((dir / aux_name).string(), mol))
            calc._ri_aux_basis = std::make_shared<HartreeFock::AuxBasis>(std::move(*a));
        return calc;
    }

    // Worst |analytic − FD| over every element of every (x, y) block, and the
    // largest analytic element (the scale the error is read against).
    struct Check
    {
        double worst = 0.0, scale = 0.0, invariance = 0.0, asymmetry = 0.0;
    };

    template <typename First>
    Check check(const Tensors &d2, std::size_t natoms, First &&first)
    {
        const std::size_t n = 3 * natoms;
        const double h = 1e-3; // Bohr
        Check c;
        for (std::size_t x = 0; x < n; ++x)
        {
            const std::size_t a = x / 3;
            const int ax = static_cast<int>(x % 3);
            const auto at = [&](double step) { return first(a, ax, step); };
            const Tensors p2 = at(2 * h), p1 = at(h), m1 = at(-h), m2 = at(-2 * h);
            for (std::size_t y = 0; y < n; ++y)
            {
                const Eigen::MatrixXd fd = (-p2[y] + 8.0 * p1[y] - 8.0 * m1[y] + m2[y]) / (12.0 * h);
                const Eigen::MatrixXd &an = d2[x * n + y];
                c.worst = std::max(c.worst, (an - fd).cwiseAbs().maxCoeff());
                c.scale = std::max(c.scale, an.cwiseAbs().maxCoeff());
                c.asymmetry = std::max(c.asymmetry, (an - d2[y * n + x]).cwiseAbs().maxCoeff());
            }
        }
        for (int p = 0; p < 3; ++p)
            for (std::size_t y = 0; y < n; ++y)
            {
                Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(d2[0].rows(), d2[0].cols());
                for (std::size_t a = 0; a < natoms; ++a)
                    sum += d2[(3 * a + static_cast<std::size_t>(p)) * n + y];
                c.invariance = std::max(c.invariance, sum.cwiseAbs().maxCoeff());
            }
        return c;
    }

    void report(const std::string &what, const Check &c)
    {
        std::cout << "  " << what << ": worst |analytic - FD| = " << c.worst << " (max element " << c.scale
                  << "), translational residual " << c.invariance << ", max |d2_xy - d2_yx| " << c.asymmetry
                  << '\n';
        if (c.scale < 1e-3)
            fail(what + ": second derivatives are ~0, the gate exercises nothing");
        if (c.worst > 1e-8)
            fail(what + ": analytic second derivative disagrees with FD (> 1e-8)");
        if (c.invariance > 1e-10)
            fail(what + ": translational invariance violated (> 1e-10)");
        if (c.asymmetry > 1e-10)
            fail(what + ": second derivative not symmetric in x, y (> 1e-10)");
    }
}

int main()
{
    if (!require_boys_library())
        return 1;
    const auto root = repo_root();

    Eigen::MatrixXd geom(3, 3); // water, distorted to C1
    geom << 0.03, -0.02, 0.117176, 0.05, 0.757005, -0.468704, -0.04, -0.737005, -0.498704;
    geom *= ANGSTROM_TO_BOHR;

    for (const std::string aux : {"cc-pVDZ-RIFIT", "def2-universal-JKFIT"})
    {
        std::cout << aux << '\n';
        const auto calc = make_calc(root, aux, geom);
        if (!calc._ri_aux_basis || calc._shells.nbasis() == 0)
        {
            fail(aux + ": basis or aux basis did not load");
            continue;
        }
        const auto displaced = [&](std::size_t a, int ax, double step)
        {
            Eigen::MatrixXd g = geom;
            g(static_cast<Eigen::Index>(a), ax) += step;
            return make_calc(root, aux, g);
        };

        auto d2J = RI::compute_3c_eri_deriv2(calc);
        if (!d2J)
            fail(aux + ": compute_3c_eri_deriv2: " + d2J.error());
        else
            report("3c", check(*d2J, 3, [&](std::size_t a, int ax, double s)
                               { return *RI::compute_3c_eri_deriv(displaced(a, ax, s)); }));

        // The ip1 block pass, scattered to atoms, is the first
        // derivative (aux leg by translational invariance, so roundoff only).
        {
            auto from_ip1 = RI::compute_3c_eri_deriv_from_ip1(calc);
            auto ref = RI::compute_3c_eri_deriv(calc);
            if (!from_ip1 || !ref)
                fail(aux + ": ip1 pass or first derivative failed");
            else
            {
                double worst = 0.0, scale = 0.0;
                for (std::size_t x = 0; x < ref->size(); ++x)
                {
                    worst = std::max(worst, ((*from_ip1)[x] - (*ref)[x]).cwiseAbs().maxCoeff());
                    scale = std::max(scale, (*ref)[x].cwiseAbs().maxCoeff());
                }
                std::cout << "  ip1: worst |scattered - first derivative| = " << worst << " (max element "
                          << scale << ")\n";
                if (scale < 1e-3 || worst > 1e-12 * scale)
                    fail(aux + ": ip1 block pass does not reproduce compute_3c_eri_deriv");
            }
        }

        auto d2V = RI::compute_2c_eri_deriv2(calc);
        if (!d2V)
            fail(aux + ": compute_2c_eri_deriv2: " + d2V.error());
        else
            report("2c", check(*d2V, 3, [&](std::size_t a, int ax, double s)
                               { return *RI::compute_2c_eri_deriv(displaced(a, ax, s)); }));
    }

    if (g_ok)
        std::cout << "PASS: ri_derivative2_fd\n";
    return g_ok ? 0 : 1;
}
