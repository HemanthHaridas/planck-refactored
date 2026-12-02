// Explicit RI-JK Hessian against finite differences
// (docs/RI_JK_HESSIAN_SCOPE.md step 3).
//
// build_ri_scf_two_electron_hessian(P) must equal the five-point difference of
// build_ri_scf_two_electron_gradient(P/2, P/2) at fixed P, with the RI caches
// rebuilt at every displaced geometry, every element. P is a fixed symmetric
// rank-9 density (not an SCF one: the identity holds for any P), so the
// exchange pairs and the Coulomb term are both exercised. C1 H2O2: water's
// C2v has too few independent components to tell the terms apart.
// Cartesian cc-pVDZ / cc-pVDZ-RIFIT and spherical 6-31G* / def2-universal-JKFIT.

#include <Eigen/Dense>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include "base/types.h"
#include "basis/basis.h"
#include "post_hf/ri/ri_eri.h"
#include "require_boys_library.h"

namespace
{
    namespace RI = HartreeFock::Correlation::RI;

    std::filesystem::path repo_root()
    {
        if (const char *env = std::getenv("BASIS_PATH"); env && *env)
            return std::filesystem::path(env).parent_path();
        return std::filesystem::current_path();
    }

    struct Case
    {
        std::string basis, aux;
        HartreeFock::BasisType type;
    };

    std::expected<HartreeFock::Calculator, std::string> make_calc(const std::filesystem::path &root, const Case &c,
                                                                 const Eigen::MatrixXd &geom)
    {
        HartreeFock::Molecule mol;
        mol.natoms = 4;
        mol.atomic_numbers.resize(4);
        mol.atomic_numbers << 8, 8, 1, 1;
        mol._standard = geom;
        mol._standard_is_bohr = true;
        HartreeFock::Calculator calc;
        calc._molecule = mol;
        const auto dir = root / "basis-sets";
        auto b = HartreeFock::BasisFunctions::read_gbs_basis((dir / c.basis).string(), mol, c.type);
        if (!b)
            return std::unexpected(b.error());
        calc._shells = std::move(*b);
        calc._scf._ri_jk = true;
        calc._mp2.ri_basis_name = c.aux;
        calc._mp2.ri_basis_path = dir.string();
        if (auto ok = RI::ensure_ri_3c_ready(calc); !ok)
            return std::unexpected(ok.error());
        return calc;
    }
}

int main()
{
    if (!require_boys_library())
        return 1;
    const auto root = repo_root();
    bool ok = true;

    Eigen::MatrixXd geom(4, 3); // H2O2, C1
    geom << 0.02, 0.71, 0.05, -0.03, -0.69, -0.06, 0.91, 0.86, -0.31, -0.79, -0.92, 0.47;
    geom *= ANGSTROM_TO_BOHR;

    for (const Case c : {Case{"cc-pVDZ", "cc-pVDZ-RIFIT", HartreeFock::BasisType::Cartesian},
                         Case{"6-31g*", "def2-universal-JKFIT", HartreeFock::BasisType::Spherical}})
    {
        std::cout << c.basis << " / " << c.aux << '\n';
        auto calc = make_calc(root, c, geom);
        if (!calc)
        {
            std::cerr << "FAIL: setup: " << calc.error() << '\n';
            ok = false;
            continue;
        }
        const Eigen::Index n = static_cast<Eigen::Index>(calc->working_nbasis());
        std::srand(7);
        const Eigen::MatrixXd Co = 0.3 * Eigen::MatrixXd::Random(n, 9);
        const Eigen::MatrixXd P = 2.0 * Co * Co.transpose();
        const Eigen::MatrixXd half = 0.5 * P;

        auto H = RI::build_ri_scf_two_electron_hessian(*calc, P);
        if (!H)
        {
            std::cerr << "FAIL: " << H.error() << '\n';
            ok = false;
            continue;
        }

        const double h = 1e-3; // Bohr
        const Eigen::Index ncoord = 12;
        Eigen::MatrixXd fd(ncoord, ncoord);
        for (Eigen::Index x = 0; x < ncoord; ++x)
        {
            const auto grad = [&](double step)
            {
                Eigen::MatrixXd g = geom;
                g(x / 3, x % 3) += step;
                auto cd = make_calc(root, c, g);
                Eigen::MatrixXd G = *RI::build_ri_scf_two_electron_gradient(*cd, half, half);
                Eigen::MatrixXd Gt = G.transpose(); // row-major atom, axis → 3a + q
                return Eigen::VectorXd(Eigen::Map<Eigen::VectorXd>(Gt.data(), ncoord));
            };
            fd.row(x) = ((-grad(2 * h) + 8.0 * grad(h) - 8.0 * grad(-h) + grad(-2 * h)) / (12.0 * h)).transpose();
        }
        const double worst = (*H - fd).cwiseAbs().maxCoeff(), scale = H->cwiseAbs().maxCoeff();
        const double asym = (*H - H->transpose()).cwiseAbs().maxCoeff();
        std::cout << "  worst |analytic - FD| = " << worst << " (max element " << scale << "), max |H - Hᵀ| "
                  << asym << '\n';
        if (scale < 1e-2 || worst > 1e-7 || asym > 1e-9)
        {
            std::cerr << "FAIL: " << c.basis << ": RI-JK Hessian disagrees with FD of the RI-JK gradient\n";
            ok = false;
        }
    }
    if (ok)
        std::cout << "PASS: ri_jk_hessian_fd\n";
    return ok ? 0 : 1;
}
