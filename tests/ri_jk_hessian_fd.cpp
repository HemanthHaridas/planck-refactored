// Explicit RI-JK Hessian against finite differences
// (docs/RI_JK_HESSIAN.md, explicit RI Hessian).
//
// build_ri_scf_two_electron_hessian(P) must equal the five-point difference of
// build_ri_scf_two_electron_gradient(P/2, P/2) at fixed P, with the RI caches
// rebuilt at every displaced geometry, every element. P is a fixed symmetric
// rank-9 density (not an SCF one: the identity holds for any P), so the
// exchange pairs and the Coulomb term are both exercised. C1 H2O2: water's
// C2v has too few independent components to tell the terms apart.
// Cartesian cc-pVDZ / cc-pVDZ-RIFIT and spherical 6-31G* / def2-universal-JKFIT.
//
// Also: build_ri_derivative_fock({P, D}) must equal the five-point
// difference of build_ri_fock_rhf at fixed density, for that P and for a
// full-rank random symmetric D, every element (output taken to the working
// basis, as the analytic Hessian does).

#include <Eigen/Dense>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "base/types.h"
#include "basis/basis.h"
#include "basis/spherical.h"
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
        std::cout << "  Hessian: worst |analytic - FD| = " << worst << " (max element " << scale << "), max |H - Hᵀ| "
                  << asym << '\n';
        if (scale < 1e-2 || worst > 1e-7 || asym > 1e-9)
        {
            std::cerr << "FAIL: " << c.basis << ": RI-JK Hessian disagrees with FD of the RI-JK gradient\n";
            ok = false;
        }

        // The fitted derivative Fock: build_ri_derivative_fock against FD of build_ri_fock_rhf at
        // fixed D, for the low-rank P above and a full-rank random symmetric
        // D, both in one call (the multi-density layout x·nd + m).
        const Eigen::MatrixXd R = Eigen::MatrixXd::Random(n, n);
        const Eigen::MatrixXd Dr = 0.1 * (R + R.transpose()); // not in place: Dr = Dr + Drᵀ aliases
        const std::vector<const Eigen::MatrixXd *> dens{&P, &Dr};
        std::vector<Eigen::MatrixXd> dens_cart;
        for (const auto *D : dens)
            dens_cart.push_back(*HartreeFock::BasisFunctions::to_cartesian(calc->_shells, *D));
        auto Gx = RI::build_ri_derivative_fock(*calc, std::vector<const Eigen::MatrixXd *>{&dens_cart[0], &dens_cart[1]});
        if (!Gx)
        {
            std::cerr << "FAIL: build_ri_derivative_fock: " << Gx.error() << '\n';
            ok = false;
            continue;
        }
        double gworst = 0.0, gscale = 0.0, gasym = 0.0;
        for (Eigen::Index x = 0; x < ncoord; ++x)
        {
            const auto fock = [&](double step, const Eigen::MatrixXd &D)
            {
                Eigen::MatrixXd g = geom;
                g(x / 3, x % 3) += step;
                auto cd = make_calc(root, c, g);
                return RI::build_ri_fock_rhf(*cd, D);
            };
            for (std::size_t m = 0; m < dens.size(); ++m)
            {
                const Eigen::MatrixXd &D = *dens[m];
                const Eigen::MatrixXd fdG =
                    (-fock(2 * h, D) + 8.0 * fock(h, D) - 8.0 * fock(-h, D) + fock(-2 * h, D)) / (12.0 * h);
                const Eigen::MatrixXd &gc = (*Gx)[static_cast<std::size_t>(x) * dens.size() + m];
                const Eigen::MatrixXd an = *HartreeFock::BasisFunctions::to_working(calc->_shells, gc);
                gworst = std::max(gworst, (an - fdG).cwiseAbs().maxCoeff());
                gscale = std::max(gscale, an.cwiseAbs().maxCoeff());
                gasym = std::max(gasym, (gc - gc.transpose()).cwiseAbs().maxCoeff());
            }
        }
        std::cout << "  derivative Fock: worst |analytic - FD| = " << gworst << " (max element " << gscale
                  << "), max |G^x - G^xᵀ| " << gasym << '\n';
        if (gscale < 1e-2 || gworst > 1e-7 || gasym > 1e-10)
        {
            std::cerr << "FAIL: " << c.basis << ": fitted derivative Fock disagrees with FD of the RI Fock build\n";
            ok = false;
        }

        // Raw K^x of an antisymmetric density through the channel form
        // (dynamic Raman, docs/ANALYTIC_DYNAMIC_RAMAN.md, the derivative Fock on channels),
        // against FD of build_ri_k at fixed A.
        const Eigen::MatrixXd Ar = Eigen::MatrixXd::Random(n, n);
        const Eigen::MatrixXd A = 0.2 * (Ar - Ar.transpose());
        const Eigen::MatrixXd A_cart = *HartreeFock::BasisFunctions::to_cartesian(calc->_shells, A);
        auto Kx = RI::build_ri_derivative_fock(
            *calc, std::vector<HartreeFock::Integrals::FockChannel>{{nullptr, 0.0, &A_cart, 1.0}});
        if (!Kx)
        {
            std::cerr << "FAIL: antisymmetric K^x: " << Kx.error() << '\n';
            ok = false;
            continue;
        }
        double kworst = 0.0, kscale = 0.0, kanti = 0.0;
        for (Eigen::Index x = 0; x < ncoord; ++x)
        {
            const auto kmat = [&](double step)
            {
                Eigen::MatrixXd g = geom;
                g(x / 3, x % 3) += step;
                auto cd = make_calc(root, c, g);
                return RI::build_ri_k(*cd, A);
            };
            const Eigen::MatrixXd fdK = (-kmat(2 * h) + 8.0 * kmat(h) - 8.0 * kmat(-h) + kmat(-2 * h)) / (12.0 * h);
            const Eigen::MatrixXd &kc = (*Kx)[static_cast<std::size_t>(x)];
            const Eigen::MatrixXd an = *HartreeFock::BasisFunctions::to_working(calc->_shells, kc);
            kworst = std::max(kworst, (an - fdK).cwiseAbs().maxCoeff());
            kscale = std::max(kscale, an.cwiseAbs().maxCoeff());
            kanti = std::max(kanti, (kc + kc.transpose()).cwiseAbs().maxCoeff());
        }
        std::cout << "  antisymmetric K^x: worst |analytic - FD| = " << kworst << " (max element " << kscale
                  << "), max |K^x + K^xᵀ| " << kanti << '\n';
        if (kscale < 1e-2 || kworst > 1e-7 || kanti > 1e-10)
        {
            std::cerr << "FAIL: " << c.basis << ": fitted antisymmetric K^x disagrees with FD of build_ri_k\n";
            ok = false;
        }
    }
    if (ok)
        std::cout << "PASS: ri_jk_hessian_fd\n";
    return ok ? 0 : 1;
}
