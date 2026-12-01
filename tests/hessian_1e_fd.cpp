// Analytic Hessian, 1e terms (docs/ANALYTIC_HESSIAN_SCOPE.md step 5).
//
// On C1 H2O2 / 6-31G* (Cartesian; d shells, so the second-derivative shifts
// reach L = 4; C1, so no component vanishes by symmetry):
//
//  1. S^x and h^x = T^x + V^x (_compute_1e_first_derivatives) equal five-point
//     finite differences of S and T + V rebuilt at displaced geometries.
//  2. The explicit 1e Hessian Σ P h^{xy} − Σ W S^{xy} (_compute_1e_hessian), for
//     fixed random symmetric P and W, equals five-point finite differences of
//     g_x(R) = Σ P h^x(R) − Σ W S^x(R), built from the first derivatives that
//     check 1 validates. It is also symmetric, and every row sums to zero over
//     atoms in each direction (translational invariance).
//
// Every displaced geometry re-reads the basis, so the shells move with their
// atom. HESSIAN_1E_FD_H overrides the step (default 1e-3 Bohr).

#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/basis.h"
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "require_boys_library.h"

namespace
{
    bool g_ok = true;

    struct Fixture
    {
        HartreeFock::Molecule mol;
        HartreeFock::Basis basis;
        std::vector<HartreeFock::ShellPair> pairs;
        std::vector<int> ao_atom;
    };

    std::expected<Fixture, std::string> build(const std::vector<int> &z, const Eigen::MatrixXd &bohr)
    {
        Fixture f;
        f.mol.natoms = z.size();
        f.mol.atomic_numbers.resize(static_cast<Eigen::Index>(z.size()));
        for (std::size_t a = 0; a < z.size(); ++a)
            f.mol.atomic_numbers[static_cast<Eigen::Index>(a)] = z[a];
        f.mol.set_standard_from_bohr(bohr);
        const auto gbs = std::filesystem::path(get_basis_path()) / "6-31g*";
        auto b = HartreeFock::BasisFunctions::read_gbs_basis(gbs.string(), f.mol, HartreeFock::BasisType::Cartesian);
        if (!b)
            return std::unexpected(b.error());
        f.basis = std::move(*b);
        f.pairs = build_shellpairs(f.basis);
        for (const auto &bf : f.basis._basis_functions)
        {
            int best = 0;
            for (std::size_t a = 1; a < f.mol.natoms; ++a)
                if ((bohr.row(static_cast<Eigen::Index>(a)).transpose() - bf.center()).norm() <
                    (bohr.row(best).transpose() - bf.center()).norm())
                    best = static_cast<int>(a);
            f.ao_atom.push_back(best);
        }
        return f;
    }

    void report(const std::string &what, double worst, double scale, double tol)
    {
        const double rel = worst / scale;
        const bool ok = rel < tol;
        std::cout << std::format("[{}] {:<44} max|ref| {:.3e}  max|fd-analytic| {:.3e} (rel {:.2e})\n",
                                 ok ? "PASS" : "FAIL", what, scale, worst, rel);
        g_ok = g_ok && ok;
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return EXIT_FAILURE;
    // C1 H2O2 (Angstrom).
    const std::vector<int> z = {8, 8, 1, 1};
    Eigen::MatrixXd R(4, 3);
    R << 0.000, 0.000, 0.000,
         1.452, 0.031, -0.018,
        -0.297, 0.903, 0.142,
         1.738, -0.215, 0.884;
    R *= ANGSTROM_TO_BOHR;
    const double h = std::getenv("HESSIAN_1E_FD_H") ? std::atof(std::getenv("HESSIAN_1E_FD_H")) : 1e-3;
    const double steps[4] = {-2 * h, -h, h, 2 * h};
    const auto five_point = [&](const auto &f, Eigen::Index a, int q)
    {
        decltype(f(R)) v[4];
        for (int k = 0; k < 4; ++k)
        {
            Eigen::MatrixXd Rd = R;
            Rd(a, q) += steps[k];
            v[k] = f(Rd);
        }
        return decltype(f(R))((v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h));
    };

    auto f0 = build(z, R);
    if (!f0)
    {
        std::cerr << "[FAIL] fixture: " << f0.error() << '\n';
        return EXIT_FAILURE;
    }
    const std::size_t nb = f0->basis.nbasis();
    const std::size_t ncoord = 3 * z.size();

    // 1. First-derivative matrices.
    const auto d0 = HartreeFock::ObaraSaika::_compute_1e_first_derivatives(f0->pairs, nb, f0->mol, f0->ao_atom);
    const auto S_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
    {
        auto f = build(z, Rd);
        return HartreeFock::ObaraSaika::_compute_1e(f->pairs, nb).first;
    };
    const auto h_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
    {
        auto f = build(z, Rd);
        return HartreeFock::ObaraSaika::_compute_1e(f->pairs, nb).second +
               HartreeFock::ObaraSaika::_compute_nuclear_attraction(f->pairs, nb, f->mol);
    };
    double wS = 0, sS = 0, wh = 0, sh = 0;
    for (Eigen::Index a = 0; a < R.rows(); ++a)
        for (int q = 0; q < 3; ++q)
        {
            const Eigen::MatrixXd fdS = five_point(S_at, a, q), fdh = five_point(h_at, a, q);
            const std::size_t x = static_cast<std::size_t>(3 * a + q);
            wS = std::max(wS, (fdS - d0.S[x]).cwiseAbs().maxCoeff());
            sS = std::max(sS, fdS.cwiseAbs().maxCoeff());
            wh = std::max(wh, (fdh - d0.h[x]).cwiseAbs().maxCoeff());
            sh = std::max(sh, fdh.cwiseAbs().maxCoeff());
        }
    report("S^x vs FD of S", wS, sS, 1e-8);
    report("h^x vs FD of T + V", wh, sh, 1e-8);

    // 2. The explicit 1e Hessian at fixed random P and W.
    std::mt19937 rng(29);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Eigen::MatrixXd P(nb, nb), W(nb, nb);
    for (std::size_t i = 0; i < nb; ++i)
        for (std::size_t j = 0; j < nb; ++j)
            P(i, j) = dist(rng), W(i, j) = dist(rng);
    P = 0.5 * (P + P.transpose()).eval();
    W = 0.5 * (W + W.transpose()).eval();
    const Eigen::MatrixXd H = HartreeFock::ObaraSaika::_compute_1e_hessian(f0->pairs, f0->mol, f0->ao_atom, P, W);
    const auto g_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::VectorXd
    {
        auto f = build(z, Rd);
        const auto d = HartreeFock::ObaraSaika::_compute_1e_first_derivatives(f->pairs, nb, f->mol, f->ao_atom);
        Eigen::VectorXd g(static_cast<Eigen::Index>(ncoord));
        for (std::size_t x = 0; x < ncoord; ++x)
            g(static_cast<Eigen::Index>(x)) = (P.cwiseProduct(d.h[x])).sum() - (W.cwiseProduct(d.S[x])).sum();
        return g;
    };
    double wH = 0, sH = 0;
    for (Eigen::Index a = 0; a < R.rows(); ++a)
        for (int q = 0; q < 3; ++q)
        {
            const Eigen::VectorXd col = five_point(g_at, a, q);
            wH = std::max(wH, (col - H.col(3 * a + q)).cwiseAbs().maxCoeff());
            sH = std::max(sH, col.cwiseAbs().maxCoeff());
        }
    report("1e Hessian vs FD of the 1e gradient", wH, sH, 1e-8);
    report("1e Hessian symmetry", (H - H.transpose()).cwiseAbs().maxCoeff(), H.cwiseAbs().maxCoeff(), 1e-12);
    double trans = 0.0;
    for (Eigen::Index r = 0; r < H.rows(); ++r)
        for (int q = 0; q < 3; ++q)
        {
            double s = 0.0;
            for (Eigen::Index a = 0; a < R.rows(); ++a)
                s += H(r, 3 * a + q);
            trans = std::max(trans, std::abs(s));
        }
    report("1e Hessian translational invariance", trans, H.cwiseAbs().maxCoeff(), 1e-10);
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
