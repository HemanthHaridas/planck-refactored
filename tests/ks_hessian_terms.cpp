// The XC terms of the analytic RKS Hessian (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md
// step 2.1), on a grid fixed in space, against finite differences with the
// basis moved and the grid held:
//  1. the explicit XC Hessian against five-point FD of the fixed-grid XC
//     gradient g_x = Σ_p w v_ρ ρ^x, ρ^x from the gradient code's drho_channel;
//  2. the XC derivative Fock V_xc^x against five-point FD of the V_xc matrix
//     (assemble_xc_matrix).
// C1 water / Cartesian 6-31G, SVWN, density P = 2 C Cᵀ for a random C (ρ ≥ 0).
#include "dft/analytic_hessian.h"
#include "dft/dft_gradient.h"
#include "dft/ks_matrix.h"
#include <planck/config/basis.h>
#include "base/tables.h"
#include "basis/basis.h"
#include "require_boys_library.h"
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    using namespace DFT;
    using M = Eigen::MatrixXd;
    bool g_ok = true;

    template <class T> T require(std::expected<T, std::string> r)
    {
        if (!r)
            throw std::runtime_error(r.error());
        return std::move(*r);
    }

    void report(const std::string &what, double worst, double scale, double tol)
    {
        const double rel = worst / scale;
        g_ok = g_ok && rel < tol;
        std::cout << std::format("[{}] {:<44} max|ref| {:.3e}  max|diff| {:.3e} (rel {:.2e})\n",
                                 rel < tol ? "PASS" : "FAIL", what, scale, worst, rel);
    }

    HartreeFock::Basis basis_at(HartreeFock::Molecule &m, const M &bohr)
    {
        m._coordinates = bohr;
        m.coordinates = bohr * BOHR_TO_ANGSTROM;
        m.set_standard_from_bohr(bohr);
        return require(HartreeFock::BasisFunctions::read_gbs_basis(
            (std::filesystem::path(get_basis_path()) / "6-31g").string(), m, HartreeFock::BasisType::Cartesian));
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return EXIT_FAILURE;
    HartreeFock::Molecule m;
    m.natoms = 3;
    m.charge = 0;
    m.multiplicity = 1;
    m.atomic_numbers = Eigen::Vector3i(8, 1, 1);
    m.atomic_masses = Eigen::Vector3d(15.999, 1.008, 1.008);
    M R(3, 3); // C1 water, Bohr
    R << 0.00, 0.00, 0.00,
         1.80, 0.15, 0.06,
        -0.55, 1.75, -0.11;
    const HartreeFock::Basis basis0 = basis_at(m, R);
    const MolecularGrid grid = require(MakeMolecularGrid(m, GridLevel::Normal)); // held fixed
    const auto x = require(XC::Functional::create(require(XC::functional_id("lda_x")), XC::Spin::Unpolarized));
    const auto c = require(XC::Functional::create(require(XC::functional_id("lda_c_vwn")), XC::Spin::Unpolarized));
    const Eigen::Index nb = static_cast<Eigen::Index>(basis0.nbasis());
    std::srand(7);
    const M C = 0.3 * M::Random(nb, 5);
    const M P = 2.0 * C * C.transpose();

    const auto atoms_bf = require(Gradient::atom_bf_lists(m, basis0));
    std::vector<int> ao_atom(static_cast<std::size_t>(nb));
    for (std::size_t a = 0; a < atoms_bf.size(); ++a)
        for (int mu : atoms_bf[a])
            ao_atom[static_cast<std::size_t>(mu)] = static_cast<int>(a);

    const auto ao0 = require(evaluate_ao_basis_on_grid(basis0, grid));
    const auto aoh0 = require(evaluate_ao_hessian_on_grid(basis0, grid));
    const auto terms = require(rks_xc_nuclear_terms(grid, ao0, aoh0, ao_atom, 3, P, x, c));

    // The fixed-grid XC gradient and V_xc at coordinates Rd (basis moved only).
    const auto at = [&](const M &Rd)
    {
        HartreeFock::Molecule md = m;
        const HartreeFock::Basis b = basis_at(md, Rd);
        const auto ao = require(evaluate_ao_basis_on_grid(b, grid));
        const auto xc = require(evaluate_xc_on_grid(grid, ao, P, x, c));
        Eigen::VectorXd g = Eigen::VectorXd::Zero(9);
        for (Eigen::Index p = 0; p < grid.points.rows(); ++p)
        {
            const double wv = grid.points(p, 3) * xc.vrho(p, 0);
            for (int A = 0; A < 3; ++A)
                for (int q = 0; q < 3; ++q)
                    g(3 * A + q) += wv * Gradient::drho_channel(P, ao, p, A, q, atoms_bf);
        }
        return std::pair{g, require(assemble_xc_matrix(grid, ao, xc)).alpha};
    };
    const double h = 1e-3;
    double wH = 0, sH = 0, wF = 0, sF = 0;
    for (int A = 0; A < 3; ++A)
        for (int q = 0; q < 3; ++q)
        {
            std::pair<Eigen::VectorXd, M> v[4];
            const double steps[4] = {-2 * h, -h, h, 2 * h};
            for (int k = 0; k < 4; ++k)
            {
                M Rd = R;
                Rd(A, q) += steps[k];
                v[k] = at(Rd);
            }
            const Eigen::VectorXd col = (v[0].first - 8 * v[1].first + 8 * v[2].first - v[3].first) / (12 * h);
            const M dV = (v[0].second - 8 * v[1].second + 8 * v[2].second - v[3].second) / (12 * h);
            const int xi = 3 * A + q;
            wH = std::max(wH, (col - terms.hessian.col(xi)).cwiseAbs().maxCoeff());
            sH = std::max(sH, col.cwiseAbs().maxCoeff());
            wF = std::max(wF, (dV - terms.fock[static_cast<std::size_t>(xi)]).cwiseAbs().maxCoeff());
            sF = std::max(sF, dV.cwiseAbs().maxCoeff());
        }
    report("LDA explicit XC Hessian vs FD of the XC gradient", wH, sH, 1e-7);
    report("LDA V_xc^x vs FD of V_xc", wF, sF, 1e-7);
    report("LDA explicit XC Hessian symmetry", (terms.hessian - terms.hessian.transpose()).cwiseAbs().maxCoeff(),
           terms.hessian.cwiseAbs().maxCoeff(), 1e-12);
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
