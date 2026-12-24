// The XC terms of the analytic RKS and UKS Hessians (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md
// steps 2.1, 2.3 and 3.1), on a grid fixed in space, against finite differences with the
// basis moved and the grid held:
//  1. the explicit XC Hessian against five-point FD of the fixed-grid XC
//     gradient g_x = Σ_p w v_ρ ρ^x, ρ^x from the gradient code's drho_channel;
//  2. the XC derivative Fock V_xc^x against five-point FD of the V_xc matrix
//     (assemble_xc_matrix);
//  0. (step 2.3) the AO third derivatives against FD of the AO Hessian.
// C1 water / Cartesian 6-31G, SVWN and PBE, density P = 2 C Cᵀ for a random C (ρ ≥ 0);
// UKS on random Pα = Cα Cαᵀ and Pβ = Cβ Cβᵀ of different rank, per spin.
// The GGA gradient oracle adds Σ_s ∂E/∂∇ρ_s·∇ρ_s^x with ∇ρ_s^x from dg_axis_spin;
// ∂E/∂∇ρ = 2 v_σ ∇ρ (RKS), ∂E/∂∇ρ_α = 2 v_σαα ∇ρ_α + v_σαβ ∇ρ_β (UKS).
#include "dft/analytic_hessian.h"
#include "dft/dft_gradient.h"
#include "dft/ks_matrix.h"
#include <planck/config/basis.h>
#include "base/tables.h"
#include "basis/basis.h"
#include "require_boys_library.h"
#include <cstdlib>
#include <filesystem>
#include <optional>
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
    const auto ao3 = require(evaluate_ao_third_derivatives_on_grid(basis0, grid));
    const double h = std::getenv("KS_HESSIAN_FD_H") ? std::atof(std::getenv("KS_HESSIAN_FD_H")) : 2.5e-4;
    const double steps[4] = {-2 * h, -h, h, 2 * h};

    // 0. AO third derivatives against FD of the AO Hessian along shifted points.
    {
        double w3 = 0, s3 = 0;
        const Eigen::MatrixXd *H[3][3] = {{&aoh0.h_xx, &aoh0.h_xy, &aoh0.h_xz}, {&aoh0.h_xy, &aoh0.h_yy, &aoh0.h_yz},
                                          {&aoh0.h_xz, &aoh0.h_yz, &aoh0.h_zz}};
        (void)H;
        for (int k = 0; k < 3; ++k)
        {
            AOGridHessian hk[4];
            for (int s = 0; s < 4; ++s)
            {
                MolecularGrid gs = grid;
                gs.points.col(k).array() += steps[s];
                hk[s] = require(evaluate_ao_hessian_on_grid(basis0, gs));
            }
            const auto fd = [&](const Eigen::MatrixXd AOGridHessian::*mm)
            { return M((hk[0].*mm - 8 * hk[1].*mm + 8 * hk[2].*mm - hk[3].*mm) / (12 * h)); };
            const Eigen::MatrixXd AOGridHessian::*member[3][3] = {
                {&AOGridHessian::h_xx, &AOGridHessian::h_xy, &AOGridHessian::h_xz},
                {&AOGridHessian::h_xy, &AOGridHessian::h_yy, &AOGridHessian::h_yz},
                {&AOGridHessian::h_xz, &AOGridHessian::h_yz, &AOGridHessian::h_zz}};
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b)
                {
                    const M f = fd(member[a][b]);
                    w3 = std::max(w3, (f - ao3.at(k, a, b)).cwiseAbs().maxCoeff());
                    s3 = std::max(s3, f.cwiseAbs().maxCoeff());
                }
        }
        // The O 1s primitives (α ≈ 5500) make five-point FD of AO derivatives
        // converge as (α h²)²: h = 2.5e-4 Bohr, at which the error is 3.7e-7.
        report("AO third derivatives vs FD of the AO Hessian", w3, s3, 1e-6);
    }

    // 1-2. The XC terms for LDA (SVWN) and GGA (PBE), RKS and UKS.
    const M Ca = 0.3 * M::Random(nb, 5), Cb = 0.3 * M::Random(nb, 4);
    const struct
    {
        const char *label, *x, *c;
        bool uks;
    } funcs[] = {{"RKS LDA", "lda_x", "lda_c_vwn", false}, {"RKS GGA (PBE)", "gga_x_pbe", "gga_c_pbe", false},
                 {"UKS LDA", "lda_x", "lda_c_vwn", true}, {"UKS GGA (PBE)", "gga_x_pbe", "gga_c_pbe", true}};
    for (const auto &fn : funcs)
    {
        const XC::Spin spin = fn.uks ? XC::Spin::Polarized : XC::Spin::Unpolarized;
        const auto x = require(XC::Functional::create(require(XC::functional_id(fn.x)), spin));
        const auto c = require(XC::Functional::create(require(XC::functional_id(fn.c)), spin));
        const bool gga = x.is_gga_like();
        const std::vector<M> Ps = fn.uks ? std::vector<M>{Ca * Ca.transpose(), Cb * Cb.transpose()} : std::vector<M>{P};
        const int ns = static_cast<int>(Ps.size());
        const auto terms = require(ks_xc_nuclear_terms(grid, ao0, aoh0, &ao3, ao_atom, 3, Ps, x, c));

        // 0. The blocked evaluation (production) equals the whole-grid one: on
        // the dense AO blocks, and on the screened ones the driver passes. The
        // Hessian terms are sums over ~1e5 points of cancelling contributions,
        // so summing per 128-point block instead of in one GEMM moves them by
        // 2-4e-12 relative (measured, LDA and GGA, RKS and UKS); the screened
        // blocks move them by the same, so screening adds nothing. 1e-11.
        {
            const std::string L = fn.label;
            const auto blocked_dense = require(ks_xc_nuclear_terms(grid, ao0, basis0, ao_atom, 3, Ps, x, c));
            const auto screened_ao = require(evaluate_screened_ao_basis_on_grid(basis0, grid));
            const auto blocked_screened = require(ks_xc_nuclear_terms(grid, screened_ao, basis0, ao_atom, 3, Ps, x, c));
            const auto diff = [&](const KSXCNuclearTerms &t, double &wh, double &wf, double &sf)
            {
                wh = (t.hessian - terms.hessian).cwiseAbs().maxCoeff();
                wf = sf = 0.0;
                for (std::size_t k = 0; k < terms.fock.size(); ++k)
                {
                    wf = std::max(wf, (t.fock[k] - terms.fock[k]).cwiseAbs().maxCoeff());
                    sf = std::max(sf, terms.fock[k].cwiseAbs().maxCoeff());
                }
            };
            const double sh = terms.hessian.cwiseAbs().maxCoeff();
            double wh, wf, sf;
            diff(blocked_dense, wh, wf, sf);
            report(L + " blocked XC Hessian terms (dense blocks) vs whole grid", wh, sh, 1e-11);
            report(L + " blocked V_xc^x (dense blocks) vs whole grid", wf, sf, 1e-12);
            diff(blocked_screened, wh, wf, sf);
            report(L + " blocked XC Hessian terms (screened blocks) vs whole grid", wh, sh, 1e-11);
            report(L + " blocked V_xc^x (screened blocks) vs whole grid", wf, sf, 1e-12);
        }

        // The fixed-grid XC gradient Σ w Σ_s [v_ρs ρ_s^x + ∂E/∂∇ρ_s·∇ρ_s^x] and V_xc per
        // spin at Rd (basis moved only).
        const auto at = [&](const M &Rd)
        {
            HartreeFock::Molecule md = m;
            const HartreeFock::Basis b = basis_at(md, Rd);
            const auto ao = require(evaluate_ao_basis_on_grid(b, grid));
            const auto xc = fn.uks ? require(evaluate_xc_on_grid(grid, ao, Ps[0], Ps[1], x, c))
                                   : require(evaluate_xc_on_grid(grid, ao, P, x, c));
            std::optional<AOGridHessian> hess;
            if (gga)
                hess = require(evaluate_ao_hessian_on_grid(b, grid));
            Eigen::VectorXd g = Eigen::VectorXd::Zero(9);
            for (Eigen::Index p = 0; p < grid.points.rows(); ++p)
            {
                const double w = grid.points(p, 3);
                const auto grad_of = [&](const auto &ch) { return Eigen::Vector3d(ch.grad_x(p), ch.grad_y(p), ch.grad_z(p)); };
                std::array<Eigen::Vector3d, 2> dE; // ∂E/∂∇ρ_s
                if (gga && fn.uks)
                {
                    const Eigen::Vector3d ga = grad_of(xc.density.alpha), gb = grad_of(xc.density.beta);
                    dE[0] = 2.0 * xc.vsigma(p, 0) * ga + xc.vsigma(p, 1) * gb;
                    dE[1] = 2.0 * xc.vsigma(p, 2) * gb + xc.vsigma(p, 1) * ga;
                }
                else if (gga)
                    dE[0] = 2.0 * xc.vsigma(p, 0) * grad_of(xc.density.total);
                for (int A = 0; A < 3; ++A)
                    for (int q = 0; q < 3; ++q)
                    {
                        double v = 0.0;
                        for (int s = 0; s < ns; ++s)
                        {
                            v += xc.vrho(p, s) * Gradient::drho_channel(Ps[s], ao, p, A, q, atoms_bf);
                            if (gga)
                                for (int k = 0; k < 3; ++k)
                                    v += dE[s](k) * Gradient::dg_axis_spin(Ps[s], ao, *hess, p, k, A, q, atoms_bf);
                        }
                        g(3 * A + q) += w * v;
                    }
            }
            const auto V = require(assemble_xc_matrix(grid, ao, xc));
            return std::pair{g, std::array<M, 2>{V.alpha, fn.uks ? V.beta : M()}};
        };
        double wH = 0, sH = 0, wF = 0, sF = 0;
        for (int A = 0; A < 3; ++A)
            for (int q = 0; q < 3; ++q)
            {
                std::pair<Eigen::VectorXd, std::array<M, 2>> v[4];
                for (int k = 0; k < 4; ++k)
                {
                    M Rd = R;
                    Rd(A, q) += steps[k];
                    v[k] = at(Rd);
                }
                const Eigen::VectorXd col = (v[0].first - 8 * v[1].first + 8 * v[2].first - v[3].first) / (12 * h);
                const int xi = 3 * A + q;
                wH = std::max(wH, (col - terms.hessian.col(xi)).cwiseAbs().maxCoeff());
                sH = std::max(sH, col.cwiseAbs().maxCoeff());
                for (int s = 0; s < ns; ++s)
                {
                    const std::size_t u = static_cast<std::size_t>(s);
                    const M dV = (v[0].second[u] - 8 * v[1].second[u] + 8 * v[2].second[u] - v[3].second[u]) / (12 * h);
                    wF = std::max(wF, (dV - terms.fock[static_cast<std::size_t>(ns * xi + s)]).cwiseAbs().maxCoeff());
                    sF = std::max(sF, dV.cwiseAbs().maxCoeff());
                }
            }
        const std::string L = fn.label;
        report(L + " explicit XC Hessian vs FD of the XC gradient", wH, sH, 1e-7);
        report(L + " V_xc^x vs FD of V_xc", wF, sF, 1e-7);
        report(L + " explicit XC Hessian symmetry", (terms.hessian - terms.hessian.transpose()).cwiseAbs().maxCoeff(),
               terms.hessian.cwiseAbs().maxCoeff(), 1e-12);
    }
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
