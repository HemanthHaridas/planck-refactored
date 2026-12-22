// The UHF nuclear response (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.3)
// against two oracles that need no gauge fixing:
//
//  1. Open shell, C1 water cation / 6-31G: for every coordinate x, the spin
//     densities' derivative from the response,
//       dPσ/dx = Cσ U^σ Coσᵀ + transpose,  U^σ = [−½ S^x_oo,σ ; U^σ_vo],
//     equals five-point finite differences of the converged UHF densities.
//  2. Closed shell, water / 6-31G solved as UHF: dPα + dPβ equals the RHF
//     response's 2 (C U Coᵀ + transpose).
#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "freq/analytic_hessian.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "lookup/elements.h"
#include "require_boys_library.h"
#include "scf/scf.h"

namespace
{
    bool g_ok = true;

    void report(const std::string &what, double worst, double scale, double tol)
    {
        const double rel = worst / scale;
        const bool ok = rel < tol;
        g_ok = g_ok && ok;
        std::cout << std::format("[{}] {:<52} max|ref| {:.3e}  max|diff| {:.3e} (rel {:.2e})\n", ok ? "PASS" : "FAIL",
                                 what, scale, worst, rel);
    }

    struct Fixture
    {
        HartreeFock::Calculator calc;
        std::vector<HartreeFock::ShellPair> pairs;
    };

    // A converged SCF at coordinates R (Bohr), 6-31G (no d shells: Cartesian
    // and spherical coincide), direct, tight.
    std::expected<std::unique_ptr<Fixture>, std::string> converge(const std::vector<int> &Z, const Eigen::MatrixXd &R,
                                                                   int charge, int mult, bool uhf)
    {
        auto f = std::make_unique<Fixture>();
        auto &calc = f->calc;
        auto &mol = calc._molecule;
        mol.natoms = static_cast<int>(Z.size());
        mol.charge = charge;
        mol.multiplicity = static_cast<unsigned>(mult);
        mol.atomic_numbers.resize(mol.natoms);
        mol.atomic_masses.resize(mol.natoms);
        for (int a = 0; a < mol.natoms; ++a)
        {
            mol.atomic_numbers(a) = Z[static_cast<std::size_t>(a)];
            mol.atomic_masses(a) = element_from_z(static_cast<std::uint64_t>(Z[static_cast<std::size_t>(a)]))->mass;
        }
        mol.set_standard_from_bohr(R);
        calc._basis._basis = HartreeFock::BasisType::Cartesian;
        calc._basis._basis_name = "6-31g";
        auto basis = HartreeFock::BasisFunctions::read_gbs_basis(
            (std::filesystem::path(get_basis_path()) / "6-31g").string(), mol, HartreeFock::BasisType::Cartesian);
        if (!basis)
            return std::unexpected(basis.error());
        calc._shells = std::move(*basis);
        double enuc = 0.0;
        for (int a = 0; a < mol.natoms; ++a)
            for (int b = a + 1; b < mol.natoms; ++b)
                enuc += mol.atomic_numbers(a) * mol.atomic_numbers(b) / (mol._standard.row(a) - mol._standard.row(b)).norm();
        calc._nuclear_repulsion = enuc;
        calc._scf._scf = uhf ? HartreeFock::SCFType::UHF : HartreeFock::SCFType::RHF;
        calc._scf._mode = HartreeFock::SCFMode::Direct;
        calc._scf._guess = HartreeFock::SCFGuess::HCore;
        calc._scf._use_DIIS = true;
        calc._scf._DIIS_dim = 8;
        calc._scf._max_cycles = 200;
        calc._scf._tol_energy = 1e-12;
        calc._scf._tol_density = 1e-11;
        calc._integral._engine = HartreeFock::IntegralMethod::ObaraSaika;
        calc._integral._tol_eri = 1e-14;
        f->pairs = build_shellpairs(calc._shells);
        const std::size_t nb = calc._shells.nbasis();
        auto [S, T] = _compute_1e(f->pairs, nb, calc._integral._engine, nullptr);
        calc._overlap = S;
        calc._hcore = T + _compute_nuclear_attraction(f->pairs, nb, mol, calc._integral._engine, nullptr);
        calc._info._scf = HartreeFock::DataSCF(uhf);
        calc._info._scf.initialize(nb);
        HartreeFock::Logger::ScopedSilence quiet;
        auto run = uhf ? HartreeFock::SCF::run_uhf(calc, f->pairs, nullptr)
                       : HartreeFock::SCF::run_rhf(calc, f->pairs, nullptr);
        if (!run)
            return std::unexpected(run.error());
        if (!calc._info._is_converged)
            return std::unexpected("SCF not converged");
        return f;
    }

    // dP/dx of one spin from its response columns.
    Eigen::MatrixXd density_derivative(const Eigen::MatrixXd &C, int nocc, const Eigen::MatrixXd &S1,
                                       const Eigen::MatrixXd &Uvo)
    {
        const Eigen::MatrixXd Co = C.leftCols(nocc);
        Eigen::MatrixXd U(C.cols(), nocc);
        U.topRows(nocc) = -0.5 * Co.transpose() * S1 * Co;
        U.bottomRows(C.cols() - nocc) = Uvo;
        const Eigen::MatrixXd D = C * U * Co.transpose();
        return D + D.transpose();
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return EXIT_FAILURE;
    const std::vector<int> Z = {8, 1, 1};
    Eigen::MatrixXd R(3, 3); // C1 water (Angstrom)
    R << 0.000, 0.000, 0.000,
         0.950, 0.080, 0.030,
        -0.310, 0.920, -0.060;
    R *= ANGSTROM_TO_BOHR;

    // 1. Open shell against FD of the converged spin densities.
    {
        auto f0 = converge(Z, R, 1, 2, true);
        if (!f0)
        {
            std::cerr << "[FAIL] water cation SCF: " << f0.error() << '\n';
            return EXIT_FAILURE;
        }
        auto resp = HartreeFock::Freq::solve_nuclear_response((*f0)->calc, (*f0)->pairs);
        if (!resp)
        {
            std::cerr << "[FAIL] UHF response: " << resp.error() << '\n';
            return EXIT_FAILURE;
        }
        const auto &scf = (*f0)->calc._info._scf;
        const int no[2] = {5, 4};
        const double h = 1e-3, steps[4] = {-2 * h, -h, h, 2 * h};
        double worst = 0, scale = 0;
        for (std::size_t x = 0; x < 3 * Z.size(); ++x)
        {
            Eigen::MatrixXd P[2][4];
            for (int k = 0; k < 4; ++k)
            {
                Eigen::MatrixXd Rd = R;
                Rd(static_cast<Eigen::Index>(x / 3), static_cast<Eigen::Index>(x % 3)) += steps[k];
                auto fk = converge(Z, Rd, 1, 2, true);
                if (!fk)
                {
                    std::cerr << "[FAIL] displaced SCF: " << fk.error() << '\n';
                    return EXIT_FAILURE;
                }
                P[0][k] = (*fk)->calc._info._scf.alpha.density;
                P[1][k] = (*fk)->calc._info._scf.beta.density;
            }
            for (int s = 0; s < 2; ++s)
            {
                const Eigen::MatrixXd fd = (P[s][0] - 8 * P[s][1] + 8 * P[s][2] - P[s][3]) / (12 * h);
                const Eigen::MatrixXd &C = s == 0 ? scf.alpha.mo_coefficients : scf.beta.mo_coefficients;
                const Eigen::MatrixXd an = density_derivative(C, no[s], resp->S1[x], s == 0 ? resp->U[x] : resp->Ub[x]);
                worst = std::max(worst, (fd - an).cwiseAbs().maxCoeff());
                scale = std::max(scale, fd.cwiseAbs().maxCoeff());
            }
        }
        std::cout << std::format("[INFO] {} batched orbital-Hessian actions for 9 coordinates, both spins\n",
                                 resp->batched_actions);
        report("UHF dPs/dx from the response vs FD of the SCF", worst, scale, 1e-6);
    }

    // 2. Closed shell: UHF response equals the RHF one.
    {
        auto fr = converge(Z, R, 0, 1, false);
        auto fu = converge(Z, R, 0, 1, true);
        if (!fr || !fu)
        {
            std::cerr << "[FAIL] water SCF: " << (fr ? fu.error() : fr.error()) << '\n';
            return EXIT_FAILURE;
        }
        auto rr = HartreeFock::Freq::solve_nuclear_response((*fr)->calc, (*fr)->pairs);
        auto ru = HartreeFock::Freq::solve_nuclear_response((*fu)->calc, (*fu)->pairs);
        if (!rr || !ru)
        {
            std::cerr << "[FAIL] response: " << (rr ? ru.error() : rr.error()) << '\n';
            return EXIT_FAILURE;
        }
        const auto &sr = (*fr)->calc._info._scf, &su = (*fu)->calc._info._scf;
        double worst = 0, scale = 0;
        for (std::size_t x = 0; x < 3 * Z.size(); ++x)
        {
            const Eigen::MatrixXd dr = 2.0 * density_derivative(sr.alpha.mo_coefficients, 5, rr->S1[x], rr->U[x]);
            const Eigen::MatrixXd du = density_derivative(su.alpha.mo_coefficients, 5, ru->S1[x], ru->U[x]) +
                                       density_derivative(su.beta.mo_coefficients, 5, ru->S1[x], ru->Ub[x]);
            worst = std::max(worst, (dr - du).cwiseAbs().maxCoeff());
            scale = std::max(scale, dr.cwiseAbs().maxCoeff());
        }
        report("closed-shell UHF dP/dx vs RHF", worst, scale, 1e-8);
    }
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
