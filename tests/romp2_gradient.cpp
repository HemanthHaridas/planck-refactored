// The ROMP2 gradient intermediates (Correlation::build_romp2_gradient_intermediates,
// docs/ROHF_CORRELATION_SCOPE.md step 2b), C1 water cation / 6-31G:
//
//  1. UHF reference: the same builder (UHF Z-vector, no singles) equals the
//     UMP2 gradient of build_ump2_gradient_intermediates, a second route.
//  2. ROHF reference: the analytic ROMP2 gradient equals five-point finite
//     differences of Planck's own ROMP2 energy (SCF reconverged at every
//     displaced geometry), every component.
//  3. Both: the orbital Lagrangian is symmetric over the reference's
//     rotations (Z-vector and invariance).
// The PySCF-energy FD gate is the regression case; this one isolates the
// gradient from the energy.
#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "gradient/gradient.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "post_hf/mp2.h"
#include "post_hf/mp2_gradient.h"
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

    std::expected<std::unique_ptr<Fixture>, std::string> converge(const std::vector<int> &Z, const Eigen::MatrixXd &R,
                                                                   int charge, int mult, HartreeFock::SCFType type)
    {
        auto f = std::make_unique<Fixture>();
        auto &calc = f->calc;
        auto &mol = calc._molecule;
        mol.natoms = static_cast<int>(Z.size());
        mol.charge = charge;
        mol.multiplicity = static_cast<unsigned>(mult);
        mol.atomic_numbers.resize(mol.natoms);
        for (int a = 0; a < mol.natoms; ++a)
            mol.atomic_numbers(a) = Z[static_cast<std::size_t>(a)];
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
        calc._scf._scf = type;
        calc._scf._mode = HartreeFock::SCFMode::Direct;
        calc._scf._guess = HartreeFock::SCFGuess::HCore;
        calc._scf._use_DIIS = true;
        calc._scf._DIIS_dim = 8;
        calc._scf._max_cycles = 300;
        calc._scf._tol_energy = 1e-12;
        calc._scf._tol_density = 1e-11;
        calc._integral._engine = HartreeFock::IntegralMethod::ObaraSaika;
        calc._integral._tol_eri = 1e-14;
        f->pairs = build_shellpairs(calc._shells);
        const std::size_t nb = calc._shells.nbasis();
        auto [S, T] = _compute_1e(f->pairs, nb, calc._integral._engine, nullptr);
        calc._overlap = S;
        calc._hcore = T + _compute_nuclear_attraction(f->pairs, nb, mol, calc._integral._engine, nullptr);
        calc._info._scf = HartreeFock::DataSCF(true);
        calc._info._scf.initialize(nb);
        HartreeFock::Logger::ScopedSilence quiet;
        auto run = type == HartreeFock::SCFType::ROHF ? HartreeFock::SCF::run_rohf(calc, f->pairs, nullptr)
                                                      : HartreeFock::SCF::run_uhf(calc, f->pairs, nullptr);
        if (!run)
            return std::unexpected(run.error());
        if (!calc._info._is_converged)
            return std::unexpected("SCF not converged");
        return f;
    }

    void die(const std::string &what)
    {
        std::cerr << "[FAIL] " << what << '\n';
        std::exit(EXIT_FAILURE);
    }

    double romp2_energy(const std::vector<int> &Z, const Eigen::MatrixXd &R)
    {
        auto f = converge(Z, R, 1, 2, HartreeFock::SCFType::ROHF);
        if (!f)
            die("displaced ROHF: " + f.error());
        HartreeFock::Logger::ScopedSilence quiet;
        auto mp2 = HartreeFock::Correlation::romp2_kernel((*f)->calc, (*f)->pairs, (*f)->calc._mp2);
        if (!mp2)
            die("displaced ROMP2: " + mp2.error());
        return (*f)->calc._results.total_energy + mp2->e_corr;
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return EXIT_FAILURE;
    namespace C = HartreeFock::Correlation;
    const std::vector<int> Z = {8, 1, 1};
    Eigen::MatrixXd R(3, 3); // C1 water (Angstrom)
    R << 0.000, 0.000, 0.000,
         0.950, 0.080, 0.030,
        -0.310, 0.920, -0.060;
    R *= ANGSTROM_TO_BOHR;

    // 1. UHF: the Lagrangian route against the UMP2 builder.
    {
        auto f = converge(Z, R, 1, 2, HartreeFock::SCFType::UHF);
        if (!f)
            die("UHF: " + f.error());
        auto &calc = (*f)->calc;
        HartreeFock::Logger::ScopedSilence quiet;
        auto mp2 = C::ump2_kernel(calc, (*f)->pairs, calc._mp2);
        if (!mp2)
            die("UMP2: " + mp2.error());
        auto ref = C::build_ump2_gradient_intermediates(calc, (*f)->pairs, *mp2);
        auto lag = C::build_romp2_gradient_intermediates(calc, (*f)->pairs, *mp2);
        if (!ref || !lag)
            die("UMP2 gradient: " + (!ref ? ref.error() : lag.error()));
        const double scale = ref->electronic_gradient.cwiseAbs().maxCoeff();
        report("UHF: Lagrangian route = UMP2 builder",
               (lag->electronic_gradient - ref->electronic_gradient).cwiseAbs().maxCoeff(), scale, 1e-9);
        report("UHF: relaxed densities equal", (lag->P_total_ao - ref->P_total_ao).cwiseAbs().maxCoeff(),
               ref->P_total_ao.cwiseAbs().maxCoeff(), 1e-9);
        report("UHF: orbital Lagrangian symmetric", lag->lagrangian_asymmetry, 1.0, 1e-8);

        // 1b. With mp2_frozen (docs/ROMP2_FROZEN_CORE_GRADIENT_SCOPE.md): the
        // frozen–active blocks from the full Lagrangian equal the frozen UMP2
        // gradient's relaxed_dm1 blocks, which PySCF gates. A count, and a
        // core plus the highest virtual (6-31G water: 13 MOs).
        for (const std::vector<int> &frozen : {std::vector<int>{1}, std::vector<int>{0, 12}})
        {
            calc._mp2.frozen = frozen;
            auto mp2f = C::ump2_kernel(calc, (*f)->pairs, calc._mp2);
            if (!mp2f)
                die("frozen UMP2: " + mp2f.error());
            auto reff = C::build_ump2_gradient_intermediates(calc, (*f)->pairs, *mp2f);
            auto lagf = C::build_romp2_gradient_intermediates(calc, (*f)->pairs, *mp2f);
            if (!reff || !lagf)
                die("frozen UMP2 gradient: " + (!reff ? reff.error() : lagf.error()));
            const std::string tag = frozen.size() == 1 ? "frozen core" : "frozen core + virtual";
            report("UHF, " + tag + ": Lagrangian route = UMP2 builder",
                   (lagf->electronic_gradient - reff->electronic_gradient).cwiseAbs().maxCoeff(),
                   reff->electronic_gradient.cwiseAbs().maxCoeff(), 1e-9);
            report("UHF, " + tag + ": orbital Lagrangian symmetric", lagf->lagrangian_asymmetry, 1.0, 1e-8);
        }
        calc._mp2.frozen.clear();
    }

    // 2. ROHF: analytic against FD of the ROMP2 energy.
    {
        auto f = converge(Z, R, 1, 2, HartreeFock::SCFType::ROHF);
        if (!f)
            die("ROHF: " + f.error());
        auto &calc = (*f)->calc;
        Eigen::MatrixXd grad;
        {
            HartreeFock::Logger::ScopedSilence quiet;
            auto mp2 = C::romp2_kernel(calc, (*f)->pairs, calc._mp2);
            if (!mp2)
                die("ROMP2: " + mp2.error());
            auto lag = C::build_romp2_gradient_intermediates(calc, (*f)->pairs, *mp2);
            if (!lag)
                die("ROMP2 gradient: " + lag.error());
            report("ROHF: orbital Lagrangian symmetric", lag->lagrangian_asymmetry, 1.0, 1e-8);
            grad = lag->electronic_gradient + HartreeFock::Gradient::compute_nuclear_repulsion_gradient(calc);

            // Frozen core: the frozen–active blocks must cancel Y's antisymmetric
            // part there, so the common-basis Lagrangian is still symmetric.
            calc._mp2.frozen = {1};
            auto mp2f = C::romp2_kernel(calc, (*f)->pairs, calc._mp2);
            auto lagf = mp2f ? C::build_romp2_gradient_intermediates(calc, (*f)->pairs, *mp2f)
                             : std::expected<C::UMP2GradientIntermediates, std::string>(std::unexpected(mp2f.error()));
            if (!lagf)
                die("frozen ROMP2 gradient: " + lagf.error());
            report("ROHF, frozen core: orbital Lagrangian symmetric", lagf->lagrangian_asymmetry, 1.0, 1e-8);
            calc._mp2.frozen.clear();
        }
        const double h = 2e-3;
        Eigen::MatrixXd fd(3, 3);
        for (int a = 0; a < 3; ++a)
            for (int x = 0; x < 3; ++x)
            {
                double e[4];
                const int steps[4] = {-2, -1, 1, 2};
                for (int k = 0; k < 4; ++k)
                {
                    Eigen::MatrixXd Rk = R;
                    Rk(a, x) += steps[k] * h;
                    e[k] = romp2_energy(Z, Rk);
                }
                fd(a, x) = (e[0] - 8 * e[1] + 8 * e[2] - e[3]) / (12 * h);
            }
        std::cout << std::setprecision(10) << "analytic\n" << grad << "\nFD\n" << fd << "\n";
        // Absolute, Ha/Bohr: the scope's 1e-7 gate.
        report("ROHF: analytic ROMP2 gradient = 5-point FD (Ha/Bohr)", (grad - fd).cwiseAbs().maxCoeff(), 1.0, 1e-7);
    }

    std::cout << (g_ok ? "PASS: romp2_gradient\n" : "FAIL: romp2_gradient\n");
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
