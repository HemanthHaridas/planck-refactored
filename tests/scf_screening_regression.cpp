// DIIS-independent incremental Fock rebuild and screening safeguard regression (R03 / V17).
//
// Verifies that direct SCF with incremental Fock construction and Schwarz +
// density screening:
//   1. Disables screening/accumulation near convergence via physical SCF
//      commutator residual, density change, and periodic rebuilds, even when
//      use_diis == false (eliminating the tol_eri = 1e-10 tail drift / 173-cycle
//      stall on H2O / 6-31G**).
//   2. Verifies self-consistency at convergence with a full-density unscreened
//      Fock rebuild at tight Schwarz screening (1e-14).
//   3. Matches conventional stored-integral SCF energies and residuals across:
//        - RHF (H2O / 6-31G**, DIIS on/off, HCore/SAD guesses, tol_eri 1e-10/1e-14,
//          plus loose tol_density = 1e-7 final-rebuild check)
//        - UHF (H2O+ / 6-31G**, doublet, DIIS on/off, tol_eri 1e-10)
//        - ROHF (H2O+ / 6-31G*, doublet, DIIS on/off, tol_eri 1e-10)

#include <cmath>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "lookup/elements.h"
#include "require_boys_library.h"
#include "scf/scf.h"

namespace
{
    double compute_nuclear_repulsion(const HartreeFock::Molecule &mol)
    {
        double e_nuc = 0.0;
        for (int a = 0; a < mol.natoms; ++a)
            for (int b = a + 1; b < mol.natoms; ++b)
            {
                const double r = (mol._standard.row(a) - mol._standard.row(b)).norm();
                e_nuc += static_cast<double>(mol.atomic_numbers(a) * mol.atomic_numbers(b)) / r;
            }
        return e_nuc;
    }

    double commutator_rms(
        const Eigen::MatrixXd &X,
        const Eigen::MatrixXd &F,
        const Eigen::MatrixXd &P,
        const Eigen::MatrixXd &S)
    {
        const Eigen::MatrixXd e_half = X.transpose() * (F * P * S) * X;
        const Eigen::MatrixXd e = e_half - e_half.transpose();
        return std::sqrt(e.squaredNorm() / static_cast<double>(e.size()));
    }

    struct ScfRunSpec
    {
        std::string label;
        std::vector<int> Z;
        Eigen::MatrixXd coords_bohr;
        int charge = 0;
        int multiplicity = 1;
        std::string basis = "6-31G**";
        HartreeFock::BasisType basis_type = HartreeFock::BasisType::Spherical;
        HartreeFock::SCFType scf_type = HartreeFock::SCFType::RHF;
        HartreeFock::SCFMode mode = HartreeFock::SCFMode::Direct;
        HartreeFock::SCFGuess guess = HartreeFock::SCFGuess::HCore;
        bool use_diis = false;
        double tol_eri = 1e-10;
        double tol_energy = 1e-12;
        double tol_density = 1e-10;
        unsigned int max_cycles = 200;
    };

    struct ScfOutcome
    {
        double total_energy = 0.0;
        double physical_residual = 0.0;
    };

    std::expected<ScfOutcome, std::string> run_scf_case(const ScfRunSpec &spec)
    {
        HartreeFock::Calculator calc;
        HartreeFock::Molecule &mol = calc._molecule;
        const int natoms = static_cast<int>(spec.Z.size());
        mol.natoms = natoms;
        mol.charge = spec.charge;
        mol.multiplicity = spec.multiplicity;
        mol.atomic_numbers.resize(natoms);
        mol.atomic_masses.resize(natoms);
        for (int a = 0; a < natoms; ++a)
        {
            mol.atomic_numbers(a) = spec.Z[static_cast<std::size_t>(a)];
            mol.atomic_masses(a) =
                element_from_z(static_cast<std::uint64_t>(spec.Z[static_cast<std::size_t>(a)]))->mass;
        }
        mol.set_standard_from_bohr(spec.coords_bohr);

        calc._basis._basis = spec.basis_type;
        calc._basis._basis_name = spec.basis;
        const std::filesystem::path gbs = std::filesystem::path(get_basis_path()) / spec.basis;
        auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
            gbs.string(), mol, spec.basis_type);
        if (!basis_res)
            return std::unexpected("read_gbs_basis: " + basis_res.error());
        calc._shells = std::move(*basis_res);
        calc._nuclear_repulsion = compute_nuclear_repulsion(mol);

        calc._scf._scf = spec.scf_type;
        calc._scf._mode = spec.mode;
        calc._scf._guess = spec.guess;
        calc._scf._use_DIIS = spec.use_diis;
        calc._scf._DIIS_dim = 8;
        calc._scf._max_cycles = spec.max_cycles;
        calc._scf._tol_energy = spec.tol_energy;
        calc._scf._tol_density = spec.tol_density;
        calc._integral._engine = HartreeFock::IntegralMethod::Auto;
        calc._integral._tol_eri = spec.tol_eri;

        auto shell_pairs = build_shellpairs(calc._shells);
        const std::size_t n_cart = calc._shells.nbasis();
        auto [S_c, T_c] = _compute_1e(shell_pairs, n_cart, calc._integral._engine, nullptr);
        Eigen::MatrixXd V_c = _compute_nuclear_attraction(
            shell_pairs, n_cart, mol, calc._integral._engine, nullptr);
        auto S_w = HartreeFock::BasisFunctions::to_working(calc._shells, S_c);
        auto H_w = HartreeFock::BasisFunctions::to_working(calc._shells, T_c + V_c);
        if (!S_w || !H_w)
            return std::unexpected(!S_w ? S_w.error() : H_w.error());
        calc._overlap = std::move(*S_w);
        calc._hcore = std::move(*H_w);

        std::expected<void, std::string> scf_res;
        if (spec.scf_type == HartreeFock::SCFType::RHF)
            scf_res = HartreeFock::SCF::run_rhf(calc, shell_pairs, nullptr);
        else if (spec.scf_type == HartreeFock::SCFType::UHF)
            scf_res = HartreeFock::SCF::run_uhf(calc, shell_pairs, nullptr);
        else
            scf_res = HartreeFock::SCF::run_rohf(calc, shell_pairs, nullptr);

        if (!scf_res)
            return std::unexpected(spec.label + ": " + scf_res.error());
        if (!calc._info._is_converged)
            return std::unexpected(spec.label + ": SCF marked not converged");

        auto X_res = HartreeFock::SCF::build_orthogonalizer(calc._overlap);
        if (!X_res)
            return std::unexpected(X_res.error());
        const Eigen::MatrixXd &X = *X_res;

        double res = 0.0;
        if (spec.scf_type == HartreeFock::SCFType::RHF)
        {
            res = commutator_rms(
                X, calc._info._scf.alpha.fock, calc._info._scf.alpha.density, calc._overlap);
        }
        else if (spec.scf_type == HartreeFock::SCFType::UHF)
        {
            const Eigen::MatrixXd ea = X.transpose() *
                (calc._info._scf.alpha.fock * calc._info._scf.alpha.density * calc._overlap) * X;
            const Eigen::MatrixXd eb = X.transpose() *
                (calc._info._scf.beta.fock * calc._info._scf.beta.density * calc._overlap) * X;
            const Eigen::MatrixXd ca = ea - ea.transpose();
            const Eigen::MatrixXd cb = eb - eb.transpose();
            res = std::sqrt((ca.squaredNorm() + cb.squaredNorm()) /
                            static_cast<double>(ca.size() + cb.size()));
        }
        else
        {
            const Eigen::MatrixXd Ptot = calc._info._scf.alpha.density + calc._info._scf.beta.density;
            const Eigen::MatrixXd &Fa = calc._info._scf.alpha.fock;
            const Eigen::MatrixXd &Fb = calc._info._scf.beta.fock;
            const Eigen::MatrixXd &S = calc._overlap;
            const Eigen::Index nb = S.rows();
            const Eigen::MatrixXd Fc = 0.5 * (Fa + Fb);
            const Eigen::MatrixXd Pc = calc._info._scf.beta.density * S;
            const Eigen::MatrixXd Po = (calc._info._scf.alpha.density - calc._info._scf.beta.density) * S;
            const Eigen::MatrixXd Pv = Eigen::MatrixXd::Identity(nb, nb) - calc._info._scf.alpha.density * S;
            Eigen::MatrixXd F_rohf = 0.5 * Pc.transpose() * Fc * Pc +
                                     0.5 * Po.transpose() * Fc * Po +
                                     0.5 * Pv.transpose() * Fc * Pv +
                                     Po.transpose() * Fb * Pc +
                                     Po.transpose() * Fa * Pv +
                                     Pv.transpose() * Fc * Pc;
            F_rohf += Pc.transpose() * Fb * Po + Pv.transpose() * Fa * Po + Pc.transpose() * Fc * Pv;
            res = commutator_rms(X, F_rohf, Ptot, S);
        }

        return ScfOutcome{calc._results.total_energy, res};
    }
} // namespace

int main()
{
    HartreeFock::Logger::ScopedSilence silence_logs;
    if (!require_boys_library())
        return 1;

    // Neutral / cation water geometry used in Section 4 & Section 7 (Bohr).
    Eigen::MatrixXd water(3, 3);
    water << 0.0, 0.0, 0.221430547,
        0.0, 1.430900637, -0.885722188,
        0.0, -1.430900637, -0.885722188;

    bool ok = true;

    // 1. RHF 10-case matrix (H2O / 6-31G**, direct vs conventional, DIIS on/off, HCore/SAD, tol_eri 1e-10/1e-14)
    {
        auto ref = run_scf_case({
            .label = "rhf_conv_ref_1e14",
            .Z = {8, 1, 1},
            .coords_bohr = water,
            .mode = HartreeFock::SCFMode::Conventional,
            .guess = HartreeFock::SCFGuess::HCore,
            .use_diis = false,
            .tol_eri = 1e-14,
        });
        if (!ref)
        {
            std::cerr << "FAIL: " << ref.error() << '\n';
            return 1;
        }
        std::printf("[V17 RHF ref] E=%.12f res=%.3e\n", ref->total_energy, ref->physical_residual);

        std::vector<ScfRunSpec> rhf_cases;
        for (auto mode : {HartreeFock::SCFMode::Direct, HartreeFock::SCFMode::Conventional})
            for (bool diis : {true, false})
                for (auto guess : {HartreeFock::SCFGuess::HCore, HartreeFock::SCFGuess::SAD})
                    rhf_cases.push_back({
                        .label = std::string(mode == HartreeFock::SCFMode::Direct ? "direct" : "conv") +
                                 (diis ? "_diis" : "_nodiis") +
                                 (guess == HartreeFock::SCFGuess::HCore ? "_hcore" : "_sad") + "_1e10",
                        .Z = {8, 1, 1},
                        .coords_bohr = water,
                        .mode = mode,
                        .guess = guess,
                        .use_diis = diis,
                        .tol_eri = 1e-10,
                    });
        rhf_cases.push_back({
            .label = "direct_nodiis_hcore_1e14",
            .Z = {8, 1, 1},
            .coords_bohr = water,
            .mode = HartreeFock::SCFMode::Direct,
            .guess = HartreeFock::SCFGuess::HCore,
            .use_diis = false,
            .tol_eri = 1e-14,
        });
        rhf_cases.push_back({
            .label = "direct_nodiis_sad_1e14",
            .Z = {8, 1, 1},
            .coords_bohr = water,
            .mode = HartreeFock::SCFMode::Direct,
            .guess = HartreeFock::SCFGuess::SAD,
            .use_diis = false,
            .tol_eri = 1e-14,
        });

        for (const auto &c : rhf_cases)
        {
            auto out = run_scf_case(c);
            if (!out)
            {
                std::cerr << "FAIL: " << out.error() << '\n';
                ok = false;
                continue;
            }
            const double dE = std::abs(out->total_energy - ref->total_energy);
            std::printf("  %-26s | dE=%.3e  res=%.3e\n", c.label.c_str(), dE, out->physical_residual);
            if (dE > 1e-11 || out->physical_residual > 1e-10)
            {
                std::cerr << "FAIL: " << c.label << " exceeded tolerance\n";
                ok = false;
            }
        }

        // Loose-density test stopping above kOffBelow (tol_density = 1e-7) still executes final rebuild.
        auto loose = run_scf_case({
            .label = "direct_nodiis_loose_1e7",
            .Z = {8, 1, 1},
            .coords_bohr = water,
            .mode = HartreeFock::SCFMode::Direct,
            .guess = HartreeFock::SCFGuess::HCore,
            .use_diis = false,
            .tol_eri = 1e-10,
            .tol_energy = 1e-8,
            .tol_density = 1e-7,
        });
        if (!loose || std::abs(loose->total_energy - ref->total_energy) > 1e-8)
        {
            std::cerr << "FAIL: loose direct SCF check\n";
            ok = false;
        }
    }

    // 2. UHF doublet (H2O+ / 6-31G**): direct vs conventional for matched DIIS on/off
    {
        for (bool diis : {true, false})
        {
            auto uref = run_scf_case({
                .label = diis ? "uhf_conv_diis_1e14" : "uhf_conv_nodiis_1e14",
                .Z = {8, 1, 1},
                .coords_bohr = water,
                .charge = 1,
                .multiplicity = 2,
                .scf_type = HartreeFock::SCFType::UHF,
                .mode = HartreeFock::SCFMode::Conventional,
                .guess = HartreeFock::SCFGuess::HCore,
                .use_diis = diis,
                .tol_eri = 1e-14,
            });
            auto u = run_scf_case({
                .label = diis ? "uhf_direct_diis_1e10" : "uhf_direct_nodiis_1e10",
                .Z = {8, 1, 1},
                .coords_bohr = water,
                .charge = 1,
                .multiplicity = 2,
                .scf_type = HartreeFock::SCFType::UHF,
                .mode = HartreeFock::SCFMode::Direct,
                .guess = HartreeFock::SCFGuess::HCore,
                .use_diis = diis,
                .tol_eri = 1e-10,
            });
            if (!uref || !u)
            {
                std::cerr << "FAIL: " << (!uref ? uref.error() : u.error()) << '\n';
                ok = false;
            }
            else if (std::abs(u->total_energy - uref->total_energy) > 1e-11 || u->physical_residual > 1e-10)
            {
                std::cerr << "FAIL: " << (diis ? "uhf_diis" : "uhf_nodiis")
                          << " dE=" << std::abs(u->total_energy - uref->total_energy)
                          << " res=" << u->physical_residual << '\n';
                ok = false;
            }
            else
            {
                std::printf("  %-26s | dE=%.3e  res=%.3e\n",
                            diis ? "uhf_direct_diis_1e10" : "uhf_direct_nodiis_1e10",
                            std::abs(u->total_energy - uref->total_energy), u->physical_residual);
            }
        }
    }

    // 3. ROHF doublet (H2O+ / 6-31G*): direct DIIS on/off (tol_eri 1e-10) vs conventional
    {
        auto rref = run_scf_case({
            .label = "rohf_conv_ref",
            .Z = {8, 1, 1},
            .coords_bohr = water,
            .charge = 1,
            .multiplicity = 2,
            .basis = "6-31G*",
            .scf_type = HartreeFock::SCFType::ROHF,
            .mode = HartreeFock::SCFMode::Conventional,
            .guess = HartreeFock::SCFGuess::HCore,
            .use_diis = true,
            .tol_eri = 1e-14,
        });
        if (!rref)
        {
            std::cerr << "FAIL: " << rref.error() << '\n';
            return 1;
        }
        for (bool diis : {true, false})
        {
            auto r = run_scf_case({
                .label = diis ? "rohf_direct_diis_1e10" : "rohf_direct_nodiis_1e10",
                .Z = {8, 1, 1},
                .coords_bohr = water,
                .charge = 1,
                .multiplicity = 2,
                .basis = "6-31G*",
                .scf_type = HartreeFock::SCFType::ROHF,
                .mode = HartreeFock::SCFMode::Direct,
                .guess = HartreeFock::SCFGuess::HCore,
                .use_diis = diis,
                .tol_eri = 1e-10,
            });
            if (!r || std::abs(r->total_energy - rref->total_energy) > 1e-11 || r->physical_residual > 1e-10)
            {
                std::cerr << "FAIL: " << (diis ? "rohf_diis" : "rohf_nodiis") << '\n';
                ok = false;
            }
            else
            {
                std::printf("  %-26s | dE=%.3e  res=%.3e\n",
                            diis ? "rohf_direct_diis_1e10" : "rohf_direct_nodiis_1e10",
                            std::abs(r->total_energy - rref->total_energy), r->physical_residual);
            }
        }
    }

    if (!ok)
    {
        std::puts("planck-scf-screening-regression: FAILED");
        return 1;
    }
    std::puts("planck-scf-screening-regression: ALL CHECKS PASSED");
    return 0;
}
