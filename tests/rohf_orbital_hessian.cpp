// The ROHF orbital Hessian (Correlation::OrbitalHessian::rohf,
// docs/ROHF_CORRELATION_SCOPE.md step 2b) against oracles that need no
// Hessian of their own, on converged C1 ROHF references (water cation
// doublet, CH2 triplet: two open shells, so the redundant open–open block is
// exercised), 6-31G:
//
//  1. the energy along a rotation: d²E(C e^{tκ})/dt² = 2 xᵀ A x;
//  2. the ROHF orbital gradient along a rotation: dg/dt = 2 A x (stationary
//     reference), which also checks every off-diagonal element;
//  3. the reference is stationary in this parameterization, A is symmetric;
//  4. a closed shell (no open block) with canonical orbitals: equal to the
//     UHF operator on [x, x] summed over spins.
#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/rotation_block.h"
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "post_hf/orbital_hessian.h"
#include "post_hf/uhf_response.h"
#include "require_boys_library.h"
#include "scf/fock_build.h"
#include "scf/scf.h"

namespace
{
    using HartreeFock::RotationBlock;
    using HartreeFock::Correlation::OrbitalHessian;

    bool g_ok = true;

    void report(const std::string &what, double worst, double scale, double tol)
    {
        const double rel = worst / scale;
        const bool ok = rel < tol;
        g_ok = g_ok && ok;
        std::cout << std::format("[{}] {:<56} max|ref| {:.3e}  max|diff| {:.3e} (rel {:.2e})\n", ok ? "PASS" : "FAIL",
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
        const bool unrestricted = type != HartreeFock::SCFType::RHF;
        calc._info._scf = HartreeFock::DataSCF(unrestricted);
        calc._info._scf.initialize(nb);
        HartreeFock::Logger::ScopedSilence quiet;
        auto run = type == HartreeFock::SCFType::ROHF ? HartreeFock::SCF::run_rohf(calc, f->pairs, nullptr)
                                                      : HartreeFock::SCF::run_rhf(calc, f->pairs, nullptr);
        if (!run)
            return std::unexpected(run.error());
        if (!calc._info._is_converged)
            return std::unexpected("SCF not converged");
        return f;
    }

    Eigen::MatrixXd expm_antisym(const Eigen::MatrixXd &K)
    {
        Eigen::MatrixXd U = Eigen::MatrixXd::Identity(K.rows(), K.cols()), term = U;
        for (int n = 1; n < 40 && term.cwiseAbs().maxCoeff() > 1e-18; ++n)
        {
            term = term * K / n;
            U += term;
        }
        return U;
    }

    struct Probe
    {
        double energy;
        Eigen::VectorXd gradient; // ∂E/∂x, packed as the operator
    };

    // Energy and orbital gradient of the ROHF determinant with orbitals C U.
    Probe probe(const Fixture &f, const Eigen::MatrixXd &C, int nc, int no)
    {
        const Eigen::Index nmo = C.cols();
        const int nocc = nc + no;
        const Eigen::MatrixXd Pa = C.leftCols(nocc) * C.leftCols(nocc).transpose();
        const Eigen::MatrixXd Pb = C.leftCols(nc) * C.leftCols(nc).transpose();
        auto G = HartreeFock::SCF::two_electron_fock_uhf(f.calc, f.pairs, Pa, Pb);
        if (!G)
        {
            std::cerr << "fock build: " << G.error() << '\n';
            std::exit(EXIT_FAILURE);
        }
        const Eigen::MatrixXd &H = f.calc._hcore;
        const Eigen::MatrixXd Fa = H + G->first, Fb = H + G->second;
        Probe p;
        p.energy = 0.5 * ((Pa.cwiseProduct(H + Fa)).sum() + (Pb.cwiseProduct(H + Fb)).sum());
        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(nmo, nmo);
        for (int s = 0; s < 2; ++s)
        {
            const Eigen::MatrixXd Fmo = C.transpose() * (s == 0 ? Fa : Fb) * C;
            const int n = s == 0 ? nocc : nc;
            W.topRows(n) += Fmo.topRows(n);   // n F
            W.leftCols(n) -= Fmo.leftCols(n); // − F n
        }
        const Eigen::MatrixXd R = W.transpose() - W;
        const RotationBlock alpha{nocc, nmo - nocc};
        const RotationBlock open{nc, no, alpha.size()};
        p.gradient.resize(open.end());
        p.gradient << alpha.pack(R.bottomLeftCorner(nmo - nocc, nocc)), open.pack(R.block(nc, 0, no, nc));
        return p;
    }

    Eigen::MatrixXd generator(const Eigen::VectorXd &x, Eigen::Index nmo, int nc, int no)
    {
        const int nocc = nc + no;
        const RotationBlock alpha{nocc, nmo - nocc};
        Eigen::MatrixXd K = alpha.generator(x);
        K.topLeftCorner(nocc, nocc) += RotationBlock{nc, no, alpha.size()}.generator(x);
        return K;
    }

    void check_rohf(const std::string &name, Fixture &f, int nc, int no)
    {
        const auto &scf = f.calc._info._scf;
        const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
        const Eigen::Index nmo = C.cols();
        const OrbitalHessian A = OrbitalHessian::rohf(f.calc, f.pairs, C, scf.alpha.fock, scf.beta.fock, nc, no);

        const Probe p0 = probe(f, C, nc, no);
        report(name + ": probe energy = SCF electronic energy", std::abs(p0.energy - (f.calc._results.total_energy - f.calc._nuclear_repulsion)),
               std::abs(p0.energy), 1e-12);
        report(name + ": ROHF reference is stationary (max|g|)", p0.gradient.cwiseAbs().maxCoeff(), 1.0, 1e-6);

        const Eigen::MatrixXd M = A.materialize();
        report(name + ": A is symmetric", (M - M.transpose()).cwiseAbs().maxCoeff(), M.cwiseAbs().maxCoeff(), 1e-10);
        // apply on several columns equals one action per column.
        Eigen::MatrixXd X(A.size(), 3);
        for (Eigen::Index r = 0; r < X.rows(); ++r)
            for (Eigen::Index c = 0; c < 3; ++c)
                X(r, c) = std::sin(1.3 * static_cast<double>(r) + 0.7 * static_cast<double>(c) + 0.2);
        report(name + ": batched apply = per-column actions", (A.apply(X) - M * X).cwiseAbs().maxCoeff(),
               (M * X).cwiseAbs().maxCoeff(), 1e-11);

        // (A − B), the imaginary-rotation Hessian (Part B of
        // docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md): symmetric, and one paired pass
        // equals the separate actions. Its values are gated by the dynamic α
        // against tests/pyscf/rohf_dynamic_response_prototype.py.
        {
            const Eigen::Index n = A.size();
            Eigen::MatrixXd Mm(n, n);
            for (Eigen::Index c = 0; c < n; ++c)
                Mm.col(c) = A.apply_pair(Eigen::MatrixXd(n, 0), Eigen::VectorXd::Unit(n, c)).second.col(0);
            report(name + ": A − B is symmetric", (Mm - Mm.transpose()).cwiseAbs().maxCoeff(), Mm.cwiseAbs().maxCoeff(),
                   1e-10);
            const auto [Yp, Ym] = A.apply_pair(X, X.leftCols(2));
            report(name + ": apply_pair = (A + B) X, (A − B) X", std::max((Yp - M * X).cwiseAbs().maxCoeff(),
                                                                      (Ym - Mm * X.leftCols(2)).cwiseAbs().maxCoeff()),
                   (M * X).cwiseAbs().maxCoeff(), 1e-11);
            const Eigen::VectorXd m = A.metric();
            report(name + ": metric is n_p − n_q (2, 1, 1)",
                   m.size() == n && (m.array() == 1.0 || m.array() == 2.0).all() ? 0.0 : 1.0, 1.0, 0.5);
        }

        // Z-vector: GMRES against the dense solve of the materialized A.
        {
            const Eigen::VectorXd b = X.col(1);
            auto z = HartreeFock::Correlation::solve_rohf_cphf(f.calc, f.pairs, C, scf.alpha.fock, scf.beta.fock, nc, no, b);
            if (!z)
            {
                report(name + ": solve_rohf_cphf: " + z.error(), 1.0, 1.0, 0.0);
            }
            else
            {
                const Eigen::VectorXd zd = M.partialPivLu().solve(-b);
                report(name + ": solve_rohf_cphf = dense solve of A z = -b", (*z - zd).cwiseAbs().maxCoeff(),
                       zd.cwiseAbs().maxCoeff(), 1e-8);
            }
            auto bad = HartreeFock::Correlation::solve_rohf_cphf(f.calc, f.pairs, C, scf.alpha.fock, scf.beta.fock, nc, no,
                                                                 b.head(b.size() - 1));
            report(name + ": solve_rohf_cphf refuses a wrong-size rhs", bad ? 1.0 : 0.0, 1.0, 0.5);
        }

        const Eigen::VectorXd x = X.col(0).normalized();
        const Eigen::MatrixXd K = generator(x, nmo, nc, no);
        const Eigen::VectorXd Ax = A(x);
        // Five-point stencils.
        const double h = 2e-3;
        double e[5];
        Eigen::VectorXd g[5];
        for (int k = -2; k <= 2; ++k)
        {
            const Probe pk = probe(f, C * expm_antisym(k * h * K), nc, no);
            e[k + 2] = pk.energy;
            g[k + 2] = pk.gradient;
        }
        const double d2e = (-e[0] + 16 * e[1] - 30 * e[2] + 16 * e[3] - e[4]) / (12 * h * h);
        report(name + ": d²E/dt² = 2 xᵀAx", std::abs(d2e - 2 * x.dot(Ax)), std::abs(2 * x.dot(Ax)), 1e-6);
        const Eigen::VectorXd dg = (g[0] - 8 * g[1] + 8 * g[3] - g[4]) / (12 * h);
        report(name + ": dg/dt = 2 A x", (dg - 2 * Ax).cwiseAbs().maxCoeff(), (2 * Ax).cwiseAbs().maxCoeff(), 1e-6);
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return EXIT_FAILURE;

    Eigen::MatrixXd Rw(3, 3); // C1 water (Angstrom)
    Rw << 0.000, 0.000, 0.000,
          0.950, 0.080, 0.030,
         -0.310, 0.920, -0.060;
    Rw *= ANGSTROM_TO_BOHR;
    Eigen::MatrixXd Rc(3, 3); // C1 CH2
    Rc << 0.000, 0.000, 0.000,
          1.080, 0.050, 0.020,
         -0.420, 0.990, -0.070;
    Rc *= ANGSTROM_TO_BOHR;

    {
        auto f = converge({8, 1, 1}, Rw, 1, 2, HartreeFock::SCFType::ROHF);
        if (!f)
        {
            std::cerr << "[FAIL] water cation ROHF: " << f.error() << '\n';
            return EXIT_FAILURE;
        }
        check_rohf("H2O+ doublet", **f, 4, 1);
    }
    {
        auto f = converge({6, 1, 1}, Rc, 0, 3, HartreeFock::SCFType::ROHF);
        if (!f)
        {
            std::cerr << "[FAIL] CH2 triplet ROHF: " << f.error() << '\n';
            return EXIT_FAILURE;
        }
        check_rohf("CH2 triplet", **f, 3, 2);
    }
    // Closed shell: the ROHF operator with no open block is the UHF one on [x, x].
    {
        auto f = converge({8, 1, 1}, Rw, 0, 1, HartreeFock::SCFType::RHF);
        if (!f)
        {
            std::cerr << "[FAIL] water RHF: " << f.error() << '\n';
            return EXIT_FAILURE;
        }
        const auto &scf = (*f)->calc._info._scf;
        const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
        const Eigen::VectorXd &eps = scf.alpha.mo_energies;
        const OrbitalHessian r = OrbitalHessian::rohf((*f)->calc, (*f)->pairs, C, scf.alpha.fock, scf.alpha.fock, 5, 0);
        const OrbitalHessian u = OrbitalHessian::uhf((*f)->calc, (*f)->pairs, C, C, eps, eps, 5, 5);
        Eigen::VectorXd x(r.size());
        for (Eigen::Index k = 0; k < x.size(); ++k)
            x(k) = std::cos(0.7 * static_cast<double>(k) + 0.1);
        Eigen::VectorXd xx(2 * x.size());
        xx << x, x;
        const Eigen::VectorXd yu = u(xx), yr = r(x);
        const Eigen::VectorXd ref = yu.head(x.size()) + yu.tail(x.size());
        report("H2O closed shell: ROHF x = UHF [x, x] summed", (yr - ref).cwiseAbs().maxCoeff(), ref.cwiseAbs().maxCoeff(),
               1e-10);
        // The same for (A − B), with the closed-shell metric 2 (= the UHF
        // identity on [x, x], summed over two spins).
        const Eigen::VectorXd ym = r.apply_pair(Eigen::MatrixXd(x.size(), 0), x).second.col(0);
        const Eigen::VectorXd yum = u.apply_pair(Eigen::MatrixXd(xx.size(), 0), xx).second.col(0);
        const Eigen::VectorXd refm = yum.head(x.size()) + yum.tail(x.size());
        report("H2O closed shell: ROHF (A − B) x = UHF (A − B) [x, x] summed", (ym - refm).cwiseAbs().maxCoeff(),
               refm.cwiseAbs().maxCoeff(), 1e-10);
        report("H2O closed shell: ROHF metric = 2", (r.metric().array() - 2.0).abs().maxCoeff(), 1.0, 1e-15);
    }

    std::cout << (g_ok ? "PASS: rohf_orbital_hessian\n" : "FAIL: rohf_orbital_hessian\n");
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
