// Analytic Hessian explicit terms (docs/ANALYTIC_HESSIAN.md steps 5-6).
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
//  3. The explicit ERI Hessian ¼ Σ Γ ∂²(pq|rs) (_compute_eri_hessian), RHF
//     Γ = 2 P_pq P_rs − P_pr P_qs at a fixed random symmetric P, equals
//     five-point finite differences of the 2e gradient ¼ Σ Γ ∂(pq|rs),
//     built here from the existing first-derivative kernel
//     (_compute_eri_deriv_elem) over the same quartet walk as the gradient.
//     Symmetric and translationally invariant too. The UHF form (random Pα,
//     Pβ; Γ = 2 Pt Pt − 2 (Pα Pα + Pβ Pβ)) passes the same checks and equals
//     the RHF one at Pα = Pβ = P/2.
//  5. The derivative Fock matrices G^x[P] (_compute_derivative_fock, step 7)
//     equal five-point finite differences of the RHF two-electron Fock build
//     J − ½K (_compute_2e_fock_direct) at a fixed random symmetric P with the
//     basis moved, and sum to zero over atoms in each direction.
//     The UHF channels {Pt, 1, Pσ, −1} pass the same checks against the UHF
//     Fock build J[Pt] − K[Pσ] (_compute_2e_fock_uhf_direct) at random Pα, Pβ.
//  4. The block kernel (HgpDeriv2BlockKernel, step 6b) equals the
//     per-component _compute_eri_deriv2_elem on every component of every
//     shell-quartet block of water in 6-31G*, cc-pVDZ and cc-pVTZ (d and f
//     shells; cc-pVTZ one block in 41). The error is relative to the sweep's
//     largest second derivative, not per block: a block that vanishes by
//     symmetry gives O(1) relative roundoff.
//     With allow_attenuated, the same on the erfc kernel (6-31G*).
//  6. The short-range (erfc, ω = 0.33) exchange of a range-separated hybrid:
//     K^x_SR (_compute_derivative_fock with the kernel) against FD of the
//     batched erfc Fock build, and the exchange-only ERI Hessian against FD of
//     the erfc 2e gradient (_compute_eri_deriv_elem on the kernel).
//
// Every displaced geometry re-reads the basis, so the shells move with their
// atom. HESSIAN_FD_H overrides the step (default 1e-3 Bohr).
//
// HESSIAN_TERMS_QUICK=1 skips every comparison and only times the ERI
// Hessian on the H2O2 fixture, printing a bitwise checksum of it: compare the
// checksum across OMP_NUM_THREADS to check thread-count independence.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "integrals/base.h"
#include "integrals/fused_fock.h"
#include "integrals/hgp_deriv2_block_eri.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "require_boys_library.h"

namespace
{
    bool g_ok = true;
    void report(const std::string &what, double worst, double scale, double tol);

    // 4. Block kernel against the per-component kernel, one basis.
    void check_block_kernel(const std::string &basis_name, std::size_t stride,
                            HartreeFock::ERIKernel eri_kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0)
    {
        HartreeFock::Molecule mol;
        mol.natoms = 3;
        mol.atomic_numbers.resize(3);
        mol.atomic_numbers << 8, 1, 1;
        Eigen::MatrixXd R(3, 3);
        R << 0.000, 0.000, 0.117, 0.000, 0.757, -0.469, 0.081, -0.757, -0.469;
        mol.set_standard_from_bohr(R * ANGSTROM_TO_BOHR);
        const auto gbs = std::filesystem::path(get_basis_path()) / basis_name;
        auto basis = HartreeFock::BasisFunctions::read_gbs_basis(gbs.string(), mol, HartreeFock::BasisType::Cartesian);
        if (!basis)
        {
            std::cerr << "[FAIL] " << basis_name << ": " << basis.error() << '\n';
            g_ok = false;
            return;
        }
        const auto pairs = build_shellpairs(*basis);
        const std::size_t nb = basis->nbasis();
        std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
        for (const auto &sp : pairs)
            pair_of[sp.A._index * nb + sp.B._index] = &sp;
        std::vector<const HartreeFock::ContractedView *> views;
        const auto groups = HartreeFock::Integrals::fused_shell_groups(pairs, nb, views);
        std::vector<double> norm_ratio(nb, 1.0);
        std::vector<int> L(groups.size());
        for (std::size_t g = 0; g < groups.size(); ++g)
        {
            const auto &first = *views[groups[g].first_ao];
            L[g] = first._cartesian[0] + first._cartesian[1] + first._cartesian[2];
            for (std::size_t c = 0; c < groups[g].n_components; ++c)
                norm_ratio[groups[g].first_ao + c] = views[groups[g].first_ao + c]->_component_norm / first._component_norm;
        }
        HartreeFock::Integrals::HgpDeriv2BlockKernel kernel;
        kernel.allow_attenuated = eri_kernel != HartreeFock::ERIKernel::Coulomb;
        HartreeFock::Integrals::BlockEriRequest r;
        r.norm_ratio = norm_ratio.data();
        r.kernel = eri_kernel;
        r.omega = omega;
        std::array<double, 81> blk{};
        double worst = 0.0, scale = 0.0;
        std::size_t nblocks = 0, declined = 0, ncomp = 0, counter = 0;
        const std::size_t ng = groups.size();
        for (std::size_t a = 0; a < ng; ++a)
            for (std::size_t b = a; b < ng; ++b)
                for (std::size_t c = 0; c < ng; ++c)
                    for (std::size_t d = c; d < ng; ++d)
                    {
                        if (counter++ % stride != 0)
                            continue;
                        const std::size_t s4[4] = {a, b, c, d};
                        r.ab = pair_of[groups[a].first_ao * nb + groups[b].first_ao];
                        r.cd = pair_of[groups[c].first_ao * nb + groups[d].first_ao];
                        for (int s = 0; s < 4; ++s)
                        {
                            r.views[s] = &views[groups[s4[s]].first_ao];
                            r.n[s] = groups[s4[s]].n_components;
                            r.L[s] = L[s4[s]];
                        }
                        ++nblocks;
                        if (!kernel.prepare(r))
                        {
                            ++declined;
                            continue;
                        }
                        for (std::size_t ca = 0; ca < r.n[0]; ++ca)
                            for (std::size_t cb = 0; cb < r.n[1]; ++cb)
                                for (std::size_t cc = 0; cc < r.n[2]; ++cc)
                                    for (std::size_t cd = 0; cd < r.n[3]; ++cd)
                                    {
                                        const std::size_t i = groups[a].first_ao + ca, j = groups[b].first_ao + cb;
                                        const std::size_t k = groups[c].first_ao + cc, l = groups[d].first_ao + cd;
                                        if (i > j || k > l)
                                            continue;
                                        kernel.deriv2(ca, cb, cc, cd, blk);
                                        const auto ref = HartreeFock::ObaraSaika::_compute_eri_deriv2_elem(
                                            *pair_of[i * nb + j], *pair_of[k * nb + l], eri_kernel, omega);
                                        for (int x = 0; x < 81; ++x)
                                        {
                                            worst = std::max(worst, std::abs(blk[x] - ref[x]));
                                            scale = std::max(scale, std::abs(ref[x]));
                                        }
                                        ++ncomp;
                                    }
                    }
        report(std::format("block vs per-component{}, water/{} ({} blocks, {} components, {} declined)",
                           eri_kernel == HartreeFock::ERIKernel::Coulomb ? "" : " (erfc)", basis_name,
                           nblocks, ncomp, declined),
               worst, scale, 1e-12);
        g_ok = g_ok && declined == 0;
    }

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

    // A Hessian is symmetric, and every row sums to zero over atoms in each
    // direction (moving the whole molecule changes nothing).
    void structure(const std::string &what, const Eigen::MatrixXd &H, Eigen::Index natoms)
    {
        report(what + " symmetry", (H - H.transpose()).cwiseAbs().maxCoeff(), H.cwiseAbs().maxCoeff(), 1e-12);
        double trans = 0.0;
        for (Eigen::Index r = 0; r < H.rows(); ++r)
            for (int q = 0; q < 3; ++q)
            {
                double s = 0.0;
                for (Eigen::Index a = 0; a < natoms; ++a)
                    s += H(r, 3 * a + q);
                trans = std::max(trans, std::abs(s));
            }
        report(what + " translational invariance", trans, H.cwiseAbs().maxCoeff(), 1e-10);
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
    const bool quick = std::getenv("HESSIAN_TERMS_QUICK") != nullptr;
    if (!quick)
    {
        check_block_kernel("6-31g*", 1);
        check_block_kernel("cc-pVDZ", 1);
        check_block_kernel("cc-pVTZ", 41);
        check_block_kernel("6-31g*", 1, HartreeFock::ERIKernel::ShortRange, 0.33);
    }
    // C1 H2O2 (Angstrom).
    const std::vector<int> z = {8, 8, 1, 1};
    Eigen::MatrixXd R(4, 3);
    R << 0.000, 0.000, 0.000,
         1.452, 0.031, -0.018,
        -0.297, 0.903, 0.142,
         1.738, -0.215, 0.884;
    R *= ANGSTROM_TO_BOHR;
    const double h = std::getenv("HESSIAN_FD_H") ? std::atof(std::getenv("HESSIAN_FD_H")) : 1e-3;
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
    if (quick)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const Eigen::MatrixXd Hq =
            HartreeFock::ObaraSaika::_compute_eri_hessian(f0->pairs, z.size(), f0->ao_atom, P, 1.0, 1e-14);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::uint64_t h = 1469598103934665603ULL; // FNV-1a over the bytes
        const auto *bytes = reinterpret_cast<const unsigned char *>(Hq.data());
        for (std::size_t b = 0; b < sizeof(double) * static_cast<std::size_t>(Hq.size()); ++b)
            h = (h ^ bytes[b]) * 1099511628211ULL;
        std::cout << std::format("[TIME] ERI Hessian {:.3f} s  checksum {:016x}\n", dt, h);
        return EXIT_SUCCESS;
    }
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
    structure("1e Hessian", H, R.rows());

    // 5. Derivative Fock matrices at the same fixed P.
    {
        const auto t0 = std::chrono::steady_clock::now();
        const auto Gx = HartreeFock::ObaraSaika::_compute_derivative_fock(f0->pairs, z.size(), f0->ao_atom, P, 1.0, 1e-14);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto G_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
        {
            auto f = build(z, Rd);
            return HartreeFock::ObaraSaika::_compute_2e_fock_direct(f->pairs, P, nb, HartreeFock::ERIKernel::Coulomb,
                                                                   0.0, 1e-14);
        };
        double wG = 0, sG = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::MatrixXd fd = five_point(G_at, a, q);
                wG = std::max(wG, (fd - Gx[static_cast<std::size_t>(3 * a + q)]).cwiseAbs().maxCoeff());
                sG = std::max(sG, fd.cwiseAbs().maxCoeff());
            }
        std::cout << std::format("[TIME] derivative Fock matrices {:.3f} s\n", dt);
        report("G^x vs FD of J - K/2 at fixed P", wG, sG, 1e-8);
        double trans = 0.0;
        for (int q = 0; q < 3; ++q)
        {
            Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(nb, nb);
            for (Eigen::Index a = 0; a < R.rows(); ++a)
                sum += Gx[static_cast<std::size_t>(3 * a + q)];
            trans = std::max(trans, sum.cwiseAbs().maxCoeff());
        }
        report("G^x translational invariance", trans, sG, 1e-10);

        // The channel form with raw K^x of an antisymmetric density
        // (dynamic Raman, docs/ANALYTIC_DYNAMIC_RAMAN.md, the derivative Fock on channels), against
        // FD of the batched direct Fock build of the same channel.
        Eigen::MatrixXd Araw = Eigen::MatrixXd::Random(nb, nb);
        const Eigen::MatrixXd A = 0.2 * (Araw - Araw.transpose()); // not in place: aliasing
        const std::vector<HartreeFock::Integrals::FockChannel> kch{{nullptr, 0.0, &A, 1.0}};
        const auto Kx = HartreeFock::ObaraSaika::_compute_derivative_fock(f0->pairs, z.size(), f0->ao_atom, kch, 1e-14);
        const auto K_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
        {
            auto f = build(z, Rd);
            return _compute_2e_fock_batch(f->pairs, kch, nb, HartreeFock::IntegralMethod::ObaraSaika,
                                                      HartreeFock::ERIKernel::Coulomb, 0.0, 1e-14)
                .front();
        };
        double wK = 0, sK = 0, aK = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::MatrixXd &k = Kx[static_cast<std::size_t>(3 * a + q)];
                const Eigen::MatrixXd fd = five_point(K_at, a, q);
                wK = std::max(wK, (fd - k).cwiseAbs().maxCoeff());
                sK = std::max(sK, fd.cwiseAbs().maxCoeff());
                aK = std::max(aK, (k + k.transpose()).cwiseAbs().maxCoeff());
            }
        report("K^x of an antisymmetric density vs FD at fixed A", wK, sK, 1e-8);
        report("K^x of an antisymmetric density is antisymmetric", aK, sK, 1e-12);
    }

    // 5b. The UHF derivative Fock (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step
    // 1.2): channels {Pt, 1, Pσ, −1}, one per spin, in one pass, against FD of
    // the UHF Fock build G_σ = J[Pt] − K[Pσ] (_compute_2e_fock_uhf_direct).
    {
        Eigen::MatrixXd Pa = Eigen::MatrixXd::Random(nb, nb), Pb = Eigen::MatrixXd::Random(nb, nb);
        Pa = 0.5 * (Pa + Pa.transpose()).eval();
        Pb = 0.5 * (Pb + Pb.transpose()).eval();
        const Eigen::MatrixXd Pt = Pa + Pb;
        const std::vector<HartreeFock::Integrals::FockChannel> uch{{&Pt, 1.0, &Pa, -1.0}, {&Pt, 1.0, &Pb, -1.0}};
        const auto Gx = HartreeFock::ObaraSaika::_compute_derivative_fock(f0->pairs, z.size(), f0->ao_atom, uch, 1e-14);
        const auto G_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
        {
            auto f = build(z, Rd);
            const auto [Ga, Gb] = HartreeFock::ObaraSaika::_compute_2e_fock_uhf_direct(
                f->pairs, Pa, Pb, nb, HartreeFock::ERIKernel::Coulomb, 0.0, 1e-14);
            Eigen::MatrixXd both(nb, 2 * nb);
            both << Ga, Gb;
            return both;
        };
        double wG = 0, sG = 0, trans = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::MatrixXd fd = five_point(G_at, a, q);
                const std::size_t x = static_cast<std::size_t>(3 * a + q);
                for (int m = 0; m < 2; ++m)
                    wG = std::max(wG, (fd.middleCols(m * nb, nb) - Gx[2 * x + m]).cwiseAbs().maxCoeff());
                sG = std::max(sG, fd.cwiseAbs().maxCoeff());
            }
        for (int q = 0; q < 3; ++q)
            for (int m = 0; m < 2; ++m)
            {
                Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(nb, nb);
                for (Eigen::Index a = 0; a < R.rows(); ++a)
                    sum += Gx[2 * static_cast<std::size_t>(3 * a + q) + m];
                trans = std::max(trans, sum.cwiseAbs().maxCoeff());
            }
        report("UHF G^x_s vs FD of J[Pt] - K[Ps] at fixed Pa, Pb", wG, sG, 1e-8);
        report("UHF G^x_s translational invariance", trans, sG, 1e-10);
    }

    // 3. The explicit ERI Hessian at a fixed random P (RHF Γ).
    constexpr double tol_eri = 1e-14;
    const auto gamma = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
    { return 2.0 * P(i, j) * P(k, l) - P(i, k) * P(j, l); };
    // The 2e gradient ¼ Σ Γ ∂(pq|rs) per component, for any Γ. Each bra pair p
    // sums into its own row and the rows are added in p order, so the result
    // does not depend on the thread count. Threaded because the five-point FD
    // calls it 4 × 3N times per check (4 s each serial, the bulk of the test).
    const auto g2_with = [&](const auto &gamma_fn, const Eigen::MatrixXd &Rd,
                             HartreeFock::ERIKernel kern = HartreeFock::ERIKernel::Coulomb,
                             double w = 0.0) -> Eigen::VectorXd
    {
        const auto pair_gamma = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
        {
            double g = gamma_fn(i, j, k, l);
            if (k != l) g += gamma_fn(i, j, l, k);
            if (i != j) g += gamma_fn(j, i, k, l);
            if (i != j && k != l) g += gamma_fn(j, i, l, k);
            return g;
        };
        auto f = build(z, Rd);
        const auto &sp = f->pairs;
        const auto np = static_cast<std::ptrdiff_t>(sp.size());
        Eigen::MatrixXd rows = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(ncoord), np);
#pragma omp parallel for schedule(dynamic, 1)
        for (std::ptrdiff_t pi = 0; pi < np; ++pi)
        {
            const auto p = static_cast<std::size_t>(pi);
            auto g = rows.col(pi);
            for (std::size_t r = p; r < sp.size(); ++r)
            {
                const std::size_t i = sp[p].A._index, j = sp[p].B._index, k = sp[r].A._index, l = sp[r].B._index;
                double gm = pair_gamma(i, j, k, l);
                if (r != p) gm += pair_gamma(k, l, i, j);
                const auto dI = HartreeFock::ObaraSaika::_compute_eri_deriv_elem(sp[p], sp[r], kern, w);
                const int atom[4] = {f->ao_atom[i], f->ao_atom[j], f->ao_atom[k], f->ao_atom[l]};
                for (int c = 0; c < 4; ++c)
                    for (int d = 0; d < 3; ++d)
                        g(3 * atom[c] + d) += 0.25 * gm * dI[3 * c + d];
            }
        }
        Eigen::VectorXd g = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ncoord));
        for (std::ptrdiff_t pi = 0; pi < np; ++pi)
            g += rows.col(pi);
        return g;
    };
    const auto g2_at = [&](const Eigen::MatrixXd &Rd) { return g2_with(gamma, Rd); };
    const auto t0 = std::chrono::steady_clock::now();
    const Eigen::MatrixXd H2 =
        HartreeFock::ObaraSaika::_compute_eri_hessian(f0->pairs, z.size(), f0->ao_atom, P, 1.0, tol_eri);
    const auto t1 = std::chrono::steady_clock::now();
    const Eigen::VectorXd g2_0 = g2_at(R);
    const auto t2 = std::chrono::steady_clock::now();
    std::cout << std::format("[TIME] ERI Hessian {:.2f} s (threaded); per-component 2e gradient {:.2f} s (threaded, fixed-order sum)\n",
                             std::chrono::duration<double>(t1 - t0).count(),
                             std::chrono::duration<double>(t2 - t1).count());
    double w2 = 0, s2 = 0;
    for (Eigen::Index a = 0; a < R.rows(); ++a)
        for (int q = 0; q < 3; ++q)
        {
            const Eigen::VectorXd col = five_point(g2_at, a, q);
            w2 = std::max(w2, (col - H2.col(3 * a + q)).cwiseAbs().maxCoeff());
            s2 = std::max(s2, col.cwiseAbs().maxCoeff());
        }
    report("ERI Hessian vs FD of the 2e gradient", w2, s2, 1e-8);
    structure("ERI Hessian", H2, R.rows());

    // 3b. The UHF form (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.1): at
    // Pα = Pβ = P/2 it is the RHF one, and at independent random Pα, Pβ it is
    // the derivative of the UHF 2e gradient, Γ = 2 Pt Pt − 2 (Pα Pα + Pβ Pβ).
    {
        const Eigen::MatrixXd half = 0.5 * P;
        const Eigen::MatrixXd Hu = HartreeFock::ObaraSaika::_compute_eri_hessian(
            f0->pairs, z.size(), f0->ao_atom, half, half, 1.0, tol_eri);
        report("UHF ERI Hessian at Pa = Pb = P/2 vs RHF", (Hu - H2).cwiseAbs().maxCoeff(),
               H2.cwiseAbs().maxCoeff(), 1e-12);
    }
    {
        Eigen::MatrixXd Pa(nb, nb), Pb(nb, nb);
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j = 0; j < nb; ++j)
                Pa(i, j) = dist(rng), Pb(i, j) = dist(rng);
        Pa = 0.5 * (Pa + Pa.transpose()).eval();
        Pb = 0.5 * (Pb + Pb.transpose()).eval();
        const auto gamma_u = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
        {
            return 2.0 * (Pa(i, j) + Pb(i, j)) * (Pa(k, l) + Pb(k, l)) -
                   2.0 * (Pa(i, k) * Pa(j, l) + Pb(i, k) * Pb(j, l));
        };
        const auto g2u_at = [&](const Eigen::MatrixXd &Rd) { return g2_with(gamma_u, Rd); };
        const Eigen::MatrixXd Hu = HartreeFock::ObaraSaika::_compute_eri_hessian(
            f0->pairs, z.size(), f0->ao_atom, Pa, Pb, 1.0, tol_eri);
        double wu = 0, su = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::VectorXd col = five_point(g2u_at, a, q);
                wu = std::max(wu, (col - Hu.col(3 * a + q)).cwiseAbs().maxCoeff());
                su = std::max(su, col.cwiseAbs().maxCoeff());
            }
        report("UHF ERI Hessian vs FD of the UHF 2e gradient", wu, su, 1e-8);
        structure("UHF ERI Hessian", Hu, R.rows());
    }

    // 6. Short-range exchange (erfc) of a range-separated hybrid.
    {
        constexpr auto SR = HartreeFock::ERIKernel::ShortRange;
        constexpr double omega = 0.33;
        const std::vector<HartreeFock::Integrals::FockChannel> kch{{nullptr, 0.0, &P, -0.5}};
        const auto Kx =
            HartreeFock::ObaraSaika::_compute_derivative_fock(f0->pairs, z.size(), f0->ao_atom, kch, 1e-14, SR, omega);
        const auto K_at = [&](const Eigen::MatrixXd &Rd) -> Eigen::MatrixXd
        {
            auto f = build(z, Rd);
            return _compute_2e_fock_batch(f->pairs, kch, nb, HartreeFock::IntegralMethod::ObaraSaika, SR, omega,
                                          1e-14)
                .front();
        };
        double wK = 0, sK = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::MatrixXd fd = five_point(K_at, a, q);
                wK = std::max(wK, (fd - Kx[static_cast<std::size_t>(3 * a + q)]).cwiseAbs().maxCoeff());
                sK = std::max(sK, fd.cwiseAbs().maxCoeff());
            }
        report("erfc K^x vs FD of the erfc K build", wK, sK, 1e-8);

        // Exchange only: J is never attenuated.
        const auto gamma_x = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
        { return -P(i, k) * P(j, l); };
        const auto g2x_at = [&](const Eigen::MatrixXd &Rd) { return g2_with(gamma_x, Rd, SR, omega); };
        const Eigen::MatrixXd Hx = HartreeFock::ObaraSaika::_compute_eri_hessian(f0->pairs, z.size(), f0->ao_atom, P,
                                                                                1.0, tol_eri, SR, omega);
        double wx = 0, sx = 0;
        for (Eigen::Index a = 0; a < R.rows(); ++a)
            for (int q = 0; q < 3; ++q)
            {
                const Eigen::VectorXd col = five_point(g2x_at, a, q);
                wx = std::max(wx, (col - Hx.col(3 * a + q)).cwiseAbs().maxCoeff());
                sx = std::max(sx, col.cwiseAbs().maxCoeff());
            }
        report("erfc exchange ERI Hessian vs FD of the erfc 2e gradient", wx, sx, 1e-8);
        structure("erfc exchange ERI Hessian", Hx, R.rows());
    }
    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
