// RI-DH steps 3, 4 and 6 (docs/RI_DH_GRADIENT.md).
//
// Step 3: the five Eq. 40 MO-ERI sectors from the fitted pair factors, build_dh_eq40_mo_eri_blocks with a
// pair_factors source, against the conventional builder run on the fitted AO
// tensor (mu nu|lambda sigma)_fit = sum_Q B[Q](mu,nu) B[Q](lambda,sigma),
// rebuilt here from the unpacked factors (build_ri_3index_unpacked), not from
// the packed ones the production path reads. Exact algebra: 1e-12.
//
// Two frames: one passed twice (RKS) and two different ones with unequal
// occupied/virtual counts (a UKS spin pair), plus an empty occupied space
// (a spin with no electrons), which must give empty sectors.
//
// Step 4: the Eq. 47 pair contraction under mp2_use_ri, sum over ordered AO
// quartets of P(mu nu|kappa tau) d(mu nu|kappa tau)_fit / dR, through the
// production Eq. 33 callback (pair channels streamed by occupied tile into
// build_ri_two_electron_gradient), against the dense contraction of the fitted
// four-centre derivative dJ V^-1 J^T + J V^-1 dJ^T - J V^-1 dV V^-1 J^T built
// here from the 3c and 2c derivative tensors. Two channels: one frame twice,
// scale 1, and a spin pair with unequal counts, scale 2.
//
// Step 6: the separable Eq. 46 term under scf_ri_jk (DHFittedJK by
// polarization of build_ri_scf_two_electron_gradient) against the same dense
// fitted derivative, with a Coulomb pair and two exchange terms.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/types.h"
#include "basis/basis.h"
#include "basis/rifit.h"
#include "dft/dh_integrals.h"
#include "dft/dh_pt2_gradient.h"
#include "integrals/os.h"
#include "post_hf/ri/ri_eri.h"
#include "require_boys_library.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace
{
    bool g_ok = true;
    void fail(const std::string &m)
    {
        std::cerr << "FAIL: " << m << '\n';
        g_ok = false;
    }
    std::filesystem::path repo_root()
    {
        if (const char *env = std::getenv("BASIS_PATH"); env && *env)
            return std::filesystem::path(env).parent_path();
        return std::filesystem::current_path();
    }
    Eigen::MatrixXd synth(Eigen::Index r, Eigen::Index c, double seed)
    {
        Eigen::MatrixXd m(r, c);
        for (Eigen::Index i = 0; i < r; ++i)
            for (Eigen::Index j = 0; j < c; ++j)
                m(i, j) = std::sin(seed + 0.37 * i - 0.53 * j + 0.11 * i * j);
        return m;
    }
    double max_rel(const std::vector<double> &a, const std::vector<double> &b)
    {
        if (a.size() != b.size()) return 1e300;
        double d = 0.0, s = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            d = std::max(d, std::abs(a[k] - b[k]));
            s = std::max(s, std::abs(b[k]));
        }
        return d / std::max(1.0, s);
    }
}

int main()
{
    if (!require_boys_library()) return 1;

    using HartreeFock::BasisFunctions::read_gbs_basis;
    using HartreeFock::BasisFunctions::read_ri_basis;
    using namespace HartreeFock::Correlation::RI;

    const auto root = repo_root();
    HartreeFock::Molecule mol;
    mol.natoms = 3;
    mol.atomic_numbers.resize(3);
    mol.atomic_numbers << 8, 1, 1;
    mol._standard.resize(3, 3);
    mol._standard << 0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11;
    mol._standard_is_bohr = true;

    HartreeFock::Calculator calc;
    calc._molecule = mol;
    calc._basis._basis_name = "sto-3g";
    calc._basis._basis_path = (root / "basis-sets").string();
    calc._integral._engine = HartreeFock::IntegralMethod::HeadGordonPople;
    calc._mp2.use_ri = true;
    calc._mp2.ri_basis_name = "cc-pVDZ-RIFIT";
    calc._mp2.ri_basis_path = (root / "basis-sets").string();
    calc._mp2.ri_lindep = 1e-7;

    auto basis_res = read_gbs_basis((root / "basis-sets" / "sto-3g").string(),
                                    mol, HartreeFock::BasisType::Cartesian);
    if (!basis_res) { fail("read_gbs_basis: " + basis_res.error()); return 1; }
    calc._shells = std::move(*basis_res);
    auto aux_res = read_ri_basis((root / "basis-sets" / "cc-pVDZ-RIFIT").string(), mol);
    if (!aux_res) { fail("read_ri_basis: " + aux_res.error()); return 1; }
    calc._ri_aux_basis = std::make_shared<HartreeFock::AuxBasis>(std::move(*aux_res));
    if (auto p = ensure_ri_metric_ready(calc); !p) { fail(p.error()); return 1; }

    // The production source: fitted factors, no AO tensor.
    std::vector<double> unused;
    const auto source = DFT::dh_eq40_integral_source(calc, {}, unused);
    if (!source || source->pair_factors == nullptr || source->eri_ao != nullptr || !unused.empty())
    {
        fail("dh_eq40_integral_source under mp2_use_ri must give fitted factors and no AO tensor");
        return 1;
    }
    const auto nao = static_cast<std::size_t>(calc._shells.nbasis());
    if (source->nao != nao) { fail("source dimension"); return 1; }

    // The oracle: the fitted AO tensor from the unpacked factors.
    const std::vector<Eigen::MatrixXd> B = build_ri_3index_unpacked(calc);
    std::vector<double> fitted(nao * nao * nao * nao, 0.0);
    for (const auto &q : B)
        for (std::size_t p = 0; p < nao; ++p)
            for (std::size_t r = 0; r < nao; ++r)
            {
                const double bpr = q(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(r));
                if (bpr == 0.0) continue;
                for (std::size_t s = 0; s < nao; ++s)
                    for (std::size_t t = 0; t < nao; ++t)
                        fitted[((p * nao + r) * nao + s) * nao + t] +=
                            bpr * q(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(t));
            }
    const DFT::DHEq40IntegralSource dense{&fitted, nullptr, nao};

    const auto n = static_cast<Eigen::Index>(nao);
    const struct
    {
        const char *label;
        Eigen::MatrixXd o1, v1, o2, v2;
    } frames[] = {
        {"one frame twice (RKS)", synth(n, 3, 0.1), synth(n, 4, 0.2), synth(n, 3, 0.1), synth(n, 4, 0.2)},
        {"spin pair (UKS ab)", synth(n, 3, 0.3), synth(n, 4, 0.4), synth(n, 2, 0.5), synth(n, 5, 0.6)},
        {"empty occupied space", Eigen::MatrixXd(n, 0), synth(n, 7, 0.7), synth(n, 2, 0.8), synth(n, 5, 0.9)},
    };
    for (const auto &f : frames)
    {
        const auto ri = DFT::build_dh_eq40_mo_eri_blocks(*source, f.o1, f.v1, f.o2, f.v2);
        const auto ref = DFT::build_dh_eq40_mo_eri_blocks(dense, f.o1, f.v1, f.o2, f.v2);
        if (!ri || !ref) { fail(std::string(f.label) + ": builder failed"); continue; }
        const std::pair<const char *, double> d[] = {
            {"ovov", max_rel(ri->ovov, ref->ovov)}, {"vvov", max_rel(ri->vvov, ref->vvov)},
            {"ooov", max_rel(ri->ooov, ref->ooov)}, {"ovvv", max_rel(ri->ovvv, ref->ovvv)},
            {"ovoo", max_rel(ri->ovoo, ref->ovoo)}};
        std::cout << f.label << ":";
        for (const auto &[name, v] : d)
        {
            std::cout << ' ' << name << ' ' << v;
            if (!(v <= 1e-12)) fail(std::string(f.label) + ": sector " + name + " differs");
        }
        std::cout << '\n';
        const bool empty_occ = f.o1.cols() == 0;
        if (empty_occ != ri->ovov.empty() || ri->vvov.empty() || (empty_occ && !ri->ovoo.empty()))
            fail(std::string(f.label) + ": empty-sector pattern");
    }

    // ---- Step 4: the Eq. 47 contraction on fitted derivatives ----
    {
        const auto take = [](auto r, const char *what) {
            if (!r) { fail(std::string(what) + ": " + r.error()); throw std::runtime_error(what); }
            return std::move(*r);
        };
        try
        {
            const Eigen::MatrixXd J = take(compute_3c_eri(calc), "compute_3c_eri");
            const Eigen::MatrixXd V = take(compute_2c_eri(*calc._ri_aux_basis), "compute_2c_eri");
            const auto dJ = take(compute_3c_eri_deriv(calc), "compute_3c_eri_deriv");
            const auto dV = take(compute_2c_eri_deriv(calc), "compute_2c_eri_deriv");
            const Eigen::MatrixXd X = V.llt().solve(J.transpose()).transpose(); // J V^-1, no explicit inverse
            const auto pk = [](Eigen::Index a, Eigen::Index b)
            { const Eigen::Index hi = std::max(a, b), lo = std::min(a, b); return hi * (hi + 1) / 2 + lo; };

            struct Channel
            {
                Eigen::MatrixXd cs, ct;
                int os, vs, ot, vt;
                double scale;
                std::vector<double> amp; // [i, a, j, b]
            };
            std::vector<Channel> ch;
            ch.push_back({synth(n, 7, 1.1), synth(n, 7, 1.1), 3, 4, 3, 4, 1.0, {}});
            ch.push_back({synth(n, 7, 1.3), synth(n, 7, 1.5), 3, 4, 2, 5, 2.0, {}});
            for (auto &c : ch)
            {
                c.amp.resize(static_cast<std::size_t>(c.os) * c.vs * c.ot * c.vt);
                for (std::size_t k = 0; k < c.amp.size(); ++k)
                    c.amp[k] = 0.1 * std::sin(0.7 + 1.3 * static_cast<double>(k));
            }

            // Dense pair density P[mu nu kappa tau] = sum_c scale C C C C A.
            std::vector<double> P(nao * nao * nao * nao, 0.0);
            for (const auto &c : ch)
                for (int i = 0; i < c.os; ++i) for (int a = 0; a < c.vs; ++a)
                    for (int j = 0; j < c.ot; ++j) for (int b = 0; b < c.vt; ++b)
                    {
                        const double t = c.scale * c.amp[((static_cast<std::size_t>(i) * c.vs + a) * c.ot + j) * c.vt + b];
                        for (std::size_t m = 0; m < nao; ++m) for (std::size_t u = 0; u < nao; ++u)
                        {
                            const double bra = t * c.cs(static_cast<Eigen::Index>(m), i) *
                                               c.cs(static_cast<Eigen::Index>(u), c.os + a);
                            for (std::size_t k = 0; k < nao; ++k) for (std::size_t w = 0; w < nao; ++w)
                                P[((m * nao + u) * nao + k) * nao + w] += bra * c.ct(static_cast<Eigen::Index>(k), j) *
                                                                         c.ct(static_cast<Eigen::Index>(w), c.ot + b);
                        }
                    }
            Eigen::VectorXd ref = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dJ.size()));
            for (std::size_t x = 0; x < dJ.size(); ++x)
            {
                const Eigen::MatrixXd D = dJ[x] * X.transpose() + X * dJ[x].transpose() - X * dV[x] * X.transpose();
                double sum = 0.0;
                for (std::size_t m = 0; m < nao; ++m) for (std::size_t u = 0; u < nao; ++u)
                    for (std::size_t k = 0; k < nao; ++k) for (std::size_t w = 0; w < nao; ++w)
                        sum += P[((m * nao + u) * nao + k) * nao + w] *
                               D(pk(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(u)),
                                 pk(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(w)));
                ref(static_cast<Eigen::Index>(x)) = sum;
            }

            // Production: the Eq. 33 callback with only pair channels.
            DFT::Gradient::DHEq33TwoParticleSource source33;
            source33.n_ao = static_cast<int>(nao);
            source33.coulomb_d = source33.coulomb_p = Eigen::MatrixXd::Zero(n, n);
            for (const auto &c : ch)
            {
                DFT::Gradient::DHPairChannel p{c.os, c.vs, c.ot, c.vt, &c.cs, &c.ct, {}};
                p.c_s_working = &c.cs;
                p.c_t_working = &c.ct;
                p.fill_amplitudes = [&c](int i0, int count, double *out)
                {
                    const std::size_t row = static_cast<std::size_t>(c.vs) * c.ot * c.vt;
                    for (std::size_t k = 0; k < static_cast<std::size_t>(count) * row; ++k)
                        out[k] = c.scale * c.amp[static_cast<std::size_t>(i0) * row + k];
                };
                source33.pair.push_back(std::move(p));
            }
            if (auto r = ensure_ri_3c_ready(calc); !r) throw std::runtime_error(r.error());
            const auto derivatives = take(DFT::build_dh_eq33_derivative_integrals(calc), "derivatives");
            const auto got = take(derivatives.direct_two_electron(source33), "Eq. 33 callback");
            const double scale_ref = std::max(1.0, ref.cwiseAbs().maxCoeff());
            const double d47 = (got.nonseparable - ref).cwiseAbs().maxCoeff() / scale_ref;
            const double sep = got.separable.cwiseAbs().maxCoeff();
            std::cout << "Eq. 47 fitted contraction vs dense fitted derivative: " << d47
                      << " (|ref| " << ref.norm() << "), separable " << sep << '\n';
            if (!(d47 <= 1e-12) || ref.norm() < 1e-6) fail("Eq. 47 RI contraction differs from the dense fitted derivative");
            if (sep != 0.0) fail("Eq. 47 check: a zero separable density gave a nonzero separable term");

            // ---- Conventional Eq. 47 (docs/DH_GRADIENT_PARALLEL_SCOPE.md step 4) ----
            // The same channels on four-centre integrals, through the shared
            // gradient loop, against the literal sum over ordered AO quartets of
            // P times the Obara-Saika derivative. The second channel is not bra <->
            // ket symmetric, so a contraction from one side only fails here.
            {
                const auto &bf = calc._shells._basis_functions;
                const auto atom_of = [&](std::size_t mu) {
                    Eigen::Index a = 0;
                    (mol._standard.rowwise() - bf[mu]._shell->_center.transpose()).rowwise().norm().minCoeff(&a);
                    return a;
                };
                Eigen::VectorXd ref4 = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * mol.natoms));
                for (std::size_t m = 0; m < nao; ++m) for (std::size_t u = 0; u < nao; ++u)
                    for (std::size_t k = 0; k < nao; ++k) for (std::size_t w = 0; w < nao; ++w)
                    {
                        const auto d = HartreeFock::ObaraSaika::_compute_eri_deriv_elem(
                            HartreeFock::ShellPair(bf[m], bf[u]), HartreeFock::ShellPair(bf[k], bf[w]));
                        const Eigen::Index at[4] = {atom_of(m), atom_of(u), atom_of(k), atom_of(w)};
                        for (int c = 0; c < 4; ++c) for (int q = 0; q < 3; ++q)
                            ref4(3 * at[c] + q) += P[((m * nao + u) * nao + k) * nao + w] * d[3 * c + q];
                    }
                calc._mp2.use_ri = false;
                const auto engine = calc._integral._engine;
                const double tol = calc._integral._tol_eri;
                calc._integral._tol_eri = 0.0;
                using HartreeFock::IntegralMethod;
                for (const auto &[name, method] : {std::pair{"os", IntegralMethod::ObaraSaika},
                                                   std::pair{"hgp", IntegralMethod::HeadGordonPople},
                                                   std::pair{"auto", IntegralMethod::Auto}})
                {
                    calc._integral._engine = method;
                    Eigen::VectorXd one_thread;
                    for (const std::size_t budget : {std::size_t{1}, std::size_t{256} << 20})
                        for (const int threads : {1, 4})
                        {
#ifdef USE_OPENMP
                            omp_set_num_threads(threads);
#endif
                            const auto direct = take(DFT::build_dh_eq33_derivative_integrals(calc, budget), "derivatives (4c)");
                            const Eigen::VectorXd g = take(direct.direct_two_electron(source33), "Eq. 33 callback (4c)").nonseparable;
                            const double e = (g - ref4).cwiseAbs().maxCoeff() / std::max(1.0, ref4.cwiseAbs().maxCoeff());
                            std::cout << "Eq. 47 four-centre, engine " << name << ", budget " << budget << ", threads "
                                      << threads << ": " << e << " (|ref| " << ref4.norm() << ")\n";
                            if (!(e <= 1e-11) || ref4.norm() < 1e-6)
                                fail("Eq. 47 four-centre contraction differs from the literal sum");
                            if (threads == 1) one_thread = g;
                            else if (g != one_thread) fail("Eq. 47 four-centre contraction depends on the thread count");
                        }
                }
                // Nonfinite amplitudes (a failed read) must be refused.
                auto broken = source33;
                broken.pair[0].fill_amplitudes = [](int, int count, double *out)
                { std::fill_n(out, count * 4 * 3 * 4, std::numeric_limits<double>::quiet_NaN()); };
                if (take(DFT::build_dh_eq33_derivative_integrals(calc), "derivatives (4c)").direct_two_electron(broken))
                    fail("Eq. 47 four-centre contraction accepted nonfinite amplitudes");
                calc._integral._engine = engine;
                calc._integral._tol_eri = tol;
                calc._mp2.use_ri = true;
            }

            // ---- Step 6: the separable Eq. 46 term under scf_ri_jk ----
            // sum over ordered quartets of D_c(mu nu)P_c(kappa tau) +
            // sum_x f_x D_x(mu kappa)P_x(nu tau) against the same dense fitted
            // derivative; two exchange terms, as the UKS source has.
            {
                const auto sym = [](Eigen::MatrixXd m) { return Eigen::MatrixXd(0.5 * (m + m.transpose())); };
                DFT::Gradient::DHEq33TwoParticleSource src6;
                src6.n_ao = static_cast<int>(nao);
                src6.coulomb_d = sym(synth(n, n, 2.1));
                src6.coulomb_p = sym(synth(n, n, 2.2));
                src6.exchange.push_back({sym(synth(n, n, 2.3)), sym(synth(n, n, 2.4)), -0.53});
                src6.exchange.push_back({sym(synth(n, n, 2.5)), sym(synth(n, n, 2.6)), -0.265});
                Eigen::VectorXd ref6 = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dJ.size()));
                for (std::size_t x = 0; x < dJ.size(); ++x)
                {
                    const Eigen::MatrixXd D = dJ[x] * X.transpose() + X * dJ[x].transpose() - X * dV[x] * X.transpose();
                    double sum = 0.0;
                    for (Eigen::Index m = 0; m < n; ++m) for (Eigen::Index u = 0; u < n; ++u)
                        for (Eigen::Index k = 0; k < n; ++k) for (Eigen::Index w = 0; w < n; ++w)
                            sum += src6.separable(static_cast<int>(m), static_cast<int>(u), static_cast<int>(k),
                                                  static_cast<int>(w)) * D(pk(m, u), pk(k, w));
                    ref6(static_cast<Eigen::Index>(x)) = sum;
                }
                calc._scf._ri_jk = true;
                const auto d6 = take(DFT::build_dh_eq33_derivative_integrals(calc), "derivatives (RI-JK)");
                const auto got6 = take(d6.direct_two_electron(src6), "Eq. 33 callback (RI-JK)");
                calc._scf._ri_jk = false;
                const double e6 = (got6.separable - ref6).cwiseAbs().maxCoeff() / std::max(1.0, ref6.cwiseAbs().maxCoeff());
                std::cout << "Eq. 46 fitted separable vs dense fitted derivative: " << e6
                          << " (|ref| " << ref6.norm() << ")\n";
                if (!(e6 <= 1e-12) || ref6.norm() < 1e-6)
                    fail("Eq. 46 RI-JK separable term differs from the dense fitted derivative");
            }
        }
        catch (const std::exception &) {}
    }

    // Exactly one source must be set.
    if (DFT::build_dh_eq40_mo_eri_blocks({&fitted, source->pair_factors, nao},
                                         frames[0].o1, frames[0].v1, frames[0].o2, frames[0].v2))
        fail("a source with both the tensor and the factors must be refused");

    std::cout << (g_ok ? "DH RI integrals (Eq. 40, 46, 47): PASS\n" : "DH RI integrals (Eq. 40, 46, 47): FAIL\n");
    return g_ok ? 0 : 1;
}
