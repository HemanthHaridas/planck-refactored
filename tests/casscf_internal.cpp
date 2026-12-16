#include "post_hf/casscf_internal.h"
#include "post_hf/ci/ci.h"
#include "post_hf/casscf/casscf_utils.h"
#include "post_hf/casscf/orbital.h"
#include "scf/orbital_rotation.h"
#include "post_hf/ci/rdm.h"
#include "post_hf/casscf/response.h"
#include "post_hf/ci/strings.h"
#include "post_hf/integrals.h"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{

    using namespace HartreeFock::Correlation::CASSCFInternal;
    using namespace HartreeFock::Correlation::CASSCF;

    bool expect(bool condition, const std::string &message)
    {
        if (condition)
            return true;
        std::cerr << message << '\n';
        return false;
    }

    std::vector<int> occupied_orbitals(CIString det, int n_orb)
    {
        std::vector<int> occ;
        for (int i = 0; i < n_orb; ++i)
            if (det & single_bit_mask(i))
                occ.push_back(i);
        return occ;
    }

    CIString pack_spin_det(CIString alpha, CIString beta, int n_act)
    {
        return alpha | ((n_act >= kCIStringBits) ? 0 : (beta << n_act));
    }

    Eigen::VectorXd ci_sigma_excitation_class(
        const CIDeterminantSpace &space,
        const std::vector<CIString> &a_strs,
        const std::vector<CIString> &b_strs,
        const Eigen::MatrixXd &h_eff,
        const std::vector<double> &ga,
        int n_act,
        const Eigen::VectorXd &c)
    {
        const int dim = static_cast<int>(space.dets.size());
        const std::vector<CIString> sd = build_spin_dets(a_strs, b_strs, space.dets, n_act);
        const auto lut = build_det_lookup(sd);
        Eigen::VectorXd sigma = Eigen::VectorXd::Zero(dim);

        for (int j = 0; j < dim; ++j)
        {
            const double cJ = c(j);
            if (std::abs(cJ) < 1e-15)
                continue;

            const auto [ia, ib] = space.dets[j];
            const CIString ket_a = a_strs[ia];
            const CIString ket_b = b_strs[ib];
            std::unordered_set<CIString> seen;

            auto accumulate = [&](CIString bra_a, CIString bra_b)
            {
                const CIString packed = pack_spin_det(bra_a, bra_b, n_act);
                if (!seen.insert(packed).second)
                    return;
                auto it = lut.find(packed);
                if (it == lut.end())
                    return;
                sigma(it->second) +=
                    slater_condon_element(bra_a, bra_b, ket_a, ket_b, h_eff, ga, n_act) * cJ;
            };

            accumulate(ket_a, ket_b);

            const auto occ_alpha = occupied_orbitals(ket_a, n_act);
            const auto occ_beta = occupied_orbitals(ket_b, n_act);

            for (int p : occ_alpha)
                for (int q = 0; q < n_act; ++q)
                {
                    if (ket_a & single_bit_mask(q))
                        continue;
                    auto ann = apply_annihilation(ket_a, p);
                    if (!ann.valid)
                        continue;
                    auto cre = apply_creation(ann.det, q);
                    if (!cre.valid)
                        continue;
                    accumulate(cre.det, ket_b);
                }

            for (int p : occ_beta)
                for (int q = 0; q < n_act; ++q)
                {
                    if (ket_b & single_bit_mask(q))
                        continue;
                    auto ann = apply_annihilation(ket_b, p);
                    if (!ann.valid)
                        continue;
                    auto cre = apply_creation(ann.det, q);
                    if (!cre.valid)
                        continue;
                    accumulate(ket_a, cre.det);
                }

            for (std::size_t i = 0; i + 1 < occ_alpha.size(); ++i)
                for (std::size_t k = i + 1; k < occ_alpha.size(); ++k)
                    for (int q = 0; q < n_act; ++q)
                    {
                        if (ket_a & single_bit_mask(q))
                            continue;
                        for (int s = q + 1; s < n_act; ++s)
                        {
                            if (ket_a & single_bit_mask(s))
                                continue;
                            auto d = ket_a;
                            auto ann1 = apply_annihilation(d, occ_alpha[i]);
                            if (!ann1.valid)
                                continue;
                            auto ann2 = apply_annihilation(ann1.det, occ_alpha[k]);
                            if (!ann2.valid)
                                continue;
                            auto cre1 = apply_creation(ann2.det, q);
                            if (!cre1.valid)
                                continue;
                            auto cre2 = apply_creation(cre1.det, s);
                            if (!cre2.valid)
                                continue;
                            accumulate(cre2.det, ket_b);
                        }
                    }

            for (std::size_t i = 0; i + 1 < occ_beta.size(); ++i)
                for (std::size_t k = i + 1; k < occ_beta.size(); ++k)
                    for (int q = 0; q < n_act; ++q)
                    {
                        if (ket_b & single_bit_mask(q))
                            continue;
                        for (int s = q + 1; s < n_act; ++s)
                        {
                            if (ket_b & single_bit_mask(s))
                                continue;
                            auto d = ket_b;
                            auto ann1 = apply_annihilation(d, occ_beta[i]);
                            if (!ann1.valid)
                                continue;
                            auto ann2 = apply_annihilation(ann1.det, occ_beta[k]);
                            if (!ann2.valid)
                                continue;
                            auto cre1 = apply_creation(ann2.det, q);
                            if (!cre1.valid)
                                continue;
                            auto cre2 = apply_creation(cre1.det, s);
                            if (!cre2.valid)
                                continue;
                            accumulate(ket_a, cre2.det);
                        }
                    }

            for (int pa : occ_alpha)
                for (int pb : occ_beta)
                    for (int qa = 0; qa < n_act; ++qa)
                    {
                        if (ket_a & single_bit_mask(qa))
                            continue;
                        for (int qb = 0; qb < n_act; ++qb)
                        {
                            if (ket_b & single_bit_mask(qb))
                                continue;
                            auto d_a = ket_a;
                            auto d_b = ket_b;
                            auto ann_a = apply_annihilation(d_a, pa);
                            if (!ann_a.valid)
                                continue;
                            auto ann_b = apply_annihilation(d_b, pb);
                            if (!ann_b.valid)
                                continue;
                            auto cre_a = apply_creation(ann_a.det, qa);
                            if (!cre_a.valid)
                                continue;
                            auto cre_b = apply_creation(ann_b.det, qb);
                            if (!cre_b.valid)
                                continue;
                            accumulate(cre_a.det, cre_b.det);
                        }
                    }
        }

        return sigma;
    }

    std::size_t idx4(int p, int q, int r, int s, int n)
    {
        return static_cast<std::size_t>(((p * n + q) * n + r) * n + s);
    }

    Eigen::MatrixXd rotate_one_body_tensor(
        const Eigen::MatrixXd &h,
        const Eigen::MatrixXd &U)
    {
        return U.transpose() * h * U;
    }

    std::vector<double> rotate_two_body_tensor(
        const std::vector<double> &ga,
        const Eigen::MatrixXd &U)
    {
        const int n_act = static_cast<int>(U.rows());
        std::vector<double> out(ga.size(), 0.0);
        auto idx4_local = [n_act](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * n_act + q) * n_act + r) * n_act + s);
        };

        for (int p = 0; p < n_act; ++p)
            for (int q = 0; q < n_act; ++q)
                for (int r = 0; r < n_act; ++r)
                    for (int s = 0; s < n_act; ++s)
                    {
                        double value = 0.0;
                        for (int a = 0; a < n_act; ++a)
                            for (int b = 0; b < n_act; ++b)
                                for (int c = 0; c < n_act; ++c)
                                    for (int d = 0; d < n_act; ++d)
                                        value +=
                                            U(a, p) * U(b, q) * U(c, r) * U(d, s) *
                                            ga[idx4_local(a, b, c, d)];
                        out[idx4_local(p, q, r, s)] = value;
                    }

        return out;
    }

    std::vector<double> rotate_full_two_body_tensor(
        const std::vector<double> &eri,
        const Eigen::MatrixXd &U)
    {
        const int nbasis = static_cast<int>(U.rows());
        std::vector<double> out(eri.size(), 0.0);
        auto idx4_full = [nbasis](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };

        for (int p = 0; p < nbasis; ++p)
            for (int q = 0; q < nbasis; ++q)
                for (int r = 0; r < nbasis; ++r)
                    for (int s = 0; s < nbasis; ++s)
                    {
                        double value = 0.0;
                        for (int a = 0; a < nbasis; ++a)
                            for (int b = 0; b < nbasis; ++b)
                                for (int c = 0; c < nbasis; ++c)
                                    for (int d = 0; d < nbasis; ++d)
                                        value +=
                                            U(a, p) * U(b, q) * U(c, r) * U(d, s) *
                                            eri[idx4_full(a, b, c, d)];
                        out[idx4_full(p, q, r, s)] = value;
                    }

        return out;
    }

    std::vector<double> extract_active_two_body_block(
        const std::vector<double> &eri,
        int nbasis,
        int n_core,
        int n_act)
    {
        std::vector<double> ga(static_cast<std::size_t>(n_act) * n_act * n_act * n_act, 0.0);
        auto idx4_full = [nbasis](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };

        for (int p = 0; p < n_act; ++p)
            for (int q = 0; q < n_act; ++q)
                for (int r = 0; r < n_act; ++r)
                    for (int s = 0; s < n_act; ++s)
                        ga[idx4(p, q, r, s, n_act)] =
                            eri[idx4_full(n_core + p, n_core + q, n_core + r, n_core + s)];
        return ga;
    }

    ActiveIntegralCache build_active_integral_cache_from_full_tensor(
        const std::vector<double> &eri,
        int nbasis,
        int n_core,
        int n_act)
    {
        ActiveIntegralCache cache;
        cache.nbasis = nbasis;
        cache.nact = n_act;
        cache.valid = true;
        cache.puvw.resize(static_cast<std::size_t>(nbasis) * n_act * n_act * n_act, 0.0);
        auto idx4_full = [nbasis](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };

        for (int p = 0; p < nbasis; ++p)
            for (int u = 0; u < n_act; ++u)
                for (int v = 0; v < n_act; ++v)
                    for (int w = 0; w < n_act; ++w)
                        cache.puvw[((p * n_act + u) * n_act + v) * n_act + w] =
                            eri[idx4_full(p, n_core + u, n_core + v, n_core + w)];
        return cache;
    }

} // namespace

int main()
{
    bool ok = true;

    {
        // Orbital-CI coupling against exact finite differences, with real AO
        // data in the context (the production path).
        //   A: the CI RHS dH c0 must equal the central FD of H(C e^{eps R}) c0,
        //      rebuilding h_eff (= F_I active block) and the active ERIs.
        //   B: the orbital correction H_oc c1 must equal the central FD of the
        //      fixed-orbital gradient along c0 +- eps c1 (exact: gamma and Gamma
        //      are quadratic in c, so the central difference has no eps^2 term).
        constexpr int nb = 6, nc = 1, na = 2, nv = nb - nc - na;
        auto idx = [](int p, int q, int r, int s)
        { return static_cast<std::size_t>(((p * nb + q) * nb + r) * nb + s); };
        auto f = [](int p, int q, int r, int s)
        { return std::cos(0.5 * p + 1.1 * q + 0.3 * r * s + 0.17 * (q + 1) * (r + 2)) / (2.0 + p + q + r + s); };
        std::vector<double> eri(static_cast<std::size_t>(nb) * nb * nb * nb);
        for (int p = 0; p < nb; ++p)
            for (int q = 0; q < nb; ++q)
                for (int r = 0; r < nb; ++r)
                    for (int s = 0; s < nb; ++s)
                        eri[idx(p, q, r, s)] =
                            f(p, q, r, s) + f(q, p, r, s) + f(p, q, s, r) + f(q, p, s, r) +
                            f(r, s, p, q) + f(s, r, p, q) + f(r, s, q, p) + f(s, r, q, p);
        Eigen::MatrixXd M(nb, nb), H(nb, nb);
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
            {
                M(i, j) = std::sin(0.41 * i + 0.83 * j + 0.07 * i * j) + (i == j);
                H(i, j) = 0.2 * std::cos(0.5 * (i + j)) - 0.4 * (i == j) * (i + 1);
            }
        const Eigen::MatrixXd C = Eigen::HouseholderQR<Eigen::MatrixXd>(M).householderQ();
        const Eigen::MatrixXd S = Eigen::MatrixXd::Identity(nb, nb);

        std::vector<CIString> a_strs, b_strs;
        build_spin_strings_unfiltered(na, 1, 1, a_strs, b_strs);
        RASParams ras;
        auto hamiltonian = [&](const Eigen::MatrixXd &Cx, std::vector<std::pair<int, int>> &dets_out)
        {
            const Eigen::MatrixXd F_I = build_inactive_fock_mo(Cx, H, eri, nc, nb, nullptr);
            const Eigen::MatrixXd h_eff = F_I.block(nc, nc, na, na);
            const std::vector<double> ga = HartreeFock::Correlation::transform_eri_internal(eri, nb, Cx.middleCols(nc, na));
            const CIDeterminantSpace sp = build_ci_space(a_strs, b_strs, ras, h_eff, ga, na, {}, nullptr, 0, 64);
            dets_out = sp.dets;
            return build_ci_hamiltonian_dense(a_strs, b_strs, sp.dets, h_eff, ga, na);
        };

        const Eigen::MatrixXd F_I = build_inactive_fock_mo(C, H, eri, nc, nb, nullptr);
        const Eigen::MatrixXd h_eff = F_I.block(nc, nc, na, na);
        const std::vector<double> ga = HartreeFock::Correlation::transform_eri_internal(eri, nb, C.middleCols(nc, na));
        const CIDeterminantSpace space = build_ci_space(a_strs, b_strs, ras, h_eff, ga, na, {}, nullptr, 0, 64);
        std::vector<std::pair<int, int>> dets0;
        const Eigen::MatrixXd H0 = hamiltonian(C, dets0);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(H0);
        const Eigen::VectorXd c0 = eig.eigenvectors().col(0);
        const double E0 = eig.eigenvalues()(0);
        const ActiveIntegralCache cache = build_active_integral_cache(eri, C, nc, na, nb, nullptr);
        const auto apply = [&H0](const Eigen::VectorXd &c, Eigen::VectorXd &s) { s = H0 * c; };

        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nb, nb);
        auto cls = [](int k) { return k < nc ? 0 : (k < nc + na ? 1 : 2); };
        for (int p = 0; p < nb; ++p)
            for (int q = p + 1; q < nb; ++q)
                if (cls(p) != cls(q))
                {
                    R(p, q) = std::cos(0.9 * p - 0.4 * q + 0.3);
                    R(q, p) = -R(p, q);
                }

        const Eigen::MatrixXd gamma0 = compute_1rdm(as_single_column_matrix(c0), single_weight(1.0), a_strs, b_strs, space.dets, na);
        const std::vector<double> Gamma0 = compute_2rdm(as_single_column_matrix(c0), single_weight(1.0), a_strs, b_strs, space.dets, na);
        const OrbitalHessianContext ctx{.C = &C, .S = &S, .H_core = &H, .eri = &eri,
                                        .gamma = &gamma0, .Gamma_vec = &Gamma0};

        // A
        const Eigen::VectorXd rhs = build_ci_response_rhs(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative, R, F_I, h_eff, ga, cache,
            space, a_strs, b_strs, c0, nc, na, &ctx);
        // Richardson on the central FD (error O(h^4)), as in the analytic
        // Hessian gate: plain central FD only resolves ~1e-7 here.
        std::vector<std::pair<int, int>> dp, dm;
        auto central = [&](double h)
        {
            const Eigen::MatrixXd Hp = hamiltonian(HartreeFock::SCF::apply_orbital_rotation(C, h * R, S), dp);
            const Eigen::MatrixXd Hm = hamiltonian(HartreeFock::SCF::apply_orbital_rotation(C, -h * R, S), dm);
            return Eigen::VectorXd((Hp - Hm) * c0 / (2.0 * h));
        };
        const Eigen::VectorXd rhs_fd = (4.0 * central(1e-3) - central(2e-3)) / 3.0;
        const double errA = (rhs - rhs_fd).cwiseAbs().maxCoeff() / rhs_fd.cwiseAbs().maxCoeff();
        std::cerr << "CI RHS vs FD: rel err = " << errA << '\n';
        ok &= expect(dp == space.dets && dm == space.dets && errA < 1e-9,
                     "exact CI RHS (with the core-density term) should match the FD of H(C) c0");

        // B
        const CoupledResponseBlocks blocks = build_coupled_response_blocks(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative, R, F_I, h_eff, ga, space,
            a_strs, b_strs, space.dets, cache, apply, c0, E0, H0.diagonal(),
            nb, nc, na, nv, 1e-10, 200, 1e-4, &ctx);
        const Eigen::VectorXd &c1 = blocks.ci_response.c1;
        auto gradient_at = [&](const Eigen::VectorXd &c)
        {
            const Eigen::MatrixXd cm = as_single_column_matrix(c);
            const Eigen::MatrixXd g1 = compute_1rdm(cm, single_weight(1.0), a_strs, b_strs, space.dets, na);
            const std::vector<double> G2 = compute_2rdm(cm, single_weight(1.0), a_strs, b_strs, space.dets, na);
            return compute_orbital_gradient(F_I, build_active_fock_mo(C, g1, eri, nc, na, nb, nullptr),
                                            compute_Q_matrix(cache, G2), g1, nc, na, nv, {}, false);
        };
        constexpr double eps = 1e-4;
        const Eigen::MatrixXd corr_fd = (gradient_at(c0 + eps * c1) - gradient_at(c0 - eps * c1)) / (2.0 * eps);
        const double errB = (blocks.orbital_correction - corr_fd).cwiseAbs().maxCoeff() / corr_fd.cwiseAbs().maxCoeff();
        std::cerr << "H_oc c1 vs FD: rel err = " << errB << " (|c1| = " << c1.norm() << ")\n";
        ok &= expect(c1.norm() > 1e-3 && errB < 1e-9,
                     "CI->orbital coupling (with the 1-RDM response) should match the FD of the gradient in c");
    }

    {
        // Analytic fixed-CI orbital Hessian action against the central-FD
        // oracle (same context minus `analytic`). Real 8-fold-symmetric ERIs,
        // orthonormal dense C, arbitrary 1-/2-RDMs with no symmetry assumed.
        constexpr int nb = 7, nc = 2, na = 3, nv = nb - nc - na;
        auto idx = [](int p, int q, int r, int s)
        { return static_cast<std::size_t>(((p * nb + q) * nb + r) * nb + s); };
        auto f = [](int p, int q, int r, int s)
        { return std::sin(0.7 * p + 1.3 * q + 0.4 * r * s + 0.11 * (p + 1) * (s + 2)) / (1.0 + p + q + r + s); };
        std::vector<double> eri(static_cast<std::size_t>(nb) * nb * nb * nb);
        for (int p = 0; p < nb; ++p)
            for (int q = 0; q < nb; ++q)
                for (int r = 0; r < nb; ++r)
                    for (int s = 0; s < nb; ++s)
                        eri[idx(p, q, r, s)] =
                            f(p, q, r, s) + f(q, p, r, s) + f(p, q, s, r) + f(q, p, s, r) +
                            f(r, s, p, q) + f(s, r, p, q) + f(r, s, q, p) + f(s, r, q, p);

        Eigen::MatrixXd M(nb, nb), H(nb, nb);
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
            {
                M(i, j) = std::cos(0.37 * i - 0.91 * j + 0.05 * i * j);
                H(i, j) = std::cos(0.3 * (i + j)) - 0.2 * (i == j) * i;
            }
        const Eigen::MatrixXd C = Eigen::HouseholderQR<Eigen::MatrixXd>(M).householderQ();
        const Eigen::MatrixXd S = Eigen::MatrixXd::Identity(nb, nb);

        Eigen::MatrixXd gamma(na, na);
        for (int i = 0; i < na; ++i)
            for (int j = 0; j < na; ++j)
                gamma(i, j) = 0.3 * std::cos(i + 2.0 * j) + 0.3 * std::cos(j + 2.0 * i) + (i == j);
        std::vector<double> Gamma(static_cast<std::size_t>(na) * na * na * na);
        for (std::size_t k = 0; k < Gamma.size(); ++k)
            Gamma[k] = std::sin(1.7 * static_cast<double>(k) + 0.3);

        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nb, nb);
        auto cls = [](int k) { return k < nc ? 0 : (k < nc + na ? 1 : 2); };
        for (int p = 0; p < nb; ++p)
            for (int q = p + 1; q < nb; ++q)
                if (cls(p) != cls(q))
                {
                    R(p, q) = std::sin(1.1 * p + 0.6 * q + 0.2);
                    R(q, p) = -R(p, q);
                }

        const std::vector<int> no_irreps;
        const Eigen::MatrixXd F_I = build_inactive_fock_mo(C, H, eri, nc, nb, nullptr);
        const Eigen::MatrixXd F_A = build_active_fock_mo(C, gamma, eri, nc, na, nb, nullptr);
        const AnalyticOrbitalHessian analytic = build_analytic_orbital_hessian(eri, C, Gamma, nc, na);

        OrbitalHessianContext ctx{.C = &C, .S = &S, .H_core = &H, .eri = &eri,
                                  .gamma = &gamma, .Gamma_vec = &Gamma, .fd_step = 2e-3};
        // Richardson on the central FD: error O(h^4), so a real mismatch is
        // not hidden under truncation error.
        const Eigen::MatrixXd fd_h = delta_g_sa_action(R, &ctx, F_I, F_A, nc, na, nv, no_irreps, false);
        ctx.fd_step = 1e-3;
        const Eigen::MatrixXd fd_h2 = delta_g_sa_action(R, &ctx, F_I, F_A, nc, na, nv, no_irreps, false);
        const Eigen::MatrixXd fd = (4.0 * fd_h2 - fd_h) / 3.0;
        ctx.analytic = &analytic;
        const Eigen::MatrixXd an = delta_g_sa_action(R, &ctx, F_I, F_A, nc, na, nv, no_irreps, false);

        const double scale = fd.cwiseAbs().maxCoeff();
        const double err = (an - fd).cwiseAbs().maxCoeff();
        std::cerr << "analytic orbital Hessian: max|an-fd| = " << err << " (scale " << scale << ")\n";
        ok &= expect(scale > 1e-3 && err < 1e-9 * scale,
                     "analytic orbital Hessian action should match the central-FD oracle");

        // G[X Y^T + Y X^T] from the half-transformed H against the dense
        // build, for an arbitrary Y over the core and active columns.
        Eigen::MatrixXd Y(nb, nc + na);
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nc + na; ++j)
                Y(i, j) = std::sin(0.9 * i - 0.4 * j + 0.3 * i * j + 0.1);
        const Eigen::MatrixXd X = C.leftCols(nc + na);
        const Eigen::MatrixXd dense = fock_response_mo(X * Y.transpose() + Y * X.transpose(), ctx);
        const Eigen::MatrixXd low = occupied_fock_response_mo(Y, ctx);
        const double gscale = dense.cwiseAbs().maxCoeff();
        const double gerr = (low - dense).cwiseAbs().maxCoeff();
        std::cerr << "occupied Fock response: max|low-dense| = " << gerr << " (scale " << gscale << ")\n";
        ok &= expect(gscale > 1e-3 && gerr < 1e-12 * gscale,
                     "half-transformed G[X Y^T + Y X^T] should match the dense Fock build");
    }

    {
        ok &= expect(single_bit_mask(-1) == 0,
                     "single_bit_mask should guard negative bit indices");
        ok &= expect(single_bit_mask(kCIStringBits) == 0,
                     "single_bit_mask should guard out-of-range bit indices");
        ok &= expect(low_bit_mask(kCIStringBits) == std::numeric_limits<CIString>::max(),
                     "low_bit_mask should saturate instead of performing an undefined full-width shift");
    }

    {
        RASParams ras{1, 1, 1, 1, 2, true};
        const CIString alpha = single_bit_mask(1) | single_bit_mask(2);
        const CIString beta = single_bit_mask(1) | single_bit_mask(2);

        ok &= expect(ras1_holes(alpha, beta, ras) == 2,
                     "combined RAS1 holes should count alpha and beta together");
        ok &= expect(!admissible_ras_pair(alpha, beta, ras),
                     "pair-level RAS filtering should reject determinants with too many total RAS1 holes");
    }

    {
        RASParams ras{1, 1, 1, 2, 1, true};
        const CIString alpha = single_bit_mask(0) | single_bit_mask(2);
        const CIString beta = single_bit_mask(1) | single_bit_mask(2);

        ok &= expect(ras3_electrons(alpha, beta, ras) == 2,
                     "combined RAS3 electrons should count alpha and beta together");
        ok &= expect(!admissible_ras_pair(alpha, beta, ras),
                     "pair-level RAS filtering should reject determinants with too many total RAS3 electrons");
    }

    {
        SymmetryContext sym;
        sym.names = {"B1", "A1", "B2", "A2"};
        sym.product = {
            {1, 0, 3, 2},
            {0, 1, 2, 3},
            {3, 2, 1, 0},
            {2, 3, 0, 1},
        };
        sym.abelian_1d_only = true;
        sym.totally_symmetric_irrep = 1;
        const std::vector<int> irr_act = {0, 2};

        ok &= expect(determinant_symmetry(single_bit_mask(0), single_bit_mask(1), irr_act, sym) == 3,
                     "determinant symmetry should use the explicit product table");
        ok &= expect(determinant_symmetry(single_bit_mask(0), single_bit_mask(0), irr_act, sym) == 1,
                     "occupying the same irrep in alpha and beta should multiply back to the totally symmetric irrep");
    }

    {
        Eigen::VectorXd mo_energies(8);
        mo_energies << -21.0, -1.5, -1.2, -0.8, 0.2, 0.3, 0.7, 1.0;
        const std::vector<std::string> mo_symmetry = {"A1", "A1", "B1", "A1", "B2", "B1", "A1", "A2"};
        std::vector<HartreeFock::IrrepCount> active_counts = {{"A1", 1}, {"B1", 1}, {"B2", 1}};

        const auto selection = select_active_orbitals(
            mo_energies, mo_symmetry, 2, 3, {}, active_counts, {});

        ok &= expect(static_cast<bool>(selection),
                     "irrep-based active-space picker should accept valid active irrep counts");
        if (selection)
        {
            ok &= expect(selection->permutation == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}),
                         "irrep-based active-space picker should preserve an already contiguous active window");
            ok &= expect(selection->active_orbitals == std::vector<int>({2, 3, 4}),
                         "irrep-based active-space picker should choose the requested per-irrep active block after the inferred closed shells");
            ok &= expect(selection->used_symmetry,
                         "irrep-based active-space picker should report symmetry use when irrep quotas are supplied");
        }
    }

    {
        Eigen::VectorXd mo_energies(5);
        mo_energies << -20.0, 0.5, -0.8, 0.2, 0.3;
        const std::vector<std::string> mo_symmetry = {"A1", "A1", "B1", "A1", "B2"};

        const auto selection = select_active_orbitals(
            mo_energies, mo_symmetry, 1, 2, {}, {}, {});

        ok &= expect(static_cast<bool>(selection),
                     "automatic symmetry-aware picker should infer the active-space irrep pattern from the current RHF ordering");
        if (selection)
        {
            ok &= expect(selection->permutation == std::vector<int>({0, 2, 3, 1, 4}),
                         "automatic symmetry-aware picker should reorder a scrambled RHF MO list into contiguous symmetry-consistent core and active blocks");
            ok &= expect(selection->active_orbitals == std::vector<int>({2, 3}),
                         "automatic symmetry-aware picker should choose the energy-ordered representatives of the inferred active-space irreps");
            ok &= expect(selection->used_symmetry,
                         "automatic symmetry-aware picker should mark inferred irrep-based selections as symmetry-driven");
        }
    }

    {
        Eigen::VectorXd mo_energies(7);
        mo_energies << -20.0, -2.0, -1.5, -1.2, -0.4, 0.1, 0.8;
        const std::vector<std::string> mo_symmetry = {"A1", "A1", "B1", "A1", "B2", "B1", "A2"};
        std::vector<HartreeFock::IrrepCount> core_counts = {{"A1", 1}};
        std::vector<HartreeFock::IrrepCount> active_counts = {{"A1", 1}, {"B2", 1}};

        const auto selection = select_active_orbitals(
            mo_energies, mo_symmetry, 2, 2, core_counts, active_counts, {});

        ok &= expect(static_cast<bool>(selection),
                     "irrep-based active-space picker should accept explicit core irrep counts");
        if (selection)
        {
            ok &= expect(selection->permutation == std::vector<int>({0, 2, 1, 4, 3, 5, 6}),
                         "irrep-based active-space picker should permute the full MO basis into contiguous core-active-virtual order");
            ok &= expect(selection->active_orbitals == std::vector<int>({1, 4}),
                         "irrep-based active-space picker should report the original MO indices chosen for the active block");
        }
    }

    {
        Eigen::VectorXd mo_energies(4);
        mo_energies << -2.0, -1.0, 0.2, 0.5;
        const std::vector<std::string> mo_symmetry = {"A1", "A1", "B1", "B1"};
        std::vector<HartreeFock::IrrepCount> core_counts = {{"A1", 3}};

        const auto selection = select_active_orbitals(
            mo_energies, mo_symmetry, 2, 1, core_counts, {}, {});

        ok &= expect(!selection && selection.error().find("core_irrep_counts exceed n_core") != std::string::npos,
                     "irrep-based active-space picker should reject core irrep quotas that exceed n_core");
    }

    {
        const std::vector<double> puvw = {2.0};
        const std::vector<double> gamma = {3.0};
        const Eigen::MatrixXd q = contract_q_matrix(puvw, gamma, 1, 1);

        ok &= expect(q.rows() == 1 && q.cols() == 1 && std::abs(q(0, 0) - 6.0) < 1e-12,
                     "cached Q contraction should reproduce the expected scalar contraction");
    }

    {
        constexpr int nbasis = 3;
        constexpr int n_act = 2;
        ActiveIntegralCache cache;
        cache.nbasis = nbasis;
        cache.nact = n_act;
        cache.valid = true;
        cache.puvw.resize(static_cast<std::size_t>(nbasis) * n_act * n_act * n_act, 0.0);

        for (int p = 0; p < nbasis; ++p)
            for (int u = 0; u < n_act; ++u)
                for (int v = 0; v < n_act; ++v)
                    for (int w = 0; w < n_act; ++w)
                        cache.puvw[((p * n_act + u) * n_act + v) * n_act + w] =
                            0.2 * static_cast<double>(p + 1) -
                            0.1 * static_cast<double>(u + 1) +
                            0.05 * static_cast<double>(v + 1) -
                            0.03 * static_cast<double>(w + 1);

        std::vector<double> Gamma(static_cast<std::size_t>(n_act) * n_act * n_act * n_act, 0.0);
        for (int t = 0; t < n_act; ++t)
            for (int u = 0; u < n_act; ++u)
                for (int v = 0; v < n_act; ++v)
                    for (int w = 0; w < n_act; ++w)
                        Gamma[((t * n_act + u) * n_act + v) * n_act + w] =
                            -0.4 * static_cast<double>(t + 1) +
                            0.07 * static_cast<double>(u + 1) -
                            0.02 * static_cast<double>(v + 1) +
                            0.09 * static_cast<double>(w + 1);

        Eigen::MatrixXd q_expected = Eigen::MatrixXd::Zero(nbasis, n_act);
        for (int p = 0; p < nbasis; ++p)
            for (int t = 0; t < n_act; ++t)
                for (int u = 0; u < n_act; ++u)
                    for (int v = 0; v < n_act; ++v)
                        for (int w = 0; w < n_act; ++w)
                            q_expected(p, t) +=
                                Gamma[((t * n_act + u) * n_act + v) * n_act + w] *
                                cache.puvw[((p * n_act + u) * n_act + v) * n_act + w];

        const Eigen::MatrixXd q_actual = compute_Q_matrix(cache, Gamma);
        ok &= expect((q_actual - q_expected).cwiseAbs().maxCoeff() < 1e-12,
                     "cached Q contraction should preserve the documented row-major (p,u,v,w) slab layout");
    }

    {
        // A valid AO ERI tensor has 8-fold symmetry, which the dedicated
        // transform relies on ((pu|vw) = (vw|up)). Non-square and dense so a
        // leg-order or stride bug is observable.
        constexpr int nbasis = 6;
        constexpr int n_core = 1;
        constexpr int n_act = 3;
        std::vector<double> eri_ao(static_cast<std::size_t>(nbasis) * nbasis * nbasis * nbasis, 0.0);
        auto idx4_ao = [nbasis](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };
        auto f = [](int p, int q, int r, int s)
        {
            return std::sin(0.7 * p + 1.3 * q + 0.4 * r * s + 0.11 * (p + 1) * (s + 2));
        };
        for (int p = 0; p < nbasis; ++p)
            for (int q = 0; q < nbasis; ++q)
                for (int r = 0; r < nbasis; ++r)
                    for (int s = 0; s < nbasis; ++s)
                        eri_ao[idx4_ao(p, q, r, s)] =
                            f(p, q, r, s) + f(q, p, r, s) + f(p, q, s, r) + f(q, p, s, r) +
                            f(r, s, p, q) + f(s, r, p, q) + f(r, s, q, p) + f(s, r, q, p);

        Eigen::MatrixXd C(nbasis, nbasis);
        for (int i = 0; i < nbasis; ++i)
            for (int j = 0; j < nbasis; ++j)
                C(i, j) = std::cos(0.37 * i - 0.91 * j + 0.05 * i * j);

        const Eigen::MatrixXd C_act = C.middleCols(n_core, n_act);
        const std::vector<double> generic =
            HartreeFock::Correlation::transform_eri(eri_ao, nbasis, C, C_act, C_act, C_act);
        const std::vector<double> dedicated =
            HartreeFock::Correlation::transform_eri_active_cache(eri_ao, nbasis, C, C_act);

        double max_abs_diff = 0.0;
        for (std::size_t i = 0; i < generic.size(); ++i)
            max_abs_diff = std::max(max_abs_diff, std::abs(generic[i] - dedicated[i]));

        ok &= expect(generic.size() == dedicated.size(),
                     "dedicated active-cache transform should preserve the generic output size");
        ok &= expect(max_abs_diff < 1e-12,
                     "dedicated active-cache transform should match the generic AO->MO transform elementwise");
    }

    {
        Eigen::MatrixXd c_old = Eigen::MatrixXd::Zero(3, 2);
        c_old(0, 0) = 1.0;
        c_old(1, 1) = 1.0;

        Eigen::MatrixXd c_new = Eigen::MatrixXd::Zero(3, 2);
        c_new(1, 0) = 1.0;
        c_new(0, 1) = -1.0;

        const Eigen::MatrixXd overlaps = compute_root_overlap(c_old, c_new);
        const std::vector<int> match = match_roots_by_max_overlap(overlaps);

        ok &= expect(overlaps.rows() == 2 && overlaps.cols() == 2,
                     "root overlap matrix should have one row/column per tracked root");
        ok &= expect(match.size() == 2 && match[0] == 1 && match[1] == 0,
                     "root matching should preserve state identity across swapped eigenpairs");
        ok &= expect(std::abs(overlaps(0, 1)) > 0.999 && std::abs(overlaps(1, 0)) > 0.999,
                     "root overlaps should be computed from CI-vector inner products");
    }

    {
        Eigen::MatrixXd overlaps(3, 4);
        overlaps << 10.0, 9.0, 8.0, 0.0,
            9.0, 1.0, 0.0, 0.0,
            8.0, 0.0, 7.0, 0.0;

        const std::vector<int> match = match_roots_by_max_overlap(overlaps);
        const double total =
            overlaps(0, match[0]) +
            overlaps(1, match[1]) +
            overlaps(2, match[2]);

        ok &= expect(match.size() == 3 && match[0] == 1 && match[1] == 0 && match[2] == 2,
                     "root matching should find the globally optimal overlap assignment instead of a greedy local maximum");
        ok &= expect(std::abs(total - 25.0) < 1e-12,
                     "root matching should maximize the total overlap across all tracked roots");
    }

    {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 3);
        H(1, 1) = 2.0;
        H(1, 2) = 0.2;
        H(2, 1) = 0.2;
        H(2, 2) = 4.0;

        Eigen::VectorXd c0 = Eigen::VectorXd::Zero(3);
        c0(0) = 1.0;
        const double E0 = 0.0;
        const Eigen::VectorXd H_diag = H.diagonal();
        Eigen::VectorXd sigma(3);
        sigma << 0.7, 0.3, -0.2;

        const CIResponseResult response =
            solve_ci_response_iterative(H, c0, E0, H_diag, sigma, 1e-12, 16, 1e-6);

        const Eigen::Vector2d rhs = -project_orthogonal(sigma, c0).tail<2>();
        const Eigen::Matrix2d subblock = H.bottomRightCorner<2, 2>();
        Eigen::VectorXd exact = Eigen::VectorXd::Zero(3);
        exact.tail<2>() = subblock.colPivHouseholderQr().solve(rhs);

        ok &= expect(response.converged,
                     "iterative CI response should converge on a small projected linear problem");
        ok &= expect(response.iterations > 0,
                     "iterative CI response should report at least one iteration when solving a nonzero response");
        ok &= expect(response.residual_norm < 1e-10,
                     "iterative CI response should drive the projected residual norm small");
        ok &= expect(std::abs(c0.dot(response.c1)) < 1e-12,
                     "iterative CI response should preserve the orthogonality gauge");
        ok &= expect((response.c1 - exact).norm() < 1e-10,
                     "iterative CI response should match the dense projected solution on a small test problem");
    }

    {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 3);
        H(1, 1) = 2.0;
        H(2, 2) = 4.0;

        Eigen::VectorXd c0 = Eigen::VectorXd::Zero(3);
        c0(0) = 1.0;
        const double E0 = 0.0;
        const Eigen::VectorXd H_diag = H.diagonal();
        Eigen::VectorXd sigma(3);
        sigma << 0.0, -0.6, 0.8;

        const auto apply = [&](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_out)
        {
            sigma_out = H * c;
        };

        const CIResponseResult response =
            solve_ci_response_single_step(apply, c0, E0, H_diag, sigma, 1e-8, 1e-8);

        ok &= expect(response.converged,
                     "single-step CI response should report convergence when the diagonal preconditioner solves the response equation exactly");
        ok &= expect(response.residual_norm < 1e-12,
                     "single-step CI response should report a near-zero residual for an exactly diagonal response problem");
    }

    {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 3);
        H(1, 1) = 1.5;
        H(1, 2) = 0.25;
        H(2, 1) = 0.25;
        H(2, 2) = 3.0;

        Eigen::VectorXd c0 = Eigen::VectorXd::Zero(3);
        c0(0) = 1.0;
        const double E0 = 0.0;
        const Eigen::VectorXd H_diag = H.diagonal();
        Eigen::VectorXd sigma(3);
        sigma << 0.4, -0.2, 0.5;

        const CIResponseResult response =
            ci_response_diag_precond_single_step(H, c0, E0, H_diag, sigma, 1e-6);

        ok &= expect(std::isfinite(response.residual_norm),
                     "single-step CI response should report a finite residual norm for a well-posed problem");
        ok &= expect(response.iterations == 1,
                     "single-step CI response should report exactly one preconditioned step");
        ok &= expect(!response.converged,
                     "single-step CI response should not claim convergence just because the residual is finite");
        ok &= expect(std::abs(c0.dot(response.c1)) < 1e-12,
                     "single-step CI response should preserve the orthogonality gauge");
    }

    {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(4, 4);
        H(1, 1) = 1.0;
        H(1, 2) = 0.18;
        H(1, 3) = -0.04;
        H(2, 1) = 0.18;
        H(2, 2) = 2.1;
        H(2, 3) = 0.26;
        H(3, 1) = -0.04;
        H(3, 2) = 0.26;
        H(3, 3) = 3.4;

        Eigen::VectorXd c0 = Eigen::VectorXd::Zero(4);
        c0(0) = 1.0;
        const double E0 = 0.0;
        const Eigen::VectorXd H_diag = H.diagonal();
        Eigen::VectorXd sigma(4);
        sigma << 0.5, -0.3, 0.4, -0.2;

        const auto apply = [&H](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_vec)
        {
            sigma_vec = H * c;
        };

        const CIResponseResult one_iter = solve_ci_response_davidson(
            apply, c0, E0, H_diag, sigma, 1e-16, 1, 1e-6, 1);
        const CIResponseResult two_iter = solve_ci_response_davidson(
            apply, c0, E0, H_diag, sigma, 1e-16, 2, 1e-6, 1);

        const Eigen::VectorXd rhs = -project_orthogonal(sigma, c0);
        const double residual_one_iter =
            (project_orthogonal(rhs - (H * one_iter.c1 - E0 * one_iter.c1), c0)).norm();
        const double residual_two_iter =
            (project_orthogonal(rhs - (H * two_iter.c1 - E0 * two_iter.c1), c0)).norm();

        ok &= expect(!one_iter.converged && !two_iter.converged,
                     "truncated Davidson CI response runs should report converged=false");
        ok &= expect(two_iter.residual_norm <= one_iter.residual_norm + 1e-12,
                     "bounded-subspace CI response should report the best residual seen, not a worse later iterate");
        ok &= expect(std::abs(two_iter.residual_norm - residual_two_iter) < 1e-12,
                     "reported residual should match the returned CI response vector");
        ok &= expect(std::abs(one_iter.residual_norm - residual_one_iter) < 1e-12,
                     "single-iteration CI response should report the residual of its returned vector");
    }

    {
        ok &= expect(std::string(response_rhs_mode_name(ResponseRHSMode::CommutatorOnlyApproximate)) ==
                         "commutator-only approximate RHS",
                     "response RHS mode names should make the approximate shortcut explicit");
        ok &= expect(std::string(response_rhs_mode_name(ResponseRHSMode::ExactActiveSpaceOrbitalDerivative)) ==
                         "exact active-space orbital derivative RHS",
                     "response RHS mode names should expose the exact orbital-derivative path");
    }

    {
        auto default_rhs_mode = [](bool debug_commutator_rhs)
        {
            return debug_commutator_rhs
                       ? ResponseRHSMode::CommutatorOnlyApproximate
                       : ResponseRHSMode::ExactActiveSpaceOrbitalDerivative;
        };

        ok &= expect(default_rhs_mode(false) == ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
                     "CASSCF should default to the exact orbital-derivative response RHS");
        ok &= expect(default_rhs_mode(true) == ResponseRHSMode::CommutatorOnlyApproximate,
                     "the commutator-only response RHS should remain available only through the explicit debug switch");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        std::vector<double> ga(16, 0.0);
        auto idx4_tiny = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4_tiny(0, 0, 0, 0)] = 0.72;
        ga[idx4_tiny(1, 1, 1, 1)] = 0.41;
        ga[idx4_tiny(0, 0, 1, 1)] = ga[idx4_tiny(1, 1, 0, 0)] = 0.19;
        ga[idx4_tiny(0, 1, 1, 0)] = ga[idx4_tiny(1, 0, 0, 1)] = 0.07;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        ok &= expect(space.dets.size() == 4,
                     "tiny active-space test should build a 4-determinant CI space");
        const ActiveIntegralCache active_integrals =
            build_active_integral_cache_from_full_tensor(ga, 2, 0, 2);

        Eigen::VectorXd c0(4);
        c0 << 0.50, -0.30, 0.40, -0.20;

        Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(2, 2);
        kappa(0, 1) = 0.11;
        kappa(1, 0) = -0.11;

        const Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(2, 2);
        const Eigen::VectorXd rhs_approx = build_ci_response_rhs(
            ResponseRHSMode::CommutatorOnlyApproximate,
            kappa, F_I, h_eff, ga, active_integrals, space, a_strs, b_strs, c0, 0, 2);
        const Eigen::VectorXd rhs_exact = build_ci_response_rhs(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            kappa, F_I, h_eff, ga, active_integrals, space, a_strs, b_strs, c0, 0, 2);

        constexpr double eps = 1e-6;
        const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
        const Eigen::MatrixXd U_plus = I + eps * kappa;
        const Eigen::MatrixXd U_minus = I - eps * kappa;

        const Eigen::MatrixXd h_plus = rotate_one_body_tensor(h_eff, U_plus);
        const Eigen::MatrixXd h_minus = rotate_one_body_tensor(h_eff, U_minus);
        const std::vector<double> ga_plus = rotate_two_body_tensor(ga, U_plus);
        const std::vector<double> ga_minus = rotate_two_body_tensor(ga, U_minus);
        const Eigen::MatrixXd H_plus =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_plus, ga_plus, 2);
        const Eigen::MatrixXd H_minus =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_minus, ga_minus, 2);
        const Eigen::VectorXd rhs_fd = ((H_plus - H_minus) * c0) / (2.0 * eps);

        ok &= expect(rhs_approx.norm() < 1e-12,
                     "commutator-only RHS should stay zero when the inactive Fock block is zero");
        ok &= expect((rhs_exact - rhs_fd).norm() < 1e-10,
                     "exact orbital-derivative RHS should match a finite-difference orbital rotation");
        ok &= expect((rhs_exact - rhs_approx).norm() > 1e-6,
                     "exact orbital-derivative RHS should differ from the commutator-only shortcut when two-electron terms respond");
    }

    {
        constexpr int nbasis = 4;
        constexpr int n_core = 1;
        constexpr int n_act = 2;
        [[maybe_unused]] constexpr int n_virt = 1;

        auto idx4_full = [](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(nbasis, nbasis);
        F_I << -1.20, 0.17, -0.04, 0.02,
            0.17, -0.63, 0.11, -0.06,
            -0.04, 0.11, -0.27, 0.08,
            0.02, -0.06, 0.08, 0.31;
        F_I = 0.5 * (F_I + F_I.transpose());

        std::vector<double> eri(static_cast<std::size_t>(nbasis) * nbasis * nbasis * nbasis, 0.0);
        auto raw_eri = [](int p, int q, int r, int s)
        {
            return 0.13 + 0.07 * (p + 1) + 0.03 * (q + 1) + 0.05 * (r + 1) + 0.02 * (s + 1) +
                   0.01 * ((p == r) ? 1.0 : 0.0) + 0.015 * ((q == s) ? 1.0 : 0.0);
        };
        for (int p = 0; p < nbasis; ++p)
            for (int q = 0; q < nbasis; ++q)
                for (int r = 0; r < nbasis; ++r)
                    for (int s = 0; s < nbasis; ++s)
                    {
                        const double value =
                            (raw_eri(p, q, r, s) +
                             raw_eri(q, p, r, s) +
                             raw_eri(p, q, s, r) +
                             raw_eri(q, p, s, r) +
                             raw_eri(r, s, p, q) +
                             raw_eri(s, r, p, q) +
                             raw_eri(r, s, q, p) +
                             raw_eri(s, r, q, p)) /
                            8.0;
                        eri[idx4_full(p, q, r, s)] = value;
                    }

        const Eigen::MatrixXd h_eff = F_I.block(n_core, n_core, n_act, n_act);
        const std::vector<double> ga = extract_active_two_body_block(eri, nbasis, n_core, n_act);
        const ActiveIntegralCache active_integrals =
            build_active_integral_cache_from_full_tensor(eri, nbasis, n_core, n_act);

        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(n_act, 1, 1, a_strs, b_strs);
        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, n_act, {}, nullptr, 0, 8);
        const CISolveResult ci_result =
            solve_ci(space, a_strs, b_strs, h_eff, ga, n_act, 1);
        ok &= expect(ci_result.vectors.cols() == 1,
                     "synthetic inter-subspace response test should produce one CI root");
        const Eigen::VectorXd c0 = ci_result.vectors.col(0);

        Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(nbasis, nbasis);
        kappa(0, 1) = 0.14;
        kappa(1, 0) = -0.14;
        kappa(2, 3) = -0.09;
        kappa(3, 2) = 0.09;

        const Eigen::VectorXd rhs_exact = build_ci_response_rhs(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            kappa, F_I, h_eff, ga, active_integrals, space, a_strs, b_strs, c0, n_core, n_act);

        constexpr double eps = 1e-6;
        const Eigen::MatrixXd U_plus = Eigen::MatrixXd::Identity(nbasis, nbasis) + eps * kappa;
        const Eigen::MatrixXd U_minus = Eigen::MatrixXd::Identity(nbasis, nbasis) - eps * kappa;
        const Eigen::MatrixXd h_plus =
            rotate_one_body_tensor(F_I, U_plus).block(n_core, n_core, n_act, n_act);
        const Eigen::MatrixXd h_minus =
            rotate_one_body_tensor(F_I, U_minus).block(n_core, n_core, n_act, n_act);
        const std::vector<double> eri_plus = rotate_full_two_body_tensor(eri, U_plus);
        const std::vector<double> eri_minus = rotate_full_two_body_tensor(eri, U_minus);
        const std::vector<double> ga_plus =
            extract_active_two_body_block(eri_plus, nbasis, n_core, n_act);
        const std::vector<double> ga_minus =
            extract_active_two_body_block(eri_minus, nbasis, n_core, n_act);

        const Eigen::MatrixXd H_plus =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_plus, ga_plus, n_act);
        const Eigen::MatrixXd H_minus =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_minus, ga_minus, n_act);
        const Eigen::VectorXd rhs_fd = ((H_plus - H_minus) * c0) / (2.0 * eps);

        ok &= expect(rhs_exact.norm() > 1e-6,
                     "exact orbital-derivative RHS should respond to core-active and active-virtual rotations");
        ok &= expect((rhs_exact - rhs_fd).norm() / std::max(rhs_fd.norm(), 1.0) < 1e-7,
                     "exact orbital-derivative RHS should match finite differences for inter-subspace rotations");
    }

    {
        constexpr int nbasis = 3;
        constexpr int n_core = 0;
        constexpr int n_act = 2;
        constexpr int n_virt = 1;

        auto idx4_full = [](int p, int q, int r, int s)
        {
            return static_cast<std::size_t>(((p * nbasis + q) * nbasis + r) * nbasis + s);
        };

        Eigen::MatrixXd H_core = Eigen::MatrixXd::Zero(nbasis, nbasis);
        H_core << -1.10, 0.13, -0.07,
            0.13, -0.42, 0.09,
            -0.07, 0.09, 0.34;
        H_core = 0.5 * (H_core + H_core.transpose());

        std::vector<double> eri(static_cast<std::size_t>(nbasis) * nbasis * nbasis * nbasis, 0.0);
        auto raw_eri = [](int p, int q, int r, int s)
        {
            return 0.11 + 0.06 * (p + 1) + 0.04 * (q + 1) + 0.03 * (r + 1) + 0.02 * (s + 1) +
                   0.01 * ((p == r) ? 1.0 : 0.0) + 0.008 * ((q == s) ? 1.0 : 0.0);
        };
        for (int p = 0; p < nbasis; ++p)
            for (int q = 0; q < nbasis; ++q)
                for (int r = 0; r < nbasis; ++r)
                    for (int s = 0; s < nbasis; ++s)
                    {
                        const double value =
                            (raw_eri(p, q, r, s) +
                             raw_eri(q, p, r, s) +
                             raw_eri(p, q, s, r) +
                             raw_eri(q, p, s, r) +
                             raw_eri(r, s, p, q) +
                             raw_eri(s, r, p, q) +
                             raw_eri(r, s, q, p) +
                             raw_eri(s, r, q, p)) /
                            8.0;
                        eri[idx4_full(p, q, r, s)] = value;
                    }

        const Eigen::MatrixXd C = Eigen::MatrixXd::Identity(nbasis, nbasis);
        const Eigen::MatrixXd S = Eigen::MatrixXd::Identity(nbasis, nbasis);
        const Eigen::MatrixXd h_eff = H_core.block(n_core, n_core, n_act, n_act);
        const std::vector<double> ga = extract_active_two_body_block(eri, nbasis, n_core, n_act);

        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(n_act, 1, 1, a_strs, b_strs);
        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, n_act, {}, nullptr, 0, 8);
        const CISolveResult ci_result =
            solve_ci(space, a_strs, b_strs, h_eff, ga, n_act, 1);
        const Eigen::VectorXd c0 = ci_result.vectors.col(0);
        Eigen::MatrixXd c0_mat(c0.size(), 1);
        c0_mat.col(0) = c0;
        Eigen::VectorXd w(1);
        w(0) = 1.0;
        const Eigen::MatrixXd gamma =
            compute_1rdm(c0_mat, w, a_strs, b_strs, space.dets, n_act);
        const std::vector<double> Gamma_vec =
            compute_2rdm(c0_mat, w, a_strs, b_strs, space.dets, n_act);

        OrbitalHessianContext ctx{
            .C = &C,
            .S = &S,
            .H_core = &H_core,
            .eri = &eri,
            .gamma = &gamma,
            .Gamma_vec = &Gamma_vec,
            .fd_step = 2e-4,
        };

        Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nbasis, nbasis);
        R(0, 2) = 0.17;
        R(2, 0) = -0.17;
        R(1, 2) = -0.11;
        R(2, 1) = 0.11;

        const Eigen::MatrixXd action = delta_g_sa_action(
            R,
            &ctx,
            Eigen::MatrixXd::Zero(nbasis, nbasis),
            Eigen::MatrixXd::Zero(nbasis, nbasis),
            n_core,
            n_act,
            n_virt,
            {},
            false);

        const Eigen::MatrixXd C_plus = HartreeFock::SCF::apply_orbital_rotation(C, ctx.fd_step * R, S);
        const Eigen::MatrixXd C_minus = HartreeFock::SCF::apply_orbital_rotation(C, -ctx.fd_step * R, S);
        const Eigen::MatrixXd g_plus = fixed_ci_orbital_gradient(
            C_plus, H_core, eri, gamma, Gamma_vec, n_core, n_act, n_virt, {}, false);
        const Eigen::MatrixXd g_minus = fixed_ci_orbital_gradient(
            C_minus, H_core, eri, gamma, Gamma_vec, n_core, n_act, n_virt, {}, false);
        const Eigen::MatrixXd action_fd = (g_plus - g_minus) / (2.0 * ctx.fd_step);

        ok &= expect((action - action_fd).norm() / std::max(action_fd.norm(), 1.0) < 1e-9,
                     "delta_g_sa_action should match a fixed-CI finite-difference gradient derivative");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.7, 0.08,
            0.08, -0.1;
        std::vector<double> ga(16, 0.0);
        auto idx4_tiny = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4_tiny(0, 0, 0, 0)] = 0.72;
        ga[idx4_tiny(1, 1, 1, 1)] = 0.41;
        ga[idx4_tiny(0, 0, 1, 1)] = ga[idx4_tiny(1, 1, 0, 0)] = 0.19;
        ga[idx4_tiny(0, 1, 1, 0)] = ga[idx4_tiny(1, 0, 0, 1)] = 0.07;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, 2);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(dense_h);
        const Eigen::VectorXd c0 = eig.eigenvectors().col(0);
        const double E0 = eig.eigenvalues()(0);
        const Eigen::VectorXd H_diag = dense_h.diagonal();

        Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(2, 2);
        kappa(0, 1) = 0.09;
        kappa(1, 0) = -0.09;

        const Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(2, 2);
        const Eigen::MatrixXd C = Eigen::MatrixXd::Identity(2, 2);
        const std::vector<double> eri_ao(16, 0.0);
        const ActiveIntegralCache cache = build_active_integral_cache(eri_ao, C, 0, 2, 2);
        const auto apply = [&dense_h](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_vec)
        {
            sigma_vec = dense_h * c;
        };

        const CoupledResponseBlocks blocks = build_coupled_response_blocks(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            kappa,
            F_I,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            2,
            0,
            2,
            0);

        const Eigen::VectorXd rhs = -project_orthogonal(blocks.ci_rhs, c0);
        const Eigen::VectorXd explicit_residual =
            project_orthogonal(rhs - (dense_h * blocks.ci_response.c1 - E0 * blocks.ci_response.c1), c0);

        ok &= expect(std::abs(c0.dot(blocks.ci_response.c1)) < 1e-12,
                     "coupled response blocks should preserve the CI orthogonality gauge");
        ok &= expect(std::abs(c0.dot(blocks.ci_residual)) < 1e-12,
                     "coupled response residual should stay projected orthogonal to c0");
        ok &= expect((blocks.ci_residual - explicit_residual).norm() < 1e-12,
                     "coupled response blocks should report the residual of the returned CI response vector");
        ok &= expect(blocks.Gamma1_vec.size() == 16,
                     "coupled response blocks should return the full first-order 2-RDM tensor");
        ok &= expect(blocks.Q1.rows() == 2 && blocks.Q1.cols() == 2,
                     "coupled response blocks should return an nbasis-by-nact Q1 matrix");
    }

    {
        Eigen::MatrixXd gamma(2, 2);
        gamma << 1.2, 0.3,
            0.3, 0.8;
        const NaturalOrbitalData natural = diagonalize_natural_orbitals(gamma);
        const Eigen::MatrixXd rebuilt =
            natural.rotation * natural.occupations.asDiagonal() * natural.rotation.transpose();

        ok &= expect(natural.occupations(0) >= natural.occupations(1),
                     "natural occupations should be returned in descending order");
        ok &= expect(std::abs(natural.occupations.sum() - gamma.trace()) < 1e-12,
                     "natural occupations should preserve the active electron count");
        ok &= expect((rebuilt - gamma).norm() < 1e-12,
                     "natural-orbital rotation should diagonalize the 1-RDM without changing it on reconstruction");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(3, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd dh(3, 3);
        dh << 0.30, -0.11, 0.07,
            -0.11, -0.20, 0.13,
            0.07, 0.13, 0.50;

        std::vector<double> ga_zero(81, 0.0);
        RASParams ras;
        const std::vector<std::pair<int, int>> dets =
            build_ci_determinant_list(a_strs, b_strs, ras, {}, nullptr, 0);
        const Eigen::MatrixXd one_body_matrix =
            build_ci_hamiltonian_dense(a_strs, b_strs, dets, dh, ga_zero, 3);

        Eigen::VectorXd c = Eigen::VectorXd::LinSpaced(static_cast<int>(dets.size()), -0.4, 0.5);
        const Eigen::VectorXd sigma_dense = one_body_matrix * c;
        const Eigen::VectorXd sigma_direct =
            ci_sigma_1body(dh, c, a_strs, b_strs, dets, 3);

        ok &= expect((one_body_matrix - one_body_matrix.transpose()).norm() < 1e-12,
                     "one-body CI matrix built from Slater-Condon rules should be Hermitian for Hermitian operators");
        ok &= expect((sigma_direct - sigma_dense).norm() < 1e-12,
                     "ci_sigma_1body should match explicit one-body CI matrix application under the shared ket-to-bra convention");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(3, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(3, 3);
        h_eff << -1.2, 0.1, 0.0,
            0.1, -0.4, 0.05,
            0.0, 0.05, 0.3;

        std::vector<double> ga(81, 0.0);
        auto idx4 = [](int p, int q, int r, int s)
        {
            return ((p * 3 + q) * 3 + r) * 3 + s;
        };
        ga[idx4(0, 0, 0, 0)] = 0.70;
        ga[idx4(1, 1, 1, 1)] = 0.55;
        ga[idx4(2, 2, 2, 2)] = 0.40;
        ga[idx4(0, 0, 1, 1)] = ga[idx4(1, 1, 0, 0)] = 0.18;
        ga[idx4(0, 0, 2, 2)] = ga[idx4(2, 2, 0, 0)] = 0.08;
        ga[idx4(1, 1, 2, 2)] = ga[idx4(2, 2, 1, 1)] = 0.12;
        ga[idx4(0, 1, 1, 0)] = ga[idx4(1, 0, 0, 1)] = 0.04;
        ga[idx4(0, 2, 2, 0)] = ga[idx4(2, 0, 0, 2)] = 0.02;
        ga[idx4(1, 2, 2, 1)] = ga[idx4(2, 1, 1, 2)] = 0.03;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 3, {}, nullptr, 0, 0);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, 3);
        const auto dense = solve_ci_dense(dense_h, 2);
        const CISolveResult direct =
            solve_ci(space, a_strs, b_strs, h_eff, ga, 3, 2, 1e-10, 0, 128);

        const Eigen::MatrixXd dense_proj =
            dense.second.leftCols(2) * dense.second.leftCols(2).adjoint();
        const Eigen::MatrixXd direct_proj =
            direct.vectors.leftCols(2) * direct.vectors.leftCols(2).adjoint();

        ok &= expect(direct.used_direct_sigma,
                     "matrix-free CI solve should report that it used the direct sigma-vector path");
        ok &= expect((direct.energies - dense.first).cwiseAbs().maxCoeff() < 1e-10,
                     "direct sigma-vector Davidson should reproduce dense CI eigenvalues on a small problem");
        ok &= expect((direct_proj - dense_proj).norm() < 1e-8,
                     "direct sigma-vector Davidson should recover the same low-root invariant subspace as dense CI");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(4, 2, 2, a_strs, b_strs);

        Eigen::MatrixXd h_eff(4, 4);
        h_eff << -1.40, 0.08, -0.02, 0.01,
            0.08, -0.90, 0.05, -0.03,
            -0.02, 0.05, -0.45, 0.04,
            0.01, -0.03, 0.04, 0.15;

        std::vector<double> ga(256, 0.0);
        auto idx4 = [](int p, int q, int r, int s)
        {
            return ((p * 4 + q) * 4 + r) * 4 + s;
        };
        ga[idx4(0, 0, 0, 0)] = 0.72;
        ga[idx4(1, 1, 1, 1)] = 0.55;
        ga[idx4(2, 2, 2, 2)] = 0.42;
        ga[idx4(3, 3, 3, 3)] = 0.31;
        ga[idx4(0, 0, 1, 1)] = ga[idx4(1, 1, 0, 0)] = 0.20;
        ga[idx4(0, 0, 2, 2)] = ga[idx4(2, 2, 0, 0)] = 0.11;
        ga[idx4(1, 1, 3, 3)] = ga[idx4(3, 3, 1, 1)] = 0.09;
        ga[idx4(0, 1, 1, 0)] = ga[idx4(1, 0, 0, 1)] = 0.04;
        ga[idx4(0, 2, 2, 0)] = ga[idx4(2, 0, 0, 2)] = 0.03;
        ga[idx4(1, 3, 3, 1)] = ga[idx4(3, 1, 1, 3)] = 0.05;
        ga[idx4(0, 3, 3, 0)] = ga[idx4(3, 0, 0, 3)] = 0.02;
        ga[idx4(1, 2, 2, 1)] = ga[idx4(2, 1, 1, 2)] = 0.06;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 4, {}, nullptr, 0, 0);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, 4);

        Eigen::VectorXd c = Eigen::VectorXd::LinSpaced(static_cast<int>(space.dets.size()), -0.45, 0.35);
        Eigen::VectorXd sigma_dense = dense_h * c;
        Eigen::VectorXd sigma_direct = Eigen::VectorXd::Zero(static_cast<int>(space.dets.size()));
        apply_ci_hamiltonian(space, a_strs, b_strs, h_eff, ga, 4, c, sigma_direct);
        Eigen::VectorXd sigma_class = ci_sigma_excitation_class(space, a_strs, b_strs, h_eff, ga, 4, c);

        ok &= expect((sigma_direct - sigma_dense).norm() < 1e-12,
                     "direct CI sigma application should match dense Hamiltonian multiplication on a 4-orbital test space");
        ok &= expect((sigma_class - sigma_dense).norm() < 1e-12,
                     "excitation-class CI sigma builder should match dense Hamiltonian multiplication on the same test space");
        ok &= expect((sigma_class - sigma_direct).norm() < 1e-12,
                     "excitation-class CI sigma builder should reproduce the current direct CI sigma path exactly");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.8, 0.07,
            0.07, 0.1;
        std::vector<double> ga(16, 0.0);
        auto idx4 = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4(0, 0, 0, 0)] = 0.60;
        ga[idx4(1, 1, 1, 1)] = 0.45;
        ga[idx4(0, 0, 1, 1)] = ga[idx4(1, 1, 0, 0)] = 0.16;
        ga[idx4(0, 1, 1, 0)] = ga[idx4(1, 0, 0, 1)] = 0.05;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const CISolveResult ci = solve_ci(space, a_strs, b_strs, h_eff, ga, 2, 2);
        Eigen::VectorXd weights(2);
        weights << 0.7, 0.3;

        const Eigen::MatrixXd gamma_ref =
            compute_1rdm_reference(ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const Eigen::MatrixXd gamma_opt =
            compute_1rdm(ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const std::vector<double> gamma2_ref =
            compute_2rdm_reference(ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const std::vector<double> gamma2_opt =
            compute_2rdm(ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const std::vector<double> bilinear_ref =
            compute_2rdm_bilinear_reference(ci.vectors, ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const std::vector<double> bilinear_opt =
            compute_2rdm_bilinear(ci.vectors, ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        std::vector<double> gamma2_split(gamma2_opt.size(), 0.0);

        for (int root = 0; root < 2; ++root)
        {
            Eigen::MatrixXd ket_root(ci.vectors.rows(), 1);
            ket_root.col(0) = ci.vectors.col(root);
            Eigen::VectorXd unit_weight(1);
            unit_weight(0) = 1.0;

            const std::vector<double> gamma2_root =
                compute_2rdm(ket_root, unit_weight, a_strs, b_strs, space.dets, 2);
            for (std::size_t i = 0; i < gamma2_split.size(); ++i)
                gamma2_split[i] += weights(root) * gamma2_root[i];
        }

        double gamma2_err = 0.0;
        for (std::size_t i = 0; i < gamma2_ref.size(); ++i)
            gamma2_err = std::max(gamma2_err, std::abs(gamma2_ref[i] - gamma2_opt[i]));

        double gamma2_split_err = 0.0;
        for (std::size_t i = 0; i < gamma2_split.size(); ++i)
            gamma2_split_err = std::max(gamma2_split_err, std::abs(gamma2_split[i] - gamma2_opt[i]));

        double bilinear_err = 0.0;
        for (std::size_t i = 0; i < bilinear_ref.size(); ++i)
            bilinear_err = std::max(bilinear_err, std::abs(bilinear_ref[i] - bilinear_opt[i]));

        ok &= expect((gamma_ref - gamma_opt).norm() < 1e-12,
                     "optimized 1-RDM accumulation should reproduce the reference operator loop");
        ok &= expect(gamma2_err < 1e-12,
                     "optimized 2-RDM accumulation should reproduce the reference operator loop");
        ok &= expect(gamma2_split_err < 1e-12,
                     "weighted multi-root 2-RDMs should equal an explicit weighted sum of per-root 2-RDMs");
        ok &= expect(bilinear_err < 1e-12,
                     "optimized bilinear 2-RDM accumulation should reproduce the reference operator loop");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.8, 0.07,
            0.07, 0.1;
        std::vector<double> ga(16, 0.0);
        auto idx4 = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4(0, 0, 0, 0)] = 0.60;
        ga[idx4(1, 1, 1, 1)] = 0.45;
        ga[idx4(0, 0, 1, 1)] = ga[idx4(1, 1, 0, 0)] = 0.16;
        ga[idx4(0, 1, 1, 0)] = ga[idx4(1, 0, 0, 1)] = 0.05;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const CISolveResult ci = solve_ci(space, a_strs, b_strs, h_eff, ga, 2, 2);

        Eigen::VectorXd weights(2);
        weights << 0.7, 0.3;

        Eigen::MatrixXd bra_vecs = ci.vectors;
        bra_vecs.col(0) = 0.8 * ci.vectors.col(0) + 0.2 * ci.vectors.col(1);
        bra_vecs.col(1) = -0.3 * ci.vectors.col(0) + 0.7 * ci.vectors.col(1);

        const Eigen::MatrixXd gamma_weighted =
            compute_1rdm(ci.vectors, weights, a_strs, b_strs, space.dets, 2);
        const std::vector<double> bilinear_weighted =
            compute_2rdm_bilinear(bra_vecs, ci.vectors, weights, a_strs, b_strs, space.dets, 2);

        Eigen::MatrixXd gamma_sum = Eigen::MatrixXd::Zero(2, 2);
        std::vector<double> bilinear_sum(bilinear_weighted.size(), 0.0);
        for (int root = 0; root < 2; ++root)
        {
            Eigen::MatrixXd ket_root(ci.vectors.rows(), 1);
            ket_root.col(0) = ci.vectors.col(root);
            Eigen::MatrixXd bra_root(bra_vecs.rows(), 1);
            bra_root.col(0) = bra_vecs.col(root);
            Eigen::VectorXd unit_weight(1);
            unit_weight(0) = 1.0;

            gamma_sum += weights(root) *
                         compute_1rdm(ket_root, unit_weight, a_strs, b_strs, space.dets, 2);

            const std::vector<double> bilinear_root =
                compute_2rdm_bilinear(bra_root, ket_root, unit_weight, a_strs, b_strs, space.dets, 2);
            for (std::size_t i = 0; i < bilinear_sum.size(); ++i)
                bilinear_sum[i] += weights(root) * bilinear_root[i];
        }

        double bilinear_split_err = 0.0;
        for (std::size_t i = 0; i < bilinear_sum.size(); ++i)
            bilinear_split_err = std::max(bilinear_split_err, std::abs(bilinear_sum[i] - bilinear_weighted[i]));

        ok &= expect((gamma_sum - gamma_weighted).norm() < 1e-12,
                     "weighted multi-root 1-RDMs should equal an explicit weighted sum of per-root 1-RDMs");
        ok &= expect(bilinear_split_err < 1e-12,
                     "weighted multi-root bilinear 2-RDMs should equal an explicit weighted sum of per-root bilinear contributions");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.70, 0.08,
            0.08, 0.05;

        std::vector<double> ga(16, 0.0);
        auto idx4 = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4(0, 0, 0, 0)] = 0.65;
        ga[idx4(1, 1, 1, 1)] = 0.40;
        ga[idx4(0, 0, 1, 1)] = ga[idx4(1, 1, 0, 0)] = 0.14;
        ga[idx4(0, 1, 1, 0)] = ga[idx4(1, 0, 0, 1)] = 0.06;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const CISolveResult ci = solve_ci(space, a_strs, b_strs, h_eff, ga, 2, 2);
        const bool have_two_roots = (ci.vectors.cols() == 2);
        ok &= expect(have_two_roots,
                     "test problem should produce two CI roots for per-root orbital-intermediate reduction checks");
        if (!have_two_roots)
            return 1;

        Eigen::VectorXd weights(2);
        weights << 0.7, 0.3;

        auto linear_fock_like = [](const Eigen::MatrixXd &gamma)
        {
            Eigen::MatrixXd F = Eigen::MatrixXd::Zero(2, 2);
            F(0, 0) = 0.30 * gamma(0, 0) + 0.20 * gamma(0, 1);
            F(0, 1) = -0.15 * gamma(0, 0) + 0.45 * gamma(1, 0);
            F(1, 0) = 0.10 * gamma(0, 1) - 0.25 * gamma(1, 1);
            F(1, 1) = 0.35 * gamma(1, 1) + 0.05 * gamma(1, 0);
            return F;
        };

        auto linear_q_like = [idx4](const std::vector<double> &Gamma)
        {
            Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(2, 2);
            Q(0, 0) = 0.40 * Gamma[idx4(0, 0, 0, 0)] + 0.10 * Gamma[idx4(0, 1, 0, 1)];
            Q(0, 1) = -0.20 * Gamma[idx4(0, 0, 1, 0)] + 0.30 * Gamma[idx4(1, 0, 0, 1)];
            Q(1, 0) = 0.15 * Gamma[idx4(1, 1, 0, 0)] - 0.05 * Gamma[idx4(0, 1, 1, 0)];
            Q(1, 1) = 0.25 * Gamma[idx4(1, 0, 1, 0)] + 0.12 * Gamma[idx4(1, 1, 1, 1)];
            return Q;
        };

        auto linear_grad_like =
            [](const Eigen::MatrixXd &F_A, const Eigen::MatrixXd &Q, const Eigen::MatrixXd &gamma)
        {
            Eigen::MatrixXd G = F_A + Q;
            G(0, 1) += 0.80 * gamma(0, 1);
            G(1, 0) -= 0.80 * gamma(1, 0);
            Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(2, 2);
            grad(0, 0) = 0.0;
            grad(1, 1) = 0.0;
            grad(0, 1) = 2.0 * (G(0, 1) - G(1, 0));
            grad(1, 0) = -grad(0, 1);
            return grad;
        };

        Eigen::MatrixXd gamma_avg = Eigen::MatrixXd::Zero(2, 2);
        std::vector<double> Gamma_avg(16, 0.0);
        Eigen::MatrixXd F_A_avg = Eigen::MatrixXd::Zero(2, 2);
        Eigen::MatrixXd Q_avg = Eigen::MatrixXd::Zero(2, 2);
        Eigen::MatrixXd g_avg = Eigen::MatrixXd::Zero(2, 2);

        for (int root = 0; root < 2; ++root)
        {
            Eigen::MatrixXd root_vec(ci.vectors.rows(), 1);
            root_vec.col(0) = ci.vectors.col(root);
            Eigen::VectorXd unit_weight(1);
            unit_weight(0) = 1.0;

            const Eigen::MatrixXd gamma_root =
                compute_1rdm(root_vec, unit_weight, a_strs, b_strs, space.dets, 2);
            const std::vector<double> Gamma_root =
                compute_2rdm(root_vec, unit_weight, a_strs, b_strs, space.dets, 2);
            const Eigen::MatrixXd F_A_root = linear_fock_like(gamma_root);
            const Eigen::MatrixXd Q_root = linear_q_like(Gamma_root);
            const Eigen::MatrixXd g_root = linear_grad_like(F_A_root, Q_root, gamma_root);

            const double w = weights(root);
            gamma_avg += w * gamma_root;
            F_A_avg += w * F_A_root;
            Q_avg += w * Q_root;
            g_avg += w * g_root;
            for (std::size_t i = 0; i < Gamma_avg.size(); ++i)
                Gamma_avg[i] += w * Gamma_root[i];
        }

        const Eigen::MatrixXd F_A_from_avg = linear_fock_like(gamma_avg);
        const Eigen::MatrixXd Q_from_avg = linear_q_like(Gamma_avg);
        const Eigen::MatrixXd g_from_avg = linear_grad_like(F_A_from_avg, Q_from_avg, gamma_avg);
        ok &= expect((F_A_avg - F_A_from_avg).norm() < 1e-12,
                     "weighted per-root active Fock-like intermediates should match the averaged-1-RDM path");
        ok &= expect((Q_avg - Q_from_avg).norm() < 1e-12,
                     "weighted per-root Q-like intermediates should match the averaged-2-RDM path");
        ok &= expect((g_avg - g_from_avg).norm() < 1e-12,
                     "weighted per-root orbital-gradient-like intermediates should match the averaged reduced-density path when the maps are linear");
    }

    {
        const Eigen::MatrixXd F_I = (Eigen::MatrixXd(4, 4) << 1.10, 0.02, -0.01, 0.04,
                                     0.02, 1.70, 0.03, -0.02,
                                     -0.01, 0.03, 2.20, 0.05,
                                     0.04, -0.02, 0.05, 2.80)
                                        .finished();

        const Eigen::MatrixXd gamma_root0 = (Eigen::MatrixXd(2, 2) << 1.00, 0.15,
                                             0.15, 0.55)
                                                .finished();
        const Eigen::MatrixXd gamma_root1 = (Eigen::MatrixXd(2, 2) << 0.75, -0.10,
                                             -0.10, 1.05)
                                                .finished();

        const Eigen::MatrixXd F_A_root0 = (Eigen::MatrixXd(4, 4) << 0.20, 0.01, -0.04, 0.03,
                                           0.01, 0.45, 0.06, -0.02,
                                           -0.04, 0.06, 0.90, 0.05,
                                           0.03, -0.02, 0.05, 1.20)
                                              .finished();
        const Eigen::MatrixXd F_A_root1 = (Eigen::MatrixXd(4, 4) << 0.35, -0.02, 0.07, -0.01,
                                           -0.02, 0.40, -0.03, 0.08,
                                           0.07, -0.03, 1.05, -0.04,
                                           -0.01, 0.08, -0.04, 1.35)
                                              .finished();

        const Eigen::MatrixXd Q_root0 = (Eigen::MatrixXd(4, 2) << 0.05, -0.03,
                                         0.02, 0.04,
                                         -0.01, 0.06,
                                         0.07, -0.02)
                                            .finished();
        const Eigen::MatrixXd Q_root1 = (Eigen::MatrixXd(4, 2) << -0.04, 0.02,
                                         0.03, -0.05,
                                         0.08, 0.01,
                                         -0.02, 0.09)
                                            .finished();

        const Eigen::MatrixXd G_root0 =
            compute_orbital_gradient(F_I, F_A_root0, Q_root0, gamma_root0, 1, 2, 1, {}, false);
        const Eigen::MatrixXd G_root1 =
            compute_orbital_gradient(F_I, F_A_root1, Q_root1, gamma_root1, 1, 2, 1, {}, false);

        const auto pairs = non_redundant_pairs(1, 2, 1);
        auto pack_pairs = [&pairs](const Eigen::MatrixXd &M)
        {
            Eigen::VectorXd flat(static_cast<int>(pairs.size()));
            for (int k = 0; k < static_cast<int>(pairs.size()); ++k)
                flat(k) = M(pairs[static_cast<std::size_t>(k)].p, pairs[static_cast<std::size_t>(k)].q);
            return flat;
        };
        auto pack_hessian = [&pairs](const Eigen::MatrixXd &F_sum)
        {
            Eigen::VectorXd flat(static_cast<int>(pairs.size()));
            for (int k = 0; k < static_cast<int>(pairs.size()); ++k)
                flat(k) = hess_diag(F_sum, pairs[static_cast<std::size_t>(k)].p, pairs[static_cast<std::size_t>(k)].q);
            return flat;
        };

        const Eigen::VectorXd x = (Eigen::VectorXd(5) << 0.08, -0.04, 0.03, -0.05, 0.02).finished();
        const Eigen::VectorXd g_root0 = pack_pairs(G_root0);
        const Eigen::VectorXd g_root1 = pack_pairs(G_root1);
        const Eigen::VectorXd h_root0 = pack_hessian(F_I + F_A_root0);
        const Eigen::VectorXd h_root1 = pack_hessian(F_I + F_A_root1);
        const double delta_weighted =
            0.7 * quadratic_model_delta(g_root0, h_root0, x) +
            0.3 * quadratic_model_delta(g_root1, h_root1, x);
        const double delta_from_avg = quadratic_model_delta(
            0.7 * g_root0 + 0.3 * g_root1,
            0.7 * h_root0 + 0.3 * h_root1,
            x);
        ok &= expect(std::abs(delta_weighted - delta_from_avg) < 1e-12,
                     "weighted per-root quadratic-model scores should reduce exactly to the weighted model inputs");

        Eigen::VectorXd probe_root0(5);
        probe_root0 << 0.20, -0.01, 0.03, 0.00, 0.00;
        Eigen::VectorXd probe_root1(5);
        probe_root1 << -0.20, 0.02, 0.01, 0.00, 0.00;
        const Eigen::VectorXd probe_priority =
            0.7 * probe_root0.cwiseAbs() + 0.3 * probe_root1.cwiseAbs();
        const Eigen::VectorXd probe_signed = 0.7 * probe_root0 + 0.3 * probe_root1;
        ok &= expect(probe_priority(0) > std::abs(probe_signed(0)) + 1e-12,
                     "root-resolved probe ranking should preserve pair importance even when signed SA gradients partially cancel");

        Eigen::VectorXd root_step0(5);
        root_step0 << 0.18, -0.02, 0.01, 0.00, 0.00;
        Eigen::VectorXd root_step1(5);
        root_step1 << -0.16, 0.05, -0.02, 0.00, 0.00;
        const Eigen::VectorXd sa_step = 0.7 * root_step0 + 0.3 * root_step1;
        const double strongest_root_step =
            std::max(root_step0.cwiseAbs().maxCoeff(), root_step1.cwiseAbs().maxCoeff());
        ok &= expect(strongest_root_step > sa_step.cwiseAbs().maxCoeff() + 1e-12,
                     "root-resolved candidate sets should preserve strong per-root steps when the weighted SA proposal damps them");

        Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(4, 4);
        kappa(0, 1) = 0.10;
        kappa(1, 0) = -0.10;
        kappa(2, 3) = -0.06;
        kappa(3, 2) = 0.06;

        const Eigen::MatrixXd updated_root0 =
            fep1_gradient_update(G_root0, kappa, F_I, F_A_root0, 1, 2, 1);
        const Eigen::MatrixXd updated_root1 =
            fep1_gradient_update(G_root1, kappa, F_I, F_A_root1, 1, 2, 1);

        const Eigen::MatrixXd G_avg = 0.7 * G_root0 + 0.3 * G_root1;
        const Eigen::MatrixXd F_A_avg = 0.7 * F_A_root0 + 0.3 * F_A_root1;
        const Eigen::MatrixXd updated_avg =
            fep1_gradient_update(G_avg, kappa, F_I, F_A_avg, 1, 2, 1);
        const Eigen::MatrixXd updated_weighted = 0.7 * updated_root0 + 0.3 * updated_root1;

        ok &= expect((updated_weighted - updated_avg).norm() < 1e-12,
                     "root-resolved orbital-step reductions should stay linear after the per-root first-order gradient update");
        ok &= expect((updated_avg - G_avg).norm() > 1e-8,
                     "the synthetic orbital-step correction should actually change the gradient");
    }

    {
        const auto pairs = non_redundant_pairs(1, 2, 1);
        int core_active_pair = -1;
        for (int k = 0; k < static_cast<int>(pairs.size()); ++k)
        {
            if (pairs[static_cast<std::size_t>(k)].p == 0 && pairs[static_cast<std::size_t>(k)].q == 1)
            {
                core_active_pair = k;
                break;
            }
        }

        ok &= expect(core_active_pair >= 0,
                     "candidate-screen regression should find the first core-active rotation pair");
        if (core_active_pair < 0)
            return 1;

        Eigen::VectorXd g_root0 = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        Eigen::VectorXd h_root0 = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        Eigen::VectorXd g_root1 = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        Eigen::VectorXd h_root1 = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        g_root0(core_active_pair) = 2.0;
        h_root0(core_active_pair) = 2.0;
        g_root1(core_active_pair) = -7.0;
        h_root1(core_active_pair) = 0.0;

        Eigen::VectorXd probe_a = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        Eigen::VectorXd probe_b = Eigen::VectorXd::Zero(static_cast<int>(pairs.size()));
        probe_a(core_active_pair) = -0.20;
        probe_b(core_active_pair) = 0.10;

        const double delta_root0_a = quadratic_model_delta(g_root0, h_root0, probe_a);
        const double delta_root0_b = quadratic_model_delta(g_root0, h_root0, probe_b);
        const double delta_root1_a = quadratic_model_delta(g_root1, h_root1, probe_a);
        const double delta_root1_b = quadratic_model_delta(g_root1, h_root1, probe_b);
        const double delta_weighted_a = 0.7 * delta_root0_a + 0.3 * delta_root1_a;
        const double delta_weighted_b = 0.7 * delta_root0_b + 0.3 * delta_root1_b;

        ok &= expect(delta_root0_a < delta_root0_b,
                     "the dominant root should still prefer the negative probe sign on its own");
        ok &= expect(delta_root1_b < delta_root1_a,
                     "the minority root should prefer the opposite probe sign on its own");
        ok &= expect(delta_weighted_b < delta_weighted_a,
                     "root-resolved SA candidate screening should be able to flip to the weighted probe sign");
        ok &= expect(std::abs(delta_weighted_a - (0.7 * delta_root0_a + 0.3 * delta_root1_a)) < 1e-12,
                     "weighted candidate-screen scores should reduce from the per-root quadratic models");
    }

    {
        const auto pairs = non_redundant_pairs(1, 2, 1);
        auto pack_pairs = [&pairs](const Eigen::MatrixXd &M)
        {
            Eigen::VectorXd flat(static_cast<int>(pairs.size()));
            for (int k = 0; k < static_cast<int>(pairs.size()); ++k)
                flat(k) = M(pairs[static_cast<std::size_t>(k)].p, pairs[static_cast<std::size_t>(k)].q);
            return flat;
        };

        const Eigen::MatrixXd G_root0 = (Eigen::MatrixXd(4, 4) << 0.0, 0.40, 1.20, 0.0,
                                         -0.40, 0.0, 0.0, 0.0,
                                         -1.20, 0.0, 0.0, 0.10,
                                         0.0, 0.0, -0.10, 0.0)
                                            .finished();
        const Eigen::MatrixXd G_root1 = (Eigen::MatrixXd(4, 4) << 0.0, 0.05, 0.20, 0.0,
                                         -0.05, 0.0, 0.0, 0.0,
                                         -0.20, 0.0, 0.0, 3.00,
                                         0.0, 0.0, -3.00, 0.0)
                                            .finished();

        const Eigen::VectorXd g_root0 = pack_pairs(G_root0);
        const Eigen::VectorXd g_root1 = pack_pairs(G_root1);
        const Eigen::VectorXd g_weighted = 0.7 * g_root0 + 0.3 * g_root1;
        const Eigen::VectorXd g_from_matrix = pack_pairs(0.7 * G_root0 + 0.3 * G_root1);

        ok &= expect((g_weighted - g_from_matrix).norm() < 1e-12,
                     "weighted per-root pair-priority inputs should come from the weighted root-reduced gradient itself");

        std::vector<int> ranked_weighted(static_cast<std::size_t>(g_weighted.size()));
        std::iota(ranked_weighted.begin(), ranked_weighted.end(), 0);
        std::partial_sort(
            ranked_weighted.begin(),
            ranked_weighted.begin() + 1,
            ranked_weighted.end(),
            [&](int lhs, int rhs)
            {
                return std::abs(g_weighted(lhs)) > std::abs(g_weighted(rhs));
            });

        std::vector<int> ranked_root0(static_cast<std::size_t>(g_root0.size()));
        std::iota(ranked_root0.begin(), ranked_root0.end(), 0);
        std::partial_sort(
            ranked_root0.begin(),
            ranked_root0.begin() + 1,
            ranked_root0.end(),
            [&](int lhs, int rhs)
            {
                return std::abs(g_root0(lhs)) > std::abs(g_root0(rhs));
            });

        ok &= expect(ranked_weighted.front() == 4,
                     "probe-ranking inputs should prioritize the strongest weighted pair");
        ok &= expect(ranked_weighted.front() != ranked_root0.front(),
                     "probe-ranking should not be locked to a single root's dominant pair");
    }

    {
        const Eigen::MatrixXd G_root0 = (Eigen::MatrixXd(4, 4) << 0.0, 0.80, 0.10, 0.00,
                                         -0.80, 0.0, 0.00, 0.00,
                                         -0.10, 0.00, 0.0, 0.00,
                                         0.00, 0.00, 0.00, 0.0)
                                            .finished();
        const Eigen::MatrixXd G_root1 = (Eigen::MatrixXd(4, 4) << 0.0, -0.70, 0.00, 0.30,
                                         0.70, 0.0, 0.00, 0.00,
                                         0.00, 0.00, 0.0, 0.00,
                                         -0.30, 0.00, 0.00, 0.0)
                                            .finished();

        const Eigen::MatrixXd G_avg = 0.7 * G_root0 + 0.3 * G_root1;
        const double sa_g = G_avg.cwiseAbs().maxCoeff();
        const double weighted_root_screen =
            0.7 * G_root0.cwiseAbs().maxCoeff() + 0.3 * G_root1.cwiseAbs().maxCoeff();
        const double max_root_g =
            std::max(G_root0.cwiseAbs().maxCoeff(), G_root1.cwiseAbs().maxCoeff());

        ok &= expect(weighted_root_screen > sa_g + 1e-12,
                     "root-resolved acceptance metrics should detect cancellation hidden in the averaged SA gradient");
        ok &= expect(max_root_g + 1e-12 >= weighted_root_screen,
                     "max-root acceptance diagnostics should bound the weighted root-screen metric");
    }

    {
        auto accept_candidate = [](double best_E, double best_screen_g, double best_max_root_g,
                                   double trial_E, double trial_screen_g, double trial_max_root_g)
        {
            const double merit_weight = 0.10;
            const double best_merit = best_E + merit_weight * best_screen_g * best_screen_g;
            const double trial_merit = trial_E + merit_weight * trial_screen_g * trial_screen_g;
            const bool merit_improved = trial_merit < best_merit - 1e-10;
            const double flat_energy_window = 1e-6;
            const bool weighted_root_gradient_reduced = trial_screen_g < best_screen_g - 1e-12;
            const bool max_root_gradient_reduced = trial_max_root_g < best_max_root_g - 1e-12;
            const double weighted_root_worsen_window =
                std::max(0.05 * std::max(best_screen_g, 1e-8), 1e-6);
            const double max_root_worsen_window =
                std::max(0.05 * std::max(best_max_root_g, 1e-8), 1e-6);
            const bool energy_improved = trial_E < best_E - 1e-10;
            const bool energy_improved_without_hurting_gradient =
                energy_improved &&
                trial_screen_g <= best_screen_g + weighted_root_worsen_window &&
                trial_max_root_g <= best_max_root_g + max_root_worsen_window;
            const bool stationary_but_better_grad =
                std::abs(trial_E - best_E) <= flat_energy_window &&
                (weighted_root_gradient_reduced || max_root_gradient_reduced);
            return energy_improved_without_hurting_gradient || merit_improved || stationary_but_better_grad;
        };

        ok &= expect(!accept_candidate(-10.0000, 0.50, 0.70, -10.0002, 0.53, 0.80),
                     "root-resolved acceptance should reject energy gains that worsen the max-root gradient too much");
        ok &= expect(accept_candidate(-10.0000, 0.50, 0.70, -10.0002, 0.49, 0.69),
                     "root-resolved acceptance should allow improvements that respect both weighted and max-root gradient screens");
        ok &= expect(accept_candidate(-10.0000, 0.50, 0.70, -10.0000, 0.48, 0.69),
                     "root-resolved acceptance should keep flat-energy candidates when the root-screen gradient genuinely improves");
    }

    {
        auto late_loop_plateau = [](double prev_screen_g, double prev_max_root_g,
                                    double screen_g, double max_root_g)
        {
            auto screen_flat = [](double current, double previous)
            {
                const double window = std::max(0.05 * std::max(previous, 1e-8), 1e-8);
                return std::abs(current - previous) < window;
            };
            return screen_flat(screen_g, prev_screen_g) &&
                   screen_flat(max_root_g, prev_max_root_g);
        };

        auto late_loop_converged = [](double screen_g, double max_root_g, double tol)
        {
            return screen_g < tol && max_root_g < tol;
        };

        ok &= expect(!late_loop_plateau(1.0e-3, 2.0e-3, 9.8e-4, 3.5e-3),
                     "late SA plateau detection should stay active while the max-root gradient screen is still moving");
        ok &= expect(late_loop_plateau(1.0e-3, 2.0e-3, 9.8e-4, 2.02e-3),
                     "late SA plateau detection should only trigger when both weighted and max-root screens flatten");
        ok &= expect(!late_loop_converged(5.0e-7, 2.0e-6, 1.0e-6),
                     "late SA convergence should not treat a canceled weighted screen as converged while one root still exceeds tolerance");
        ok &= expect(late_loop_converged(5.0e-7, 8.0e-7, 1.0e-6),
                     "late SA convergence should accept the stationary point once both weighted and max-root screens satisfy tolerance");
    }

    {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(3, 3);
        G(0, 1) = 0.64;
        G(1, 0) = -0.64;
        G(1, 2) = -0.32;
        G(2, 1) = 0.32;

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(3, 3);
        Eigen::MatrixXd F_A = Eigen::MatrixXd::Zero(3, 3);
        F_A(0, 0) = -1.0;
        F_A(1, 1) = 0.6;
        F_A(2, 2) = 2.2;

        const Eigen::MatrixXd step = diagonal_preconditioned_orbital_step(
            G, F_I, F_A,
            1, 1, 1,
            0.2, 0.5, {}, false);

        ok &= expect((step + step.transpose()).norm() < 1e-12,
                     "diagonal preconditioned coupled-step correction should stay antisymmetric");
        ok &= expect(std::abs(step(0, 1) + 0.1882352941) < 1e-9,
                     "diagonal preconditioned coupled-step correction should apply the orbital denominator to the core-active pair");
        ok &= expect(std::abs(step(1, 2) - 0.0941176471) < 1e-9,
                     "diagonal preconditioned coupled-step correction should apply the orbital denominator to the active-virtual pair");
        ok &= expect(std::abs(step(0, 2)) < 1e-12,
                     "diagonal preconditioned coupled-step correction should leave inactive zero-gradient pairs untouched");
    }

    {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(3, 3);
        G(0, 1) = 0.40;
        G(1, 0) = -0.40;
        G(1, 2) = -0.24;
        G(2, 1) = 0.24;

        Eigen::VectorXd ci_residual(4);
        ci_residual << 0.5, -0.3, 0.4, -0.2;
        Eigen::VectorXd c0 = Eigen::VectorXd::Zero(4);
        c0(0) = 1.0;
        Eigen::VectorXd H_diag(4);
        H_diag << 0.0, 1.2, 2.0, 3.1;

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(3, 3);
        Eigen::MatrixXd F_A = Eigen::MatrixXd::Zero(3, 3);
        F_A(0, 0) = -0.8;
        F_A(1, 1) = 0.5;
        F_A(2, 2) = 2.0;

        const CoupledStepDirection step = diagonal_preconditioned_coupled_step(
            G, ci_residual, c0, 0.0,
            F_I, F_A, H_diag,
            1, 1, 1,
            0.2, 0.5, {}, false, 1e-4);

        const Eigen::MatrixXd orbital_only = diagonal_preconditioned_orbital_step(
            G, F_I, F_A,
            1, 1, 1,
            0.2, 0.5, {}, false);
        double max_regularization = 0.0;
        const Eigen::VectorXd ci_only = project_orthogonal(
            apply_response_diag_preconditioner(
                -ci_residual, H_diag, 0.0, 1e-4, max_regularization),
            c0);

        ok &= expect((step.orbital_step - orbital_only).norm() < 1e-12,
                     "diagonal preconditioned coupled step should reuse the orbital block preconditioner unchanged");
        ok &= expect((step.ci_step - ci_only).norm() < 1e-12,
                     "diagonal preconditioned coupled step should apply the CI block preconditioner to the response residual");
        ok &= expect(std::abs(c0.dot(step.ci_step)) < 1e-12,
                     "diagonal preconditioned coupled step should preserve the CI orthogonality gauge");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.9, 0.12,
            0.12, -0.2;
        std::vector<double> ga(16, 0.0);
        auto idx4_act = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4_act(0, 0, 0, 0)] = 0.70;
        ga[idx4_act(1, 1, 1, 1)] = 0.48;
        ga[idx4_act(0, 0, 1, 1)] = ga[idx4_act(1, 1, 0, 0)] = 0.16;
        ga[idx4_act(0, 1, 1, 0)] = ga[idx4_act(1, 0, 0, 1)] = 0.05;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, 2);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(dense_h);
        const Eigen::VectorXd c0 = eig.eigenvectors().col(0);
        const double E0 = eig.eigenvalues()(0);
        const Eigen::VectorXd H_diag = dense_h.diagonal();

        Eigen::MatrixXd orbital_gradient = Eigen::MatrixXd::Zero(4, 4);
        orbital_gradient(0, 1) = 0.24;
        orbital_gradient(1, 0) = -0.24;
        orbital_gradient(0, 2) = -0.08;
        orbital_gradient(2, 0) = 0.08;
        orbital_gradient(2, 3) = -0.18;
        orbital_gradient(3, 2) = 0.18;

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(4, 4);
        Eigen::MatrixXd F_A = Eigen::MatrixXd::Zero(4, 4);
        F_A(0, 0) = -1.1;
        F_A(1, 1) = -0.3;
        F_A(2, 2) = 0.4;
        F_A(3, 3) = 1.8;

        Eigen::MatrixXd C = Eigen::MatrixXd::Identity(4, 4);
        std::vector<double> eri_ao(256, 0.0);
        auto idx4_ao = [](int p, int q, int r, int s)
        {
            return ((p * 4 + q) * 4 + r) * 4 + s;
        };
        eri_ao[idx4_ao(1, 1, 1, 1)] = ga[idx4_act(0, 0, 0, 0)];
        eri_ao[idx4_ao(2, 2, 2, 2)] = ga[idx4_act(1, 1, 1, 1)];
        eri_ao[idx4_ao(1, 1, 2, 2)] = eri_ao[idx4_ao(2, 2, 1, 1)] = ga[idx4_act(0, 0, 1, 1)];
        eri_ao[idx4_ao(1, 2, 2, 1)] = eri_ao[idx4_ao(2, 1, 1, 2)] = ga[idx4_act(0, 1, 1, 0)];

        const ActiveIntegralCache cache = build_active_integral_cache(eri_ao, C, 1, 2, 4);
        const auto apply = [&dense_h](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_vec)
        {
            sigma_vec = dense_h * c;
        };

        const CoupledStepSolveResult result = solve_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false,
            nullptr,
            1e-8,
            8,
            1e-4);
        const CoupledStepSolveResult result_one_iter = solve_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false,
            nullptr,
            1e-8,
            1,
            1e-4);
        const CoupledStepSolveResult capped_result = solve_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            1.0e-3,
            {},
            false,
            nullptr,
            1e-8,
            8,
            1e-4);

        const Eigen::MatrixXd seed_orbital_step = diagonal_preconditioned_orbital_step(
            orbital_gradient,
            F_I,
            F_A,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false);
        const CoupledResponseBlocks seed_blocks = build_coupled_response_blocks(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            seed_orbital_step,
            F_I,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            4,
            1,
            2,
            1);
        const Eigen::MatrixXd seed_orbital_residual =
            orbital_gradient +
            hessian_action(seed_orbital_step, F_I, F_A, 1, 2, 1) +
            seed_blocks.orbital_correction;
        const double seeded_metric =
            std::max(seed_orbital_residual.cwiseAbs().maxCoeff(), seed_blocks.ci_residual.norm());
        const double final_metric = std::max(result.orbital_residual_max, result.ci_residual_norm);
        const double one_iter_metric =
            std::max(result_one_iter.orbital_residual_max, result_one_iter.ci_residual_norm);

        ok &= expect(result.iterations > 0,
                     "coupled orbital/CI solve should perform at least one block iteration on a nonzero residual");
        ok &= expect((result.orbital_step + result.orbital_step.transpose()).norm() < 1e-12,
                     "coupled orbital/CI solve should preserve the antisymmetric orbital gauge");
        ok &= expect(std::abs(c0.dot(result.ci_step)) < 1e-12,
                     "coupled orbital/CI solve should preserve CI orthogonality");
        ok &= expect(final_metric <= seeded_metric + 1e-10,
                     "coupled orbital/CI solve should not worsen the seeded coupled residual");
        ok &= expect(final_metric <= one_iter_metric + 1e-12,
                     "coupled orbital/CI solve should not worsen the coupled residual when allowed more block iterations");
        ok &= expect(capped_result.orbital_step.cwiseAbs().maxCoeff() <= 1.0e-3 + 1e-12,
                     "coupled orbital/CI solve should respect the orbital max_rot cap");
        ok &= expect(capped_result.orbital_step.topLeftCorner(1, 1).norm() < 1e-12,
                     "coupled orbital/CI solve should keep the core-core block gauge redundant");
        ok &= expect(capped_result.orbital_step.block(1, 1, 2, 2).norm() < 1e-12,
                     "coupled orbital/CI solve should keep the active-active block gauge redundant");
        ok &= expect(capped_result.orbital_step.bottomRightCorner(1, 1).norm() < 1e-12,
                     "coupled orbital/CI solve should keep the virtual-virtual block gauge redundant");
    }

    {
        constexpr int n_core = 10;
        constexpr int n_act = 2;
        constexpr int n_virt = 10;
        constexpr int nbasis = n_core + n_act + n_virt;

        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(n_act, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(n_act, n_act);
        h_eff << -0.85, 0.09,
            0.09, -0.18;
        std::vector<double> ga(16, 0.0);
        auto idx4_act = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4_act(0, 0, 0, 0)] = 0.66;
        ga[idx4_act(1, 1, 1, 1)] = 0.43;
        ga[idx4_act(0, 0, 1, 1)] = ga[idx4_act(1, 1, 0, 0)] = 0.15;
        ga[idx4_act(0, 1, 1, 0)] = ga[idx4_act(1, 0, 0, 1)] = 0.04;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, n_act, {}, nullptr, 0, 8);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, n_act);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(dense_h);
        const Eigen::VectorXd c0 = eig.eigenvectors().col(0);
        const double E0 = eig.eigenvalues()(0);
        const Eigen::VectorXd H_diag = dense_h.diagonal();

        Eigen::MatrixXd orbital_gradient = Eigen::MatrixXd::Zero(nbasis, nbasis);
        orbital_gradient(0, n_core + 0) = 0.18;
        orbital_gradient(n_core + 0, 0) = -0.18;
        orbital_gradient(4, n_core + 1) = -0.09;
        orbital_gradient(n_core + 1, 4) = 0.09;
        orbital_gradient(n_core + 1, nbasis - 1) = 0.14;
        orbital_gradient(nbasis - 1, n_core + 1) = -0.14;
        orbital_gradient(8, nbasis - 2) = -0.06;
        orbital_gradient(nbasis - 2, 8) = 0.06;

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(nbasis, nbasis);
        Eigen::MatrixXd F_A = Eigen::MatrixXd::Zero(nbasis, nbasis);
        Eigen::MatrixXd H_core = Eigen::MatrixXd::Zero(nbasis, nbasis);
        for (int p = 0; p < nbasis; ++p)
        {
            const double diag = -1.6 + 0.11 * static_cast<double>(p);
            F_A(p, p) = diag;
            H_core(p, p) = diag;
        }

        const Eigen::MatrixXd C = Eigen::MatrixXd::Identity(nbasis, nbasis);
        const Eigen::MatrixXd S = Eigen::MatrixXd::Identity(nbasis, nbasis);
        std::vector<double> eri_ao(static_cast<std::size_t>(nbasis) * nbasis * nbasis * nbasis, 0.0);
        auto idx4_ao = [nbasis](int p, int q, int r, int s)
        {
            return ((p * nbasis + q) * nbasis + r) * nbasis + s;
        };
        const int a0 = n_core + 0;
        const int a1 = n_core + 1;
        eri_ao[idx4_ao(a0, a0, a0, a0)] = ga[idx4_act(0, 0, 0, 0)];
        eri_ao[idx4_ao(a1, a1, a1, a1)] = ga[idx4_act(1, 1, 1, 1)];
        eri_ao[idx4_ao(a0, a0, a1, a1)] = eri_ao[idx4_ao(a1, a1, a0, a0)] = ga[idx4_act(0, 0, 1, 1)];
        eri_ao[idx4_ao(a0, a1, a1, a0)] = eri_ao[idx4_ao(a1, a0, a0, a1)] = ga[idx4_act(0, 1, 1, 0)];

        Eigen::MatrixXd c0_mat(c0.size(), 1);
        c0_mat.col(0) = c0;
        Eigen::VectorXd w(1);
        w(0) = 1.0;
        const Eigen::MatrixXd gamma =
            compute_1rdm(c0_mat, w, a_strs, b_strs, space.dets, n_act);
        const std::vector<double> Gamma_vec =
            compute_2rdm(c0_mat, w, a_strs, b_strs, space.dets, n_act);

        const ActiveIntegralCache cache = build_active_integral_cache(eri_ao, C, n_core, n_act, nbasis);
        const auto apply = [&dense_h](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_vec)
        {
            sigma_vec = dense_h * c;
        };
        const OrbitalHessianContext ctx{
            .C = &C,
            .S = &S,
            .H_core = &H_core,
            .eri = &eri_ao,
            .gamma = &gamma,
            .Gamma_vec = &Gamma_vec,
            .fd_step = 2e-4,
        };

        ok &= expect(non_redundant_pairs(n_core, n_act, n_virt).size() > 128,
                     "large-pair orbital test should exceed the dense Hessian-build cutoff");

        const CoupledStepSolveResult result = solve_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            nbasis,
            n_core,
            n_act,
            n_virt,
            0.2,
            0.20,
            {},
            false,
            &ctx,
            1e-7,
            6,
            1e-4);

        const Eigen::MatrixXd seed_orbital_step = diagonal_preconditioned_orbital_step(
            orbital_gradient,
            F_I,
            F_A,
            n_core,
            n_act,
            n_virt,
            0.2,
            0.20,
            {},
            false);
        const CoupledResponseBlocks seed_blocks = build_coupled_response_blocks(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            seed_orbital_step,
            F_I,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            nbasis,
            n_core,
            n_act,
            n_virt);
        const Eigen::MatrixXd seed_orbital_residual =
            orbital_gradient +
            delta_g_sa_action(seed_orbital_step, &ctx, F_I, F_A, n_core, n_act, n_virt, {}, false) +
            seed_blocks.orbital_correction;
        const double seeded_metric =
            std::max(seed_orbital_residual.cwiseAbs().maxCoeff(), seed_blocks.ci_residual.norm());
        const double final_metric = std::max(result.orbital_residual_max, result.ci_residual_norm);

        ok &= expect(result.iterations > 0,
                     "large-pair coupled orbital/CI solve should perform at least one block iteration");
        ok &= expect((result.orbital_step + result.orbital_step.transpose()).norm() < 1e-12,
                     "large-pair coupled orbital/CI solve should preserve the antisymmetric orbital gauge");
        ok &= expect(result.orbital_step.allFinite(),
                     "large-pair coupled orbital/CI solve should return a finite orbital step");
        ok &= expect(std::isfinite(result.orbital_residual_max) && std::isfinite(result.ci_residual_norm),
                     "large-pair coupled orbital/CI solve should report finite residual diagnostics");
        ok &= expect(final_metric <= seeded_metric + 1e-8,
                     "large-pair coupled orbital/CI solve should not worsen the seeded coupled residual when using the matrix-free Hessian action");
    }

    {
        std::vector<CIString> a_strs;
        std::vector<CIString> b_strs;
        build_spin_strings_unfiltered(2, 1, 1, a_strs, b_strs);

        Eigen::MatrixXd h_eff = Eigen::MatrixXd::Zero(2, 2);
        h_eff << -0.9, 0.12,
            0.12, -0.2;
        std::vector<double> ga(16, 0.0);
        auto idx4_act = [](int p, int q, int r, int s)
        {
            return ((p * 2 + q) * 2 + r) * 2 + s;
        };
        ga[idx4_act(0, 0, 0, 0)] = 0.70;
        ga[idx4_act(1, 1, 1, 1)] = 0.48;
        ga[idx4_act(0, 0, 1, 1)] = ga[idx4_act(1, 1, 0, 0)] = 0.16;
        ga[idx4_act(0, 1, 1, 0)] = ga[idx4_act(1, 0, 0, 1)] = 0.05;

        RASParams ras;
        const CIDeterminantSpace space =
            build_ci_space(a_strs, b_strs, ras, h_eff, ga, 2, {}, nullptr, 0, 8);
        const Eigen::MatrixXd dense_h =
            build_ci_hamiltonian_dense(a_strs, b_strs, space.dets, h_eff, ga, 2);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(dense_h);
        const Eigen::VectorXd c0 = eig.eigenvectors().col(0);
        const Eigen::VectorXd c1 = eig.eigenvectors().col(1);
        const double E0 = eig.eigenvalues()(0);
        const double E1 = eig.eigenvalues()(1);
        const Eigen::VectorXd H_diag = dense_h.diagonal();

        Eigen::MatrixXd orbital_gradient = Eigen::MatrixXd::Zero(4, 4);
        orbital_gradient(0, 1) = 0.24;
        orbital_gradient(1, 0) = -0.24;
        orbital_gradient(0, 2) = -0.08;
        orbital_gradient(2, 0) = 0.08;
        orbital_gradient(2, 3) = -0.18;
        orbital_gradient(3, 2) = 0.18;

        Eigen::MatrixXd F_I = Eigen::MatrixXd::Zero(4, 4);
        Eigen::MatrixXd F_A = Eigen::MatrixXd::Zero(4, 4);
        F_A(0, 0) = -1.1;
        F_A(1, 1) = -0.3;
        F_A(2, 2) = 0.4;
        F_A(3, 3) = 1.8;

        Eigen::MatrixXd C = Eigen::MatrixXd::Identity(4, 4);
        std::vector<double> eri_ao(256, 0.0);
        auto idx4_ao = [](int p, int q, int r, int s)
        {
            return ((p * 4 + q) * 4 + r) * 4 + s;
        };
        eri_ao[idx4_ao(1, 1, 1, 1)] = ga[idx4_act(0, 0, 0, 0)];
        eri_ao[idx4_ao(2, 2, 2, 2)] = ga[idx4_act(1, 1, 1, 1)];
        eri_ao[idx4_ao(1, 1, 2, 2)] = eri_ao[idx4_ao(2, 2, 1, 1)] = ga[idx4_act(0, 0, 1, 1)];
        eri_ao[idx4_ao(1, 2, 2, 1)] = eri_ao[idx4_ao(2, 1, 1, 2)] = ga[idx4_act(0, 1, 1, 0)];

        const ActiveIntegralCache cache = build_active_integral_cache(eri_ao, C, 1, 2, 4);
        const auto apply = [&dense_h](const Eigen::VectorXd &c, Eigen::VectorXd &sigma_vec)
        {
            sigma_vec = dense_h * c;
        };

        std::vector<StateAveragedCoupledRoot> sa_roots = {
            {0.6, c0, E0},
            {0.4, c1, E1},
        };

        const Eigen::MatrixXd seed_orbital_step = diagonal_preconditioned_orbital_step(
            orbital_gradient,
            F_I,
            F_A,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false);
        Eigen::MatrixXd seeded_orbital_correction = Eigen::MatrixXd::Zero(4, 4);
        std::vector<Eigen::VectorXd> seeded_ci_residuals;
        seeded_ci_residuals.reserve(sa_roots.size());
        for (const auto &root : sa_roots)
        {
            const CoupledResponseBlocks blocks = build_coupled_response_blocks(
                ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
                seed_orbital_step,
                F_I,
                h_eff,
                ga,
                space,
                a_strs,
                b_strs,
                space.dets,
                cache,
                apply,
                root.ci_vector,
                root.ci_energy,
                H_diag,
                4,
                1,
                2,
                1);
            seeded_orbital_correction.noalias() += root.weight * blocks.orbital_correction;
            seeded_ci_residuals.push_back(blocks.ci_residual);
        }
        const Eigen::MatrixXd seed_orbital_residual =
            orbital_gradient +
            hessian_action(seed_orbital_step, F_I, F_A, 1, 2, 1) +
            seeded_orbital_correction;
        double seeded_metric = seed_orbital_residual.cwiseAbs().maxCoeff();
        for (const auto &residual : seeded_ci_residuals)
            seeded_metric = std::max(seeded_metric, residual.norm());

        const SACoupledStepSolveResult sa_result = solve_sa_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            sa_roots,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false,
            nullptr,
            1e-8,
            8,
            1e-4);

        const double final_metric =
            std::max(sa_result.orbital_residual_max, sa_result.max_ci_residual_norm);

        ok &= expect(sa_result.orbital_step.size() > 0,
                     "shared SA coupled solve should return an orbital step");
        ok &= expect((sa_result.orbital_step + sa_result.orbital_step.transpose()).norm() < 1e-12,
                     "shared SA coupled solve should preserve the antisymmetric orbital gauge");
        ok &= expect(sa_result.ci_steps.size() == sa_roots.size(),
                     "shared SA coupled solve should return one CI correction per root");
        for (std::size_t i = 0; i < sa_roots.size(); ++i)
        {
            ok &= expect(std::abs(sa_roots[i].ci_vector.dot(sa_result.ci_steps[i])) < 1e-12,
                         "shared SA coupled solve should preserve CI orthogonality to each reference vector");
        }
        ok &= expect(final_metric <= seeded_metric + 1e-10,
                     "shared SA coupled solve should not worsen the seeded coupled residual");

        const std::vector<StateAveragedCoupledRoot> single_root = {
            {1.0, c0, E0},
        };
        const SACoupledStepSolveResult sa_single = solve_sa_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            single_root,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false,
            nullptr,
            1e-8,
            8,
            1e-4);
        const CoupledStepSolveResult legacy_single = solve_coupled_orbital_ci_step(
            ResponseRHSMode::ExactActiveSpaceOrbitalDerivative,
            orbital_gradient,
            F_I,
            F_A,
            h_eff,
            ga,
            space,
            a_strs,
            b_strs,
            space.dets,
            cache,
            apply,
            c0,
            E0,
            H_diag,
            4,
            1,
            2,
            1,
            0.2,
            0.20,
            {},
            false,
            nullptr,
            1e-8,
            8,
            1e-4);

        ok &= expect(sa_single.ci_steps.size() == 1,
                     "single-root shared SA solve should return exactly one CI step");
        ok &= expect((sa_single.orbital_step - legacy_single.orbital_step).norm() < 1e-12,
                     "single-root shared SA solve should match the existing single-root orbital step");
        ok &= expect((sa_single.ci_steps.front() - legacy_single.ci_step).norm() < 1e-12,
                     "single-root shared SA solve should match the existing single-root CI step");
        ok &= expect(std::abs(single_root.front().ci_vector.dot(sa_single.ci_steps.front())) < 1e-12,
                     "single-root shared SA solve should keep the CI step orthogonal to the reference vector");
    }

    // Spin-squared <S^2> expectation values (P1-03): compare direct determinant-space
    // S_+ |Psi> norm against the spin-free 2-RDM identity across pure singlets,
    // triplets, a broken-symmetry determinant, and a (4e,4o) CAS space.
    {
        std::vector<CIString> a2, b2;
        build_spin_strings_unfiltered(2, 1, 1, a2, b2);
        RASParams ras2;
        const auto dets2 = build_ci_determinant_list(a2, b2, ras2, {}, nullptr, 0);
        // Basis order: |0a,0b>, |0a,1b>, |1a,0b>, |1a,1b>.
        ok &= expect(dets2.size() == 4, "2-orbital M_S=0 space must have 4 determinants");

        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        Eigen::VectorXd closed_singlet(4);
        closed_singlet << 1.0, 0.0, 0.0, 0.0;
        Eigen::VectorXd open_singlet(4);
        open_singlet << 0.0, inv_sqrt2, inv_sqrt2, 0.0;
        Eigen::VectorXd open_triplet(4);
        open_triplet << 0.0, inv_sqrt2, -inv_sqrt2, 0.0;
        Eigen::VectorXd broken_det(4);
        broken_det << 0.0, 1.0, 0.0, 0.0;

        const auto check_s2 = [&](const Eigen::VectorXd &v,
                                  const std::vector<CIString> &as,
                                  const std::vector<CIString> &bs,
                                  const std::vector<std::pair<int, int>> &ds,
                                  int n_act,
                                  int n_elec,
                                  double expected_s2,
                                  const char *label)
        {
            const double s2_direct = compute_spin_squared(v, as, bs, ds, n_act);
            const Eigen::MatrixXd mat = v;
            const Eigen::VectorXd w = Eigen::VectorXd::Ones(1);
            const auto g2 = compute_2rdm(mat, w, as, bs, ds, n_act);
            const double s2_rdm = compute_spin_squared_from_2rdm(g2, n_act, n_elec);
            ok &= expect(std::abs(s2_direct - expected_s2) < 1e-12,
                         std::string(label) + ": direct <S^2> mismatch");
            ok &= expect(std::abs(s2_rdm - expected_s2) < 1e-12,
                         std::string(label) + ": 2-RDM <S^2> mismatch");
            ok &= expect(std::abs(s2_direct - s2_rdm) < 1e-12,
                         std::string(label) + ": direct vs 2-RDM <S^2> mismatch");
        };

        check_s2(closed_singlet, a2, b2, dets2, 2, 2, 0.0, "2e2o closed singlet");
        check_s2(open_singlet, a2, b2, dets2, 2, 2, 0.0, "2e2o open-shell singlet");
        check_s2(open_triplet, a2, b2, dets2, 2, 2, 2.0, "2e2o open-shell triplet");
        // A single opposite-spin determinant is an equal mixture of S=0 and S=1: <S^2>=1.
        check_s2(broken_det, a2, b2, dets2, 2, 2, 1.0, "2e2o single broken-symmetry det");

        // High-spin M_S=1 triplet (2 alpha, 0 beta).
        std::vector<CIString> a2_hs, b2_hs;
        build_spin_strings_unfiltered(2, 2, 0, a2_hs, b2_hs);
        const auto dets2_hs = build_ci_determinant_list(a2_hs, b2_hs, ras2, {}, nullptr, 0);
        Eigen::VectorXd high_spin_triplet = Eigen::VectorXd::Ones(1);
        check_s2(high_spin_triplet, a2_hs, b2_hs, dets2_hs, 2, 2, 2.0, "2e2o M_S=1 triplet");

        // 4-electron, 4-orbital CI eigenstates: random symmetric H gives spin eigenstates.
        std::vector<CIString> a4, b4;
        build_spin_strings_unfiltered(4, 2, 2, a4, b4);
        RASParams ras4;
        const auto dets4 = build_ci_determinant_list(a4, b4, ras4, {}, nullptr, 0);
        Eigen::MatrixXd h4 = Eigen::MatrixXd::Zero(4, 4);
        for (int p = 0; p < 4; ++p)
        {
            h4(p, p) = -0.8 + 0.35 * p;
            if (p + 1 < 4)
                h4(p, p + 1) = h4(p + 1, p) = -0.15;
        }
        std::vector<double> ga4(4 * 4 * 4 * 4, 0.0);
        auto idx4_loc = [](int p, int q, int r, int s)
        {
            return ((p * 4 + q) * 4 + r) * 4 + s;
        };
        for (int p = 0; p < 4; ++p)
            ga4[idx4_loc(p, p, p, p)] = 0.6;
        for (int p = 0; p < 4; ++p)
            for (int q = 0; q < 4; ++q)
                if (p != q)
                {
                    ga4[idx4_loc(p, p, q, q)] = 0.25;
                    ga4[idx4_loc(p, q, q, p)] = 0.08;
                }
        const auto ci_space4 = build_ci_space(a4, b4, ras4, h4, ga4, 4, {}, nullptr, 0, 500);
        const auto ci4 = solve_ci(ci_space4, a4, b4, h4, ga4, 4, 4);
        for (int r = 0; r < 4; ++r)
        {
            const Eigen::VectorXd v = ci4.vectors.col(r);
            const double s2_d = compute_spin_squared(v, a4, b4, dets4, 4);
            const Eigen::MatrixXd mat = v;
            const auto g2 = compute_2rdm(mat, Eigen::VectorXd::Ones(1), a4, b4, dets4, 4);
            const double s2_r = compute_spin_squared_from_2rdm(g2, 4, 4);
            ok &= expect(std::abs(s2_d - s2_r) < 1e-11,
                         "4e4o eigenstate direct vs 2-RDM <S^2> mismatch");
            // Spin-free H eigenstates must have integer S(S+1) in {0, 2, 6}.
            const double nearest = std::min({std::abs(s2_d - 0.0), std::abs(s2_d - 2.0), std::abs(s2_d - 6.0)});
            ok &= expect(nearest < 1e-9, "4e4o eigenstate <S^2> must be pure S(S+1)");
        }
    }

    return ok ? 0 : 1;
}
