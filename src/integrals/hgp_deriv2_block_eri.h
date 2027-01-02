// hgp_deriv2_block_eri.h — second nuclear derivatives of a whole shell quartet
// from one primitive pass (docs/ANALYTIC_HESSIAN.md step 6b).
//
// The first-derivative block kernel (hgp_deriv_block_eri.h) one order up.
// Differentiating a Cartesian Gaussian raises or lowers one index,
//   D_q φ_e = 2ζ φ_{e+q} − e_q φ_{e−q},
// so a second derivative is, on one centre,
//   D_p D_q φ_e = 4ζ² φ_{e+p+q} − 2ζ(e_p + δ_pq) φ_{e+q−p}
//                 − 2ζ e_q φ_{e+p−q} + e_q (e_p − δ_pq) φ_{e−p−q},
// and on two centres s ≠ t
//   D^s_p D^t_q = 4ζ_s ζ_t (s+p, t+q) − 2ζ_s e_{t,q} (s+p, t−q)
//                 − 2ζ_t e_{s,p} (s−p, t+q) + e_{s,p} e_{t,q} (s−p, t−q).
// Every term is a monomial of degree ≤ 2 in the exponents times an integer
// factor of the component. So one VRR pass to (L_AB+2 | L_CD+2) contracted ten
// ways (weights 1, 2α, 2β, 2γ, 4α², 4β², 4γ², 4αβ, 4αγ, 4βγ, α β γ the A, B,
// C exponents) and one HRR per shifted shell quartet give every component's
// second derivatives with respect to A, B and C. D follows from translational
// invariance, ∂_D = −(∂_A + ∂_B + ∂_C), in the caller.
//
// The weights multiply the unraised pair's coefficients, so the component
// norm of the unraised function applies (docs/GRADIENT_INTEGRAL_PERFORMANCE.md,
// invariant 8). Coulomb only, unless allow_attenuated (the range-separated
// KS Hessian): erf and erfc as in hgp_block::kernel_passes, the derivative
// formulas being kernel-independent.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "hgp_block_eri.h"

namespace HartreeFock::Integrals
{
    struct HgpDeriv2BlockKernel
    {
        bool allow_attenuated = false; // erf/erfc kernels

        bool covers(int total_l, HartreeFock::ERIKernel k) const noexcept
        {
            return k == HartreeFock::ERIKernel::Coulomb && total_l + 4 <= 4 * MAX_L;
        }

        bool prepare(const BlockEriRequest &r)
        {
            using hgp_block::n_upto;
            const int LA = r.L[0], LB = r.L[1], LC = r.L[2], LD = r.L[3];
            const int LAB = LA + LB, LCD = LC + LD;
            const hgp_block::KernelPasses kp = hgp_block::kernel_passes(r.kernel, r.omega, allow_attenuated);
            if (!r.ab || !r.cd || kp.n == 0 || LAB + LCD + 4 > 4 * MAX_L ||
                LAB + 2 > hgp_block::kMaxL || LCD + 2 > hgp_block::kMaxL)
                return false;
            req_ = &r;

            // Primitive pass over the doubly raised grid capped at total L <= LAB+LCD+2
            // (a second derivative raises total L by at most 2, saving 2 Boys orders
            // and the dead upper triangle ce.L + cf.L > LAB + LCD + 2).
            const int maxL = LAB + LCD + 2;
            const int Ne = n_upto(LAB + 2), Nf = n_upto(LCD + 2), Md = maxL + 1;
            const std::size_t nacc = static_cast<std::size_t>(Ne) * Nf;
            const auto &T = hgp_block::table();
            for (auto &a : acc_)
            {
                grow_to(a, nacc);
                std::fill_n(a.begin(), nacc, 0.0);
            }
            const auto &P = r.ab->primitive_pairs, &Q = r.cd->primitive_pairs;
            const std::size_t K = P.size() * Q.size();
            const auto pass = [&]<int B>()
            {
                grow_to(VL_, nacc * Md * B);
                const PrimitivePair *pa[B], *pc[B];
                double w[kAcc][B];
                for (std::size_t k0 = 0; k0 < K; k0 += B)
                {
                    for (int l = 0; l < B; ++l)
                    {
                        // A padding lane repeats a valid quartet at weight 0.
                        const bool real = k0 + l < K;
                        const std::size_t k = real ? k0 + l : k0;
                        pa[l] = &P[k / Q.size()];
                        pc[l] = &Q[k % Q.size()];
                        const double c = real ? pa[l]->coeff_product * pc[l]->coeff_product : 0.0;
                        const double a = pa[l]->alpha, b = pa[l]->beta, g = pc[l]->alpha;
                        w[0][l] = c;
                        w[1][l] = 2.0 * a * c, w[2][l] = 2.0 * b * c, w[3][l] = 2.0 * g * c;
                        w[4][l] = 4.0 * a * a * c, w[5][l] = 4.0 * b * b * c, w[6][l] = 4.0 * g * g * c;
                        w[7][l] = 4.0 * a * b * c, w[8][l] = 4.0 * a * g * c, w[9][l] = 4.0 * b * g * c;
                    }
                    for (int ip = 0; ip < kp.n; ++ip)
                    {
                        hgp_block::vrr_lanes<B>(pa, pc, LAB + 2, LCD + 2, VL_.data(), kp.omega[ip], maxL);
                        for (int e = 0; e < Ne; ++e)
                        {
                            const int f_cap = n_upto(std::min(LCD + 2, maxL - T[e].L));
                            const std::size_t row = static_cast<std::size_t>(e) * Nf;
                            for (int f = 0; f < f_cap; ++f)
                            {
                                const std::size_t ef = row + static_cast<std::size_t>(f);
                                const double *x = &VL_[ef * Md * B];
                                for (int s = 0; s < kAcc; ++s)
                                {
                                    double sum = 0.0;
                                    for (int l = 0; l < B; ++l)
                                        sum += w[s][l] * x[l];
                                    acc_[s][ef] += kp.sign[ip] * sum;
                                }
                            }
                        }
                    }
                }
            };
            if (K >= hgp_block::kMinLaneK)
                pass.template operator()<hgp_block::kLanes>();
            else
                pass.template operator()<1>();

            // Every shifted shell quartet the formulas read, each from its
            // accumulator. A shift below L = 0 has a zero coefficient.
            const int L4[3] = {LA, LB, LC};
            for (int s = 0; s < 3; ++s)
            {
                make(same_[s][0], 4 + s, shift_of(s, +2));
                make(same_[s][1], 1 + s, shift_of(s, 0));
                if (L4[s] >= 2)
                    make(same_[s][2], 0, shift_of(s, -2));
            }
            for (int pr = 0; pr < 3; ++pr)
            {
                const int s = kPair[pr][0], t = kPair[pr][1];
                make(cross_[pr][0], 7 + pr, shift_of(s, +1, t, +1));
                if (L4[t] >= 1)
                    make(cross_[pr][1], 1 + s, shift_of(s, +1, t, -1));
                if (L4[s] >= 1)
                    make(cross_[pr][2], 1 + t, shift_of(s, -1, t, +1));
                if (L4[s] >= 1 && L4[t] >= 1)
                    make(cross_[pr][3], 0, shift_of(s, -1, t, -1));
            }
            return true;
        }

        // ∂²(ca cb|cc cd) / ∂(centre s, axis p) ∂(centre t, axis q) at
        // out[9 (3s + p) + 3t + q], s, t ∈ {A, B, C}; symmetric.
        void deriv2(std::size_t ca, std::size_t cb, std::size_t cc, std::size_t cd,
                    std::array<double, 81> &out) const
        {
            const BlockEriRequest &r = *req_;
            const std::size_t c[4] = {ca, cb, cc, cd};
            std::array<int, 3> e[4];
            for (int s = 0; s < 4; ++s)
            {
                const auto &v = r.views[s][c[s]]->_cartesian;
                e[s] = {v[0], v[1], v[2]};
            }
            const double *nr = r.norm_ratio;
            const double scale = nr[r.views[0][ca]->_index] * nr[r.views[1][cb]->_index] *
                                 nr[r.views[2][cc]->_index] * nr[r.views[3][cd]->_index];
            // Value of the component e with centre s moved by ds (axis p) and
            // centre t by dt (axis q), read from block b.
            const auto at = [&](const Block &b, int s, int p, int ds, int t, int q, int dt)
            {
                std::array<int, 3> f[4] = {e[0], e[1], e[2], e[3]};
                f[s][p] += ds;
                f[t][q] += dt;
                return b.data[b.offset(f)];
            };
            for (int s = 0; s < 3; ++s)
                for (int p = 0; p < 3; ++p)
                    for (int q = p; q < 3; ++q)
                    {
                        const int ep = e[s][p], eq = e[s][q], dpq = p == q ? 1 : 0;
                        double d = at(same_[s][0], s, p, +1, s, q, +1);
                        if (ep + dpq > 0) // e + q − p exists iff (e + q)_p ≥ 1
                            d -= (ep + dpq) * at(same_[s][1], s, q, +1, s, p, -1);
                        if (eq > 0)
                            d -= eq * at(same_[s][1], s, p, +1, s, q, -1);
                        if (eq > 0 && ep - dpq > 0)
                            d += eq * (ep - dpq) * at(same_[s][2], s, p, -1, s, q, -1);
                        out[9 * (3 * s + p) + 3 * s + q] = scale * d;
                        out[9 * (3 * s + q) + 3 * s + p] = scale * d;
                    }
            for (int pr = 0; pr < 3; ++pr)
            {
                const int s = kPair[pr][0], t = kPair[pr][1];
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q)
                    {
                        const int esp = e[s][p], etq = e[t][q];
                        double d = at(cross_[pr][0], s, p, +1, t, q, +1);
                        if (etq > 0)
                            d -= etq * at(cross_[pr][1], s, p, +1, t, q, -1);
                        if (esp > 0)
                            d -= esp * at(cross_[pr][2], s, p, -1, t, q, +1);
                        if (esp > 0 && etq > 0)
                            d += esp * etq * at(cross_[pr][3], s, p, -1, t, q, -1);
                        out[9 * (3 * s + p) + 3 * t + q] = scale * d;
                        out[9 * (3 * t + q) + 3 * s + p] = scale * d;
                    }
            }
        }

    private:
        static constexpr int kAcc = 10; // 1, 2α, 2β, 2γ, 4α², 4β², 4γ², 4αβ, 4αγ, 4βγ
        static constexpr int kPair[3][2] = {{0, 1}, {0, 2}, {1, 2}};

        // One shifted shell quartet: its L per shell and all its components.
        struct Block
        {
            int L[4] = {};
            std::vector<double> data;
            std::size_t offset(const std::array<int, 3> (&f)[4]) const
            {
                using hgp_block::n_upto;
                std::size_t pos = 0;
                for (int t = 0; t < 4; ++t)
                {
                    const std::size_t n = static_cast<std::size_t>(n_upto(L[t]) - n_upto(L[t] - 1));
                    pos = pos * n +
                          static_cast<std::size_t>(hgp_block::index(f[t][0], f[t][1], f[t][2]) - n_upto(L[t] - 1));
                }
                return pos;
            }
        };

        std::array<int, 4> shift_of(int s, int ds, int t = 0, int dt = 0) const
        {
            std::array<int, 4> L = {req_->L[0], req_->L[1], req_->L[2], req_->L[3]};
            L[s] += ds;
            L[t] += dt;
            return L;
        }

        // Every component of shell quartet L into b, via HRR from acc_[a].
        void make(Block &b, int a, const std::array<int, 4> &L)
        {
            using hgp_block::n_upto;
            std::size_t n[4];
            for (int s = 0; s < 4; ++s)
            {
                b.L[s] = L[s];
                n[s] = static_cast<std::size_t>(n_upto(L[s]) - n_upto(L[s] - 1));
                ci_[s].resize(n[s]);
                for (std::size_t c = 0; c < n[s]; ++c)
                    ci_[s][c] = n_upto(L[s] - 1) + static_cast<int>(c);
            }
            const int *const idx[4] = {ci_[0].data(), ci_[1].data(), ci_[2].data(), ci_[3].data()};
            grow_to(b.data, n[0] * n[1] * n[2] * n[3]);
            hgp_block::hrr(acc_[a].data(), hgp_block::n_upto(req_->L[2] + req_->L[3] + 2), L[0], L[1], L[2], L[3],
                           req_->ab->R, req_->cd->R, idx, n, H_, K_, b.data.data());
        }

        const BlockEriRequest *req_ = nullptr;
        // Scratch, reused across prepare() calls; one kernel per thread.
        std::vector<double> VL_, H_, K_;
        std::vector<double> acc_[kAcc];
        Block same_[3][3];  // per centre: +2 (ζ²), 0 (ζ), −2 (1)
        Block cross_[3][4]; // per centre pair: (+,+) ζζ', (+,−) ζ, (−,+) ζ', (−,−) 1
        std::vector<int> ci_[4];
    };
}
