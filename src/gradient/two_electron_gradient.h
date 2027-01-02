// two_electron_gradient.h — the two-electron part of an analytic gradient,
// shared by every SCF reference (gradient.cpp) and the MP2 gradients
// (mp2_gradient.cpp). The caller supplies only Γ through gamma_fn; the result
// is ¼ Σ over ordered AO quartets of Γ(p,q,r,s) d(pq|rs)/dR
// (docs/GRADIENT_INTEGRAL_PERFORMANCE.md).
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/mpi_env.h"
#include "base/types.h"
#include "gradient/gradient.h"
#include "integrals/auto_deriv_block_eri.h"
#include "integrals/fused_fock.h"

namespace HartreeFock::Gradient
{
    // The bra AO pairs (i <= j) one call covers, by their first AO: entry i says
    // whether this call takes them. For a caller that builds Γ for a few bra
    // shells at a time and splits them over MPI ranks itself: it then also sums
    // the gradient over ranks. Whole shells only. Null (the default) takes every
    // bra pair, split over ranks and summed here.
    using BraSubset = std::vector<char>;

    namespace detail
    {
        using HartreeFock::Gradient::compute_eri_deriv_dispatch;

        // Shell index -> atom index (shell centre within 1e-5 Bohr of the atom).
        std::expected<std::vector<int>, std::string> build_shell_atom_map(const HartreeFock::Calculator &calc);

        // Cartesian AO index -> atom index, through build_shell_atom_map.
        std::expected<std::vector<int>, std::string> build_ao_atom_map(const HartreeFock::Calculator &calc);

        // Q(i, j) = sqrt|(ij|ij)| for every AO pair in shell_pairs.
        Eigen::MatrixXd build_pair_schwarz_table(const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                                 std::size_t nbasis);

        // Γ summed over the (ij)/(kl) index swaps of one quartet. Every swap sends
        // each centre's derivative to that centre's own atom, so the swaps differ only
        // in their Γ weight and can share one dI.
        template <typename GammaFn>
        inline double pair_permuted_gamma(
            const GammaFn &gamma_fn,
            std::size_t ii,
            std::size_t jj,
            std::size_t kk,
            std::size_t ll)
        {
            double gamma = gamma_fn(ii, jj, kk, ll);
            if (kk != ll)
                gamma += gamma_fn(ii, jj, ll, kk);
            if (ii != jj)
                gamma += gamma_fn(jj, ii, kk, ll);
            if (ii != jj && kk != ll)
                gamma += gamma_fn(jj, ii, ll, kk);
            return gamma;
        }

        // The callback the loops take: Γ of the unordered quartet (ij|kl), i <= j and
        // k <= l, summed over its distinct index permutations. This one makes it
        // from an elementwise Γ.
        template <typename GammaFn>
        auto folded_gamma(const GammaFn &gamma_fn)
        {
            return [&gamma_fn](std::size_t i, std::size_t j, std::size_t k, std::size_t l)
            {
                double gamma = pair_permuted_gamma(gamma_fn, i, j, k, l);
                if (i != k || j != l)
                    gamma += pair_permuted_gamma(gamma_fn, k, l, i, j);
                return gamma;
            };
        }

        // The bra units this call works on, out of n: the subset's, or this rank's
        // round-robin share. All of them, in order, in a serial run.
        template <typename FirstAo>
        std::vector<std::size_t> owned_bra_units(std::size_t n, const BraSubset *subset, const FirstAo &first_ao)
        {
            const HartreeFock::Mpi::Stripe stripe;
            std::vector<std::size_t> owned;
            for (std::size_t u = 0; u < n; ++u)
                if (subset ? (*subset)[first_ao(u)] != 0 : stripe.owns(u))
                    owned.push_back(u);
            return owned;
        }

        // Adds the bins in bin order, summed over ranks when this loop split the bra
        // units itself. grad may already hold other terms, so only the bins are reduced.
        inline void add_gradient_bins(Eigen::MatrixXd &grad, const std::vector<Eigen::MatrixXd> &partial,
                                      const BraSubset *subset)
        {
            if (subset || !HartreeFock::Mpi::distributed())
            {
                for (const auto &g : partial)
                    grad += g;
                return;
            }
            Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(grad.rows(), 3);
            for (const auto &g : partial)
                sum += g;
            HartreeFock::Mpi::allreduce_inplace(sum.data(), static_cast<std::size_t>(sum.size()));
            grad += sum;
        }

        // One quartet's contribution: each centre's derivative goes to its own atom.
        inline void add_quartet_gradient(Eigen::MatrixXd &g, double gamma, const std::array<double, 12> &dI,
                                         int atom_A, int atom_B, int atom_C, int atom_D)
        {
            const double fac = 0.25 * gamma;
            for (int c = 0; c < 3; ++c)
            {
                g(atom_A, c) += fac * dI[c];
                g(atom_B, c) += fac * dI[3 + c];
                g(atom_C, c) += fac * dI[6 + c];
                g(atom_D, c) += fac * dI[9 + c];
            }
        }

        // Bra units (AO pairs, or shell-group pairs) are dealt into kBins fixed bins
        // (unit mod kBins), dynamically scheduled; each bin owns a gradient partial and
        // the partials are summed in bin order, so the result does not depend on the
        // thread count.
        inline constexpr int kGradientBins = 64;

        // The 2e gradient by shell quartet (docs/GRADIENT_INTEGRAL_PERFORMANCE.md,
        // G3): each block's derivatives come from one primitive pass of the Auto
        // derivative chain, and blocks it declines fall back to the per-component
        // derivative. Visits exactly the AO quartets of the AO loop below: shell-group
        // pairs Q >= P, within a group i <= j, and in a diagonal block (P == Q) each
        // unordered pair of AO pairs once.
        // Optional shell-quartet-level density bound for screening entire (P, Q)
        // shell-quartet blocks before entering the (ca, cb, cc, cd) component loop.
        // Bounds |folded(i, j, k, l)| over all 8 index permutations of
        //   coulomb_scale * Pt(i,j)*Pt(k,l) - exchange_scale * [Pa(i,k)*Pa(j,l) (+ Pb(i,k)*Pb(j,l))]
        // where Pt/Pa/Pb are symmetric Cartesian density matrices.
        struct BlockDensityBound
        {
            const Eigen::MatrixXd *Pt = nullptr;
            const Eigen::MatrixXd *Pa = nullptr;
            const Eigen::MatrixXd *Pb = nullptr;
            double coulomb_scale = 0.0;
            double exchange_scale = 0.0;
        };

        template <typename GammaFn>
        void accumulate_block_eri_gradient(
            const HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &shell_atom,
            const std::vector<int> &bf_shell,
            const Eigen::MatrixXd &schwarz_q,
            Eigen::MatrixXd &grad,
            const GammaFn &folded,
            HartreeFock::ERIKernel eri_kernel,
            double omega,
            const BraSubset *subset,
            const BlockDensityBound *density_bound = nullptr)
        {
            using HartreeFock::Integrals::BlockEriRequest;
            const std::size_t nb = calc._shells.nbasis();
            const double tol_eri = calc._integral._tol_eri;

            std::vector<const HartreeFock::ContractedView *> views;
            const auto groups = HartreeFock::Integrals::fused_shell_groups(shell_pairs, nb, views);
            const std::size_t ng = groups.size();

            // First-component pairs feed the kernel, whose outputs are rescaled by each
            // component's norm relative to the first (exactly 1 for s and p).
            std::vector<const HartreeFock::ShellPair *> pair_of(nb * nb, nullptr);
            for (const auto &sp : shell_pairs)
                pair_of[sp.A._index * nb + sp.B._index] = &sp;
            std::vector<int> group_L(ng), group_atom(ng);
            std::vector<double> norm_ratio(nb, 1.0);
            for (std::size_t g = 0; g < ng; ++g)
            {
                const auto &first = *views[groups[g].first_ao];
                group_L[g] = first._cartesian[0] + first._cartesian[1] + first._cartesian[2];
                group_atom[g] = shell_atom[bf_shell[groups[g].first_ao]];
                for (std::size_t c = 0; c < groups[g].n_components; ++c)
                    norm_ratio[groups[g].first_ao + c] =
                        views[groups[g].first_ao + c]->_component_norm / first._component_norm;
            }

            struct GroupPair
            {
                std::size_t a, b;
                double qmax;
            };
            std::vector<GroupPair> gpairs;
            for (std::size_t a = 0; a < ng; ++a)
                for (std::size_t b = a; b < ng; ++b)
                {
                    const auto &ga = groups[a], &gb = groups[b];
                    const double q = schwarz_q.block(ga.first_ao, gb.first_ao, ga.n_components, gb.n_components)
                                         .maxCoeff();
                    gpairs.push_back({a, b, q});
                }
            const std::size_t ngp = gpairs.size();
            const auto owned = owned_bra_units(ngp, subset, [&](std::size_t P) { return groups[gpairs[P].a].first_ao; });

            const double coulomb_coeff =
                (density_bound && density_bound->Pt) ? 8.0 * std::abs(density_bound->coulomb_scale) : 0.0;
            const double exchange_coeff =
                (density_bound && density_bound->Pa) ? 4.0 * std::abs(density_bound->exchange_scale) : 0.0;
            const bool has_density_bound = (coulomb_coeff > 0.0 || exchange_coeff > 0.0);
            Eigen::MatrixXd Mt_block, Ma_block, Mb_block;
            const Eigen::MatrixXd *Ma_ptr = nullptr;
            const Eigen::MatrixXd *Mb_ptr = nullptr;
            if (has_density_bound)
            {
                auto build_block_max = [&](const Eigen::MatrixXd &M)
                {
                    Eigen::MatrixXd B(ng, ng);
                    for (std::size_t a = 0; a < ng; ++a)
                    {
                        const auto &ga = groups[a];
                        for (std::size_t b = a; b < ng; ++b)
                        {
                            const auto &gb = groups[b];
                            const double v = M.block(ga.first_ao, gb.first_ao, ga.n_components, gb.n_components)
                                                 .cwiseAbs()
                                                 .maxCoeff();
                            B(a, b) = v;
                            B(b, a) = v;
                        }
                    }
                    return B;
                };
                if (coulomb_coeff > 0.0)
                    Mt_block = build_block_max(*density_bound->Pt);
                if (exchange_coeff > 0.0)
                {
                    if (coulomb_coeff > 0.0 && density_bound->Pa == density_bound->Pt)
                        Ma_ptr = &Mt_block;
                    else
                    {
                        Ma_block = build_block_max(*density_bound->Pa);
                        Ma_ptr = &Ma_block;
                    }
                    if (density_bound->Pb)
                    {
                        Mb_block = build_block_max(*density_bound->Pb);
                        Mb_ptr = &Mb_block;
                    }
                }
            }

            std::vector<Eigen::MatrixXd> partial(kGradientBins, Eigen::MatrixXd::Zero(grad.rows(), 3));
        #pragma omp parallel
            {
                auto kernel = HartreeFock::Integrals::auto_deriv_kernel();
                BlockEriRequest r;
                r.norm_ratio = norm_ratio.data();
                r.kernel = eri_kernel;
                r.omega = omega;
                std::array<double, 12> dI{};

        #pragma omp for schedule(dynamic, 1)
                for (int bin = 0; bin < kGradientBins; ++bin)
                {
                    Eigen::MatrixXd &g = partial[bin];
                    for (std::size_t u = bin; u < owned.size(); u += kGradientBins)
                        for (std::size_t P = owned[u], Q = P; Q < ngp; ++Q)
                        {
                            const double qmax_prod = gpairs[P].qmax * gpairs[Q].qmax;
                            if (qmax_prod < tol_eri)
                                continue;
                            const std::size_t s4[4] = {gpairs[P].a, gpairs[P].b, gpairs[Q].a, gpairs[Q].b};
                            // Exact translational invariance: 1-center quartets have identically zero gradient.
                            if (group_atom[s4[0]] == group_atom[s4[1]] &&
                                group_atom[s4[0]] == group_atom[s4[2]] &&
                                group_atom[s4[0]] == group_atom[s4[3]])
                                continue;
                            if (has_density_bound)
                            {
                                double gmax = 0.0;
                                if (coulomb_coeff > 0.0)
                                    gmax += coulomb_coeff * Mt_block(s4[0], s4[1]) * Mt_block(s4[2], s4[3]);
                                if (exchange_coeff > 0.0)
                                {
                                    gmax += exchange_coeff * ((*Ma_ptr)(s4[0], s4[2]) * (*Ma_ptr)(s4[1], s4[3]) +
                                                              (*Ma_ptr)(s4[0], s4[3]) * (*Ma_ptr)(s4[1], s4[2]));
                                    if (Mb_ptr)
                                        gmax += exchange_coeff * ((*Mb_ptr)(s4[0], s4[2]) * (*Mb_ptr)(s4[1], s4[3]) +
                                                                  (*Mb_ptr)(s4[0], s4[3]) * (*Mb_ptr)(s4[1], s4[2]));
                                }
                                if (gmax < 1e-14 || qmax_prod * gmax < 1e-3 * tol_eri)
                                    continue;
                            }
                            r.ab = pair_of[groups[s4[0]].first_ao * nb + groups[s4[1]].first_ao];
                            r.cd = pair_of[groups[s4[2]].first_ao * nb + groups[s4[3]].first_ao];
                            for (int s = 0; s < 4; ++s)
                            {
                                r.views[s] = &views[groups[s4[s]].first_ao];
                                r.n[s] = groups[s4[s]].n_components;
                                r.L[s] = group_L[s4[s]];
                            }
                            bool prepared = false, block_ok = false;

                            for (std::size_t ca = 0; ca < r.n[0]; ++ca)
                                for (std::size_t cb = 0; cb < r.n[1]; ++cb)
                                {
                                    const std::size_t i = groups[s4[0]].first_ao + ca;
                                    const std::size_t j = groups[s4[1]].first_ao + cb;
                                    if (i > j)
                                        continue;
                                    for (std::size_t cc = 0; cc < r.n[2]; ++cc)
                                        for (std::size_t cd = 0; cd < r.n[3]; ++cd)
                                        {
                                            const std::size_t k = groups[s4[2]].first_ao + cc;
                                            const std::size_t l = groups[s4[3]].first_ao + cd;
                                            if (k > l || (P == Q && i * nb + j > k * nb + l))
                                                continue;
                                            const double qprod = schwarz_q(i, j) * schwarz_q(k, l);
                                            if (qprod < tol_eri)
                                                continue;
                                            const double gamma = folded(i, j, k, l);
                                            const double abs_gamma = std::abs(gamma);
                                            if (abs_gamma < 1e-14 || qprod * abs_gamma < 1e-3 * tol_eri)
                                                continue;

                                            if (!prepared)
                                            {
                                                block_ok = kernel.prepare(r);
                                                prepared = true;
                                            }
                                            if (block_ok)
                                                kernel.deriv(ca, cb, cc, cd, dI);
                                            else
                                                dI = compute_eri_deriv_dispatch(
                                                    calc, *pair_of[i * nb + j], *pair_of[k * nb + l], eri_kernel, omega);
                                            add_quartet_gradient(g, gamma, dI, group_atom[s4[0]], group_atom[s4[1]],
                                                                 group_atom[s4[2]], group_atom[s4[3]]);
                                        }
                                }
                        }
                }
            }

            add_gradient_bins(grad, partial, subset);
        }

        // folded(i, j, k, l): see folded_gamma.
        template <typename GammaFn>
        void accumulate_folded_eri_gradient(
            const HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &shell_atom,
            const std::vector<int> &bf_shell,
            const Eigen::MatrixXd &schwarz_q,
            Eigen::MatrixXd &grad,
            const GammaFn &folded,
            HartreeFock::ERIKernel kernel,
            double omega,
            const BraSubset *subset,
            const BlockDensityBound *density_bound = nullptr)
        {
            // Auto takes the shell-quartet path, for every ERI kernel; explicit engines
            // keep the per-component AO loop (so the cross-engine comparators still
            // compare engines).
            if (calc._integral._engine == HartreeFock::IntegralMethod::Auto)
            {
                accumulate_block_eri_gradient(calc, shell_pairs, shell_atom, bf_shell, schwarz_q, grad, folded, kernel, omega, subset, density_bound);
                return;
            }

            // shell_pairs holds each unordered AO pair once, so visiting q >= p covers
            // each unordered pair of pairs once; the bra-ket swap (q, p) shares dI and
            // only adds its Γ. Any Γ works, symmetric or not.
            constexpr int kBins = kGradientBins;
            const std::size_t npairs = shell_pairs.size();
            const auto owned = owned_bra_units(npairs, subset, [&](std::size_t p) { return shell_pairs[p].A._index; });
            const double tol_eri = calc._integral._tol_eri;
            std::vector<Eigen::MatrixXd> partial(kBins, Eigen::MatrixXd::Zero(grad.rows(), 3));

        #pragma omp parallel for schedule(dynamic, 1)
            for (int bin = 0; bin < kBins; ++bin)
            {
                Eigen::MatrixXd &g = partial[bin];
                for (std::size_t u = bin; u < owned.size(); u += kBins)
                {
                    const std::size_t p = owned[u];
                    const auto &spAB = shell_pairs[p];
                    const std::size_t ii = spAB.A._index;
                    const std::size_t jj = spAB.B._index;
                    const int atom_A = shell_atom[bf_shell[ii]];
                    const int atom_B = shell_atom[bf_shell[jj]];

                    for (std::size_t q = p; q < npairs; ++q)
                    {
                        const auto &spCD = shell_pairs[q];
                        const std::size_t kk = spCD.A._index;
                        const std::size_t ll = spCD.B._index;

                        if (schwarz_q(ii, jj) * schwarz_q(kk, ll) < tol_eri)
                            continue;

                        const double gamma = folded(ii, jj, kk, ll);
                        if (std::abs(gamma) < 1e-14)
                            continue;

                        const int atom_C = shell_atom[bf_shell[kk]];
                        const int atom_D = shell_atom[bf_shell[ll]];
                        const auto dI = compute_eri_deriv_dispatch(
                            calc, spAB, spCD, kernel, omega);
                        add_quartet_gradient(g, gamma, dI, atom_A, atom_B, atom_C, atom_D);
                    }
                }
            }

            add_gradient_bins(grad, partial, subset);
        }

        // The same for an elementwise Γ, over every bra pair.
        template <typename GammaFn>
        void accumulate_shell_pair_eri_gradient(
            const HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &shell_atom,
            const std::vector<int> &bf_shell,
            const Eigen::MatrixXd &schwarz_q,
            Eigen::MatrixXd &grad,
            const GammaFn &gamma_fn,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
            double omega = 0.0,
            const BlockDensityBound *density_bound = nullptr)
        {
            accumulate_folded_eri_gradient(calc, shell_pairs, shell_atom, bf_shell, schwarz_q, grad,
                                           folded_gamma(gamma_fn), kernel, omega, nullptr, density_bound);
        }
    }

    // ¼ Σ_pqrs Γ(p,q,r,s) d(pq|rs)/dR over ordered AO quartets, as a natoms x 3
    // matrix, from Γ already summed over each unordered quartet's distinct
    // permutations (detail::folded_gamma). With a subset, only the quartets whose
    // canonical bra pair is in it: the subsets of a partition add up to the whole.
    template <typename FoldedFn>
    std::expected<Eigen::MatrixXd, std::string> two_electron_gradient_folded(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const FoldedFn &folded,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0,
        const BraSubset *subset = nullptr,
        const detail::BlockDensityBound *density_bound = nullptr)
    {
        const auto &basis = calc._shells;
        const std::size_t nb = basis.nbasis();
        Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(calc._molecule.natoms, 3);

        auto shell_atom_res = detail::build_shell_atom_map(calc);
        if (!shell_atom_res)
            return std::unexpected(shell_atom_res.error());
        const std::vector<int> shell_atom = std::move(*shell_atom_res);
        const auto &shells = basis._shells;
        const auto &bfs = basis._basis_functions;
        const std::size_t nshells = shells.size();
        const Eigen::MatrixXd schwarz_q = detail::build_pair_schwarz_table(shell_pairs, nb);

        std::vector<int> bf_shell(nb, -1);
        for (std::size_t s = 0; s < nshells; ++s)
            for (std::size_t mu = 0; mu < nb; ++mu)
                if (bfs[mu]._shell == &shells[s])
                    bf_shell[mu] = static_cast<int>(s);

        detail::accumulate_folded_eri_gradient(
            calc,
            shell_pairs,
            shell_atom,
            bf_shell,
            schwarz_q,
            grad,
            folded,
            kernel,
            omega,
            subset,
            density_bound);
        return grad;
    }

    // The same for an elementwise Γ(p,q,r,s), which need not be symmetric.
    template <typename GammaFn>
    std::expected<Eigen::MatrixXd, std::string> two_electron_gradient(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const GammaFn &gamma_fn,
        HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb,
        double omega = 0.0,
        const detail::BlockDensityBound *density_bound = nullptr)
    {
        return two_electron_gradient_folded(calc, shell_pairs, detail::folded_gamma(gamma_fn), kernel, omega, nullptr, density_bound);
    }
}
