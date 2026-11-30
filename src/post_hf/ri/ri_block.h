// ri_block.h — the RI 3c/2c integrals and derivatives as shell blocks
// (docs/RI_KERNEL_PERFORMANCE.md, step K1).
//
// A 3-centre integral is a 4-centre one with a unit s function on the ket,
// (ab|c) = (ab|c 1), and the metric is (P|Q) = (P 1|Q 1). The unit function
// is a primitive of exponent 0 and coefficient 1 on the aux centre, so the
// (c, 1) primitive pair has zeta = gamma, Q = C and prefactor (pi/gamma)^1.5,
// and the 4-centre seed equals the 3-centre one exactly. With that, the
// HGP block kernels (hgp_block_eri.h, hgp_deriv_block_eri.h) give every
// Cartesian component of a shell block from one primitive pass, instead of
// one full VRR + HRR per component as the per-element path does.
//
// Layout owns the shell grouping the requests point into: the orbital shells
// with their component views, one first-component ShellPair per orbital
// shell pair (higher L first, so HRR moves the smaller shell), one
// (aux first component, unit) pair per aux shell, and the per-function norm
// ratios the block kernels rescale components by. Norm-ratio slots: orbital
// functions at their _index, aux functions at nao + aux column, the unit
// function last.
#pragma once

#include <cstddef>
#include <deque>
#include <vector>

#include "base/types.h"
#include "basis/basis.h"
#include "basis/rifit.h"
#include "integrals/hgp_block_eri.h"
#include "integrals/hgp_deriv_block_eri.h"

namespace HartreeFock::Correlation::RI::block
{
    struct Layout
    {
        struct AoShell
        {
            std::vector<const ContractedView *> views;
            int L = 0;
        };
        struct AoPair
        {
            std::size_t a = 0, b = 0; // orbital shell indices, L[a] >= L[b]
        };

        std::vector<AoShell> ao;
        std::vector<AoPair> ao_pairs;
        std::deque<ShellPair> ao_shell_pairs; // first components, parallel to ao_pairs

        std::deque<Shell> unit_shells;                      // one per aux shell
        std::deque<ContractedView> aux_views;               // one per aux function
        std::deque<ContractedView> unit_views;              // one per aux shell
        std::vector<std::vector<const ContractedView *>> aux; // component views per aux shell
        std::vector<const ContractedView *> unit;           // the unit view per aux shell
        std::deque<ShellPair> aux_pairs;                    // (aux first component, unit)
        std::vector<double> norm_ratio;

        Layout(const Layout &) = delete; // the pairs and pointers refer into this object
        Layout &operator=(const Layout &) = delete;

        Layout(const Basis &basis, const AuxBasis &aux_basis)
        {
            // Orbital shells, in basis order, with their component views.
            const std::size_t nao = basis.nbasis();
            for (const auto &v : basis._basis_functions)
            {
                if (ao.empty() || ao.back().views.front()->_shell != v._shell)
                    ao.push_back({{}, static_cast<int>(v._shell->_shell)});
                ao.back().views.push_back(&v);
            }
            for (std::size_t i = 0; i < ao.size(); ++i)
                for (std::size_t j = 0; j <= i; ++j)
                {
                    const bool swap = ao[j].L > ao[i].L;
                    const AoPair p{swap ? j : i, swap ? i : j};
                    ao_pairs.push_back(p);
                    ao_shell_pairs.emplace_back(*ao[p.a].views.front(), *ao[p.b].views.front());
                }

            // Aux shells: Cartesian component views and the unit partner.
            const std::size_t naux = aux_basis.nfunctions;
            norm_ratio.assign(nao + naux + 1, 1.0);
            for (const auto &shell : ao)
                for (const ContractedView *v : shell.views)
                    norm_ratio[v->_index] = v->_component_norm / shell.views.front()->_component_norm;
            const std::size_t unit_slot = nao + naux;
            for (std::size_t K = 0; K < aux_basis.shells.size(); ++K)
            {
                const Shell &sh = aux_basis.shells[K];
                const auto comps = BasisFunctions::_cartesian_shell_order(static_cast<unsigned>(sh._shell));
                aux.emplace_back();
                double first_norm = 0.0;
                for (std::size_t c = 0; c < comps.size(); ++c)
                {
                    ContractedView v;
                    v._shell = &sh;
                    v._index = nao + aux_basis.offsets[K] + c;
                    v._cartesian = comps[c];
                    v._component_norm = 1.0 / std::sqrt(static_cast<double>(
                                                  dfact(2 * comps[c][0] - 1) * dfact(2 * comps[c][1] - 1) *
                                                  dfact(2 * comps[c][2] - 1)));
                    if (c == 0)
                        first_norm = v._component_norm;
                    norm_ratio[v._index] = v._component_norm / first_norm;
                    aux_views.push_back(v);
                    aux.back().push_back(&aux_views.back());
                }
                Shell u;
                u._center = sh._center;
                u._shell = ShellType::S;
                u._atom_index = sh._atom_index;
                u._primitives = Eigen::VectorXd::Zero(1);
                u._coefficients = Eigen::VectorXd::Ones(1);
                u._normalizations = Eigen::VectorXd::Ones(1);
                unit_shells.push_back(std::move(u));
                ContractedView uv;
                uv._shell = &unit_shells.back();
                uv._index = unit_slot;
                unit_views.push_back(uv);
                unit.push_back(&unit_views.back());
                aux_pairs.emplace_back(*aux.back().front(), *unit.back());
            }
        }

        // (A B | C 1): orbital shell pair p, aux shell K.
        Integrals::BlockEriRequest request_3c(std::size_t p, std::size_t K, ERIKernel kernel, double omega) const
        {
            const AoShell &A = ao[ao_pairs[p].a], &B = ao[ao_pairs[p].b];
            Integrals::BlockEriRequest r;
            r.ab = &ao_shell_pairs[p];
            r.cd = &aux_pairs[K];
            r.views[0] = A.views.data(), r.views[1] = B.views.data();
            r.views[2] = aux[K].data(), r.views[3] = &unit[K];
            r.n[0] = A.views.size(), r.n[1] = B.views.size(), r.n[2] = aux[K].size(), r.n[3] = 1;
            r.L[0] = A.L, r.L[1] = B.L, r.L[2] = static_cast<int>(aux_pairs[K].A._shell->_shell), r.L[3] = 0;
            r.norm_ratio = norm_ratio.data();
            r.kernel = kernel, r.omega = omega;
            return r;
        }

        // (P 1 | Q 1): aux shells K and L.
        Integrals::BlockEriRequest request_2c(std::size_t K, std::size_t L, ERIKernel kernel, double omega) const
        {
            Integrals::BlockEriRequest r;
            r.ab = &aux_pairs[K];
            r.cd = &aux_pairs[L];
            r.views[0] = aux[K].data(), r.views[1] = &unit[K];
            r.views[2] = aux[L].data(), r.views[3] = &unit[L];
            r.n[0] = aux[K].size(), r.n[1] = 1, r.n[2] = aux[L].size(), r.n[3] = 1;
            r.L[0] = static_cast<int>(aux_pairs[K].A._shell->_shell), r.L[1] = 0;
            r.L[2] = static_cast<int>(aux_pairs[L].A._shell->_shell), r.L[3] = 0;
            r.norm_ratio = norm_ratio.data();
            r.kernel = kernel, r.omega = omega;
            return r;
        }

    private:
        static int dfact(int n)
        {
            int r = 1;
            for (; n > 0; n -= 2)
                r *= n;
            return r;
        }
    };
}
