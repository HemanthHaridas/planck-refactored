#include <cmath>
#include <cstddef>
#include <utility>

#include "shellpair.h"

std::vector<ShellGroup> build_shell_groups(const HartreeFock::Basis &basis)
{
    std::vector<ShellGroup> groups;
    groups.reserve(basis.nshells());

    // _basis_functions is built shell-by-shell, contiguously, so a shell owns a
    // contiguous run of AO components that all share the same Shell*. Walk the
    // flat list and start a new group whenever the underlying Shell* changes.
    const std::size_t nbasis = basis._basis_functions.size();
    const HartreeFock::Shell *current = nullptr;
    std::size_t shell_index = 0;

    for (std::size_t ao = 0; ao < nbasis; ++ao)
    {
        const HartreeFock::Shell *shell = basis._basis_functions[ao]._shell;
        if (shell != current)
        {
            ShellGroup group;
            group.shell = shell;
            group.shell_index = shell_index++;
            group.first_ao = ao;
            group.n_components = 1;
            groups.emplace_back(group);
            current = shell;
        }
        else
        {
            ++groups.back().n_components;
        }
    }

    return groups;
}

std::vector<HartreeFock::ShellPair> expand_shell_groups_to_ao_pairs(
    const HartreeFock::Basis &basis, const std::vector<ShellGroup> &groups)
{
    const std::size_t nbasis = basis._basis_functions.size();
    std::vector<HartreeFock::ShellPair> shell_pairs;
    shell_pairs.reserve(nbasis * (nbasis + 1) / 2);

    std::vector<double> max_norm(groups.size(), 1.0);
    for (std::size_t g = 0; g < groups.size(); ++g)
    {
        double m = 0.0;
        for (std::size_t c = 0; c < groups[g].n_components; ++c)
            m = std::max(m, std::abs(basis._basis_functions[groups[g].first_ao + c]._component_norm));
        max_norm[g] = m;
    }

    // Build one shell-level prototype per (ga, gb) shell pair (computing exp,
    // sqrt, inv_zeta, center, pA, pB once) and instantiate all AO pairs in
    // the exact legacy upper-triangle order.
    std::vector<HartreeFock::ShellPair> diag_protos;
    diag_protos.reserve(groups.size());
    for (std::size_t ga = 0; ga < groups.size(); ++ga)
    {
        const ShellGroup &A = groups[ga];
        diag_protos.push_back(HartreeFock::ShellPair::build_shell_prototype(
            basis._basis_functions[A.first_ao],
            basis._basis_functions[A.first_ao],
            max_norm[ga] * max_norm[ga]));
    }

    for (std::size_t ga = 0; ga < groups.size(); ++ga)
    {
        const ShellGroup &A = groups[ga];
        const auto &proto_aa = diag_protos[ga];
        const bool unit_aa = (max_norm[ga] <= 1.0);

        // Precompute off-diagonal shell prototypes (ga, gb) for gb > ga.
        std::vector<HartreeFock::ShellPair> off_protos;
        off_protos.reserve(groups.size() - ga - 1);
        for (std::size_t gb = ga + 1; gb < groups.size(); ++gb)
        {
            const ShellGroup &B = groups[gb];
            off_protos.push_back(HartreeFock::ShellPair::build_shell_prototype(
                basis._basis_functions[A.first_ao],
                basis._basis_functions[B.first_ao],
                max_norm[ga] * max_norm[gb]));
        }

        for (std::size_t ca = 0; ca < A.n_components; ++ca)
        {
            const std::size_t ia = A.first_ao + ca;

            for (std::size_t cb = ca; cb < A.n_components; ++cb)
            {
                const std::size_t ib = A.first_ao + cb;
                shell_pairs.push_back(HartreeFock::ShellPair::from_prototype(
                    proto_aa, basis._basis_functions[ia], basis._basis_functions[ib], unit_aa));
            }
            for (std::size_t gb = ga + 1; gb < groups.size(); ++gb)
            {
                const ShellGroup &B = groups[gb];
                const auto &proto_ab = off_protos[gb - ga - 1];
                const bool unit_ab = (max_norm[ga] * max_norm[gb] <= 1.0);
                for (std::size_t cb = 0; cb < B.n_components; ++cb)
                {
                    const std::size_t ib = B.first_ao + cb;
                    shell_pairs.push_back(HartreeFock::ShellPair::from_prototype(
                        proto_ab, basis._basis_functions[ia], basis._basis_functions[ib], unit_ab));
                }
            }
        }
    }

    return shell_pairs;
}

std::vector<HartreeFock::ShellPair> build_shellpairs(const HartreeFock::Basis &basis)
{
    // Route the legacy per-Cartesian-AO shell-pair construction through the new
    // shell-granular layer. The expansion reproduces the previous flat
    // upper-triangle sweep over _basis_functions bitwise, so every integral
    // engine sees an identical ShellPair list (H-10 step 1: no-op adapter).
    const std::vector<ShellGroup> groups = build_shell_groups(basis);
    return expand_shell_groups_to_ao_pairs(basis, groups);
}
