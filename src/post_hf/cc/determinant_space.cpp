#include "post_hf/cc/determinant_space.h"

#include <Eigen/Core>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <format>
#include <limits>
#include <unordered_map>
#include <vector>

#include "io/logging.h"
#include "post_hf/ci/strings.h"
#include "post_hf/casscf_internal.h"
#include "post_hf/cc/diis.h"
#include "post_hf/integrals.h"

namespace
{
    using HartreeFock::Correlation::CASSCF::apply_annihilation;
    using HartreeFock::Correlation::CASSCF::apply_creation;
    using HartreeFock::Correlation::CASSCF::generate_strings;
    using HartreeFock::Correlation::CASSCFInternal::CIString;
    using HartreeFock::Correlation::CASSCFInternal::low_bit_mask;
    using HartreeFock::Correlation::CC::AmplitudeDIIS;
    using HartreeFock::Correlation::CC::DeterminantCCSpinOrbitalSeed;
    using HartreeFock::Correlation::CC::MOBlockCache;
    using HartreeFock::Correlation::CC::RHFReference;
    using HartreeFock::Correlation::CC::SpinOrbitalSystem;
    using HartreeFock::Correlation::CC::Tensor2D;
    using HartreeFock::Correlation::CC::Tensor4D;
    using HartreeFock::Correlation::CC::UHFReference;

    // The determinant-space solver is still a teaching-oriented exact backend,
    // but it is useful as a validation and completion backstop for moderate
    // systems while the fully tensorized CCSDT engine is under construction.
    // Keep the cap comfortably below "real production" territory so we do not
    // accidentally route very large jobs into an exponential algorithm.
    constexpr int kMaxSpinOrbitals = 16;
    constexpr int kMaxDeterminants = 10000;

    enum class SpinLabel
    {
        Alpha,
        Beta,
    };

    struct DeterminantOpResult
    {
        CIString det = 0;
        double phase = 0.0;
        bool valid = false;
    };

    struct DeterminantSpace
    {
        std::vector<CIString> determinants;
        std::unordered_map<CIString, int> lookup;
        Eigen::MatrixXd hamiltonian;
        CIString reference_det = 0;
        int reference_index = -1;
    };

    struct Excitation
    {
        int rank = 0;
        std::vector<int> occupied;
        std::vector<int> virtuals;
        double denominator = 0.0;
        double reference_phase = 0.0;
        int determinant_index = -1;
    };

    struct UHFSpinOrbitalMap
    {
        int n_occ_alpha = 0;
        int n_occ_beta = 0;
        int n_virt_alpha = 0;
        int n_virt_beta = 0;

        [[nodiscard]] SpinLabel spin(int so_index) const noexcept
        {
            if (so_index < n_occ_alpha)
                return SpinLabel::Alpha;
            if (so_index < n_occ_alpha + n_occ_beta)
                return SpinLabel::Beta;

            const int virt_index = so_index - (n_occ_alpha + n_occ_beta);
            if (virt_index < n_virt_alpha)
                return SpinLabel::Alpha;
            return SpinLabel::Beta;
        }

        [[nodiscard]] int mo_index(int so_index) const noexcept
        {
            if (so_index < n_occ_alpha)
                return so_index;
            if (so_index < n_occ_alpha + n_occ_beta)
                return so_index - n_occ_alpha;

            const int virt_index = so_index - (n_occ_alpha + n_occ_beta);
            if (virt_index < n_virt_alpha)
                return n_occ_alpha + virt_index;
            return n_occ_beta + (virt_index - n_virt_alpha);
        }
    };

    [[nodiscard]] int spatial_index(int so_index) noexcept
    {
        return so_index / 2;
    }

    [[nodiscard]] int spin_index(int so_index) noexcept
    {
        return so_index % 2;
    }

    [[nodiscard]] bool same_spin(int lhs, int rhs) noexcept
    {
        return spin_index(lhs) == spin_index(rhs);
    }

    [[nodiscard]] double rms_norm(const Eigen::VectorXd &vec)
    {
        if (vec.size() == 0)
            return 0.0;
        return std::sqrt(vec.squaredNorm() / static_cast<double>(vec.size()));
    }

    // Apply a normal-ordered excitation a^†_a ... a_i ... to a determinant in the
    // same occupied-then-virtual spin-orbital convention the excitation list uses.
    // We annihilate occupied orbitals first, then create virtuals in reverse so the
    // net fermionic phase matches the ordered operator string.
    DeterminantOpResult apply_excitation_operator(
        CIString determinant,
        const std::vector<int> &occupied,
        const std::vector<int> &virtuals)
    {
        DeterminantOpResult current{
            .det = determinant,
            .phase = 1.0,
            .valid = true,
        };

        for (const int i : occupied)
        {
            const auto res = apply_annihilation(current.det, i);
            if (!res.valid)
                return {};
            current.det = res.det;
            current.phase *= res.phase;
        }

        for (auto it = virtuals.rbegin(); it != virtuals.rend(); ++it)
        {
            const auto res = apply_creation(current.det, *it);
            if (!res.valid)
                return {};
            current.det = res.det;
            current.phase *= res.phase;
        }

        return current;
    }

    std::expected<DeterminantSpace, std::string> build_determinant_space(
        const SpinOrbitalSystem &system)
    {
        if (system.n_spin_orb > kMaxSpinOrbitals)
            return std::unexpected(
                std::format("build_determinant_space: prototype determinant-space CC is limited to {} spin orbitals, got {}.",
                            kMaxSpinOrbitals, system.n_spin_orb));

        DeterminantSpace space;
        // Enumerate the full N-electron determinant basis in the spin-orbital space.
        // This is the exact FCI-like Hilbert space the teaching CC prototype uses as
        // its similarity-transform playground.
        space.determinants = generate_strings(system.n_spin_orb, system.n_electrons);
        if (space.determinants.empty())
            return std::unexpected("build_determinant_space: failed to enumerate determinants.");
        if (static_cast<int>(space.determinants.size()) > kMaxDeterminants)
            return std::unexpected(
                std::format("build_determinant_space: determinant space has {} states; prototype limit is {}.",
                            space.determinants.size(), kMaxDeterminants));

        space.lookup.reserve(space.determinants.size());
        for (std::size_t idx = 0; idx < space.determinants.size(); ++idx)
            space.lookup.emplace(space.determinants[idx], static_cast<int>(idx));

        // All current determinant-space CC prototypes order occupied spin
        // orbitals first and virtual spin orbitals second, so the reference is
        // the contiguous low-bit occupation pattern.
        space.reference_det = low_bit_mask(system.n_electrons);
        const auto ref_it = space.lookup.find(space.reference_det);
        if (ref_it == space.lookup.end())
            return std::unexpected("build_determinant_space: reference determinant not found.");
        space.reference_index = ref_it->second;
        return space;
    }

    Eigen::MatrixXd build_hamiltonian_matrix(
        const SpinOrbitalSystem &system,
        const DeterminantSpace &space)
    {
        const int dim = static_cast<int>(space.determinants.size());
        Eigen::MatrixXd hamiltonian = Eigen::MatrixXd::Zero(dim, dim);

        // Assemble the exact second-quantized Hamiltonian in the determinant basis:
        //   H = sum_pq h_pq a†_p a_q + 1/4 sum_pqrs g_pqrs a†_p a†_q a_s a_r
        // The CI-string helpers carry the fermionic phase bookkeeping for each
        // operator application; the lookup map turns the resulting determinant back
        // into a dense matrix row index.
        for (int ket_idx = 0; ket_idx < dim; ++ket_idx)
        {
            const CIString ket = space.determinants[static_cast<std::size_t>(ket_idx)];

            // One-electron term: a†_p a_q |ket>.
            for (int q = 0; q < system.n_spin_orb; ++q)
                for (int p = 0; p < system.n_spin_orb; ++p)
                {
                    const double hpq = system.h1(p, q);
                    if (std::abs(hpq) < 1e-14)
                        continue;

                    const auto annihilated = apply_annihilation(ket, q);
                    if (!annihilated.valid)
                        continue;
                    const auto created = apply_creation(annihilated.det, p);
                    if (!created.valid)
                        continue;

                    const auto bra_it = space.lookup.find(created.det);
                    if (bra_it == space.lookup.end())
                        continue;

                    hamiltonian(bra_it->second, ket_idx) +=
                        hpq * annihilated.phase * created.phase;
                }

            // Two-electron term in chemists' spin-orbital notation:
            // a†_p a†_q a_s a_r |ket>, with the standard 1/4 prefactor because g2
            // stores the antisymmetrized <pq||rs> combination.
            for (int r = 0; r < system.n_spin_orb; ++r)
                for (int s = 0; s < system.n_spin_orb; ++s)
                    for (int p = 0; p < system.n_spin_orb; ++p)
                        for (int q = 0; q < system.n_spin_orb; ++q)
                        {
                            const double gpqrs = system.g2(p, q, r, s);
                            if (std::abs(gpqrs) < 1e-14)
                                continue;

                            const auto step1 = apply_annihilation(ket, r);
                            if (!step1.valid)
                                continue;
                            const auto step2 = apply_annihilation(step1.det, s);
                            if (!step2.valid)
                                continue;
                            const auto step3 = apply_creation(step2.det, q);
                            if (!step3.valid)
                                continue;
                            const auto step4 = apply_creation(step3.det, p);
                            if (!step4.valid)
                                continue;

                            const auto bra_it = space.lookup.find(step4.det);
                            if (bra_it == space.lookup.end())
                                continue;

                            hamiltonian(bra_it->second, ket_idx) +=
                                0.25 * gpqrs * step1.phase * step2.phase *
                                step3.phase * step4.phase;
                        }
        }

        return hamiltonian;
    }

    std::expected<std::vector<Excitation>, std::string> build_excitation_list(
        const SpinOrbitalSystem &system,
        const DeterminantSpace &space,
        int max_rank)
    {
        if (max_rank < 1 || max_rank > 4)
            return std::unexpected("build_excitation_list: determinant-space prototype supports only ranks 1-4.");

        std::vector<Excitation> excitations;

        // Build the excitation manifold once, relative to the HF reference.
        // Each entry records both the target determinant index and the orbital-energy
        // denominator used by the Jacobi-style amplitude update later on.
        const auto append_excitation =
            [&](int rank, std::vector<int> occupied, std::vector<int> virtuals)
            -> std::expected<void, std::string>
        {
            const DeterminantOpResult result =
                apply_excitation_operator(space.reference_det, occupied, virtuals);
            if (!result.valid)
                return std::unexpected("build_excitation_list: invalid excitation from reference determinant.");

            const auto det_it = space.lookup.find(result.det);
            if (det_it == space.lookup.end())
                return std::unexpected("build_excitation_list: excited determinant missing from lookup.");

            double denominator = 0.0;
            for (const int i : occupied)
                denominator += system.eps_occ(i);
            for (const int a : virtuals)
                denominator -= system.eps_virt(a - system.n_occ);

            if (std::abs(denominator) < 1e-12)
                return std::unexpected("build_excitation_list: zero orbital-energy denominator encountered.");

            excitations.push_back(Excitation{
                .rank = rank,
                .occupied = std::move(occupied),
                .virtuals = std::move(virtuals),
                .denominator = denominator,
                .reference_phase = result.phase,
                .determinant_index = det_it->second,
            });
            return {};
        };

        // Singles: i -> a.
        for (int i = 0; i < system.n_occ; ++i)
            for (int a = system.n_occ; a < system.n_spin_orb; ++a)
            {
                auto res = append_excitation(1, {i}, {a});
                if (!res)
                    return std::unexpected(res.error());
            }

        if (max_rank >= 2)
        {
            // Doubles: ij -> ab with strictly ordered indices to avoid duplicates.
            for (int i = 0; i < system.n_occ; ++i)
                for (int j = i + 1; j < system.n_occ; ++j)
                    for (int a = system.n_occ; a < system.n_spin_orb; ++a)
                        for (int b = a + 1; b < system.n_spin_orb; ++b)
                        {
                            auto res = append_excitation(2, {i, j}, {a, b});
                            if (!res)
                                return std::unexpected(res.error());
                        }
        }

        if (max_rank >= 3)
        {
            // Triples: ijk -> abc, again in lexicographic order for a unique basis.
            for (int i = 0; i < system.n_occ; ++i)
                for (int j = i + 1; j < system.n_occ; ++j)
                    for (int k = j + 1; k < system.n_occ; ++k)
                        for (int a = system.n_occ; a < system.n_spin_orb; ++a)
                            for (int b = a + 1; b < system.n_spin_orb; ++b)
                                for (int c = b + 1; c < system.n_spin_orb; ++c)
                                {
                                    auto res = append_excitation(3, {i, j, k}, {a, b, c});
                                    if (!res)
                                        return std::unexpected(res.error());
                                }
        }

        if (max_rank >= 4)
        {
            // Quadruples: ijkl -> abcd in lexicographic order.
            for (int i = 0; i < system.n_occ; ++i)
                for (int j = i + 1; j < system.n_occ; ++j)
                    for (int k = j + 1; k < system.n_occ; ++k)
                        for (int l = k + 1; l < system.n_occ; ++l)
                            for (int a = system.n_occ; a < system.n_spin_orb; ++a)
                                for (int b = a + 1; b < system.n_spin_orb; ++b)
                                    for (int c = b + 1; c < system.n_spin_orb; ++c)
                                        for (int d = c + 1; d < system.n_spin_orb; ++d)
                                        {
                                            auto res = append_excitation(4, {i, j, k, l}, {a, b, c, d});
                                            if (!res)
                                                return std::unexpected(res.error());
                                        }
        }

        return excitations;
    }

    Eigen::VectorXd build_initial_guess(
        const SpinOrbitalSystem &system,
        const std::vector<Excitation> &excitations)
    {
        Eigen::VectorXd amplitudes = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(excitations.size()));

        // MP2-style seed: only doubles have a non-zero first-order value in the
        // canonical RHF/UHF reference used by this prototype. Singles/triples start
        // from zero unless a warm start is supplied.
        for (Eigen::Index idx = 0; idx < amplitudes.size(); ++idx)
        {
            const Excitation &exc = excitations[static_cast<std::size_t>(idx)];
            if (exc.rank == 2)
            {
                amplitudes(idx) = system.g2(exc.occupied[0], exc.occupied[1],
                                            exc.virtuals[0], exc.virtuals[1]) /
                                  exc.denominator;
            }
        }

        return amplitudes;
    }

    Eigen::VectorXd build_seeded_initial_guess(
        const SpinOrbitalSystem &system,
        const std::vector<Excitation> &excitations,
        const DeterminantCCSpinOrbitalSeed &seed)
    {
        // Start from the MP2-like default and selectively overwrite whatever the
        // staged tensor backend has already prepared for this spin-orbital manifold.
        Eigen::VectorXd amplitudes = build_initial_guess(system, excitations);

        for (Eigen::Index idx = 0; idx < amplitudes.size(); ++idx)
        {
            const Excitation &exc = excitations[static_cast<std::size_t>(idx)];

            if (exc.rank == 1 && seed.t1 != nullptr)
            {
                const int i = exc.occupied[0];
                const int a = exc.virtuals[0] - system.n_occ;
                amplitudes(idx) = (*seed.t1)(i, a);
            }
            else if (exc.rank == 2 && seed.t2 != nullptr)
            {
                const int i = exc.occupied[0];
                const int j = exc.occupied[1];
                const int a = exc.virtuals[0] - system.n_occ;
                const int b = exc.virtuals[1] - system.n_occ;
                amplitudes(idx) = (*seed.t2)(i, j, a, b);
            }
            else if (exc.rank == 3 && seed.t3 != nullptr)
            {
                const int i = exc.occupied[0];
                const int j = exc.occupied[1];
                const int k = exc.occupied[2];
                const int a = exc.virtuals[0] - system.n_occ;
                const int b = exc.virtuals[1] - system.n_occ;
                const int c = exc.virtuals[2] - system.n_occ;
                amplitudes(idx) = (*seed.t3)(i, j, k, a, b, c);
            }
        }

        return amplitudes;
    }

    Eigen::MatrixXd build_cluster_matrix(
        const DeterminantSpace &space,
        const std::vector<Excitation> &excitations,
        const Eigen::VectorXd &amplitudes)
    {
        const int dim = static_cast<int>(space.determinants.size());
        Eigen::MatrixXd cluster = Eigen::MatrixXd::Zero(dim, dim);

        // Materialize the truncated cluster operator T in the determinant basis.
        // Column j corresponds to acting on determinant |j>; each non-zero entry is
        // the signed amplitude that connects it to an excited determinant.
        for (Eigen::Index mu = 0; mu < amplitudes.size(); ++mu)
        {
            const double t_mu = amplitudes(mu);
            if (std::abs(t_mu) < 1e-14)
                continue;

            const Excitation &exc = excitations[static_cast<std::size_t>(mu)];
            for (int ket_idx = 0; ket_idx < dim; ++ket_idx)
            {
                const DeterminantOpResult result = apply_excitation_operator(
                    space.determinants[static_cast<std::size_t>(ket_idx)],
                    exc.occupied,
                    exc.virtuals);
                if (!result.valid)
                    continue;

                const auto bra_it = space.lookup.find(result.det);
                if (bra_it == space.lookup.end())
                    continue;

                cluster(bra_it->second, ket_idx) += t_mu * result.phase;
            }
        }

        return cluster;
    }

    Eigen::VectorXd apply_exponential(
        const Eigen::MatrixXd &cluster,
        const Eigen::VectorXd &input,
        double sign,
        int max_order)
    {
        Eigen::VectorXd output = input;
        Eigen::VectorXd term = input;

        // Apply exp(±T) by a short Taylor series. T is nilpotent in a finite
        // determinant space, so using the electron count as the expansion cap is a
        // safe upper bound for these small teaching systems.
        for (int order = 1; order <= max_order; ++order)
        {
            term = (sign / static_cast<double>(order)) * (cluster * term);
            output += term;
            if (term.norm() < 1e-14)
                break;
        }

        return output;
    }

    Eigen::VectorXd build_projected_residuals(
        const Eigen::VectorXd &bar_h_ref,
        const std::vector<Excitation> &excitations)
    {
        Eigen::VectorXd residuals = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(excitations.size()));
        // Project e^{-T} H e^{T} |Phi0> onto each excited determinant in the
        // excitation basis. The stored reference phase aligns the determinant-space
        // matrix element with the excitation-operator convention used for amplitudes.
        for (Eigen::Index idx = 0; idx < residuals.size(); ++idx)
        {
            const Excitation &exc = excitations[static_cast<std::size_t>(idx)];
            residuals(idx) = exc.reference_phase * bar_h_ref(exc.determinant_index);
        }
        return residuals;
    }
} // namespace

namespace HartreeFock::Correlation::CC
{
    std::expected<SpinOrbitalSystem, std::string> build_rhf_spin_orbital_system(
        const HartreeFock::Calculator &calculator,
        const RHFReference &reference,
        const MOBlockCache &mo_blocks)
    {
        SpinOrbitalSystem system;
        // Expand a spatial-orbital RHF reference into the doubled spin-orbital view
        // used by the determinant solver: alpha/beta partners are interleaved as
        // (0α,0β,1α,1β,...) via spatial_index()/same_spin().
        system.n_occ = 2 * reference.n_occ;
        system.n_virt = 2 * reference.n_virt;
        system.n_electrons = system.n_occ;
        system.n_spin_orb = 2 * reference.n_mo;
        system.eps_occ = Eigen::VectorXd(system.n_occ);
        system.eps_virt = Eigen::VectorXd(system.n_virt);
        system.h1 = Tensor2D(system.n_spin_orb, system.n_spin_orb, 0.0);
        system.g2 = Tensor4D(system.n_spin_orb, system.n_spin_orb,
                             system.n_spin_orb, system.n_spin_orb, 0.0);

        for (int i = 0; i < system.n_occ; ++i)
            system.eps_occ(i) = reference.eps_occ(spatial_index(i));
        for (int a = 0; a < system.n_virt; ++a)
            system.eps_virt(a) = reference.eps_virt(spatial_index(a));

        Eigen::MatrixXd C_full(reference.n_ao, reference.n_mo);
        C_full.leftCols(reference.n_occ) = reference.C_occ;
        C_full.rightCols(reference.n_virt) = reference.C_virt;

        const Eigen::MatrixXd h_mo = C_full.transpose() * calculator._hcore * C_full;
        // The one-electron spin-orbital Hamiltonian is block-diagonal in spin for an
        // RHF reference: identical alpha/alpha and beta/beta copies, zero spin-flip
        // blocks.
        for (int p = 0; p < system.n_spin_orb; ++p)
            for (int q = 0; q < system.n_spin_orb; ++q)
                if (same_spin(p, q))
                    system.h1(p, q) = h_mo(spatial_index(p), spatial_index(q));

        // Lift spatial MO integrals into antisymmetrized spin-orbital integrals:
        // <pq||rs> = (pr|qs) δσpσr δσqσs - (ps|qr) δσpσs δσqσr.
        for (int p = 0; p < system.n_spin_orb; ++p)
            for (int q = 0; q < system.n_spin_orb; ++q)
                for (int r = 0; r < system.n_spin_orb; ++r)
                    for (int s = 0; s < system.n_spin_orb; ++s)
                    {
                        const int P = spatial_index(p);
                        const int Q = spatial_index(q);
                        const int R = spatial_index(r);
                        const int S = spatial_index(s);

                        const double coulomb =
                            (same_spin(p, r) && same_spin(q, s))
                                ? mo_blocks.full(P, R, Q, S)
                                : 0.0;
                        const double exchange =
                            (same_spin(p, s) && same_spin(q, r))
                                ? mo_blocks.full(P, S, Q, R)
                                : 0.0;
                        system.g2(p, q, r, s) = coulomb - exchange;
                    }

        return system;
    }

    std::expected<SpinOrbitalSystem, std::string> build_uhf_spin_orbital_system(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const UHFReference &reference,
        const std::string &tag)
    {
        std::vector<double> eri_local;
        const std::vector<double> &eri = HartreeFock::Correlation::ensure_eri(
            calculator, shell_pairs, eri_local, tag);

        SpinOrbitalSystem system;
        system.n_occ = reference.n_occ_alpha + reference.n_occ_beta;
        system.n_virt = reference.n_virt_alpha + reference.n_virt_beta;
        system.n_electrons = system.n_occ;
        system.n_spin_orb = system.n_occ + system.n_virt;
        system.eps_occ = Eigen::VectorXd(system.n_occ);
        system.eps_virt = Eigen::VectorXd(system.n_virt);
        system.h1 = Tensor2D(system.n_spin_orb, system.n_spin_orb, 0.0);
        system.g2 = Tensor4D(system.n_spin_orb, system.n_spin_orb,
                             system.n_spin_orb, system.n_spin_orb, 0.0);

        const UHFSpinOrbitalMap so_map{
            .n_occ_alpha = reference.n_occ_alpha,
            .n_occ_beta = reference.n_occ_beta,
            .n_virt_alpha = reference.n_virt_alpha,
            .n_virt_beta = reference.n_virt_beta,
        };

        // The determinant solver expects occupied spin orbitals first, then
        // virtuals, with alpha and beta packed into separate contiguous ranges.
        // UHFSpinOrbitalMap translates that logical ordering back to the per-spin MO
        // indices used by the transformed integral blocks.
        for (int i = 0; i < reference.n_occ_alpha; ++i)
            system.eps_occ(i) = reference.eps_alpha(i);
        for (int i = 0; i < reference.n_occ_beta; ++i)
            system.eps_occ(reference.n_occ_alpha + i) = reference.eps_beta(i);
        for (int a = 0; a < reference.n_virt_alpha; ++a)
            system.eps_virt(a) = reference.eps_alpha(reference.n_occ_alpha + a);
        for (int a = 0; a < reference.n_virt_beta; ++a)
            system.eps_virt(reference.n_virt_alpha + a) = reference.eps_beta(reference.n_occ_beta + a);

        try
        {
            const std::size_t nb = static_cast<std::size_t>(reference.n_ao);
            const Eigen::MatrixXd h_alpha = reference.C_alpha.transpose() * calculator._hcore * reference.C_alpha;
            const Eigen::MatrixXd h_beta = reference.C_beta.transpose() * calculator._hcore * reference.C_beta;

            const Tensor4D eri_aaaa(
                reference.n_mo, reference.n_mo, reference.n_mo, reference.n_mo,
                HartreeFock::Correlation::transform_eri(
                    eri, nb,
                    reference.C_alpha, reference.C_alpha,
                    reference.C_alpha, reference.C_alpha));
            const Tensor4D eri_aabb(
                reference.n_mo, reference.n_mo, reference.n_mo, reference.n_mo,
                HartreeFock::Correlation::transform_eri(
                    eri, nb,
                    reference.C_alpha, reference.C_alpha,
                    reference.C_beta, reference.C_beta));
            const Tensor4D eri_bbaa(
                reference.n_mo, reference.n_mo, reference.n_mo, reference.n_mo,
                HartreeFock::Correlation::transform_eri(
                    eri, nb,
                    reference.C_beta, reference.C_beta,
                    reference.C_alpha, reference.C_alpha));
            const Tensor4D eri_bbbb(
                reference.n_mo, reference.n_mo, reference.n_mo, reference.n_mo,
                HartreeFock::Correlation::transform_eri(
                    eri, nb,
                    reference.C_beta, reference.C_beta,
                    reference.C_beta, reference.C_beta));

            // Select the correctly spin-blocked MO integral tensor for a given pair
            // of bra/ket spin channels. The outer loops still impose the Kronecker
            // deltas needed to assemble <pq||rs>.
            const auto mo_eri = [&](SpinLabel left_spin, SpinLabel right_spin,
                                    int p, int r, int q, int s) -> double
            {
                if (left_spin == SpinLabel::Alpha && right_spin == SpinLabel::Alpha)
                    return eri_aaaa(p, r, q, s);
                if (left_spin == SpinLabel::Alpha && right_spin == SpinLabel::Beta)
                    return eri_aabb(p, r, q, s);
                if (left_spin == SpinLabel::Beta && right_spin == SpinLabel::Alpha)
                    return eri_bbaa(p, r, q, s);
                return eri_bbbb(p, r, q, s);
            };

            for (int p = 0; p < system.n_spin_orb; ++p)
                for (int q = 0; q < system.n_spin_orb; ++q)
                {
                    const SpinLabel spin_p = so_map.spin(p);
                    const SpinLabel spin_q = so_map.spin(q);
                    if (spin_p != spin_q)
                        continue;

                    const int P = so_map.mo_index(p);
                    const int Q = so_map.mo_index(q);
                    system.h1(p, q) = (spin_p == SpinLabel::Alpha)
                                          ? h_alpha(P, Q)
                                          : h_beta(P, Q);
                }

            for (int p = 0; p < system.n_spin_orb; ++p)
                for (int q = 0; q < system.n_spin_orb; ++q)
                    for (int r = 0; r < system.n_spin_orb; ++r)
                        for (int s = 0; s < system.n_spin_orb; ++s)
                        {
                            const SpinLabel spin_p = so_map.spin(p);
                            const SpinLabel spin_q = so_map.spin(q);
                            const SpinLabel spin_r = so_map.spin(r);
                            const SpinLabel spin_s = so_map.spin(s);
                            const int P = so_map.mo_index(p);
                            const int Q = so_map.mo_index(q);
                            const int R = so_map.mo_index(r);
                            const int S = so_map.mo_index(s);

                            const double coulomb =
                                (spin_p == spin_r && spin_q == spin_s)
                                    ? mo_eri(spin_p, spin_q, P, R, Q, S)
                                    : 0.0;
                            const double exchange =
                                (spin_p == spin_s && spin_q == spin_r)
                                    ? mo_eri(spin_p, spin_q, P, S, Q, R)
                                    : 0.0;
                            system.g2(p, q, r, s) = coulomb - exchange;
                        }
        }
        catch (const std::exception &ex)
        {
            return std::unexpected("build_uhf_spin_orbital_system: " + std::string(ex.what()));
        }

        return system;
    }

    std::expected<double, std::string> solve_determinant_cc(
        HartreeFock::Calculator &calculator,
        const SpinOrbitalSystem &system,
        int max_rank,
        const std::string &log_tag,
        const DeterminantCCSpinOrbitalSeed *seed)
    {
        if (max_rank < 1 || max_rank > 3)
            return std::unexpected("solve_determinant_cc: prototype solver supports only ranks 1-3.");
        auto det_space_res = build_determinant_space(system);
        if (!det_space_res)
            return std::unexpected(det_space_res.error());
        DeterminantSpace det_space = std::move(*det_space_res);
        det_space.hamiltonian = build_hamiltonian_matrix(system, det_space);

        auto excitation_res = build_excitation_list(system, det_space, max_rank);
        if (!excitation_res)
            return std::unexpected(excitation_res.error());
        const std::vector<Excitation> excitations = std::move(*excitation_res);

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            log_tag,
            std::format("Determinant-space prototype: nso={} nelec={} ndet={} nexc={} rank<={}",
                        system.n_spin_orb, system.n_electrons,
                        det_space.determinants.size(), excitations.size(), max_rank));
        if (max_rank == 3 &&
            std::none_of(excitations.begin(), excitations.end(), [](const Excitation &exc)
                         { return exc.rank == 3; }))
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                log_tag,
                "Triple-excitation manifold is empty for this system; CCSDT reduces to CCSD.");
        }
        HartreeFock::Logger::blank();

        Eigen::VectorXd amplitudes =
            (seed == nullptr)
                ? build_initial_guess(system, excitations)
                : build_seeded_initial_guess(system, excitations, *seed);
        if (seed != nullptr)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                log_tag,
                "Using spin-orbital amplitude warm start from the staged tensor RCCSDT backend.");
        }
        const Eigen::VectorXd reference_vector = Eigen::VectorXd::Unit(
            static_cast<Eigen::Index>(det_space.determinants.size()),
            det_space.reference_index);

        const unsigned int max_iter =
            std::max(calculator._scf.get_max_cycles(calculator._shells.nbasis()), 100u);
        const double tol_energy = calculator._scf._tol_energy;
        const double tol_residual = calculator._scf._tol_density;
        const bool use_diis = calculator._scf._use_DIIS;
        const double damping = 0.6;

        AmplitudeDIIS diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));
        double previous_corr_energy = std::numeric_limits<double>::quiet_NaN();

        // Simple Jacobi/DIIS fixed-point solve for the projected CC equations:
        //   R_mu(t) = <Phi_mu| e^{-T} H e^{T} |Phi0> = 0
        // Residuals are divided by orbital-energy denominators as a lightweight
        // preconditioner, then optionally DIIS-extrapolated.
        for (unsigned int iter = 1; iter <= max_iter; ++iter)
        {
            const auto iter_start = std::chrono::steady_clock::now();

            // Similarity-transform action in determinant space:
            //   psi      = e^{T} |Phi0>
            //   sigma    = H psi
            //   bar_h_ref = e^{-T} sigma
            const Eigen::MatrixXd cluster = build_cluster_matrix(det_space, excitations, amplitudes);
            const Eigen::VectorXd psi = apply_exponential(cluster, reference_vector, +1.0, system.n_electrons);
            const Eigen::VectorXd sigma = det_space.hamiltonian * psi;
            const Eigen::VectorXd bar_h_ref = apply_exponential(cluster, sigma, -1.0, system.n_electrons);

            const double electronic_energy = bar_h_ref(det_space.reference_index);
            const double corr_energy =
                electronic_energy + calculator._nuclear_repulsion - calculator._results.total_energy;
            const Eigen::VectorXd residuals = build_projected_residuals(bar_h_ref, excitations);
            const double residual_rms = rms_norm(residuals);

            Eigen::VectorXd updated = amplitudes;
            for (Eigen::Index idx = 0; idx < updated.size(); ++idx)
                updated(idx) += damping * residuals(idx) /
                                excitations[static_cast<std::size_t>(idx)].denominator;

            const double update_rms = rms_norm(updated - amplitudes);

            // DIIS acts on the preconditioned amplitudes/residuals, mirroring the
            // tensor CC backends: keep the inexpensive Jacobi step as the base update,
            // then extrapolate once a small history has accumulated.
            diis.push(updated, residuals);
            if (use_diis && diis.ready())
            {
                auto diis_res = diis.extrapolate();
                if (diis_res)
                    updated = std::move(*diis_res);
            }

            const double delta_energy =
                std::isnan(previous_corr_energy) ? 0.0 : (corr_energy - previous_corr_energy);
            previous_corr_energy = corr_energy;
            amplitudes = std::move(updated);

            const double time_sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - iter_start).count();

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                log_tag + " Iter :",
                std::format(
                    "{:3d}  E_corr={:.10f}  dE={:+.3e}  rms(res)={:.3e}  rms(step)={:.3e}  diis={}  t={:.3f}s",
                    iter, corr_energy, delta_energy, residual_rms, update_rms, diis.size(), time_sec));

            if (std::abs(delta_energy) < tol_energy && residual_rms < tol_residual)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    log_tag,
                    std::format("Converged in {} iterations.", iter));
                return corr_energy;
            }
        }

        return std::unexpected(
            std::format("solve_determinant_cc: failed to converge in {} iterations.", max_iter));
    }

    std::expected<DeterminantCCResidualEvaluation, std::string>
    evaluate_determinant_rcc_residuals(
        const SpinOrbitalSystem &system,
        const ArbitraryOrderRCCAmplitudes &amplitudes,
        int max_rank)
    {
        if (max_rank < 1 || max_rank > 4)
            return std::unexpected("evaluate_determinant_rcc_residuals: max_rank must be in 1..4.");
        if (system.n_occ % 2 != 0 || system.n_virt % 2 != 0)
            return std::unexpected("evaluate_determinant_rcc_residuals: expected even spin-orbital counts.");

        const int n_occ = system.n_occ / 2;
        const int n_virt = system.n_virt / 2;
        for (int r = 1; r <= max_rank; ++r)
        {
            auto t_res = amplitudes.tensor(r);
            if (!t_res)
                return std::unexpected("evaluate_determinant_rcc_residuals: " + t_res.error());
        }

        auto det_space_res = build_determinant_space(system);
        if (!det_space_res)
            return std::unexpected(det_space_res.error());
        DeterminantSpace det_space = std::move(*det_space_res);
        det_space.hamiltonian = build_hamiltonian_matrix(system, det_space);

        auto excitation_res = build_excitation_list(system, det_space, max_rank);
        if (!excitation_res)
            return std::unexpected(excitation_res.error());
        const std::vector<Excitation> excitations = std::move(*excitation_res);

        // Map spin-orbital excitations <-> determinant-space excitation index.
        auto make_so_key = [](const std::vector<int> &occ_so, const std::vector<int> &virt_so) -> std::string
        {
            std::string key;
            key.reserve((occ_so.size() + virt_so.size()) * 3);
            for (int v : occ_so)
            {
                key += std::to_string(v);
                key.push_back(',');
            }
            key.push_back('|');
            for (int v : virt_so)
            {
                key += std::to_string(v);
                key.push_back(',');
            }
            return key;
        };

        std::unordered_map<std::string, std::size_t> exc_lookup;
        exc_lookup.reserve(excitations.size());
        for (std::size_t idx = 0; idx < excitations.size(); ++idx)
            exc_lookup[make_so_key(excitations[idx].occupied, excitations[idx].virtuals)] = idx;

        auto sort_with_parity = [](std::vector<int> &vals) -> double
        {
            double sgn = 1.0;
            for (std::size_t i = 0; i < vals.size(); ++i)
                for (std::size_t j = i + 1; j < vals.size(); ++j)
                    if (vals[i] > vals[j])
                    {
                        std::swap(vals[i], vals[j]);
                        sgn = -sgn;
                    }
            return sgn;
        };

        auto lookup_spatial_tensor = [&](int rank, const std::string &tag) -> std::expected<ConstDenseTensorView, std::string>
        {
            if (tag.empty())
                return amplitudes.tensor(rank);
            return amplitudes.sector_tensor(rank, tag);
        };

        auto eval_tensor_elem = [](const ConstDenseTensorView &view, const std::vector<int> &idx) -> double
        {
            std::size_t linear = 0;
            for (std::size_t k = 0; k < idx.size(); ++k)
                linear = linear * static_cast<std::size_t>(view.dims[k]) + static_cast<std::size_t>(idx[k]);
            return view.data[linear];
        };

        auto split_alpha_beta_with_sign = [](const std::vector<int> &so_list,
                                             int so_offset,
                                             bool flip_spins,
                                             std::vector<int> &spatial_out,
                                             int &n_alpha_out) -> double
        {
            const int r = static_cast<int>(so_list.size());
            std::vector<int> spins(static_cast<std::size_t>(r));
            std::vector<int> alphas;
            std::vector<int> betas;
            for (int k = 0; k < r; ++k)
            {
                const int so = so_list[static_cast<std::size_t>(k)];
                int s = spin_index(so);
                if (flip_spins)
                    s ^= 1;
                spins[static_cast<std::size_t>(k)] = s;
                const int sp = spatial_index(so - so_offset);
                if (s == 0)
                    alphas.push_back(sp);
                else
                    betas.push_back(sp);
            }
            // Number of inversions required to move all alpha slots before beta slots.
            int inv = 0;
            for (int u = 0; u < r; ++u)
                for (int v = u + 1; v < r; ++v)
                    if (spins[static_cast<std::size_t>(u)] == 1 &&
                        spins[static_cast<std::size_t>(v)] == 0)
                        ++inv;
            n_alpha_out = static_cast<int>(alphas.size());
            spatial_out.clear();
            spatial_out.insert(spatial_out.end(), alphas.begin(), alphas.end());
            spatial_out.insert(spatial_out.end(), betas.begin(), betas.end());
            return (inv % 2 == 0) ? 1.0 : -1.0;
        };

        // Populate spin-orbital excitation amplitudes from spin-adapted spatial blocks.
        Eigen::VectorXd amp_vec = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(excitations.size()));
        for (std::size_t idx = 0; idx < excitations.size(); ++idx)
        {
            const Excitation &exc = excitations[idx];
            const int r = exc.rank;
            int n_a_occ = 0;
            int n_a_virt = 0;
            for (int p : exc.occupied)
                if (spin_index(p) == 0)
                    ++n_a_occ;
            for (int q : exc.virtuals)
                if (spin_index(q) == 0)
                    ++n_a_virt;
            if (n_a_occ != n_a_virt)
                continue;

            const bool flip = (n_a_occ < r - n_a_occ);
            std::vector<int> occ_sp;
            std::vector<int> virt_sp;
            int n_a = 0;
            int n_a_v = 0;
            const double sgn_occ = split_alpha_beta_with_sign(exc.occupied, 0, flip, occ_sp, n_a);
            const double sgn_virt = split_alpha_beta_with_sign(exc.virtuals, system.n_occ, flip, virt_sp, n_a_v);
            const int n_b = r - n_a;
            const double sgn = sgn_occ * sgn_virt;

            double val = 0.0;
            if (r == 1)
            {
                auto v = lookup_spatial_tensor(1, "");
                if (!v)
                    return std::unexpected(v.error());
                val = eval_tensor_elem(*v, {occ_sp[0], virt_sp[0]});
            }
            else if (n_b == 0)
            {
                // All-alpha block reconstructed by bra-only antisymmetrization from
                // the (r-1 alpha, 1 beta) block (spin.py::_split_same_spin_amplitude).
                const std::string mixed_tag = (r == 4) ? "aaabaaab" : "";
                auto v = lookup_spatial_tensor(r, mixed_tag);
                if (v)
                {
                    std::vector<int> idx_buf = occ_sp;
                    idx_buf.resize(static_cast<std::size_t>(2 * r));
                    for (int q = r - 1; q >= 0; --q)
                    {
                        int pos = 0;
                        for (int x = 0; x < r; ++x)
                            if (x != q)
                                idx_buf[static_cast<std::size_t>(r + pos++)] = virt_sp[static_cast<std::size_t>(x)];
                        idx_buf[static_cast<std::size_t>(2 * r - 1)] = virt_sp[static_cast<std::size_t>(q)];
                        const double p_sgn = (((r - 1 - q) % 2) == 0) ? 1.0 : -1.0;
                        val += p_sgn * eval_tensor_elem(*v, idx_buf);
                    }
                }
            }
            else
            {
                std::string tag;
                if (r == 4 && n_a == 3)
                    tag = "aaabaaab";
                auto v = lookup_spatial_tensor(r, tag);
                if (v)
                {
                    std::vector<int> idx_buf = occ_sp;
                    idx_buf.insert(idx_buf.end(), virt_sp.begin(), virt_sp.end());
                    val = eval_tensor_elem(*v, idx_buf);
                }
            }

            amp_vec(static_cast<Eigen::Index>(idx)) = sgn * val;
        }

        // Exact determinant-space similarity transformation: e^{-T} H e^{T} |Phi_0>.
        const Eigen::VectorXd reference_vector = Eigen::VectorXd::Unit(
            static_cast<Eigen::Index>(det_space.determinants.size()),
            det_space.reference_index);
        const Eigen::MatrixXd cluster = build_cluster_matrix(det_space, excitations, amp_vec);
        const Eigen::VectorXd psi = apply_exponential(cluster, reference_vector, +1.0, system.n_electrons);
        const Eigen::VectorXd sigma = det_space.hamiltonian * psi;
        const Eigen::VectorXd bar_h_ref = apply_exponential(cluster, sigma, -1.0, system.n_electrons);
        const Eigen::VectorXd res_vec = build_projected_residuals(bar_h_ref, excitations);

        DeterminantCCResidualEvaluation out;
        out.electronic_energy = bar_h_ref(det_space.reference_index);

        auto project_block = [&](int rank, const std::string &spin_half) -> TensorND
        {
            std::vector<int> dims(static_cast<std::size_t>(2 * rank));
            for (int k = 0; k < rank; ++k)
                dims[static_cast<std::size_t>(k)] = n_occ;
            for (int k = 0; k < rank; ++k)
                dims[static_cast<std::size_t>(rank + k)] = n_virt;

            TensorND tensor(dims, 0.0);
            const std::size_t total = tensor.size();
            std::vector<int> coords(static_cast<std::size_t>(2 * rank), 0);

            for (std::size_t lin = 0; lin < total; ++lin)
            {
                std::size_t tmp = lin;
                for (int k = 2 * rank - 1; k >= 0; --k)
                {
                    coords[static_cast<std::size_t>(k)] = static_cast<int>(tmp % static_cast<std::size_t>(dims[static_cast<std::size_t>(k)]));
                    tmp /= static_cast<std::size_t>(dims[static_cast<std::size_t>(k)]);
                }

                std::vector<int> occ_so(static_cast<std::size_t>(rank));
                std::vector<int> virt_so(static_cast<std::size_t>(rank));
                for (int k = 0; k < rank; ++k)
                {
                    const int s = (spin_half[static_cast<std::size_t>(k)] == 'a') ? 0 : 1;
                    occ_so[static_cast<std::size_t>(k)] = 2 * coords[static_cast<std::size_t>(k)] + s;
                    virt_so[static_cast<std::size_t>(k)] =
                        system.n_occ + 2 * coords[static_cast<std::size_t>(rank + k)] + s;
                }

                bool pauli_zero = false;
                for (int u = 0; u < rank && !pauli_zero; ++u)
                    for (int v = u + 1; v < rank; ++v)
                        if (occ_so[static_cast<std::size_t>(u)] == occ_so[static_cast<std::size_t>(v)] ||
                            virt_so[static_cast<std::size_t>(u)] == virt_so[static_cast<std::size_t>(v)])
                        {
                            pauli_zero = true;
                            break;
                        }
                if (pauli_zero)
                    continue;

                const double sgn_o = sort_with_parity(occ_so);
                const double sgn_v = sort_with_parity(virt_so);
                auto it = exc_lookup.find(make_so_key(occ_so, virt_so));
                if (it != exc_lookup.end())
                    tensor.data[lin] = sgn_o * sgn_v * res_vec(static_cast<Eigen::Index>(it->second));
            }
            return tensor;
        };

        static const char *kRefSpinHalves[] = {"a", "ab", "aab", "aabb"};
        for (int rank = 1; rank <= max_rank; ++rank)
            out.residuals_by_rank.push_back(project_block(rank, kRefSpinHalves[rank - 1]));

        for (const auto &[sec_key, sec_tensor] : amplitudes.sectors)
        {
            (void)sec_tensor;
            const int r = sec_key.first;
            const std::string &tag = sec_key.second;
            if (r >= 1 && r <= max_rank && tag.size() == static_cast<std::size_t>(2 * r))
                out.sector_residuals.push_back({sec_key, project_block(r, tag.substr(0, static_cast<std::size_t>(r)))});
        }

        return out;
    }
} // namespace HartreeFock::Correlation::CC
