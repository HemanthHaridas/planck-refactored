#include "post_hf/cc/tensor_backend_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <format>
#include <limits>
#include <stdexcept>

#include "io/logging.h"
// run_rccgen: the arbitrary-order harness, where the generated kernels are correct.
#include "post_hf/cc/rccgen.h"
#include "post_hf/cc/determinant_space.h"
#include "post_hf/cc/diis.h"
#include "post_hf/integrals.h"

namespace
{
    [[nodiscard]] std::size_t binomial(std::size_t n, std::size_t k) noexcept
    {
        if (k > n)
            return 0;
        if (k == 0 || k == n)
            return 1;

        k = std::min(k, n - k);
        long double result = 1.0L;
        for (std::size_t i = 1; i <= k; ++i)
        {
            result *= static_cast<long double>(n - k + i);
            result /= static_cast<long double>(i);
            if (result > static_cast<long double>(std::numeric_limits<std::size_t>::max()))
                return std::numeric_limits<std::size_t>::max();
        }

        return static_cast<std::size_t>(std::llround(result));
    }
    using HartreeFock::Correlation::CC::AmplitudeDIIS;
    using HartreeFock::Correlation::CC::CanonicalRHFCCReference;
    using HartreeFock::Correlation::CC::RCCSDAmplitudes;
    using HartreeFock::Correlation::CC::RCCSDTAmplitudes;
    using HartreeFock::Correlation::CC::RHFReference;
    using HartreeFock::Correlation::CC::Tensor2D;
    using HartreeFock::Correlation::CC::Tensor4D;
    using HartreeFock::Correlation::CC::Tensor6D;
    using HartreeFock::Correlation::CC::TensorCCBlockCache;
    using HartreeFock::Correlation::CC::TensorRCCSDTState;
    using HartreeFock::Correlation::CC::TensorTriplesWorkspace;

    struct ProductionSpinOrbitalReference
    {
        int n_occ = 0;
        int n_virt = 0;
        Eigen::VectorXd eps_occ;
        Eigen::VectorXd eps_virt;
    };

    struct ProductionSpinOrbitalBlocks
    {
        Tensor4D oooo;
        Tensor4D ooov;
        Tensor4D oovv;
        Tensor4D ovov;
        Tensor4D ovvo;
        Tensor4D ovvv;
        Tensor4D vvvv;
    };

    struct ProductionSpinOrbitalChemistsBlocks
    {
        Tensor4D oooo;
        Tensor4D ooov;
        Tensor4D oovv;
        Tensor4D ovov;
        Tensor4D ovvo;
        Tensor4D ovvv;
        Tensor4D vvvv;
    };

    // These full-MO chemists-notation containers mirror the local PySCF
    // RCCSDT data flow closely enough that we can rebuild the larger-system
    // tensor solver around the same dressed-intermediate sequence later,
    // while still keeping the storage explicit and teachable in Planck.
    struct ProductionSpinOrbitalChemistsSystem
    {
        int n_mo = 0;
        int n_occ = 0;
        int n_virt = 0;
        Tensor2D fock; // [p,q] chemists/MO ordering
        Tensor4D eri;  // [p,r,q,s] to match PySCF eris.pppp storage
    };

    struct DressedSpinOrbitalSystem
    {
        Tensor2D fock; // [p,q]
        Tensor4D eri;  // [p,r,q,s] to match PySCF's t1_eris storage
    };

    struct DressedSinglesDoublesIntermediates
    {
        Tensor2D f_oo;
        Tensor2D f_vv;
        Tensor4D w_oooo;
        Tensor4D w_ovvo;
        Tensor4D w_ovov;
    };

    struct DressedTriplesIntermediates
    {
        Tensor2D f_oo;
        Tensor2D f_vv;
        Tensor4D w_oooo;
        Tensor4D w_ovvo;
        Tensor4D w_ovov;
        Tensor4D w_vooo;
        Tensor4D w_vvvo;
        Tensor4D w_vvvv;
    };

    struct TauCache
    {
        Tensor4D tau;
        Tensor4D tau_tilde;
    };

    struct RCCSDIntermediates
    {
        Tensor2D fae;
        Tensor2D fmi;
        Tensor2D fme;
        Tensor4D wmnij;
        Tensor4D wabef;
        Tensor4D wmbej;
    };

    struct RCCSDResiduals
    {
        Tensor2D r1;
        Tensor4D r2;
    };

    TauCache build_tau_cache(const RCCSDAmplitudes &amps);

    RCCSDIntermediates build_intermediates(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache);

    RCCSDResiduals build_residuals(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache,
        const RCCSDIntermediates &ints);

    struct TensorRCCSDResult
    {
        RCCSDAmplitudes amplitudes;
        double correlation_energy = 0.0;
        unsigned int iterations = 0;
    };

    struct TensorTriplesStageMetrics
    {
        unsigned int iterations = 0;
        unsigned int best_iteration = 0;
        bool converged = false;
        double sd_residual_rms = 0.0;
        double r3_rms = 0.0;
        double t3_step_rms = 0.0;
        double r1_feedback_rms = 0.0;
        double t1_step_rms = 0.0;
        double r2_feedback_rms = 0.0;
        double t2_step_rms = 0.0;
        double quality_score = 0.0;
        double estimated_correlation_energy = 0.0;
        double energy_change = 0.0;
    };

    [[nodiscard]] RCCSDTAmplitudes clone_rccsdt_amplitudes(
        const RCCSDTAmplitudes &src)
    {
        RCCSDTAmplitudes out{
            .t1 = Tensor2D(src.t1.dim1, src.t1.dim2, 0.0),
            .t2 = Tensor4D(src.t2.dim1, src.t2.dim2, src.t2.dim3, src.t2.dim4, 0.0),
            .t3 = Tensor6D(
                src.t3.dim1, src.t3.dim2, src.t3.dim3,
                src.t3.dim4, src.t3.dim5, src.t3.dim6, 0.0),
        };
        out.t1.data = src.t1.data;
        out.t2.data = src.t2.data;
        out.t3.data = src.t3.data;
        return out;
    }

    [[nodiscard]] double stage_quality_score(
        const TensorTriplesStageMetrics &metrics)
    {
        // The raw T3 -> R1/R2 correction norms are useful diagnostics, but
        // they are not standalone convergence criteria: in the full CCSDT
        // equations those terms are just one part of the SD residual. Use the
        // actual SD and T3 residual magnitudes, together with the step norms,
        // to rank staged iterates.
        return std::max(
            std::max(metrics.sd_residual_rms, metrics.r3_rms),
            std::max(
                std::max(metrics.t1_step_rms, metrics.t2_step_rms),
                metrics.t3_step_rms));
    }

    struct DeterminantBackstopDecision
    {
        bool enabled = false;
        int n_spin_orb = 0;
        std::size_t determinants = 0;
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

    [[nodiscard]] DeterminantBackstopDecision choose_determinant_backstop(
        const CanonicalRHFCCReference &reference) noexcept
    {
        constexpr int kMaxBackstopSpinOrbitals = 16;
        // NH3/STO-3G already lands at 8008 determinants, which is still
        // perfectly reasonable for the exact teaching backstop. Keep the cap
        // modest, but high enough to cover these small "real molecule"
        // examples while the pure tensor RCCSDT engine is still maturing.
        constexpr std::size_t kMaxBackstopDeterminants = 10000;

        const int n_spin_orb = 2 * reference.orbital_partition.n_mo;
        const int n_electrons = 2 * reference.orbital_partition.n_occ;
        const std::size_t ndet = binomial(
            static_cast<std::size_t>(n_spin_orb),
            static_cast<std::size_t>(n_electrons));

        return DeterminantBackstopDecision{
            .enabled = (n_spin_orb <= kMaxBackstopSpinOrbitals &&
                        ndet <= kMaxBackstopDeterminants),
            .n_spin_orb = n_spin_orb,
            .determinants = ndet,
        };
    }

    [[nodiscard]] double rms_norm(const Eigen::VectorXd &vec)
    {
        if (vec.size() == 0)
            return 0.0;
        return std::sqrt(vec.squaredNorm() / static_cast<double>(vec.size()));
    }

    [[nodiscard]] double triples_residual_rms(const Tensor6D &tensor)
    {
        if (tensor.data.empty())
            return 0.0;

        double sum_sq = 0.0;
        for (const double value : tensor.data)
            sum_sq += value * value;
        return std::sqrt(sum_sq / static_cast<double>(tensor.data.size()));
    }

    [[nodiscard]] double tensor_rms(const Tensor4D &tensor)
    {
        if (tensor.data.empty())
            return 0.0;

        double sum_sq = 0.0;
        for (const double value : tensor.data)
            sum_sq += value * value;
        return std::sqrt(sum_sq / static_cast<double>(tensor.data.size()));
    }

    [[nodiscard]] double tensor_rms(const Tensor2D &tensor)
    {
        if (tensor.data.empty())
            return 0.0;

        double sum_sq = 0.0;
        for (const double value : tensor.data)
            sum_sq += value * value;
        return std::sqrt(sum_sq / static_cast<double>(tensor.data.size()));
    }

    [[nodiscard]] double d3_on_demand(
        const CanonicalRHFCCReference &reference,
        int i, int j, int k,
        int a, int b, int c) noexcept
    {
        const RHFReference &base = reference.orbital_partition;
        return base.eps_occ(spatial_index(i)) +
               base.eps_occ(spatial_index(j)) +
               base.eps_occ(spatial_index(k)) -
               base.eps_virt(spatial_index(a)) -
               base.eps_virt(spatial_index(b)) -
               base.eps_virt(spatial_index(c));
    }

    constexpr std::array<std::array<int, 3>, 6> kPermutations3 = {{
        {{0, 1, 2}},
        {{0, 2, 1}},
        {{1, 0, 2}},
        {{1, 2, 0}},
        {{2, 0, 1}},
        {{2, 1, 0}},
    }};

    [[nodiscard]] double t3_p201(
        const Tensor6D &t3,
        int i, int j, int k,
        int a, int b, int c) noexcept
    {
        return 2.0 * t3(i, j, k, a, b, c) -
               t3(i, j, k, b, a, c) -
               t3(i, j, k, c, b, a);
    }

    [[nodiscard]] double t3_p422(
        const Tensor6D &t3,
        int i, int j, int k,
        int a, int b, int c) noexcept
    {
        return 4.0 * t3(i, j, k, a, b, c) -
               2.0 * t3(i, j, k, a, c, b) -
               2.0 * t3(i, j, k, b, a, c) +
               t3(i, j, k, b, c, a) +
               t3(i, j, k, c, a, b) -
               2.0 * t3(i, j, k, c, b, a);
    }

    ProductionSpinOrbitalReference build_spin_orbital_reference(
        const CanonicalRHFCCReference &reference)
    {
        const auto &base = reference.orbital_partition;
        ProductionSpinOrbitalReference so;
        so.n_occ = 2 * base.n_occ;
        so.n_virt = 2 * base.n_virt;
        so.eps_occ = Eigen::VectorXd(so.n_occ);
        so.eps_virt = Eigen::VectorXd(so.n_virt);

        // Start from the spatial-orbital RHF partition and duplicate each
        // orbital energy into alpha/beta spin-orbital slots.  The tensor CC
        // backend then works entirely in spin-orbital indexing even though the
        // source SCF reference is restricted.
        for (int i = 0; i < so.n_occ; ++i)
            so.eps_occ(i) = base.eps_occ(spatial_index(i));
        for (int a = 0; a < so.n_virt; ++a)
            so.eps_virt(a) = base.eps_virt(spatial_index(a));

        return so;
    }

    std::expected<void, std::string> enforce_spin_orbital_vvvv_memory_cap(
        const HartreeFock::Calculator &calculator,
        const ProductionSpinOrbitalReference &so_ref,
        std::string_view context)
    {
        const double cap_gb = calculator._scf._cc_max_memory_gb;
        if (cap_gb <= 0.0)
            return {};

        const long double nvirt = static_cast<long double>(so_ref.n_virt);
        const long double estimated_bytes =
            nvirt * nvirt * nvirt * nvirt * static_cast<long double>(sizeof(double));
        const long double cap_bytes =
            cap_gb * 1024.0L * 1024.0L * 1024.0L;
        if (estimated_bytes <= cap_bytes)
            return {};

        return std::unexpected(std::format(
            "{} would allocate an estimated {:.2f} GiB spin-orbital vvvv block, exceeding cc_max_memory_gb={:.2f}.",
            context,
            static_cast<double>(estimated_bytes / (1024.0L * 1024.0L * 1024.0L)),
            cap_gb));
    }

    std::expected<ProductionSpinOrbitalBlocks, std::string> build_spin_orbital_blocks(
        const HartreeFock::Calculator &calculator,
        const CanonicalRHFCCReference &reference,
        const TensorCCBlockCache &spatial)
    {
        const auto so = build_spin_orbital_reference(reference);
        if (auto cap_res = enforce_spin_orbital_vvvv_memory_cap(
                calculator,
                so,
                "Spin-orbital tensor expansion");
            !cap_res)
        {
            return std::unexpected(cap_res.error());
        }

        const auto occ = [](int i) noexcept -> int
        {
            return spatial_index(i);
        };
        const auto virt = [](int a) noexcept -> int
        {
            return spatial_index(a);
        };

        ProductionSpinOrbitalBlocks blocks{
            .oooo = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_occ, 0.0),
            .ooov = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_virt, 0.0),
            .oovv = Tensor4D(so.n_occ, so.n_occ, so.n_virt, so.n_virt, 0.0),
            .ovov = Tensor4D(so.n_occ, so.n_virt, so.n_occ, so.n_virt, 0.0),
            .ovvo = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_occ, 0.0),
            .ovvv = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_virt, 0.0),
            .vvvv = Tensor4D(so.n_virt, so.n_virt, so.n_virt, so.n_virt, 0.0),
        };

        // Expand each spatial block into antisymmetrized spin-orbital blocks.
        // The `same_spin` gates encode the RHF selection rule that a spatial
        // integral contributes only when the corresponding spin labels match,
        // and the second term in each assignment inserts the exchange piece.
        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int l = 0; l < so.n_occ; ++l)
                        blocks.oooo(i, j, k, l) =
                            (same_spin(i, k) && same_spin(j, l)
                                 ? spatial.oooo(occ(i), occ(k), occ(j), occ(l))
                                 : 0.0) -
                            (same_spin(i, l) && same_spin(j, k)
                                 ? spatial.oooo(occ(i), occ(l), occ(j), occ(k))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int a = 0; a < so.n_virt; ++a)
                        blocks.ooov(i, j, k, a) =
                            (same_spin(i, k) && same_spin(j, a)
                                 ? spatial.ooov(occ(i), occ(k), occ(j), virt(a))
                                 : 0.0) -
                            (same_spin(i, a) && same_spin(j, k)
                                 ? spatial.ooov(occ(j), occ(k), occ(i), virt(a))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int a = 0; a < so.n_virt; ++a)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.oovv(i, j, a, b) =
                            (same_spin(i, a) && same_spin(j, b)
                                 ? spatial.ovov(occ(i), virt(a), occ(j), virt(b))
                                 : 0.0) -
                            (same_spin(i, b) && same_spin(j, a)
                                 ? spatial.ovvo(occ(i), virt(b), virt(a), occ(j))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int j = 0; j < so.n_occ; ++j)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.ovov(i, a, j, b) =
                            (same_spin(i, j) && same_spin(a, b)
                                 ? spatial.oovv(occ(i), occ(j), virt(a), virt(b))
                                 : 0.0) -
                            (same_spin(i, b) && same_spin(a, j)
                                 ? spatial.ovvo(occ(i), virt(b), virt(a), occ(j))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int j = 0; j < so.n_occ; ++j)
                        blocks.ovvo(i, a, b, j) =
                            (same_spin(i, b) && same_spin(a, j)
                                 ? spatial.ovvo(occ(i), virt(b), virt(a), occ(j))
                                 : 0.0) -
                            (same_spin(i, j) && same_spin(a, b)
                                 ? spatial.oovv(occ(i), occ(j), virt(a), virt(b))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int c = 0; c < so.n_virt; ++c)
                        blocks.ovvv(i, a, b, c) =
                            (same_spin(i, b) && same_spin(a, c)
                                 ? spatial.ovvv(occ(i), virt(b), virt(a), virt(c))
                                 : 0.0) -
                            (same_spin(i, c) && same_spin(a, b)
                                 ? spatial.ovvv(occ(i), virt(c), virt(a), virt(b))
                                 : 0.0);

        for (int a = 0; a < so.n_virt; ++a)
            for (int b = 0; b < so.n_virt; ++b)
                for (int c = 0; c < so.n_virt; ++c)
                    for (int d = 0; d < so.n_virt; ++d)
                        blocks.vvvv(a, b, c, d) =
                            (same_spin(a, c) && same_spin(b, d)
                                 ? spatial.vvvv(virt(a), virt(c), virt(b), virt(d))
                                 : 0.0) -
                            (same_spin(a, d) && same_spin(b, c)
                                 ? spatial.vvvv(virt(a), virt(d), virt(b), virt(c))
                                 : 0.0);

        return blocks;
    }

    ProductionSpinOrbitalChemistsBlocks build_spin_orbital_chemists_blocks(
        const CanonicalRHFCCReference &reference,
        const TensorCCBlockCache &spatial)
    {
        const auto so = build_spin_orbital_reference(reference);

        const auto occ = [](int i) noexcept -> int
        {
            return spatial_index(i);
        };
        const auto virt = [](int a) noexcept -> int
        {
            return spatial_index(a);
        };

        ProductionSpinOrbitalChemistsBlocks blocks{
            .oooo = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_occ, 0.0),
            .ooov = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_virt, 0.0),
            .oovv = Tensor4D(so.n_occ, so.n_occ, so.n_virt, so.n_virt, 0.0),
            .ovov = Tensor4D(so.n_occ, so.n_virt, so.n_occ, so.n_virt, 0.0),
            .ovvo = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_occ, 0.0),
            .ovvv = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_virt, 0.0),
            .vvvv = Tensor4D(so.n_virt, so.n_virt, so.n_virt, so.n_virt, 0.0),
        };

        // This variant keeps plain chemists-notation Coulomb blocks without the
        // antisymmetrization step above.  The generated RCCSDT path and the
        // PySCF-aligned "dressed intermediate" experiments consume these raw
        // blocks directly and apply their own permutation algebra later.
        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int l = 0; l < so.n_occ; ++l)
                        blocks.oooo(i, j, k, l) =
                            (same_spin(i, k) && same_spin(j, l)
                                 ? spatial.oooo(occ(i), occ(k), occ(j), occ(l))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int a = 0; a < so.n_virt; ++a)
                        blocks.ooov(i, j, k, a) =
                            (same_spin(i, k) && same_spin(j, a)
                                 ? spatial.ooov(occ(i), occ(k), occ(j), virt(a))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int a = 0; a < so.n_virt; ++a)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.oovv(i, j, a, b) =
                            (same_spin(i, a) && same_spin(j, b)
                                 ? spatial.ovov(occ(i), virt(a), occ(j), virt(b))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int j = 0; j < so.n_occ; ++j)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.ovov(i, a, j, b) =
                            (same_spin(i, j) && same_spin(a, b)
                                 ? spatial.oovv(occ(i), occ(j), virt(a), virt(b))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int j = 0; j < so.n_occ; ++j)
                        blocks.ovvo(i, a, b, j) =
                            (same_spin(i, b) && same_spin(a, j)
                                 ? spatial.ovvo(occ(i), virt(b), virt(a), occ(j))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int c = 0; c < so.n_virt; ++c)
                        blocks.ovvv(i, a, b, c) =
                            (same_spin(i, b) && same_spin(a, c)
                                 ? spatial.ovvv(occ(i), virt(b), virt(a), virt(c))
                                 : 0.0);

        for (int a = 0; a < so.n_virt; ++a)
            for (int b = 0; b < so.n_virt; ++b)
                for (int c = 0; c < so.n_virt; ++c)
                    for (int d = 0; d < so.n_virt; ++d)
                        blocks.vvvv(a, b, c, d) =
                            (same_spin(a, c) && same_spin(b, d)
                                 ? spatial.vvvv(virt(a), virt(c), virt(b), virt(d))
                                 : 0.0);

        return blocks;
    }

    std::expected<ProductionSpinOrbitalChemistsSystem, std::string>
    build_spin_orbital_chemists_system(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const CanonicalRHFCCReference &reference)
    {
        std::vector<double> eri_local;
        const std::vector<double> &eri_ao =
            HartreeFock::Correlation::ensure_eri(
                calculator, shell_pairs, eri_local, "RCCSDT[TENSOR] :");

        const RHFReference &partition = reference.orbital_partition;
        const int nmo_spatial = partition.n_mo;
        const int nmo_so = 2 * nmo_spatial;
        const int nocc_so = 2 * partition.n_occ;
        const int nvirt_so = 2 * partition.n_virt;

        Eigen::MatrixXd c_full(partition.n_ao, partition.n_mo);
        c_full.leftCols(partition.n_occ) = partition.C_occ;
        c_full.rightCols(partition.n_virt) = partition.C_virt;
        const Eigen::MatrixXd fock_mo =
            c_full.transpose() * calculator._info._scf.alpha.fock * c_full;

        try
        {
            const std::vector<double> spatial_mo_eri =
                HartreeFock::Correlation::transform_eri(
                    eri_ao,
                    static_cast<std::size_t>(partition.n_ao),
                    c_full, c_full, c_full, c_full);
            Tensor4D spatial_pppp(
                nmo_spatial, nmo_spatial, nmo_spatial, nmo_spatial,
                spatial_mo_eri);

            ProductionSpinOrbitalChemistsSystem system{
                .n_mo = nmo_so,
                .n_occ = nocc_so,
                .n_virt = nvirt_so,
                .fock = Tensor2D(nmo_so, nmo_so, 0.0),
                .eri = Tensor4D(nmo_so, nmo_so, nmo_so, nmo_so, 0.0),
            };

            for (int p = 0; p < nmo_so; ++p)
                for (int q = 0; q < nmo_so; ++q)
                    system.fock(p, q) =
                        same_spin(p, q)
                            ? fock_mo(spatial_index(p), spatial_index(q))
                            : 0.0;

            // PySCF stores `eris.pppp` as `(p r | q s)`, i.e. the full
            // chemists tensor transposed to `[p,r,q,s]`.  Keeping that layout
            // here lets the later dressed-system builders follow the PySCF
            // equations directly without hidden index swaps.
            for (int p = 0; p < nmo_so; ++p)
                for (int r = 0; r < nmo_so; ++r)
                    for (int q = 0; q < nmo_so; ++q)
                        for (int s = 0; s < nmo_so; ++s)
                            system.eri(p, r, q, s) =
                                (same_spin(p, q) && same_spin(r, s))
                                    ? spatial_pppp(
                                          spatial_index(p),
                                          spatial_index(q),
                                          spatial_index(r),
                                          spatial_index(s))
                                    : 0.0;

            return system;
        }
        catch (const std::exception &ex)
        {
            return std::unexpected(
                "build_spin_orbital_chemists_system: " + std::string(ex.what()));
        }
    }

    std::expected<ProductionSpinOrbitalChemistsSystem, std::string>
    build_restricted_spatial_system(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const CanonicalRHFCCReference &reference)
    {
        std::vector<double> eri_local;
        const std::vector<double> &eri_ao =
            HartreeFock::Correlation::ensure_eri(
                calculator, shell_pairs, eri_local, "RCCSDT[TENSOR] :");

        const RHFReference &partition = reference.orbital_partition;
        Eigen::MatrixXd c_full(partition.n_ao, partition.n_mo);
        c_full.leftCols(partition.n_occ) = partition.C_occ;
        c_full.rightCols(partition.n_virt) = partition.C_virt;
        const Eigen::MatrixXd fock_mo =
            c_full.transpose() * calculator._info._scf.alpha.fock * c_full;

        try
        {
            const std::vector<double> spatial_mo_eri =
                HartreeFock::Correlation::transform_eri(
                    eri_ao,
                    static_cast<std::size_t>(partition.n_ao),
                    c_full, c_full, c_full, c_full);
            Tensor4D chemists(
                partition.n_mo, partition.n_mo, partition.n_mo, partition.n_mo,
                spatial_mo_eri);

            ProductionSpinOrbitalChemistsSystem system{
                .n_mo = partition.n_mo,
                .n_occ = partition.n_occ,
                .n_virt = partition.n_virt,
                .fock = Tensor2D(partition.n_mo, partition.n_mo, 0.0),
                .eri = Tensor4D(partition.n_mo, partition.n_mo, partition.n_mo, partition.n_mo, 0.0),
            };

            for (int p = 0; p < partition.n_mo; ++p)
                for (int q = 0; q < partition.n_mo; ++q)
                    system.fock(p, q) = fock_mo(p, q);

            // Store the restricted MO ERIs in the same `[p,r,q,s]` layout that
            // PySCF uses for `eris.pppp`, so the later dressed builders can
            // follow the local RCCSDT equations directly.
            for (int p = 0; p < partition.n_mo; ++p)
                for (int r = 0; r < partition.n_mo; ++r)
                    for (int q = 0; q < partition.n_mo; ++q)
                        for (int s = 0; s < partition.n_mo; ++s)
                            system.eri(p, r, q, s) = chemists(p, q, r, s);

            return system;
        }
        catch (const std::exception &ex)
        {
            return std::unexpected(
                "build_restricted_spatial_system: " + std::string(ex.what()));
        }
    }

    [[nodiscard]] DressedSpinOrbitalSystem build_dressed_spin_orbital_system(
        const ProductionSpinOrbitalChemistsSystem &system,
        const RCCSDTAmplitudes &amps)
    {
        Eigen::MatrixXd x = Eigen::MatrixXd::Identity(system.n_mo, system.n_mo);
        Eigen::MatrixXd y = Eigen::MatrixXd::Identity(system.n_mo, system.n_mo);
        for (int i = 0; i < system.n_occ; ++i)
            for (int a = 0; a < system.n_virt; ++a)
            {
                x(system.n_occ + a, i) -= amps.t1(i, a);
                y(i, system.n_occ + a) += amps.t1(i, a);
            }

        Tensor2D undressed_fock(system.n_mo, system.n_mo, 0.0);
        for (int r = 0; r < system.n_mo; ++r)
            for (int s = 0; s < system.n_mo; ++s)
            {
                double value = system.fock(r, s);
                for (int i = 0; i < system.n_occ; ++i)
                    for (int a = 0; a < system.n_virt; ++a)
                    {
                        const int va = system.n_occ + a;
                        value += 2.0 * system.eri(r, i, s, va) * amps.t1(i, a);
                        value -= system.eri(r, i, va, s) * amps.t1(i, a);
                    }
                undressed_fock(r, s) = value;
            }

        DressedSpinOrbitalSystem dressed{
            .fock = Tensor2D(system.n_mo, system.n_mo, 0.0),
            .eri = Tensor4D(system.n_mo, system.n_mo, system.n_mo, system.n_mo, 0.0),
        };

        for (int p = 0; p < system.n_mo; ++p)
            for (int q = 0; q < system.n_mo; ++q)
            {
                double value = 0.0;
                for (int r = 0; r < system.n_mo; ++r)
                    for (int s = 0; s < system.n_mo; ++s)
                        value += x(p, r) * undressed_fock(r, s) * y(q, s);
                dressed.fock(p, q) = value;
            }

        const Eigen::Index nmo = system.n_mo;
        const Eigen::Index nmo2 = nmo * nmo;
        const Eigen::Index nmo3 = nmo2 * nmo;
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        Tensor4D stage1(system.n_mo, system.n_mo, system.n_mo, system.n_mo, 0.0);
        Tensor4D stage2(system.n_mo, system.n_mo, system.n_mo, system.n_mo, 0.0);
        Tensor4D stage3(system.n_mo, system.n_mo, system.n_mo, system.n_mo, 0.0);

        {
            const Eigen::Map<const RowMat> eri_mat(system.eri.data.data(), nmo, nmo3);
            Eigen::Map<RowMat> s1_mat(stage1.data.data(), nmo, nmo3);
            s1_mat.noalias() = x * eri_mat;
        }
        for (int p = 0; p < system.n_mo; ++p)
        {
            const Eigen::Map<const RowMat> s1_p(
                stage1.data.data() + static_cast<std::size_t>(p) * nmo3, nmo, nmo2);
            Eigen::Map<RowMat> s2_p(
                stage2.data.data() + static_cast<std::size_t>(p) * nmo3, nmo, nmo2);
            s2_p.noalias() = x * s1_p;
        }
        for (Eigen::Index pr = 0; pr < nmo2; ++pr)
        {
            const Eigen::Map<const RowMat> s2_pr(
                stage2.data.data() + static_cast<std::size_t>(pr) * nmo2, nmo, nmo);
            Eigen::Map<RowMat> s3_pr(
                stage3.data.data() + static_cast<std::size_t>(pr) * nmo2, nmo, nmo);
            s3_pr.noalias() = y * s2_pr;
        }
        {
            const Eigen::Map<const RowMat> s3_mat(stage3.data.data(), nmo3, nmo);
            Eigen::Map<RowMat> out_mat(dressed.eri.data.data(), nmo3, nmo);
            out_mat.noalias() = s3_mat * y.transpose();
        }

        return dressed;
    }

    TauCache build_tau_cache(const RCCSDAmplitudes &amps)
    {
        TauCache out{
            .tau = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
            .tau_tilde = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
        };

        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                    {
                        const double pair =
                            amps.t1(i, a) * amps.t1(j, b) -
                            amps.t1(i, b) * amps.t1(j, a);
                        out.tau(i, j, a, b) = amps.t2(i, j, a, b) + pair;
                        out.tau_tilde(i, j, a, b) = amps.t2(i, j, a, b) + 0.5 * pair;
                    }

        return out;
    }

    RCCSDIntermediates build_intermediates(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache)
    {
        RCCSDIntermediates out{
            .fae = Tensor2D(reference.n_virt, reference.n_virt, 0.0),
            .fmi = Tensor2D(reference.n_occ, reference.n_occ, 0.0),
            .fme = Tensor2D(reference.n_occ, reference.n_virt, 0.0),
            .wmnij = Tensor4D(reference.n_occ, reference.n_occ, reference.n_occ, reference.n_occ, 0.0),
            .wabef = Tensor4D(reference.n_virt, reference.n_virt, reference.n_virt, reference.n_virt, 0.0),
            .wmbej = Tensor4D(reference.n_occ, reference.n_virt, reference.n_virt, reference.n_occ, 0.0),
        };

        for (int m = 0; m < reference.n_occ; ++m)
            for (int e = 0; e < reference.n_virt; ++e)
                for (int n = 0; n < reference.n_occ; ++n)
                    for (int f = 0; f < reference.n_virt; ++f)
                        out.fme(m, e) += amps.t1(n, f) * blocks.oovv(m, n, e, f);

        for (int a = 0; a < reference.n_virt; ++a)
            for (int e = 0; e < reference.n_virt; ++e)
            {
                double value = (a == e) ? reference.eps_virt(a) : 0.0;
                for (int m = 0; m < reference.n_occ; ++m)
                    for (int f = 0; f < reference.n_virt; ++f)
                        value += amps.t1(m, f) * blocks.ovvv(m, a, f, e);
                for (int m = 0; m < reference.n_occ; ++m)
                    for (int n = 0; n < reference.n_occ; ++n)
                        for (int f = 0; f < reference.n_virt; ++f)
                            value -= 0.5 * tau_cache.tau_tilde(m, n, a, f) * blocks.oovv(m, n, e, f);
                out.fae(a, e) = value;
            }

        for (int m = 0; m < reference.n_occ; ++m)
            for (int i = 0; i < reference.n_occ; ++i)
            {
                double value = (m == i) ? reference.eps_occ(i) : 0.0;
                for (int n = 0; n < reference.n_occ; ++n)
                    for (int e = 0; e < reference.n_virt; ++e)
                        value += amps.t1(n, e) * blocks.ooov(m, n, i, e);
                for (int n = 0; n < reference.n_occ; ++n)
                    for (int e = 0; e < reference.n_virt; ++e)
                        for (int f = 0; f < reference.n_virt; ++f)
                            value += 0.5 * tau_cache.tau_tilde(i, n, e, f) * blocks.oovv(m, n, e, f);
                out.fmi(m, i) = value;
            }

        for (int m = 0; m < reference.n_occ; ++m)
            for (int n = 0; n < reference.n_occ; ++n)
                for (int i = 0; i < reference.n_occ; ++i)
                    for (int j = 0; j < reference.n_occ; ++j)
                    {
                        double value = blocks.oooo(m, n, i, j);
                        for (int e = 0; e < reference.n_virt; ++e)
                            value += amps.t1(j, e) * blocks.ooov(m, n, i, e) -
                                     amps.t1(i, e) * blocks.ooov(m, n, j, e);
                        for (int e = 0; e < reference.n_virt; ++e)
                            for (int f = 0; f < reference.n_virt; ++f)
                                value += 0.25 * tau_cache.tau(i, j, e, f) * blocks.oovv(m, n, e, f);
                        out.wmnij(m, n, i, j) = value;
                    }

        for (int a = 0; a < reference.n_virt; ++a)
            for (int b = 0; b < reference.n_virt; ++b)
                for (int e = 0; e < reference.n_virt; ++e)
                    for (int f = 0; f < reference.n_virt; ++f)
                    {
                        double value = blocks.vvvv(a, b, e, f);
                        for (int m = 0; m < reference.n_occ; ++m)
                            value += amps.t1(m, b) * blocks.ovvv(m, a, e, f) -
                                     amps.t1(m, a) * blocks.ovvv(m, b, e, f);
                        for (int m = 0; m < reference.n_occ; ++m)
                            for (int n = 0; n < reference.n_occ; ++n)
                                value += 0.25 * tau_cache.tau(m, n, a, b) * blocks.oovv(m, n, e, f);
                        out.wabef(a, b, e, f) = value;
                    }

        for (int m = 0; m < reference.n_occ; ++m)
            for (int b = 0; b < reference.n_virt; ++b)
                for (int e = 0; e < reference.n_virt; ++e)
                    for (int j = 0; j < reference.n_occ; ++j)
                    {
                        double value = blocks.ovvo(m, b, e, j);
                        for (int f = 0; f < reference.n_virt; ++f)
                            value += amps.t1(j, f) * blocks.ovvv(m, b, e, f);
                        for (int n = 0; n < reference.n_occ; ++n)
                            value += amps.t1(n, b) * blocks.ooov(m, n, j, e);
                        for (int n = 0; n < reference.n_occ; ++n)
                            for (int f = 0; f < reference.n_virt; ++f)
                                value -= (0.5 * amps.t2(j, n, f, b) +
                                          amps.t1(j, f) * amps.t1(n, b)) *
                                         blocks.oovv(m, n, e, f);
                        out.wmbej(m, b, e, j) = value;
                    }

        return out;
    }

    RCCSDResiduals build_residuals(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache,
        const RCCSDIntermediates &ints)
    {
        RCCSDResiduals out{
            .r1 = Tensor2D(reference.n_occ, reference.n_virt, 0.0),
            .r2 = Tensor4D(reference.n_occ, reference.n_occ, reference.n_virt, reference.n_virt, 0.0),
        };

        for (int i = 0; i < reference.n_occ; ++i)
            for (int a = 0; a < reference.n_virt; ++a)
            {
                double value = 0.0;
                for (int e = 0; e < reference.n_virt; ++e)
                    value += amps.t1(i, e) * ints.fae(a, e);
                for (int m = 0; m < reference.n_occ; ++m)
                    value -= amps.t1(m, a) * ints.fmi(m, i);
                for (int m = 0; m < reference.n_occ; ++m)
                    for (int e = 0; e < reference.n_virt; ++e)
                        value += amps.t2(i, m, a, e) * ints.fme(m, e);
                for (int n = 0; n < reference.n_occ; ++n)
                    for (int f = 0; f < reference.n_virt; ++f)
                        value -= amps.t1(n, f) * blocks.ovov(n, a, i, f);
                for (int m = 0; m < reference.n_occ; ++m)
                    for (int e = 0; e < reference.n_virt; ++e)
                        for (int f = 0; f < reference.n_virt; ++f)
                            value -= 0.5 * amps.t2(i, m, e, f) * blocks.ovvv(m, a, e, f);
                for (int m = 0; m < reference.n_occ; ++m)
                    for (int n = 0; n < reference.n_occ; ++n)
                        for (int e = 0; e < reference.n_virt; ++e)
                            value += 0.5 * amps.t2(m, n, a, e) * blocks.ooov(n, m, i, e);
                out.r1(i, a) = value;
            }

        // F_be - 1/2 t_m^b F_me and F_mj + 1/2 t_j^e F_me (see ccsd.cpp build_residuals).
        Tensor2D fae2 = ints.fae;
        Tensor2D fmi2 = ints.fmi;
        for (int m = 0; m < reference.n_occ; ++m)
            for (int e = 0; e < reference.n_virt; ++e)
            {
                const double f = ints.fme(m, e);
                for (int b = 0; b < reference.n_virt; ++b)
                    fae2(b, e) -= 0.5 * amps.t1(m, b) * f;
                for (int j = 0; j < reference.n_occ; ++j)
                    fmi2(m, j) += 0.5 * amps.t1(j, e) * f;
            }

        for (int i = 0; i < reference.n_occ; ++i)
            for (int j = 0; j < reference.n_occ; ++j)
                for (int a = 0; a < reference.n_virt; ++a)
                    for (int b = 0; b < reference.n_virt; ++b)
                    {
                        double value = blocks.oovv(i, j, a, b);
                        for (int e = 0; e < reference.n_virt; ++e)
                            value += amps.t2(i, j, a, e) * fae2(b, e) -
                                     amps.t2(i, j, b, e) * fae2(a, e);
                        for (int m = 0; m < reference.n_occ; ++m)
                            value -= amps.t2(i, m, a, b) * fmi2(m, j) -
                                     amps.t2(j, m, a, b) * fmi2(m, i);
                        for (int m = 0; m < reference.n_occ; ++m)
                            for (int n = 0; n < reference.n_occ; ++n)
                                value += 0.5 * tau_cache.tau(m, n, a, b) * ints.wmnij(m, n, i, j);
                        for (int e = 0; e < reference.n_virt; ++e)
                            for (int f = 0; f < reference.n_virt; ++f)
                                value += 0.5 * tau_cache.tau(i, j, e, f) * ints.wabef(a, b, e, f);
                        for (int m = 0; m < reference.n_occ; ++m)
                            for (int e = 0; e < reference.n_virt; ++e)
                            {
                                value += amps.t2(i, m, a, e) * ints.wmbej(m, b, e, j);
                                value -= amps.t2(i, m, b, e) * ints.wmbej(m, a, e, j);
                                value -= amps.t2(j, m, a, e) * ints.wmbej(m, b, e, i);
                                value += amps.t2(j, m, b, e) * ints.wmbej(m, a, e, i);

                                // Match PySCF GCCSD's P(ij)P(ab) antisymmetrized
                                // T1*T1*ovov correction exactly in the spin-orbital
                                // warm-start residual.
                                value += amps.t1(i, e) * amps.t1(m, a) * blocks.ovov(m, b, j, e);
                                value -= amps.t1(i, e) * amps.t1(m, b) * blocks.ovov(m, a, j, e);
                                value -= amps.t1(j, e) * amps.t1(m, a) * blocks.ovov(m, b, i, e);
                                value += amps.t1(j, e) * amps.t1(m, b) * blocks.ovov(m, a, i, e);
                            }
                        // GCCSD keeps the singles-driven ovvv and ooov pieces
                        // explicit in R2 rather than absorbing them into Wmbej.
                        for (int e = 0; e < reference.n_virt; ++e)
                        {
                            value += amps.t1(i, e) * blocks.ovvv(j, e, b, a);
                            value -= amps.t1(j, e) * blocks.ovvv(i, e, b, a);
                        }
                        for (int m = 0; m < reference.n_occ; ++m)
                        {
                            value -= amps.t1(m, a) * blocks.ooov(i, j, m, b);
                            value += amps.t1(m, b) * blocks.ooov(i, j, m, a);
                        }
                        out.r2(i, j, a, b) = value;
                    }

        return out;
    }

    [[nodiscard]] DressedSinglesDoublesIntermediates
    build_dressed_sd_intermediates(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedSpinOrbitalSystem &dressed,
        const Tensor4D &t2)
    {
        DressedSinglesDoublesIntermediates ints{
            .f_oo = Tensor2D(system.n_occ, system.n_occ, 0.0),
            .f_vv = Tensor2D(system.n_virt, system.n_virt, 0.0),
            .w_oooo = Tensor4D(system.n_occ, system.n_occ, system.n_occ, system.n_occ, 0.0),
            .w_ovvo = Tensor4D(system.n_occ, system.n_virt, system.n_virt, system.n_occ, 0.0),
            .w_ovov = Tensor4D(system.n_occ, system.n_virt, system.n_occ, system.n_virt, 0.0),
        };
        const auto virt = [&system](int a) noexcept
        {
            return system.n_occ + a;
        };

        for (int b = 0; b < system.n_virt; ++b)
            for (int c = 0; c < system.n_virt; ++c)
            {
                double value = dressed.fock(virt(b), virt(c));
                for (int k = 0; k < system.n_occ; ++k)
                    for (int l = 0; l < system.n_occ; ++l)
                        for (int d = 0; d < system.n_virt; ++d)
                        {
                            value -= 2.0 * dressed.eri(k, l, virt(d), virt(c)) * t2(k, l, d, b);
                            value += dressed.eri(k, l, virt(c), virt(d)) * t2(k, l, d, b);
                        }
                ints.f_vv(b, c) = value;
            }

        for (int k = 0; k < system.n_occ; ++k)
            for (int j = 0; j < system.n_occ; ++j)
            {
                double value = dressed.fock(k, j);
                for (int l = 0; l < system.n_occ; ++l)
                    for (int c = 0; c < system.n_virt; ++c)
                        for (int d = 0; d < system.n_virt; ++d)
                        {
                            value += 2.0 * dressed.eri(l, k, virt(c), virt(d)) * t2(l, j, c, d);
                            value -= dressed.eri(l, k, virt(d), virt(c)) * t2(l, j, c, d);
                        }
                ints.f_oo(k, j) = value;
            }

        for (int k = 0; k < system.n_occ; ++k)
            for (int l = 0; l < system.n_occ; ++l)
                for (int i = 0; i < system.n_occ; ++i)
                    for (int j = 0; j < system.n_occ; ++j)
                    {
                        double value = dressed.eri(k, l, i, j);
                        for (int c = 0; c < system.n_virt; ++c)
                            for (int d = 0; d < system.n_virt; ++d)
                                value += dressed.eri(k, l, virt(c), virt(d)) * t2(i, j, c, d);
                        ints.w_oooo(k, l, i, j) = value;
                    }

        for (int k = 0; k < system.n_occ; ++k)
            for (int a = 0; a < system.n_virt; ++a)
                for (int c = 0; c < system.n_virt; ++c)
                    for (int i = 0; i < system.n_occ; ++i)
                    {
                        double value = -dressed.eri(k, virt(a), virt(c), i);
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int d = 0; d < system.n_virt; ++d)
                            {
                                value -= dressed.eri(k, l, virt(c), virt(d)) * t2(i, l, a, d);
                                value += 0.5 * dressed.eri(k, l, virt(d), virt(c)) * t2(i, l, a, d);
                                value += 0.5 * dressed.eri(k, l, virt(c), virt(d)) * t2(i, l, d, a);
                            }
                        ints.w_ovvo(k, a, c, i) = value;
                    }

        for (int k = 0; k < system.n_occ; ++k)
            for (int a = 0; a < system.n_virt; ++a)
                for (int i = 0; i < system.n_occ; ++i)
                    for (int c = 0; c < system.n_virt; ++c)
                    {
                        double value = -dressed.eri(k, virt(a), i, virt(c));
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int d = 0; d < system.n_virt; ++d)
                                value += 0.5 * dressed.eri(k, l, virt(d), virt(c)) * t2(l, i, a, d);
                        ints.w_ovov(k, a, i, c) = value;
                    }

        return ints;
    }

    [[nodiscard]] RCCSDResiduals build_dressed_sd_residuals(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedSpinOrbitalSystem &dressed,
        const DressedSinglesDoublesIntermediates &ints,
        const RCCSDAmplitudes &amps)
    {
        RCCSDResiduals residuals{
            .r1 = Tensor2D(system.n_occ, system.n_virt, 0.0),
            .r2 = Tensor4D(system.n_occ, system.n_occ, system.n_virt, system.n_virt, 0.0),
        };
        const auto virt = [&system](int a) noexcept
        {
            return system.n_occ + a;
        };

        Tensor4D c_t2(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0);
        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                        c_t2(i, j, a, b) = 2.0 * amps.t2(i, j, a, b) - amps.t2(i, j, b, a);

        for (int i = 0; i < system.n_occ; ++i)
            for (int a = 0; a < system.n_virt; ++a)
            {
                double value = dressed.fock(virt(a), i);
                for (int k = 0; k < system.n_occ; ++k)
                    for (int c = 0; c < system.n_virt; ++c)
                        value += dressed.fock(k, virt(c)) * c_t2(i, k, a, c);
                for (int k = 0; k < system.n_occ; ++k)
                    for (int c = 0; c < system.n_virt; ++c)
                        for (int d = 0; d < system.n_virt; ++d)
                            value += dressed.eri(virt(a), k, virt(c), virt(d)) *
                                     c_t2(i, k, c, d);
                for (int k = 0; k < system.n_occ; ++k)
                    for (int l = 0; l < system.n_occ; ++l)
                        for (int c = 0; c < system.n_virt; ++c)
                            value -= dressed.eri(k, l, i, virt(c)) * c_t2(k, l, a, c);
                residuals.r1(i, a) = value;
            }

        for (int i = 0; i < system.n_occ; ++i)
            for (int j = 0; j < system.n_occ; ++j)
                for (int a = 0; a < system.n_virt; ++a)
                    for (int b = 0; b < system.n_virt; ++b)
                    {
                        double value = 0.5 * dressed.eri(virt(a), virt(b), i, j);
                        for (int c = 0; c < system.n_virt; ++c)
                            value += ints.f_vv(b, c) * amps.t2(i, j, a, c);
                        for (int k = 0; k < system.n_occ; ++k)
                            value -= ints.f_oo(k, j) * amps.t2(i, k, a, b);
                        for (int c = 0; c < system.n_virt; ++c)
                            for (int d = 0; d < system.n_virt; ++d)
                                value += 0.5 * dressed.eri(virt(a), virt(b), virt(c), virt(d)) *
                                         amps.t2(i, j, c, d);
                        for (int k = 0; k < system.n_occ; ++k)
                            for (int l = 0; l < system.n_occ; ++l)
                                value += 0.5 * ints.w_oooo(k, l, i, j) * amps.t2(k, l, a, b);
                        for (int k = 0; k < system.n_occ; ++k)
                            for (int c = 0; c < system.n_virt; ++c)
                            {
                                value += ints.w_ovov(k, a, j, c) * amps.t2(i, k, c, b);
                                value -= 2.0 * ints.w_ovvo(k, a, c, i) * amps.t2(k, j, c, b);
                                value += ints.w_ovov(k, a, i, c) * amps.t2(k, j, c, b);
                                value += ints.w_ovvo(k, a, c, i) * amps.t2(j, k, c, b);
                            }
                        residuals.r2(i, j, a, b) = value;
                    }

        return residuals;
    }

    double compute_rccsd_correlation_energy(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps)
    {
        double energy = 0.0;
        for (int i = 0; i < reference.n_occ; ++i)
            for (int j = 0; j < reference.n_occ; ++j)
                for (int a = 0; a < reference.n_virt; ++a)
                    for (int b = 0; b < reference.n_virt; ++b)
                    {
                        const double gijab = blocks.oovv(i, j, a, b);
                        energy += 0.25 * gijab * amps.t2(i, j, a, b);
                        energy += 0.5 * gijab * amps.t1(i, a) * amps.t1(j, b);
                    }
        return energy;
    }

    double compute_rccsdt_stage_correlation_energy(
        const ProductionSpinOrbitalReference &reference,
        const ProductionSpinOrbitalBlocks &blocks,
        const RCCSDTAmplitudes &amps)
    {
        double energy = 0.0;
        for (int i = 0; i < reference.n_occ; ++i)
            for (int j = 0; j < reference.n_occ; ++j)
                for (int a = 0; a < reference.n_virt; ++a)
                    for (int b = 0; b < reference.n_virt; ++b)
                    {
                        const double gijab = blocks.oovv(i, j, a, b);
                        energy += 0.25 * gijab * amps.t2(i, j, a, b);
                        energy += 0.5 * gijab * amps.t1(i, a) * amps.t1(j, b);
                    }
        return energy;
    }

    Eigen::VectorXd pack_amplitudes(const RCCSDAmplitudes &amps)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(amps.t1.size() + amps.t2.size()));
        Eigen::Index offset = 0;
        for (const double value : amps.t1.data)
            packed(offset++) = value;
        for (const double value : amps.t2.data)
            packed(offset++) = value;
        return packed;
    }

    void unpack_amplitudes(const Eigen::VectorXd &packed, RCCSDAmplitudes &amps)
    {
        Eigen::Index offset = 0;
        for (double &value : amps.t1.data)
            value = packed(offset++);
        for (double &value : amps.t2.data)
            value = packed(offset++);
    }

    Eigen::VectorXd pack_residuals(const RCCSDResiduals &residuals)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(residuals.r1.size() + residuals.r2.size()));
        Eigen::Index offset = 0;
        for (const double value : residuals.r1.data)
            packed(offset++) = value;
        for (const double value : residuals.r2.data)
            packed(offset++) = value;
        return packed;
    }

    Eigen::VectorXd pack_rccsdt_amplitudes(const RCCSDTAmplitudes &amps)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(
            amps.t1.size() + amps.t2.size() + amps.t3.size()));
        Eigen::Index offset = 0;
        for (const double value : amps.t1.data)
            packed(offset++) = value;
        for (const double value : amps.t2.data)
            packed(offset++) = value;
        for (const double value : amps.t3.data)
            packed(offset++) = value;
        return packed;
    }

    void unpack_rccsdt_amplitudes(
        const Eigen::VectorXd &packed,
        RCCSDTAmplitudes &amps)
    {
        Eigen::Index offset = 0;
        for (double &value : amps.t1.data)
            value = packed(offset++);
        for (double &value : amps.t2.data)
            value = packed(offset++);
        for (double &value : amps.t3.data)
            value = packed(offset++);
    }

    Eigen::VectorXd pack_rccsdt_stage_residuals(
        const RCCSDResiduals &sd_residuals,
        const Tensor6D &r3)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(
            sd_residuals.r1.size() + sd_residuals.r2.size() + r3.size()));
        Eigen::Index offset = 0;
        for (const double value : sd_residuals.r1.data)
            packed(offset++) = value;
        for (const double value : sd_residuals.r2.data)
            packed(offset++) = value;
        for (const double value : r3.data)
            packed(offset++) = value;
        return packed;
    }

    void initialize_mp2_guess(
        const ProductionSpinOrbitalBlocks &blocks,
        const TensorRCCSDTState &prepared,
        RCCSDAmplitudes &amps)
    {
        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                        amps.t2(i, j, a, b) = blocks.oovv(i, j, a, b) /
                                              prepared.denominators.d2(
                                                  spatial_index(i), spatial_index(j),
                                                  spatial_index(a), spatial_index(b));
    }

    std::expected<TensorRCCSDResult, std::string> run_tensor_rccsd_stage(
        HartreeFock::Calculator &calculator,
        const TensorRCCSDTState &state)
    {
        const ProductionSpinOrbitalReference so_ref = build_spin_orbital_reference(state.reference);
        auto so_blocks_res = build_spin_orbital_blocks(calculator, state.reference, state.mo_blocks);
        if (!so_blocks_res)
            return std::unexpected(so_blocks_res.error());
        const ProductionSpinOrbitalBlocks so_blocks = std::move(*so_blocks_res);

        RCCSDAmplitudes amps{
            .t1 = Tensor2D(so_ref.n_occ, so_ref.n_virt, 0.0),
            .t2 = Tensor4D(so_ref.n_occ, so_ref.n_occ, so_ref.n_virt, so_ref.n_virt, 0.0),
        };
        initialize_mp2_guess(so_blocks, state, amps);

        const unsigned int max_iter =
            std::max(calculator._scf.get_max_cycles(calculator._shells.nbasis()), 100u);
        const double tol_energy = calculator._scf._tol_energy;
        const double tol_residual = calculator._scf._tol_density;
        const bool use_diis = calculator._scf._use_DIIS;
        const double damping = std::clamp(calculator._scf._cc_damping, 0.0, 1.0);

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSDT[TENSOR] :",
            std::format(
                "Stage-1 RCCSD warm start dimensions: nocc={} nvirt={} (kernels={})",
                so_ref.n_occ,
                so_ref.n_virt,
                "hand-optimized"));

        AmplitudeDIIS diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));
        double energy = compute_rccsd_correlation_energy(so_ref, so_blocks, amps);
        double previous_energy = energy;

        for (unsigned int iter = 1; iter <= max_iter; ++iter)
        {
            const auto iter_start = std::chrono::steady_clock::now();

            const TauCache tau_cache = build_tau_cache(amps);
            const RCCSDIntermediates ints = build_intermediates(
                so_ref, so_blocks, amps, tau_cache);
            const RCCSDResiduals residuals = build_residuals(
                so_ref, so_blocks, amps, tau_cache, ints);
            const Eigen::VectorXd residual_vec = pack_residuals(residuals);
            const double residual_rms = rms_norm(residual_vec);

            Eigen::VectorXd current = pack_amplitudes(amps);
            Eigen::VectorXd updated = current;

            Eigen::Index offset = 0;
            for (int i = 0; i < so_ref.n_occ; ++i)
                for (int a = 0; a < so_ref.n_virt; ++a)
                {
                    updated(offset) += damping * residuals.r1(i, a) /
                                       state.denominators.d1(spatial_index(i), spatial_index(a));
                    ++offset;
                }

            for (int i = 0; i < so_ref.n_occ; ++i)
                for (int j = 0; j < so_ref.n_occ; ++j)
                    for (int a = 0; a < so_ref.n_virt; ++a)
                        for (int b = 0; b < so_ref.n_virt; ++b)
                        {
                            updated(offset) += damping * residuals.r2(i, j, a, b) /
                                               state.denominators.d2(
                                                   spatial_index(i), spatial_index(j),
                                                   spatial_index(a), spatial_index(b));
                            ++offset;
                        }

            const Eigen::VectorXd update_delta = updated - current;
            const double update_rms = rms_norm(update_delta);

            diis.push(updated, residual_vec);
            if (use_diis && diis.ready())
            {
                auto diis_res = diis.extrapolate();
                if (diis_res)
                    updated = std::move(*diis_res);
            }

            unpack_amplitudes(updated, amps);
            energy = compute_rccsd_correlation_energy(so_ref, so_blocks, amps);
            const double delta_energy = energy - previous_energy;
            previous_energy = energy;

            const double time_sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - iter_start).count();

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[TENSOR-RCCSD] :",
                std::format(
                    "{:3d}  E_corr={:.10f}  dE={:+.3e}  rms(res)={:.3e}  rms(step)={:.3e}  diis={}  kernel={}  t={:.3f}s",
                    iter,
                    energy,
                    delta_energy,
                    residual_rms,
                    update_rms,
                    diis.size(),
                    "native",
                    time_sec));

            if (std::abs(delta_energy) < tol_energy && residual_rms < tol_residual)
            {
                return TensorRCCSDResult{
                    .amplitudes = std::move(amps),
                    .correlation_energy = energy,
                    .iterations = iter,
                };
            }
        }

        return std::unexpected(
            std::format("run_tensor_rccsd_stage: failed to converge in {} iterations.", max_iter));
    }

    void seed_triples_from_rccsd(
        const TensorRCCSDResult &rccsd,
        TensorTriplesWorkspace &triples)
    {
        for (std::size_t idx = 0; idx < rccsd.amplitudes.t1.data.size(); ++idx)
            triples.amplitudes.t1.data[idx] = rccsd.amplitudes.t1.data[idx];
        for (std::size_t idx = 0; idx < rccsd.amplitudes.t2.data.size(); ++idx)
            triples.amplitudes.t2.data[idx] = rccsd.amplitudes.t2.data[idx];
    }

    [[nodiscard]] RCCSDTAmplitudes project_rccsd_warm_start_to_restricted(
        const TensorRCCSDResult &rccsd,
        const RHFReference &reference)
    {
        RCCSDTAmplitudes amps{
            .t1 = Tensor2D(reference.n_occ, reference.n_virt, 0.0),
            .t2 = Tensor4D(reference.n_occ, reference.n_occ, reference.n_virt, reference.n_virt, 0.0),
            .t3 = Tensor6D(
                reference.n_occ, reference.n_occ, reference.n_occ,
                reference.n_virt, reference.n_virt, reference.n_virt, 0.0),
        };

        for (int i = 0; i < reference.n_occ; ++i)
            for (int a = 0; a < reference.n_virt; ++a)
            {
                const double alpha = rccsd.amplitudes.t1(2 * i, 2 * a);
                const double beta = rccsd.amplitudes.t1(2 * i + 1, 2 * a + 1);
                amps.t1(i, a) = 0.5 * (alpha + beta);
            }

        for (int i = 0; i < reference.n_occ; ++i)
            for (int j = 0; j < reference.n_occ; ++j)
                for (int a = 0; a < reference.n_virt; ++a)
                    for (int b = 0; b < reference.n_virt; ++b)
                    {
                        const double ab =
                            rccsd.amplitudes.t2(2 * i, 2 * j + 1, 2 * a, 2 * b + 1);
                        const double ba =
                            rccsd.amplitudes.t2(2 * i + 1, 2 * j, 2 * a + 1, 2 * b);
                        amps.t2(i, j, a, b) = 0.5 * (ab + ba);
                    }

        return amps;
    }

    [[nodiscard]] double restricted_d1(
        const RHFReference &reference,
        int i, int a) noexcept
    {
        return reference.eps_occ(i) - reference.eps_virt(a);
    }

    [[nodiscard]] double restricted_d2(
        const RHFReference &reference,
        int i, int j,
        int a, int b) noexcept
    {
        return reference.eps_occ(i) + reference.eps_occ(j) -
               reference.eps_virt(a) - reference.eps_virt(b);
    }

    [[nodiscard]] double restricted_d3(
        const RHFReference &reference,
        int i, int j, int k,
        int a, int b, int c) noexcept
    {
        return reference.eps_occ(i) + reference.eps_occ(j) + reference.eps_occ(k) -
               reference.eps_virt(a) - reference.eps_virt(b) - reference.eps_virt(c);
    }

    [[nodiscard]] RCCSDAmplitudes extract_sd_amplitudes(
        const TensorTriplesWorkspace &triples)
    {
        RCCSDAmplitudes amps{
            .t1 = Tensor2D(
                triples.amplitudes.t1.dim1,
                triples.amplitudes.t1.dim2,
                0.0),
            .t2 = Tensor4D(
                triples.amplitudes.t2.dim1,
                triples.amplitudes.t2.dim2,
                triples.amplitudes.t2.dim3,
                triples.amplitudes.t2.dim4,
                0.0),
        };

        amps.t1.data = triples.amplitudes.t1.data;
        amps.t2.data = triples.amplitudes.t2.data;
        return amps;
    }

    void store_sd_amplitudes(
        const RCCSDAmplitudes &amps,
        TensorTriplesWorkspace &triples)
    {
        triples.amplitudes.t1.data = amps.t1.data;
        triples.amplitudes.t2.data = amps.t2.data;
    }

    void add_dressed_triples_feedback_into_sd_residuals(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedSpinOrbitalSystem &dressed,
        const RCCSDTAmplitudes &amps,
        RCCSDResiduals &residuals)
    {
        const auto virt = [&system](int a) noexcept
        {
            return system.n_occ + a;
        };

        for (int i = 0; i < system.n_occ; ++i)
            for (int a = 0; a < system.n_virt; ++a)
            {
                double corr = 0.0;
                for (int j = 0; j < system.n_occ; ++j)
                    for (int k = 0; k < system.n_occ; ++k)
                        for (int b = 0; b < system.n_virt; ++b)
                            for (int c = 0; c < system.n_virt; ++c)
                                corr += 0.5 *
                                        dressed.eri(j, k, virt(b), virt(c)) *
                                        t3_p422(amps.t3, k, i, j, c, a, b);
                residuals.r1(i, a) += corr;
            }

        for (int i = 0; i < system.n_occ; ++i)
            for (int j = 0; j < system.n_occ; ++j)
                for (int a = 0; a < system.n_virt; ++a)
                    for (int b = 0; b < system.n_virt; ++b)
                    {
                        double corr = 0.0;
                        for (int k = 0; k < system.n_occ; ++k)
                            for (int c = 0; c < system.n_virt; ++c)
                                corr += 0.5 * dressed.fock(k, virt(c)) *
                                        t3_p201(amps.t3, k, i, j, c, a, b);
                        for (int k = 0; k < system.n_occ; ++k)
                            for (int c = 0; c < system.n_virt; ++c)
                                for (int d = 0; d < system.n_virt; ++d)
                                    corr += dressed.eri(virt(b), k, virt(c), virt(d)) *
                                            t3_p201(amps.t3, k, i, j, d, a, c);
                        for (int k = 0; k < system.n_occ; ++k)
                            for (int l = 0; l < system.n_occ; ++l)
                                for (int c = 0; c < system.n_virt; ++c)
                                    corr -= dressed.eri(k, l, j, virt(c)) *
                                            t3_p201(amps.t3, l, i, k, c, a, b);
                        residuals.r2(i, j, a, b) += corr;
                    }
    }

    [[nodiscard]] DressedTriplesIntermediates build_dressed_triples_intermediates(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedSpinOrbitalSystem &dressed,
        const DressedSinglesDoublesIntermediates &sd_ints,
        const Tensor4D &t2)
    {
        DressedTriplesIntermediates ints{
            .f_oo = Tensor2D(sd_ints.f_oo.dim1, sd_ints.f_oo.dim2, 0.0),
            .f_vv = Tensor2D(sd_ints.f_vv.dim1, sd_ints.f_vv.dim2, 0.0),
            .w_oooo = Tensor4D(
                sd_ints.w_oooo.dim1, sd_ints.w_oooo.dim2,
                sd_ints.w_oooo.dim3, sd_ints.w_oooo.dim4, 0.0),
            .w_ovvo = Tensor4D(system.n_occ, system.n_virt, system.n_virt, system.n_occ, 0.0),
            .w_ovov = Tensor4D(system.n_occ, system.n_virt, system.n_occ, system.n_virt, 0.0),
            .w_vooo = Tensor4D(system.n_virt, system.n_occ, system.n_occ, system.n_occ, 0.0),
            .w_vvvo = Tensor4D(system.n_virt, system.n_virt, system.n_virt, system.n_occ, 0.0),
            .w_vvvv = Tensor4D(system.n_virt, system.n_virt, system.n_virt, system.n_virt, 0.0),
        };
        ints.f_oo.data = sd_ints.f_oo.data;
        ints.f_vv.data = sd_ints.f_vv.data;
        ints.w_oooo.data = sd_ints.w_oooo.data;

        const auto virt = [&system](int a) noexcept
        {
            return system.n_occ + a;
        };

        Tensor4D c_t2(t2.dim1, t2.dim2, t2.dim3, t2.dim4, 0.0);
        for (int i = 0; i < t2.dim1; ++i)
            for (int j = 0; j < t2.dim2; ++j)
                for (int a = 0; a < t2.dim3; ++a)
                    for (int b = 0; b < t2.dim4; ++b)
                        c_t2(i, j, a, b) = 2.0 * t2(i, j, a, b) - t2(i, j, b, a);

        for (int a = 0; a < system.n_virt; ++a)
            for (int b = 0; b < system.n_virt; ++b)
                for (int d = 0; d < system.n_virt; ++d)
                    for (int e = 0; e < system.n_virt; ++e)
                    {
                        double value = dressed.eri(virt(a), virt(b), virt(d), virt(e));
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int m = 0; m < system.n_occ; ++m)
                                value += dressed.eri(l, m, virt(d), virt(e)) * t2(l, m, a, b);
                        ints.w_vvvv(a, b, d, e) = value;
                    }

        for (int a = 0; a < system.n_virt; ++a)
            for (int l = 0; l < system.n_occ; ++l)
                for (int i = 0; i < system.n_occ; ++i)
                    for (int j = 0; j < system.n_occ; ++j)
                    {
                        double value = dressed.eri(virt(a), l, i, j);
                        for (int d = 0; d < system.n_virt; ++d)
                            value += dressed.fock(l, virt(d)) * t2(i, j, a, d);
                        for (int m = 0; m < system.n_occ; ++m)
                            for (int d = 0; d < system.n_virt; ++d)
                            {
                                value += dressed.eri(m, l, virt(d), j) * c_t2(m, i, d, a);
                                value -= 0.5 * dressed.eri(m, l, j, virt(d)) * c_t2(m, i, d, a);
                                value -= 0.5 * dressed.eri(m, l, j, virt(d)) * t2(i, m, d, a);
                                value -= dressed.eri(m, l, i, virt(d)) * t2(j, m, d, a);
                            }
                        for (int d = 0; d < system.n_virt; ++d)
                            for (int e = 0; e < system.n_virt; ++e)
                                value += dressed.eri(virt(a), l, virt(d), virt(e)) * t2(i, j, d, e);
                        ints.w_vooo(a, l, i, j) = value;
                    }

        for (int a = 0; a < system.n_virt; ++a)
            for (int b = 0; b < system.n_virt; ++b)
                for (int d = 0; d < system.n_virt; ++d)
                    for (int j = 0; j < system.n_occ; ++j)
                    {
                        double value = dressed.eri(virt(a), virt(b), virt(d), j);
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int e = 0; e < system.n_virt; ++e)
                            {
                                value += dressed.eri(l, virt(a), virt(e), virt(d)) * c_t2(l, j, e, b);
                                value -= 0.5 * dressed.eri(l, virt(a), virt(d), virt(e)) * c_t2(l, j, e, b);
                                value -= 0.5 * dressed.eri(l, virt(a), virt(d), virt(e)) * t2(j, l, e, b);
                                value -= dressed.eri(l, virt(b), virt(d), virt(e)) * t2(j, l, e, a);
                            }
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int m = 0; m < system.n_occ; ++m)
                                value += dressed.eri(l, m, virt(d), j) * t2(l, m, a, b);
                        ints.w_vvvo(a, b, d, j) = value;
                    }

        for (int l = 0; l < system.n_occ; ++l)
            for (int a = 0; a < system.n_virt; ++a)
                for (int d = 0; d < system.n_virt; ++d)
                    for (int i = 0; i < system.n_occ; ++i)
                    {
                        // Match PySCF RCCSDT `intermediates_t3` exactly.  The
                        // triples path uses a different dressed W_ovvo than the
                        // SD equations:
                        // W_ovvo = 2 * t1_eris[o,v,v,o]
                        //        -     t1_eris[o,v,o,v]^T_{id}
                        //        + 2 * t1_eris[o,o,v,v] * t2
                        //        -     t1_eris[o,o,v,v]^T_{de} * t2
                        double value =
                            2.0 * dressed.eri(l, virt(a), virt(d), i) -
                            dressed.eri(l, virt(a), i, virt(d));
                        for (int m = 0; m < system.n_occ; ++m)
                            for (int e = 0; e < system.n_virt; ++e)
                            {
                                const double c_t2 = 2.0 * t2(m, i, e, a) -
                                                    t2(m, i, a, e);
                                value +=
                                    2.0 * dressed.eri(m, l, virt(e), virt(d)) *
                                    c_t2;
                                value -=
                                    dressed.eri(m, l, virt(d), virt(e)) *
                                    c_t2;
                            }
                        ints.w_ovvo(l, a, d, i) = value;
                    }

        for (int l = 0; l < system.n_occ; ++l)
            for (int a = 0; a < system.n_virt; ++a)
                for (int i = 0; i < system.n_occ; ++i)
                    for (int d = 0; d < system.n_virt; ++d)
                    {
                        // Match PySCF RCCSDT `intermediates_t3` exactly:
                        // W_ovov = t1_eris[o,v,o,v] - t1_eris[o,o,v,v]^T_{de} * t2
                        double value = dressed.eri(l, virt(a), i, virt(d));
                        for (int m = 0; m < system.n_occ; ++m)
                            for (int e = 0; e < system.n_virt; ++e)
                                value -= dressed.eri(m, l, virt(d), virt(e)) *
                                         t2(i, m, e, a);
                        ints.w_ovov(l, a, i, d) = value;
                    }

        return ints;
    }

    void add_dressed_triples_feedback_into_triples_intermediates(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedSpinOrbitalSystem &dressed,
        const Tensor6D &t3,
        DressedTriplesIntermediates &ints)
    {
        const auto virt = [&system](int a) noexcept
        {
            return system.n_occ + a;
        };

        for (int a = 0; a < system.n_virt; ++a)
            for (int l = 0; l < system.n_occ; ++l)
                for (int i = 0; i < system.n_occ; ++i)
                    for (int j = 0; j < system.n_occ; ++j)
                    {
                        double corr = 0.0;
                        for (int m = 0; m < system.n_occ; ++m)
                            for (int d = 0; d < system.n_virt; ++d)
                                for (int e = 0; e < system.n_virt; ++e)
                                    corr += dressed.eri(l, m, virt(d), virt(e)) *
                                            t3_p201(t3, m, i, j, e, a, d);
                        ints.w_vooo(a, l, i, j) += corr;
                    }

        for (int a = 0; a < system.n_virt; ++a)
            for (int b = 0; b < system.n_virt; ++b)
                for (int d = 0; d < system.n_virt; ++d)
                    for (int j = 0; j < system.n_occ; ++j)
                    {
                        double corr = 0.0;
                        for (int l = 0; l < system.n_occ; ++l)
                            for (int m = 0; m < system.n_occ; ++m)
                                for (int e = 0; e < system.n_virt; ++e)
                                    corr -= dressed.eri(l, m, virt(d), virt(e)) *
                                            t3_p201(t3, m, j, l, e, b, a);
                        ints.w_vvvo(a, b, d, j) += corr;
                    }
    }

    void build_dressed_triples_residual(
        const ProductionSpinOrbitalChemistsSystem &system,
        const DressedTriplesIntermediates &ints,
        const RCCSDTAmplitudes &amps,
        TensorTriplesWorkspace &triples)
    {
        if (!triples.allocated)
            return;

        const int no = system.n_occ;
        const int nv = system.n_virt;
        const Eigen::Index nv_i = nv;
        const Eigen::Index nv2 = nv_i * nv_i;
        const Eigen::Index nv3 = nv2 * nv_i;
        const Eigen::Index no_i = no;
        const Eigen::Index no2 = no_i * no_i;
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        std::fill(triples.r3.data.begin(), triples.r3.data.end(), 0.0);
        if (no == 0 || nv == 0)
            return;

        // 1. O(no^5 * nv^3) w_oooo * t3 contraction via a single BLAS3 DGEMM:
        //    W_oooo(lm, ij) -> G_oooo(ij, k*abc) = w_oooo^T * t3(lm, k*abc)
        Tensor6D oooo_t3(no, no, no, nv, nv, nv, 0.0);
        {
            const Eigen::Map<const RowMat> w_oooo_mat(ints.w_oooo.data.data(), no2, no2);
            const Eigen::Map<const RowMat> t3_mat(amps.t3.data.data(), no2, no_i * nv3);
            Eigen::Map<RowMat> out_mat(oooo_t3.data.data(), no2, no_i * nv3);
            out_mat.noalias() = w_oooo_mat.transpose() * t3_mat;
        }

        // 2. O(no^4 * nv^3) f_oo * t3 contraction via a single BLAS3 DGEMM:
        //    foo_t3(i, j, k, a, b, c) = Σ_l f_oo(l, i) * t3(l, j, k, a, b, c)
        Tensor6D foo_t3(no, no, no, nv, nv, nv, 0.0);
        {
            const Eigen::Map<const RowMat> f_oo_mat(ints.f_oo.data.data(), no_i, no_i);
            const Eigen::Map<const RowMat> t3_l_mat(amps.t3.data.data(), no_i, no2 * nv3);
            Eigen::Map<RowMat> foo_out(foo_t3.data.data(), no_i, no2 * nv3);
            foo_out.noalias() = f_oo_mat.transpose() * t3_l_mat;
        }

        // 3. O(no^4 * nv^4) w_ovvo * t3_p201 and w_ovov * t3 contractions via two BLAS3 DGEMMs.
        const Eigen::Index nov = no_i * nv_i;
        const Eigen::Index no2_nv2 = no2 * nv2;
        RowMat B_ovvo(nov, no2_nv2);
        RowMat A_ovov(nov, no2_nv2);
        {
            RowMat W_ovvo(nov, nov), W_ovov(nov, nov);
            RowMat T_p201(nov, no2_nv2), T_ld(nov, no2_nv2);
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int p = 0; p < no; ++p)
                for (int x = 0; x < nv; ++x)
                {
                    const Eigen::Index row = static_cast<Eigen::Index>(p) * nv_i + x;
                    for (int l = 0; l < no; ++l)
                        for (int d = 0; d < nv; ++d)
                        {
                            const Eigen::Index col = static_cast<Eigen::Index>(l) * nv_i + d;
                            W_ovvo(row, col) = 0.5 * ints.w_ovvo(l, x, d, p);
                            W_ovov(row, col) = ints.w_ovov(l, x, p, d);
                        }
                }
#ifdef USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int l = 0; l < no; ++l)
                for (int d = 0; d < nv; ++d)
                {
                    const Eigen::Index row = static_cast<Eigen::Index>(l) * nv_i + d;
                    for (int q = 0; q < no; ++q)
                        for (int r = 0; r < no; ++r)
                            for (int y = 0; y < nv; ++y)
                                for (int z = 0; z < nv; ++z)
                                {
                                    const Eigen::Index col =
                                        ((static_cast<Eigen::Index>(q) * no_i + r) * nv_i + y) * nv_i + z;
                                    T_p201(row, col) = t3_p201(amps.t3, l, q, r, d, y, z);
                                    T_ld(row, col) = amps.t3(q, l, r, d, y, z);
                                }
                }
            B_ovvo.noalias() = W_ovvo * T_p201;
            A_ovov.noalias() = W_ovov * T_ld;
        }

        // Pre-pack w_vvvo(:, :, :, j) -> (nv^2 x nv) and w_vooo(:, :, p, q) -> (nv x no)
        std::vector<RowMat> w_vvvo_j(static_cast<std::size_t>(no), RowMat(nv2, nv_i));
        for (int j = 0; j < no; ++j)
            for (int a = 0; a < nv; ++a)
                for (int b = 0; b < nv; ++b)
                    for (int d = 0; d < nv; ++d)
                        w_vvvo_j[static_cast<std::size_t>(j)](
                            static_cast<Eigen::Index>(a) * nv_i + b, d) = ints.w_vvvo(a, b, d, j);

        std::vector<RowMat> w_vooo_pq(static_cast<std::size_t>(no2), RowMat(nv_i, no_i));
        for (int p = 0; p < no; ++p)
            for (int q = 0; q < no; ++q)
            {
                RowMat &mat = w_vooo_pq[static_cast<std::size_t>(p) * no + q];
                for (int a = 0; a < nv; ++a)
                    for (int l = 0; l < no; ++l)
                        mat(a, l) = ints.w_vooo(a, l, p, q);
            }

        const Eigen::Map<const RowMat> f_vv_mat(ints.f_vv.data.data(), nv_i, nv_i);
        const Eigen::Map<const RowMat> w_vvvv_mat(ints.w_vvvv.data.data(), nv2, nv2);

        // 4. Parallelize over (i, j, k): each (i, j, k) owns a disjoint nv^3
        //    slice of triples.r3 and evaluates w_vvvv*t3, f_vv*t3, w_vvvo*t2,
        //    and w_vooo*t2 via BLAS3 DGEMMs.
#ifdef USE_OPENMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
        for (int i = 0; i < no; ++i)
            for (int j = 0; j < no; ++j)
                for (int k = 0; k < no; ++k)
                {
                    auto t3_off = [no_i, nv3](int p, int q, int r) noexcept -> std::size_t
                    {
                        return ((static_cast<std::size_t>(p) * no_i + q) * no_i + r) * static_cast<std::size_t>(nv3);
                    };
                    auto t2_mat = [&](int p, int q) noexcept
                    {
                        const std::size_t off = (static_cast<std::size_t>(p) * no_i + q) * static_cast<std::size_t>(nv2);
                        return Eigen::Map<const RowMat>(amps.t2.data.data() + off, nv_i, nv_i);
                    };

                    const std::size_t ijk_off = t3_off(i, j, k);
                    Eigen::Map<RowMat> r3_ijk(triples.r3.data.data() + ijk_off, nv2, nv_i);

                    // First w_vvvv * t3 term: w_vvvv(ab, de) * t3(ijk, de, c)
                    const Eigen::Map<const RowMat> t3_ijk(amps.t3.data.data() + ijk_off, nv2, nv_i);
                    r3_ijk.noalias() = w_vvvv_mat * t3_ijk;

                    // Second and third w_vvvv * t3 terms via GEMM on symmetrized slabs
                    RowMat t3_ikj(nv2, nv_i), t3_jki(nv2, nv_i);
                    for (int d = 0; d < nv; ++d)
                        for (int e = 0; e < nv; ++e)
                        {
                            const Eigen::Index de = static_cast<Eigen::Index>(d) * nv_i + e;
                            for (int x = 0; x < nv; ++x)
                            {
                                t3_ikj(de, x) = 0.5 * (amps.t3(i, k, j, d, e, x) + amps.t3(k, i, j, e, d, x));
                                t3_jki(de, x) = 0.5 * (amps.t3(j, k, i, d, e, x) + amps.t3(k, j, i, e, d, x));
                            }
                        }
                    RowMat w_ac = w_vvvv_mat * t3_ikj;
                    RowMat w_bc = w_vvvv_mat * t3_jki;

                    // f_vv * t3 terms (nv x nv^2)
                    const Eigen::Map<const RowMat> t3_ijk_v(amps.t3.data.data() + ijk_off, nv_i, nv2);
                    const Eigen::Map<const RowMat> t3_jik_v(amps.t3.data.data() + t3_off(j, i, k), nv_i, nv2);
                    const Eigen::Map<const RowMat> t3_kji_v(amps.t3.data.data() + t3_off(k, j, i), nv_i, nv2);
                    const RowMat fvv_a = f_vv_mat * t3_ijk_v;
                    const RowMat fvv_b = f_vv_mat * t3_jik_v;
                    const RowMat fvv_c = f_vv_mat * t3_kji_v;

                    // 6 w_vvvo * t2 terms (nv^2 x nv)
                    const RowMat vvvo_ab_c = w_vvvo_j[j] * t2_mat(i, k);
                    const RowMat vvvo_ac_b = w_vvvo_j[k] * t2_mat(i, j);
                    const RowMat vvvo_ba_c = w_vvvo_j[i] * t2_mat(j, k);
                    const RowMat vvvo_bc_a = w_vvvo_j[k] * t2_mat(j, i);
                    const RowMat vvvo_ca_b = w_vvvo_j[i] * t2_mat(k, j);
                    const RowMat vvvo_cb_a = w_vvvo_j[j] * t2_mat(k, i);

                    // 6 w_vooo * t2 terms (nv x nv^2)
                    auto t2_l_yz = [&](int r_occ)
                    {
                        RowMat m(no_i, nv2);
                        for (int l = 0; l < no; ++l)
                            for (int y = 0; y < nv; ++y)
                                for (int z = 0; z < nv; ++z)
                                    m(l, static_cast<Eigen::Index>(y) * nv_i + z) = amps.t2(l, r_occ, y, z);
                        return m;
                    };
                    const RowMat t2_lk = t2_l_yz(k);
                    const RowMat t2_lj = t2_l_yz(j);
                    const RowMat t2_li = t2_l_yz(i);
                    const RowMat vooo_a_ij = w_vooo_pq[static_cast<std::size_t>(i) * no + j] * t2_lk;
                    const RowMat vooo_a_ik = w_vooo_pq[static_cast<std::size_t>(i) * no + k] * t2_lj;
                    const RowMat vooo_b_ji = w_vooo_pq[static_cast<std::size_t>(j) * no + i] * t2_lk;
                    const RowMat vooo_b_jk = w_vooo_pq[static_cast<std::size_t>(j) * no + k] * t2_li;
                    const RowMat vooo_c_ki = w_vooo_pq[static_cast<std::size_t>(k) * no + i] * t2_lj;
                    const RowMat vooo_c_kj = w_vooo_pq[static_cast<std::size_t>(k) * no + j] * t2_li;

                    auto B_val = [&](int p, int q, int r, int x, int y, int z) noexcept -> double
                    {
                        return B_ovvo(
                            static_cast<Eigen::Index>(p) * nv_i + x,
                            ((static_cast<Eigen::Index>(q) * no_i + r) * nv_i + y) * nv_i + z);
                    };
                    auto A_val = [&](int p, int q, int r, int x, int y, int z) noexcept -> double
                    {
                        return A_ovov(
                            static_cast<Eigen::Index>(p) * nv_i + x,
                            ((static_cast<Eigen::Index>(q) * no_i + r) * nv_i + y) * nv_i + z);
                    };

                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                            for (int c = 0; c < nv; ++c)
                            {
                                const Eigen::Index ab = static_cast<Eigen::Index>(a) * nv_i + b;
                                const Eigen::Index ac = static_cast<Eigen::Index>(a) * nv_i + c;
                                const Eigen::Index ba = static_cast<Eigen::Index>(b) * nv_i + a;
                                const Eigen::Index bc = static_cast<Eigen::Index>(b) * nv_i + c;
                                const Eigen::Index ca = static_cast<Eigen::Index>(c) * nv_i + a;
                                const Eigen::Index cb = static_cast<Eigen::Index>(c) * nv_i + b;

                                double value =
                                    triples.r3(i, j, k, a, b, c) +
                                    w_ac(ac, b) +
                                    w_bc(bc, a) +
                                    oooo_t3(i, j, k, a, b, c) +
                                    oooo_t3(i, k, j, a, c, b) +
                                    oooo_t3(j, k, i, b, c, a) +
                                    vvvo_ab_c(ab, c) + vvvo_ac_b(ac, b) +
                                    vvvo_ba_c(ba, c) + vvvo_bc_a(bc, a) +
                                    vvvo_ca_b(ca, b) + vvvo_cb_a(cb, a) +
                                    fvv_a(a, bc) + fvv_b(b, ac) + fvv_c(c, ba) -
                                    vooo_a_ij(a, bc) - vooo_a_ik(a, cb) -
                                    vooo_b_ji(b, ac) - vooo_b_jk(b, ca) -
                                    vooo_c_ki(c, ab) - vooo_c_kj(c, ba) -
                                    foo_t3(i, j, k, a, b, c) -
                                    foo_t3(j, i, k, b, a, c) -
                                    foo_t3(k, j, i, c, b, a) +
                                    B_val(i, j, k, a, b, c) +
                                    B_val(j, i, k, b, a, c) +
                                    B_val(k, j, i, c, b, a) -
                                    A_val(i, j, k, b, a, c) - A_val(i, k, j, c, a, b) -
                                    0.5 * (A_val(i, j, k, a, b, c) + A_val(i, k, j, a, c, b)) -
                                    A_val(j, i, k, a, b, c) - A_val(j, k, i, c, b, a) -
                                    0.5 * (A_val(j, i, k, b, a, c) + A_val(j, k, i, b, c, a)) -
                                    A_val(k, i, j, a, c, b) - A_val(k, j, i, b, c, a) -
                                    0.5 * (A_val(k, i, j, c, a, b) + A_val(k, j, i, c, b, a));

                                triples.r3(i, j, k, a, b, c) = value;
                            }
                }
    }

    void apply_restricted_t3_permutation_symmetry(Tensor6D &tensor)
    {
        Tensor6D original(
            tensor.dim1, tensor.dim2, tensor.dim3,
            tensor.dim4, tensor.dim5, tensor.dim6, 0.0);
        original.data = tensor.data;

#ifdef USE_OPENMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
        for (int i = 0; i < tensor.dim1; ++i)
            for (int j = 0; j < tensor.dim2; ++j)
                for (int k = 0; k < tensor.dim3; ++k)
                    for (int a = 0; a < tensor.dim4; ++a)
                        for (int b = 0; b < tensor.dim5; ++b)
                            for (int c = 0; c < tensor.dim6; ++c)
                            {
                                const int occ[3] = {i, j, k};
                                const int virt[3] = {a, b, c};

                                double simultaneous_sum = 0.0;
                                for (const auto &occ_perm : kPermutations3)
                                {
                                    simultaneous_sum += original(
                                        occ[occ_perm[0]],
                                        occ[occ_perm[1]],
                                        occ[occ_perm[2]],
                                        virt[occ_perm[0]],
                                        virt[occ_perm[1]],
                                        virt[occ_perm[2]]);
                                }
                                tensor(i, j, k, a, b, c) = simultaneous_sum;
                            }
    }

    void apply_restricted_t3_p3_full(Tensor6D &tensor)
    {
        Tensor6D permuted(
            tensor.dim1, tensor.dim2, tensor.dim3,
            tensor.dim4, tensor.dim5, tensor.dim6, 0.0);
        permuted.data = tensor.data;

#ifdef USE_OPENMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
        for (int i = 0; i < tensor.dim1; ++i)
            for (int j = 0; j < tensor.dim2; ++j)
                for (int k = 0; k < tensor.dim3; ++k)
                    for (int a = 0; a < tensor.dim4; ++a)
                        for (int b = 0; b < tensor.dim5; ++b)
                            for (int c = 0; c < tensor.dim6; ++c)
                            {
                                const int virt[3] = {a, b, c};
                                double total_sum = 0.0;
                                for (const auto &virt_perm : kPermutations3)
                                    total_sum += permuted(
                                        i, j, k,
                                        virt[virt_perm[0]],
                                        virt[virt_perm[1]],
                                        virt[virt_perm[2]]);
                                tensor(i, j, k, a, b, c) =
                                    permuted(i, j, k, a, b, c) - total_sum / 6.0;
                            }
    }

    void purify_restricted_t3(Tensor6D &tensor)
    {
#ifdef USE_OPENMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
        for (int i = 0; i < tensor.dim1; ++i)
            for (int j = 0; j < tensor.dim2; ++j)
                for (int k = 0; k < tensor.dim3; ++k)
                    for (int a = 0; a < tensor.dim4; ++a)
                        for (int b = 0; b < tensor.dim5; ++b)
                            for (int c = 0; c < tensor.dim6; ++c)
                                if ((i == j && j == k) || (a == b && b == c))
                                    tensor(i, j, k, a, b, c) = 0.0;
    }

    void restore_restricted_t3_structure(Tensor6D &tensor)
    {
        apply_restricted_t3_permutation_symmetry(tensor);
        apply_restricted_t3_p3_full(tensor);
        purify_restricted_t3(tensor);
    }

    void restore_restricted_t2_from_unique(Tensor4D &t2)
    {
        for (int i = 0; i < t2.dim1; ++i)
            for (int a = 0; a < t2.dim3; ++a)
                for (int b = 0; b < t2.dim4; ++b)
                    t2(i, i, a, b) *= 0.5;

        Tensor4D original(t2.dim1, t2.dim2, t2.dim3, t2.dim4, 0.0);
        original.data = t2.data;
        for (int i = 0; i < t2.dim1; ++i)
            for (int j = 0; j < t2.dim2; ++j)
                for (int a = 0; a < t2.dim3; ++a)
                    for (int b = 0; b < t2.dim4; ++b)
                        t2(i, j, a, b) += original(j, i, b, a);
    }

    void restore_restricted_t3_from_unique(Tensor6D &t3)
    {
        for (int i = 0; i < t3.dim1; ++i)
            for (int j = 0; j < t3.dim2; ++j)
                for (int k = 0; k < t3.dim3; ++k)
                {
                    const bool all_equal = (i == j && j == k);
                    const bool two_equal =
                        !all_equal && (i == j || j == k || i == k);
                    if (!two_equal && !all_equal)
                        continue;
                    const double scale = all_equal ? (1.0 / 6.0) : 0.5;
                    for (int a = 0; a < t3.dim4; ++a)
                        for (int b = 0; b < t3.dim5; ++b)
                            for (int c = 0; c < t3.dim6; ++c)
                                t3(i, j, k, a, b, c) *= scale;
                }

        apply_restricted_t3_permutation_symmetry(t3);
        purify_restricted_t3(t3);
    }

    [[nodiscard]] std::size_t restricted_unique_rccsdt_size(
        const RCCSDTAmplitudes &amps) noexcept
    {
        const std::size_t nocc = static_cast<std::size_t>(amps.t1.dim1);
        const std::size_t nvirt = static_cast<std::size_t>(amps.t1.dim2);
        const std::size_t t1_size = nocc * nvirt;
        const std::size_t t2_size = (nocc * (nocc + 1) / 2) * nvirt * nvirt;
        const std::size_t t3_size =
            (nocc * (nocc + 1) * (nocc + 2) / 6) * nvirt * nvirt * nvirt;
        return t1_size + t2_size + t3_size;
    }

    Eigen::VectorXd pack_restricted_unique_rccsdt_amplitudes(
        const RCCSDTAmplitudes &amps)
    {
        Eigen::VectorXd packed(
            static_cast<Eigen::Index>(restricted_unique_rccsdt_size(amps)));
        Eigen::Index offset = 0;

        for (const double value : amps.t1.data)
            packed(offset++) = value;

        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = i; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                        packed(offset++) = amps.t2(i, j, a, b);

        for (int i = 0; i < amps.t3.dim1; ++i)
            for (int j = i; j < amps.t3.dim2; ++j)
                for (int k = j; k < amps.t3.dim3; ++k)
                    for (int a = 0; a < amps.t3.dim4; ++a)
                        for (int b = 0; b < amps.t3.dim5; ++b)
                            for (int c = 0; c < amps.t3.dim6; ++c)
                                packed(offset++) = amps.t3(i, j, k, a, b, c);

        return packed;
    }

    void unpack_restricted_unique_rccsdt_amplitudes(
        const Eigen::VectorXd &packed,
        RCCSDTAmplitudes &amps)
    {
        std::fill(amps.t1.data.begin(), amps.t1.data.end(), 0.0);
        std::fill(amps.t2.data.begin(), amps.t2.data.end(), 0.0);
        std::fill(amps.t3.data.begin(), amps.t3.data.end(), 0.0);

        Eigen::Index offset = 0;
        for (double &value : amps.t1.data)
            value = packed(offset++);

        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = i; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                        amps.t2(i, j, a, b) = packed(offset++);
        restore_restricted_t2_from_unique(amps.t2);

        for (int i = 0; i < amps.t3.dim1; ++i)
            for (int j = i; j < amps.t3.dim2; ++j)
                for (int k = j; k < amps.t3.dim3; ++k)
                    for (int a = 0; a < amps.t3.dim4; ++a)
                        for (int b = 0; b < amps.t3.dim5; ++b)
                            for (int c = 0; c < amps.t3.dim6; ++c)
                                amps.t3(i, j, k, a, b, c) = packed(offset++);
        restore_restricted_t3_from_unique(amps.t3);
    }

    [[nodiscard]] double update_t3_from_r3_jacobi(
        const CanonicalRHFCCReference &reference,
        TensorTriplesWorkspace &triples,
        double damping)
    {
        if (!triples.allocated)
            return 0.0;

        double sum_sq = 0.0;
        std::size_t count = 0;

        for (int i = 0; i < triples.amplitudes.t3.dim1; ++i)
            for (int j = 0; j < triples.amplitudes.t3.dim2; ++j)
                for (int k = 0; k < triples.amplitudes.t3.dim3; ++k)
                    for (int a = 0; a < triples.amplitudes.t3.dim4; ++a)
                        for (int b = 0; b < triples.amplitudes.t3.dim5; ++b)
                            for (int c = 0; c < triples.amplitudes.t3.dim6; ++c)
                            {
                                const double denom = d3_on_demand(reference, i, j, k, a, b, c);
                                if (std::abs(denom) < 1e-12)
                                    continue;
                                const double delta =
                                    damping * triples.r3(i, j, k, a, b, c) / denom;
                                triples.amplitudes.t3(i, j, k, a, b, c) += delta;
                                sum_sq += delta * delta;
                                ++count;
                            }

        if (count == 0)
            return 0.0;
        return std::sqrt(sum_sq / static_cast<double>(count));
    }

    struct SDUpdateMetrics
    {
        double t1_step_rms = 0.0;
        double t2_step_rms = 0.0;
    };

    SDUpdateMetrics update_sd_amplitudes_with_feedback(
        HartreeFock::Calculator &calculator,
        const TensorRCCSDTState &state,
        const RCCSDResiduals &residuals,
        RCCSDAmplitudes &amps,
        AmplitudeDIIS &diis,
        double damping,
        bool use_diis)
    {
        Eigen::VectorXd current = pack_amplitudes(amps);
        Eigen::VectorXd updated = current;

        Eigen::Index offset = 0;
        for (int i = 0; i < amps.t1.dim1; ++i)
            for (int a = 0; a < amps.t1.dim2; ++a)
            {
                const double denom = state.denominators.d1(
                    spatial_index(i), spatial_index(a));
                if (std::abs(denom) >= 1e-12)
                    updated(offset) += damping * residuals.r1(i, a) / denom;
                ++offset;
            }

        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                    {
                        const double denom = state.denominators.d2(
                            spatial_index(i), spatial_index(j),
                            spatial_index(a), spatial_index(b));
                        if (std::abs(denom) >= 1e-12)
                            updated(offset) += damping * residuals.r2(i, j, a, b) / denom;
                        ++offset;
                    }

        const Eigen::VectorXd residual_vec = pack_residuals(residuals);
        diis.push(updated, residual_vec);
        if (use_diis && calculator._scf._use_DIIS && diis.ready())
        {
            auto diis_res = diis.extrapolate();
            if (diis_res)
                updated = std::move(*diis_res);
        }

        RCCSDAmplitudes old_amps{
            .t1 = Tensor2D(amps.t1.dim1, amps.t1.dim2, 0.0),
            .t2 = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
        };
        old_amps.t1.data = amps.t1.data;
        old_amps.t2.data = amps.t2.data;

        unpack_amplitudes(updated, amps);

        Tensor2D t1_delta(amps.t1.dim1, amps.t1.dim2, 0.0);
        Tensor4D t2_delta(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0);
        for (std::size_t idx = 0; idx < amps.t1.data.size(); ++idx)
            t1_delta.data[idx] = amps.t1.data[idx] - old_amps.t1.data[idx];
        for (std::size_t idx = 0; idx < amps.t2.data.size(); ++idx)
            t2_delta.data[idx] = amps.t2.data[idx] - old_amps.t2.data[idx];

        return {
            .t1_step_rms = tensor_rms(t1_delta),
            .t2_step_rms = tensor_rms(t2_delta),
        };
    }

    [[nodiscard]] double compute_restricted_rccsdt_correlation_energy(
        const ProductionSpinOrbitalChemistsSystem &system,
        const RCCSDTAmplitudes &amps)
    {
        double ed = 0.0;
        double ex = 0.0;
        double singles = 0.0;
        for (int i = 0; i < system.n_occ; ++i)
            for (int j = 0; j < system.n_occ; ++j)
                for (int a = 0; a < system.n_virt; ++a)
                    for (int b = 0; b < system.n_virt; ++b)
                    {
                        const int va = system.n_occ + a;
                        const int vb = system.n_occ + b;
                        const double tau =
                            amps.t2(i, j, a, b) + amps.t1(i, a) * amps.t1(j, b);
                        ed += 2.0 * tau * system.eri(i, j, va, vb);
                        ex -= tau * system.eri(i, j, vb, va);
                    }

        for (int i = 0; i < system.n_occ; ++i)
            for (int a = 0; a < system.n_virt; ++a)
                singles += system.fock(system.n_occ + a, i) * amps.t1(i, a);

        return ed + ex + 2.0 * singles;
    }

    [[nodiscard]] double update_restricted_t3_from_r3_jacobi(
        const RHFReference &reference,
        RCCSDTAmplitudes &amps,
        Tensor6D &r3,
        double damping)
    {
        double sum_sq = 0.0;
        std::size_t count = 0;
        for (int i = 0; i < amps.t3.dim1; ++i)
            for (int j = 0; j < amps.t3.dim2; ++j)
                for (int k = 0; k < amps.t3.dim3; ++k)
                    for (int a = 0; a < amps.t3.dim4; ++a)
                        for (int b = 0; b < amps.t3.dim5; ++b)
                            for (int c = 0; c < amps.t3.dim6; ++c)
                            {
                                const double denom = restricted_d3(reference, i, j, k, a, b, c);
                                if (std::abs(denom) < 1e-12)
                                    continue;
                                const double delta = damping * r3(i, j, k, a, b, c) / denom;
                                amps.t3(i, j, k, a, b, c) += delta;
                                sum_sq += delta * delta;
                                ++count;
                            }
        if (count == 0)
            return 0.0;
        return std::sqrt(sum_sq / static_cast<double>(count));
    }

    struct RestrictedRCCSDTUpdateMetrics
    {
        double sd_residual_rms = 0.0;
        double r3_residual_rms = 0.0;
        double r1_feedback_rms = 0.0;
        double r2_feedback_rms = 0.0;
        double t1_step_rms = 0.0;
        double t2_step_rms = 0.0;
        double t3_step_rms = 0.0;
        double norm_dtamps = 0.0;
    };

    [[nodiscard]] RestrictedRCCSDTUpdateMetrics update_restricted_rccsdt_amplitudes_once(
        const TensorRCCSDTState &state,
        const ProductionSpinOrbitalChemistsSystem &system,
        const RHFReference &reference,
        RCCSDTAmplitudes &amps)
    {
        RestrictedRCCSDTUpdateMetrics metrics;
        RCCSDResiduals residuals;
        Tensor6D triples_residual(
            amps.t3.dim1, amps.t3.dim2, amps.t3.dim3,
            amps.t3.dim4, amps.t3.dim5, amps.t3.dim6, 0.0);
        const DressedSpinOrbitalSystem dressed =
            build_dressed_spin_orbital_system(system, amps);

        RCCSDAmplitudes sd_amps{
            .t1 = Tensor2D(amps.t1.dim1, amps.t1.dim2, 0.0),
            .t2 = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
        };
        sd_amps.t1.data = amps.t1.data;
        sd_amps.t2.data = amps.t2.data;

        const DressedSinglesDoublesIntermediates sd_ints =
            build_dressed_sd_intermediates(system, dressed, amps.t2);
        residuals =
            build_dressed_sd_residuals(system, dressed, sd_ints, sd_amps);
        const RCCSDResiduals residuals_before_t3 = residuals;
        add_dressed_triples_feedback_into_sd_residuals(
            system, dressed, amps, residuals);

        Tensor2D r1_feedback(residuals.r1.dim1, residuals.r1.dim2, 0.0);
        for (std::size_t idx = 0; idx < residuals.r1.data.size(); ++idx)
            r1_feedback.data[idx] =
                residuals.r1.data[idx] - residuals_before_t3.r1.data[idx];

        Tensor4D r2_feedback(
            residuals.r2.dim1, residuals.r2.dim2,
            residuals.r2.dim3, residuals.r2.dim4, 0.0);
        for (std::size_t idx = 0; idx < residuals.r2.data.size(); ++idx)
            r2_feedback.data[idx] =
                residuals.r2.data[idx] - residuals_before_t3.r2.data[idx];

        Tensor4D full_r2_before_sym = residuals.r2;
        for (int i = 0; i < residuals.r2.dim1; ++i)
            for (int j = 0; j < residuals.r2.dim2; ++j)
                for (int a = 0; a < residuals.r2.dim3; ++a)
                    for (int b = 0; b < residuals.r2.dim4; ++b)
                        residuals.r2(i, j, a, b) += full_r2_before_sym(j, i, b, a);

        Tensor4D sym_r2_feedback = r2_feedback;
        for (int i = 0; i < sym_r2_feedback.dim1; ++i)
            for (int j = 0; j < sym_r2_feedback.dim2; ++j)
                for (int a = 0; a < sym_r2_feedback.dim3; ++a)
                    for (int b = 0; b < sym_r2_feedback.dim4; ++b)
                        sym_r2_feedback(i, j, a, b) +=
                            r2_feedback(j, i, b, a);

        metrics.r1_feedback_rms = tensor_rms(r1_feedback);
        metrics.r2_feedback_rms = tensor_rms(sym_r2_feedback);
        metrics.sd_residual_rms = rms_norm(pack_residuals(residuals));

        const DressedSinglesDoublesIntermediates sd_ints_t3 =
            build_dressed_sd_intermediates(system, dressed, amps.t2);
        DressedTriplesIntermediates triples_ints =
            build_dressed_triples_intermediates(
                system, dressed, sd_ints_t3, amps.t2);
        add_dressed_triples_feedback_into_triples_intermediates(
            system, dressed, amps.t3, triples_ints);

        TensorTriplesWorkspace triples{
            .amplitudes = clone_rccsdt_amplitudes(amps),
            .r3 = Tensor6D(
                amps.t3.dim1, amps.t3.dim2, amps.t3.dim3,
                amps.t3.dim4, amps.t3.dim5, amps.t3.dim6, 0.0),
            .allocated = true,
        };
        build_dressed_triples_residual(system, triples_ints, amps, triples);
        // `restore` is required: this solver's DIIS packs only the unique wedge
        // (i<=j<=k), which is information-preserving only if the residual carries full
        // permutational symmetry. See docs/CCGEN_RANK3_KERNEL_AND_SOLVER.md.
        restore_restricted_t3_structure(triples.r3);
        triples_residual.data = triples.r3.data;
        metrics.r3_residual_rms = triples_residual_rms(triples_residual);

        double t1_sum_sq = 0.0;
        std::size_t t1_count = 0;
        for (int i = 0; i < amps.t1.dim1; ++i)
            for (int a = 0; a < amps.t1.dim2; ++a)
            {
                const double denom = restricted_d1(reference, i, a);
                if (std::abs(denom) < 1e-12)
                    continue;
                const double delta = residuals.r1(i, a) / denom;
                amps.t1(i, a) += delta;
                t1_sum_sq += delta * delta;
                ++t1_count;
            }

        double t2_sum_sq = 0.0;
        std::size_t t2_count = 0;
        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                    {
                        const double denom = restricted_d2(reference, i, j, a, b);
                        if (std::abs(denom) < 1e-12)
                            continue;
                        const double delta = residuals.r2(i, j, a, b) / denom;
                        amps.t2(i, j, a, b) += delta;
                        t2_sum_sq += delta * delta;
                        ++t2_count;
                    }

        metrics.t1_step_rms = t1_count == 0
                                  ? 0.0
                                  : std::sqrt(t1_sum_sq / static_cast<double>(t1_count));
        metrics.t2_step_rms = t2_count == 0
                                  ? 0.0
                                  : std::sqrt(t2_sum_sq / static_cast<double>(t2_count));
        metrics.t3_step_rms =
            update_restricted_t3_from_r3_jacobi(reference, amps, triples_residual, 1.0);

        metrics.norm_dtamps = std::sqrt(
            metrics.t1_step_rms * metrics.t1_step_rms +
            metrics.t2_step_rms * metrics.t2_step_rms +
            metrics.t3_step_rms * metrics.t3_step_rms);

        return metrics;
    }

    std::expected<TensorTriplesStageMetrics, std::string> run_restricted_tensor_rccsdt_no_fallback(
        HartreeFock::Calculator &calculator,
        const TensorRCCSDTState &state,
        const ProductionSpinOrbitalChemistsSystem &system,
        const TensorRCCSDResult &rccsd)
    {
        const RHFReference &reference = state.reference.orbital_partition;
        // Same cap as the generated route (rccgen.cpp). The old
        // min(64, max(24, 2*max_cycles)) gave C2H4/STO-3G 44 steps, and CH4/STO-3G
        // needed all 64 once the step tolerance below became tol_density.
        const unsigned int max_iter =
            std::max(calculator._scf.get_max_cycles(calculator._shells.nbasis()), 100u);
        const double tol_energy = std::max(1e-10, calculator._scf._tol_energy);
        // Amplitude-step tolerance: tol_density, the residual tolerance every
        // other CC solver here uses. It was a fixed 1e-6 (PySCF's default
        // conv_tol_normt), so in practice |dE| alone decided convergence: on
        // C2H2/STO-3G one small energy step ended the run 1.0e-8 Eh short of the
        // converged E_corr, with rms(R3) still 2.9e-8
        // (docs/CCGEN_GENERATED_CC_COST.md).
        const double tol_normt = calculator._scf._tol_density;

        RCCSDTAmplitudes amps =
            project_rccsd_warm_start_to_restricted(rccsd, reference);

        TensorTriplesStageMetrics metrics;
        TensorTriplesStageMetrics best_metrics;
        bool have_best = false;
        double best_score = std::numeric_limits<double>::infinity();
        AmplitudeDIIS diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));

        double previous_energy =
            compute_restricted_rccsdt_correlation_energy(system, amps);

        for (unsigned int iter = 1; iter <= max_iter; ++iter)
        {
            const Eigen::VectorXd unique_before =
                pack_restricted_unique_rccsdt_amplitudes(amps);
            const RestrictedRCCSDTUpdateMetrics update_metrics =
                update_restricted_rccsdt_amplitudes_once(
                    state, system, reference, amps);
            Eigen::VectorXd unique_after =
                pack_restricted_unique_rccsdt_amplitudes(amps);
            const Eigen::VectorXd unique_step = unique_after - unique_before;

            diis.push(unique_after, unique_step);
            if (calculator._scf._use_DIIS && diis.ready())
            {
                auto diis_res = diis.extrapolate();
                if (diis_res)
                {
                    unique_after = std::move(*diis_res);
                    unpack_restricted_unique_rccsdt_amplitudes(unique_after, amps);
                }
            }

            metrics.iterations = iter;
            metrics.sd_residual_rms = update_metrics.sd_residual_rms;
            metrics.r3_rms = update_metrics.r3_residual_rms;
            metrics.r1_feedback_rms = update_metrics.r1_feedback_rms;
            metrics.r2_feedback_rms = update_metrics.r2_feedback_rms;
            metrics.t1_step_rms = update_metrics.t1_step_rms;
            metrics.t2_step_rms = update_metrics.t2_step_rms;
            metrics.t3_step_rms = update_metrics.t3_step_rms;
            metrics.estimated_correlation_energy =
                compute_restricted_rccsdt_correlation_energy(system, amps);
            metrics.energy_change =
                metrics.estimated_correlation_energy - previous_energy;
            previous_energy = metrics.estimated_correlation_energy;
            metrics.quality_score = stage_quality_score(metrics);

            if (metrics.quality_score + 1e-12 < best_score)
            {
                best_score = metrics.quality_score;
                best_metrics = metrics;
                best_metrics.best_iteration = iter;
                have_best = true;
            }

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[TENSOR-R] :",
                std::format(
                    "{:3d}  E_corr={:.10f}  dE={:+.3e}  norm(d tamps)={:.3e}  rms(SD)={:.3e}  rms(R3)={:.3e}  rms(R1[T3])={:.3e}  rms(R2[T3])={:.3e}  kernel={}",
                    iter,
                    metrics.estimated_correlation_energy,
                    metrics.energy_change,
                    update_metrics.norm_dtamps,
                    metrics.sd_residual_rms,
                    metrics.r3_rms,
                    metrics.r1_feedback_rms,
                    metrics.r2_feedback_rms,
                    "native"));

            if (std::abs(metrics.energy_change) < tol_energy &&
                update_metrics.norm_dtamps < tol_normt)
            {
                metrics.converged = true;
                metrics.best_iteration = iter;
                return metrics;
            }
        }

        if (have_best)
            return best_metrics;
        return metrics;
    }

    std::expected<TensorTriplesStageMetrics, std::string> run_staged_tensor_triples_iterations(
        HartreeFock::Calculator &calculator,
        const TensorRCCSDTState &state,
        const ProductionSpinOrbitalBlocks &so_blocks,
        const ProductionSpinOrbitalChemistsSystem &full_system,
        TensorTriplesWorkspace &triples,
        unsigned int max_stage_iterations,
        bool require_convergence)
    {
        if (!triples.allocated)
            return std::unexpected(
                "run_staged_tensor_triples_iterations: triples workspace is not allocated.");

        const double triples_damping = calculator._scf._cc_damping;
        const double sd_damping = calculator._scf._cc_damping;
        if (triples_damping < 0.0 || triples_damping > 1.0)
            return std::unexpected("run_staged_tensor_triples_iterations: cc_damping must be between 0 and 1.");
        // Residual tolerance: tol_density, as in the RCCSD warm start above and
        // the generated route. This was std::max(1e-7, tol_density), a floor
        // that let the stage accept residuals of ~3e-8 whatever the input asked
        // for: on C2H2/STO-3G it stopped 1.0e-8 Eh short of the converged
        // E_corr while its last energy step happened to be small
        // (docs/CCGEN_GENERATED_CC_COST.md, Not done).
        const double tol_stage = calculator._scf._tol_density;
        const double tol_energy =
            std::max(1e-10, calculator._scf._tol_energy);
        const ProductionSpinOrbitalReference so_ref =
            build_spin_orbital_reference(state.reference);
        TensorTriplesStageMetrics metrics;
        TensorTriplesStageMetrics best_metrics;
        RCCSDTAmplitudes best_amplitudes = clone_rccsdt_amplitudes(triples.amplitudes);
        bool have_best_iterate = false;
        double best_stage_score = std::numeric_limits<double>::infinity();
        unsigned int stale_iterations = 0;
        AmplitudeDIIS diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));
        AmplitudeDIIS full_diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));
        double previous_energy = state.warm_start_correlation_energy;
        const unsigned int min_iterations_before_break =
            require_convergence ? 12u : 4u;
        const unsigned int stall_patience =
            require_convergence ? 8u : 2u;
        const double deterioration_factor =
            require_convergence ? 1.25 : 1.05;

        for (unsigned int iter = 1; iter <= max_stage_iterations; ++iter)
        {
            RCCSDAmplitudes sd_amps = extract_sd_amplitudes(triples);
            const DressedSpinOrbitalSystem dressed =
                build_dressed_spin_orbital_system(
                    full_system,
                    triples.amplitudes);
            const DressedSinglesDoublesIntermediates sd_ints =
                build_dressed_sd_intermediates(
                    full_system,
                    dressed,
                    sd_amps.t2);
            RCCSDResiduals residuals =
                build_dressed_sd_residuals(
                    full_system,
                    dressed,
                    sd_ints,
                    sd_amps);

            // Match the PySCF RCCSDT update ordering: form the SD residual
            // first with the current T3 correction, update T1/T2, and only
            // then build the T3 residual from the refreshed SD amplitudes.
            const RCCSDResiduals residuals_before_t3 = residuals;
            add_dressed_triples_feedback_into_sd_residuals(
                full_system,
                dressed,
                triples.amplitudes,
                residuals);
            Tensor4D r2_feedback(
                residuals.r2.dim1, residuals.r2.dim2,
                residuals.r2.dim3, residuals.r2.dim4, 0.0);
            for (std::size_t idx = 0; idx < residuals.r2.data.size(); ++idx)
                r2_feedback.data[idx] =
                    residuals.r2.data[idx] - residuals_before_t3.r2.data[idx];
            Tensor4D unsym_r2 = residuals.r2;
            for (int i = 0; i < residuals.r2.dim1; ++i)
                for (int j = 0; j < residuals.r2.dim2; ++j)
                    for (int a = 0; a < residuals.r2.dim3; ++a)
                        for (int b = 0; b < residuals.r2.dim4; ++b)
                            residuals.r2(i, j, a, b) += unsym_r2(j, i, b, a);
            Tensor2D r1_feedback(
                residuals.r1.dim1, residuals.r1.dim2, 0.0);
            for (std::size_t idx = 0; idx < residuals.r1.data.size(); ++idx)
                r1_feedback.data[idx] =
                    residuals.r1.data[idx] - residuals_before_t3.r1.data[idx];
            Tensor4D sym_r2_feedback = r2_feedback;
            for (int i = 0; i < sym_r2_feedback.dim1; ++i)
                for (int j = 0; j < sym_r2_feedback.dim2; ++j)
                    for (int a = 0; a < sym_r2_feedback.dim3; ++a)
                        for (int b = 0; b < sym_r2_feedback.dim4; ++b)
                            sym_r2_feedback(i, j, a, b) +=
                                r2_feedback(j, i, b, a);
            metrics.r1_feedback_rms = tensor_rms(r1_feedback);
            metrics.r2_feedback_rms = tensor_rms(sym_r2_feedback);
            metrics.sd_residual_rms = rms_norm(pack_residuals(residuals));
            const SDUpdateMetrics sd_update = update_sd_amplitudes_with_feedback(
                calculator, state, residuals, sd_amps, diis, sd_damping, false);
            metrics.t1_step_rms = sd_update.t1_step_rms;
            metrics.t2_step_rms = sd_update.t2_step_rms;
            store_sd_amplitudes(sd_amps, triples);

            const DressedSpinOrbitalSystem refreshed_dressed =
                build_dressed_spin_orbital_system(
                    full_system,
                    triples.amplitudes);
            const DressedSinglesDoublesIntermediates refreshed_sd_ints =
                build_dressed_sd_intermediates(
                    full_system,
                    refreshed_dressed,
                    sd_amps.t2);
            DressedTriplesIntermediates triples_ints =
                build_dressed_triples_intermediates(
                    full_system,
                    refreshed_dressed,
                    refreshed_sd_ints,
                    sd_amps.t2);
            add_dressed_triples_feedback_into_triples_intermediates(
                full_system,
                refreshed_dressed,
                triples.amplitudes.t3,
                triples_ints);
            build_dressed_triples_residual(
                full_system,
                triples_ints,
                triples.amplitudes,
                triples);
            restore_restricted_t3_structure(triples.r3);
            metrics.r3_rms = triples_residual_rms(triples.r3);
            metrics.t3_step_rms = update_t3_from_r3_jacobi(
                state.reference, triples, triples_damping);

            // Project T3 onto restricted subspace BEFORE pushing to DIIS so the
            // subspace vectors are consistent with what the next iteration will see.
            restore_restricted_t3_structure(triples.amplitudes.t3);

            const Eigen::VectorXd full_residual_vec =
                pack_rccsdt_stage_residuals(residuals, triples.r3);
            const Eigen::VectorXd current_full =
                pack_rccsdt_amplitudes(triples.amplitudes);
            Eigen::VectorXd extrapolated_full = current_full;

            full_diis.push(current_full, full_residual_vec);
            if (calculator._scf._use_DIIS && full_diis.ready())
            {
                auto diis_res = full_diis.extrapolate();
                if (diis_res)
                    extrapolated_full = std::move(*diis_res);
            }
            unpack_rccsdt_amplitudes(extrapolated_full, triples.amplitudes);
            // Re-project after DIIS extrapolation to restore restricted structure.
            restore_restricted_t3_structure(triples.amplitudes.t3);
            metrics.estimated_correlation_energy =
                compute_rccsdt_stage_correlation_energy(
                    so_ref, so_blocks, triples.amplitudes);
            metrics.energy_change =
                metrics.estimated_correlation_energy - previous_energy;
            previous_energy = metrics.estimated_correlation_energy;
            const double score = stage_quality_score(metrics);
            metrics.quality_score = score;
            if (score + 1e-12 < best_stage_score)
            {
                best_stage_score = score;
                best_metrics = metrics;
                best_metrics.best_iteration = iter;
                best_amplitudes = clone_rccsdt_amplitudes(triples.amplitudes);
                have_best_iterate = true;
                stale_iterations = 0;
            }
            else
            {
                ++stale_iterations;
            }
            metrics.iterations = iter;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[TENSOR-T3] :",
                std::format(
                    "{:3d}  E_est={:.10f}  dE={:+.3e}  rms(SD)={:.3e}  rms(R3)={:.3e}  rms(dT3)={:.3e}  rms(R1[T3])={:.3e}  rms(dT1)={:.3e}  rms(R2[T3])={:.3e}  rms(dT2)={:.3e}",
                    iter,
                    metrics.estimated_correlation_energy,
                    metrics.energy_change,
                    metrics.sd_residual_rms,
                    metrics.r3_rms,
                    metrics.t3_step_rms,
                    metrics.r1_feedback_rms,
                    metrics.t1_step_rms,
                    metrics.r2_feedback_rms,
                    metrics.t2_step_rms));

            if (metrics.r3_rms < tol_stage &&
                metrics.sd_residual_rms < tol_stage &&
                std::abs(metrics.energy_change) < tol_energy &&
                metrics.t3_step_rms < 10.0 * tol_stage &&
                metrics.t2_step_rms < 10.0 * tol_stage &&
                metrics.t1_step_rms < 10.0 * tol_stage)
            {
                metrics.converged = true;
                break;
            }

            if (iter >= min_iterations_before_break &&
                stale_iterations >= stall_patience &&
                score > deterioration_factor * best_stage_score)
                break;
        }

        if (have_best_iterate)
        {
            triples.amplitudes = std::move(best_amplitudes);
            metrics.sd_residual_rms = best_metrics.sd_residual_rms;
            metrics.r3_rms = best_metrics.r3_rms;
            metrics.t3_step_rms = best_metrics.t3_step_rms;
            metrics.r1_feedback_rms = best_metrics.r1_feedback_rms;
            metrics.t1_step_rms = best_metrics.t1_step_rms;
            metrics.r2_feedback_rms = best_metrics.r2_feedback_rms;
            metrics.t2_step_rms = best_metrics.t2_step_rms;
            metrics.quality_score = best_metrics.quality_score;
            metrics.estimated_correlation_energy = best_metrics.estimated_correlation_energy;
            metrics.energy_change = best_metrics.energy_change;
            metrics.best_iteration = best_metrics.best_iteration;
            metrics.converged =
                best_metrics.quality_score < tol_stage &&
                std::abs(best_metrics.energy_change) < tol_energy &&
                best_metrics.t3_step_rms < 10.0 * tol_stage &&
                best_metrics.t2_step_rms < 10.0 * tol_stage &&
                best_metrics.t1_step_rms < 10.0 * tol_stage;
        }

        return metrics;
    }
} // namespace

namespace HartreeFock::Correlation::CC
{
    RCCSDTBackend choose_rccsdt_backend(
        const RHFReference &reference) noexcept
    {
        constexpr int kPrototypeMaxSpinOrbitals = 12;
        constexpr std::size_t kPrototypeMaxDeterminants = 1200;

        // TensorOptimized is the only backend that runs the ccgen-GENERATED restricted
        // triples kernel; the other two run hand-written residuals. It is therefore what a
        // build configured with -DPLANCK_CC_DRESS_OPERATORS=ON is asking for: dressing
        // rewrites the generated kernel, so selecting a hand-written backend would silently
        // ignore the option and report numbers from code the flag never touched.
        //
        // Selected by build configuration rather than by system size, because it is a
        // statement about which kernel to exercise, not about cost. Without the option the
        // size-based choice below is unchanged, so default builds do not move.
#ifdef PLANCK_CC_DRESS_OPERATORS
        if constexpr (PLANCK_CC_DRESS_OPERATORS)
            return RCCSDTBackend::TensorOptimized;
#endif

        const int n_spin_orb = 2 * reference.n_mo;
        const int n_electrons = 2 * reference.n_occ;
        const std::size_t ndet = binomial(
            static_cast<std::size_t>(n_spin_orb),
            static_cast<std::size_t>(n_electrons));

        if (n_spin_orb <= kPrototypeMaxSpinOrbitals &&
            ndet <= kPrototypeMaxDeterminants)
            return RCCSDTBackend::DeterminantPrototype;

        return RCCSDTBackend::TensorProduction;
    }

    std::expected<void, std::string> run_tensor_rccsdt_impl(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        calculator._have_ccsd_reference_energy = false;
        calculator._ccsd_reference_correlation_energy = 0.0;

        auto state_res = prepare_tensor_rccsdt(calculator, shell_pairs);
        if (!state_res)
            return std::unexpected(state_res.error());

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSDT[TENSOR] :",
            format_tensor_memory_summary(*state_res));

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSDT[TENSOR] :",
            "Running the production-path RCCSD warm start before enabling T3 residuals.");
        HartreeFock::Logger::blank();

        auto rccsd_res = run_tensor_rccsd_stage(
            calculator,
            *state_res);
        if (!rccsd_res)
            return std::unexpected("run_tensor_rccsdt: " + rccsd_res.error());

        state_res->warm_start_correlation_energy = rccsd_res->correlation_energy;
        state_res->warm_start_iterations = rccsd_res->iterations;
        calculator._ccsd_reference_correlation_energy = rccsd_res->correlation_energy;
        calculator._have_ccsd_reference_energy = true;
        auto so_blocks_res =
            build_spin_orbital_blocks(calculator, state_res->reference, state_res->mo_blocks);
        if (!so_blocks_res)
            return std::unexpected("run_tensor_rccsdt: " + so_blocks_res.error());
        const ProductionSpinOrbitalBlocks so_blocks = std::move(*so_blocks_res);
        auto full_system_res = build_spin_orbital_chemists_system(
            calculator,
            shell_pairs,
            state_res->reference);
        if (!full_system_res)
            return std::unexpected("run_tensor_rccsdt: " + full_system_res.error());
        const DeterminantBackstopDecision backstop =
            choose_determinant_backstop(state_res->reference);
        const unsigned int stage_iteration_limit = backstop.enabled
                                                       ? 8u
                                                       : std::min(
                                                             48u,
                                                             std::max(20u, 2u * calculator._scf.get_max_cycles(calculator._shells.nbasis())));
        seed_triples_from_rccsd(*rccsd_res, state_res->triples);

        if (!backstop.enabled)
        {
            auto restricted_system_res = build_restricted_spatial_system(
                calculator,
                shell_pairs,
                state_res->reference);
            if (!restricted_system_res)
                return std::unexpected("run_tensor_rccsdt: " + restricted_system_res.error());

            auto restricted_res = run_restricted_tensor_rccsdt_no_fallback(
                calculator,
                *state_res,
                *restricted_system_res,
                *rccsd_res);
            if (!restricted_res)
                return std::unexpected("run_tensor_rccsdt: " + restricted_res.error());

            if (!restricted_res->converged)
            {
                return std::unexpected(
                    std::format(
                        "run_tensor_rccsdt: no determinant backstop is available for this larger system, and the standalone restricted tensor RCCSDT iterations did not converge (best rms(R3)={:.3e}, best rms(SD)={:.3e}, best rms(R2[T3])={:.3e}) within {} steps.",
                        restricted_res->r3_rms,
                        restricted_res->sd_residual_rms,
                        restricted_res->r2_feedback_rms,
                        restricted_res->iterations));
            }

            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[TENSOR] :",
                std::format(
                    "Standalone restricted tensor RCCSDT converged in {} steps; using the converged tensor result directly.",
                    restricted_res->iterations));
            calculator._results.correlation_energy = restricted_res->estimated_correlation_energy;
            return {};
        }

        auto staged_triples_res = run_staged_tensor_triples_iterations(
            calculator,
            *state_res,
            so_blocks,
            *full_system_res,
            state_res->triples,
            stage_iteration_limit,
            !backstop.enabled);
        if (!staged_triples_res)
            return std::unexpected("run_tensor_rccsdt: " + staged_triples_res.error());

        HartreeFock::Logger::blank();
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSDT[TENSOR] :",
            std::format("Stage-1 RCCSD warm start converged in {} iterations with E_corr={:.10f}.",
                        rccsd_res->iterations, rccsd_res->correlation_energy));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSDT[TENSOR] :",
            std::format("Dense T3/R3 workspace allocated ({}); staged triples loop ran {} steps, kept the best iterate from step {}, and reports rms(R3)={:.3e} and rms(R2[T3])={:.3e}.",
                        detail::format_bytes(state_res->triples.storage_bytes),
                        staged_triples_res->iterations,
                        staged_triples_res->best_iteration == 0
                            ? staged_triples_res->iterations
                            : staged_triples_res->best_iteration,
                        staged_triples_res->r3_rms,
                        staged_triples_res->r2_feedback_rms));
        if (backstop.enabled)
        {
            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[TENSOR] :",
                std::format(
                    "Using the determinant-space CCSDT backstop to finish this moderate-size case (nso={} ndet={}) while the tensor residual engine is still being completed.",
                    backstop.n_spin_orb,
                    backstop.determinants));

            auto full_blocks_res = build_mo_block_cache(
                calculator,
                shell_pairs,
                state_res->reference.orbital_partition,
                "RCCSDT[DET-BACKSTOP] :");
            if (!full_blocks_res)
                return std::unexpected(
                    "run_tensor_rccsdt: determinant backstop failed while building the full MO block cache: " +
                    full_blocks_res.error());

            auto system_res = build_rhf_spin_orbital_system(
                calculator,
                state_res->reference.orbital_partition,
                *full_blocks_res);
            if (!system_res)
                return std::unexpected(
                    "run_tensor_rccsdt: determinant backstop failed while building the spin-orbital Hamiltonian: " +
                    system_res.error());

            const DeterminantCCSpinOrbitalSeed seed{
                .t1 = &state_res->triples.amplitudes.t1,
                .t2 = &state_res->triples.amplitudes.t2,
                .t3 = &state_res->triples.amplitudes.t3,
            };

            auto corr_res = solve_determinant_cc(
                calculator,
                *system_res,
                3,
                "RCCSDT[DET-BACKSTOP] :",
                &seed);
            if (!corr_res)
                return std::unexpected(
                    "run_tensor_rccsdt: determinant backstop failed while solving CCSDT: " +
                    corr_res.error());

            calculator._results.correlation_energy = *corr_res;
            return {};
        }

        return std::unexpected(
            "run_tensor_rccsdt: unexpected control flow after determinant-backstop path.");
    }

    std::expected<void, std::string> run_tensor_rccsdt(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        return run_tensor_rccsdt_impl(calculator, shell_pairs);
    }

    std::expected<void, std::string> run_tensor_optimized_rccsdt(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        // This backend used to call `run_tensor_rccsdt_impl(..., true, true)`: the generated
        // triples kernel inside `tensor_backend`'s solver. That combination is WRONG -- it
        // converges to a self-consistent but incorrect fixed point (CH4/STO-3G: -39.8059200873
        // against PySCF rccsdt -39.8058445240, i.e. -7.56e-05, recovering more correlation than
        // CCSDTQ, which is variationally impossible).
        //
        // The cause is a representation mismatch, not a bad kernel. `tensor_backend`'s solver
        // is built around a SYMMETRY-PACKED amplitude representation: its DIIS packs only the
        // unique wedge (i<=j for t2, i<=j<=k for t3) and rebuilds the rest on unpack via
        // `restore_restricted_t{2,3}_from_unique`, which is information-preserving only if the
        // amplitudes carry full permutational symmetry -- the property
        // `restore_restricted_t3_structure` imposes on the residual each iteration. The ccgen
        // kernels instead emit every index permutation explicitly, so they do not produce
        // residuals in that representation. `restore` and the wedge DIIS are one coupled
        // convention: removing either half diverges, and no combination of the two residual
        // sources converges to the right answer. Measured, all on CH4/STO-3G:
        //
        //   r1/r2 hand + r3 gen + restore  -> converges, -7.56e-05   (the old behavior)
        //   r1/r2 gen  + r3 gen + restore  -> converges, +8.23e-05
        //   r1/r2 gen  + r3 gen, no restore-> diverges
        //   arbitrary harness (dense pack) -> +1.49e-08   <- correct
        //
        // The arbitrary-order harness is the generated kernels' native home: it packs dense
        // tensors, needs no symmetrization step, and reproduces PySCF. So route there instead
        // of maintaining a second, subtly-incompatible solver around the same kernels.
        //
        // Full record: docs/CCGEN_RANK3_KERNEL_AND_SOLVER.md.
        constexpr int kArbitraryLowerRanks = PLANCK_CC_ARBITRARY_LOWER_RANKS;
        if constexpr (kArbitraryLowerRanks == 0)
        {
            return std::unexpected(
                "run_tensor_optimized_rccsdt: the generated rank-3 CCSDT kernel runs only in the "
                "arbitrary-order harness, which needs -DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON. "
                "Reconfigure with that option, or use the hand-written tensor backend "
                "(PLANCK_RCCSDT_BACKEND=tensor), which is PySCF-validated by ch4_rccsdt_sto3g.");
        }
        else
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSDT[OPT] :",
                "Routing the ccgen-generated rank-3 CCSDT kernels through the arbitrary-order "
                "harness (the representation they are emitted for).");
            calculator._scf._cc_generated_rank = 3;
            return run_rccgen(calculator, shell_pairs);
        }
    }
} // namespace HartreeFock::Correlation::CC
