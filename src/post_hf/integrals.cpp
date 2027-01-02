#include <algorithm>
#include <format>
#include <limits>

#include "integrals.h"
#include "basis/spherical.h"
#include "integrals/base.h"
#include "io/logging.h"
#include "post_hf/ri/ri_eri.h"

namespace HartreeFock::Correlation
{

    // ── ensure_eri ────────────────────────────────────────────────────────────────

    const std::vector<double> &ensure_eri(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<double> &eri_local,
        const std::string &tag)
    {
        // Spherical mode: every post-HF AO leg keys off working_nbasis(), so the
        // tensor must be the spherical one. A conventional SCF caches it in
        // calc._eri; a direct SCF (or the DFT driver) does not, so build the
        // Cartesian tensor and transform it, (pq|rs)_sph = C C C C (μν|λσ)_cart,
        // which is exact. Never return the bare Cartesian tensor: it would be
        // read at spherical indices.
        // A cached tensor built for another geometry, basis or integral setting
        // is dropped, never returned (CacheKey).
        if (!calc._eri.empty() && !(calc._eri_key == calc.eri_cache_key()))
            release_eri(calc, tag);

        if (calc._shells._spherical)
        {
            if (!calc._eri.empty())
                return calc._eri;
            const std::size_t nb = calc._shells.nbasis();
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, tag,
                                         std::format("Building spherical AO ERI tensor from {} Cartesian AOs", nb));
            // Transformed per shell quartet, so the Cartesian tensor never exists.
            // No size cap: none of the ~20 callers survives an empty return.
            auto eri_sph = _compute_2e_spherical(
                shell_pairs, nb, calc._shells._cart_to_sph, calc._integral._engine, 1e-10,
                calc._use_integral_symmetry ? &calc._integral_symmetry_ops : nullptr);
            if (!eri_sph)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, tag, eri_sph.error());
                eri_local.clear();
                return eri_local;
            }
            eri_local = std::move(*eri_sph);
            return eri_local;
        }

        // Prefer the cached AO tensor when it is already present on the
        // calculator; only build into caller-owned storage when needed.
        if (!calc._eri.empty())
            return calc._eri;

        const std::size_t nb = calc._shells.nbasis();
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, tag,
                                     std::format("Building AO ERI tensor ({:.1f} MB)", nb * nb * nb * nb * 8.0 / 1e6));
        eri_local = _compute_2e(shell_pairs, nb, calc._integral._engine,
                                HartreeFock::ERIKernel::Coulomb, 0.0, 1e-10,
                                calc._use_integral_symmetry ? &calc._integral_symmetry_ops : nullptr);
        return eri_local;
    }

    void release_eri(HartreeFock::Calculator &calc, const std::string &tag)
    {
        if (calc._eri.empty())
            return;
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, tag,
            std::format("Releasing the AO ERI tensor ({:.1f} MB)", calc._eri.size() * 8.0 / 1e6));
        calc._eri.clear();
        calc._eri.shrink_to_fit();
    }

    // ── transform_eri ─────────────────────────────────────────────────────────────

    namespace
    {
        struct TransformKetTarget
        {
            const Eigen::MatrixXd *C3;
            const Eigen::MatrixXd *C4;
            std::vector<double> *out;
        };

        void transform_eri_impl(
            const std::vector<double> &eri,
            std::size_t nb,
            const Eigen::MatrixXd &C1,
            const Eigen::MatrixXd &C2,
            TransformKetTarget *kets,
            std::size_t n_kets)
        {
            const std::size_t n1 = static_cast<std::size_t>(C1.cols());
            const std::size_t n2 = static_cast<std::size_t>(C2.cols());
            std::size_t max_n3 = 0;
            for (std::size_t k_idx = 0; k_idx < n_kets; ++k_idx)
            {
                const std::size_t n3 = static_cast<std::size_t>(kets[k_idx].C3->cols());
                const std::size_t n4 = static_cast<std::size_t>(kets[k_idx].C4->cols());
                kets[k_idx].out->assign(n1 * n2 * n3 * n4, 0.0);
                max_n3 = std::max(max_n3, n3);
            }

            if (n1 == 0 || n2 == 0 || max_n3 == 0 || nb == 0)
                return;

            const std::size_t nb2 = nb * nb;
            const std::size_t nb3 = nb * nb2;

            using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            constexpr std::size_t kMaxSlabBytes = 64ULL * 1024ULL * 1024ULL;
            const std::size_t kISlab = std::max<std::size_t>(
                1, std::min<std::size_t>(n1, kMaxSlabBytes / (nb3 * sizeof(double))));

            // Every GEMM below runs inside Planck's own OpenMP loops, on blocks whose
            // shape does not depend on the thread count. Called from serial code, the
            // OpenMP OpenBLAS threads a large GEMM by omp_get_max_threads() (it ignores
            // OPENBLAS_NUM_THREADS), and on some x86 kernels the threaded partition
            // changes the rounding: CASSCF then differed between 1 and 4 threads (R11).
            constexpr std::size_t kColBlock = 4096;
            const std::size_t n_col_blocks = (nb3 + kColBlock - 1) / kColBlock;

            std::vector<double> T1(kISlab * nb3);
            const Eigen::Map<const RowMat> eri_mat(
                eri.data(), static_cast<Eigen::Index>(nb), static_cast<Eigen::Index>(nb3));

            for (std::size_t i0 = 0; i0 < n1; i0 += kISlab)
            {
                const std::size_t k = std::min(kISlab, n1 - i0);

                // Quarter 1: T1[0..k-1, ν*λ*σ] = C1(:, i0..i0+k)^T * eri[μ, ν*λ*σ]
                const Eigen::MatrixXd C1_slab_t =
                    C1.middleCols(static_cast<Eigen::Index>(i0), static_cast<Eigen::Index>(k)).transpose();
                Eigen::Map<RowMat> T1_slab(
                    T1.data(), static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(nb3));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (std::size_t cb = 0; cb < n_col_blocks; ++cb)
                {
                    const auto c0 = static_cast<Eigen::Index>(cb * kColBlock);
                    const auto nc = static_cast<Eigen::Index>(std::min(kColBlock, nb3 - cb * kColBlock));
                    T1_slab.middleCols(c0, nc).noalias() = C1_slab_t * eri_mat.middleCols(c0, nc);
                }

                const Eigen::MatrixXd C2_t = C2.transpose();
                std::vector<Eigen::MatrixXd> C3_t(n_kets);
                for (std::size_t k_idx = 0; k_idx < n_kets; ++k_idx)
                    C3_t[k_idx] = kets[k_idx].C3->transpose();

#ifdef USE_OPENMP
#pragma omp parallel
#endif
                {
                    std::vector<double> T2(n2 * nb2), T3(n2 * max_n3 * nb);
#ifdef USE_OPENMP
#pragma omp for schedule(static)
#endif
                    for (std::size_t ii = 0; ii < k; ++ii)
                    {
                        const std::size_t i = i0 + ii;
                        const double *t1_i = T1.data() + ii * nb3;

                        // Quarter 2: T2[a,λ*σ] = Σ_ν C2(ν,a) T1[ν,λ*σ]   shape n2 × nb²
                        {
                            const Eigen::Map<const RowMat> T1_mat(
                                t1_i, static_cast<Eigen::Index>(nb), static_cast<Eigen::Index>(nb2));
                            Eigen::Map<RowMat> T2_mat(
                                T2.data(), static_cast<Eigen::Index>(n2), static_cast<Eigen::Index>(nb2));
                            T2_mat.noalias() = C2_t * T1_mat;
                        }

                        for (std::size_t k_idx = 0; k_idx < n_kets; ++k_idx)
                        {
                            const Eigen::MatrixXd &C4 = *kets[k_idx].C4;
                            const std::size_t n3 = static_cast<std::size_t>(C3_t[k_idx].rows());
                            const std::size_t n4 = static_cast<std::size_t>(C4.cols());
                            if (n3 == 0 || n4 == 0)
                                continue;

                            // Quarter 3: T3[a][j,σ] = Σ_λ C3(λ,j) T2[a][λ,σ]
                            for (std::size_t a = 0; a < n2; ++a)
                            {
                                const Eigen::Map<const RowMat> T2_a(
                                    T2.data() + a * nb2, static_cast<Eigen::Index>(nb), static_cast<Eigen::Index>(nb));
                                Eigen::Map<RowMat> T3_a(
                                    T3.data() + a * n3 * nb, static_cast<Eigen::Index>(n3), static_cast<Eigen::Index>(nb));
                                T3_a.noalias() = C3_t[k_idx] * T2_a;
                            }

                            // Quarter 4: out[i][a*n3+j, b] = Σ_σ T3[a*n3+j, σ] C4(σ,b)
                            const Eigen::Map<const RowMat> T3_mat(
                                T3.data(), static_cast<Eigen::Index>(n2 * n3), static_cast<Eigen::Index>(nb));
                            Eigen::Map<RowMat> out_i(
                                kets[k_idx].out->data() + i * n2 * n3 * n4,
                                static_cast<Eigen::Index>(n2 * n3),
                                static_cast<Eigen::Index>(n4));
                            out_i.noalias() = T3_mat * C4;
                        }
                    }
                }
            }
        }
    } // namespace

    std::vector<double> transform_eri(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C1,
        const Eigen::MatrixXd &C2,
        const Eigen::MatrixXd &C3,
        const Eigen::MatrixXd &C4)
    {
        std::vector<double> out;
        TransformKetTarget ket{&C3, &C4, &out};
        transform_eri_impl(eri, nb, C1, C2, &ket, 1);
        return out;
    }

    // Both halves apply Cᵀ M C to one symmetric AO matrix at a time, inside the
    // OpenMP loop, so the products do not depend on the thread count (see above).
    PairHalf transform_eri_pair_half(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C)
    {
        const Eigen::Index n_ao = static_cast<Eigen::Index>(nb), n = C.cols();
        PairHalf half(n_ao * (n_ao + 1) / 2, n * (n + 1) / 2);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (Eigen::Index l = 0; l < n_ao; ++l)
        {
            Eigen::MatrixXd MC(n_ao, n), G(n, n);
            for (Eigen::Index s = 0; s <= l; ++s)
            {
                const Eigen::Map<const Eigen::MatrixXd> M(eri.data() + (l * n_ao + s) * n_ao * n_ao, n_ao, n_ao);
                MC.noalias() = M * C;
                G.noalias() = C.transpose() * MC;
                double *row = half.row(l * (l + 1) / 2 + s).data();
                for (Eigen::Index a = 0; a < n; ++a)
                    for (Eigen::Index c = 0; c <= a; ++c)
                        *row++ = G(c, a);
            }
        }
        return half;
    }

    std::vector<double> transform_eri_from_pair_half(
        const PairHalf &half,
        std::size_t n_bra,
        const Eigen::MatrixXd &C_ket)
    {
        const Eigen::Index n_ao = C_ket.rows(), m = C_ket.cols(), n = static_cast<Eigen::Index>(n_bra);
        std::vector<double> out(static_cast<std::size_t>(n * n * m * m));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (Eigen::Index a = 0; a < n; ++a)
        {
            // The pairs (a, c <= a) are adjacent columns of `half`; turn them at once.
            const Eigen::MatrixXd packed = half.middleCols(a * (a + 1) / 2, a + 1);
            Eigen::MatrixXd M(n_ao, n_ao), MC(n_ao, m);
            for (Eigen::Index c = 0; c <= a; ++c)
            {
                const double *col = packed.col(c).data();
                for (Eigen::Index l = 0; l < n_ao; ++l)
                    for (Eigen::Index s = 0; s <= l; ++s)
                        M(l, s) = M(s, l) = *col++;
                Eigen::Map<PairHalf> ac(out.data() + (a * n + c) * m * m, m, m);
                MC.noalias() = M * C_ket;
                ac.noalias() = C_ket.transpose() * MC;
                if (c != a)
                    std::copy_n(ac.data(), m * m, out.data() + (c * n + a) * m * m);
            }
        }
        return out;
    }

    std::pair<std::vector<double>, std::vector<double>> transform_eri_shared_bra(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C1,
        const Eigen::MatrixXd &C2,
        const Eigen::MatrixXd &C3_a,
        const Eigen::MatrixXd &C4_a,
        const Eigen::MatrixXd &C3_b,
        const Eigen::MatrixXd &C4_b)
    {
        std::vector<double> out_a;
        std::vector<double> out_b;
        TransformKetTarget kets[2] = {
            {&C3_a, &C4_a, &out_a},
            {&C3_b, &C4_b, &out_b},
        };
        transform_eri_impl(eri, nb, C1, C2, kets, 2);
        return {std::move(out_a), std::move(out_b)};
    }

    // ── transform_eri_ri ──────────────────────────────────────────────────────────

    std::expected<std::vector<double>, std::string> transform_eri_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C1,
        const Eigen::MatrixXd &C2,
        const Eigen::MatrixXd &C3,
        const Eigen::MatrixXd &C4)
    {
        auto ri_ready = HartreeFock::Correlation::RI::ensure_ri_3c_ready(calculator);
        if (!ri_ready)
            return std::unexpected("transform_eri_ri: " + ri_ready.error());
        if (!calculator._ri_metric_factor)
            return std::unexpected("transform_eri_ri: RI metric factorization is missing.");

        // B_{(ia),Q} and B_{(jb),Q} share the same fitted AO-pair factors; the
        // two bra/ket blocks only differ in which MO coefficients project them.
        const Eigen::MatrixXd &pair_factors =
            HartreeFock::Correlation::RI::build_ri_pair_factors(calculator);
        const Eigen::MatrixXd b_bra =
            HartreeFock::Correlation::RI::build_ri_mo_block(pair_factors, C1, C2);
        const Eigen::MatrixXd b_ket =
            HartreeFock::Correlation::RI::build_ri_mo_block(pair_factors, C3, C4);

        // (ia|jb) = Σ_Q B_bra(ia,Q) B_ket(jb,Q); rows of b_bra are i*n2+a,
        // rows of b_ket are j*n4+b — exactly the transform_eri row-major layout.
        const Eigen::MatrixXd gram = HartreeFock::Correlation::RI::fitted_gram(b_bra, b_ket);

        const std::size_t n1 = static_cast<std::size_t>(C1.cols());
        const std::size_t n2 = static_cast<std::size_t>(C2.cols());
        const std::size_t n3 = static_cast<std::size_t>(C3.cols());
        const std::size_t n4 = static_cast<std::size_t>(C4.cols());
        std::vector<double> out(n1 * n2 * n3 * n4, 0.0);
        for (std::size_t i = 0; i < n1; ++i)
            for (std::size_t a = 0; a < n2; ++a)
                for (std::size_t j = 0; j < n3; ++j)
                    for (std::size_t b = 0; b < n4; ++b)
                        out[i * n2 * n3 * n4 + a * n3 * n4 + j * n4 + b] =
                            gram(static_cast<Eigen::Index>(i * n2 + a),
                                 static_cast<Eigen::Index>(j * n4 + b));
        return out;
    }

    // ── transform_eri_active_cache ──────────────────────────────────────────────

    std::vector<double> transform_eri_active_cache(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C,
        const Eigen::MatrixXd &C_act)
    {
        const std::size_t na = static_cast<std::size_t>(C_act.cols());
        if (na == 0)
            return {};

        // (pu|vw) = (vw|up) under the AO tensor's 8-fold symmetry. Contracting
        // the three active legs first costs O(nb^4 na); putting the full-MO leg
        // first, as the generic leg order would, costs O(nb^5).
        const std::vector<double> vwup = transform_eri(eri, nb, C_act, C_act, C_act, C);

        std::vector<double> out(nb * na * na * na);
        for (std::size_t p = 0; p < nb; ++p)
            for (std::size_t u = 0; u < na; ++u)
                for (std::size_t v = 0; v < na; ++v)
                    for (std::size_t w = 0; w < na; ++w)
                        out[((p * na + u) * na + v) * na + w] = vwup[((v * na + w) * na + u) * nb + p];
        return out;
    }

    // ── transform_eri_internal ────────────────────────────────────────────────────

    std::vector<double> transform_eri_internal(
        const std::vector<double> &eri,
        std::size_t nb,
        const Eigen::MatrixXd &C_int)
    {
        // The internal-space helper is just the generic quarter-transform with the
        // same matrix on all four legs.
        return transform_eri(eri, nb, C_int, C_int, C_int, C_int);
    }

    std::expected<std::vector<double>, std::string> transform_eri_internal_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C_int)
    {
        return transform_eri_ri(calculator, C_int, C_int, C_int, C_int);
    }

    std::expected<std::vector<double>, std::string> transform_eri_active_cache_ri(
        HartreeFock::Calculator &calculator,
        const Eigen::MatrixXd &C,
        const Eigen::MatrixXd &C_act)
    {
        // _active_cache produces out[p,u,v,w] = (p u | v w), p full-MO, uvw
        // active — exactly transform_eri_ri with legs (C, C_act, C_act, C_act).
        return transform_eri_ri(calculator, C, C_act, C_act, C_act);
    }

} // namespace HartreeFock::Correlation
