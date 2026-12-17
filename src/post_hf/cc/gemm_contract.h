#ifndef HF_POSTHF_CC_GEMM_CONTRACT_H
#define HF_POSTHF_CC_GEMM_CONTRACT_H

// One binary tensor contraction as a matrix product, for the generated CC
// kernels (docs/CCSD_T_SIZE_SCOPE.md, R3):
//
//     out(...) += coeff * sum_k A(m..., k...) B(k..., n...)
//
// with the index groups m, k, n given as label strings in the order the
// matrices use. Each operand is used in place when its storage already is
// that matrix (either orientation), else copied into one. The emitter only
// lowers a contraction when every copied operand is small (o^2 v^2 at most).
//
// `pair_half` (the spatial doubles kernels, which mirror j < i afterwards):
// a group holding both i and j keeps only j >= i, which halves the ladder.
// Where i and j lead the two output groups (rows and columns), the kept part
// is a staircase: for each value x of the row index, one contiguous row slab
// times a contiguous column range (j >= x, or i <= x), one GEMM per x (R3b).
// Anywhere else the whole product is computed; the mirror overwrites j < i.
//
// The product runs in fixed 64-wide blocks (of the larger output dimension,
// or of each staircase step's columns), so the summation order of every
// element, and the result, are independent of the thread count.

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include "post_hf/cc/common.h"

namespace HartreeFock::Correlation::CC
{
    struct CCOperand
    {
        const double *data = nullptr;
        std::vector<int> dims;
    };

    inline CCOperand cc_operand(const Tensor2D &t) { return {t.data.data(), {t.dim1, t.dim2}}; }
    inline CCOperand cc_operand(const Tensor4D &t)
    {
        return {t.data.data(), {t.dim1, t.dim2, t.dim3, t.dim4}};
    }
    inline CCOperand cc_operand(const Tensor6D &t)
    {
        return {t.data.data(), {t.dim1, t.dim2, t.dim3, t.dim4, t.dim5, t.dim6}};
    }
    inline CCOperand cc_operand(const TensorND &t) { return {t.data.data(), t.dims}; }
    template <int N> CCOperand cc_operand(const ConstFixedRankView<N> &v)
    {
        return {v.data, std::vector<int>(v.dims, v.dims + N)};
    }

    namespace detail
    {
        // Storage offset of every combination of `group` labels, row-major
        // over the group in the order given, for a tensor stored as `labels`
        // with `dims`. With `pair_half`, a group holding both `i` and `j`
        // keeps only combinations with j >= i (the doubles half range); every
        // tensor sharing the group drops the same combinations, so rows stay
        // aligned.
        inline std::vector<std::ptrdiff_t> cc_group_offsets(std::string_view labels,
                                                            const std::vector<int> &dims,
                                                            std::string_view group,
                                                            bool pair_half = false)
        {
            std::vector<std::ptrdiff_t> stride(labels.size());
            std::ptrdiff_t s = 1;
            for (std::size_t p = labels.size(); p-- > 0;) {
                stride[p] = s;
                s *= dims[p];
            }
            const bool filter = pair_half && group.find('i') != std::string_view::npos &&
                                group.find('j') != std::string_view::npos;
            std::vector<std::ptrdiff_t> out{0};
            std::vector<int> vi, vj;
            if (filter) {
                vi.push_back(0);
                vj.push_back(0);
            }
            for (char c : group) {
                const std::size_t p = labels.find(c);
                assert(p != std::string_view::npos && "cc_gemm_contract: label not in tensor");
                std::vector<std::ptrdiff_t> next;
                next.reserve(out.size() * static_cast<std::size_t>(dims[p]));
                if (filter) {
                    std::vector<int> ni, nj;
                    ni.reserve(out.size() * static_cast<std::size_t>(dims[p]));
                    nj.reserve(out.size() * static_cast<std::size_t>(dims[p]));
                    for (std::size_t q = 0; q < out.size(); ++q)
                        for (int x = 0; x < dims[p]; ++x) {
                            next.push_back(out[q] + x * stride[p]);
                            ni.push_back(c == 'i' ? x : vi[q]);
                            nj.push_back(c == 'j' ? x : vj[q]);
                        }
                    vi = std::move(ni);
                    vj = std::move(nj);
                } else {
                    for (std::size_t q = 0; q < out.size(); ++q)
                        for (int x = 0; x < dims[p]; ++x)
                            next.push_back(out[q] + x * stride[p]);
                }
                out = std::move(next);
            }
            if (filter) {
                std::vector<std::ptrdiff_t> kept;
                kept.reserve(out.size());
                for (std::size_t q = 0; q < out.size(); ++q)
                    if (vj[q] >= vi[q])
                        kept.push_back(out[q]);
                out = std::move(kept);
            }
            return out;
        }

        enum class CCLayout
        {
            Direct,
            Transposed,
            Strided,
        };

        // O(rank) contiguity check avoiding cc_group_offsets allocations on the
        // common direct/transposed cases.
        inline CCLayout cc_contiguous_layout(std::string_view labels,
                                             const std::vector<int> &dims,
                                             std::string_view r,
                                             std::string_view c,
                                             bool pair_half,
                                             Eigen::Index &rows,
                                             Eigen::Index &cols)
        {
            if (pair_half &&
                ((r.find('i') != std::string_view::npos && r.find('j') != std::string_view::npos) ||
                 (c.find('i') != std::string_view::npos && c.find('j') != std::string_view::npos)))
                return CCLayout::Strided;
            if (r.size() + c.size() != labels.size())
                return CCLayout::Strided;
            const bool direct = labels.starts_with(r) && labels.ends_with(c);
            const bool transposed = !direct && labels.starts_with(c) && labels.ends_with(r);
            if (!direct && !transposed)
                return CCLayout::Strided;
            rows = 1;
            for (char ch : r) {
                const std::size_t p = labels.find(ch);
                assert(p != std::string_view::npos && "cc_gemm_contract: label not in tensor");
                rows *= dims[p];
            }
            cols = 1;
            for (char ch : c) {
                const std::size_t p = labels.find(ch);
                assert(p != std::string_view::npos && "cc_gemm_contract: label not in tensor");
                cols *= dims[p];
            }
            return direct ? CCLayout::Direct : CCLayout::Transposed;
        }

        inline bool cc_is_range(const std::vector<std::ptrdiff_t> &o, std::ptrdiff_t step)
        {
            for (std::size_t i = 0; i < o.size(); ++i)
                if (o[i] != static_cast<std::ptrdiff_t>(i) * step)
                    return false;
            return true;
        }

        using CCRowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using CCMap = Eigen::Map<const CCRowMat>;

        // Below this many elements (copy, scatter) or multiply-adds (product) a
        // loop runs on one thread: tiny systems make thousands of calls on
        // matrices a few elements wide, where opening a parallel region costs
        // more than the work. The partition into tasks does not change, so
        // the result does not depend on it.
        constexpr std::ptrdiff_t cc_parallel_min = std::ptrdiff_t{1} << 15;

        // Operand as an (rows x cols) matrix over groups (r, c): a map when the
        // storage already is that matrix or its transpose, else a copy.
        struct CCMatrix
        {
            CCRowMat copy;
            const double *data = nullptr;
            bool transposed = false;
            Eigen::Index rows = 0, cols = 0;
        };

        inline CCMatrix cc_matrix(const CCOperand &x, std::string_view labels,
                                  std::string_view r, std::string_view c, bool pair_half)
        {
            CCMatrix m;
            const CCLayout fast = cc_contiguous_layout(labels, x.dims, r, c, pair_half, m.rows, m.cols);
            if (fast == CCLayout::Direct) {
                m.data = x.data;
                return m;
            }
            if (fast == CCLayout::Transposed) {
                m.data = x.data;
                m.transposed = true;
                return m;
            }
            const auto ro = cc_group_offsets(labels, x.dims, r, pair_half);
            const auto co = cc_group_offsets(labels, x.dims, c, pair_half);
            m.rows = static_cast<Eigen::Index>(ro.size());
            m.cols = static_cast<Eigen::Index>(co.size());
            if (cc_is_range(co, 1) && cc_is_range(ro, m.cols)) {
                m.data = x.data;
            } else if (cc_is_range(ro, 1) && cc_is_range(co, m.rows)) {
                m.data = x.data;
                m.transposed = true;
            } else {
                m.copy.resize(m.rows, m.cols);
#pragma omp parallel for schedule(static) if (m.rows * m.cols >= cc_parallel_min)
                for (Eigen::Index i = 0; i < m.rows; ++i)
                    for (Eigen::Index j = 0; j < m.cols; ++j)
                        m.copy(i, j) = x.data[ro[i] + co[j]];
                m.data = m.copy.data();
            }
            return m;
        }
        // Calls f with a matrix's Eigen expression: the map, or its transpose.
        template <class F>
        void cc_with_matrix(const double *data, bool transposed, Eigen::Index rows,
                            Eigen::Index cols, F &&f)
        {
            const CCMap map(data, transposed ? cols : rows, transposed ? rows : cols);
            if (transposed)
                f(map.transpose());
            else
                f(map);
        }

        // One product per combination of the `batch` labels (U2). They are
        // free indices of one operand that lead its storage, so each batch
        // is a contiguous slice of it, e.g. vvvv(a,b,·,·) in
        // t1(i,c) vvvv(a,b,c,d) -> W(i,a,b,d). The other operand is mapped
        // or copied once. Batches write disjoint parts of the output, and
        // each element is one fixed-size product, so the result does not
        // depend on the thread count.
        template <class Out>
        void cc_gemm_batched(Out &out_tensor, std::string_view out_labels, double coeff,
                             const CCOperand &a, std::string_view a_labels,
                             const CCOperand &b, std::string_view b_labels,
                             std::string_view m, std::string_view k, std::string_view n,
                             std::string_view batch)
        {
            double *const out = out_tensor.data.data();
            const std::vector<int> out_dims = cc_operand(out_tensor).dims;
            const bool in_a = a_labels.find(batch[0]) != std::string_view::npos;
            const CCOperand &x = in_a ? a : b;
            const std::string_view x_labels = in_a ? a_labels : b_labels;
            const std::string_view xr = in_a ? m : k, xc = in_a ? k : n;

            const auto xb = cc_group_offsets(x_labels, x.dims, batch);
            const auto ob = cc_group_offsets(out_labels, out_dims, batch);
            const auto ro = cc_group_offsets(x_labels, x.dims, xr);
            const auto co = cc_group_offsets(x_labels, x.dims, xc);
            const Eigen::Index xrows = static_cast<Eigen::Index>(ro.size());
            const Eigen::Index xcols = static_cast<Eigen::Index>(co.size());
            const bool x_direct = cc_is_range(co, 1) && cc_is_range(ro, xcols);
            const bool x_transposed = !x_direct && cc_is_range(ro, 1) && cc_is_range(co, xrows);

            const CCMatrix fixed = in_a ? cc_matrix(b, b_labels, k, n, false)
                                        : cc_matrix(a, a_labels, m, k, false);
            const Eigen::Index M = in_a ? xrows : fixed.rows;
            const Eigen::Index N = in_a ? fixed.cols : xcols;
            const Eigen::Index K = in_a ? xcols : fixed.cols;
            const auto mo = cc_group_offsets(out_labels, out_dims, m);
            const auto no = cc_group_offsets(out_labels, out_dims, n);
            const std::ptrdiff_t n_batch = static_cast<std::ptrdiff_t>(xb.size());

#pragma omp parallel for schedule(static) if (n_batch * M * N * K >= cc_parallel_min)
            for (std::ptrdiff_t t = 0; t < n_batch; ++t) {
                thread_local CCRowMat slice, prod;
                const double *base = x.data + xb[t];
                if (!x_direct && !x_transposed) {
                    slice.resize(xrows, xcols);
                    for (Eigen::Index i = 0; i < xrows; ++i)
                        for (Eigen::Index j = 0; j < xcols; ++j)
                            slice(i, j) = base[ro[i] + co[j]];
                    base = slice.data();
                }
                prod.resize(M, N);
                cc_with_matrix(base, x_transposed, xrows, xcols, [&](const auto &X)
                {
                    cc_with_matrix(fixed.data, fixed.transposed, fixed.rows, fixed.cols,
                                   [&](const auto &F)
                    {
                        if (in_a)
                            prod.noalias() = X * F;
                        else
                            prod.noalias() = F * X;
                    });
                });
                for (Eigen::Index i = 0; i < M; ++i)
                    for (Eigen::Index j = 0; j < N; ++j)
                        out[ob[t] + mo[i] + no[j]] += coeff * prod(i, j);
            }
        }
    } // namespace detail

    // `batch` (U2): free labels of one operand that lead its storage; the
    // contraction then runs as one product per batch (cc_gemm_batched).
    template <class Out>
    void cc_gemm_contract(Out &out_tensor, std::string_view out_labels, double coeff,
                                 const CCOperand &a, std::string_view a_labels,
                                 const CCOperand &b, std::string_view b_labels,
                                 std::string_view m, std::string_view k, std::string_view n,
                                 bool pair_half = false, std::string_view batch = {})
    {
        using namespace detail;
        if (!batch.empty()) {
            assert(!pair_half && "cc_gemm_contract: batching has no half range");
            cc_gemm_batched(out_tensor, out_labels, coeff, a, a_labels, b, b_labels, m, k, n, batch);
            return;
        }
        double *const out = out_tensor.data.data();
        const std::vector<int> out_dims = cc_operand(out_tensor).dims;
        const CCMatrix am = cc_matrix(a, a_labels, m, k, pair_half);
        const CCMatrix bm = cc_matrix(b, b_labels, k, n, pair_half);
        const Eigen::Index M = am.rows, K = am.cols, N = bm.cols;
        if (M == 0 || N == 0 || K == 0)
            return;

        const CCMap a_map(am.data, am.transposed ? K : M, am.transposed ? M : K);
        const CCMap b_map(bm.data, bm.transposed ? N : K, bm.transposed ? K : N);
        // Calls f(A, B) with A as an M x K and B as a K x N Eigen expression.
        auto with_operands = [&](auto &&f)
        {
            if (am.transposed && bm.transposed)
                f(a_map.transpose(), b_map.transpose());
            else if (am.transposed)
                f(a_map.transpose(), b_map);
            else if (bm.transposed)
                f(a_map, b_map.transpose());
            else
                f(a_map, b_map);
        };

        // Staircase (R3b): i and j lead the row and column groups, so the
        // rows of one row-index value x are one slab and the kept columns
        // one range. Its tasks are (step x, 64-wide column block).
        const bool stair = pair_half && !m.empty() && !n.empty() &&
                           ((m[0] == 'i' && n[0] == 'j') || (m[0] == 'j' && n[0] == 'i')) &&
                           n.find(m[0]) == std::string_view::npos &&
                           m.find(n[0]) == std::string_view::npos;
        Eigen::Index steps = 1, R = M, C = N;
        if (stair) {
            steps = out_dims[out_labels.find(m[0])];
            R = M / steps;
            C = N / out_dims[out_labels.find(n[0])];
        }
        // Kept columns of step x: j >= x when i leads the rows, i <= x when j does.
        auto col_range = [&](Eigen::Index x) -> std::pair<Eigen::Index, Eigen::Index>
        {
            if (!stair)
                return {0, N};
            return m[0] == 'i' ? std::pair{x * C, N} : std::pair{Eigen::Index{0}, (x + 1) * C};
        };

        Eigen::Index out_rows = 0, out_cols = 0;
        const CCLayout out_layout =
            cc_contiguous_layout(out_labels, out_dims, m, n, pair_half, out_rows, out_cols);
        const bool out_direct =
            (out_layout == CCLayout::Direct) && (out_rows == M) && (out_cols == N) &&
            (out != am.data) && (out != bm.data);
        const bool out_transposed =
            (out_layout == CCLayout::Transposed) && (out_rows == M) && (out_cols == N) &&
            (out != am.data) && (out != bm.data);

#ifdef EIGEN_USE_BLAS
        // Under external BLAS (Accelerate / OpenBLAS), issue one large dgemm
        // outside OpenMP so BLAS threads and saturates AMX/SIMD without nested
        // thread contention, and accumulate directly into contiguous outputs.
        if (out_direct) {
            Eigen::Map<CCRowMat> out_map(out, M, N);
            with_operands([&](const auto &A, const auto &B)
            {
                if (stair) {
                    for (Eigen::Index x = 0; x < steps; ++x) {
                        const auto [c0, c1] = col_range(x);
                        if (c1 > c0)
                            out_map.block(x * R, c0, R, c1 - c0).noalias() +=
                                coeff * (A.middleRows(x * R, R) * B.middleCols(c0, c1 - c0));
                    }
                } else {
                    out_map.noalias() += coeff * (A * B);
                }
            });
            return;
        }
        if (out_transposed) {
            Eigen::Map<CCRowMat> out_map(out, N, M);
            with_operands([&](const auto &A, const auto &B)
            {
                if (stair) {
                    for (Eigen::Index x = 0; x < steps; ++x) {
                        const auto [c0, c1] = col_range(x);
                        if (c1 > c0)
                            out_map.block(c0, x * R, c1 - c0, R).noalias() +=
                                coeff * (B.middleCols(c0, c1 - c0).transpose() *
                                         A.middleRows(x * R, R).transpose());
                    }
                } else {
                    out_map.noalias() += coeff * (B.transpose() * A.transpose());
                }
            });
            return;
        }
        thread_local CCRowMat prod;
        prod.resize(M, N);
        with_operands([&](const auto &A, const auto &B)
        {
            if (stair) {
                for (Eigen::Index x = 0; x < steps; ++x) {
                    const auto [c0, c1] = col_range(x);
                    if (c1 > c0)
                        prod.block(x * R, c0, R, c1 - c0).noalias() =
                            A.middleRows(x * R, R) * B.middleCols(c0, c1 - c0);
                }
            } else {
                prod.noalias() = A * B;
            }
        });
#else
        thread_local CCRowMat prod;
        prod.resize(M, N);
        CCRowMat &prod_mut = prod;
        constexpr Eigen::Index block = 64;
        with_operands([&](const auto &A, const auto &B)
        {
            if (stair) {
                std::vector<std::array<Eigen::Index, 3>> tasks;  // (x, first column, width)
                for (Eigen::Index x = 0; x < steps; ++x) {
                    const auto [c0, c1] = col_range(x);
                    for (Eigen::Index s = c0; s < c1; s += block)
                        tasks.push_back({x, s, std::min(block, c1 - s)});
                }
#pragma omp parallel for schedule(dynamic, 1) if (M * N * K >= cc_parallel_min)
                for (std::size_t t = 0; t < tasks.size(); ++t) {
                    const auto [x, s, w] = tasks[t];
                    prod_mut.block(x * R, s, R, w).noalias() = A.middleRows(x * R, R) * B.middleCols(s, w);
                }
                return;
            }
            const bool by_rows = M >= N;
            const Eigen::Index extent = by_rows ? M : N;
            const Eigen::Index n_blocks = (extent + block - 1) / block;
#pragma omp parallel for schedule(static) if (M * N * K >= cc_parallel_min)
            for (Eigen::Index t = 0; t < n_blocks; ++t) {
                const Eigen::Index s = t * block, w = std::min(block, extent - s);
                if (by_rows)
                    prod_mut.middleRows(s, w).noalias() = A.middleRows(s, w) * B;
                else
                    prod_mut.middleCols(s, w).noalias() = A * B.middleCols(s, w);
            }
        });
#endif

        const CCRowMat &prod_ref = prod;
        const auto mo = cc_group_offsets(out_labels, out_dims, m, pair_half);
        const auto no = cc_group_offsets(out_labels, out_dims, n, pair_half);
#pragma omp parallel for schedule(static) if (M * N >= cc_parallel_min)
        for (Eigen::Index i = 0; i < M; ++i) {
            const auto [c0, c1] = col_range(i / R);
            for (Eigen::Index j = c0; j < c1; ++j)
                out[mo[i] + no[j]] += coeff * prod_ref(i, j);
        }
    }
} // namespace HartreeFock::Correlation::CC

#endif
