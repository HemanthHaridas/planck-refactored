#ifndef HF_POSTHF_CC_COMMON_H
#define HF_POSTHF_CC_COMMON_H

#include <Eigen/Core>
#include <cassert>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Forward declaration, not base/types.h: every CC header (and the generated
// kernel registry) includes this one, and must not recompile on every
// types.h edit.
namespace HartreeFock
{
    struct Calculator;
}

namespace HartreeFock::Correlation::CC
{
    namespace detail
    {
        // Fixed-rank element access is the innermost operation of every CC kernel, so it
        // is inlined here rather than left out-of-line in common.cpp. The out-of-line form
        // built two std::vector<int> per access (dims + indices) and returned a
        // std::expected; with no LTO configured it could not be inlined away, costing two
        // heap allocations per element read. Measured at 13.5x on the rank-3 triples
        // kernel -- the dominant term in the generated-vs-hand-written gap.
        // See docs/CCGEN_GENERATED_CC_COST.md.
        //
        // The debug assert keeps BOTH conditions the old checked_fixed_rank_index enforced:
        // per-index range, and offset < data_size. The storage half is not redundant with
        // the constructors' size validation -- `data` is a public member that call sites
        // assign directly after construction (e.g. tensor_backend.cpp:197-198), so the
        // size invariant is breakable post-construction by design.
        [[nodiscard]] inline bool fixed_rank_index_valid(
            std::initializer_list<int> dims,
            std::initializer_list<int> indices,
            std::size_t data_size) noexcept
        {
            std::size_t offset = 0;
            const int *dim = dims.begin();
            const int *idx = indices.begin();
            for (std::size_t pos = 0; pos < dims.size(); ++pos)
            {
                if (idx[pos] < 0 || idx[pos] >= dim[pos])
                    return false;
                offset *= static_cast<std::size_t>(dim[pos]);
                offset += static_cast<std::size_t>(idx[pos]);
            }
            return offset < data_size;
        }

        // Same, for the runtime-rank tensors whose dims live in a std::vector.
        [[nodiscard]] inline bool nd_index_valid(
            const std::vector<int> &dims,
            std::initializer_list<int> indices,
            std::size_t data_size) noexcept
        {
            if (dims.size() != indices.size())
                return false;
            std::size_t offset = 0;
            const int *idx = indices.begin();
            for (std::size_t pos = 0; pos < dims.size(); ++pos)
            {
                if (idx[pos] < 0 || idx[pos] >= dims[pos])
                    return false;
                offset *= static_cast<std::size_t>(dims[pos]);
                offset += static_cast<std::size_t>(idx[pos]);
            }
            return offset < data_size;
        }

        // Row-major flat offset for a runtime-rank tensor, computed straight off the
        // initializer_list. The out-of-line overload copies the list into a std::vector
        // (`to_vector`) before calling flatten_index, i.e. one heap allocation per element
        // access -- and the rank-4 generated kernel performs 23338 such accesses per
        // residual evaluation, which is why the fixed-rank fix alone left rank 4 unchanged.
        [[nodiscard]] inline std::size_t nd_flat_index(
            const std::vector<int> &dims,
            std::initializer_list<int> indices) noexcept
        {
            std::size_t offset = 0;
            const int *idx = indices.begin();
            for (std::size_t pos = 0; pos < dims.size(); ++pos)
            {
                offset *= static_cast<std::size_t>(dims[pos]);
                offset += static_cast<std::size_t>(idx[pos]);
            }
            return offset;
        }
    } // namespace detail

    // Checked boundaries: create(), validate_storage(), at(), set(), and
    // checked_tensor_view() return validation errors through std::expected.
    // Constructors and vector-index operator() overloads throw invalid_argument,
    // length_error, or out_of_range on invalid input. Allocation failures may
    // still throw from factories, as they do from std::vector.
    //
    // Fixed-rank and initializer-list operator() remain unchecked, noexcept hot
    // paths in Release. Validate shape/storage before entering kernels. Public
    // shape/storage mutation requires revalidation and invalidates borrowed views;
    // never resize an owner while a kernel holds a view. Raw-pointer views cannot
    // verify allocation extent or lifetime: the caller owns those preconditions.
    struct Tensor2D
    {
        int dim1 = 0;
        int dim2 = 0;
        std::vector<double> data;

        Tensor2D() = default;
        Tensor2D(int d1, int d2, double value = 0.0);
        Tensor2D(int d1, int d2, std::vector<double> values);

        [[nodiscard]] static std::expected<Tensor2D, std::string> create(
            int d1, int d2, double value = 0.0);
        [[nodiscard]] static std::expected<Tensor2D, std::string> create(
            int d1, int d2, std::vector<double> values);

        [[nodiscard]] std::size_t size() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(int i, int j) const;
        [[nodiscard]] std::expected<void, std::string> set(int i, int j, double value);

        double &operator()(int i, int j) noexcept
        {
            assert(detail::fixed_rank_index_valid({dim1, dim2}, {i, j}, data.size()) &&
                   "Tensor2D index validation failed");
            return data[static_cast<std::size_t>(i) * static_cast<std::size_t>(dim2) +
                        static_cast<std::size_t>(j)];
        }

        const double &operator()(int i, int j) const noexcept
        {
            assert(detail::fixed_rank_index_valid({dim1, dim2}, {i, j}, data.size()) &&
                   "Tensor2D index validation failed");
            return data[static_cast<std::size_t>(i) * static_cast<std::size_t>(dim2) +
                        static_cast<std::size_t>(j)];
        }
    };

    struct Tensor4D
    {
        int dim1 = 0;
        int dim2 = 0;
        int dim3 = 0;
        int dim4 = 0;
        std::vector<double> data;

        Tensor4D() = default;
        Tensor4D(int d1, int d2, int d3, int d4, double value = 0.0);
        Tensor4D(int d1, int d2, int d3, int d4, std::vector<double> values);

        [[nodiscard]] static std::expected<Tensor4D, std::string> create(
            int d1, int d2, int d3, int d4, double value = 0.0);
        [[nodiscard]] static std::expected<Tensor4D, std::string> create(
            int d1, int d2, int d3, int d4, std::vector<double> values);

        [[nodiscard]] std::size_t size() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(int i, int j, int k, int l) const;
        [[nodiscard]] std::expected<void, std::string> set(int i, int j, int k, int l, double value);

        double &operator()(int i, int j, int k, int l) noexcept
        {
            assert(detail::fixed_rank_index_valid(
                       {dim1, dim2, dim3, dim4}, {i, j, k, l}, data.size()) &&
                   "Tensor4D index validation failed");
            return data[((static_cast<std::size_t>(i) * static_cast<std::size_t>(dim2) +
                          static_cast<std::size_t>(j)) *
                             static_cast<std::size_t>(dim3) +
                         static_cast<std::size_t>(k)) *
                            static_cast<std::size_t>(dim4) +
                        static_cast<std::size_t>(l)];
        }

        const double &operator()(int i, int j, int k, int l) const noexcept
        {
            assert(detail::fixed_rank_index_valid(
                       {dim1, dim2, dim3, dim4}, {i, j, k, l}, data.size()) &&
                   "Tensor4D index validation failed");
            return data[((static_cast<std::size_t>(i) * static_cast<std::size_t>(dim2) +
                          static_cast<std::size_t>(j)) *
                             static_cast<std::size_t>(dim3) +
                         static_cast<std::size_t>(k)) *
                            static_cast<std::size_t>(dim4) +
                        static_cast<std::size_t>(l)];
        }
    };

    struct Tensor6D
    {
        int dim1 = 0;
        int dim2 = 0;
        int dim3 = 0;
        int dim4 = 0;
        int dim5 = 0;
        int dim6 = 0;
        std::vector<double> data;

        Tensor6D() = default;
        Tensor6D(int d1, int d2, int d3, int d4, int d5, int d6, double value = 0.0);
        Tensor6D(int d1, int d2, int d3, int d4, int d5, int d6, std::vector<double> values);

        [[nodiscard]] static std::expected<Tensor6D, std::string> create(
            int d1, int d2, int d3, int d4, int d5, int d6, double value = 0.0);
        [[nodiscard]] static std::expected<Tensor6D, std::string> create(
            int d1, int d2, int d3, int d4, int d5, int d6, std::vector<double> values);

        [[nodiscard]] std::size_t size() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(
            int i, int j, int k, int l, int m, int n) const;
        [[nodiscard]] std::expected<void, std::string> set(
            int i, int j, int k, int l, int m, int n, double value);

        double &operator()(int i, int j, int k, int l, int m, int n) noexcept
        {
            assert(detail::fixed_rank_index_valid(
                       {dim1, dim2, dim3, dim4, dim5, dim6}, {i, j, k, l, m, n}, data.size()) &&
                   "Tensor6D index validation failed");
            return data[flat_index(i, j, k, l, m, n)];
        }

        const double &operator()(int i, int j, int k, int l, int m, int n) const noexcept
        {
            assert(detail::fixed_rank_index_valid(
                       {dim1, dim2, dim3, dim4, dim5, dim6}, {i, j, k, l, m, n}, data.size()) &&
                   "Tensor6D index validation failed");
            return data[flat_index(i, j, k, l, m, n)];
        }

        // Not private: Tensor6D is aggregate/designated-initialized at several call sites,
        // and an access specifier would make it a non-aggregate.
        [[nodiscard]] std::size_t flat_index(
            int i, int j, int k, int l, int m, int n) const noexcept
        {
            return ((((static_cast<std::size_t>(i) * static_cast<std::size_t>(dim2) +
                       static_cast<std::size_t>(j)) *
                          static_cast<std::size_t>(dim3) +
                      static_cast<std::size_t>(k)) *
                         static_cast<std::size_t>(dim4) +
                     static_cast<std::size_t>(l)) *
                        static_cast<std::size_t>(dim5) +
                    static_cast<std::size_t>(m)) *
                       static_cast<std::size_t>(dim6) +
                   static_cast<std::size_t>(n);
        }
    };

    struct TensorND
    {
        std::vector<int> dims;
        std::vector<double> data;

        TensorND() = default;
        explicit TensorND(std::vector<int> dims, double value = 0.0);
        TensorND(std::vector<int> dims, std::vector<double> values);

        [[nodiscard]] static std::expected<TensorND, std::string> create(
            std::vector<int> dims, double value = 0.0);
        [[nodiscard]] static std::expected<TensorND, std::string> create(
            std::vector<int> dims, std::vector<double> values);

        [[nodiscard]] std::size_t size() const noexcept;
        [[nodiscard]] int order() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(std::initializer_list<int> indices) const;
        [[nodiscard]] std::expected<double, std::string> at(std::span<const int> indices) const;
        [[nodiscard]] std::expected<void, std::string> set(
            std::initializer_list<int> indices, double value);
        [[nodiscard]] std::expected<void, std::string> set(
            std::span<const int> indices, double value);

        // The initializer_list overloads are inlined (hot path: the generated arbitrary-order
        // kernels index exclusively through braced lists). The vector<int> overloads stay
        // out-of-line for the handful of non-hot callers that already hold a vector.
        double &operator()(std::initializer_list<int> indices) noexcept
        {
            assert(detail::nd_index_valid(dims, indices, data.size()) &&
                   "TensorND index validation failed");
            return data[detail::nd_flat_index(dims, indices)];
        }

        const double &operator()(std::initializer_list<int> indices) const noexcept
        {
            assert(detail::nd_index_valid(dims, indices, data.size()) &&
                   "TensorND index validation failed");
            return data[detail::nd_flat_index(dims, indices)];
        }

        double &operator()(const std::vector<int> &indices);
        const double &operator()(const std::vector<int> &indices) const;
    };

    struct DenseTensorView
    {
        std::vector<int> dims;
        double *data = nullptr;

        [[nodiscard]] std::size_t size() const;
        [[nodiscard]] int order() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(std::initializer_list<int> indices) const;
        [[nodiscard]] std::expected<double, std::string> at(std::span<const int> indices) const;
        [[nodiscard]] std::expected<void, std::string> set(
            std::initializer_list<int> indices, double value);
        [[nodiscard]] std::expected<void, std::string> set(
            std::span<const int> indices, double value);

        double &operator()(std::initializer_list<int> indices) noexcept
        {
            assert(detail::nd_index_valid(dims, indices, size()) &&
                   "DenseTensorView index validation failed");
            return data[detail::nd_flat_index(dims, indices)];
        }

        const double &operator()(std::initializer_list<int> indices) const noexcept
        {
            assert(detail::nd_index_valid(dims, indices, size()) &&
                   "DenseTensorView index validation failed");
            return data[detail::nd_flat_index(dims, indices)];
        }

        double &operator()(const std::vector<int> &indices);
        const double &operator()(const std::vector<int> &indices) const;
    };

    struct ConstDenseTensorView
    {
        std::vector<int> dims;
        const double *data = nullptr;

        [[nodiscard]] std::size_t size() const;
        [[nodiscard]] int order() const noexcept;
        [[nodiscard]] std::expected<void, std::string> validate_storage() const;
        [[nodiscard]] std::expected<double, std::string> at(std::initializer_list<int> indices) const;
        [[nodiscard]] std::expected<double, std::string> at(std::span<const int> indices) const;

        const double &operator()(std::initializer_list<int> indices) const noexcept
        {
            assert(detail::nd_index_valid(dims, indices, size()) &&
                   "ConstDenseTensorView index validation failed");
            return data[detail::nd_flat_index(dims, indices)];
        }

        const double &operator()(const std::vector<int> &indices) const;
    };

    // Read-only view with the rank fixed at compile time, for generated kernels.
    // ConstDenseTensorView's braced access loops over a runtime rank and builds its
    // index array in memory on every read; at the registry's -O1 neither unrolls, and
    // the int stores also block hoisting of neighbouring Tensor4D dims. This view
    // expands the offset by a fold over the rank, so each read is inline arithmetic
    // at any optimization level (5.7x on a triples nest at -O1;
    // docs/CCGEN_GENERATED_CC_COST.md). Plain int dims, no std::vector, so the
    // compiler can keep them in registers across the loops.
    template <int N>
    struct ConstFixedRankView
    {
        const double *data = nullptr;
        int dims[N] = {};

        template <class... I>
        const double &operator()(I... indices) const noexcept
        {
            static_assert(sizeof...(I) == N, "ConstFixedRankView: wrong number of indices");
            const int idx[N] = {static_cast<int>(indices)...};
            return data[offset(idx, std::make_integer_sequence<int, N>{})];
        }

        // Checked element read active under NDEBUG; keeps operator() unchecked on hot loops.
        template <class... I>
        [[nodiscard]] std::expected<double, std::string> at(I... indices) const
        {
            static_assert(sizeof...(I) == N, "ConstFixedRankView: wrong number of indices");
            static_assert((std::is_integral_v<I> && ...), "ConstFixedRankView: indices must be integral");
            // Reject before narrowing: a large size_t must not wrap into an
            // apparently valid int index at a checked boundary.
            if (((indices < 0 || indices > std::numeric_limits<int>::max()) || ...))
                return std::unexpected("ConstFixedRankView: tensor index out of bounds");
            const int idx[N] = {static_cast<int>(indices)...};
            std::size_t total = 1;
            for (int p = 0; p < N; ++p)
            {
                if (dims[p] < 0)
                    return std::unexpected("ConstFixedRankView: tensor dimension cannot be negative");
                const std::size_t d = static_cast<std::size_t>(dims[p]);
                if (d != 0 && total > std::numeric_limits<std::size_t>::max() / d)
                    return std::unexpected("ConstFixedRankView: tensor size overflow");
                total *= d;
            }
            if (total > 0 && data == nullptr)
                return std::unexpected("ConstFixedRankView: null tensor view data pointer");
            std::size_t off = 0;
            for (int p = 0; p < N; ++p)
            {
                if (idx[p] < 0 || idx[p] >= dims[p])
                    return std::unexpected("ConstFixedRankView: tensor index out of bounds");
                off = off * static_cast<std::size_t>(dims[p]) + static_cast<std::size_t>(idx[p]);
            }
            return data[off];
        }

    private:
        template <int... P>
        std::size_t offset(const int (&idx)[N], std::integer_sequence<int, P...>) const noexcept
        {
            assert(((idx[P] >= 0 && idx[P] < dims[P]) && ...) &&
                   "ConstFixedRankView index out of range");
            std::size_t off = 0;
            ((off = off * static_cast<std::size_t>(dims[P]) + static_cast<std::size_t>(idx[P])), ...);
            return off;
        }
    };

    // Binds a runtime-rank view at rank N; the rank must match.
    template <int N>
    [[nodiscard]] ConstFixedRankView<N> fixed_rank_view(const ConstDenseTensorView &view) noexcept
    {
        assert(view.order() == N && "fixed_rank_view: rank mismatch");
        ConstFixedRankView<N> out;
        out.data = view.data;
        for (int p = 0; p < N; ++p)
            out.dims[p] = view.dims[static_cast<std::size_t>(p)];
        return out;
    }

    // Checked binding active under NDEBUG: validates rank and underlying view storage.
    template <int N>
    [[nodiscard]] std::expected<ConstFixedRankView<N>, std::string> checked_fixed_rank_view(
        const ConstDenseTensorView &view)
    {
        if (view.order() != N)
            return std::unexpected("checked_fixed_rank_view: tensor rank does not match target rank");
        if (auto valid = view.validate_storage(); !valid)
            return std::unexpected(valid.error());
        ConstFixedRankView<N> out;
        out.data = view.data;
        for (int p = 0; p < N; ++p)
            out.dims[p] = view.dims[static_cast<std::size_t>(p)];
        return out;
    }

    [[nodiscard]] DenseTensorView make_tensor_view(Tensor2D &tensor);
    [[nodiscard]] DenseTensorView make_tensor_view(Tensor4D &tensor);
    [[nodiscard]] DenseTensorView make_tensor_view(Tensor6D &tensor);
    [[nodiscard]] DenseTensorView make_tensor_view(TensorND &tensor);

    [[nodiscard]] ConstDenseTensorView make_tensor_view(const Tensor2D &tensor);
    [[nodiscard]] ConstDenseTensorView make_tensor_view(const Tensor4D &tensor);
    [[nodiscard]] ConstDenseTensorView make_tensor_view(const Tensor6D &tensor);
    [[nodiscard]] ConstDenseTensorView make_tensor_view(const TensorND &tensor);

    [[nodiscard]] std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor2D &tensor);
    [[nodiscard]] std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor4D &tensor);
    [[nodiscard]] std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor6D &tensor);
    [[nodiscard]] std::expected<DenseTensorView, std::string> checked_tensor_view(TensorND &tensor);

    [[nodiscard]] std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor2D &tensor);
    [[nodiscard]] std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor4D &tensor);
    [[nodiscard]] std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor6D &tensor);
    [[nodiscard]] std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const TensorND &tensor);

    struct RHFReference
    {
        int n_ao = 0;
        int n_mo = 0;
        int n_occ = 0;
        int n_virt = 0;

        // The occupied/virtual partition is stored explicitly so every post-HF
        // routine can reuse the same canonical RHF bookkeeping.
        Eigen::MatrixXd C_occ;
        Eigen::MatrixXd C_virt;
        Eigen::VectorXd eps_occ;
        Eigen::VectorXd eps_virt;
    };

    struct UHFReference
    {
        int n_ao = 0;
        int n_mo = 0;
        int n_occ_alpha = 0;
        int n_occ_beta = 0;
        int n_virt_alpha = 0;
        int n_virt_beta = 0;

        // The unrestricted determinant-space teaching solvers need access to the
        // full alpha and beta canonical MO spaces because occupied and virtual
        // spin orbitals are interleaved manually into a single reference state.
        Eigen::MatrixXd C_alpha;
        Eigen::MatrixXd C_beta;
        Eigen::VectorXd eps_alpha;
        Eigen::VectorXd eps_beta;
    };

    // Build the canonical RHF occupied/virtual partition once so all CC methods
    // share the same validation and indexing conventions.
    std::expected<RHFReference, std::string> build_rhf_reference(
        HartreeFock::Calculator &calculator);

    // The unrestricted CC prototypes start from the canonical UHF alpha/beta
    // orbitals exactly as they come out of the SCF code. The reference builder
    // centralizes the occupation counting and dimension checks so the solvers
    // themselves can stay focused on the coupled-cluster algebra.
    std::expected<UHFReference, std::string> build_uhf_reference(
        HartreeFock::Calculator &calculator);
} // namespace HartreeFock::Correlation::CC

#endif // HF_POSTHF_CC_COMMON_H
