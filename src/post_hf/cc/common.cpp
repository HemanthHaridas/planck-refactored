#include "post_hf/cc/common.h"
#include "post_hf/cc/tensor_backend.h"

#include "base/types.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>

namespace
{
    enum class TensorErrorKind
    {
        InvalidArgument,
        LengthError,
        OutOfRange,
    };

    struct TensorError
    {
        TensorErrorKind kind = TensorErrorKind::InvalidArgument;
        std::string message;
    };

    [[noreturn]] void throw_tensor_error(const TensorError &err)
    {
        switch (err.kind)
        {
        case TensorErrorKind::LengthError:
            throw std::length_error(err.message);
        case TensorErrorKind::OutOfRange:
            throw std::out_of_range(err.message);
        case TensorErrorKind::InvalidArgument:
        default:
            throw std::invalid_argument(err.message);
        }
    }

    // Shared dimension product validator used by all constructors, factories,
    // views, and checked accessors (active in both Debug and Release builds).
    std::expected<std::size_t, TensorError> checked_product(
        std::span<const int> dims,
        const char *label)
    {
        std::size_t total = 1;
        for (const int dim : dims)
        {
            if (dim < 0)
                return std::unexpected(TensorError{
                    TensorErrorKind::InvalidArgument,
                    std::string(label) + ": tensor dimension cannot be negative"});

            const std::size_t dim_size = static_cast<std::size_t>(dim);
            if (dim_size != 0 &&
                total > std::numeric_limits<std::size_t>::max() / dim_size)
                return std::unexpected(TensorError{
                    TensorErrorKind::LengthError,
                    std::string(label) + ": tensor size overflow"});

            total *= dim_size;
        }
        if (total > std::vector<double>{}.max_size())
            return std::unexpected(TensorError{
                TensorErrorKind::LengthError,
                std::string(label) + ": tensor storage size exceeds maximum"});
        return total;
    }

    std::expected<std::size_t, TensorError> validate_owning_storage(
        std::span<const int> dims,
        std::size_t data_size,
        const char *label)
    {
        if (dims.empty() && data_size == 0)
            return std::size_t{0};

        auto expected_size = checked_product(dims, label);
        if (!expected_size)
            return std::unexpected(expected_size.error());
        if (data_size != *expected_size)
            return std::unexpected(TensorError{
                TensorErrorKind::InvalidArgument,
                std::string(label) + ": storage size does not match tensor dimensions"});
        return *expected_size;
    }

    std::expected<std::size_t, TensorError> validate_view_data(
        std::span<const int> dims,
        const double *data,
        const char *label)
    {
        if (dims.empty() && data == nullptr)
            return std::size_t{0};

        auto expected_size = checked_product(dims, label);
        if (!expected_size)
            return std::unexpected(expected_size.error());
        if (*expected_size > 0 && data == nullptr)
            return std::unexpected(TensorError{
                TensorErrorKind::InvalidArgument,
                std::string(label) + ": null tensor view data pointer"});
        return *expected_size;
    }

    std::expected<std::size_t, TensorError> flatten_checked_index(
        std::span<const int> dims,
        std::span<const int> indices,
        std::size_t valid_size,
        const char *label)
    {
        if (dims.size() != indices.size())
            return std::unexpected(TensorError{
                TensorErrorKind::InvalidArgument,
                std::string(label) + ": index count does not match tensor order"});

        std::size_t offset = 0;
        for (std::size_t pos = 0; pos < dims.size(); ++pos)
        {
            const int dim = dims[pos];
            const int idx = indices[pos];
            if (idx < 0 || idx >= dim)
                return std::unexpected(TensorError{
                    TensorErrorKind::OutOfRange,
                    std::string(label) + ": tensor index out of bounds"});

            offset *= static_cast<std::size_t>(dim);
            offset += static_cast<std::size_t>(idx);
        }
        if (offset >= valid_size)
            return std::unexpected(TensorError{
                TensorErrorKind::OutOfRange,
                std::string(label) + ": flattened offset exceeds tensor storage"});
        return offset;
    }

    std::expected<std::size_t, TensorError> checked_owning_offset(
        std::span<const int> dims,
        std::span<const int> indices,
        std::size_t data_size,
        const char *label)
    {
        auto valid_size = validate_owning_storage(dims, data_size, label);
        if (!valid_size)
            return std::unexpected(valid_size.error());
        return flatten_checked_index(dims, indices, *valid_size, label);
    }

    std::expected<std::size_t, TensorError> checked_view_offset(
        std::span<const int> dims,
        std::span<const int> indices,
        const double *data,
        const char *label)
    {
        auto valid_size = validate_view_data(dims, data, label);
        if (!valid_size)
            return std::unexpected(valid_size.error());
        return flatten_checked_index(dims, indices, *valid_size, label);
    }

    std::expected<void, std::string> unwrap_void(
        std::expected<std::size_t, TensorError> res)
    {
        if (!res)
            return std::unexpected(std::move(res.error().message));
        return {};
    }

    std::expected<double, std::string> checked_read_owning(
        std::span<const int> dims,
        std::span<const int> indices,
        const std::vector<double> &data,
        const char *label)
    {
        auto off = checked_owning_offset(dims, indices, data.size(), label);
        if (!off)
            return std::unexpected(std::move(off.error().message));
        return data[*off];
    }

    std::expected<void, std::string> checked_write_owning(
        std::span<const int> dims,
        std::span<const int> indices,
        std::vector<double> &data,
        double value,
        const char *label)
    {
        auto off = checked_owning_offset(dims, indices, data.size(), label);
        if (!off)
            return std::unexpected(std::move(off.error().message));
        data[*off] = value;
        return {};
    }

    std::expected<double, std::string> checked_read_view(
        std::span<const int> dims,
        std::span<const int> indices,
        const double *data,
        const char *label)
    {
        auto off = checked_view_offset(dims, indices, data, label);
        if (!off)
            return std::unexpected(std::move(off.error().message));
        return data[*off];
    }

    std::expected<void, std::string> checked_write_view(
        std::span<const int> dims,
        std::span<const int> indices,
        double *data,
        double value,
        const char *label)
    {
        auto off = checked_view_offset(dims, indices, data, label);
        if (!off)
            return std::unexpected(std::move(off.error().message));
        data[*off] = value;
        return {};
    }

    std::vector<double> make_filled_storage(
        std::span<const int> dims,
        double value,
        const char *label)
    {
        auto total = checked_product(dims, label);
        if (!total)
            throw_tensor_error(total.error());
        return std::vector<double>(*total, value);
    }

    std::vector<double> validate_flat_storage(
        std::span<const int> dims,
        std::vector<double> values,
        const char *label)
    {
        auto expected_size = checked_product(dims, label);
        if (!expected_size)
            throw_tensor_error(expected_size.error());
        if (values.size() != *expected_size)
            throw_tensor_error(TensorError{
                TensorErrorKind::InvalidArgument,
                std::string(label) + ": flat data size does not match dimensions"});
        return values;
    }

} // namespace

namespace HartreeFock::Correlation::CC
{
    namespace
    {
        [[nodiscard]] int count_electrons(const HartreeFock::Calculator &calculator)
        {
            int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            return n_electrons;
        }
    } // namespace

    Tensor2D::Tensor2D(int d1, int d2, double value)
        : dim1(d1),
          dim2(d2),
          data(make_filled_storage(std::array<int, 2>{d1, d2}, value, "Tensor2D"))
    {
    }

    Tensor2D::Tensor2D(int d1, int d2, std::vector<double> values)
        : dim1(d1),
          dim2(d2),
          data(validate_flat_storage(std::array<int, 2>{d1, d2}, std::move(values), "Tensor2D"))
    {
    }

    std::expected<Tensor2D, std::string> Tensor2D::create(int d1, int d2, double value)
    {
        const std::array<int, 2> dims{d1, d2};
        auto total = checked_product(dims, "Tensor2D");
        if (!total)
            return std::unexpected(std::move(total.error().message));
        Tensor2D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.data.assign(*total, value);
        return out;
    }

    std::expected<Tensor2D, std::string> Tensor2D::create(int d1, int d2, std::vector<double> values)
    {
        const std::array<int, 2> dims{d1, d2};
        auto valid = validate_owning_storage(dims, values.size(), "Tensor2D");
        if (!valid)
            return std::unexpected(std::move(valid.error().message));
        Tensor2D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.data = std::move(values);
        return out;
    }

    std::size_t Tensor2D::size() const noexcept
    {
        return data.size();
    }

    std::expected<void, std::string> Tensor2D::validate_storage() const
    {
        const std::array<int, 2> dims{dim1, dim2};
        return unwrap_void(validate_owning_storage(dims, data.size(), "Tensor2D"));
    }

    std::expected<double, std::string> Tensor2D::at(int i, int j) const
    {
        const std::array<int, 2> dims{dim1, dim2};
        const std::array<int, 2> idx{i, j};
        return checked_read_owning(dims, idx, data, "Tensor2D");
    }

    std::expected<void, std::string> Tensor2D::set(int i, int j, double value)
    {
        const std::array<int, 2> dims{dim1, dim2};
        const std::array<int, 2> idx{i, j};
        return checked_write_owning(dims, idx, data, value, "Tensor2D");
    }

    // Tensor2D::operator() is inlined in common.h (hot path; see the note there).

    Tensor4D::Tensor4D(int d1, int d2, int d3, int d4, double value)
        : dim1(d1),
          dim2(d2),
          dim3(d3),
          dim4(d4),
          data(make_filled_storage(std::array<int, 4>{d1, d2, d3, d4}, value, "Tensor4D"))
    {
    }

    Tensor4D::Tensor4D(int d1, int d2, int d3, int d4, std::vector<double> values)
        : dim1(d1),
          dim2(d2),
          dim3(d3),
          dim4(d4),
          data(validate_flat_storage(std::array<int, 4>{d1, d2, d3, d4}, std::move(values), "Tensor4D"))
    {
    }

    std::expected<Tensor4D, std::string> Tensor4D::create(
        int d1, int d2, int d3, int d4, double value)
    {
        const std::array<int, 4> dims{d1, d2, d3, d4};
        auto total = checked_product(dims, "Tensor4D");
        if (!total)
            return std::unexpected(std::move(total.error().message));
        Tensor4D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.dim3 = d3;
        out.dim4 = d4;
        out.data.assign(*total, value);
        return out;
    }

    std::expected<Tensor4D, std::string> Tensor4D::create(
        int d1, int d2, int d3, int d4, std::vector<double> values)
    {
        const std::array<int, 4> dims{d1, d2, d3, d4};
        auto valid = validate_owning_storage(dims, values.size(), "Tensor4D");
        if (!valid)
            return std::unexpected(std::move(valid.error().message));
        Tensor4D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.dim3 = d3;
        out.dim4 = d4;
        out.data = std::move(values);
        return out;
    }

    std::size_t Tensor4D::size() const noexcept
    {
        return data.size();
    }

    std::expected<void, std::string> Tensor4D::validate_storage() const
    {
        const std::array<int, 4> dims{dim1, dim2, dim3, dim4};
        return unwrap_void(validate_owning_storage(dims, data.size(), "Tensor4D"));
    }

    std::expected<double, std::string> Tensor4D::at(int i, int j, int k, int l) const
    {
        const std::array<int, 4> dims{dim1, dim2, dim3, dim4};
        const std::array<int, 4> idx{i, j, k, l};
        return checked_read_owning(dims, idx, data, "Tensor4D");
    }

    std::expected<void, std::string> Tensor4D::set(int i, int j, int k, int l, double value)
    {
        const std::array<int, 4> dims{dim1, dim2, dim3, dim4};
        const std::array<int, 4> idx{i, j, k, l};
        return checked_write_owning(dims, idx, data, value, "Tensor4D");
    }

    // Tensor4D::operator() is inlined in common.h (hot path; see the note there).

    Tensor6D::Tensor6D(int d1, int d2, int d3, int d4, int d5, int d6, double value)
        : dim1(d1),
          dim2(d2),
          dim3(d3),
          dim4(d4),
          dim5(d5),
          dim6(d6),
          data(make_filled_storage(std::array<int, 6>{d1, d2, d3, d4, d5, d6}, value, "Tensor6D"))
    {
    }

    Tensor6D::Tensor6D(int d1, int d2, int d3, int d4, int d5, int d6, std::vector<double> values)
        : dim1(d1),
          dim2(d2),
          dim3(d3),
          dim4(d4),
          dim5(d5),
          dim6(d6),
          data(validate_flat_storage(std::array<int, 6>{d1, d2, d3, d4, d5, d6}, std::move(values), "Tensor6D"))
    {
    }

    std::expected<Tensor6D, std::string> Tensor6D::create(
        int d1, int d2, int d3, int d4, int d5, int d6, double value)
    {
        const std::array<int, 6> dims{d1, d2, d3, d4, d5, d6};
        auto total = checked_product(dims, "Tensor6D");
        if (!total)
            return std::unexpected(std::move(total.error().message));
        Tensor6D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.dim3 = d3;
        out.dim4 = d4;
        out.dim5 = d5;
        out.dim6 = d6;
        out.data.assign(*total, value);
        return out;
    }

    std::expected<Tensor6D, std::string> Tensor6D::create(
        int d1, int d2, int d3, int d4, int d5, int d6, std::vector<double> values)
    {
        const std::array<int, 6> dims{d1, d2, d3, d4, d5, d6};
        auto valid = validate_owning_storage(dims, values.size(), "Tensor6D");
        if (!valid)
            return std::unexpected(std::move(valid.error().message));
        Tensor6D out;
        out.dim1 = d1;
        out.dim2 = d2;
        out.dim3 = d3;
        out.dim4 = d4;
        out.dim5 = d5;
        out.dim6 = d6;
        out.data = std::move(values);
        return out;
    }

    std::size_t Tensor6D::size() const noexcept
    {
        return data.size();
    }

    std::expected<void, std::string> Tensor6D::validate_storage() const
    {
        const std::array<int, 6> dims{dim1, dim2, dim3, dim4, dim5, dim6};
        return unwrap_void(validate_owning_storage(dims, data.size(), "Tensor6D"));
    }

    std::expected<double, std::string> Tensor6D::at(
        int i, int j, int k, int l, int m, int n) const
    {
        const std::array<int, 6> dims{dim1, dim2, dim3, dim4, dim5, dim6};
        const std::array<int, 6> idx{i, j, k, l, m, n};
        return checked_read_owning(dims, idx, data, "Tensor6D");
    }

    std::expected<void, std::string> Tensor6D::set(
        int i, int j, int k, int l, int m, int n, double value)
    {
        const std::array<int, 6> dims{dim1, dim2, dim3, dim4, dim5, dim6};
        const std::array<int, 6> idx{i, j, k, l, m, n};
        return checked_write_owning(dims, idx, data, value, "Tensor6D");
    }

    // Tensor6D::operator() is inlined in common.h (hot path; see the note there).

    TensorND::TensorND(std::vector<int> dims_in, double value)
        : dims(std::move(dims_in)),
          data(make_filled_storage(dims, value, "TensorND"))
    {
    }

    TensorND::TensorND(std::vector<int> dims_in, std::vector<double> values)
        : dims(std::move(dims_in)),
          data(validate_flat_storage(dims, std::move(values), "TensorND"))
    {
    }

    std::expected<TensorND, std::string> TensorND::create(
        std::vector<int> dims_in, double value)
    {
        auto total = checked_product(dims_in, "TensorND");
        if (!total)
            return std::unexpected(std::move(total.error().message));
        TensorND out;
        out.dims = std::move(dims_in);
        out.data.assign(*total, value);
        return out;
    }

    std::expected<TensorND, std::string> TensorND::create(
        std::vector<int> dims_in, std::vector<double> values)
    {
        auto expected_size = checked_product(dims_in, "TensorND");
        if (!expected_size)
            return std::unexpected(std::move(expected_size.error().message));
        if (values.size() != *expected_size)
            return std::unexpected("TensorND: flat data size does not match dimensions");
        TensorND out;
        out.dims = std::move(dims_in);
        out.data = std::move(values);
        return out;
    }

    std::size_t TensorND::size() const noexcept
    {
        return data.size();
    }

    int TensorND::order() const noexcept
    {
        return static_cast<int>(dims.size());
    }

    std::expected<void, std::string> TensorND::validate_storage() const
    {
        return unwrap_void(validate_owning_storage(dims, data.size(), "TensorND"));
    }

    std::expected<double, std::string> TensorND::at(std::initializer_list<int> indices) const
    {
        return at(std::span<const int>(indices.begin(), indices.size()));
    }

    std::expected<double, std::string> TensorND::at(std::span<const int> indices) const
    {
        return checked_read_owning(dims, indices, data, "TensorND");
    }

    std::expected<void, std::string> TensorND::set(
        std::initializer_list<int> indices, double value)
    {
        return set(std::span<const int>(indices.begin(), indices.size()), value);
    }

    std::expected<void, std::string> TensorND::set(std::span<const int> indices, double value)
    {
        return checked_write_owning(dims, indices, data, value, "TensorND");
    }

    // TensorND::operator()(initializer_list) is inlined in common.h (hot path).

    double &TensorND::operator()(const std::vector<int> &indices)
    {
        auto offset = checked_owning_offset(dims, indices, data.size(), "TensorND");
        if (!offset)
            throw_tensor_error(offset.error());
        return data[*offset];
    }

    const double &TensorND::operator()(const std::vector<int> &indices) const
    {
        auto offset = checked_owning_offset(dims, indices, data.size(), "TensorND");
        if (!offset)
            throw_tensor_error(offset.error());
        return data[*offset];
    }

    std::size_t DenseTensorView::size() const
    {
        auto total = validate_view_data(dims, data, "DenseTensorView");
        if (!total)
            throw_tensor_error(total.error());
        return *total;
    }

    int DenseTensorView::order() const noexcept
    {
        return static_cast<int>(dims.size());
    }

    std::expected<void, std::string> DenseTensorView::validate_storage() const
    {
        return unwrap_void(validate_view_data(dims, data, "DenseTensorView"));
    }

    std::expected<double, std::string> DenseTensorView::at(std::initializer_list<int> indices) const
    {
        return at(std::span<const int>(indices.begin(), indices.size()));
    }

    std::expected<double, std::string> DenseTensorView::at(std::span<const int> indices) const
    {
        return checked_read_view(dims, indices, data, "DenseTensorView");
    }

    std::expected<void, std::string> DenseTensorView::set(
        std::initializer_list<int> indices, double value)
    {
        return set(std::span<const int>(indices.begin(), indices.size()), value);
    }

    std::expected<void, std::string> DenseTensorView::set(
        std::span<const int> indices, double value)
    {
        return checked_write_view(dims, indices, data, value, "DenseTensorView");
    }

    // DenseTensorView::operator()(initializer_list) is inlined in common.h (hot path).

    double &DenseTensorView::operator()(const std::vector<int> &indices)
    {
        auto offset = checked_view_offset(dims, indices, data, "DenseTensorView");
        if (!offset)
            throw_tensor_error(offset.error());
        return data[*offset];
    }

    const double &DenseTensorView::operator()(const std::vector<int> &indices) const
    {
        auto offset = checked_view_offset(dims, indices, data, "DenseTensorView");
        if (!offset)
            throw_tensor_error(offset.error());
        return data[*offset];
    }

    std::size_t ConstDenseTensorView::size() const
    {
        auto total = validate_view_data(dims, data, "ConstDenseTensorView");
        if (!total)
            throw_tensor_error(total.error());
        return *total;
    }

    int ConstDenseTensorView::order() const noexcept
    {
        return static_cast<int>(dims.size());
    }

    std::expected<void, std::string> ConstDenseTensorView::validate_storage() const
    {
        return unwrap_void(validate_view_data(dims, data, "ConstDenseTensorView"));
    }

    std::expected<double, std::string> ConstDenseTensorView::at(std::initializer_list<int> indices) const
    {
        return at(std::span<const int>(indices.begin(), indices.size()));
    }

    std::expected<double, std::string> ConstDenseTensorView::at(std::span<const int> indices) const
    {
        return checked_read_view(dims, indices, data, "ConstDenseTensorView");
    }

    // ConstDenseTensorView::operator()(initializer_list) is inlined in common.h (hot path).

    const double &ConstDenseTensorView::operator()(const std::vector<int> &indices) const
    {
        auto offset = checked_view_offset(dims, indices, data, "ConstDenseTensorView");
        if (!offset)
            throw_tensor_error(offset.error());
        return data[*offset];
    }

    DenseTensorView make_tensor_view(Tensor2D &tensor)
    {
        return DenseTensorView{
            .dims = {tensor.dim1, tensor.dim2},
            .data = tensor.data.data(),
        };
    }

    DenseTensorView make_tensor_view(Tensor4D &tensor)
    {
        return DenseTensorView{
            .dims = {tensor.dim1, tensor.dim2, tensor.dim3, tensor.dim4},
            .data = tensor.data.data(),
        };
    }

    DenseTensorView make_tensor_view(Tensor6D &tensor)
    {
        return DenseTensorView{
            .dims = {tensor.dim1, tensor.dim2, tensor.dim3, tensor.dim4, tensor.dim5, tensor.dim6},
            .data = tensor.data.data(),
        };
    }

    DenseTensorView make_tensor_view(TensorND &tensor)
    {
        return DenseTensorView{
            .dims = tensor.dims,
            .data = tensor.data.empty() ? nullptr : tensor.data.data(),
        };
    }

    ConstDenseTensorView make_tensor_view(const Tensor2D &tensor)
    {
        return ConstDenseTensorView{
            .dims = {tensor.dim1, tensor.dim2},
            .data = tensor.data.data(),
        };
    }

    ConstDenseTensorView make_tensor_view(const Tensor4D &tensor)
    {
        return ConstDenseTensorView{
            .dims = {tensor.dim1, tensor.dim2, tensor.dim3, tensor.dim4},
            .data = tensor.data.data(),
        };
    }

    ConstDenseTensorView make_tensor_view(const Tensor6D &tensor)
    {
        return ConstDenseTensorView{
            .dims = {tensor.dim1, tensor.dim2, tensor.dim3, tensor.dim4, tensor.dim5, tensor.dim6},
            .data = tensor.data.data(),
        };
    }

    ConstDenseTensorView make_tensor_view(const TensorND &tensor)
    {
        return ConstDenseTensorView{
            .dims = tensor.dims,
            .data = tensor.data.empty() ? nullptr : tensor.data.data(),
        };
    }

    namespace
    {
        template <typename ViewType, typename TensorType>
        std::expected<ViewType, std::string> checked_tensor_view_impl(TensorType &tensor)
        {
            if (auto valid = tensor.validate_storage(); !valid)
                return std::unexpected(valid.error());
            return make_tensor_view(tensor);
        }
    } // namespace

    std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor2D &tensor)
    {
        return checked_tensor_view_impl<DenseTensorView>(tensor);
    }

    std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor4D &tensor)
    {
        return checked_tensor_view_impl<DenseTensorView>(tensor);
    }

    std::expected<DenseTensorView, std::string> checked_tensor_view(Tensor6D &tensor)
    {
        return checked_tensor_view_impl<DenseTensorView>(tensor);
    }

    std::expected<DenseTensorView, std::string> checked_tensor_view(TensorND &tensor)
    {
        return checked_tensor_view_impl<DenseTensorView>(tensor);
    }

    std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor2D &tensor)
    {
        return checked_tensor_view_impl<ConstDenseTensorView>(tensor);
    }

    std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor4D &tensor)
    {
        return checked_tensor_view_impl<ConstDenseTensorView>(tensor);
    }

    std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const Tensor6D &tensor)
    {
        return checked_tensor_view_impl<ConstDenseTensorView>(tensor);
    }

    std::expected<ConstDenseTensorView, std::string> checked_tensor_view(const TensorND &tensor)
    {
        return checked_tensor_view_impl<ConstDenseTensorView>(tensor);
    }

    std::expected<RHFReference, std::string> build_rhf_reference(
        HartreeFock::Calculator &calculator)
    {
        // The coupled-cluster code assumes a canonical closed-shell reference.
        // Keeping the validation here avoids repeating the same checks in each
        // solver entry point.
        if (!calculator._info._is_converged)
            return std::unexpected("build_rhf_reference: SCF not converged.");
        if (calculator._scf._scf != HartreeFock::SCFType::RHF ||
            calculator._info._scf.is_uhf)
            return std::unexpected("build_rhf_reference: canonical RHF reference required.");

        // working_nbasis() is the SCF working dimension: nbasis() in Cartesian mode,
        // nbasis_sph() in spherical mode. The cached ERI (from ensure_eri) and the MO
        // coefficients are both sized this way in spherical mode, so n_ao must match —
        // it is the AO leg of the AO→MO transform_eri and the row dimension of the MO
        // coefficient matrix. Using nbasis() here would mismatch the spherical ERI/MOs
        // (caught loudly by the C.rows() != n_ao guard below).
        const int n_ao = static_cast<int>(calculator.working_nbasis());
        const Eigen::MatrixXd &C = calculator._info._scf.alpha.mo_coefficients;
        const Eigen::VectorXd &eps = calculator._info._scf.alpha.mo_energies;
        const int n_electrons = count_electrons(calculator);

        if (n_electrons % 2 != 0)
            return std::unexpected("build_rhf_reference: closed-shell RHF reference required.");

        RHFReference ref;
        ref.n_ao = n_ao;
        ref.n_mo = n_ao;
        ref.n_occ = n_electrons / 2;
        ref.n_virt = n_ao - ref.n_occ;

        if (ref.n_occ <= 0 || ref.n_virt <= 0)
            return std::unexpected("build_rhf_reference: no occupied or virtual orbitals.");
        if (C.rows() != n_ao || C.cols() != n_ao)
            return std::unexpected("build_rhf_reference: MO coefficient matrix has wrong dimensions.");
        if (eps.size() != n_ao)
            return std::unexpected("build_rhf_reference: MO energy vector has wrong length.");

        // The SCF driver already orders canonical occupied orbitals before the
        // virtual block, so the CC partition is just a matrix slice.
        ref.C_occ = C.leftCols(ref.n_occ);
        ref.C_virt = C.middleCols(ref.n_occ, ref.n_virt);
        ref.eps_occ = eps.head(ref.n_occ);
        ref.eps_virt = eps.tail(ref.n_virt);
        return ref;
    }

    std::expected<UHFReference, std::string> build_uhf_reference(
        HartreeFock::Calculator &calculator)
    {
        if (!calculator._info._is_converged)
            return std::unexpected("build_uhf_reference: SCF not converged.");
        // ROHF: the common orbitals in both channels, ε_σ = diag(Cᵀ F_σ C), so
        // f_ov ≠ 0 and f_oo, f_vv are not diagonal. Only the determinant-space
        // solver (exact H, ε as a preconditioner) takes that; METHOD_SUPPORT
        // keeps ROHF off every tensor and generated route.
        if (calculator._scf._scf != HartreeFock::SCFType::ROHF && (calculator._scf._scf != HartreeFock::SCFType::UHF ||
                      !calculator._info._scf.is_uhf))
            return std::unexpected("build_uhf_reference: canonical UHF or ROHF reference required.");

        // See build_rhf_reference: n_ao is the SCF working dimension (spherical in
        // spherical mode) so it matches the cached ERI and the spin MO coefficients.
        const int n_ao = static_cast<int>(calculator.working_nbasis());
        const Eigen::MatrixXd &Ca = calculator._info._scf.alpha.mo_coefficients;
        const Eigen::VectorXd &epsa = calculator._info._scf.alpha.mo_energies;
        const Eigen::MatrixXd &Cb = calculator._info._scf.beta.mo_coefficients;
        const Eigen::VectorXd &epsb = calculator._info._scf.beta.mo_energies;

        const int n_electrons = count_electrons(calculator);
        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        const int n_alpha = (n_electrons + n_unpaired) / 2;
        const int n_beta = (n_electrons - n_unpaired) / 2;

        if (n_alpha < 0 || n_beta < 0)
            return std::unexpected("build_uhf_reference: invalid alpha/beta occupation counts.");
        if (n_alpha > n_ao || n_beta > n_ao)
            return std::unexpected("build_uhf_reference: occupied orbitals exceed MO dimension.");
        if (n_alpha == 0 || n_beta == 0)
            return std::unexpected("build_uhf_reference: both spin channels need at least one occupied orbital.");
        if (n_alpha == n_ao || n_beta == n_ao)
            return std::unexpected("build_uhf_reference: both spin channels need at least one virtual orbital.");
        if (Ca.rows() != n_ao || Ca.cols() != n_ao || Cb.rows() != n_ao || Cb.cols() != n_ao)
            return std::unexpected("build_uhf_reference: MO coefficient matrices have wrong dimensions.");
        if (epsa.size() != n_ao || epsb.size() != n_ao)
            return std::unexpected("build_uhf_reference: MO energy vectors have wrong length.");

        UHFReference ref;
        ref.n_ao = n_ao;
        ref.n_mo = n_ao;
        ref.n_occ_alpha = n_alpha;
        ref.n_occ_beta = n_beta;
        ref.n_virt_alpha = n_ao - n_alpha;
        ref.n_virt_beta = n_ao - n_beta;
        ref.C_alpha = Ca;
        ref.C_beta = Cb;
        ref.eps_alpha = epsa;
        ref.eps_beta = epsb;
        return ref;
    }

    // Lookups on the tensor-backend reference and block cache. They live here,
    // not with the builders in ucc_blocks.cpp, because the generated kernels call
    // them and must reach only the policy-free CC core, not the transforms.
    std::expected<const Tensor4D *, std::string> TensorCCBlockCache::spin_block(
        const std::string &space,
        const std::string &tag) const
    {
        for (const auto &entry : spin_blocks)
            if (entry.first.first == space && entry.first.second == tag)
                return &entry.second;
        // Deliberately no fallback to the untagged members: on a UCC run they are
        // empty, and on an RHF run they hold the spin-free integral, which for a
        // mixed tag is a different quantity. Erring is the whole point.
        return std::unexpected(
            "TensorCCBlockCache::spin_block: no stored block for (" + space +
            ", " + tag + ")");
    }

    std::expected<const Tensor2D *, std::string> UCCReference::spin_block(
        const std::string &space,
        const std::string &tag) const
    {
        for (const auto &entry : spin_blocks)
            if (entry.first.first == space && entry.first.second == tag)
                return &entry.second;
        return std::unexpected(
            "UCCReference::spin_block: no stored Fock block for (" +
            space + ", " + tag + ")");
    }

    std::expected<int, std::string> UCCReference::occupied_count(char spin) const
    {
        if (spin == 'a')
            return n_occ_alpha;
        if (spin == 'b')
            return n_occ_beta;
        return std::unexpected(
            std::string("UCCReference::occupied_count: spin must be 'a' or "
                        "'b'; got '") + spin + "'.");
    }

    std::expected<int, std::string> UCCReference::virtual_count(char spin) const
    {
        if (spin == 'a')
            return n_virt_alpha;
        if (spin == 'b')
            return n_virt_beta;
        return std::unexpected(
            std::string("UCCReference::virtual_count: spin must be 'a' or "
                        "'b'; got '") + spin + "'.");
    }
} // namespace HartreeFock::Correlation::CC
