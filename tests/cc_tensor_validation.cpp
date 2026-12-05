// Negative-path coverage of the checked tensor API, including inline views.
// This fixture and its production sources must be compiled with NDEBUG.
#ifndef NDEBUG
#error "Tensor validation must exercise Release behavior"
#endif

#include "post_hf/cc/amplitudes.h"

#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace HartreeFock::Correlation::CC;

namespace
{
    int failures = 0;

    void check(bool condition, const char *label)
    {
        if (!condition)
        {
            std::fprintf(stderr, "FAIL: %s\n", label);
            ++failures;
        }
    }

    template <typename T>
    void error(const std::expected<T, std::string> &result, std::string_view diagnostic)
    {
        check(!result, "invalid operation must return an error");
        if (!result)
            check(result.error().find(diagnostic) != std::string::npos,
                  "error must explain the invalid operation");
    }

    template <typename Exception, typename Operation>
    void throws(Operation operation)
    {
        try
        {
            operation();
            check(false, "legacy checked API must throw on invalid input");
        }
        catch (const Exception &e)
        {
            check(e.what()[0] != '\0', "exception must carry a diagnostic");
        }
        catch (...)
        {
            check(false, "wrong exception category");
        }
    }

    template <typename Tensor>
    void reject_mutated_storage(Tensor tensor)
    {
        check(bool(checked_tensor_view(tensor)), "valid mutable binding");
        check(bool(checked_tensor_view(std::as_const(tensor))), "valid const binding");
        tensor.data.pop_back();
        error(tensor.validate_storage(), "storage size");
        error(checked_tensor_view(tensor), "storage size");
        error(checked_tensor_view(std::as_const(tensor)), "storage size");
    }

    void constructors_and_factories()
    {
        error(Tensor2D::create(-1, 2), "negative");
        error(Tensor4D::create(1, 2, -1, 3), "negative");
        error(Tensor6D::create(1, 1, 1, 1, -1, 1), "negative");
        error(TensorND::create({2, -1}), "negative");
        error(Tensor4D::create(INT_MAX, INT_MAX, INT_MAX, INT_MAX), "overflow");
        error(Tensor6D::create(INT_MAX, INT_MAX, INT_MAX, 1, 1, 1), "overflow");
        error(TensorND::create({INT_MAX, INT_MAX, INT_MAX}), "overflow");
        // This product fits size_t on 64-bit hosts but exceeds vector capacity.
        check(!Tensor2D::create(INT_MAX, INT_MAX), "unrepresentable allocation is an error");

        error(Tensor2D::create(2, 3, std::vector<double>(5)), "size");
        error(Tensor4D::create(1, 2, 1, 3, std::vector<double>(7)), "size");
        error(Tensor6D::create(1, 1, 1, 1, 2, 3, std::vector<double>(5)), "size");
        error(TensorND::create({2, 3}, std::vector<double>(7)), "size");

        throws<std::invalid_argument>([] { Tensor2D t(-1, 2); });
        throws<std::invalid_argument>([] { Tensor4D t(1, 1, 1, 2, std::vector<double>(1)); });
        throws<std::invalid_argument>([] { Tensor6D t(1, 1, 1, 1, 1, -1); });
        throws<std::invalid_argument>([] { TensorND t({2, 3}, std::vector<double>(1)); });
        throws<std::length_error>([] { TensorND t({INT_MAX, INT_MAX, INT_MAX}); });

        auto empty = Tensor2D::create(0, 3);
        check(empty && empty->size() == 0, "zero extent is a valid empty tensor");
        if (empty)
            error(empty->at(0, 0), "out of bounds");
        TensorND absent;
        check(bool(absent.validate_storage()), "default ND is an empty sentinel");
        error(absent.at({}), "storage");
        absent.data.reserve(1);
        auto absent_view = checked_tensor_view(absent);
        auto absent_const_view = checked_tensor_view(std::as_const(absent));
        check(absent_view && absent_view->size() == 0, "reserved empty ND stays empty in a view");
        if (absent_view)
            error(absent_view->at({}), "storage");
        if (absent_const_view)
            error(absent_const_view->at({}), "storage");
        auto scalar = TensorND::create({}, 4.5);
        check(scalar && scalar->at({}) == std::expected<double, std::string>(4.5),
              "explicit zero-rank tensor is a scalar");
    }

    void owning_access()
    {
        Tensor2D t2(2, 3, 0.0);
        check(bool(t2.set(1, 2, 7.0)) && t2.at(1, 2) == 7.0, "2D checked round trip");
        error(t2.at(-1, 0), "out of bounds");
        error(t2.set(0, 3, 99.0), "out of bounds");
        check(t2.at(1, 2) == 7.0, "failed write must not change valid elements");
        Tensor4D t4(1, 2, 3, 4);
        check(bool(t4.set(0, 1, 2, 3, 8.0)) && t4.at(0, 1, 2, 3) == 8.0, "4D round trip");
        error(t4.at(0, 1, 2, 4), "out of bounds");
        Tensor6D t6(1, 2, 1, 3, 1, 4);
        check(bool(t6.set(0, 1, 0, 2, 0, 3, 9.0)) && t6.at(0, 1, 0, 2, 0, 3) == 9.0,
              "6D round trip");
        error(t6.set(0, 1, 0, 2, 1, 3, 99.0), "out of bounds");
        TensorND nd({2, 3}, 0.0);
        check(bool(nd.set({1, 2}, 10.0)) && nd.at({1, 2}) == 10.0, "ND round trip");
        error(nd.at({1}), "index count");
        error(nd.set({0, 0, 0}, 99.0), "index count");
        error(nd.at({2, 0}), "out of bounds");
        const std::vector<int> invalid{2, 0};
        throws<std::out_of_range>([&] { nd(invalid) = 99.0; });
        throws<std::out_of_range>([&] { (void)std::as_const(nd)(invalid); });
        check(nd.at({1, 2}) == 10.0, "throwing access must not alter storage");

        reject_mutated_storage(t2);
        reject_mutated_storage(t4);
        reject_mutated_storage(t6);
        reject_mutated_storage(nd);
        t2.data.clear();
        error(t2.at(0, 0), "storage size");
        error(t2.set(0, 0, 1), "storage size");
        nd.data.clear();
        throws<std::invalid_argument>([&] { (void)nd(std::vector<int>{0, 0}); });
    }

    void views_and_binding()
    {
        TensorND tensor({2, 3}, 0.0);
        auto view = checked_tensor_view(tensor);
        auto cv = checked_tensor_view(std::as_const(tensor));
        check(bool(view) && bool(cv), "view binding");
        if (!view || !cv)
            return;
        check(bool(view->set({1, 2}, 6.0)) && cv->at({1, 2}) == 6.0, "views alias owner");
        error(view->at({1}), "index count");
        error(cv->at({0, 3}), "out of bounds");
        error(view->set({-1, 0}, 99), "out of bounds");
        throws<std::out_of_range>([&] { (void)(*view)(std::vector<int>{2, 0}); });
        throws<std::out_of_range>([&] { (void)std::as_const(*view)(std::vector<int>{2, 0}); });
        throws<std::invalid_argument>([&] { (void)(*cv)(std::vector<int>{0}); });

        auto fixed = checked_fixed_rank_view<2>(*cv);
        check(fixed && fixed->at(1, 2) == 6.0, "checked fixed-rank view");
        if (fixed)
        {
            error(fixed->at(0, 3), "out of bounds");
            error(fixed->at(0, std::numeric_limits<std::size_t>::max()), "out of bounds");
        }
        error(checked_fixed_rank_view<3>(*cv), "rank");
        DenseTensorView null_view{{2, 3}, nullptr};
        ConstDenseTensorView null_const{{2, 3}, nullptr};
        error(null_view.at({0, 0}), "null");
        error(null_view.set({0, 0}, 99), "null");
        error(null_const.at({0, 0}), "null");
        error(checked_fixed_rank_view<2>(null_const), "null");
        throws<std::invalid_argument>([&] { (void)null_view.size(); });
        throws<std::invalid_argument>([&] { (void)null_const.size(); });
        ConstDenseTensorView negative{{-1}, tensor.data.data()};
        error(negative.at({0}), "negative");
        ConstDenseTensorView overflow{{INT_MAX, INT_MAX, INT_MAX}, tensor.data.data()};
        error(overflow.validate_storage(), "overflow");
        ConstFixedRankView<2> bad_fixed{};
        bad_fixed.dims[0] = 2;
        bad_fixed.dims[1] = 3;
        error(bad_fixed.at(0, 0), "null");
    }

    void amplitude_boundary()
    {
        RCCSDTAmplitudes pack;
        pack.t1 = Tensor2D(2, 3);
        check(bool(pack.tensor(1)), "valid amplitude boundary");
        pack.t1.data.pop_back();
        error(pack.tensor(1), "storage size");
        error(std::as_const(pack).tensor(1), "storage size");
        ArbitraryOrderRCCAmplitudes arbitrary;
        arbitrary.by_rank.emplace_back(std::vector<int>{2, 3});
        arbitrary.by_rank[0].data.pop_back();
        error(arbitrary.tensor(1), "storage size");
        error(std::as_const(arbitrary).tensor(1), "storage size");
        arbitrary.sectors.push_back({{1, "aa"}, TensorND({2, 3})});
        arbitrary.sectors[0].second.data.pop_back();
        error(arbitrary.sector_tensor(1, "aa"), "storage size");
        error(std::as_const(arbitrary).sector_tensor(1, "aa"), "storage size");
    }
}

int main()
{
    constructors_and_factories();
    owning_access();
    views_and_binding();
    amplitude_boundary();
    std::printf("Release tensor validation: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
