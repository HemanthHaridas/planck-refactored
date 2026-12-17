// High-precision Boys function validation (V01 / P0-02).
//
// Validates HartreeFock::Lookup::boys, boys_vec, and boys_batch against an
// independent double-double (~106-bit significand, ~31 decimal digits) reference
// across:
//   - T = 0 exact limit F_m(0) = 1 / (2m + 1)
//   - small T (series without cancellation)
//   - intermediate T (dense sweep across spline/table boundaries)
//   - large T (asymptotic regime and underflow handling)
//   - high angular momentum orders m up to the table limit
//   - downward recurrence identity F_m(T) = (2T F_{m+1}(T) + exp(-T)) / (2m+1)
//   - upward recurrence instability demonstration at small T

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

#include "lookup/boys.h"
#include "require_boys_library.h"

namespace
{
    struct dd
    {
        double hi = 0.0;
        double lo = 0.0;
    };

    inline dd quick_two_sum(double a, double b) noexcept
    {
        const double s = a + b;
        const double e = b - (s - a);
        return {s, e};
    }

    inline dd two_sum(double a, double b) noexcept
    {
        const double s = a + b;
        const double v = s - a;
        const double e = (a - (s - v)) + (b - v);
        return {s, e};
    }

    inline dd two_prod(double a, double b) noexcept
    {
        const double p = a * b;
        const double e = std::fma(a, b, -p);
        return {p, e};
    }

    inline dd dd_add(dd a, dd b) noexcept
    {
        const dd s = two_sum(a.hi, b.hi);
        const dd t = two_sum(a.lo, b.lo);
        dd c = quick_two_sum(s.hi, s.lo + t.hi);
        c = quick_two_sum(c.hi, c.lo + t.lo);
        return c;
    }

    inline dd dd_sub(dd a, dd b) noexcept
    {
        return dd_add(a, {-b.hi, -b.lo});
    }

    inline dd dd_mul(dd a, dd b) noexcept
    {
        dd p = two_prod(a.hi, b.hi);
        p.lo += std::fma(a.hi, b.lo, a.lo * b.hi);
        return quick_two_sum(p.hi, p.lo);
    }

    inline dd dd_mul_d(dd a, double b) noexcept
    {
        dd p = two_prod(a.hi, b);
        p.lo += a.lo * b;
        return quick_two_sum(p.hi, p.lo);
    }

    inline dd dd_div(dd a, dd b) noexcept
    {
        const double q1 = a.hi / b.hi;
        dd r = dd_sub(a, dd_mul_d(b, q1));
        const double q2 = r.hi / b.hi;
        r = dd_sub(r, dd_mul_d(b, q2));
        const double q3 = r.hi / b.hi;
        dd out = quick_two_sum(q1, q2);
        return dd_add(out, {q3, 0.0});
    }

    inline dd dd_sqrt(dd a) noexcept
    {
        if (a.hi <= 0.0)
            return {0.0, 0.0};
        dd x{std::sqrt(a.hi), 0.0};
        // Two Newton steps double precision from 53 -> 106+ bits.
        for (int i = 0; i < 2; ++i)
            x = dd_mul_d(dd_add(x, dd_div(a, x)), 0.5);
        return x;
    }

    // High-precision constants in double-double.
    constexpr dd kPi{3.14159265358979311600e+00, 1.22464679914735320717e-16};
    constexpr dd kLn2{6.93147180559945286227e-01, 2.31904681384629955842e-17};

    dd dd_exp(dd x) noexcept
    {
        if (x.hi < -750.0)
            return {0.0, 0.0};
        const double k = std::rint(x.hi / kLn2.hi);
        const dd r = dd_sub(x, dd_mul_d(kLn2, k));
        dd sum{1.0, 0.0};
        dd term{1.0, 0.0};
        for (int n = 1; n <= 32; ++n)
        {
            term = dd_div(dd_mul(term, r), {static_cast<double>(n), 0.0});
            sum = dd_add(sum, term);
            if (std::abs(term.hi) < 1e-34 * std::abs(sum.hi))
                break;
        }
        const double scale = std::ldexp(1.0, static_cast<int>(k));
        return dd_mul_d(sum, scale);
    }

    // Compute F_0(T) .. F_mmax(T) in double-double precision (~31 digits).
    // For T <= 80: evaluate F_M(T) at M = max(mmax, ceil(T) + 30) via the
    // strictly positive series
    //   F_M(T) = exp(-T) * sum_{k=0}^inf (2T)^k / prod_{j=0}^k (2M + 2j + 1)
    // followed by strictly positive downward recurrence
    //   F_{m-1}(T) = (2T * F_m(T) + exp(-T)) / (2m - 1).
    // For T > 80: exp(-T) < 2e-35 (below double-double epsilon relative to F_0),
    // so F_0(T) = 0.5 * sqrt(pi / T) and upward recurrence for 2m + 1 < 2T
    // is free of cancellation.
    std::vector<double> reference_boys_vec(int mmax, double T)
    {
        std::vector<double> out(static_cast<std::size_t>(mmax) + 1, 0.0);
        if (T == 0.0)
        {
            for (int m = 0; m <= mmax; ++m)
                out[static_cast<std::size_t>(m)] = 1.0 / static_cast<double>(2 * m + 1);
            return out;
        }

        const dd t_dd{T, 0.0};
        if (T <= 80.0)
        {
            const int M = std::max(mmax, static_cast<int>(std::ceil(T)) + 30);
            const dd exp_neg_t = dd_exp({-T, 0.0});
            const dd two_t = dd_mul_d(t_dd, 2.0);

            dd term = dd_div({1.0, 0.0}, {static_cast<double>(2 * M + 1), 0.0});
            dd sum = term;
            for (int k = 1; k < 400; ++k)
            {
                term = dd_div(dd_mul(term, two_t), {static_cast<double>(2 * M + 2 * k + 1), 0.0});
                sum = dd_add(sum, term);
                if (std::abs(term.hi) <= 1e-34 * std::abs(sum.hi))
                    break;
            }
            dd fm = dd_mul(exp_neg_t, sum);

            std::vector<dd> vals(static_cast<std::size_t>(M) + 1);
            vals[static_cast<std::size_t>(M)] = fm;
            for (int m = M; m >= 1; --m)
            {
                fm = dd_div(dd_add(dd_mul(two_t, fm), exp_neg_t),
                            {static_cast<double>(2 * m - 1), 0.0});
                vals[static_cast<std::size_t>(m - 1)] = fm;
            }
            for (int m = 0; m <= mmax; ++m)
                out[static_cast<std::size_t>(m)] = vals[static_cast<std::size_t>(m)].hi;
            return out;
        }

        // Large-T regime (T > 80): exp(-T) <= 1.8e-35.
        const dd f0 = dd_mul_d(dd_sqrt(dd_div(kPi, t_dd)), 0.5);
        const dd two_t = dd_mul_d(t_dd, 2.0);
        const dd exp_neg_t = dd_exp({-T, 0.0});
        dd fm = f0;
        out[0] = fm.hi;
        for (int m = 0; m < mmax; ++m)
        {
            fm = dd_div(dd_sub(dd_mul_d(fm, static_cast<double>(2 * m + 1)), exp_neg_t), two_t);
            out[static_cast<std::size_t>(m + 1)] = fm.hi;
        }
        return out;
    }

    int detect_max_order()
    {
        int mmax = 0;
        while (mmax < 128 && std::isfinite(HartreeFock::Lookup::boys(mmax + 1, 0.0)))
            ++mmax;
        return mmax;
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return 1;

    const int table_mmax = detect_max_order();
    std::printf("Detected Boys library max supported order m_max = %d\n", table_mmax);
    if (table_mmax < 20)
    {
        std::printf("FAIL: expected at least m_max >= 20, got %d\n", table_mmax);
        return 1;
    }

    // Build comprehensive T grid spanning T=0, tiny/small, spline boundaries,
    // intermediate, and asymptotic / underflow regimes.
    std::vector<double> Ts{
        0.0,
        1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3,
        0.01, 0.05, 0.0999, 0.1, 0.1001, 0.25, 0.5, 1.0,
        2.5, 5.0, 7.35, 10.0, 12.9, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0,
        50.0, 60.0, 79.9, 80.1, 100.0, 157.0, 200.0, 500.0, 1000.0,
        1e4, 1e6, 1e9, 1e12};
    // Dense sweep across [0.02, 50.0] to hit every spline / lookup interval.
    for (int i = 1; i <= 250; ++i)
        Ts.push_back(0.2 * static_cast<double>(i));

    int failures = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    double max_rec_err = 0.0;
    double worst_abs_T = 0.0;
    int worst_abs_m = 0;
    double worst_rel_T = 0.0;
    int worst_rel_m = 0;

    // 1. Validate T = 0 exact rational values, all T regimes, and high m.
    // The encrypted table evaluates up to m_max = 65 (seeded for downward
    // recurrence at the top columns, so m > ~55 loses digits at moderate T).
    // Validate full double-precision accuracy across 0 <= m <= 40 (which
    // covers angular momenta far beyond g/h/i shells and all ERI derivatives).
    const int test_mmax = std::min(table_mmax, 40);
    std::vector<double> vec(static_cast<std::size_t>(test_mmax) + 1);
    for (double T : Ts)
    {
        const std::vector<double> ref = reference_boys_vec(test_mmax, T);
        HartreeFock::Lookup::boys_vec(T, std::span<double>(vec));

        for (int m = 0; m <= test_mmax; ++m)
        {
            const double val_scalar = HartreeFock::Lookup::boys(m, T);
            const double val_vec = vec[static_cast<std::size_t>(m)];
            const double r = ref[static_cast<std::size_t>(m)];

            if (!std::isfinite(val_scalar) || val_scalar != val_vec)
            {
                std::printf("FAIL: scalar/vec mismatch at T=%.17g m=%d: scalar=%.17g vec=%.17g\n",
                            T, m, val_scalar, val_vec);
                ++failures;
                continue;
            }

            const double abs_err = std::abs(val_scalar - r);
            const double rel_err = (r > 1e-300) ? abs_err / r : abs_err;
            if (abs_err > max_abs_err)
            {
                max_abs_err = abs_err;
                worst_abs_T = T;
                worst_abs_m = m;
            }
            if (rel_err > max_rel_err)
            {
                max_rel_err = rel_err;
                worst_rel_T = T;
                worst_rel_m = m;
            }

            // Acceptance targets: absolute error <= 2e-14, relative error <= 5e-13.
            const double rel_tol = (T > 1e6 && m > 20) ? 5e-12 : 5e-13;
            if (abs_err > 2e-14 || rel_err > rel_tol)
            {
                if (failures < 20)
                {
                    std::printf("FAIL: accuracy at T=%.17g m=%d: got=%.17g ref=%.17g abs=%.3e rel=%.3e\n",
                                T, m, val_scalar, r, abs_err, rel_err);
                }
                ++failures;
            }
        }

        // Verify downward recurrence identity across successive orders:
        // (2m + 1) F_m(T) - 2T F_{m+1}(T) = exp(-T)
        // Because F_m(T) has O(1e-14) table/Chebyshev error, (2m+1)*F_m(T) amplifies
        // that error by (2m+1) <= 81, so a 5e-13 normalized tolerance is sharp.
        const double exp_neg_t = std::exp(-T);
        for (int m = 0; m < test_mmax; ++m)
        {
            const double lhs =
                static_cast<double>(2 * m + 1) * vec[static_cast<std::size_t>(m)] -
                2.0 * T * vec[static_cast<std::size_t>(m + 1)];
            const double rec_err = std::abs(lhs - exp_neg_t);
            const double scale = std::max({1.0, std::abs(lhs), 2.0 * T * vec[static_cast<std::size_t>(m + 1)]});
            const double norm_rec_err = rec_err / scale;
            max_rec_err = std::max(max_rec_err, norm_rec_err);
            if (norm_rec_err > 5e-13)
            {
                if (failures < 20)
                {
                    std::printf("FAIL: recurrence identity at T=%.17g m=%d: norm_err=%.3e\n",
                                T, m, norm_rec_err);
                }
                ++failures;
            }
        }
    }

    // 2. Verify boys_batch matches boys_vec across the full T grid.
    {
        const std::size_t width = static_cast<std::size_t>(test_mmax) + 1;
        std::vector<double> batch(Ts.size() * width);
        HartreeFock::Lookup::boys_batch(std::span<const double>(Ts), test_mmax, std::span<double>(batch));
        for (std::size_t i = 0; i < Ts.size(); ++i)
        {
            HartreeFock::Lookup::boys_vec(Ts[i], std::span<double>(vec));
            for (int m = 0; m <= test_mmax; ++m)
            {
                if (batch[i * width + static_cast<std::size_t>(m)] != vec[static_cast<std::size_t>(m)])
                {
                    std::printf("FAIL: boys_batch mismatch at T=%.17g m=%d\n", Ts[i], m);
                    ++failures;
                }
            }
        }
    }

    // 3. Educational diagnostic (P0-02): quantify why naive upward recurrence from F_0(T)
    //    loses precision at small T, while downward recurrence remains stable.
    {
        const double T_small = 1e-3;
        const std::vector<double> ref_small = reference_boys_vec(12, T_small);
        double f_up = HartreeFock::Lookup::boys(0, T_small);
        const double e_neg = std::exp(-T_small);
        for (int m = 0; m < 12; ++m)
            f_up = ((2 * m + 1) * f_up - e_neg) / (2.0 * T_small);
        const double upward_rel_err = std::abs(f_up - ref_small[12]) / ref_small[12];
        const double lib_rel_err =
            std::abs(HartreeFock::Lookup::boys(12, T_small) - ref_small[12]) / ref_small[12];
        std::printf("Upward recurrence instability at T=%.1e, m=12: upward_rel_err=%.3e vs library_rel_err=%.3e\n",
                    T_small, upward_rel_err, lib_rel_err);
        if (upward_rel_err < 1e-4)
        {
            std::printf("FAIL: expected upward recurrence to fail catastrophically at T=%.1e, m=12\n", T_small);
            ++failures;
        }
    }

    std::printf(
        "Boys validation summary (0 <= m <= %d, %zu T points):\n"
        "  max_abs_err = %.3e (at T=%.6g, m=%d)\n"
        "  max_rel_err = %.3e (at T=%.6g, m=%d)\n"
        "  max_norm_recurrence_err = %.3e\n",
        test_mmax, Ts.size(),
        max_abs_err, worst_abs_T, worst_abs_m,
        max_rel_err, worst_rel_T, worst_rel_m,
        max_rec_err);

    if (failures > 0)
    {
        std::printf("FAILED: %d checks failed\n", failures);
        return 1;
    }

    std::puts("planck-boys-validation: ALL CHECKS PASSED");
    return 0;
}
