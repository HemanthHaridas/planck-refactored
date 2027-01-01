#ifndef HF_POSTHF_CC_BLOCK_LAYOUT_H
#define HF_POSTHF_CC_BLOCK_LAYOUT_H

#include <algorithm>
#include <cstddef>

#include "post_hf/cc/common.h"

namespace HartreeFock::Correlation::CC
{
    // out(p, q, r, s) = in(p, r, q, s): a chemists' (pr|qs) block as the physicists'
    // <pq|rs> the generated kernels read, for RCC and UCC. Takes the block over:
    // with equal middle dimensions (oooo, vvvv) it is reordered in place, so vvvv
    // never exists twice (docs/OPTIMIZATION_BRANCH_PORT_SCOPE.md step 6); otherwise
    // it is copied and the source freed. Pass it with std::move.
    inline Tensor4D swap_middle_axes(Tensor4D in)
    {
        const auto n1 = static_cast<std::size_t>(in.dim1), n2 = static_cast<std::size_t>(in.dim2),
                   n3 = static_cast<std::size_t>(in.dim3), n4 = static_cast<std::size_t>(in.dim4);
        double *a = in.data.data();
        if (n2 == n3)
        {
            for (std::size_t p = 0; p < n1; ++p, a += n2 * n3 * n4)
                for (std::size_t q = 0; q < n2; ++q)
                    for (std::size_t r = q + 1; r < n3; ++r)
                        std::swap_ranges(a + (q * n3 + r) * n4, a + (q * n3 + r + 1) * n4, a + (r * n3 + q) * n4);
            return in;
        }
        Tensor4D out(in.dim1, in.dim3, in.dim2, in.dim4, 0.0);
        double *b = out.data.data();
        for (std::size_t p = 0; p < n1; ++p, a += n2 * n3 * n4, b += n2 * n3 * n4)
            for (std::size_t r = 0; r < n2; ++r)
                for (std::size_t q = 0; q < n3; ++q)
                    std::copy_n(a + (r * n3 + q) * n4, n4, b + (q * n2 + r) * n4);
        return out;
    }
} // namespace HartreeFock::Correlation::CC

#endif // HF_POSTHF_CC_BLOCK_LAYOUT_H
