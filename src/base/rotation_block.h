#ifndef HF_BASE_ROTATION_BLOCK_H
#define HF_BASE_ROTATION_BLOCK_H

#include <limits>

#include <Eigen/Dense>

namespace HartreeFock
{
    // One spin block of a packed orbital rotation (B1,
    // docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md). Element (a, i) of the
    // virtual-by-occupied matrix sits at offset + a*n_occ + i; an unrestricted
    // vector stacks [alpha | beta], beta.offset = alpha.size(). CPHF, SOSCF,
    // stability, polarizability and the Z-vectors all use this order.
    //
    // TDDFT does not: DFT::Driver::ResponseExcitationSpace::flat_index is
    // occupied-major, i*n_virt + a. The two have the same length, so a mix-up
    // is silent; convert through a virtual-by-occupied matrix.
    //
    // A shape that does not match the block gives NaN, as a failed
    // OrbitalHessian build does: Release builds drop Eigen's size asserts.
    struct RotationBlock
    {
        Eigen::Index n_occ = 0;
        Eigen::Index n_virt = 0;
        Eigen::Index offset = 0;

        [[nodiscard]] Eigen::Index size() const noexcept { return n_occ * n_virt; }
        [[nodiscard]] Eigen::Index end() const noexcept { return offset + size(); }
        [[nodiscard]] Eigen::Index index(Eigen::Index a, Eigen::Index i) const noexcept
        {
            return offset + a * n_occ + i;
        }

        // This block of the packed vector, from a virtual-by-occupied matrix.
        [[nodiscard]] Eigen::VectorXd pack(const Eigen::Ref<const Eigen::MatrixXd> &vo) const
        {
            if (vo.rows() != n_virt || vo.cols() != n_occ)
                return Eigen::VectorXd::Constant(size(), std::numeric_limits<double>::quiet_NaN());
            Eigen::VectorXd x(size());
            for (Eigen::Index a = 0; a < n_virt; ++a)
                for (Eigen::Index i = 0; i < n_occ; ++i)
                    x(a * n_occ + i) = vo(a, i);
            return x;
        }

        // The virtual-by-occupied matrix of this block, from the whole vector.
        [[nodiscard]] Eigen::MatrixXd unpack(const Eigen::Ref<const Eigen::VectorXd> &x) const
        {
            if (x.size() < end())
                return Eigen::MatrixXd::Constant(n_virt, n_occ, std::numeric_limits<double>::quiet_NaN());
            Eigen::MatrixXd vo(n_virt, n_occ);
            for (Eigen::Index a = 0; a < n_virt; ++a)
                for (Eigen::Index i = 0; i < n_occ; ++i)
                    vo(a, i) = x(index(a, i));
            return vo;
        }

        // The orbital-energy gaps e_a - e_i of this block.
        [[nodiscard]] Eigen::VectorXd gaps(const Eigen::Ref<const Eigen::VectorXd> &eps) const
        {
            if (eps.size() != n_occ + n_virt)
                return Eigen::VectorXd::Constant(size(), std::numeric_limits<double>::quiet_NaN());
            Eigen::VectorXd d(size());
            for (Eigen::Index a = 0; a < n_virt; ++a)
                for (Eigen::Index i = 0; i < n_occ; ++i)
                    d(a * n_occ + i) = eps(n_occ + a) - eps(i);
            return d;
        }

        // The antisymmetric generator kappa over all MOs: kappa(a, i) = x_ai.
        [[nodiscard]] Eigen::MatrixXd generator(const Eigen::Ref<const Eigen::VectorXd> &x) const
        {
            const Eigen::MatrixXd vo = unpack(x);
            Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(n_occ + n_virt, n_occ + n_virt);
            kappa.bottomLeftCorner(n_virt, n_occ) = vo;
            kappa.topRightCorner(n_occ, n_virt) = -vo.transpose();
            return kappa;
        }
    };
} // namespace HartreeFock

#endif // HF_BASE_ROTATION_BLOCK_H
