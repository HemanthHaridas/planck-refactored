#include "response_packing.h"
#include "base/rotation_block.h"

namespace DFT::Driver
{
    Eigen::VectorXd pack_hessian_vector_product_cphf_order(
        const Eigen::Ref<const Eigen::MatrixXd> &delta_v_xc_ao,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt)
    {
        const Eigen::MatrixXd hx_mo = c_occ.transpose() * delta_v_xc_ao * c_virt; // (n_occ x n_virt)
        return HartreeFock::RotationBlock{c_occ.cols(), c_virt.cols()}.pack(hx_mo.transpose());
    }
} // namespace DFT::Driver
