#ifndef DFT_KS_RESPONSE_H
#define DFT_KS_RESPONSE_H

#include <expected>
#include <string>

#include <Eigen/Dense>

#include "base/types.h"
#include "functionals.h"
#include "prepared_system.h"

namespace DFT::Driver
{

    // Static or dynamic KS polarizability by CPKS. Defined in driver.cpp until
    // A3 S5 moves the response code to dft/ks_response.cpp.
    std::expected<Eigen::Matrix3d, std::string> compute_ks_polarizability(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const InitializedFunctionals &functionals);

} // namespace DFT::Driver

#endif // DFT_KS_RESPONSE_H
