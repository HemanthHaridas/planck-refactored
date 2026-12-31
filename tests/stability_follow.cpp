// SCF::follow_both_directions with a stand-in for the SCF: an eigenvector's sign
// is arbitrary, so the kept solution must not depend on it.

#include <cstdio>
#include <string>

#include "scf/stability.h"

using HartreeFock::SCF::follow_both_directions;
using HartreeFock::SCF::StabilityChannel;

namespace
{
    int failures = 0;

    void expect(bool ok, const char *what)
    {
        if (!ok)
        {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    }

    StabilityChannel channel_with_sign(double sign)
    {
        StabilityChannel channel;
        channel.lowest_mode = Eigen::MatrixXd::Constant(2, 1, sign);
        channel.lowest_mode_beta = Eigen::MatrixXd::Constant(1, 1, sign);
        channel.generator = Eigen::MatrixXd::Constant(3, 3, sign);
        return channel;
    }

    // One follow from a fresh RHF calculator: the "SCF" gives `plus` along +mode
    // and `minus` along -mode (> 0 means it fails). Returns the total energy the
    // calculator is left with, or 1 if the follow failed.
    double kept(double sign, double plus, double minus, bool &mirrored)
    {
        HartreeFock::Calculator calculator;
        calculator._scf._scf = HartreeFock::SCFType::RHF;
        calculator._results.total_energy = -1.0;
        const auto outcome = follow_both_directions(
            calculator, channel_with_sign(sign),
            [&](const StabilityChannel &direction) -> std::expected<double, std::string>
            {
                expect(calculator._scf._scf == HartreeFock::SCFType::RHF &&
                           calculator._results.total_energy == -1.0,
                       "each direction starts from the same state");
                const double s = direction.lowest_mode(0, 0);
                expect(direction.lowest_mode_beta(0, 0) == s && direction.generator(2, 1) == s,
                       "every part of the mode is negated together");
                calculator._scf._scf = HartreeFock::SCFType::UHF; // as a promotion does
                const double energy = s > 0 ? plus : minus;
                calculator._results.total_energy = energy;
                if (energy > 0)
                    return std::unexpected("SCF failed");
                return energy;
            });
        if (!outcome)
            return 1.0;
        mirrored = outcome->mirrored;
        expect(outcome->energy == calculator._results.total_energy,
               "the calculator is left in the solution reported");
        expect(calculator._scf._scf == HartreeFock::SCFType::UHF,
               "the kept direction's reference is kept");
        return outcome->energy;
    }
} // namespace

int main()
{
    bool mirrored = false;
    for (const double sign : {1.0, -1.0})
    {
        expect(kept(sign, -2.0, -3.0, mirrored) == -3.0 && mirrored == (sign > 0), "lower along -mode");
        expect(kept(sign, -3.0, -2.0, mirrored) == -3.0 && mirrored == (sign < 0), "lower along +mode");
        expect(kept(sign, 5.0, -2.0, mirrored) == -2.0, "a failed direction is dropped");
        expect(kept(sign, -2.0, 5.0, mirrored) == -2.0, "a failed direction is dropped");
        expect(kept(sign, 5.0, 5.0, mirrored) == 1.0, "both failing is an error");
        expect(kept(sign, -2.0, -2.0 - 1e-10, mirrored) < 0 && !mirrored, "a tie keeps the first");
    }
    if (failures == 0)
        std::printf("planck-stability-follow: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
