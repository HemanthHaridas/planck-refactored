#include "post_hf/cc/diis.h"

#include "base/diis_coefficients.h"

#include <algorithm>
#include <vector>

namespace HartreeFock::Correlation::CC
{
    AmplitudeDIIS::AmplitudeDIIS(int max_vecs)
        : max_vecs_(max_vecs > 0 ? static_cast<std::size_t>(max_vecs) : 1u)
    {
    }

    void AmplitudeDIIS::push(const Eigen::VectorXd &amplitudes,
                             const Eigen::VectorXd &error_vector)
    {
        amplitude_history_.push_back(amplitudes);
        error_history_.push_back(error_vector);

        if (amplitude_history_.size() > max_vecs_)
        {
            amplitude_history_.pop_front();
            error_history_.pop_front();
        }
    }

    bool AmplitudeDIIS::ready() const noexcept
    {
        return amplitude_history_.size() >= 2;
    }

    std::size_t AmplitudeDIIS::size() const noexcept
    {
        return amplitude_history_.size();
    }

    std::expected<Eigen::VectorXd, std::string> AmplitudeDIIS::extrapolate() const
    {
        if (!ready())
            return std::unexpected("AmplitudeDIIS::extrapolate: need at least two stored vectors.");

        // The SCF's coefficient solve: it scales the Gram block before bordering
        // it. Unscaled, rank-revealing QR saw G ~ 1e-20 beside the unit border
        // near convergence and returned arbitrary weights summing to 1, so the
        // generated CC residual stalled at 1e-10..1e-9 (BH/STO-3G rank 3).
        const Eigen::Index m = static_cast<Eigen::Index>(amplitude_history_.size());
        std::vector<const Eigen::VectorXd *> errors;
        errors.reserve(error_history_.size());
        for (const auto &e : error_history_)
            errors.push_back(&e);
        if (!std::ranges::all_of(error_history_, [](const auto &e) { return e.allFinite(); }))
            return std::unexpected("AmplitudeDIIS::extrapolate: non-finite residual in the DIIS history.");
        const Eigen::VectorXd coeffs = solve_diis_coefficients(errors);

        Eigen::VectorXd out = Eigen::VectorXd::Zero(amplitude_history_.front().size());
        for (Eigen::Index i = 0; i < m; ++i)
            out += coeffs(i) * amplitude_history_[static_cast<std::size_t>(i)];

        return out;
    }

    void AmplitudeDIIS::clear() noexcept
    {
        amplitude_history_.clear();
        error_history_.clear();
    }
} // namespace HartreeFock::Correlation::CC
