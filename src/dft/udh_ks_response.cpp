#include "udh_ks_response.h"

#include <cmath>
#include <exception>
#include <utility>

#include "integrals/base.h"

namespace DFT::Gradient
{
    namespace
    {
        bool valid_matrix(const Eigen::MatrixXd &q, Eigen::Index n)
        {
            return n > 0 && q.rows() == n && q.cols() == n && q.allFinite() &&
                (q - q.transpose()).cwiseAbs().maxCoeff() <=
                    1e-12 * (1.0 + q.cwiseAbs().maxCoeff());
        }

        bool valid_pair(const UDHSpinMatrices &q, Eigen::Index n)
        { return valid_matrix(q.alpha, n) && valid_matrix(q.beta, n); }

        bool valid_config(const UDHKSResponseOperator &op)
        {
            return op.nbasis > 0 && std::isfinite(op.exact_exchange) && op.exact_exchange >= 0.0 &&
                op.coulomb && op.xc && (op.exact_exchange == 0.0 || op.exchange);
        }

        std::expected<Eigen::MatrixXd, std::string> matrix_action(
            const UDHMatrixResponseFn &fn, const Eigen::MatrixXd &q,
            Eigen::Index n, const char *label)
        {
            try
            {
                auto value = fn(q);
                if (!value) return std::unexpected(std::string(label) + ": " + value.error());
                if (!valid_matrix(*value, n))
                    return std::unexpected(std::string(label) + ": invalid response matrix.");
                return value;
            }
            catch (const std::exception &error)
            { return std::unexpected(std::string(label) + ": " + error.what()); }
            catch (...)
            { return std::unexpected(std::string(label) + ": unknown callback exception."); }
        }

        std::expected<UDHSpinMatrices, std::string> xc_action(
            const UDHXCResponseFn &fn, const UDHSpinMatrices &q, Eigen::Index n, const char *label)
        {
            try
            {
                auto value = fn(q);
                if (!value) return std::unexpected(std::string(label) + ": " + value.error());
                if (!valid_pair(*value, n))
                    return std::unexpected(std::string(label) + ": invalid spin response matrices.");
                return value;
            }
            catch (const std::exception &error)
            { return std::unexpected(std::string(label) + ": " + error.what()); }
            catch (...)
            { return std::unexpected(std::string(label) + ": unknown callback exception."); }
        }
    }

    std::expected<UDHKSResponseOperator, std::string>
    make_udh_ks_response_operator(Eigen::Index nbasis, double exact_exchange,
        UDHMatrixResponseFn coulomb, UDHMatrixResponseFn exchange, UDHXCResponseFn xc)
    {
        UDHKSResponseOperator op{nbasis, exact_exchange, std::move(coulomb),
                                std::move(exchange), std::move(xc)};
        if (!valid_config(op))
            return std::unexpected("UDH U2: invalid physical response configuration.");
        return op;
    }

    // J and the scaled exchange of both spins: what apply and apply_channels share.
    static std::expected<UDHKSResponseChannels, std::string>
    jk_channels(const UDHKSResponseOperator &op, const UDHSpinMatrices &trial)
    {
        const auto n = op.nbasis;
        if (!valid_config(op) || !valid_pair(trial, n))
            return std::unexpected("UDH U2: invalid configuration or symmetric AO trial densities.");
        const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(n, n);
        const Eigen::MatrixXd sum = trial.alpha + trial.beta;
        if (!sum.allFinite()) return std::unexpected("UDH U2: nonfinite total trial density.");
        UDHKSResponseChannels out;
        if (op.exact_exchange != 0.0 && op.batched_jk)
        {
            auto jk = op.batched_jk(sum, trial.alpha, trial.beta);
            if (!jk) return std::unexpected("UDH U2 batched J/K: " + jk.error());
            for (const auto &m : *jk)
                if (m.rows() != n || m.cols() != n || !m.allFinite())
                    return std::unexpected("UDH U2: invalid batched J/K response.");
            out.coulomb = std::move((*jk)[0]);
            out.exchange = {-op.exact_exchange * (*jk)[1], -op.exact_exchange * (*jk)[2]};
        }
        else
        {
            auto j = matrix_action(op.coulomb, sum, n, "UDH U2 J");
            if (!j) return std::unexpected(j.error());
            out.coulomb = std::move(*j);
            out.exchange = {zero, zero};
            if (op.exact_exchange != 0.0)
            {
                auto ka = matrix_action(op.exchange, trial.alpha, n, "UDH U2 K-alpha");
                if (!ka) return std::unexpected(ka.error());
                auto kb = matrix_action(op.exchange, trial.beta, n, "UDH U2 K-beta");
                if (!kb) return std::unexpected(kb.error());
                out.exchange = {-op.exact_exchange * *ka, -op.exact_exchange * *kb};
            }
        }
        if (!valid_pair(out.exchange, n))
            return std::unexpected("UDH U2: invalid assembled physical response.");
        return out;
    }

    std::expected<UDHKSResponseChannels, std::string>
    UDHKSResponseOperator::apply_channels(const UDHSpinMatrices &trial) const
    {
        auto jk = jk_channels(*this, trial);
        if (!jk) return std::unexpected(jk.error());
        UDHKSResponseChannels out = std::move(*jk);
        const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(nbasis, nbasis);
        // Two independent spin-only actions expose aa/ba and ab/bb without
        // imposing equality of the cross matrices. Adjointness is joint-spin.
        auto xa = xc_action(xc, {trial.alpha, zero}, nbasis, "UDH U2 XC-from-alpha");
        if (!xa) return std::unexpected(xa.error());
        auto xb = xc_action(xc, {zero, trial.beta}, nbasis, "UDH U2 XC-from-beta");
        if (!xb) return std::unexpected(xb.error());
        out.xc_from_alpha = std::move(*xa);
        out.xc_from_beta = std::move(*xb);
        out.total = {
            out.coulomb + out.exchange.alpha + out.xc_from_alpha.alpha + out.xc_from_beta.alpha,
            out.coulomb + out.exchange.beta + out.xc_from_alpha.beta + out.xc_from_beta.beta};
        if (!valid_pair(out.total, nbasis))
            return std::unexpected("UDH U2: invalid assembled physical response.");
        return out;
    }

    // The solver's route: the XC action is linear in the trial density, so one
    // pass over the grid takes both spins where apply_channels needs two.
    std::expected<UDHSpinMatrices, std::string>
    UDHKSResponseOperator::apply(const UDHSpinMatrices &trial) const
    {
        auto jk = jk_channels(*this, trial);
        if (!jk) return std::unexpected(jk.error());
        auto fxc = xc_action(xc, trial, nbasis, "UDH U2 XC");
        if (!fxc) return std::unexpected(fxc.error());
        UDHSpinMatrices total{jk->coulomb + jk->exchange.alpha + fxc->alpha,
                              jk->coulomb + jk->exchange.beta + fxc->beta};
        if (!valid_pair(total, nbasis))
            return std::unexpected("UDH U2: invalid assembled physical response.");
        return total;
    }

    std::expected<UDHKSResponseOperator, std::string>
    make_udh_direct_ks_response_operator(const UDHKSResponseInputs &inputs)
    {
        const auto n = inputs.ground_density.alpha.rows();
        if (!inputs.shell_pairs || inputs.shell_pairs->empty() || !inputs.molecular_grid ||
            !inputs.ao_grid || !inputs.exchange_functional || !inputs.correlation_functional ||
            !valid_pair(inputs.ground_density, n) || !std::isfinite(inputs.tol_eri) || inputs.tol_eri < 0.0)
            return std::unexpected("UDH U2: invalid fixed-geometry inputs.");
        for (const auto &pair : *inputs.shell_pairs)
            if (static_cast<std::size_t>(pair.A._index) >= static_cast<std::size_t>(n) ||
                static_cast<std::size_t>(pair.B._index) >= static_cast<std::size_t>(n))
                return std::unexpected("UDH U2: shell-pair indices do not match the AO basis.");
        const auto &ao = *inputs.ao_grid;
        const auto g = ao.npoints();
        if (g == 0 || ao.nbasis() != n ||
            inputs.molecular_grid->points.rows() != g || inputs.molecular_grid->points.cols() != 4 ||
            !inputs.molecular_grid->points.allFinite())
            return std::unexpected("UDH U2: invalid AO/grid dimensions or values.");
        const auto &x = *inputs.exchange_functional;
        const auto &c = *inputs.correlation_functional;
        const auto has_kernel = [](const XC::Functional &f)
        { return (f.flags() & XC_FLAGS_HAVE_FXC) && (f.flags() & XC_FLAGS_HAVE_VXC); };
        if (x.spin() != XC::Spin::Polarized || c.spin() != XC::Spin::Polarized ||
            x.is_range_separated() || c.is_range_separated() ||
            !has_kernel(x) || !has_kernel(c) ||
            !((x.is_lda_like() && c.is_lda_like()) || (x.is_gga_like() && c.is_gga_like())))
            return std::unexpected("UDH U2: requires polarized global LDA/GGA functionals.");
        // Precompute the UKS XC second-derivative kernel once instead of
        // re-evaluating the ground-state densities and LibXC f_xc on every
        // iterative solver call.
        auto kernel = prepare_uks_xc_kernel(
            *inputs.molecular_grid, inputs.ao_grid,
            inputs.ground_density.alpha, inputs.ground_density.beta, x, c);
        if (!kernel)
            return std::unexpected(kernel.error());
        UDHMatrixResponseFn j = [pairs=inputs.shell_pairs, n, engine=inputs.engine, tol=inputs.tol_eri]
            (const Eigen::Ref<const Eigen::MatrixXd> &q)
            -> std::expected<Eigen::MatrixXd, std::string>
        { return _compute_2e_j_direct(*pairs, q, static_cast<std::size_t>(n),
            engine, HartreeFock::ERIKernel::Coulomb, 0.0, tol, nullptr); };
        UDHMatrixResponseFn k = [pairs=inputs.shell_pairs, n, engine=inputs.engine, tol=inputs.tol_eri]
            (const Eigen::Ref<const Eigen::MatrixXd> &q)
            -> std::expected<Eigen::MatrixXd, std::string>
        { return _compute_2e_k_direct(*pairs, q, static_cast<std::size_t>(n),
            engine, HartreeFock::ERIKernel::Coulomb, 0.0, tol, nullptr); };
        UDHBatchedJKFn batched_jk = [pairs=inputs.shell_pairs, n, engine=inputs.engine, tol=inputs.tol_eri]
            (const Eigen::Ref<const Eigen::MatrixXd> &tot,
             const Eigen::Ref<const Eigen::MatrixXd> &qa,
             const Eigen::Ref<const Eigen::MatrixXd> &qb)
            -> std::expected<std::array<Eigen::MatrixXd, 3>, std::string>
        {
            const Eigen::MatrixXd tot_m = tot, qa_m = qa, qb_m = qb;
            const std::array<HartreeFock::Integrals::FockChannel, 3> ch{{
                {&tot_m, 1.0, nullptr, 0.0},
                {nullptr, 0.0, &qa_m, 1.0},
                {nullptr, 0.0, &qb_m, 1.0},
            }};
            auto res = _compute_2e_fock_batch(*pairs, ch, static_cast<std::size_t>(n),
                                              engine, HartreeFock::ERIKernel::Coulomb, 0.0, tol, nullptr);
            if (res.size() != 3)
                return std::unexpected("batched J/K returned wrong channel count");
            return std::array<Eigen::MatrixXd, 3>{std::move(res[0]), std::move(res[1]), std::move(res[2])};
        };
        UDHXCResponseFn xc = [kernel = std::move(*kernel)](const UDHSpinMatrices &q)
            -> std::expected<UDHSpinMatrices, std::string>
        {
            auto value = kernel.apply(q.alpha, q.beta);
            if (!value) return std::unexpected(value.error());
            return UDHSpinMatrices{std::move(value->first), std::move(value->second)};
        };
        if (static_cast<bool>(inputs.fitted_coulomb) != static_cast<bool>(inputs.fitted_exchange))
            return std::unexpected("UDH U2: fitted J and K must be given together.");
        if (inputs.fitted_coulomb)
        {
            j = inputs.fitted_coulomb;
            k = inputs.fitted_exchange;
            batched_jk = nullptr;
        }
        auto op = make_udh_ks_response_operator(n, inputs.exact_exchange, std::move(j), std::move(k), std::move(xc));
        if (op)
            op->batched_jk = std::move(batched_jk);
        return op;
    }
}
