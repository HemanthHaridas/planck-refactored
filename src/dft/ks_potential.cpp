#include "ks_potential.h"

#include "base/mpi_env.h"
#include "basis/spherical.h"
#include "integrals/base.h"
#include "post_hf/ri/ri_eri.h"

namespace DFT
{
    namespace
    {
        double density_trace_product(
            const Eigen::Ref<const Eigen::MatrixXd> &density,
            const Eigen::Ref<const Eigen::MatrixXd> &matrix)
        {
            return (density.array() * matrix.array()).sum();
        }

        // VV10 on its own grid for the total Cartesian density: the energy
        // into the XC totals and the GGA-shaped potential matrix (same for
        // both spins) into xc.nlc_matrix. Under MPI (sliced) each rank takes
        // its slice of the VV10 outer points, so the existing energy and
        // matrix reductions sum the slices; every rank needs the density on
        // the whole VV10 grid for the inner sum.
        std::expected<void, std::string> add_vv10(
            const PreparedSystem &prepared, const Eigen::MatrixXd &total_density, bool sliced, XCGridEvaluation &xc)
        {
            if (!prepared.vv10)
                return {};
            const auto &vv = *prepared.vv10;
            auto density = evaluate_density_on_grid(vv.ao, total_density);
            if (!density)
                return std::unexpected("VV10 density: " + density.error());
            const Eigen::Index n = vv.grid.points.rows();
            const auto [lo, hi] = sliced ? mpi_grid_slice(n) : std::pair<Eigen::Index, Eigen::Index>{0, n};
            auto nlc = evaluate_vv10(vv.grid, density->total, vv.b, vv.C, lo, hi);
            if (!nlc)
                return std::unexpected(nlc.error());
            XCGridEvaluation shaped;
            shaped.density = std::move(*density);
            shaped.vrho = nlc->vrho;
            shaped.vsigma = nlc->vsigma;
            shaped.vtau.resize(n, 0);
            auto matrix = assemble_xc_matrix(vv.grid, vv.ao, shaped, lo, hi);
            if (!matrix)
                return std::unexpected("VV10 matrix: " + matrix.error());
            xc.nlc_matrix = std::move(matrix->alpha);
            xc.nlc_energy = nlc->energy;
            xc.correlation_energy += nlc->energy;
            xc.total_energy += nlc->energy;
            return {};
        }
    } // namespace

    std::expected<XCGridEvaluation, std::string>
    evaluate_current_density_and_xc(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin,
        Eigen::Index slice_end)
    {
        if (prepared.ao_blocks().npoints() != prepared.molecular_grid.points.rows())
            return std::unexpected("AO grid and molecular grid point counts do not match");

        if (prepared.ao_blocks().nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
            return std::unexpected("AO grid basis dimension does not match the calculator basis");

        // The grid is Cartesian; the stored densities are in the working basis.
        const Eigen::Index nbasis = prepared.ao_blocks().nbasis();
        auto alpha_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.alpha.density);
        if (!alpha_lifted)
            return std::unexpected("alpha density: " + alpha_lifted.error());
        const Eigen::MatrixXd &alpha_density = *alpha_lifted;
        if (alpha_density.rows() != nbasis || alpha_density.cols() != nbasis)
            return std::unexpected("alpha density matrix is not initialized for the current basis size");

        if (calculator._scf._scf == HartreeFock::SCFType::UHF)
        {
            auto beta_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.beta.density);
            if (!beta_lifted)
                return std::unexpected("beta density: " + beta_lifted.error());
            const Eigen::MatrixXd &beta_density = *beta_lifted;
            if (beta_density.rows() != nbasis || beta_density.cols() != nbasis)
                return std::unexpected("beta density matrix is not initialized for the current basis size");

            auto xc = evaluate_xc_on_grid(
                prepared.molecular_grid,
                prepared.ao_blocks(),
                alpha_density,
                beta_density,
                exchange_functional,
                correlation_functional,
                slice_begin,
                slice_end);
            if (!xc)
                return xc;
            if (auto nlc = add_vv10(prepared, alpha_density + beta_density, slice_end >= 0, *xc); !nlc)
                return std::unexpected(nlc.error());
            return xc;
        }

        auto xc = evaluate_xc_on_grid(
            prepared.molecular_grid,
            prepared.ao_blocks(),
            alpha_density,
            exchange_functional,
            correlation_functional,
            slice_begin,
            slice_end);
        if (!xc)
            return xc;
        if (auto nlc = add_vv10(prepared, alpha_density, slice_end >= 0, *xc); !nlc)
            return std::unexpected(nlc.error());
        return xc;
    }

    std::expected<KSPotentialMatrices, std::string>
    assemble_current_ks_potential(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const XCGridEvaluation &xc_grid,
        Eigen::Index xc_point_begin,
        Eigen::Index xc_point_end,
        IncrementalKSJKState *inc_jk)
    {
        if (prepared.ao_blocks().nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
            return std::unexpected("AO grid basis dimension does not match the calculator basis");

        // No ERI tensor is built here any more: the J and K builds below are
        // memory-direct. calculator._eri stays in the Calculator because TDDFT
        // still needs the dense tensor for its AO->MO transform, but it is no
        // longer populated for the SCF loop.

        // MPI grid partition: assemble only this rank's XC point slice, then
        // reduce the nb^2 XC contribution HERE -- before J/K are built and
        // combined below. J/K are already MPI-reduced inside their own direct
        // builders, so reducing the whole KS potential later would double-count
        // them; reducing XC in isolation at the point of assembly avoids that.
        // xc_point_end < 0 (default) = whole grid, so the gradient/TDDFT callers
        // that pass no slice are byte-identical.
        auto xc_matrix = assemble_xc_matrix(
            prepared.molecular_grid,
            prepared.ao_blocks(),
            xc_grid,
            xc_point_begin,
            xc_point_end);
        if (!xc_matrix)
            return std::unexpected(xc_matrix.error());
        // VV10 (this rank's slice when sliced), the same for both spins,
        // reduced with the semilocal matrix below.
        if (xc_grid.nlc_matrix.size() != 0)
        {
            xc_matrix->alpha += xc_grid.nlc_matrix;
            xc_matrix->beta += xc_grid.nlc_matrix;
        }

        if (xc_point_end >= 0 && HartreeFock::Mpi::distributed())
        {
            // Disjoint point slices => MPI_SUM reassembles the full XC matrix.
            // Same reduce pattern as the Fock build (fused_fock.h), already
            // gated bitwise across ranks. Both spin channels always exist
            // (beta == alpha shape for RKS), so reduce both unconditionally.
            HartreeFock::Mpi::allreduce_inplace(
                xc_matrix->alpha.data(), static_cast<std::size_t>(xc_matrix->alpha.size()));
            HartreeFock::Mpi::allreduce_inplace(
                xc_matrix->beta.data(), static_cast<std::size_t>(xc_matrix->beta.size()));
        }

        // J, K and V_xc are built in Cartesian from lifted densities and the
        // result is projected to the working basis on return.
        const Eigen::Index nbasis = prepared.ao_blocks().nbasis();
        auto alpha_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.alpha.density);
        if (!alpha_lifted)
            return std::unexpected("alpha density: " + alpha_lifted.error());
        const Eigen::MatrixXd &alpha_density = *alpha_lifted;
        if (alpha_density.rows() != nbasis || alpha_density.cols() != nbasis)
            return std::unexpected("alpha density matrix is not initialized for KS matrix assembly");

        Eigen::MatrixXd total_density = alpha_density;
        Eigen::MatrixXd beta_density;
        if (calculator._scf._scf == HartreeFock::SCFType::UHF)
        {
            auto beta_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.beta.density);
            if (!beta_lifted)
                return std::unexpected("beta density: " + beta_lifted.error());
            beta_density = std::move(*beta_lifted);
            if (beta_density.rows() != nbasis || beta_density.cols() != nbasis)
                return std::unexpected("beta density matrix is not initialized for KS matrix assembly");
            total_density += beta_density;
        }

        // Memory-direct Coulomb: contract each canonical quartet straight into
        // J instead of sweeping the nb^4 tensor. Same loop the HF Fock build
        // uses, so this inherits block-level Schwarz, the fixed-order OpenMP
        // reduction, the MPI bra-stripe, and native sym_ops handling.
        //
        // Raw J — no coefficient. See the prefactor contract in
        // fock_accumulate.h.
        //
        // RI-JK: the fitted J is built in the working basis below, after the
        // projection, so the direct build is skipped here.
        const bool ri_j = calculator._scf._ri_jk;
        const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
        const double full_range_exchange_coefficient = xc_grid.full_range_exchange_coefficient;
        const double short_range_exchange_coefficient = xc_grid.short_range_exchange_coefficient;
        const double exact_exchange_coefficient =
            full_range_exchange_coefficient + short_range_exchange_coefficient;
        const bool has_fr_k = std::abs(full_range_exchange_coefficient) > 1.0e-14;
        const bool has_sr_k = std::abs(short_range_exchange_coefficient) > 1.0e-14;
        const auto *sym_ops =
            calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr;

        Eigen::MatrixXd coulomb;
        Eigen::MatrixXd fr_ka;
        Eigen::MatrixXd fr_kb;
        Eigen::MatrixXd sr_ka;
        Eigen::MatrixXd sr_kb;

        // Incremental direct J/K: when a prior density/J/K snapshot is valid
        // and the step is small, contract dP = P - P_prev so Haser-Ahlrichs
        // density-weighted block screening skips 80-95% of shell quartets.
        // Periodically reset (every 8 steps) to guarantee zero numerical drift.
        constexpr int kIncrementalResetInterval = 8;
        bool use_inc = false;
        Eigen::MatrixXd d_tot, d_a, d_b;
        if (!ri_j && inc_jk != nullptr && inc_jk->valid &&
            inc_jk->steps_since_reset < kIncrementalResetInterval &&
            inc_jk->total_density.rows() == total_density.rows())
        {
            d_tot = total_density - inc_jk->total_density;
            d_a = alpha_density - inc_jk->alpha_density;
            if (uks)
                d_b = beta_density - inc_jk->beta_density;
            const double dmax = uks
                                    ? std::max({d_tot.cwiseAbs().maxCoeff(), d_a.cwiseAbs().maxCoeff(), d_b.cwiseAbs().maxCoeff()})
                                    : d_tot.cwiseAbs().maxCoeff();
            // Stop incremental builds in the tight SCF tail (dmax <= 1e-6) so
            // density-weighted screening cannot cause a 1e-10 energy random walk.
            if (dmax > 1e-6 && dmax < 0.25)
                use_inc = true;
        }
        const Eigen::MatrixXd &p_tot_eval = use_inc ? d_tot : total_density;
        const Eigen::MatrixXd &p_a_eval = use_inc ? d_a : alpha_density;
        const Eigen::MatrixXd &p_b_eval = use_inc ? d_b : beta_density;

        if (ri_j)
        {
            coulomb = Eigen::MatrixXd::Zero(nbasis, nbasis);
        }
        else if (has_fr_k)
        {
            // Fuse Coulomb J and full-range exchange K into a single direct
            // quartet traversal (preserving raw unscaled J and K components).
            if (uks)
            {
                const HartreeFock::Integrals::FockChannel channels[3] = {
                    {&p_tot_eval, 1.0, nullptr, 0.0},
                    {nullptr, 0.0, &p_a_eval, 1.0},
                    {nullptr, 0.0, &p_b_eval, 1.0},
                };
                auto jk = _compute_2e_fock_batch(
                    prepared.shell_pairs,
                    std::span<const HartreeFock::Integrals::FockChannel>(channels, 3),
                    calculator._shells.nbasis(),
                    calculator._integral._engine,
                    HartreeFock::ERIKernel::Coulomb,
                    0.0,
                    calculator._integral._tol_eri,
                    sym_ops);
                coulomb = std::move(jk[0]);
                fr_ka = std::move(jk[1]);
                fr_kb = std::move(jk[2]);
            }
            else
            {
                auto [J, K_fr] = _compute_2e_jk_direct(
                    prepared.shell_pairs,
                    p_tot_eval,
                    calculator._shells.nbasis(),
                    calculator._integral._engine,
                    HartreeFock::ERIKernel::Coulomb,
                    0.0,
                    calculator._integral._tol_eri,
                    sym_ops);
                coulomb = std::move(J);
                fr_ka = std::move(K_fr);
            }
        }
        else
        {
            coulomb = _compute_2e_j_direct(
                prepared.shell_pairs,
                p_tot_eval,
                calculator._shells.nbasis(),
                calculator._integral._engine,
                HartreeFock::ERIKernel::Coulomb,
                0.0,
                calculator._integral._tol_eri,
                sym_ops);
        }

        if (!ri_j && has_sr_k)
        {
            if (uks)
            {
                auto [Ka, Kb] = _compute_2e_k_uhf_direct(
                    prepared.shell_pairs, p_a_eval, p_b_eval,
                    calculator._shells.nbasis(), calculator._integral._engine,
                    HartreeFock::ERIKernel::ShortRange,
                    xc_grid.range_separation_omega,
                    calculator._integral._tol_eri,
                    sym_ops);
                sr_ka = std::move(Ka);
                sr_kb = std::move(Kb);
            }
            else
            {
                sr_ka = _compute_2e_k_direct(
                    prepared.shell_pairs, p_a_eval,
                    calculator._shells.nbasis(), calculator._integral._engine,
                    HartreeFock::ERIKernel::ShortRange,
                    xc_grid.range_separation_omega,
                    calculator._integral._tol_eri,
                    sym_ops);
            }
        }

        if (!ri_j && use_inc)
        {
            coulomb.noalias() += inc_jk->coulomb;
            if (has_fr_k)
            {
                fr_ka.noalias() += inc_jk->fr_ka;
                if (uks)
                    fr_kb.noalias() += inc_jk->fr_kb;
            }
            if (has_sr_k)
            {
                sr_ka.noalias() += inc_jk->sr_ka;
                if (uks)
                    sr_kb.noalias() += inc_jk->sr_kb;
            }
        }
        if (!ri_j && inc_jk != nullptr)
        {
            inc_jk->total_density = total_density;
            inc_jk->alpha_density = alpha_density;
            if (uks)
                inc_jk->beta_density = beta_density;
            inc_jk->coulomb = coulomb;
            if (has_fr_k)
            {
                inc_jk->fr_ka = fr_ka;
                if (uks)
                    inc_jk->fr_kb = fr_kb;
            }
            if (has_sr_k)
            {
                inc_jk->sr_ka = sr_ka;
                if (uks)
                    inc_jk->sr_kb = sr_kb;
            }
            inc_jk->valid = true;
            inc_jk->steps_since_reset = use_inc ? (inc_jk->steps_since_reset + 1) : 0;
        }

        Eigen::MatrixXd exact_exchange_alpha;
        Eigen::MatrixXd exact_exchange_beta;
        double exact_exchange_energy = 0.0;

        // Range-separated functionals no longer build a SECOND nb^4 tensor at
        // the screened omega either — the short-range K calls above pass the
        // omega straight to the fused loop.

        // RI-K is added in the working basis after the projection below.
        // Test the two coefficients, not their sum: a long-range-corrected
        // functional (wB97, LC-wPBE) has c_fr = 1, c_sr = -1, sum zero, and
        // its exchange K_full - K_erfc = K_erf is not zero. Guarding on the
        // sum dropped it (water/6-31G* wB97 at -74.3401 instead of -76.3858).
        if (!ri_j && (has_fr_k || has_sr_k))
        {
            if (uks)
            {
                Eigen::MatrixXd exchange_alpha = Eigen::MatrixXd::Zero(nbasis, nbasis);
                Eigen::MatrixXd exchange_beta = Eigen::MatrixXd::Zero(nbasis, nbasis);

                if (has_fr_k)
                {
                    exchange_alpha.noalias() += full_range_exchange_coefficient * fr_ka;
                    exchange_beta.noalias() += full_range_exchange_coefficient * fr_kb;
                }

                if (has_sr_k)
                {
                    exchange_alpha.noalias() += short_range_exchange_coefficient * sr_ka;
                    exchange_beta.noalias() += short_range_exchange_coefficient * sr_kb;
                }

                exact_exchange_alpha = -exchange_alpha;
                exact_exchange_beta = -exchange_beta;
                exact_exchange_energy =
                    -0.5 *
                    (density_trace_product(alpha_density, exchange_alpha) +
                     density_trace_product(beta_density, exchange_beta));
            }
            else
            {
                Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(nbasis, nbasis);
                if (has_fr_k)
                {
                    exchange.noalias() += full_range_exchange_coefficient * fr_ka;
                }
                if (has_sr_k)
                {
                    exchange.noalias() += short_range_exchange_coefficient * sr_ka;
                }

                exact_exchange_alpha = -0.5 * exchange;
                exact_exchange_beta = exact_exchange_alpha;
                exact_exchange_energy =
                    -0.25 *
                    density_trace_product(alpha_density, exchange);
            }
        }

        KSPotentialMatrices potential = combine_ks_potential(
            coulomb,
            *xc_matrix,
            exact_exchange_coefficient,
            exact_exchange_alpha,
            exact_exchange_beta,
            exact_exchange_energy);
        if (calculator._shells._spherical)
            for (Eigen::MatrixXd *M : {&potential.coulomb, &potential.xc_alpha, &potential.xc_beta,
                                       &potential.exact_exchange_alpha, &potential.exact_exchange_beta,
                                       &potential.alpha, &potential.beta})
            {
                auto M_w = HartreeFock::BasisFunctions::to_working(calculator._shells, *M);
                if (!M_w)
                    return std::unexpected("KS potential: " + M_w.error());
                *M = std::move(*M_w);
            }

        // RI-J and RI-K (docs/RI_JK_ROUTINE.md steps 12-13). The RI
        // builders take and return working-basis matrices, so this uses the
        // stored working densities and is added after the projection above,
        // never before it. K is unscaled from build_ri_k; the prefactors and
        // the energy are the direct path's (-1/2 c for RKS, -c per spin for
        // UKS), range-separated terms included (step 17).
        if (ri_j)
        {
            namespace RI = HartreeFock::Correlation::RI;
            if (auto ready = RI::ensure_ri_3c_ready(calculator); !ready)
                return std::unexpected("RI-JK: " + ready.error());
            const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
            const Eigen::MatrixXd &Pa = calculator._info._scf.alpha.density;
            const Eigen::MatrixXd P_working = uks ? Eigen::MatrixXd(Pa + calculator._info._scf.beta.density) : Pa;
            const Eigen::MatrixXd J = RI::build_ri_j(calculator, P_working);
            potential.coulomb += J;
            potential.alpha += J;
            potential.beta += J;

            // Exchange as PySCF splits it under density fitting, each term
            // fitted in its own attenuated metric (RI::ri_exchange_terms).
            const auto terms = RI::ri_exchange_terms(
                full_range_exchange_coefficient, short_range_exchange_coefficient,
                xc_grid.range_separation_omega);
            if (!terms.empty())
            {
                const Eigen::Index nw = Pa.rows();
                Eigen::MatrixXd Ka = Eigen::MatrixXd::Zero(nw, nw), Kb = Ka;
                for (const auto &[kernel, c, omega] : terms)
                {
                    auto B = RI::ensure_ri_pair_factors(calculator, kernel, omega);
                    if (!B)
                        return std::unexpected("RI-JK: " + B.error());
                    const std::vector<Eigen::MatrixXd> unpacked = RI::build_ri_3index_unpacked(calculator, **B);
                    Ka.noalias() += c * RI::build_ri_k(calculator, Pa, &unpacked);
                    if (uks)
                        Kb.noalias() += c * RI::build_ri_k(calculator, calculator._info._scf.beta.density, &unpacked);
                }
                Eigen::MatrixXd Xa, Xb;
                double energy = 0.0;
                if (uks)
                {
                    const Eigen::MatrixXd &Pb = calculator._info._scf.beta.density;
                    Xa = -Ka;
                    Xb = -Kb;
                    energy = -0.5 * (density_trace_product(Pa, Ka) + density_trace_product(Pb, Kb));
                }
                else
                {
                    Xa = Xb = -0.5 * Ka;
                    energy = -0.25 * density_trace_product(Pa, Ka);
                }
                potential.exact_exchange_alpha += Xa;
                potential.exact_exchange_beta += Xb;
                potential.alpha += Xa;
                potential.beta += Xb;
                potential.exact_exchange_energy += energy;
            }
        }
        return potential;
    }
} // namespace DFT
