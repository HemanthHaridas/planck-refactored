#include "freq/analytic_hessian.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>

#include "base/response_gmres.h"
#include "base/rotation_block.h"
#include "gradient/two_electron_gradient.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "basis/spherical.h"
#include "integrals/ecp.h"
#include "integrals/multipole.h"
#include "populations/polarizability.h"
#include "integrals/hgp_block_eri.h"
#include "post_hf/orbital_hessian.h"
#include "post_hf/ri/ri_eri.h"
#include "scf/scf.h"

namespace HartreeFock::Freq
{
    namespace
    {
        using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // L X = B for every column of B on the SCF's own orbital Hessian,
        // L X = (e_a − e_i) X_ai + [G(2(C_v X C_oᵀ + transpose))]_ai, one
        // batched integral pass per iteration. Columns are row-major vo blocks.
        std::expected<Eigen::MatrixXd, std::string> solve_cphf_block(
            const DFT::Response::BatchAction &action, const Eigen::VectorXd &diagonal, const Eigen::MatrixXd &B,
            int *batched_actions = nullptr)
        {
            auto solve = DFT::Response::gmres_batch(action, B, diagonal, 1e-10);
            if (!solve)
                return std::unexpected(solve.error());
            if (!solve->converged)
                return std::unexpected(std::format(
                    "GMRES did not converge (iterations={}, residual={:.3e}).",
                    *std::max_element(solve->iterations.begin(), solve->iterations.end()),
                    *std::max_element(solve->residuals.begin(), solve->residuals.end())));
            if (batched_actions)
                *batched_actions = solve->batched_actions;
            return std::move(solve->x);
        }

        std::expected<Eigen::MatrixXd, std::string> solve_cphf_block(
            const HartreeFock::Correlation::OrbitalHessian &hessian, const Eigen::MatrixXd &B,
            int *batched_actions = nullptr)
        {
            const DFT::Response::BatchAction action =
                [&](const Eigen::MatrixXd &X) -> std::expected<Eigen::MatrixXd, std::string>
            {
                Eigen::MatrixXd Y = hessian.apply(X);
                if (!Y.allFinite())
                    return std::unexpected("orbital Hessian action failed");
                return Y;
            };
            return solve_cphf_block(action, hessian.diagonal(), B, batched_actions);
        }

        Eigen::MatrixXd vo_block(const Eigen::VectorXd &column, int nvir, int nocc)
        {
            return Eigen::Map<const RowMajor>(column.data(), nvir, nocc);
        }

        // The two places the two-electron operator is differentiated at fixed
        // density, exact or fitted on scf_ri_jk (docs/RI_JK_HESSIAN.md).
        // Everything else (CPHF, G(dP), field responses) already goes through
        // the SCF's own Fock build, which is fitted under RI-JK.
        //
        // One output per channel, cj J^x[Pj] + ck K^x[Pk] at fixed density,
        // Cartesian densities in and out, x·nd + m. Pk may be antisymmetric.
        std::expected<std::vector<Eigen::MatrixXd>, std::string> derivative_fock(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &ao_atom, const std::vector<HartreeFock::Integrals::FockChannel> &channels,
            HartreeFock::ERIKernel kernel = HartreeFock::ERIKernel::Coulomb, double omega = 0.0)
        {
            if (calc._scf._ri_jk)
            {
                if (kernel != HartreeFock::ERIKernel::Coulomb)
                    return std::unexpected("RI-JK has no attenuated derivative Fock");
                return HartreeFock::Correlation::RI::build_ri_derivative_fock(calc, channels);
            }
            return HartreeFock::ObaraSaika::_compute_derivative_fock(shell_pairs, calc._molecule.natoms, ao_atom,
                                                                     channels, calc._integral._tol_eri, kernel, omega);
        }

        // A range-separated hybrid's short-range exchange: the exchange
        // densities of `ch` once more, J dropped (it is never attenuated),
        // coefficient unit·c_sr (unit −½ RHF, −1 UHF), on the erfc kernel.
        // `build(channels, kernel, ω)` is fock_batch or derivative_fock; its
        // outputs are added to `G`. No-op without range separation.
        template <typename Build>
        std::expected<void, std::string> add_short_range_exchange(
            std::vector<Eigen::MatrixXd> &G, const std::vector<HartreeFock::Integrals::FockChannel> &ch,
            double unit, const KSHessianTerms *ks, const Build &build)
        {
            if (!ks || ks->short_range_exchange == 0.0)
                return {};
            std::vector<HartreeFock::Integrals::FockChannel> sr(ch.size());
            for (std::size_t m = 0; m < ch.size(); ++m)
                sr[m] = {nullptr, 0.0, ch[m].Pk, unit * ks->short_range_exchange};
            auto Gs = build(sr, HartreeFock::ERIKernel::ShortRange, ks->omega);
            if (!Gs)
                return std::unexpected("short-range exchange: " + Gs.error());
            for (std::size_t m = 0; m < G.size(); ++m)
                G[m] += (*Gs)[m];
            return {};
        }

        // The RHF channel G = J − ½ K of a symmetric density.
        HartreeFock::Integrals::FockChannel rhf_channel(const Eigen::MatrixXd &P) { return {&P, 1.0, &P, -0.5}; }

        // The response G of symmetric density perturbations in one integral
        // pass. RHF: one total density D per perturbation, G = J − ½cK[D].
        // UHF: two per perturbation, (Dα, Dβ) at 2m, 2m + 1, and per spin
        // G_σ = J[Dα + Dβ] − cK[Dσ]. HF has c = 1; KS c is its exact-exchange
        // fraction and adds f_xc (RKS total, UKS per spin).
        std::expected<std::vector<Eigen::MatrixXd>, std::string> response(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<Eigen::MatrixXd> &D, bool uhf, const KSHessianTerms *ks)
        {
            const double c = ks ? ks->exact_exchange : 1.0;
            std::vector<HartreeFock::Integrals::FockChannel> ch(D.size());
            std::vector<Eigen::MatrixXd> Dt(uhf ? D.size() / 2 : 0);
            for (std::size_t m = 0; m < D.size(); ++m)
                if (uhf)
                {
                    if (m % 2 == 0)
                        Dt[m / 2] = D[m] + D[m + 1];
                    ch[m] = {&Dt[m / 2], 1.0, &D[m], -c};
                }
                else
                    ch[m] = {&D[m], 1.0, &D[m], -0.5 * c};
            auto G = HartreeFock::SCF::fock_batch(calc, shell_pairs, ch);
            if (!G || !ks)
                return G;
            if (auto sr = add_short_range_exchange(*G, ch, uhf ? -1.0 : -0.5, ks,
                                                   [&](const auto &chs, HartreeFock::ERIKernel k, double w)
                                                   { return HartreeFock::SCF::fock_batch(calc, shell_pairs, chs, k, w); });
                !sr)
                return std::unexpected(sr.error());
            auto V = ks->fxc(D);
            if (!V)
                return std::unexpected("f_xc: " + V.error());
            for (std::size_t m = 0; m < D.size(); ++m)
                (*G)[m] += (*V)[m];
            return G;
        }

        // The occupied and virtual blocks of the reference per spin (one for
        // RHF, α and β for UHF), with occupation f per orbital, and the
        // diagonal e_a − e_i of the stacked row-major vo blocks.
        struct SpinBlocks
        {
            bool uhf = false;
            double f = 2.0;
            std::vector<Eigen::MatrixXd> Co, Cv;
            Eigen::VectorXd diag;
        };
        SpinBlocks spin_blocks(const HartreeFock::Calculator &calc)
        {
            const auto &scf = calc._info._scf;
            const auto &mol = calc._molecule;
            SpinBlocks out;
            out.uhf = scf.is_uhf;
            out.f = out.uhf ? 1.0 : 2.0;
            const int nelec = mol.total_nuclear_charge() - mol.charge, mult = static_cast<int>(mol.multiplicity);
            const int no[2] = {out.uhf ? (nelec + mult - 1) / 2 : nelec / 2, (nelec - mult + 1) / 2};
            const HartreeFock::SpinChannel *ch[2] = {&scf.alpha, &scf.beta};
            std::vector<double> d;
            for (int s = 0; s < (out.uhf ? 2 : 1); ++s)
            {
                const Eigen::MatrixXd &C = ch[s]->mo_coefficients;
                const Eigen::VectorXd &e = ch[s]->mo_energies;
                const int nv = static_cast<int>(C.cols()) - no[s];
                out.Co.push_back(C.leftCols(no[s]));
                out.Cv.push_back(C.rightCols(nv));
                for (int a = 0; a < nv; ++a)
                    for (int i = 0; i < no[s]; ++i)
                        d.push_back(e(no[s] + a) - e(i));
            }
            out.diag = Eigen::Map<const Eigen::VectorXd>(d.data(), static_cast<Eigen::Index>(d.size()));
            return out;
        }

        // L X on KS orbitals, laid out as OrbitalHessian::rhf / ::uhf (columns
        // of row-major vo blocks, α then β): (e_a − e_i) X_ai + [C_vᵀ G_σ C_o]_ai
        // with G = response(f (C_v X C_oᵀ + h.c.)).
        DFT::Response::BatchAction ks_orbital_hessian(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const SpinBlocks &sb, const KSHessianTerms &ks)
        {
            return [&calc, &shell_pairs, &sb, &ks](const Eigen::MatrixXd &X) -> std::expected<Eigen::MatrixXd, std::string>
            {
                const std::size_t ns = sb.Co.size();
                std::vector<Eigen::MatrixXd> dP(ns * static_cast<std::size_t>(X.cols()));
                for (Eigen::Index c = 0; c < X.cols(); ++c)
                    for (std::size_t s = 0, off = 0; s < ns; off += sb.Cv[s].cols() * sb.Co[s].cols(), ++s)
                    {
                        const Eigen::MatrixXd D = sb.Cv[s] *
                                                  Eigen::Map<const RowMajor>(X.col(c).data() + off, sb.Cv[s].cols(), sb.Co[s].cols()) *
                                                  sb.Co[s].transpose();
                        dP[ns * static_cast<std::size_t>(c) + s] = sb.f * (D + D.transpose());
                    }
                auto G = response(calc, shell_pairs, dP, sb.uhf, &ks);
                if (!G)
                    return std::unexpected(G.error());
                Eigen::MatrixXd Y = sb.diag.asDiagonal() * X;
                for (Eigen::Index c = 0; c < X.cols(); ++c)
                    for (std::size_t s = 0, off = 0; s < ns; off += sb.Cv[s].cols() * sb.Co[s].cols(), ++s)
                    {
                        const RowMajor g = sb.Cv[s].transpose() * (*G)[ns * static_cast<std::size_t>(c) + s] * sb.Co[s];
                        Y.col(c).segment(static_cast<Eigen::Index>(off), g.size()) +=
                            Eigen::Map<const Eigen::VectorXd>(g.data(), g.size());
                    }
                if (!Y.allFinite())
                    return std::unexpected("KS orbital Hessian action failed");
                return Y;
            };
        }

        // The explicit two-electron Hessian at fixed P (P working, P_cart its
        // Cartesian lift; the fitted twin takes the working density).
        std::expected<Eigen::MatrixXd, std::string> eri_hessian(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &ao_atom, const Eigen::MatrixXd &P, const Eigen::MatrixXd &P_cart)
        {
            if (calc._scf._ri_jk)
                return HartreeFock::Correlation::RI::build_ri_scf_two_electron_hessian(calc, P);
            return HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, calc._molecule.natoms, ao_atom, P_cart,
                                                                 1.0, calc._integral._tol_eri);
        }
    } // namespace

    std::optional<std::string> analytic_hessian_input_refusal(const HartreeFock::Calculator &calc)
    {
        if (calc._correlation != HartreeFock::PostHF::None)
            return "it is SCF only (MP2 and CC frequencies are semi-numerical)";
        if (calc._scf._scf != HartreeFock::SCFType::RHF && calc._output._raman)
            return "Raman activities are RHF only";
        return std::nullopt;
    }

    namespace
    {
        // What the nuclear response and the Hessian need: RHF or UHF
        // (docs/ANALYTIC_UHF_KS_HESSIAN_SCOPE.md steps 1.3, 1.4).
        std::optional<std::string> response_refusal(const HartreeFock::Calculator &calc)
        {
            const auto &mol = calc._molecule;
            if (calc._correlation != HartreeFock::PostHF::None)
                return "it is SCF only (MP2 and CC frequencies are semi-numerical)";
            const bool rohf = calc._scf._scf == HartreeFock::SCFType::ROHF;
            if ((calc._info._scf.is_uhf || rohf) && calc._scf._ri_jk)
                return rohf ? "ROHF with RI-JK is not implemented" : "UHF with RI-JK is not implemented";
            if (!rohf && !calc._info._scf.is_uhf && (mol.total_nuclear_charge() - mol.charge) % 2 != 0)
                return "it needs a closed-shell reference";
        if (calc._scf._ri_jk)
        {
            // The fitted Hessian runs the second-derivative block kernel on
            // (μν|P 1): it needs L_μ + L_ν + 2 and L_P + 2 within its limit.
            if (!calc._ri_aux_basis || !calc._ri_metric_factor)
                return "the RI-JK cache is not ready at this geometry";
            int l_orb = 0, l_aux = 0;
            for (const auto &sh : calc._shells._shells)
                l_orb = std::max(l_orb, static_cast<int>(sh._shell));
            for (const auto &sh : calc._ri_aux_basis->shells)
                l_aux = std::max(l_aux, static_cast<int>(sh._shell));
            const int limit = HartreeFock::Integrals::hgp_block::kMaxL;
            if (2 * l_orb + 2 > limit || l_aux + 2 > limit)
                return std::format("RI-JK needs orbital L ≤ {} and auxiliary L ≤ {} (this basis has {} and {})",
                                   (limit - 2) / 2, limit - 2, l_orb, l_aux);
        }
        if (calc._solvation._model != HartreeFock::SolvationModel::None)
            return "PCM is not implemented";
        // ECP second derivatives need basis L + 2 within libecpint's limit.
        if (auto ecp = HartreeFock::ECP::describe_ecps(calc._shells, mol, 2); !ecp)
            return ecp.error();
        if (!calc._info._is_converged)
            return "the SCF did not converge";
        return std::nullopt;
        }

        // S^x in the working basis and h^x (ECP term included) in Cartesian AOs,
        // every coordinate (steps 5 and 11).
        struct OneElectronDerivatives
        {
            std::vector<Eigen::MatrixXd> S1, h_cart;
        };
        std::expected<OneElectronDerivatives, std::string> one_electron_derivatives(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &ao_atom)
        {
            const auto &mol = calc._molecule;
            const std::size_t ncoord = 3 * mol.natoms;
            auto d1 = HartreeFock::ObaraSaika::_compute_1e_first_derivatives(shell_pairs, calc._shells.nbasis(), mol,
                                                                             ao_atom);
            if (!calc._shells._ecps.empty())
            {
                auto shell_atom = HartreeFock::Gradient::detail::build_shell_atom_map(calc);
                if (!shell_atom)
                    return std::unexpected(shell_atom.error());
                const auto dU = HartreeFock::ECP::_compute_ecp_first_derivatives(calc._shells, *shell_atom, mol.natoms);
                for (std::size_t x = 0; x < ncoord; ++x)
                    d1.h[x] += dU[x];
            }
            OneElectronDerivatives out;
            out.S1.resize(ncoord);
            for (std::size_t x = 0; x < ncoord; ++x)
            {
                auto S = HartreeFock::BasisFunctions::to_working(calc._shells, d1.S[x]);
                if (!S)
                    return std::unexpected(S.error());
                out.S1[x] = std::move(*S);
            }
            out.h_cart = std::move(d1.h);
            return out;
        }

        // The UHF response (step 1.3), per spin σ, every column in one block
        // solve on OrbitalHessian::uhf:
        //   (e_a − e_i) U^σ_ai + [C_vσᵀ (J[dPα + dPβ] − K[dPσ]) C_oσ]_ai
        //     = −(F^x_σ,ai − e_i S^x_σ,ai) + [C_vσᵀ (J[Mα + Mβ] − K[Mσ]) C_oσ]_ai,
        // M_τ = C_oτ S^x_oo,τ C_oτᵀ, F^x_σ = h^x + J^x[Pt] − K^x[Pσ], and
        // U^σ_oo = −½ S^x_oo,σ. PySCF hessian/uhf.py solve_mo1, scf/ucphf.solve.
        // UKS (step 3): c K for K, V_xc^x in F^x, f_xc in every response.
        // S^x and the per-spin F^x_σ = h^x + J^x[Pα + Pβ] − cK^x[Pσ] (+ V_xc^x)
        // at the reference's spin densities, working basis, every coordinate:
        // the derivative matrices of the UHF and ROHF responses (columns,
        // U and Ub left empty).
        std::expected<NuclearResponse, std::string> spin_derivative_focks(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &ao_atom, const KSHessianTerms *ks)
        {
            const auto &scf = calc._info._scf;
            const std::size_t ncoord = 3 * calc._molecule.natoms;
            auto Pa = HartreeFock::BasisFunctions::to_cartesian(calc._shells, scf.alpha.density);
            auto Pb = HartreeFock::BasisFunctions::to_cartesian(calc._shells, scf.beta.density);
            if (!Pa || !Pb)
                return std::unexpected("analytic Hessian: " + (Pa ? Pb.error() : Pa.error()));
            const Eigen::MatrixXd Pt = *Pa + *Pb;
            auto d1 = one_electron_derivatives(calc, shell_pairs, ao_atom);
            if (!d1)
                return std::unexpected("analytic Hessian: " + d1.error());
            const double cx = ks ? ks->exact_exchange : 1.0;
            const std::vector<HartreeFock::Integrals::FockChannel> gch = {{&Pt, 1.0, &*Pa, -cx}, {&Pt, 1.0, &*Pb, -cx}};
            auto Gx = derivative_fock(calc, shell_pairs, ao_atom, gch);
            if (!Gx)
                return std::unexpected("analytic Hessian: " + Gx.error());
            if (auto sr = add_short_range_exchange(*Gx, gch, -1.0, ks,
                                                   [&](const auto &chs, HartreeFock::ERIKernel k, double w)
                                                   { return derivative_fock(calc, shell_pairs, ao_atom, chs, k, w); });
                !sr)
                return std::unexpected("analytic Hessian: " + sr.error());
            if (ks && ks->xc_fock.size() != 2 * ncoord)
                return std::unexpected("analytic Hessian: V_xc^x has the wrong number of coordinates");
            NuclearResponse out;
            out.S1 = std::move(d1->S1);
            std::vector<Eigen::MatrixXd> *F1[2] = {&out.F1, &out.F1b};
            for (int s = 0; s < 2; ++s)
            {
                F1[s]->resize(ncoord);
                for (std::size_t x = 0; x < ncoord; ++x)
                {
                    auto F = HartreeFock::BasisFunctions::to_working(calc._shells, d1->h_cart[x] + (*Gx)[2 * x + s]);
                    if (!F)
                        return std::unexpected("analytic Hessian: " + F.error());
                    (*F1[s])[x] = std::move(*F);
                    if (ks)
                        (*F1[s])[x] += ks->xc_fock[2 * x + static_cast<std::size_t>(s)];
                }
            }
            return out;
        }

        std::expected<NuclearResponse, std::string> solve_uhf_nuclear_response(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const std::vector<int> &ao_atom, const std::vector<std::size_t> &columns, const KSHessianTerms *ks)
        {
            const auto &scf = calc._info._scf;
            const auto &mol = calc._molecule;
            const int nelec = mol.total_nuclear_charge() - mol.charge;
            const int mult = static_cast<int>(mol.multiplicity);
            const int no[2] = {(nelec + mult - 1) / 2, (nelec - mult + 1) / 2};
            const Eigen::MatrixXd *C[2] = {&scf.alpha.mo_coefficients, &scf.beta.mo_coefficients};
            const Eigen::VectorXd *eps[2] = {&scf.alpha.mo_energies, &scf.beta.mo_energies};
            const int nmo = static_cast<int>(C[0]->cols());
            const int nv[2] = {nmo - no[0], nmo - no[1]};
            if (nv[0] <= 0 || nv[1] <= 0)
                return std::unexpected("analytic Hessian: no virtual orbitals.");
            const Eigen::MatrixXd Co[2] = {C[0]->leftCols(no[0]), C[1]->leftCols(no[1])};
            const Eigen::MatrixXd Cv[2] = {C[0]->rightCols(nv[0]), C[1]->rightCols(nv[1])};
            const std::size_t ncol = columns.size();

            auto focks = spin_derivative_focks(calc, shell_pairs, ao_atom, ks);
            if (!focks)
                return std::unexpected(focks.error());
            NuclearResponse out = std::move(*focks);
            std::vector<Eigen::MatrixXd> *F1[2] = {&out.F1, &out.F1b};

            // The oo blocks' response, every column in one batched pass.
            std::vector<Eigen::MatrixXd> M(2 * ncol);
            for (std::size_t c = 0; c < ncol; ++c)
                for (int s = 0; s < 2; ++s)
                    M[2 * c + s] = Co[s] * (Co[s].transpose() * out.S1[columns[c]] * Co[s]) * Co[s].transpose();
            auto Goo = response(calc, shell_pairs, M, true, ks);
            if (!Goo)
                return std::unexpected("analytic Hessian: " + Goo.error());

            // Right-hand sides, the α and β vo blocks stacked, row-major each.
            const Eigen::Index n[2] = {static_cast<Eigen::Index>(nv[0]) * no[0], static_cast<Eigen::Index>(nv[1]) * no[1]};
            Eigen::MatrixXd B(n[0] + n[1], static_cast<Eigen::Index>(ncol));
            for (std::size_t c = 0; c < ncol; ++c)
                for (int s = 0; s < 2; ++s)
                {
                    const std::size_t x = columns[c];
                    const Eigen::MatrixXd s_vo = Cv[s].transpose() * out.S1[x] * Co[s];
                    const RowMajor rhs = -(Cv[s].transpose() * (*F1[s])[x] * Co[s] -
                                           s_vo * eps[s]->head(no[s]).asDiagonal()) +
                                         Cv[s].transpose() * (*Goo)[2 * c + s] * Co[s];
                    B.col(static_cast<Eigen::Index>(c)).segment(s == 0 ? 0 : n[0], n[s]) =
                        Eigen::Map<const Eigen::VectorXd>(rhs.data(), n[s]);
                }

            std::expected<Eigen::MatrixXd, std::string> X;
            const SpinBlocks sb = spin_blocks(calc);
            if (ks)
                X = solve_cphf_block(ks_orbital_hessian(calc, shell_pairs, sb, *ks), sb.diag, B, &out.batched_actions);
            else
                X = solve_cphf_block(HartreeFock::Correlation::OrbitalHessian::uhf(calc, shell_pairs, *C[0], *C[1], *eps[0],
                                                                                   *eps[1], no[0], no[1]),
                                     B, &out.batched_actions);
            if (!X)
                return std::unexpected("analytic Hessian CPHF: " + X.error());
            out.columns = columns;
            out.U.resize(ncol);
            out.Ub.resize(ncol);
            for (std::size_t c = 0; c < ncol; ++c)
            {
                const Eigen::VectorXd col = X->col(static_cast<Eigen::Index>(c));
                out.U[c] = vo_block(col.head(n[0]), nv[0], no[0]);
                out.Ub[c] = vo_block(col.tail(n[1]), nv[1], no[1]);
            }
            return out;
        }
    } // namespace

    std::optional<std::string> analytic_hessian_refusal(const HartreeFock::Calculator &calc)
    {
        if (auto why = analytic_hessian_input_refusal(calc))
            return why;
        if (calc._info._scf.is_uhf && calc._output._raman)
            return "Raman activities are RHF only";
        return response_refusal(calc);
    }

    std::expected<NuclearResponse, std::string> solve_nuclear_response(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<std::size_t> columns,
        const KSHessianTerms *ks)
    {
        const auto &scf = calc._info._scf;
        if (auto why = response_refusal(calc))
            return std::unexpected("analytic Hessian: " + *why);
        const auto &mol = calc._molecule;
        const int nocc = (mol.total_nuclear_charge() - mol.charge) / 2;
        const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
        const Eigen::VectorXd &eps = scf.alpha.mo_energies;
        const int nvir = static_cast<int>(C.cols()) - nocc;
        if (nvir <= 0)
            return std::unexpected("analytic Hessian: no virtual orbitals.");
        const Eigen::MatrixXd Co = C.leftCols(nocc), Cv = C.middleCols(nocc, nvir);
        const Eigen::MatrixXd &P = scf.alpha.density; // RHF: the total density

        auto ao_atom = HartreeFock::Gradient::detail::build_ao_atom_map(calc);
        if (!ao_atom)
            return std::unexpected("analytic Hessian: " + ao_atom.error());
        const std::size_t ncoord = 3 * mol.natoms;
        if (columns.empty())
            for (std::size_t x = 0; x < ncoord; ++x)
                columns.push_back(x);
        const std::size_t ncol = columns.size();
        if (calc._scf._scf == HartreeFock::SCFType::ROHF)
            return std::unexpected("analytic Hessian: the ROHF response is solved inside analytic_rhf_hessian.");
        if (scf.is_uhf)
            return solve_uhf_nuclear_response(calc, shell_pairs, *ao_atom, columns, ks);

        // F^x = h^x + G^x[P] and S^x (steps 5 and 7), from the Cartesian
        // integrals and taken to the working basis (step 11: the spherical
        // transform does not depend on the geometry, so it commutes with ∂_x).
        auto P_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, P);
        if (!P_cart)
            return std::unexpected("analytic Hessian: " + P_cart.error());
        auto d1 = one_electron_derivatives(calc, shell_pairs, *ao_atom);
        if (!d1)
            return std::unexpected("analytic Hessian: " + d1.error());
        const std::vector<HartreeFock::Integrals::FockChannel> gch = {
            ks ? HartreeFock::Integrals::FockChannel{&*P_cart, 1.0, &*P_cart, -0.5 * ks->exact_exchange}
               : rhf_channel(*P_cart)};
        auto Gx = derivative_fock(calc, shell_pairs, *ao_atom, gch);
        if (!Gx)
            return std::unexpected("analytic Hessian: " + Gx.error());
        if (auto sr = add_short_range_exchange(*Gx, gch, -0.5, ks,
                                               [&](const auto &chs, HartreeFock::ERIKernel k, double w)
                                               { return derivative_fock(calc, shell_pairs, *ao_atom, chs, k, w); });
            !sr)
            return std::unexpected("analytic Hessian: " + sr.error());
        if (ks && ks->xc_fock.size() != ncoord)
            return std::unexpected("analytic Hessian: V_xc^x has the wrong number of coordinates");
        NuclearResponse out;
        out.S1 = std::move(d1->S1);
        out.F1.resize(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
        {
            auto F = HartreeFock::BasisFunctions::to_working(calc._shells, d1->h_cart[x] + (*Gx)[x]);
            if (!F)
                return std::unexpected("analytic Hessian: " + F.error());
            out.F1[x] = std::move(*F);
            if (ks)
                out.F1[x] += ks->xc_fock[x];
        }

        // The oo block's response, all columns in one batched pass:
        // G(C_o S^x_oo C_oᵀ).
        std::vector<Eigen::MatrixXd> Moo(ncol);
        for (std::size_t c = 0; c < ncol; ++c)
            Moo[c] = Co * (Co.transpose() * out.S1[columns[c]] * Co) * Co.transpose();
        auto Goo = response(calc, shell_pairs, Moo, false, ks);
        if (!Goo)
            return std::unexpected("analytic Hessian: " + Goo.error());

        // Right-hand sides, one column per coordinate:
        // −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S_oo C_oᵀ) C_o]_ai.
        const Eigen::Index n = static_cast<Eigen::Index>(nvir) * nocc;
        Eigen::MatrixXd B(n, static_cast<Eigen::Index>(ncol));
        const Eigen::VectorXd e_occ = eps.head(nocc);
        for (std::size_t c = 0; c < ncol; ++c)
        {
            const std::size_t x = columns[c];
            const Eigen::MatrixXd s_vo = Cv.transpose() * out.S1[x] * Co;
            const RowMajor rhs = -(Cv.transpose() * out.F1[x] * Co - s_vo * e_occ.asDiagonal()) +
                                 2.0 * (Cv.transpose() * (*Goo)[c] * Co);
            B.col(static_cast<Eigen::Index>(c)) = Eigen::Map<const Eigen::VectorXd>(rhs.data(), n);
        }

        // All columns through one block solve on the SCF's own operator.
        std::expected<Eigen::MatrixXd, std::string> X;
        const SpinBlocks sb = spin_blocks(calc);
        if (ks)
            X = solve_cphf_block(ks_orbital_hessian(calc, shell_pairs, sb, *ks), sb.diag, B, &out.batched_actions);
        else
            X = solve_cphf_block(HartreeFock::Correlation::OrbitalHessian::rhf(calc, shell_pairs, C, eps, nocc), B,
                                 &out.batched_actions);
        if (!X)
            return std::unexpected("analytic Hessian CPHF: " + X.error());
        out.columns = std::move(columns);
        out.U.resize(ncol);
        for (std::size_t c = 0; c < ncol; ++c)
            out.U[c] = vo_block(X->col(static_cast<Eigen::Index>(c)), nvir, nocc);
        return out;
    }

    Eigen::MatrixXd nuclear_repulsion_hessian(const HartreeFock::Molecule &mol)
    {
        const Eigen::Index n = static_cast<Eigen::Index>(mol.natoms);
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3 * n, 3 * n);
        for (Eigen::Index a = 0; a < n; ++a)
            for (Eigen::Index b = 0; b < n; ++b)
            {
                if (a == b)
                    continue;
                // V = Z_a Z_b / R: ∂²V/∂a_p∂a_q = Z_a Z_b (3 d_p d_q / R⁵ − δ_pq / R³),
                // d = R_a − R_b, and ∂a∂b is its negative.
                const Eigen::Vector3d d = (mol._standard.row(a) - mol._standard.row(b)).transpose();
                const double r = d.norm();
                const double zz = mol.nuclear_charge(a) * mol.nuclear_charge(b);
                const Eigen::Matrix3d M =
                    zz * (3.0 * d * d.transpose() / std::pow(r, 5) - Eigen::Matrix3d::Identity() / std::pow(r, 3));
                H.block<3, 3>(3 * a, 3 * a) += M;
                H.block<3, 3>(3 * a, 3 * b) -= M;
            }
        return H;
    }

    namespace
    {
        // The dipole and polarizability derivatives (IR and Raman), RHF, from
        // the nuclear responses already solved and the three field responses.
        //
        // Field response: L U^k = −d^k_vo, P^k = 2(C_v U^k C_oᵀ + transpose),
        // α_ab = −tr(P^a d^b), with H_core gaining +Σ F_k d^k (μ = −∂E/∂F).
        //
        // ∂μ_k/∂x two ways:
        //   nuclear: Z_A δ − tr(P ∂d^k/∂x) − tr(dP^x d^k)        (solved columns)
        //   field:   Z_A δ − tr(P ∂d^k/∂x) − tr(P^k F^x) + tr(W^k S^x)  (all x)
        // with W^k = ∂W/∂F_k = 2(C_v U^k ε_o C_oᵀ + transpose) + 2 C_o F̄^k_oo C_oᵀ.
        //
        // ∂α_ab(ω)/∂x by Wigner's 2n+1 rule, from the response Lagrangian
        // (docs/ANALYTIC_DYNAMIC_RAMAN.md). With z^a = (U^a, W^a) solving
        // M(ω) z^a = (−d^a_vo, 0), M = [[A + B, −ω], [−ω, A − B]] (at ω = 0
        // the static L U^a = −d^a_vo and W = 0), α_ab = −4 d^a·U^b is the
        // stationary value of
        //   Λ = 4[−d^a·U^b − d^b·U^a − T₊ − T₋ + ω(U^a·W^b + W^a·U^b)],
        //   T₊ = Δε(U^a, U^b) + ¼ tr(P^a G[P^b]),  P = 2(D + Dᵀ),
        //   T₋ = Δε(W^a, W^b) + ½ tr(A^a K[A^b]),  A = D − Dᵀ,  D = C_v z C_oᵀ,
        // Δε(X, Y) = tr(Xᵀ F̃_vv Y) − tr(X F̃_oo Yᵀ), F̃ = Cᵀ F C. Λ is
        // stationary in z, so ∂α/∂x is its derivative at fixed amplitudes
        // along C(x) = C(1 + U^x), U^x the nuclear response (U^x + U^xᵀ =
        // −S^x_MO keeps the orbitals orthonormal, so the ω terms do not move):
        //   ∂(d^a·U^b) = [Cᵀ ∂d^a C + U^xᵀ d^a + d^a U^x]_vo · U^b
        //   ∂F̃ = Cᵀ(F^x + G[dP^x]) C + U^xᵀ ε + ε U^x
        //   ∂¼ tr(P^a G[P^b]) = ¼ tr(P^a G^x[P^b]) + tr(U^x Š^a G̃^b) + (a ↔ b)
        //   ∂½ tr(A^a K[A^b]) = ½ tr(A^a K^x[A^b]) + tr(U^x Ă^a K̃^b) + (a ↔ b)
        // with Š, Ă the MO-basis P/2 and A, and G̃, K̃ the MO-basis G[P], K[A].
        // Symmetric in a, b by construction. At ω = 0 it equals the earlier
        // V_vo derivation of the static Raman to that derivation's own a ↔ b
        // asymmetry (≤ 2.7e-10 a.u. on the scope's fixtures).
        std::expected<void, std::string> property_derivatives(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const SymmetryOrbits &orbits, const NuclearResponse &resp, const Eigen::MatrixXd &P_cart,
            const std::vector<Eigen::MatrixXd> &dP, const std::vector<Eigen::MatrixXd> &GdP,
            const std::vector<int> &ao_atom, bool raman, AnalyticHessianExtras &out,
            const KSHessianTerms *ks = nullptr)
        {
            const auto &mol = calc._molecule;
            const auto &scf = calc._info._scf;
            // RHF one channel of occupation f = 2, UHF two of f = 1 (docs/
            // ANALYTIC_UHF_KS_HESSIAN_SCOPE.md step 1.6, IR only); the RHF names
            // below (C, nocc, Uf, Pf, Fbar_f, …) are channel 0, which the Raman
            // part (RHF only) uses.
            const bool uhf = scf.is_uhf;
            const int ns = uhf ? 2 : 1;
            const double f = uhf ? 1.0 : 2.0;
            const int nelec = mol.total_nuclear_charge() - mol.charge;
            const int mult = static_cast<int>(mol.multiplicity);
            const int nocc_s[2] = {uhf ? (nelec + mult - 1) / 2 : nelec / 2, (nelec - mult + 1) / 2};
            const Eigen::MatrixXd *Cs[2] = {&scf.alpha.mo_coefficients, &scf.beta.mo_coefficients};
            const Eigen::VectorXd *eps_s[2] = {&scf.alpha.mo_energies, &scf.beta.mo_energies};
            const std::vector<Eigen::MatrixXd> *F1s[2] = {&resp.F1, &resp.F1b};
            const int nocc = nocc_s[0];
            const Eigen::MatrixXd &C = *Cs[0];
            const Eigen::VectorXd &eps = *eps_s[0];
            const int nmo = static_cast<int>(C.cols()), nvir = nmo - nocc;
            const Eigen::MatrixXd Co = C.leftCols(nocc), Cv = C.middleCols(nocc, nvir);
            const Eigen::VectorXd e_occ = eps.head(nocc);
            const std::size_t ncoord = 3 * mol.natoms, ncol = resp.columns.size();
            const std::size_t nb_cart = calc._shells.nbasis();
            const auto fail = [](const std::string &e) { return std::unexpected("analytic properties: " + e); };

            // Dipole integrals (working basis) and their nuclear derivatives.
            auto dip = HartreeFock::ObaraSaika::_compute_multipole_matrices(shell_pairs, nb_cart);
            std::array<Eigen::MatrixXd, 3> d_w, d_mo;
            for (int k = 0; k < 3; ++k)
            {
                auto w = HartreeFock::BasisFunctions::to_working(calc._shells, dip.dipole[static_cast<std::size_t>(k)]);
                if (!w)
                    return fail(w.error());
                d_w[static_cast<std::size_t>(k)] = std::move(*w);
                d_mo[static_cast<std::size_t>(k)] = C.transpose() * d_w[static_cast<std::size_t>(k)] * C;
            }
            const auto dD = HartreeFock::ObaraSaika::_compute_dipole_first_derivatives(shell_pairs, nb_cart,
                                                                                       mol.natoms, ao_atom);

            // The three field responses in one block solve, both spins stacked
            // for UHF: L U^k = −d^k_vo.
            std::vector<Eigen::MatrixXd> Co_s(ns), Cv_s(ns);
            Eigen::Index n_s[2] = {0, 0};
            for (int sp = 0; sp < ns; ++sp)
            {
                const int no = nocc_s[sp], nv = static_cast<int>(Cs[sp]->cols()) - no;
                Co_s[sp] = Cs[sp]->leftCols(no);
                Cv_s[sp] = Cs[sp]->middleCols(no, nv);
                n_s[sp] = static_cast<Eigen::Index>(nv) * no;
            }
            Eigen::MatrixXd B(n_s[0] + n_s[1], 3);
            for (int k = 0; k < 3; ++k)
                for (int sp = 0; sp < ns; ++sp)
                {
                    const int no = nocc_s[sp], nv = static_cast<int>(Cs[sp]->cols()) - no;
                    const Eigen::MatrixXd dmo = sp == 0 ? d_mo[static_cast<std::size_t>(k)]
                                                        : Eigen::MatrixXd(Cs[sp]->transpose() * d_w[static_cast<std::size_t>(k)] * (*Cs[sp]));
                    const RowMajor rhs = -dmo.block(no, 0, nv, no);
                    B.col(k).segment(sp == 0 ? 0 : n_s[0], n_s[sp]) = Eigen::Map<const Eigen::VectorXd>(rhs.data(), n_s[sp]);
                }
            // When Raman is not requested, report the nuclear-route dipole
            // derivatives A_nuc directly (agrees with the field route to
            // <= 9e-10 while skipping a redundant 3-column field CPHF solve
            // and Fock batch).
            if (!raman)
            {
                Eigen::MatrixXd A_nuc = Eigen::MatrixXd::Zero(3, static_cast<Eigen::Index>(ncoord));
                for (std::size_t k = 0; k < 3; ++k)
                    for (std::size_t c = 0; c < ncol; ++c)
                    {
                        const std::size_t x = resp.columns[c];
                        const double nuclear = x % 3 == k ? mol.nuclear_charge(x / 3) : 0.0;
                        double v = nuclear - P_cart.cwiseProduct(dD[k][x]).sum();
                        for (int sp = 0; sp < ns; ++sp)
                            v -= dP[ns * c + sp].cwiseProduct(d_w[k]).sum();
                        A_nuc(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(x)) = v;
                    }
                fill_symmetry_images(A_nuc, orbits, [](const Eigen::MatrixXd &, const Eigen::Matrix3d &R)
                                     { return Eigen::MatrixXd(R); });
                out.dipole_interchange = -1.0;
                out.property_derivatives = std::move(A_nuc);
                return {};
            }

            std::expected<Eigen::MatrixXd, std::string> Xf;
            const SpinBlocks sb = spin_blocks(calc);
            if (ks) // KS (steps 2.4, 3): the field responses on the KS operator.
                Xf = solve_cphf_block(ks_orbital_hessian(calc, shell_pairs, sb, *ks), sb.diag, B);
            else
                Xf = solve_cphf_block(uhf ? HartreeFock::Correlation::OrbitalHessian::uhf(
                                                calc, shell_pairs, *Cs[0], *Cs[1], *eps_s[0], *eps_s[1], nocc_s[0], nocc_s[1])
                                          : HartreeFock::Correlation::OrbitalHessian::rhf(calc, shell_pairs, C, eps, nocc),
                                      B);
            if (!Xf)
                return fail("field CPHF: " + Xf.error());
            // Per channel: U^k, the field density P^k = f (D + Dᵀ) and its
            // Fock build (RHF J − ½K; UHF J[P^k_t] − K[P^k_σ]).
            std::vector<std::array<Eigen::MatrixXd, 3>> Ufs(ns), Pfs(ns), Fbars(ns);
            std::vector<Eigen::MatrixXd> Pf_all(3 * static_cast<std::size_t>(ns));
            for (std::size_t k = 0; k < 3; ++k)
                for (int sp = 0; sp < ns; ++sp)
                {
                    const int no = nocc_s[sp], nv = static_cast<int>(Cs[sp]->cols()) - no;
                    const Eigen::VectorXd col = Xf->col(static_cast<Eigen::Index>(k));
                    Ufs[sp][k] = vo_block(col.segment(sp == 0 ? 0 : n_s[0], n_s[sp]), nv, no);
                    const Eigen::MatrixXd D = Cv_s[sp] * Ufs[sp][k] * Co_s[sp].transpose();
                    Pfs[sp][k] = f * (D + D.transpose());
                    Pf_all[static_cast<std::size_t>(ns) * k + static_cast<std::size_t>(sp)] = Pfs[sp][k];
                }
            auto GPf = response(calc, shell_pairs, Pf_all, uhf, ks);
            if (!GPf)
                return fail(GPf.error());
            for (std::size_t k = 0; k < 3; ++k)
                for (int sp = 0; sp < ns; ++sp)
                    Fbars[sp][k] = Cs[sp]->transpose() * (d_w[k] + (*GPf)[ns * k + sp]) * (*Cs[sp]);
            const std::array<Eigen::MatrixXd, 3> &Uf = Ufs[0], &Pf = Pfs[0], &Fbar_f = Fbars[0];
            const Eigen::Index n = n_s[0];

            // ∂μ/∂x by the field route (every column) and the nuclear route
            // (solved columns, images by symmetry); the field route is reported.
            const std::size_t np = raman ? HartreeFock::Freq::kDipolePolarizabilityProperties
                                         : HartreeFock::Freq::kDipoleProperties;
            Eigen::MatrixXd Pd = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(np), static_cast<Eigen::Index>(ncoord));
            Eigen::MatrixXd A_nuc = Eigen::MatrixXd::Zero(3, static_cast<Eigen::Index>(ncoord));
            for (std::size_t k = 0; k < 3; ++k)
            {
                // W^k = ∂W/∂F_k = Σσ f [(D^k + D^kᵀ) + C_o F̄^k_oo C_oᵀ], D^k = C_v U^k ε_o C_oᵀ.
                Eigen::MatrixXd Wk = Eigen::MatrixXd::Zero(C.rows(), C.rows());
                for (int sp = 0; sp < ns; ++sp)
                {
                    const int no = nocc_s[sp];
                    const Eigen::MatrixXd Dk = Cv_s[sp] * Ufs[sp][k] * eps_s[sp]->head(no).asDiagonal() * Co_s[sp].transpose();
                    Wk += f * (Dk + Dk.transpose()) + f * Co_s[sp] * Fbars[sp][k].topLeftCorner(no, no) * Co_s[sp].transpose();
                }
                for (std::size_t x = 0; x < ncoord; ++x)
                {
                    const double nuclear = x % 3 == k ? mol.nuclear_charge(x / 3) : 0.0;
                    double v = nuclear - P_cart.cwiseProduct(dD[k][x]).sum();
                    for (int sp = 0; sp < ns; ++sp)
                        v -= Pfs[sp][k].cwiseProduct((*F1s[sp])[x]).sum();
                    Pd(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(x)) = v + Wk.cwiseProduct(resp.S1[x]).sum();
                }
                for (std::size_t c = 0; c < ncol; ++c)
                {
                    const std::size_t x = resp.columns[c];
                    const double nuclear = x % 3 == k ? mol.nuclear_charge(x / 3) : 0.0;
                    double v = nuclear - P_cart.cwiseProduct(dD[k][x]).sum();
                    for (int sp = 0; sp < ns; ++sp)
                        v -= dP[ns * c + sp].cwiseProduct(d_w[k]).sum();
                    A_nuc(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(x)) = v;
                }
            }
            fill_symmetry_images(A_nuc, orbits, [](const Eigen::MatrixXd &, const Eigen::Matrix3d &R)
                                 { return Eigen::MatrixXd(R); });
            out.dipole_interchange = (A_nuc - Pd.topRows(3)).cwiseAbs().maxCoeff();

            if (raman)
            {
                // U^x per solved column: U^x_oo = −½ S^x_oo, U^x_ov = −S^x_ov −
                // U^xᵀ_vo, and the free choice U^x_vv = −½ S^x_vv (Λ is
                // stationary in z, so the oo and vv choice does not matter).
                std::vector<Eigen::MatrixXd> Ux(ncol);
                for (std::size_t c = 0; c < ncol; ++c)
                {
                    const Eigen::MatrixXd Smo = C.transpose() * resp.S1[resp.columns[c]] * C;
                    Ux[c] = -0.5 * Smo;
                    Ux[c].block(nocc, 0, nvir, nocc) = resp.U[c];
                    Ux[c].block(0, nocc, nocc, nvir) = -Smo.block(0, nocc, nocc, nvir) - resp.U[c].transpose();
                }
                const Eigen::MatrixXd eps_d = eps.asDiagonal();

                // The field responses at the laser frequency (static: the IR
                // field responses, W = 0), their densities P and A, G[P] and
                // K[A] in one batched Fock pass, G^x[P] and K^x[A] in one
                // derivative pass.
                const double omega = HartreeFock::Properties::laser_frequency(calc);
                const bool dynamic = omega > 0.0;
                std::array<Eigen::MatrixXd, 3> Ul = Uf, Wl;
                for (auto &w : Wl)
                    w = Eigen::MatrixXd::Zero(nvir, nocc);
                if (dynamic)
                {
                    const auto rpair = HartreeFock::Properties::scf_response_pair(calc, shell_pairs);
                    auto zx = HartreeFock::Properties::solve_frequency_response(rpair, omega, B);
                    if (!zx)
                        return fail("dynamic field response: " + zx.error());
                    for (int k = 0; k < 3; ++k)
                    {
                        Ul[static_cast<std::size_t>(k)] = vo_block(zx->col(k).head(n), nvir, nocc);
                        Wl[static_cast<std::size_t>(k)] = vo_block(zx->col(k).tail(n), nvir, nocc);
                    }
                }
                std::array<Eigen::MatrixXd, 3> Su, Aw, Pl, Al, Pl_cart, Al_cart;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    Eigen::MatrixXd Du = Eigen::MatrixXd::Zero(nmo, nmo), Dw = Eigen::MatrixXd::Zero(nmo, nmo);
                    Du.block(nocc, 0, nvir, nocc) = Ul[k];
                    Dw.block(nocc, 0, nvir, nocc) = Wl[k];
                    Su[k] = Du + Du.transpose();
                    Aw[k] = Dw - Dw.transpose();
                    Pl[k] = 2.0 * C * Su[k] * C.transpose();
                    Al[k] = C * Aw[k] * C.transpose();
                    auto pc = HartreeFock::BasisFunctions::to_cartesian(calc._shells, Pl[k]);
                    auto ac = HartreeFock::BasisFunctions::to_cartesian(calc._shells, Al[k]);
                    if (!pc || !ac)
                        return fail(pc ? ac.error() : pc.error());
                    Pl_cart[k] = std::move(*pc);
                    Al_cart[k] = std::move(*ac);
                }
                std::vector<HartreeFock::Integrals::FockChannel> lch, lxch;
                for (std::size_t k = 0; k < 3; ++k)
                    lxch.push_back(rhf_channel(Pl_cart[k]));
                if (dynamic)
                    for (std::size_t k = 0; k < 3; ++k)
                    {
                        lch.push_back(rhf_channel(Pl[k]));
                        lxch.push_back({nullptr, 0.0, &Al_cart[k], 1.0});
                    }
                if (dynamic)
                    for (std::size_t k = 0; k < 3; ++k)
                        lch.push_back({nullptr, 0.0, &Al[k], 1.0});
                std::vector<Eigen::MatrixXd> Gl_storage;
                if (dynamic)
                {
                    auto Gl = HartreeFock::SCF::fock_batch(calc, shell_pairs, lch);
                    if (!Gl)
                        return fail(Gl.error());
                    Gl_storage = std::move(*Gl);
                }
                else
                {
                    // Static Raman: Pl == Pf, so G[Pl] == GPf already computed above.
                    Gl_storage.resize(3);
                    for (std::size_t k = 0; k < 3; ++k)
                        Gl_storage[k] = (*GPf)[ns * k];
                }
                auto Glx = derivative_fock(calc, shell_pairs, ao_atom, lxch);
                if (!Glx)
                    return fail(Glx.error());
                const std::size_t nl = lxch.size();
                std::array<Eigen::MatrixXd, 3> Gt, Kt;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    Gt[k] = C.transpose() * Gl_storage[k] * C;
                    Kt[k] = dynamic ? Eigen::MatrixXd(C.transpose() * Gl_storage[3 + k] * C)
                                    : Eigen::MatrixXd::Zero(nmo, nmo);
                }
                const auto delta_eps = [&](const Eigen::MatrixXd &dF, const Eigen::MatrixXd &X, const Eigen::MatrixXd &Y)
                {
                    return (X.transpose() * dF.block(nocc, nocc, nvir, nvir) * Y).trace() -
                           (X * dF.topLeftCorner(nocc, nocc) * Y.transpose()).trace();
                };

                // Hoist coordinate-independent O(N^3) products (Su[a]*Gt[b] + Su[b]*Gt[a])^T
                // and (Aw[a]*Kt[b] + Aw[b]*Kt[a])^T outside the nuclear coordinate loop so
                // trace(U * M) becomes an O(N^2) dot product per coordinate.
                std::array<std::array<Eigen::MatrixXd, 3>, 3> SuGt_t, AwKt_t;
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t b = 0; b < 3; ++b)
                    {
                        SuGt_t[a][b] = (Su[a] * Gt[b] + Su[b] * Gt[a]).transpose();
                        if (dynamic)
                            AwKt_t[a][b] = (Aw[a] * Kt[b] + Aw[b] * Kt[a]).transpose();
                    }

                Eigen::MatrixXd dalpha = Eigen::MatrixXd::Zero(6, static_cast<Eigen::Index>(ncoord));
                static constexpr int pair[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
                for (std::size_t c = 0; c < ncol; ++c)
                {
                    const std::size_t x = resp.columns[c];
                    const Eigen::MatrixXd &U = Ux[c];
                    const Eigen::MatrixXd dF =
                        C.transpose() * (resp.F1[x] + GdP[c]) * C + U.transpose() * eps_d + eps_d * U;
                    std::array<Eigen::MatrixXd, 3> dd; // ∂d^k_vo along U^x
                    for (std::size_t k = 0; k < 3; ++k)
                    {
                        auto w = HartreeFock::BasisFunctions::to_working(calc._shells, dD[k][x]);
                        if (!w)
                            return fail(w.error());
                        dd[k] = (C.transpose() * *w * C + U.transpose() * d_mo[k] + d_mo[k] * U)
                                    .block(nocc, 0, nvir, nocc);
                    }
                    Eigen::Matrix3d da; // da(a, b) = ∂α_ab/∂x
                    for (std::size_t a = 0; a < 3; ++a)
                        for (std::size_t b = 0; b < 3; ++b)
                        {
                            const double dterm = dd[a].cwiseProduct(Ul[b]).sum() + dd[b].cwiseProduct(Ul[a]).sum();
                            const double tp = delta_eps(dF, Ul[a], Ul[b]) +
                                              0.25 * Pl_cart[a].cwiseProduct((*Glx)[x * nl + b].transpose()).sum() +
                                              U.cwiseProduct(SuGt_t[a][b]).sum();
                            double tm = 0.0;
                            if (dynamic)
                                tm = delta_eps(dF, Wl[a], Wl[b]) +
                                     0.5 * Al_cart[a].cwiseProduct((*Glx)[x * nl + 3 + b].transpose()).sum() +
                                     U.cwiseProduct(AwKt_t[a][b]).sum();
                            da(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) = -4.0 * (dterm + tp + tm);
                        }
                    out.alpha_asymmetry = std::max(out.alpha_asymmetry, (da - da.transpose()).cwiseAbs().maxCoeff());
                    for (int k = 0; k < 6; ++k)
                        dalpha(k, static_cast<Eigen::Index>(x)) =
                            0.5 * (da(pair[k][0], pair[k][1]) + da(pair[k][1], pair[k][0]));
                }
                Pd.bottomRows(6) = dalpha;
                // Images: the α rows were filled only for solved columns; the μ
                // rows are already complete and transform consistently.
                fill_symmetry_images(Pd, orbits, [np](const Eigen::MatrixXd &, const Eigen::Matrix3d &R)
                                     { return HartreeFock::Freq::property_transform(R, static_cast<Eigen::Index>(np)); });
            }
            out.property_derivatives = std::move(Pd);
            return {};
        }

        // The analytic ROHF Hessian (docs/ROHF_ANALYTIC_HESSIAN.md): the
        // y-derivative of the ROHF gradient tr(h^x P) + ½ (μν|λσ)^x Γ − tr(S^x W),
        // W = Σσ Pσ Fσ Pσ, along C^y = C U^y with U^y = κ^y − ½ S^y_mo:
        //   H_xy = E^{xy}|_{P,W} + V_nn^{xy} + Σσ tr(F^x_σ dPσ^y) − tr(S^x W^y),
        //   dPσ = C (U nσ + nσ Uᵀ) Cᵀ,
        //   W^y = Σσ [dPσ Fσ Pσ + Pσ Fσ dPσ + Pσ (F^y_σ + Gσ[dP]) Pσ].
        // κ^y lives on the three nonredundant blocks and solves A κ = −½ b^y on
        // OrbitalHessian::rohf (A = ½ ∂²E), b^y the y-derivative of the orbital
        // gradient g_pq = Σσ 2 (nσ_q − nσ_p) F̃σ_pq in the frame C (1 − ½ S^y).
        // No orbital energies: ROHF orbitals do not diagonalize their spin Focks.
        std::expected<Eigen::MatrixXd, std::string> analytic_rohf_hessian(
            const HartreeFock::Calculator &calc, const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const SymmetryOrbits &orbits, const std::vector<std::size_t> &columns, AnalyticHessianExtras *extras)
        {
            const auto fail = [](const std::string &e) { return std::unexpected("analytic ROHF Hessian: " + e); };
            if (auto why = response_refusal(calc))
                return fail(*why);
            const auto &scf = calc._info._scf;
            const auto &mol = calc._molecule;
            const int nelec = mol.total_nuclear_charge() - mol.charge;
            const int n_open = static_cast<int>(mol.multiplicity) - 1;
            const int n_closed = (nelec - n_open) / 2, n_occ = n_closed + n_open;
            const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
            const int nmo = static_cast<int>(C.cols()), n_virt = nmo - n_occ;
            if (n_open < 0 || (nelec - n_open) % 2 != 0 || n_virt <= 0)
                return fail("invalid occupations or no virtual orbitals.");
            const HartreeFock::RotationBlock vo{n_occ, n_virt};
            const HartreeFock::RotationBlock oc{n_closed, n_open, vo.size()};
            const std::size_t ncoord = 3 * mol.natoms, ncol = columns.size();

            // α occupies closed and open, β closed; g_pq = Σσ (Nσ ∘ M_σ)_pq with
            // Nσ_pq = 2 (nσ_q − nσ_p).
            const Eigen::MatrixXd *Pao[2] = {&scf.alpha.density, &scf.beta.density};
            const Eigen::MatrixXd *Fao[2] = {&scf.alpha.fock, &scf.beta.fock};
            Eigen::VectorXd n[2] = {Eigen::VectorXd::Zero(nmo), Eigen::VectorXd::Zero(nmo)};
            n[0].head(n_occ).setOnes();
            n[1].head(n_closed).setOnes();
            Eigen::MatrixXd N[2], Fmo[2];
            for (int s = 0; s < 2; ++s)
            {
                N[s] = 2.0 * (n[s].transpose().replicate(nmo, 1) - n[s].replicate(1, nmo));
                Fmo[s] = C.transpose() * *Fao[s] * C;
            }
            const auto pack = [&](const Eigen::MatrixXd &g)
            {
                Eigen::VectorXd x(oc.end());
                x.head(vo.size()) = vo.pack(g.bottomLeftCorner(n_virt, n_occ));
                x.tail(oc.size()) = oc.pack(g.block(n_closed, 0, n_open, n_closed));
                return x;
            };
            const auto density = [&](const Eigen::MatrixXd &U, int s)
            {
                const Eigen::MatrixXd D = C * U * n[s].asDiagonal() * C.transpose();
                return Eigen::MatrixXd(D + D.transpose());
            };

            auto ao_atom = HartreeFock::Gradient::detail::build_ao_atom_map(calc);
            if (!ao_atom)
                return fail(ao_atom.error());
            auto d = spin_derivative_focks(calc, shell_pairs, *ao_atom, nullptr);
            if (!d)
                return fail(d.error());
            const std::vector<Eigen::MatrixXd> *F1[2] = {&d->F1, &d->F1b};

            // Right-hand sides: the response of the orthonormalization alone,
            // dPσ^S = −½ C (S^y nσ + nσ S^y) Cᵀ, in one batched pass.
            std::vector<Eigen::MatrixXd> Smo(ncol), dPS(2 * ncol);
            for (std::size_t c = 0; c < ncol; ++c)
            {
                Smo[c] = C.transpose() * d->S1[columns[c]] * C;
                for (int s = 0; s < 2; ++s)
                    dPS[2 * c + s] = density(-0.5 * Smo[c], s);
            }
            auto GS = response(calc, shell_pairs, dPS, true, nullptr);
            if (!GS)
                return fail(GS.error());
            Eigen::MatrixXd B(oc.end(), static_cast<Eigen::Index>(ncol));
            for (std::size_t c = 0; c < ncol; ++c)
            {
                Eigen::MatrixXd g = Eigen::MatrixXd::Zero(nmo, nmo);
                for (int s = 0; s < 2; ++s)
                {
                    const Eigen::MatrixXd M = C.transpose() * ((*F1[s])[columns[c]] + (*GS)[2 * c + s]) * C -
                                              0.5 * (Smo[c] * Fmo[s] + Fmo[s] * Smo[c]);
                    g += N[s].cwiseProduct(M);
                }
                B.col(static_cast<Eigen::Index>(c)) = -0.5 * pack(g);
            }
            auto X = solve_cphf_block(HartreeFock::Correlation::OrbitalHessian::rohf(
                                          calc, shell_pairs, C, *Fao[0], *Fao[1], n_closed, n_open),
                                      B);
            if (!X)
                return fail("CPHF: " + X.error());

            // The full response U^y = κ^y − ½ S^y, its densities and their G.
            std::vector<Eigen::MatrixXd> dP(2 * ncol);
            for (std::size_t c = 0; c < ncol; ++c)
            {
                const Eigen::VectorXd x = X->col(static_cast<Eigen::Index>(c));
                Eigen::MatrixXd U = vo.generator(x) - 0.5 * Smo[c];
                U.topLeftCorner(n_occ, n_occ) += oc.generator(x);
                for (int s = 0; s < 2; ++s)
                    dP[2 * c + s] = density(U, s);
            }
            auto Gd = response(calc, shell_pairs, dP, true, nullptr);
            if (!Gd)
                return fail(Gd.error());

            // Explicit terms at fixed Pσ and W (W built in the working basis
            // and lifted once, as compute_rohf_gradient), nuclear repulsion.
            const Eigen::MatrixXd W = *Pao[0] * *Fao[0] * *Pao[0] + *Pao[1] * *Fao[1] * *Pao[1];
            auto P_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, *Pao[0] + *Pao[1]);
            auto W_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W);
            auto Pa = HartreeFock::BasisFunctions::to_cartesian(calc._shells, *Pao[0]);
            auto Pb = HartreeFock::BasisFunctions::to_cartesian(calc._shells, *Pao[1]);
            if (!P_cart || !W_cart || !Pa || !Pb)
                return fail("the Cartesian lift failed.");
            Eigen::MatrixXd H = HartreeFock::ObaraSaika::_compute_1e_hessian(shell_pairs, mol, *ao_atom, *P_cart, *W_cart);
            H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *Pa, *Pb, 1.0,
                                                              calc._integral._tol_eri);
            if (!calc._shells._ecps.empty())
            {
                auto shell_atom = HartreeFock::Gradient::detail::build_shell_atom_map(calc);
                if (!shell_atom)
                    return fail(shell_atom.error());
                H += HartreeFock::ECP::_compute_ecp_hessian(calc._shells, *shell_atom, mol.natoms, *P_cart);
            }
            H += nuclear_repulsion_hessian(mol);

            // The response: rows x (F^x_σ, S^x), columns y.
            for (std::size_t c = 0; c < ncol; ++c)
            {
                Eigen::MatrixXd Wy = Eigen::MatrixXd::Zero(W.rows(), W.cols());
                for (int s = 0; s < 2; ++s)
                {
                    const Eigen::MatrixXd &P = *Pao[s], &F = *Fao[s], &D = dP[2 * c + s];
                    const Eigen::MatrixXd DFP = D * F * P;
                    Wy += DFP + DFP.transpose() + P * ((*F1[s])[columns[c]] + (*Gd)[2 * c + s]) * P;
                }
                const auto y = static_cast<Eigen::Index>(columns[c]);
                for (std::size_t x = 0; x < ncoord; ++x)
                    H(static_cast<Eigen::Index>(x), y) += d->F1[x].cwiseProduct(dP[2 * c]).sum() +
                                                          d->F1b[x].cwiseProduct(dP[2 * c + 1]).sum() -
                                                          d->S1[x].cwiseProduct(Wy).sum();
            }
            fill_symmetry_images(H, orbits, [](const Eigen::MatrixXd &D, const Eigen::Matrix3d &) { return D; });

            if (extras)
            {
                extras->asymmetry = (H - H.transpose()).cwiseAbs().maxCoeff();
                // IR by the nuclear route: ∂μ_k/∂y = Z_y δ − tr(P d_k^y) − tr(dP^y d_k).
                const std::size_t nb_cart = calc._shells.nbasis();
                auto dip = HartreeFock::ObaraSaika::_compute_multipole_matrices(shell_pairs, nb_cart);
                const auto dD = HartreeFock::ObaraSaika::_compute_dipole_first_derivatives(shell_pairs, nb_cart,
                                                                                           mol.natoms, *ao_atom);
                Eigen::MatrixXd Pd = Eigen::MatrixXd::Zero(HartreeFock::Freq::kDipoleProperties,
                                                           static_cast<Eigen::Index>(ncoord));
                for (std::size_t k = 0; k < 3; ++k)
                {
                    auto d_w = HartreeFock::BasisFunctions::to_working(calc._shells, dip.dipole[k]);
                    if (!d_w)
                        return fail(d_w.error());
                    for (std::size_t c = 0; c < ncol; ++c)
                    {
                        const std::size_t y = columns[c];
                        const double nuclear = y % 3 == k ? mol.nuclear_charge(y / 3) : 0.0;
                        Pd(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(y)) =
                            nuclear - P_cart->cwiseProduct(dD[k][y]).sum() -
                            (dP[2 * c] + dP[2 * c + 1]).cwiseProduct(*d_w).sum();
                    }
                }
                fill_symmetry_images(Pd, orbits, [](const Eigen::MatrixXd &, const Eigen::Matrix3d &R)
                                     { return Eigen::MatrixXd(R); });
                extras->property_derivatives = std::move(Pd);
                extras->dipole_interchange = -1.0; // no field route for ROHF (not computed)
            }
            return (0.5 * (H + H.transpose())).eval();
        }
    } // namespace

    std::expected<Eigen::MatrixXd, std::string> analytic_rhf_hessian(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        AnalyticHessianExtras *extras,
        const KSHessianTerms *ks)
    {
        // Response columns for the symmetry-unique atoms only (all of them
        // with symmetry off or C1).
        const SymmetryOrbits orbits = symmetry_orbits(calc);
        std::vector<std::size_t> columns;
        for (const std::size_t a : orbits.unique_atoms)
            for (std::size_t d = 0; d < 3; ++d)
                columns.push_back(3 * a + d);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                     std::format("response for {} of {} atoms symmetry-unique ({} CPHF columns)",
                                                 orbits.unique_atoms.size(), calc._molecule.natoms, columns.size()));
        if (calc._scf._scf == HartreeFock::SCFType::ROHF)
        {
            if (ks)
                return std::unexpected("analytic Hessian: ROHF is a Hartree-Fock reference.");
            return analytic_rohf_hessian(calc, shell_pairs, orbits, columns, extras);
        }
        auto resp = solve_nuclear_response(calc, shell_pairs, columns, ks);
        if (!resp)
            return std::unexpected(resp.error());
        const auto &scf = calc._info._scf;
        const auto &mol = calc._molecule;
        // RHF is one channel of the total density with occupation f = 2 per
        // orbital; UHF two spin channels with f = 1 (step 1.4). Every term below
        // is the RHF one with 4, 4, 2 → 2f, 2f, f, as PySCF's hessian/uhf.py.
        const bool uhf = scf.is_uhf;
        const int ns = uhf ? 2 : 1;
        const double f = uhf ? 1.0 : 2.0;
        const int nelec = mol.total_nuclear_charge() - mol.charge;
        const int mult = static_cast<int>(mol.multiplicity);
        const int nocc_s[2] = {uhf ? (nelec + mult - 1) / 2 : nelec / 2, (nelec - mult + 1) / 2};
        const Eigen::MatrixXd *Cs[2] = {&scf.alpha.mo_coefficients, &scf.beta.mo_coefficients};
        const Eigen::VectorXd *eps_s[2] = {&scf.alpha.mo_energies, &scf.beta.mo_energies};
        const std::vector<Eigen::MatrixXd> *F1s[2] = {&resp->F1, &resp->F1b};
        const std::vector<Eigen::MatrixXd> *Us[2] = {&resp->U, &resp->Ub};
        std::vector<Eigen::MatrixXd> Co(ns), Cv(ns);
        std::vector<Eigen::VectorXd> e_occ(ns);
        Eigen::MatrixXd W = Eigen::MatrixXd::Zero(Cs[0]->rows(), Cs[0]->rows());
        for (int sp = 0; sp < ns; ++sp)
        {
            const int no = nocc_s[sp], nv = static_cast<int>(Cs[sp]->cols()) - no;
            Co[sp] = Cs[sp]->leftCols(no);
            Cv[sp] = Cs[sp]->middleCols(no, nv);
            e_occ[sp] = eps_s[sp]->head(no);
            W += f * Co[sp] * e_occ[sp].asDiagonal() * Co[sp].transpose();
        }
        // RHF stores the total density in alpha.
        const Eigen::MatrixXd P = uhf ? Eigen::MatrixXd(scf.alpha.density + scf.beta.density) : scf.alpha.density;
        auto ao_atom = HartreeFock::Gradient::detail::build_ao_atom_map(calc);
        if (!ao_atom)
            return std::unexpected("analytic Hessian: " + ao_atom.error());
        const std::size_t ncoord = 3 * mol.natoms;

        // Explicit terms (Cartesian integrals against the lifted P and W) and
        // nuclear repulsion.
        auto P_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, P);
        auto W_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W);
        if (!P_cart || !W_cart)
            return std::unexpected("analytic Hessian: " + (P_cart ? W_cart.error() : P_cart.error()));
        Eigen::MatrixXd H = HartreeFock::ObaraSaika::_compute_1e_hessian(shell_pairs, mol, *ao_atom, *P_cart, *W_cart);
        if (uhf)
        {
            auto Pa = HartreeFock::BasisFunctions::to_cartesian(calc._shells, scf.alpha.density);
            auto Pb = HartreeFock::BasisFunctions::to_cartesian(calc._shells, scf.beta.density);
            if (!Pa || !Pb)
                return std::unexpected("analytic Hessian: " + (Pa ? Pb.error() : Pa.error()));
            H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *Pa, *Pb,
                                                              ks ? ks->exact_exchange : 1.0, calc._integral._tol_eri);
            if (ks)
                H += ks->xc_hessian;
            if (ks && ks->short_range_exchange != 0.0)
                H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *Pa, *Pb,
                                                                  ks->short_range_exchange, calc._integral._tol_eri,
                                                                  HartreeFock::ERIKernel::ShortRange, ks->omega);
        }
        else if (ks)
        {
            H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *P_cart,
                                                              ks->exact_exchange, calc._integral._tol_eri) +
                 ks->xc_hessian;
            if (ks->short_range_exchange != 0.0)
                H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *P_cart,
                                                                  ks->short_range_exchange, calc._integral._tol_eri,
                                                                  HartreeFock::ERIKernel::ShortRange, ks->omega);
        }
        else
        {
            auto H2 = eri_hessian(calc, shell_pairs, *ao_atom, P, *P_cart);
            if (!H2)
                return std::unexpected("analytic Hessian: " + H2.error());
            H += *H2;
        }
        if (!calc._shells._ecps.empty())
        {
            auto shell_atom = HartreeFock::Gradient::detail::build_shell_atom_map(calc);
            if (!shell_atom)
                return std::unexpected("analytic Hessian: " + shell_atom.error());
            H += HartreeFock::ECP::_compute_ecp_hessian(calc._shells, *shell_atom, mol.natoms, *P_cart);
        }
        H += nuclear_repulsion_hessian(mol);

        // Per solved column and spin (index ns·c + s): D1 = C U_full C_oᵀ, its
        // ε-weighted form, the first-order density dP = f (D1 + D1ᵀ), and S^y_oo.
        const std::size_t ncol = resp->columns.size();
        std::vector<Eigen::MatrixXd> D1(ns * ncol), D1e(ns * ncol), dP(ns * ncol), Soo(ns * ncol);
        for (std::size_t c = 0; c < ncol; ++c)
        {
            for (int sp = 0; sp < ns; ++sp)
            {
                const std::size_t k = ns * c + sp;
                Soo[k] = Co[sp].transpose() * resp->S1[resp->columns[c]] * Co[sp];
                const Eigen::MatrixXd CU = Cv[sp] * (*Us[sp])[c] - 0.5 * Co[sp] * Soo[k]; // C U_full, nao × nocc
                D1[k] = CU * Co[sp].transpose();
                D1e[k] = CU * e_occ[sp].asDiagonal() * Co[sp].transpose();
                dP[k] = f * (D1[k] + D1[k].transpose());
            }
        }
        // G(dP): RHF J − ½K of the total; UHF, per spin, J[dPα + dPβ] − K[dPσ]; KS
        // with cK and f_xc.
        auto Gd = response(calc, shell_pairs, dP, uhf, ks);
        if (!Gd)
            return std::unexpected("analytic Hessian: " + Gd.error());

        // The response, as hess_elec: rows x (S^x, F^x), columns y (the response).
        for (int sp = 0; sp < ns; ++sp)
        {
            const int no = nocc_s[sp];
            const Eigen::MatrixXd esum = e_occ[sp].replicate(1, no) + e_occ[sp].transpose().replicate(no, 1);
            std::vector<Eigen::MatrixXd> Sxoo(ncoord);
            for (std::size_t x = 0; x < ncoord; ++x)
                Sxoo[x] = Co[sp].transpose() * resp->S1[x] * Co[sp];
            for (std::size_t c = 0; c < ncol; ++c)
            {
                const std::size_t y = resp->columns[c], k = ns * c + sp;
                const Eigen::MatrixXd e1 = Co[sp].transpose() * ((*F1s[sp])[y] + (*Gd)[k]) * Co[sp] -
                                           0.5 * Soo[k].cwiseProduct(esum);
                for (std::size_t x = 0; x < ncoord; ++x)
                    H(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) +=
                        2.0 * f * (*F1s[sp])[x].cwiseProduct(D1[k]).sum() -
                        2.0 * f * resp->S1[x].cwiseProduct(D1e[k]).sum() - f * Sxoo[x].cwiseProduct(e1).sum();
            }
        }
        // Every term is covariant, so the assembled (not yet symmetric) H
        // obeys H = D_R H D_Rᵀ column by column: the images' columns follow.
        fill_symmetry_images(H, orbits, [](const Eigen::MatrixXd &D, const Eigen::Matrix3d &) { return D; });

        if (extras)
        {
            extras->asymmetry = (H - H.transpose()).cwiseAbs().maxCoeff();
            // IR for RHF, UHF, RKS and UKS; Raman RHF only (UHF and KS Raman are refused).
            if (ks && extras->raman)
                return std::unexpected("analytic Hessian: KS Raman activities are not implemented");
            auto props = property_derivatives(calc, shell_pairs, orbits, *resp, *P_cart, dP, *Gd, *ao_atom,
                                              extras->raman, *extras, ks);
            if (!props)
                return std::unexpected(props.error());
        }
        return (0.5 * (H + H.transpose())).eval();
    }

    std::expected<HessianResult, std::string> compute_analytic_hessian(HartreeFock::Calculator &calc)
    {
        if (auto why = analytic_hessian_refusal(calc))
            return std::unexpected("hessian analytic: " + *why + "; use hessian numerical.");
        AnalyticHessianExtras extras;
        extras.raman = calc._output._raman;
        auto H = analytic_rhf_hessian(calc, build_shellpairs(calc._shells), &extras);
        if (!H)
            return std::unexpected(H.error());
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                     std::format("max |H - H^T| before symmetrizing {:.3e} Ha/Bohr^2", extras.asymmetry));
        if (extras.dipole_interchange >= 0.0) // ROHF has the nuclear route only
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                         std::format("dipole derivatives, nuclear vs field response: max diff {:.3e} a.u.",
                                                     extras.dipole_interchange));
        if (extras.raman)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                         std::format("polarizability derivatives: max |d alpha_ab - d alpha_ba| {:.3e} a.u.",
                                                     extras.alpha_asymmetry));
        HessianResult result;
        result.hessian = std::move(*H);
        result.property_derivatives = std::move(extras.property_derivatives);
        vibrational_analysis(result, calc);
        vibrational_intensities(result, calc);
        return result;
    }

    std::expected<HessianResult, std::string> compute_selected_hessian(HartreeFock::Calculator &calc,
                                                                      const std::string &label)
    {
        using HessianMethod = HartreeFock::OptionsGeometry::HessianMethod;
        const HessianMethod method = calc._geometry._hessian;
        const auto refusal = analytic_hessian_refusal(calc);
        const bool analytic = method == HessianMethod::Analytic || (method == HessianMethod::Auto && !refusal);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, label,
                                     analytic ? "Computing analytic Hessian"
                                              : "Computing semi-numerical Hessian (analytic gradients)");
        if (method == HessianMethod::Auto && refusal)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, label,
                                         "hessian auto: semi-numerical, since " + *refusal);
        return analytic ? compute_analytic_hessian(calc) : compute_hessian(calc);
    }
}
