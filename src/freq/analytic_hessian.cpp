#include "freq/analytic_hessian.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "dft/response_gmres.h"
#include "gradient/two_electron_gradient.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "post_hf/orbital_hessian.h"
#include "scf/scf.h"

namespace HartreeFock::Freq
{
    namespace
    {
        using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    } // namespace

    std::expected<NuclearResponse, std::string> solve_nuclear_response(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        const auto &scf = calc._info._scf;
        if (!calc._info._is_converged)
            return std::unexpected("analytic Hessian: the SCF did not converge.");
        if (calc._scf._scf != HartreeFock::SCFType::RHF || scf.is_uhf)
            return std::unexpected("analytic Hessian: RHF only (UHF and ROHF are not implemented).");
        if (calc.working_nbasis() != calc._shells.nbasis())
            return std::unexpected("analytic Hessian: Cartesian basis only (spherical is not implemented).");
        if (calc._scf._ri_jk)
            return std::unexpected("analytic Hessian: RI-JK is not implemented.");
        if (!calc._shells._ecps.empty())
            return std::unexpected("analytic Hessian: ECPs are not implemented.");
        if (calc._solvation._model != HartreeFock::SolvationModel::None)
            return std::unexpected("analytic Hessian: PCM is not implemented.");

        const auto &mol = calc._molecule;
        const int n_electrons = mol.total_nuclear_charge() - mol.charge;
        if (n_electrons % 2 != 0)
            return std::unexpected("analytic Hessian: closed-shell reference required.");
        const int nocc = n_electrons / 2;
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
        const std::size_t nb = calc._shells.nbasis();
        const std::size_t ncoord = 3 * mol.natoms;

        // F^x = h^x + G^x[P] and S^x (steps 5 and 7).
        auto d1 = HartreeFock::ObaraSaika::_compute_1e_first_derivatives(shell_pairs, nb, mol, *ao_atom);
        auto Gx = HartreeFock::ObaraSaika::_compute_derivative_fock(shell_pairs, mol.natoms, *ao_atom, P, 1.0,
                                                                     calc._integral._tol_eri);
        NuclearResponse out;
        out.S1 = std::move(d1.S);
        out.F1.resize(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
            out.F1[x] = d1.h[x] + Gx[x];

        // The oo block's response, all coordinates in one batched pass:
        // G(C_o S^x_oo C_oᵀ).
        std::vector<Eigen::MatrixXd> Moo(ncoord);
        std::vector<HartreeFock::Integrals::FockChannel> channels(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
        {
            Moo[x] = Co * (Co.transpose() * out.S1[x] * Co) * Co.transpose();
            channels[x] = {&Moo[x], 1.0, &Moo[x], -0.5};
        }
        auto Goo = HartreeFock::SCF::fock_batch(calc, shell_pairs, channels);
        if (!Goo)
            return std::unexpected("analytic Hessian: " + Goo.error());

        // Right-hand sides, one column per coordinate:
        // −(F^x_ai − e_i S^x_ai) + 2 [C_vᵀ G(C_o S_oo C_oᵀ) C_o]_ai.
        const Eigen::Index n = static_cast<Eigen::Index>(nvir) * nocc;
        Eigen::MatrixXd B(n, static_cast<Eigen::Index>(ncoord));
        const Eigen::VectorXd e_occ = eps.head(nocc);
        for (std::size_t x = 0; x < ncoord; ++x)
        {
            const Eigen::MatrixXd s_vo = Cv.transpose() * out.S1[x] * Co;
            const RowMajor rhs = -(Cv.transpose() * out.F1[x] * Co - s_vo * e_occ.asDiagonal()) +
                                 2.0 * (Cv.transpose() * (*Goo)[x] * Co);
            B.col(static_cast<Eigen::Index>(x)) = Eigen::Map<const Eigen::VectorXd>(rhs.data(), n);
        }

        // All 3N columns through one block solve on the SCF's own operator.
        const auto hessian = HartreeFock::Correlation::OrbitalHessian::rhf(calc, shell_pairs, C, eps, nocc);
        const DFT::Response::BatchAction action =
            [&](const Eigen::MatrixXd &X) -> std::expected<Eigen::MatrixXd, std::string>
        {
            Eigen::MatrixXd Y = hessian.apply(X);
            if (!Y.allFinite())
                return std::unexpected("orbital Hessian action failed");
            return Y;
        };
        auto solve = DFT::Response::gmres_batch(action, B, hessian.diagonal(), 1e-10);
        if (!solve)
            return std::unexpected("analytic Hessian CPHF: " + solve.error());
        if (!solve->converged)
            return std::unexpected(std::format(
                "analytic Hessian CPHF: GMRES did not converge (iterations={}, residual={:.3e}).",
                *std::max_element(solve->iterations.begin(), solve->iterations.end()),
                *std::max_element(solve->residuals.begin(), solve->residuals.end())));
        out.batched_actions = solve->batched_actions;
        out.U.resize(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
            out.U[x] = Eigen::Map<const RowMajor>(solve->x.col(static_cast<Eigen::Index>(x)).data(), nvir, nocc);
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

    std::expected<Eigen::MatrixXd, std::string> analytic_rhf_hessian(
        const HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double *asymmetry)
    {
        auto resp = solve_nuclear_response(calc, shell_pairs);
        if (!resp)
            return std::unexpected(resp.error());
        const auto &scf = calc._info._scf;
        const auto &mol = calc._molecule;
        const int nocc = (mol.total_nuclear_charge() - mol.charge) / 2;
        const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
        const Eigen::VectorXd &eps = scf.alpha.mo_energies;
        const int nvir = static_cast<int>(C.cols()) - nocc;
        const Eigen::MatrixXd Co = C.leftCols(nocc), Cv = C.middleCols(nocc, nvir);
        const Eigen::VectorXd e_occ = eps.head(nocc);
        const Eigen::MatrixXd &P = scf.alpha.density;
        const Eigen::MatrixXd W = 2.0 * Co * e_occ.asDiagonal() * Co.transpose();
        auto ao_atom = HartreeFock::Gradient::detail::build_ao_atom_map(calc);
        if (!ao_atom)
            return std::unexpected("analytic Hessian: " + ao_atom.error());
        const std::size_t ncoord = 3 * mol.natoms;

        // Explicit terms and nuclear repulsion.
        Eigen::MatrixXd H = HartreeFock::ObaraSaika::_compute_1e_hessian(shell_pairs, mol, *ao_atom, P, W);
        H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, P, 1.0,
                                                           calc._integral._tol_eri);
        H += nuclear_repulsion_hessian(mol);

        // Per coordinate: D1 = C U_full C_oᵀ, its ε-weighted form, the first-order
        // density dP = 2 (D1 + D1ᵀ), and S^y_oo.
        std::vector<Eigen::MatrixXd> D1(ncoord), D1e(ncoord), dP(ncoord), Soo(ncoord);
        std::vector<HartreeFock::Integrals::FockChannel> channels(ncoord);
        for (std::size_t y = 0; y < ncoord; ++y)
        {
            Soo[y] = Co.transpose() * resp->S1[y] * Co;
            const Eigen::MatrixXd CU = Cv * resp->U[y] - 0.5 * Co * Soo[y]; // C U_full, nao × nocc
            D1[y] = CU * Co.transpose();
            D1e[y] = CU * e_occ.asDiagonal() * Co.transpose();
            dP[y] = 2.0 * (D1[y] + D1[y].transpose());
            channels[y] = {&dP[y], 1.0, &dP[y], -0.5};
        }
        auto Gd = HartreeFock::SCF::fock_batch(calc, shell_pairs, channels);
        if (!Gd)
            return std::unexpected("analytic Hessian: " + Gd.error());

        // The response, as hess_elec: rows x (S^x, F^x), columns y (the response).
        const Eigen::MatrixXd esum = e_occ.replicate(1, nocc) + e_occ.transpose().replicate(nocc, 1);
        for (std::size_t y = 0; y < ncoord; ++y)
        {
            const Eigen::MatrixXd e1 = Co.transpose() * (resp->F1[y] + (*Gd)[y]) * Co -
                                       0.5 * Soo[y].cwiseProduct(esum);
            for (std::size_t x = 0; x < ncoord; ++x)
            {
                const Eigen::MatrixXd Sxoo = Co.transpose() * resp->S1[x] * Co;
                H(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) +=
                    4.0 * resp->F1[x].cwiseProduct(D1[y]).sum() - 4.0 * resp->S1[x].cwiseProduct(D1e[y]).sum() -
                    2.0 * Sxoo.cwiseProduct(e1).sum();
            }
        }
        if (asymmetry)
            *asymmetry = (H - H.transpose()).cwiseAbs().maxCoeff();
        return (0.5 * (H + H.transpose())).eval();
    }

    std::expected<HessianResult, std::string> compute_analytic_hessian(HartreeFock::Calculator &calc)
    {
        if (calc._correlation != HartreeFock::PostHF::None)
            return std::unexpected("hessian analytic: SCF only (MP2 and CC frequencies are semi-numerical).");
        if (calc._output._raman)
            return std::unexpected("hessian analytic: raman needs the semi-numerical Hessian (hessian numerical).");
        double asymmetry = 0.0;
        auto H = analytic_rhf_hessian(calc, build_shellpairs(calc._shells), &asymmetry);
        if (!H)
            return std::unexpected(H.error());
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Analytic Hessian :",
                                     std::format("max |H - H^T| before symmetrizing {:.3e} Ha/Bohr^2", asymmetry));
        HessianResult result;
        result.hessian = std::move(*H);
        vibrational_analysis(result, calc);
        return result;
    }
}
