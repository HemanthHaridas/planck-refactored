#include "freq/analytic_hessian.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "dft/response_gmres.h"
#include "gradient/two_electron_gradient.h"
#include "integrals/os.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "basis/spherical.h"
#include "integrals/ecp.h"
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
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        std::vector<std::size_t> columns)
    {
        const auto &scf = calc._info._scf;
        if (!calc._info._is_converged)
            return std::unexpected("analytic Hessian: the SCF did not converge.");
        if (calc._scf._scf != HartreeFock::SCFType::RHF || scf.is_uhf)
            return std::unexpected("analytic Hessian: RHF only (UHF and ROHF are not implemented).");
        if (calc._scf._ri_jk)
            return std::unexpected("analytic Hessian: RI-JK is not implemented.");
        // ECP second derivatives need basis L + 2 within libecpint's limit.
        if (auto ecp = HartreeFock::ECP::describe_ecps(calc._shells, calc._molecule, 2); !ecp)
            return std::unexpected("analytic Hessian: " + ecp.error());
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
        if (columns.empty())
            for (std::size_t x = 0; x < ncoord; ++x)
                columns.push_back(x);
        const std::size_t ncol = columns.size();

        // F^x = h^x + G^x[P] and S^x (steps 5 and 7), from the Cartesian
        // integrals and taken to the working basis (step 11: the spherical
        // transform does not depend on the geometry, so it commutes with ∂_x).
        auto P_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, P);
        if (!P_cart)
            return std::unexpected("analytic Hessian: " + P_cart.error());
        auto d1 = HartreeFock::ObaraSaika::_compute_1e_first_derivatives(shell_pairs, nb, mol, *ao_atom);
        if (!calc._shells._ecps.empty())
        {
            auto shell_atom = HartreeFock::Gradient::detail::build_shell_atom_map(calc);
            if (!shell_atom)
                return std::unexpected("analytic Hessian: " + shell_atom.error());
            const auto dU = HartreeFock::ECP::_compute_ecp_first_derivatives(calc._shells, *shell_atom, mol.natoms);
            for (std::size_t x = 0; x < ncoord; ++x)
                d1.h[x] += dU[x];
        }
        auto Gx = HartreeFock::ObaraSaika::_compute_derivative_fock(shell_pairs, mol.natoms, *ao_atom, *P_cart, 1.0,
                                                                     calc._integral._tol_eri);
        NuclearResponse out;
        out.S1.resize(ncoord);
        out.F1.resize(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
        {
            auto S = HartreeFock::BasisFunctions::to_working(calc._shells, d1.S[x]);
            auto F = HartreeFock::BasisFunctions::to_working(calc._shells, d1.h[x] + Gx[x]);
            if (!S || !F)
                return std::unexpected("analytic Hessian: " + (S ? F.error() : S.error()));
            out.S1[x] = std::move(*S);
            out.F1[x] = std::move(*F);
        }

        // The oo block's response, all columns in one batched pass:
        // G(C_o S^x_oo C_oᵀ).
        std::vector<Eigen::MatrixXd> Moo(ncol);
        std::vector<HartreeFock::Integrals::FockChannel> channels(ncol);
        for (std::size_t c = 0; c < ncol; ++c)
        {
            Moo[c] = Co * (Co.transpose() * out.S1[columns[c]] * Co) * Co.transpose();
            channels[c] = {&Moo[c], 1.0, &Moo[c], -0.5};
        }
        auto Goo = HartreeFock::SCF::fock_batch(calc, shell_pairs, channels);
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
        out.columns = std::move(columns);
        out.U.resize(ncol);
        for (std::size_t c = 0; c < ncol; ++c)
            out.U[c] = Eigen::Map<const RowMajor>(solve->x.col(static_cast<Eigen::Index>(c)).data(), nvir, nocc);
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
        auto resp = solve_nuclear_response(calc, shell_pairs, columns);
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

        // Explicit terms (Cartesian integrals against the lifted P and W) and
        // nuclear repulsion.
        auto P_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, P);
        auto W_cart = HartreeFock::BasisFunctions::to_cartesian(calc._shells, W);
        if (!P_cart || !W_cart)
            return std::unexpected("analytic Hessian: " + (P_cart ? W_cart.error() : P_cart.error()));
        Eigen::MatrixXd H = HartreeFock::ObaraSaika::_compute_1e_hessian(shell_pairs, mol, *ao_atom, *P_cart, *W_cart);
        H += HartreeFock::ObaraSaika::_compute_eri_hessian(shell_pairs, mol.natoms, *ao_atom, *P_cart, 1.0,
                                                           calc._integral._tol_eri);
        if (!calc._shells._ecps.empty())
        {
            auto shell_atom = HartreeFock::Gradient::detail::build_shell_atom_map(calc);
            if (!shell_atom)
                return std::unexpected("analytic Hessian: " + shell_atom.error());
            H += HartreeFock::ECP::_compute_ecp_hessian(calc._shells, *shell_atom, mol.natoms, *P_cart);
        }
        H += nuclear_repulsion_hessian(mol);

        // Per solved column: D1 = C U_full C_oᵀ, its ε-weighted form, the
        // first-order density dP = 2 (D1 + D1ᵀ), and S^y_oo.
        const std::size_t ncol = resp->columns.size();
        std::vector<Eigen::MatrixXd> D1(ncol), D1e(ncol), dP(ncol), Soo(ncol);
        std::vector<HartreeFock::Integrals::FockChannel> channels(ncol);
        for (std::size_t c = 0; c < ncol; ++c)
        {
            Soo[c] = Co.transpose() * resp->S1[resp->columns[c]] * Co;
            const Eigen::MatrixXd CU = Cv * resp->U[c] - 0.5 * Co * Soo[c]; // C U_full, nao × nocc
            D1[c] = CU * Co.transpose();
            D1e[c] = CU * e_occ.asDiagonal() * Co.transpose();
            dP[c] = 2.0 * (D1[c] + D1[c].transpose());
            channels[c] = {&dP[c], 1.0, &dP[c], -0.5};
        }
        auto Gd = HartreeFock::SCF::fock_batch(calc, shell_pairs, channels);
        if (!Gd)
            return std::unexpected("analytic Hessian: " + Gd.error());

        // The response, as hess_elec: rows x (S^x, F^x), columns y (the response).
        const Eigen::MatrixXd esum = e_occ.replicate(1, nocc) + e_occ.transpose().replicate(nocc, 1);
        std::vector<Eigen::MatrixXd> Sxoo(ncoord);
        for (std::size_t x = 0; x < ncoord; ++x)
            Sxoo[x] = Co.transpose() * resp->S1[x] * Co;
        for (std::size_t c = 0; c < ncol; ++c)
        {
            const std::size_t y = resp->columns[c];
            const Eigen::MatrixXd e1 = Co.transpose() * (resp->F1[y] + (*Gd)[c]) * Co -
                                       0.5 * Soo[c].cwiseProduct(esum);
            for (std::size_t x = 0; x < ncoord; ++x)
                H(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) +=
                    4.0 * resp->F1[x].cwiseProduct(D1[c]).sum() - 4.0 * resp->S1[x].cwiseProduct(D1e[c]).sum() -
                    2.0 * Sxoo[x].cwiseProduct(e1).sum();
        }
        // Every term is covariant, so the assembled (not yet symmetric) H
        // obeys H = D_R H D_Rᵀ column by column: the images' columns follow.
        fill_symmetry_images(H, orbits, [](const Eigen::MatrixXd &D, const Eigen::Matrix3d &) { return D; });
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
