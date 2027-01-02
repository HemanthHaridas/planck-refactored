#include "stability.h"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>

#include "io/logging.h"
#include "base/rotation_block.h"
#include "post_hf/integrals.h"
#include "post_hf/orbital_hessian.h"
#include "scf/fock_build.h"
#include "scf/orbital_rotation.h"
#include "scf/scf.h"

namespace HartreeFock::SCF
{
    namespace
    {
        // MO integral blocks for the operator the SCF actually solved: fitted
        // under scf_ri_jk (from the RI 3-center factors, no nb^4 AO tensor),
        // exact otherwise. transform_eri_ri has transform_eri's layout, so the
        // matrix assembly below is the same either way.
        struct MOBlocks
        {
            HartreeFock::Calculator &calculator;
            std::vector<double> eri_local;
            const std::vector<double> *eri = nullptr;
            std::size_t nb = 0;

            MOBlocks(HartreeFock::Calculator &calc,
                     const std::vector<HartreeFock::ShellPair> &shell_pairs)
                : calculator(calc), nb(calc.working_nbasis())
            {
                if (!calc._scf._ri_jk)
                    eri = &HartreeFock::Correlation::ensure_eri(
                        calc, shell_pairs, eri_local, "Stability :");
            }

            std::expected<std::vector<double>, std::string> operator()(
                const Eigen::MatrixXd &C1, const Eigen::MatrixXd &C2,
                const Eigen::MatrixXd &C3, const Eigen::MatrixXd &C4)
            {
                if (eri == nullptr)
                    return HartreeFock::Correlation::transform_eri_ri(calculator, C1, C2, C3, C4);
                return HartreeFock::Correlation::transform_eri(*eri, nb, C1, C2, C3, C4);
            }
        };

        // ── Index helpers ──────────────────────────────────────────────────────
        //
        // All MO-basis ERI tensors below are stored row-major in the order in which
        // they were transformed; these helpers turn (a,i,b,j)-style indices into
        // the corresponding flat offset.

        std::size_t ix4(int a, int b, int c, int d, int Nb, int Nc, int Nd)
        {
            return ((static_cast<std::size_t>(a) * Nb + b) * Nc + c) * Nd + d;
        }

        // Flatten the (a,i) compound index of the response space.
        int flat_ai(int a, int i, int n_occ)
        {
            return a * n_occ + i;
        }

        // Total number of electrons minus charge.
        int total_electrons(const HartreeFock::Calculator &calc)
        {
            // Z - n_core on ECP atoms (docs/DEF2_ECP.md step 2).
            return calc._molecule.total_nuclear_charge() - calc._molecule.charge;
        }

        // ── Closed-shell singlet/triplet response matrices ─────────────────────
        //
        // Build `A ± B` for either singlet (real) or triplet (spin-flip) channels
        // in the canonical RHF MO basis.
        //
        // Notation (i,j: doubly occupied; a,b: virtual; ε: canonical RHF energies):
        //
        //   A^S_{ai,bj} =  (ε_a − ε_i) δ_{ab}δ_{ij} + 2(ai|bj) − (ab|ij)
        //   B^S_{ai,bj} =  2(ai|bj) − (aj|ib)
        //
        //   A^T_{ai,bj} =  (ε_a − ε_i) δ_{ab}δ_{ij} − (ab|ij)
        //   B^T_{ai,bj} = −(aj|ib)
        //
        // Three standard checks (Seeger-Pople 1977; Bauernschmitt-Ahlrichs 1996):
        //   • internal real     →  lowest eig of (A^S + B^S)  — another real RHF
        //   • internal complex  →  lowest eig of (A^S − B^S)  — complex orbitals
        //   • external triplet  →  lowest eig of (A^T + B^T)  — real RHF→UHF
        //
        // The triplet channel used to be A^T − B^T, which is algebraically the
        // complex test (A^S − B^S) again, so it reported stretched H2/STO-3G
        // stable (+0.0535) where A^T + B^T is −0.511 (PySCF rhf_external
        // −0.5109): the same A − B / A + B mix-up the UHF channel had.
        enum class RHFChannel
        {
            SingletAplusB,  // internal, real    — RHF → another RHF
            SingletAminusB, // internal, complex — RHF → complex orbital RHF
            TripletAplusB,  // external, triplet — real RHF → UHF
        };

        // Build a closed-shell response matrix in MO basis, reusing the
        // (ai|bj) and (ab|ij) tensors already required by the CPHF code.
        Eigen::MatrixXd build_closed_shell_response(
            RHFChannel channel,
            const Eigen::VectorXd &eps,
            int n_occ, int n_virt,
            const std::vector<double> &mo_ai_bj, // [n_virt × n_occ × n_virt × n_occ]
            const std::vector<double> &mo_ab_ij) // [n_virt × n_virt × n_occ × n_occ]
        {
            const int nov = n_virt * n_occ;
            Eigen::MatrixXd M = Eigen::MatrixXd::Zero(nov, nov);

            for (int a = 0; a < n_virt; ++a)
                for (int i = 0; i < n_occ; ++i)
                {
                    const int ai = flat_ai(a, i, n_occ);
                    for (int b = 0; b < n_virt; ++b)
                        for (int j = 0; j < n_occ; ++j)
                        {
                            const int bj = flat_ai(b, j, n_occ);
                            const double ai_bj = mo_ai_bj[ix4(a, i, b, j, n_occ, n_virt, n_occ)];
                            const double ab_ij = mo_ab_ij[ix4(a, b, i, j, n_virt, n_occ, n_occ)];
                            const double aj_bi = mo_ai_bj[ix4(a, j, b, i, n_occ, n_virt, n_occ)];

                            double val = 0.0;
                            if (a == b && i == j)
                                val += eps(n_occ + a) - eps(i);

                            switch (channel)
                            {
                            case RHFChannel::SingletAplusB:
                                // (A^S + B^S) = εδ + 4(ai|bj) − (ab|ij) − (aj|ib)
                                val += 4.0 * ai_bj - ab_ij - aj_bi;
                                break;
                            case RHFChannel::SingletAminusB:
                                // (A^S − B^S) = εδ − (ab|ij) + (aj|ib):
                                // stability against complex orbital rotations.
                                val += -ab_ij + aj_bi;
                                break;
                            case RHFChannel::TripletAplusB:
                                // (A^T + B^T) = εδ − (ab|ij) − (aj|ib)
                                val += -ab_ij - aj_bi;
                                break;
                            }
                            M(ai, bj) = val;
                        }
                }

            // Symmetrize defensively. The closed-form expression is symmetric in
            // (ai)↔(bj), but rounding in the AO→MO transform can leave a residual
            // antisymmetric component of order machine epsilon.
            return 0.5 * (M + M.transpose());
        }

        // Lowest eigenvalue + eigenvector of a real symmetric matrix.
        struct LowestEig
        {
            double value;
            Eigen::VectorXd vector;
        };

        std::expected<LowestEig, std::string> lowest_symmetric_eig(
            const Eigen::MatrixXd &M)
        {
            if (M.rows() != M.cols())
                return std::unexpected("lowest_symmetric_eig: non-square matrix.");
            if (M.rows() == 0)
                return std::unexpected("lowest_symmetric_eig: empty matrix.");

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M);
            if (es.info() != Eigen::Success)
                return std::unexpected("lowest_symmetric_eig: diagonalization failed.");

            return LowestEig{es.eigenvalues()(0), es.eigenvectors().col(0)};
        }

        // Reshape an (a,i)-flattened eigenvector into the natural [n_virt × n_occ]
        // layout used by the orbital rotation step.
        Eigen::MatrixXd reshape_mode(
            const Eigen::VectorXd &v, int n_virt, int n_occ)
        {
            return Eigen::Map<const Eigen::MatrixXd>(v.data(), n_occ, n_virt).transpose();
        }

        // ── Orbital rotation by an unstable mode ───────────────────────────────
        //
        // Given a virt×occ rotation amplitude `kappa_vo`, build the orthogonal
        // generator
        //
        //     K = [ 0           -kappa_vo^T ]
        //         [ kappa_vo     0          ]
        //
        // (in the [occ | virt] partition of the MO basis) and return the
        // unitary `U = exp(K)` shaped [nb × nb], with all non-(occ,virt)
        // diagonal blocks left as identity.
        //
        // Rather than computing matrix exponentials directly, we use the SVD
        // identity for an off-diagonal antisymmetric matrix:
        //
        //     R = U_R · diag(σ) · V_R^T          (kappa_vo = R)
        //
        // gives
        //
        //     exp(K)_oo = V_R · diag(cos σ) · V_R^T
        //     exp(K)_ov = -V_R · diag(sin σ) · U_R^T
        //     exp(K)_vo =  U_R · diag(sin σ) · V_R^T
        //     exp(K)_vv = U_R · diag(cos σ) · U_R^T
        //
        // This is exact and unitary to machine precision regardless of step size.
        Eigen::MatrixXd build_rotation_matrix(
            const Eigen::MatrixXd &kappa_vo, // [n_virt × n_occ]
            int n_occ, int n_virt)
        {
            const int nb = n_occ + n_virt;
            Eigen::MatrixXd U = Eigen::MatrixXd::Identity(nb, nb);

            if (kappa_vo.size() == 0)
                return U;

            Eigen::JacobiSVD<Eigen::MatrixXd> svd(
                kappa_vo, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const Eigen::MatrixXd &Ur = svd.matrixU(); // [n_virt × r]
            const Eigen::MatrixXd &Vr = svd.matrixV(); // [n_occ × r]
            const Eigen::VectorXd sigma = svd.singularValues();
            const int r = static_cast<int>(sigma.size());

            Eigen::ArrayXd cos_s(r), sin_s(r);
            for (int k = 0; k < r; ++k)
            {
                cos_s(k) = std::cos(sigma(k));
                sin_s(k) = std::sin(sigma(k));
            }

            // occ-occ block: I_occ + V_r (cos σ - 1) V_r^T
            U.topLeftCorner(n_occ, n_occ).noalias() +=
                Vr * (cos_s - 1.0).matrix().asDiagonal() * Vr.transpose();

            // virt-virt block: I_virt + U_r (cos σ - 1) U_r^T
            U.bottomRightCorner(n_virt, n_virt).noalias() +=
                Ur * (cos_s - 1.0).matrix().asDiagonal() * Ur.transpose();

            // occ-virt block: -V_r sin σ U_r^T
            U.topRightCorner(n_occ, n_virt).noalias() =
                -Vr * sin_s.matrix().asDiagonal() * Ur.transpose();

            // virt-occ block: U_r sin σ V_r^T
            U.bottomLeftCorner(n_virt, n_occ).noalias() =
                Ur * sin_s.matrix().asDiagonal() * Vr.transpose();

            return U;
        }

        // Reset SCF state on the calculator so it can be re-run from the
        // density we just seeded. The SCF entry points pick up
        // calculator._info._scf.alpha.density (and beta.density for UHF)
        // when the guess is ReadDensity, so we flip the guess into that mode
        // and clear the converged flags.
        // Rotation angle along a normalized unstable mode. For deeply unstable
        // modes (λ ≲ −1e-2) step_scale (typically 0.05 rad) is too small to
        // leave the saddle's basin, and the SCF slides back to it; use π/4.
        double follow_step(const StabilityChannel &channel, double step_scale)
        {
            constexpr double pi_over_4 = 0.7853981633974483;
            return channel.lowest_eigenvalue < -1e-2 ? std::max(step_scale, pi_over_4) : step_scale;
        }

        void reset_for_rerun(HartreeFock::Calculator &calculator)
        {
            calculator._info._is_converged = false;
            calculator._info._delta_energy = 0.0;
            calculator._info._delta_density_max = 0.0;
            calculator._info._delta_density_rms = 0.0;
            calculator._scf._guess = HartreeFock::SCFGuess::ReadDensity;
        }
        // Matrix-free batched Davidson for the lowest eigenpair of a real
        // symmetric orbital Hessian operator. Avoids O(N^4) ERI materialization
        // and O(N^6) dense eigensolves while preserving exact lowest root.
        template <typename ApplyBatch>
        std::expected<LowestEig, std::string> davidson_lowest_root(
            int dim,
            const Eigen::VectorXd &diag,
            ApplyBatch &&apply_batch,
            double residual_tol = 1e-8,
            int max_iter = 80,
            int max_subspace = 48)
        {
            if (dim <= 0 || diag.size() != dim)
                return std::unexpected("davidson_lowest_root: invalid dimension");
            const int init_m = std::min(dim, 4);
            const int sub_lim = std::min(dim, std::max(init_m + 4, max_subspace));

            std::vector<int> order(static_cast<std::size_t>(dim));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return diag(a) < diag(b); });

            Eigen::MatrixXd V = Eigen::MatrixXd::Zero(dim, init_m);
            for (int c = 0; c < init_m; ++c)
                V(order[static_cast<std::size_t>(c)], c) = 1.0;

            Eigen::MatrixXd AV(dim, 0);
            double best_val = 0.0;
            Eigen::VectorXd best_vec = V.col(0);

            for (int iter = 0; iter < max_iter; ++iter)
            {
                const int m = static_cast<int>(V.cols());
                const int have = static_cast<int>(AV.cols());
                if (m > have)
                {
                    Eigen::MatrixXd block_av = apply_batch(V.middleCols(have, m - have));
                    if (!block_av.allFinite())
                        return std::unexpected("davidson_lowest_root: Hessian action returned non-finite values");
                    AV.conservativeResize(Eigen::NoChange, m);
                    AV.middleCols(have, m - have) = std::move(block_av);
                }

                Eigen::MatrixXd H = V.transpose() * AV;
                H = 0.5 * (H + H.transpose());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
                if (es.info() != Eigen::Success)
                    return std::unexpected("davidson_lowest_root: subspace diagonalization failed");

                best_val = es.eigenvalues()(0);
                const Eigen::VectorXd y = es.eigenvectors().col(0);
                best_vec = V * y;
                Eigen::VectorXd r = AV * y - best_val * best_vec;
                const double rnorm = r.norm();
                if (rnorm <= residual_tol || m == dim)
                {
                    if (best_vec.norm() > 0.0)
                        best_vec.normalize();
                    return LowestEig{best_val, best_vec};
                }

                // Preconditioned correction vector (diagonal shift).
                for (int i = 0; i < dim; ++i)
                {
                    double denom = best_val - diag(i);
                    if (std::abs(denom) < 1e-10)
                        denom = (denom >= 0.0) ? 1e-10 : -1e-10;
                    r(i) /= denom;
                }
                // Two-pass Gram-Schmidt against V.
                for (int pass = 0; pass < 2; ++pass)
                    for (int c = 0; c < m; ++c)
                        r -= V.col(c).dot(r) * V.col(c);
                const double cnorm = r.norm();
                if (cnorm <= 1e-12)
                {
                    if (best_vec.norm() > 0.0)
                        best_vec.normalize();
                    return LowestEig{best_val, best_vec};
                }
                r /= cnorm;

                if (m >= sub_lim)
                {
                    // Restart keeping lowest 2 Ritz vectors + new correction.
                    const int keep = std::min(2, m);
                    Eigen::MatrixXd V_new(dim, keep + 1);
                    Eigen::MatrixXd AV_new(dim, keep);
                    V_new.leftCols(keep) = V * es.eigenvectors().leftCols(keep);
                    AV_new = AV * es.eigenvectors().leftCols(keep);
                    V_new.col(keep) = r;
                    V = std::move(V_new);
                    AV = std::move(AV_new);
                }
                else
                {
                    V.conservativeResize(Eigen::NoChange, m + 1);
                    V.col(m) = r;
                }
            }
            if (best_vec.norm() > 0.0)
                best_vec.normalize();
            return LowestEig{best_val, best_vec};
        }

        // Batched RHF triplet (A + B) action:
        //   (T x)_ai = (eps_a - eps_i) x_ai - [Cv^T K(D + D^T) Co]_ai
        // where D = Cv x Co^T.
        Eigen::MatrixXd apply_rhf_triplet_batch(
            const HartreeFock::Calculator &calc,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const Eigen::MatrixXd &C_occ,
            const Eigen::MatrixXd &C_virt,
            const Eigen::VectorXd &diag,
            const Eigen::MatrixXd &X)
        {
            const int n_occ = static_cast<int>(C_occ.cols());
            const int n_virt = static_cast<int>(C_virt.cols());
            const Eigen::Index k = X.cols();
            std::vector<Eigen::MatrixXd> Ds(static_cast<std::size_t>(k));
            std::vector<HartreeFock::Integrals::FockChannel> channels(static_cast<std::size_t>(k));
            for (Eigen::Index c = 0; c < k; ++c)
            {
                const Eigen::MatrixXd xmat = reshape_mode(X.col(c), n_virt, n_occ);
                const Eigen::MatrixXd D = C_virt * xmat * C_occ.transpose();
                Ds[static_cast<std::size_t>(c)] = D + D.transpose();
                channels[static_cast<std::size_t>(c)] = {nullptr, 0.0, &Ds[static_cast<std::size_t>(c)], -1.0};
            }
            auto Ks = HartreeFock::SCF::fock_batch(calc, shell_pairs, channels);
            if (!Ks)
                return Eigen::MatrixXd::Constant(X.rows(), k, std::numeric_limits<double>::quiet_NaN());
            Eigen::MatrixXd Y(X.rows(), k);
            for (Eigen::Index c = 0; c < k; ++c)
            {
                const Eigen::MatrixXd K_vo = C_virt.transpose() * (*Ks)[static_cast<std::size_t>(c)] * C_occ;
                Eigen::VectorXd col = diag.cwiseProduct(X.col(c));
                for (int a = 0; a < n_virt; ++a)
                    for (int i = 0; i < n_occ; ++i)
                        col(flat_ai(a, i, n_occ)) += K_vo(a, i);
                Y.col(c) = col;
            }
            return Y;
        }

        // Empirical crossover: below ~1000 rotations, in-memory ERI + dense
        // eigensolve beats direct Fock Davidson; above 1000 (or for ROHF,
        // where materialization costs `nov` Fock builds), matrix-free batched
        // Davidson wins in both time and memory.
        constexpr int kDenseStabilityMaxDim = 1000;
        constexpr int kDenseRohfStabilityMaxDim = 32;
    } // namespace

    // ─────────────────────────────────────────────────────────────────────────
    // RHF stability
    // ─────────────────────────────────────────────────────────────────────────
    std::expected<StabilityReport, std::string> analyze_rhf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol)
    {
        if (!calculator._info._is_converged)
            return std::unexpected("analyze_rhf_stability: SCF not converged.");
        if (calculator._scf._scf != HartreeFock::SCFType::RHF || calculator._info._scf.is_uhf)
            return std::unexpected("analyze_rhf_stability: RHF reference required.");

        const int n_electrons = total_electrons(calculator);
        if (n_electrons <= 0 || n_electrons % 2 != 0)
            return std::unexpected("analyze_rhf_stability: closed-shell reference required.");

        const std::size_t nb = calculator.working_nbasis();
        const int n_occ = n_electrons / 2;
        const int n_virt = static_cast<int>(nb) - n_occ;
        if (n_occ <= 0 || n_virt <= 0)
            return std::unexpected("analyze_rhf_stability: no occupied or virtual orbitals.");

        const Eigen::MatrixXd &C = calculator._info._scf.alpha.mo_coefficients;
        const Eigen::VectorXd &eps = calculator._info._scf.alpha.mo_energies;
        const int nov = n_occ * n_virt;

        if (nov > kDenseStabilityMaxDim)
        {
            const auto hessian = HartreeFock::Correlation::OrbitalHessian::rhf(
                calculator, shell_pairs, C, eps, n_occ);
            const Eigen::VectorXd &diag = hessian.diagonal();
            const Eigen::MatrixXd C_occ = C.leftCols(n_occ);
            const Eigen::MatrixXd C_virt = C.middleCols(n_occ, n_virt);
            const Eigen::MatrixXd empty(nov, 0);

            StabilityReport report;
            report.channels.reserve(3);

            auto e_ab = davidson_lowest_root(
                nov, diag, [&](const Eigen::MatrixXd &X) { return hessian.apply(X); });
            if (!e_ab)
                return std::unexpected("analyze_rhf_stability (RHF->RHF): " + e_ab.error());

            auto e_amb = davidson_lowest_root(
                nov, diag, [&](const Eigen::MatrixXd &X) { return hessian.apply_pair(empty, X).second; });
            if (!e_amb)
                return std::unexpected("analyze_rhf_stability (complex): " + e_amb.error());

            auto e_trip = davidson_lowest_root(
                nov, diag, [&](const Eigen::MatrixXd &X)
                { return apply_rhf_triplet_batch(calculator, shell_pairs, C_occ, C_virt, diag, X); });
            if (!e_trip)
                return std::unexpected("analyze_rhf_stability (triplet): " + e_trip.error());

            const std::pair<const char *, LowestEig *> items[3] = {
                {"RHF -> RHF (real, internal)", &(*e_ab)},
                {"RHF -> complex RHF (internal)", &(*e_amb)},
                {"RHF -> UHF (triplet, external)", &(*e_trip)},
            };
            for (const auto &[label, eig] : items)
            {
                StabilityChannel sc;
                sc.label = label;
                sc.lowest_eigenvalue = eig->value;
                sc.is_unstable = eig->value < -tol;
                sc.lowest_mode = reshape_mode(eig->vector, n_virt, n_occ);
                if (sc.is_unstable)
                    report.any_unstable = true;
                report.channels.push_back(std::move(sc));
            }
            return report;
        }

        // Two MO blocks shared across the three channels (fitted under scf_ri_jk).
        MOBlocks mo(calculator, shell_pairs);

        const Eigen::MatrixXd C_occ = C.leftCols(n_occ);
        const Eigen::MatrixXd C_virt = C.middleCols(n_occ, n_virt);

        auto mo_ai_bj_r = mo(C_virt, C_occ, C_virt, C_occ);
        auto mo_ab_ij_r = mo(C_virt, C_virt, C_occ, C_occ);
        if (!mo_ai_bj_r || !mo_ab_ij_r)
            return std::unexpected("analyze_rhf_stability: " +
                                   (!mo_ai_bj_r ? mo_ai_bj_r.error() : mo_ab_ij_r.error()));
        const std::vector<double> &mo_ai_bj = *mo_ai_bj_r;
        const std::vector<double> &mo_ab_ij = *mo_ab_ij_r;

        StabilityReport report;
        report.channels.reserve(3);

        const struct
        {
            RHFChannel ch;
            const char *label;
        } channels[3] = {
            {RHFChannel::SingletAplusB, "RHF -> RHF (real, internal)"},
            {RHFChannel::SingletAminusB, "RHF -> complex RHF (internal)"},
            {RHFChannel::TripletAplusB, "RHF -> UHF (triplet, external)"},
        };

        for (const auto &c : channels)
        {
            Eigen::MatrixXd M = build_closed_shell_response(
                c.ch, eps, n_occ, n_virt, mo_ai_bj, mo_ab_ij);
            auto eig = lowest_symmetric_eig(M);
            if (!eig)
                return std::unexpected(eig.error());

            StabilityChannel sc;
            sc.label = c.label;
            sc.lowest_eigenvalue = eig->value;
            sc.is_unstable = eig->value < -tol;
            sc.lowest_mode = reshape_mode(eig->vector, n_virt, n_occ);
            if (sc.is_unstable)
                report.any_unstable = true;
            report.channels.push_back(std::move(sc));
        }

        return report;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // UHF stability
    // ─────────────────────────────────────────────────────────────────────────
    //
    // For UHF, the orbital Hessian has spin-resolved blocks. With p,q indexing
    // alpha occupied/virtual and r,s indexing beta occupied/virtual:
    //
    //   A^αα_{ai,bj} = (ε^α_a − ε^α_i)δ + (ai|bj)^αα − (aj|bi)^αα
    //   A^ββ                analogous in beta
    //   A^αβ_{ai,bj} = (ai|bj)^αβ                           (no exchange)
    //
    // and B has the same structure with index swaps. The internal (UHF→UHF)
    // check uses (A − B) of the spin-conserving block; the external (UHF→GHF)
    // check uses the spin-flip block where occ and virt come from different
    // spin channels.
    //
    // The full implementation here is the spin-conserving part. The spin-flip
    // GHF check is provided in an abridged form (full GHF stability requires
    // building the cross-spin two-electron blocks, which we keep behind the
    // same ERI transform helpers).
    std::expected<StabilityReport, std::string> analyze_uhf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol)
    {
        if (!calculator._info._is_converged)
            return std::unexpected("analyze_uhf_stability: SCF not converged.");
        if (!calculator._info._scf.is_uhf)
            return std::unexpected("analyze_uhf_stability: UHF reference required.");

        const int n_electrons = total_electrons(calculator);
        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        if (n_unpaired < 0 || (n_electrons - n_unpaired) < 0 ||
            (n_electrons - n_unpaired) % 2 != 0)
            return std::unexpected("analyze_uhf_stability: invalid multiplicity.");

        const int n_alpha = (n_electrons + n_unpaired) / 2;
        const int n_beta = (n_electrons - n_unpaired) / 2;
        const std::size_t nb = calculator.working_nbasis();
        const int nva = static_cast<int>(nb) - n_alpha;
        const int nvb = static_cast<int>(nb) - n_beta;
        if (nva <= 0 || nvb <= 0)
            return std::unexpected("analyze_uhf_stability: no virtual orbitals in one spin channel.");

        const Eigen::MatrixXd &Ca = calculator._info._scf.alpha.mo_coefficients;
        const Eigen::MatrixXd &Cb = calculator._info._scf.beta.mo_coefficients;
        const Eigen::VectorXd &eps_a = calculator._info._scf.alpha.mo_energies;
        const Eigen::VectorXd &eps_b = calculator._info._scf.beta.mo_energies;
        const int nov_a = nva * n_alpha;
        const int nov_b = nvb * n_beta;
        const int nov = nov_a + nov_b;

        std::expected<LowestEig, std::string> eig_internal;
        if (nov > kDenseStabilityMaxDim)
        {
            const auto hessian = HartreeFock::Correlation::OrbitalHessian::uhf(
                calculator, shell_pairs, Ca, Cb, eps_a, eps_b, n_alpha, n_beta);
            eig_internal = davidson_lowest_root(
                nov, hessian.diagonal(), [&](const Eigen::MatrixXd &X) { return hessian.apply(X); });
        }
        else
        {
            MOBlocks mo(calculator, shell_pairs); // fitted under scf_ri_jk

            const Eigen::MatrixXd Ca_occ = Ca.leftCols(n_alpha);
            const Eigen::MatrixXd Ca_virt = Ca.middleCols(n_alpha, nva);
            const Eigen::MatrixXd Cb_occ = Cb.leftCols(n_beta);
            const Eigen::MatrixXd Cb_virt = Cb.middleCols(n_beta, nvb);

            auto aibj_aa_r = mo(Ca_virt, Ca_occ, Ca_virt, Ca_occ);
            if (!aibj_aa_r)
                return std::unexpected("analyze_uhf_stability: " + aibj_aa_r.error());
            const std::vector<double> &aibj_aa = *aibj_aa_r;
            auto abij_aa_r = mo(Ca_virt, Ca_virt, Ca_occ, Ca_occ);
            if (!abij_aa_r)
                return std::unexpected("analyze_uhf_stability: " + abij_aa_r.error());
            const std::vector<double> &abij_aa = *abij_aa_r;
            auto aibj_bb_r = mo(Cb_virt, Cb_occ, Cb_virt, Cb_occ);
            if (!aibj_bb_r)
                return std::unexpected("analyze_uhf_stability: " + aibj_bb_r.error());
            const std::vector<double> &aibj_bb = *aibj_bb_r;
            auto abij_bb_r = mo(Cb_virt, Cb_virt, Cb_occ, Cb_occ);
            if (!abij_bb_r)
                return std::unexpected("analyze_uhf_stability: " + abij_bb_r.error());
            const std::vector<double> &abij_bb = *abij_bb_r;
            auto aibj_ab_r = mo(Ca_virt, Ca_occ, Cb_virt, Cb_occ);
            if (!aibj_ab_r)
                return std::unexpected("analyze_uhf_stability: " + aibj_ab_r.error());
            const std::vector<double> &aibj_ab = *aibj_ab_r;

            Eigen::MatrixXd M = Eigen::MatrixXd::Zero(nov, nov);

            for (int a = 0; a < nva; ++a)
                for (int i = 0; i < n_alpha; ++i)
                {
                    const int ai = flat_ai(a, i, n_alpha);
                    for (int b = 0; b < nva; ++b)
                        for (int j = 0; j < n_alpha; ++j)
                        {
                            const int bj = flat_ai(b, j, n_alpha);
                            double val = 0.0;
                            if (a == b && i == j)
                                val += eps_a(n_alpha + a) - eps_a(i);
                            const double ai_bj = aibj_aa[ix4(a, i, b, j, n_alpha, nva, n_alpha)];
                            const double ab_ij = abij_aa[ix4(a, b, i, j, nva, n_alpha, n_alpha)];
                            const double aj_bi = aibj_aa[ix4(a, j, b, i, n_alpha, nva, n_alpha)];
                            val += 2.0 * ai_bj - ab_ij - aj_bi;
                            M(ai, bj) = val;
                        }
                }

            for (int a = 0; a < nvb; ++a)
                for (int i = 0; i < n_beta; ++i)
                {
                    const int ai = nov_a + flat_ai(a, i, n_beta);
                    for (int b = 0; b < nvb; ++b)
                        for (int j = 0; j < n_beta; ++j)
                        {
                            const int bj = nov_a + flat_ai(b, j, n_beta);
                            double val = 0.0;
                            if (a == b && i == j)
                                val += eps_b(n_beta + a) - eps_b(i);
                            const double ai_bj = aibj_bb[ix4(a, i, b, j, n_beta, nvb, n_beta)];
                            const double ab_ij = abij_bb[ix4(a, b, i, j, nvb, n_beta, n_beta)];
                            const double aj_bi = aibj_bb[ix4(a, j, b, i, n_beta, nvb, n_beta)];
                            val += 2.0 * ai_bj - ab_ij - aj_bi;
                            M(ai, bj) = val;
                        }
                }

            for (int a = 0; a < nva; ++a)
                for (int i = 0; i < n_alpha; ++i)
                {
                    const int ai = flat_ai(a, i, n_alpha);
                    for (int b = 0; b < nvb; ++b)
                        for (int j = 0; j < n_beta; ++j)
                        {
                            const int bj = nov_a + flat_ai(b, j, n_beta);
                            const double ai_bj = aibj_ab[ix4(a, i, b, j, n_alpha, nvb, n_beta)];
                            M(ai, bj) = 2.0 * ai_bj;
                            M(bj, ai) = 2.0 * ai_bj;
                        }
                }

            M = 0.5 * (M + M.transpose());
            eig_internal = lowest_symmetric_eig(M);
        }

        StabilityReport report;
        if (!eig_internal)
            return std::unexpected(eig_internal.error());

        StabilityChannel sc_internal;
        sc_internal.label = "UHF -> UHF (spin-conserving, internal)";
        sc_internal.lowest_eigenvalue = eig_internal->value;
        sc_internal.is_unstable = eig_internal->value < -tol;

        // Split the eigenvector back into the two spin channels.
        Eigen::VectorXd va = eig_internal->vector.head(nov_a);
        Eigen::VectorXd vb = eig_internal->vector.tail(nov_b);
        sc_internal.lowest_mode = reshape_mode(va, nva, n_alpha);
        sc_internal.lowest_mode_beta = reshape_mode(vb, nvb, n_beta);

        if (sc_internal.is_unstable)
            report.any_unstable = true;
        report.channels.push_back(std::move(sc_internal));

        // Spin-flip (UHF → GHF) block. The leading mode is the
        // alpha-occupied → beta-virtual orbital rotation (and vice versa)
        // coupled by exchange-like cross-spin terms. We build it as a
        // diagonal-only approximation here (orbital-energy gap), which is the
        // standard "external" check used by most production codes when the
        // full GHF Hessian is too expensive to assemble. A negative entry
        // here is rare and only flags very pathological cases.
        const int nflip = n_alpha * nvb + n_beta * nva;
        if (nflip > 0)
        {
            Eigen::VectorXd diag(nflip);
            int k = 0;
            for (int i = 0; i < n_alpha; ++i)
                for (int a = 0; a < nvb; ++a)
                    diag(k++) = eps_b(n_beta + a) - eps_a(i);
            for (int i = 0; i < n_beta; ++i)
                for (int a = 0; a < nva; ++a)
                    diag(k++) = eps_a(n_alpha + a) - eps_b(i);

            StabilityChannel sc_flip;
            sc_flip.label = "UHF -> GHF (spin-flip, external, diagonal approx)";
            sc_flip.lowest_eigenvalue = diag.minCoeff();
            sc_flip.is_unstable = sc_flip.lowest_eigenvalue < -tol;
            // Mode left empty: following a spin-flip instability requires
            // promoting to GHF, which Planck does not yet support.
            if (sc_flip.is_unstable)
                report.any_unstable = true;
            report.channels.push_back(std::move(sc_flip));
        }

        return report;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // ROHF stability
    // ─────────────────────────────────────────────────────────────────────────
    std::expected<StabilityReport, std::string> analyze_rohf_stability(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        double tol)
    {
        if (!calculator._info._is_converged)
            return std::unexpected("analyze_rohf_stability: SCF not converged.");
        if (calculator._scf._scf != HartreeFock::SCFType::ROHF)
            return std::unexpected("analyze_rohf_stability: ROHF reference required.");

        const int n_electrons = total_electrons(calculator);
        const int n_open = static_cast<int>(calculator._molecule.multiplicity) - 1;
        if (n_open < 0 || n_electrons - n_open < 0 || (n_electrons - n_open) % 2 != 0)
            return std::unexpected("analyze_rohf_stability: invalid multiplicity.");
        const int n_closed = (n_electrons - n_open) / 2;
        const auto &scf = calculator._info._scf;
        const Eigen::MatrixXd &C = scf.alpha.mo_coefficients;
        const int nmo = static_cast<int>(C.cols());
        if (n_closed + n_open <= 0 || nmo - n_closed - n_open <= 0)
            return std::unexpected("analyze_rohf_stability: no occupied or virtual orbitals.");

        const auto hessian = HartreeFock::Correlation::OrbitalHessian::rohf(
            calculator, shell_pairs, C, scf.alpha.fock, scf.beta.fock, n_closed, n_open);
        std::expected<LowestEig, std::string> eig;
        if (hessian.size() > kDenseRohfStabilityMaxDim)
        {
            eig = davidson_lowest_root(
                static_cast<int>(hessian.size()), 0.5 * hessian.diagonal(),
                [&](const Eigen::MatrixXd &X) { return 0.5 * hessian.apply(X); });
        }
        else
        {
            Eigen::MatrixXd H = hessian.materialize();
            if (!H.allFinite())
                return std::unexpected("analyze_rohf_stability: the orbital Hessian build failed.");
            eig = lowest_symmetric_eig(0.25 * (H + H.transpose()));
        }
        if (!eig)
            return std::unexpected(eig.error());

        // The vector packs [virtual ← closed, open | open ← closed].
        const HartreeFock::RotationBlock alpha{n_closed + n_open, nmo - n_closed - n_open};
        const HartreeFock::RotationBlock open{n_closed, n_open, alpha.size()};
        StabilityChannel sc;
        sc.label = "ROHF -> ROHF (internal)";
        sc.lowest_eigenvalue = eig->value;
        sc.is_unstable = eig->value < -tol;
        sc.generator = alpha.generator(eig->vector);
        sc.generator.topLeftCorner(n_closed + n_open, n_closed + n_open) += open.generator(eig->vector);

        StabilityReport report;
        report.any_unstable = sc.is_unstable;
        report.channels.push_back(std::move(sc));
        return report;
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Rotate the MOs along an internal unstable mode and seed the densities
    // for a re-run. Shared by the HF follow below and the UKS follow in
    // planck-dft, which re-runs its own KS SCF afterwards.
    // ─────────────────────────────────────────────────────────────────────────
    std::expected<void, std::string> rotate_along_internal_mode(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        double step_scale)
    {
        if (channel.generator.size() != 0)
        {
            // ROHF: one rotation of the common orbitals, both spin densities
            // rebuilt from them (closed | open | virtual order).
            auto &scf = calculator._info._scf;
            const int n_electrons = total_electrons(calculator);
            const int n_open = static_cast<int>(calculator._molecule.multiplicity) - 1;
            const int n_closed = (n_electrons - n_open) / 2;
            const double step = follow_step(channel, step_scale);
            const Eigen::MatrixXd C =
                apply_orbital_rotation(scf.alpha.mo_coefficients, step * channel.generator, calculator._overlap);
            scf.alpha.mo_coefficients = C;
            scf.beta.mo_coefficients = C;
            scf.alpha.density = C.leftCols(n_closed + n_open) * C.leftCols(n_closed + n_open).transpose();
            scf.beta.density = C.leftCols(n_closed) * C.leftCols(n_closed).transpose();
            reset_for_rerun(calculator);
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Stability :",
                std::format("Following internal instability '{}' (λ={:.6e}, step={:.3f}); "
                            "re-running SCF.",
                            channel.label, channel.lowest_eigenvalue, step));
            return {};
        }
        if (channel.lowest_mode.size() == 0)
            return std::unexpected(std::format("no follow-mode available for channel '{}'.", channel.label));
        // For UHF this rotates the alpha block with lowest_mode and the beta
        // block with lowest_mode_beta (when present).
        const int n_electrons = total_electrons(calculator);
        const bool is_uhf = calculator._info._scf.is_uhf;
        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        const int n_alpha = is_uhf ? (n_electrons + n_unpaired) / 2 : n_electrons / 2;
        const int n_beta = is_uhf ? (n_electrons - n_unpaired) / 2 : n_electrons / 2;
        const int nmo_a = static_cast<int>(calculator._info._scf.alpha.mo_coefficients.cols());
        const int nmo_b = static_cast<int>(calculator._info._scf.beta.mo_coefficients.cols());
        const int nva = nmo_a - n_alpha;
        const int nvb = nmo_b - n_beta;

        const double step = follow_step(channel, step_scale);
        const Eigen::MatrixXd kappa_a = step * channel.lowest_mode;
        const Eigen::MatrixXd U_a = build_rotation_matrix(kappa_a, n_alpha, nva);
        calculator._info._scf.alpha.mo_coefficients =
            calculator._info._scf.alpha.mo_coefficients * U_a;
        calculator._info._scf.alpha.density =
            calculator._info._scf.alpha.mo_coefficients.leftCols(n_alpha) *
            calculator._info._scf.alpha.mo_coefficients.leftCols(n_alpha).transpose();
        if (!is_uhf)
            calculator._info._scf.alpha.density *= 2.0; // RHF closed-shell density

        if (is_uhf && channel.lowest_mode_beta.size() > 0)
        {
            const Eigen::MatrixXd kappa_b = step * channel.lowest_mode_beta;
            const Eigen::MatrixXd U_b = build_rotation_matrix(kappa_b, n_beta, nvb);
            calculator._info._scf.beta.mo_coefficients =
                calculator._info._scf.beta.mo_coefficients * U_b;
            calculator._info._scf.beta.density =
                calculator._info._scf.beta.mo_coefficients.leftCols(n_beta) *
                calculator._info._scf.beta.mo_coefficients.leftCols(n_beta).transpose();
        }

        reset_for_rerun(calculator);

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Stability :",
            std::format("Following internal instability '{}' (λ={:.6e}, step={:.3f}); "
                        "re-running SCF.",
                        channel.label, channel.lowest_eigenvalue, step));
        return {};
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Promote a converged RHF/RKS reference to UHF/UKS along a triplet
    // (RHF → UHF) mode and seed the densities for a re-run. Shared by the HF
    // follow below and the RKS → UKS follow in planck-dft.
    // ─────────────────────────────────────────────────────────────────────────
    std::expected<void, std::string> promote_rhf_to_uhf_along_triplet_mode(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        double step_scale)
    {
        if (channel.lowest_mode.size() == 0)
            return std::unexpected(std::format("no follow-mode available for channel '{}'.", channel.label));
        if (calculator._scf._scf != HartreeFock::SCFType::RHF)
            return std::unexpected("RHF→UHF promotion requires an RHF/RKS reference.");
        const int n_electrons = total_electrons(calculator);
        const std::size_t nb = calculator.working_nbasis();
        // For an RHF → UHF triplet instability we need to promote the
        // calculator to a UHF reference and break spin symmetry strongly
        // enough that the post-rotation density is *not* in the
        // closed-shell-mimicking UHF stationary point.
        //
        // Two-step strategy (standard "Pople / Noodleman broken-symmetry guess"):
        //
        //   1. HOMO–LUMO mix the beta orbitals only. β_HOMO and β_LUMO are
        //      rotated by 45° (cos·HOMO ± sin·LUMO). This makes the alpha
        //      and beta occupied spaces explicitly different along the
        //      frontier — independent of whatever the unstable eigenvector
        //      happens to point at. Without this step the eigenvector may
        //      pick up mostly core-orbital character, leaving the frontier
        //      closed-shell, and UHF re-symmetrizes back to RHF.
        //
        //   2. Apply ±step·R rotation on top, alpha = +R, beta = −R.
        //      Guides the SCF toward the *specific* lower stationary point
        //      identified by the stability analyzer.
        //
        // Step 1 alone usually suffices; step 2 sharpens the direction.
        if (n_electrons % 2 != 0)
            return std::unexpected("RHF→UHF promotion requires a closed-shell reference.");

        const int n_alpha = n_electrons / 2;
        const int n_beta = n_electrons / 2;
        const int n_virt = static_cast<int>(nb) - n_alpha;

        const Eigen::MatrixXd C_in = calculator._info._scf.alpha.mo_coefficients;
        const Eigen::VectorXd eps_in = calculator._info._scf.alpha.mo_energies;

        constexpr double pi_over_4 = 0.7853981633974483;
        const double eig_step = follow_step(channel, step_scale);

        // Step 1: HOMO–LUMO mix beta. The mixing angle is π/8 (22.5°) —
        // enough to break spin symmetry without over-mixing into a
        // genuinely homolytic state. Production codes vary between π/8
        // and π/4 for this; we use the smaller value to stay close to
        // the physical RHF→UHF transition.
        //
        //   β_HOMO_new =  cos · β_HOMO + sin · β_LUMO
        //   β_LUMO_new = -sin · β_HOMO + cos · β_LUMO
        const int homo_idx = n_alpha - 1;
        const int lumo_idx = n_alpha;             // first virtual
        const double mix_angle = pi_over_4 / 2.0; // π/8
        const double cs = std::cos(mix_angle);
        const double sn = std::sin(mix_angle);

        Eigen::MatrixXd C_beta = C_in;
        const Eigen::VectorXd homo_col = C_in.col(homo_idx);
        const Eigen::VectorXd lumo_col = C_in.col(lumo_idx);
        C_beta.col(homo_idx) = cs * homo_col + sn * lumo_col;
        C_beta.col(lumo_idx) = -sn * homo_col + cs * lumo_col;

        // Step 2: apply the eigenvector rotation as a sharpening step.
        // Sign convention: +eig_step for alpha, −eig_step for beta.
        const Eigen::MatrixXd kappa = eig_step * channel.lowest_mode;
        const Eigen::MatrixXd U_pos = build_rotation_matrix(kappa, n_alpha, n_virt);
        const Eigen::MatrixXd U_neg = build_rotation_matrix(-kappa, n_alpha, n_virt);

        // Promote DataSCF to a UHF container before writing the mixed MOs.
        calculator._scf._scf = HartreeFock::SCFType::UHF;
        calculator._info._scf = HartreeFock::DataSCF(true);
        calculator._info._scf.initialize(nb);
        calculator._info._scf.provenance = calculator.density_provenance();

        calculator._info._scf.alpha.mo_coefficients = C_in * U_pos;
        calculator._info._scf.beta.mo_coefficients = C_beta * U_neg;
        calculator._info._scf.alpha.mo_energies = eps_in;
        calculator._info._scf.beta.mo_energies = eps_in;
        calculator._info._scf.alpha.density =
            calculator._info._scf.alpha.mo_coefficients.leftCols(n_alpha) *
            calculator._info._scf.alpha.mo_coefficients.leftCols(n_alpha).transpose();
        calculator._info._scf.beta.density =
            calculator._info._scf.beta.mo_coefficients.leftCols(n_beta) *
            calculator._info._scf.beta.mo_coefficients.leftCols(n_beta).transpose();

        reset_for_rerun(calculator);

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Stability :",
            std::format("Following RHF→UHF triplet instability "
                        "(λ={:.6e}, eig_step={:.3f}, β HOMO-LUMO mix={:.3f}); "
                        "re-running as UHF.",
                        channel.lowest_eigenvalue, eig_step, mix_angle));
        return {};
    }

    std::expected<FollowOutcome, std::string> follow_both_directions(
        HartreeFock::Calculator &calculator,
        const StabilityChannel &channel,
        const std::function<std::expected<double, std::string>(const StabilityChannel &)> &attempt)
    {
        StabilityChannel mirror = channel;
        mirror.lowest_mode = -mirror.lowest_mode;
        mirror.lowest_mode_beta = -mirror.lowest_mode_beta;
        mirror.generator = -mirror.generator;

        // What a seed and an SCF change: the SCF options (reference, guess), the
        // orbitals and the published results. Not the whole calculator, which holds
        // the AO integrals.
        const auto options = calculator._scf;
        const auto info = calculator._info;
        const auto results = calculator._results;
        const auto forward = attempt(channel);
        const auto options_f = calculator._scf;
        auto info_f = calculator._info;
        auto results_f = calculator._results;

        calculator._scf = options;
        calculator._info = info;
        calculator._results = results;
        const auto backward = attempt(mirror);
        if (!forward && !backward)
            return std::unexpected(forward.error());

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Stability :",
            std::format("Followed the mode both ways: E = {} and {}",
                        forward ? std::format("{:.10f}", *forward) : "failed",
                        backward ? std::format("{:.10f} Eh", *backward) : "failed"));
        if (backward && (!forward || *backward < *forward - 1e-8))
            return FollowOutcome{*backward, true};
        calculator._scf = options_f;
        calculator._info = std::move(info_f);
        calculator._results = std::move(results_f);
        return FollowOutcome{*forward, false};
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Follow an unstable mode in both directions: rotate orbitals, optionally
    // promote RHF→UHF, re-run SCF, keep the lower solution.
    // ─────────────────────────────────────────────────────────────────────────
    std::expected<double, std::string> follow_instability_and_rerun(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const StabilityChannel &channel,
        double step_scale)
    {
        if (!channel.is_unstable)
            return std::unexpected("follow_instability_and_rerun: channel is not flagged unstable.");
        if (channel.lowest_mode.size() == 0 && channel.generator.size() == 0)
            return std::unexpected(std::format(
                "follow_instability_and_rerun: no follow-mode available for channel '{}'.",
                channel.label));

        const bool promote = calculator._scf._scf == HartreeFock::SCFType::RHF &&
                             channel.label.find("RHF -> UHF") != std::string::npos;
        auto outcome = follow_both_directions(
            calculator, channel,
            [&](const StabilityChannel &direction) -> std::expected<double, std::string>
            {
                if (auto seeded = promote ? promote_rhf_to_uhf_along_triplet_mode(calculator, direction, step_scale)
                                          : rotate_along_internal_mode(calculator, direction, step_scale);
                    !seeded)
                    return std::unexpected(seeded.error());

                std::expected<void, std::string> res;
                switch (calculator._scf._scf)
                {
                case HartreeFock::SCFType::RHF:
                    res = HartreeFock::SCF::run_rhf(calculator, shell_pairs, nullptr);
                    break;
                case HartreeFock::SCFType::UHF:
                    res = HartreeFock::SCF::run_uhf(calculator, shell_pairs, nullptr);
                    break;
                case HartreeFock::SCFType::ROHF:
                    res = HartreeFock::SCF::run_rohf(calculator, shell_pairs, nullptr);
                    break;
                }
                if (!res)
                    return std::unexpected(res.error());
                return calculator._results.total_energy; // _info._energy is the electronic energy
            });
        if (!outcome)
            return std::unexpected("follow_instability_and_rerun: " + outcome.error());
        return outcome->energy;
    }

} // namespace HartreeFock::SCF
