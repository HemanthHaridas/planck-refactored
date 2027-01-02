#include "dft_gradient.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <string>
#include <vector>

#include "basis/basis.h"

namespace DFT::Gradient
{

    namespace
    {

        std::expected<std::vector<int>, std::string> build_bf_shell_map(const HartreeFock::Basis &basis)
        {
            // The moving-grid terms are organized atom-by-atom, but the AO
            // objects arrive as a flat basis-function list. Recover the shell
            // membership first so we can then map shells back to atoms.
            const auto &shells = basis._shells;
            const auto &bfs = basis._basis_functions;
            const std::size_t nb = basis.nbasis();
            std::vector<int> bf_shell(nb, -1);
            for (std::size_t s = 0; s < shells.size(); ++s)
                for (std::size_t mu = 0; mu < nb; ++mu)
                    if (bfs[mu]._shell == &shells[s])
                        bf_shell[mu] = static_cast<int>(s);
            for (std::size_t mu = 0; mu < nb; ++mu)
                if (bf_shell[mu] < 0)
                    return std::unexpected("DFT XC gradient: basis function shell mapping failed");
            return bf_shell;
        }

        std::expected<std::vector<int>, std::string> build_shell_atom_map(
            const HartreeFock::Molecule &mol,
            const HartreeFock::Basis &basis)
        {
            const auto &shells = basis._shells;
            std::vector<int> map(shells.size(), -1);
            for (std::size_t s = 0; s < shells.size(); ++s)
            {
                const Eigen::Vector3d &sc = shells[s]._center;
                for (std::size_t a = 0; a < mol.natoms; ++a)
                {
                    const double dx = sc[0] - mol._standard(static_cast<Eigen::Index>(a), 0);
                    const double dy = sc[1] - mol._standard(static_cast<Eigen::Index>(a), 1);
                    const double dz = sc[2] - mol._standard(static_cast<Eigen::Index>(a), 2);
                    if (dx * dx + dy * dy + dz * dz < 1e-10)
                    {
                        map[s] = static_cast<int>(a);
                        break;
                    }
                }
                if (map[s] < 0)
                    return std::unexpected("DFT XC gradient: shell center does not match any atom");
            }
            return map;
        }

        std::vector<std::vector<int>> build_atoms_bf_lists(
            std::size_t natoms,
            const std::vector<int> &bf_shell,
            const std::vector<int> &shell_atom)
        {
            std::vector<std::vector<int>> out(natoms);
            for (std::size_t mu = 0; mu < bf_shell.size(); ++mu)
            {
                const int atom = shell_atom[static_cast<std::size_t>(bf_shell[mu])];
                out[static_cast<std::size_t>(atom)].push_back(static_cast<int>(mu));
            }
            return out;
        }

        inline double h_axis_q(const AOGridHessian &H, Eigen::Index ip, Eigen::Index mu, int spatial_axis, int q)
        {
            switch (spatial_axis)
            {
            case 0:
                switch (q)
                {
                case 0:
                    return H.h_xx(ip, mu);
                case 1:
                    return H.h_xy(ip, mu);
                case 2:
                    return H.h_xz(ip, mu);
                default:
                    return 0.0;
                }
            case 1:
                switch (q)
                {
                case 0:
                    return H.h_xy(ip, mu);
                case 1:
                    return H.h_yy(ip, mu);
                case 2:
                    return H.h_yz(ip, mu);
                default:
                    return 0.0;
                }
            case 2:
                switch (q)
                {
                case 0:
                    return H.h_xz(ip, mu);
                case 1:
                    return H.h_yz(ip, mu);
                case 2:
                    return H.h_zz(ip, mu);
                default:
                    return 0.0;
                }
            default:
                return 0.0;
            }
        }

        inline double g_axis_mu(const AOGridEvaluation &ao, Eigen::Index ip, Eigen::Index mu, int axis)
        {
            switch (axis)
            {
            case 0:
                return ao.grad_x(ip, mu);
            case 1:
                return ao.grad_y(ip, mu);
            case 2:
                return ao.grad_z(ip, mu);
            default:
                return 0.0;
            }
        }

        inline double gq_mu(const AOGridEvaluation &ao, Eigen::Index ip, Eigen::Index mu, int q)
        {
            return g_axis_mu(ao, ip, mu, q);
        }

    } // namespace

    double drho_channel(
        const Eigen::MatrixXd &P_sym,
        const AOGridEvaluation &ao,
        Eigen::Index ip,
        int atom_A,
        int q,
        const std::vector<std::vector<int>> &atoms_bf)
    {
        double d = 0.0;
        const Eigen::Index nb = P_sym.cols();
        for (int mu : atoms_bf[static_cast<std::size_t>(atom_A)])
        {
            const Eigen::Index imu = static_cast<Eigen::Index>(mu);
            const double gmq = gq_mu(ao, ip, imu, q);
            for (Eigen::Index nu = 0; nu < nb; ++nu)
                d -= 2.0 * P_sym(imu, nu) * ao.values(ip, nu) * gmq;
        }
        return d;
    }

    // ∂[grad_rho_P]_{axis_g} / ∂R_{atom_A,q} at grid point `ip` (basis-
    // function derivative only). `P` symmetrized.
    //
    // grad_rho_P|_ag = sum_munu P(mu,nu) [ g_ag(mu) phi(nu) + phi(mu) g_ag(nu) ],
    //   g_ag(k) = d phi_k / d r_ag.
    // A basis function k on atom A has  d phi_k/dR_{A,q} = -g_q(k)  and
    //   d g_ag(k)/dR_{A,q} = -h_{ag,q}(k); functions off A contribute nothing.
    // The four product-rule terms collapse (by P symmetry, relabelling
    // mu<->nu) to  2 * sum_{mu in A, all nu} P(mu,nu) *
    //   [ -h_{ag,q}(mu) phi(nu)  -  g_q(mu) g_ag(nu) ].
    // Note the cross term is g_q(mu)*g_ag(nu) (the atom-A function carries
    // the q-derivative), NOT g_ag(mu)*g_q(nu).
    double dg_axis_spin(
        const Eigen::MatrixXd &P,
        const AOGridEvaluation &ao,
        const AOGridHessian &H,
        Eigen::Index ip,
        int axis_g,
        int atom_A,
        int q,
        const std::vector<std::vector<int>> &atoms_bf)
    {
        double sum = 0.0;
        const Eigen::Index nb = P.cols();

        for (int mu : atoms_bf[static_cast<std::size_t>(atom_A)])
        {
            const Eigen::Index imu = static_cast<Eigen::Index>(mu);
            const double gq = gq_mu(ao, ip, imu, q);
            const double hm = h_axis_q(H, ip, imu, axis_g, q);
            for (Eigen::Index nu = 0; nu < nb; ++nu)
                sum += P(imu, nu) *
                       (-hm * ao.values(ip, nu) - gq * g_axis_mu(ao, ip, nu, axis_g));
        }

        return 2.0 * sum;
    }

    std::expected<std::vector<std::vector<int>>, std::string>
    atom_bf_lists(const HartreeFock::Molecule &mol, const HartreeFock::Basis &basis)
    {
        auto bf_shell = build_bf_shell_map(basis);
        if (!bf_shell)
            return std::unexpected(bf_shell.error());
        auto shell_atom = build_shell_atom_map(mol, basis);
        if (!shell_atom)
            return std::unexpected(shell_atom.error());
        return build_atoms_bf_lists(mol.natoms, *bf_shell, *shell_atom);
    }

    std::expected<Eigen::MatrixXd, std::string> becke_partition_owner_derivatives(
        const MolecularGrid &grid,
        const HartreeFock::Molecule &mol,
        Eigen::Index ip)
    {
        // Differentiate the owner atom's Becke partition weight with
        // respect to every nuclear Cartesian. This is the core moving-grid
        // correction needed for analytic DFT gradients.
        const Eigen::Index natoms = static_cast<Eigen::Index>(mol.natoms);
        if (grid.owner.size() != grid.points.rows())
            return std::unexpected("molecular grid owner array does not match point count");
        if (grid.atomic_weights.size() != grid.points.rows() ||
            grid.partition_weights.size() != grid.points.rows())
        {
            return std::unexpected("molecular grid partition metadata does not match point count");
        }

        const int owner = grid.owner(ip);
        if (owner < 0 || owner >= natoms)
            return std::unexpected("molecular grid owner index is out of range");

        const Eigen::Vector3d point = grid.points.row(ip).head<3>().transpose();
        const Eigen::MatrixXd &coordinates = mol._standard;
        const Eigen::VectorXi &atomic_numbers = mol.atomic_numbers;

        // O(natoms^2) per point. s(k,j) is the cell function of atom k against
        // j (s(j,k) = 1 - s(k,j), s(k,k) = 1); ds(i,j) for i < j lives in three
        // rows only (owner, i, j). P_k = prod_j s(k,j) and
        // dP_k = sum_j (prod_{l != j} s(k,l)) ds(k,j), the excluded products
        // from prefix/suffix products (no division, so s -> 0 is safe).
        struct PairGeom
        {
            double Rij;
            double inv_Rij;
            double aij;
            Eigen::Vector3d eij;
        };
        struct Scratch
        {
            Eigen::MatrixXd s;               // natoms x natoms
            std::vector<Eigen::Matrix3d> ds; // per i<j pair: rows = d/dR of owner, i, j (cols x,y,z)
            std::vector<double> pre;         // natoms + 1
            Eigen::MatrixXd downer;          // natoms x 3
            Eigen::MatrixXd dsum;            // natoms x 3
            std::vector<double> di;          // natoms
            std::vector<Eigen::Vector3d> ui; // natoms
            Eigen::MatrixXd cached_coords;
            Eigen::VectorXi cached_Z;
            std::vector<PairGeom> pairs;     // natoms * natoms (upper triangle i < j)
        };
        thread_local Scratch scratch;
        Eigen::MatrixXd &s = scratch.s;
        s.setOnes(natoms, natoms);
        scratch.ds.resize(static_cast<std::size_t>(natoms * natoms));
        scratch.pre.resize(static_cast<std::size_t>(natoms + 1));
        scratch.downer.setZero(natoms, 3);
        scratch.dsum.setZero(natoms, 3);
        scratch.di.resize(static_cast<std::size_t>(natoms));
        scratch.ui.resize(static_cast<std::size_t>(natoms));
        const auto ds_of = [&](Eigen::Index i, Eigen::Index j) -> Eigen::Matrix3d &
        { return scratch.ds[static_cast<std::size_t>(i * natoms + j)]; };

        if (scratch.cached_coords.rows() != natoms ||
            scratch.cached_coords != coordinates ||
            scratch.cached_Z != atomic_numbers)
        {
            scratch.pairs.resize(static_cast<std::size_t>(natoms * natoms));
            for (Eigen::Index i = 0; i < natoms; ++i)
            {
                const Eigen::Vector3d ri = coordinates.row(i).transpose();
                for (Eigen::Index j = i + 1; j < natoms; ++j)
                {
                    const Eigen::Vector3d rij = ri - coordinates.row(j).transpose();
                    const double Rij = rij.norm();
                    if (Rij < 1e-14)
                        return std::unexpected("Becke partition derivative encountered coincident atoms");
                    PairGeom &pg = scratch.pairs[static_cast<std::size_t>(i * natoms + j)];
                    pg.Rij = Rij;
                    pg.inv_Rij = 1.0 / Rij;
                    pg.eij = rij * pg.inv_Rij;
                    pg.aij = DFT::detail::treutler_becke_adjustment(atomic_numbers(i), atomic_numbers(j));
                }
            }
            scratch.cached_coords = coordinates;
            scratch.cached_Z = atomic_numbers;
        }

        for (Eigen::Index i = 0; i < natoms; ++i)
        {
            const Eigen::Vector3d dpi = point - coordinates.row(i).transpose();
            const double di = dpi.norm();
            if (di < 1e-14)
                return std::unexpected("Becke partition derivative encountered a grid point on a nucleus");
            scratch.di[static_cast<std::size_t>(i)] = di;
            scratch.ui[static_cast<std::size_t>(i)] = dpi / di;
        }

        for (Eigen::Index i = 0; i < natoms; ++i)
        {
            const double di = scratch.di[static_cast<std::size_t>(i)];
            const Eigen::Vector3d &ui = scratch.ui[static_cast<std::size_t>(i)];
            for (Eigen::Index j = i + 1; j < natoms; ++j)
            {
                const PairGeom &pg = scratch.pairs[static_cast<std::size_t>(i * natoms + j)];
                const double Rij = pg.Rij;
                const double inv_Rij = pg.inv_Rij;
                const double aij = pg.aij;
                const Eigen::Vector3d &eij = pg.eij;
                const double dj = scratch.di[static_cast<std::size_t>(j)];
                const Eigen::Vector3d &uj = scratch.ui[static_cast<std::size_t>(j)];
                const double mu_raw = (di - dj) * inv_Rij;
                const double mu_adjusted = mu_raw + aij * (1.0 - mu_raw * mu_raw);
                const double mu_clamped = std::clamp(mu_adjusted, -1.0, 1.0);
                const double sij = DFT::detail::becke_switch(mu_clamped);
                const double ds_dmu =
                    (std::abs(mu_adjusted - mu_clamped) < 1e-14)
                        ? DFT::detail::becke_switch_derivative(mu_clamped)
                        : 0.0;

                s(i, j) = sij;
                s(j, i) = 1.0 - sij;
                Eigen::Matrix3d &dsij = ds_of(i, j);
                dsij.setZero();

                // d s_ij / dR is nonzero only in the rows of the owner, i and j.
                const Eigen::Index rows[3] = {owner, i, j};
                for (int r = 0; r < 3; ++r)
                {
                    const Eigen::Index atom = rows[r];
                    if (r > 0 && atom == owner)
                        continue;
                    const double delta_owner = (atom == owner) ? 1.0 : 0.0;
                    const double delta_i = (atom == i) ? 1.0 : 0.0;
                    const double delta_j = (atom == j) ? 1.0 : 0.0;

                    const Eigen::Vector3d ddi = (delta_owner - delta_i) * ui;
                    const Eigen::Vector3d ddj = (delta_owner - delta_j) * uj;
                    const Eigen::Vector3d dR = (delta_i - delta_j) * eij;
                    const Eigen::Vector3d dmu_raw =
                        ((ddi - ddj) * Rij - (di - dj) * dR) * (inv_Rij * inv_Rij);
                    const Eigen::Vector3d dmu_adjusted =
                        (1.0 - 2.0 * aij * mu_raw) * dmu_raw;
                    dsij.row(r) = (ds_dmu * dmu_adjusted).transpose();
                }
            }
        }

        // dP_owner and dsum = sum_k dP_k, both natoms x 3.
        Eigen::MatrixXd &downer = scratch.downer;
        Eigen::MatrixXd &dsum = scratch.dsum;
        double sum = 0.0, owner_product = 0.0;
        auto &pre = scratch.pre;
        for (Eigen::Index k = 0; k < natoms; ++k)
        {
            pre[0] = 1.0;
            for (Eigen::Index j = 0; j < natoms; ++j)
                pre[static_cast<std::size_t>(j + 1)] = pre[static_cast<std::size_t>(j)] * s(k, j);
            const double Pk = pre[static_cast<std::size_t>(natoms)];
            sum += Pk;
            if (k == owner)
                owner_product = Pk;

            double suffix = 1.0; // prod_{l > j} s(k,l)
            for (Eigen::Index j = natoms - 1; j >= 0; --j)
            {
                if (j != k)
                {
                    // ds(k,j) = +ds_{kj} for k < j, -ds_{jk} for k > j (s(j,k) = 1 - s(k,j)).
                    const Eigen::Index lo = std::min(k, j), hi = std::max(k, j);
                    const double coeff = (k < j ? 1.0 : -1.0) * pre[static_cast<std::size_t>(j)] * suffix;
                    const Eigen::Matrix3d &d = ds_of(lo, hi);
                    const Eigen::Index rows[3] = {owner, lo, hi};
                    for (int r = 0; r < 3; ++r)
                    {
                        if (r > 0 && rows[r] == owner)
                            continue;
                        dsum.row(rows[r]) += coeff * d.row(r);
                        if (k == owner)
                            downer.row(rows[r]) += coeff * d.row(r);
                    }
                }
                suffix *= s(k, j);
            }
        }
        if (sum <= 0.0)
            return std::unexpected("Becke partition derivative: partition denominator underflowed");

        return (downer * sum - owner_product * dsum) / (sum * sum);
    }

    namespace
    {
        // One spin channel of the XC nuclear gradient: symmetrized density and
        // the per-point weights of the AO contraction. LDA: aow = wv0 phi.
        // GGA: aow = wv0 phi + sum_k wvg_k g_k and aow_q = wv0 g_q + sum_k wvg_k h_qk.
        // Meta-GGA adds the tau term: with tau = 1/2 sum P grad phi . grad phi,
        // dtau/dR_Aq = -sum_{mu in A} sum_k h_qk,mu (g_k P)_mu, so
        // E_q += sum_k diag(wvt) h_qk o (g_k P), wvt = w vtau / 2 (docs/META_GGA_SCOPE.md step 2).
        struct XCGradientChannel
        {
            Eigen::MatrixXd P;   // nb x nb, symmetric
            Eigen::VectorXd wv0; // npts
            Eigen::MatrixXd wvg; // npts x 3 (GGA only)
            Eigen::VectorXd wvt; // npts (meta-GGA only)
        };

        constexpr Eigen::Index kXCGradientBins = 64; // fixed: the sum order must not depend on threads

        // Shared RKS/UKS driver. Per point, vtmp_q = g_q aow^T (+ aow_q phi^T
        // for GGA) is only ever contracted with P (symmetric). Per block that is
        // E_q = g_q o (A P) + A_q o (Phi P) (elementwise, n x nb): its row sums
        // are the owner-atom term, its column sums the basis-function-motion
        // term of each AO. No nb x nb accumulator is needed.
        template <class AOGrid>
        std::expected<Eigen::MatrixXd, std::string> xc_nuclear_gradient(
            const HartreeFock::Molecule &mol,
            const HartreeFock::Basis &basis,
            const MolecularGrid &grid,
            const AOGrid &ao,
            const XCGridEvaluation &xc,
            const std::vector<XCGradientChannel> &channels,
            bool gga,
            bool meta = false)
        {
            auto atoms_bf = atom_bf_lists(mol, basis);
            if (!atoms_bf)
                return std::unexpected(atoms_bf.error());

            const Eigen::Index nb = ao.nbasis();
            const Eigen::Index npts = ao.npoints();
            const Eigen::Index natoms = static_cast<Eigen::Index>(mol.natoms);
            constexpr int hidx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

            // Determinism: blocks go into a fixed number of bins of contiguous
            // blocks (independent of the thread count); each bin is summed
            // serially in block order, and the bins in bin order.
            const Eigen::Index nblocks = ao_block_count(npts);
            const Eigen::Index nbins = std::min<Eigen::Index>(kXCGradientBins, std::max<Eigen::Index>(nblocks, 1));
            const Eigen::Index blocks_per_bin = (nblocks + nbins - 1) / std::max<Eigen::Index>(nbins, 1);
            std::vector<Eigen::MatrixXd> grad_bin(nbins), bf_bin(nbins); // natoms x 3, nb x 3 (per-AO basis motion)
            std::vector<std::string> err_bin(nbins);

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (Eigen::Index bin = 0; bin < nbins; ++bin)
            {
                Eigen::MatrixXd &grad = grad_bin[bin];
                Eigen::MatrixXd &bf_t = bf_bin[bin];
                grad.setZero(natoms, 3);
                bf_t.setZero(nb, 3);
                Eigen::MatrixXd A, Aq, AP, phiP, E, owner_t, P_sub;
                std::array<Eigen::MatrixXd, 3> gP; // meta-GGA: g_k P
                std::array<Eigen::MatrixXd, 6> h;  // xx xy xz yy yz zz
                MolecularGrid block_grid;          // GGA: this block's points, for its AO Hessian

                const Eigen::Index b_end = std::min(nblocks, (bin + 1) * blocks_per_bin);
                for (Eigen::Index b = bin * blocks_per_bin; b < b_end && err_bin[bin].empty(); ++b)
                {
                    // A screened block works on its kept AOs only: every
                    // product below is zero on the others. Zero-copy views.
                    const AOBlockView blk = ao.block(b);
                    const Eigen::Index p0 = blk.p0;
                    const Eigen::Index n = blk.n;
                    const auto &phi = blk.phi;
                    const auto &g = blk.grad;
                    if (gga)
                    {
                        block_grid.points = grid.points.middleRows(p0, n);
                        auto hess = evaluate_ao_hessian_on_grid(basis, block_grid, blk.cols);
                        if (!hess)
                        {
                            err_bin[bin] = "DFT XC gradient: AO Hessian failed: " + hess.error();
                            break;
                        }
                        h = {std::move(hess->h_xx), std::move(hess->h_xy), std::move(hess->h_xz),
                             std::move(hess->h_yy), std::move(hess->h_yz), std::move(hess->h_zz)};
                    }
                    owner_t.setZero(n, 3);

                    for (std::size_t c = 0; c < channels.size(); ++c)
                    {
                        const auto &ch = channels[c];
                        if (blk.cols)
                            P_sub = ch.P(*blk.cols, *blk.cols);
                        const Eigen::MatrixXd &P = blk.cols ? P_sub : ch.P;
                        const auto wv0 = ch.wv0.segment(p0, n).asDiagonal();
                        A = wv0 * phi;
                        if (gga)
                            for (int k = 0; k < 3; ++k)
                                A.noalias() += ch.wvg.col(k).segment(p0, n).asDiagonal() * g[k];
                        AP.noalias() = A * P;
                        if (gga)
                            phiP.noalias() = phi * P;
                        if (meta)
                            for (int k = 0; k < 3; ++k)
                                gP[k].noalias() = g[k] * P;

                        for (int q = 0; q < 3; ++q)
                        {
                            E = g[q].cwiseProduct(AP);
                            if (gga)
                            {
                                Aq = wv0 * g[q];
                                for (int k = 0; k < 3; ++k)
                                    Aq.noalias() += ch.wvg.col(k).segment(p0, n).asDiagonal() * h[hidx[q][k]];
                                E += Aq.cwiseProduct(phiP);
                            }
                            if (meta)
                            {
                                const auto wvt = ch.wvt.segment(p0, n).asDiagonal();
                                for (int k = 0; k < 3; ++k)
                                {
                                    Aq.noalias() = wvt * h[hidx[q][k]];
                                    E += Aq.cwiseProduct(gP[k]);
                                }
                            }
                            owner_t.col(q) += E.rowwise().sum();
                            if (blk.cols)
                                bf_t(*blk.cols, q) += E.colwise().sum().transpose();
                            else
                                bf_t.col(q) += E.colwise().sum().transpose();
                        }
                    }

                    for (Eigen::Index i = 0; i < n; ++i)
                    {
                        const Eigen::Index ip = p0 + i;
                        if (grid.points(ip, 3) == 0.0)
                            continue;
                        const Eigen::Index owner = grid.owner(ip);
                        grad.row(owner) += 2.0 * owner_t.row(i);

                        const double w_ed = grid.atomic_weights(ip) * xc.energy_density(ip);
                        if (w_ed != 0.0)
                        {
                            auto dpartition = becke_partition_owner_derivatives(grid, mol, ip);
                            if (!dpartition)
                            {
                                err_bin[bin] = dpartition.error();
                                break;
                            }
                            grad += w_ed * (*dpartition);
                        }
                    }
                }
            }

            Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(natoms, 3);
            Eigen::MatrixXd bf_t = Eigen::MatrixXd::Zero(nb, 3);
            for (Eigen::Index bin = 0; bin < nbins; ++bin)
            {
                if (!err_bin[bin].empty())
                    return std::unexpected(err_bin[bin]);
                grad += grad_bin[bin];
                bf_t += bf_bin[bin];
            }

            // Basis-function-motion term, gathered onto the atom carrying each AO.
            for (std::size_t atom_A = 0; atom_A < mol.natoms; ++atom_A)
                for (int mu : (*atoms_bf)[atom_A])
                    grad.row(static_cast<Eigen::Index>(atom_A)) -= 2.0 * bf_t.row(mu);

            return grad;
        }

        // Zero the weights of points the quadrature drops, so a non-finite XC
        // value there cannot reach the block GEMMs (the old loop skipped them).
        void mask_zero_weight(const Eigen::VectorXd &w, XCGradientChannel &ch)
        {
            for (Eigen::Index p = 0; p < w.size(); ++p)
                if (w(p) == 0.0)
                {
                    ch.wv0(p) = 0.0;
                    if (ch.wvg.size() != 0)
                        ch.wvg.row(p).setZero();
                    if (ch.wvt.size() != 0)
                        ch.wvt(p) = 0.0;
                }
        }
    } // namespace

    namespace
    {
    template <class AOGrid>
    std::expected<Eigen::MatrixXd, std::string>
    xc_gradient_rks(
        const HartreeFock::Molecule &mol,
        const HartreeFock::Basis &basis,
        const MolecularGrid &grid,
        const AOGrid &ao,
        const XCGridEvaluation &xc,
        const Eigen::Ref<const Eigen::MatrixXd> &density_restricted)
    {
        if (xc.density.polarized)
            return std::unexpected("compute_xc_nuclear_gradient_rks requires spin-unpolarized XC density");

        if (grid.points.rows() != ao.npoints())
            return std::unexpected("molecular grid point count mismatch in XC gradient");

        const Eigen::Index nb = ao.nbasis();
        if (density_restricted.rows() != nb || density_restricted.cols() != nb)
            return std::unexpected("restricted density dimension mismatch for XC gradient");

        const bool gga = xc.vsigma.cols() >= 1;
        const bool meta = xc.vtau.cols() >= 1;
        if (meta && !gga)
            return std::unexpected("meta-GGA XC gradient expects vsigma alongside vtau");
        const Eigen::VectorXd w = grid.points.col(3);

        XCGradientChannel ch;
        ch.P = 0.5 * (density_restricted + density_restricted.transpose());
        // LDA's term is g_q aow^T alone; GGA splits vrho over two terms.
        ch.wv0 = w.cwiseProduct(xc.vrho.col(0)) * (gga ? 0.5 : 1.0);
        if (gga)
        {
            const Eigen::VectorXd s = 2.0 * w.cwiseProduct(xc.vsigma.col(0));
            ch.wvg.resize(w.size(), 3);
            ch.wvg.col(0) = s.cwiseProduct(xc.density.total.grad_x);
            ch.wvg.col(1) = s.cwiseProduct(xc.density.total.grad_y);
            ch.wvg.col(2) = s.cwiseProduct(xc.density.total.grad_z);
        }
        if (meta)
            ch.wvt = 0.5 * w.cwiseProduct(xc.vtau.col(0));
        mask_zero_weight(w, ch);

        return xc_nuclear_gradient(mol, basis, grid, ao, xc, {std::move(ch)}, gga, meta);
    }

    template <class AOGrid>
    std::expected<Eigen::MatrixXd, std::string>
    xc_gradient_uks(
        const HartreeFock::Molecule &mol,
        const HartreeFock::Basis &basis,
        const MolecularGrid &grid,
        const AOGrid &ao,
        const XCGridEvaluation &xc,
        const Eigen::Ref<const Eigen::MatrixXd> &density_alpha,
        const Eigen::Ref<const Eigen::MatrixXd> &density_beta)
    {
        if (!xc.density.polarized)
            return std::unexpected("compute_xc_nuclear_gradient_uks requires polarized XC density");

        if (xc.vrho.cols() != 2)
            return std::unexpected("polarized XC gradient expects vrho with two columns");

        const Eigen::Index nb = ao.nbasis();
        if (density_alpha.rows() != nb || density_beta.rows() != nb)
            return std::unexpected("UKS density dimension mismatch for XC gradient");

        const bool gga = xc.vsigma.cols() == 3;
        const bool meta = xc.vtau.cols() == 2;
        if (meta && !gga)
            return std::unexpected("meta-GGA XC gradient expects vsigma alongside vtau");
        const Eigen::VectorXd w = grid.points.col(3);

        std::vector<XCGradientChannel> channels(2);
        channels[0].P = 0.5 * (density_alpha + density_alpha.transpose());
        channels[1].P = 0.5 * (density_beta + density_beta.transpose());
        for (int s = 0; s < 2; ++s)
            channels[s].wv0 = w.cwiseProduct(xc.vrho.col(s)) * (gga ? 0.5 : 1.0);
        if (gga)
        {
            // coeff_a = 2 vs_aa grad_a + vs_ab grad_b; coeff_b = vs_ab grad_a + 2 vs_bb grad_b.
            const auto &da = xc.density.alpha;
            const auto &db = xc.density.beta;
            const std::array<const Eigen::VectorXd *, 3> ga = {&da.grad_x, &da.grad_y, &da.grad_z};
            const std::array<const Eigen::VectorXd *, 3> gb = {&db.grad_x, &db.grad_y, &db.grad_z};
            const Eigen::VectorXd aa = 2.0 * w.cwiseProduct(xc.vsigma.col(0));
            const Eigen::VectorXd ab = w.cwiseProduct(xc.vsigma.col(1));
            const Eigen::VectorXd bb = 2.0 * w.cwiseProduct(xc.vsigma.col(2));
            channels[0].wvg.resize(w.size(), 3);
            channels[1].wvg.resize(w.size(), 3);
            for (int k = 0; k < 3; ++k)
            {
                channels[0].wvg.col(k) = aa.cwiseProduct(*ga[k]) + ab.cwiseProduct(*gb[k]);
                channels[1].wvg.col(k) = ab.cwiseProduct(*ga[k]) + bb.cwiseProduct(*gb[k]);
            }
        }
        if (meta)
            for (int s = 0; s < 2; ++s)
                channels[s].wvt = 0.5 * w.cwiseProduct(xc.vtau.col(s));
        for (auto &ch : channels)
            mask_zero_weight(w, ch);

        return xc_nuclear_gradient(mol, basis, grid, ao, xc, channels, gga, meta);
    }
    } // namespace

    std::expected<Eigen::MatrixXd, std::string>
    compute_xc_nuclear_gradient_rks(const HartreeFock::Molecule &mol, const HartreeFock::Basis &basis,
                                    const MolecularGrid &grid, const AOGridEvaluation &ao,
                                    const XCGridEvaluation &xc, const Eigen::Ref<const Eigen::MatrixXd> &density_restricted)
    {
        return xc_gradient_rks(mol, basis, grid, ao, xc, density_restricted);
    }

    std::expected<Eigen::MatrixXd, std::string>
    compute_xc_nuclear_gradient_rks(const HartreeFock::Molecule &mol, const HartreeFock::Basis &basis,
                                    const MolecularGrid &grid, const ScreenedAOGrid &ao,
                                    const XCGridEvaluation &xc, const Eigen::Ref<const Eigen::MatrixXd> &density_restricted)
    {
        return xc_gradient_rks(mol, basis, grid, ao, xc, density_restricted);
    }

    std::expected<Eigen::MatrixXd, std::string>
    compute_xc_nuclear_gradient_uks(const HartreeFock::Molecule &mol, const HartreeFock::Basis &basis,
                                    const MolecularGrid &grid, const AOGridEvaluation &ao,
                                    const XCGridEvaluation &xc, const Eigen::Ref<const Eigen::MatrixXd> &density_alpha,
                                    const Eigen::Ref<const Eigen::MatrixXd> &density_beta)
    {
        return xc_gradient_uks(mol, basis, grid, ao, xc, density_alpha, density_beta);
    }

    std::expected<Eigen::MatrixXd, std::string>
    compute_xc_nuclear_gradient_uks(const HartreeFock::Molecule &mol, const HartreeFock::Basis &basis,
                                    const MolecularGrid &grid, const ScreenedAOGrid &ao,
                                    const XCGridEvaluation &xc, const Eigen::Ref<const Eigen::MatrixXd> &density_alpha,
                                    const Eigen::Ref<const Eigen::MatrixXd> &density_beta)
    {
        return xc_gradient_uks(mol, basis, grid, ao, xc, density_alpha, density_beta);
    }


    std::expected<Eigen::MatrixXd, std::string> compute_vv10_coordinate_gradient(
        const HartreeFock::Molecule &mol,
        const MolecularGrid &grid,
        const DensityChannelOnGrid &total,
        double b, double C)
    {
        const Eigen::Index n = grid.points.rows();
        const Eigen::Index natoms = static_cast<Eigen::Index>(mol.natoms);
        if (total.npoints() != n || grid.owner.size() != n)
            return std::unexpected("VV10 gradient: grid and density point counts disagree");
        constexpr double thresh = 1e-8;
        const double pi = 3.14159265358979323846;
        const double pi43 = 4.0 * pi / 3.0;
        const double kvv = b * 1.5 * pi * std::pow(9.0 * pi, -1.0 / 6.0);
        const Eigen::VectorXd sigma = total.gradient_squared();

        std::vector<Eigen::Index> pts;
        for (Eigen::Index p = 0; p < n; ++p)
            if (total.rho(p) >= thresh)
                pts.push_back(p);
        const std::size_t np = pts.size();
        std::vector<double> x(np), y(np), z(np), w0(np), k(np), rw(np);
        std::vector<int> owner(np);
        for (std::size_t j = 0; j < np; ++j)
        {
            const Eigen::Index p = pts[j];
            const double r = total.rho(p);
            x[j] = grid.points(p, 0), y[j] = grid.points(p, 1), z[j] = grid.points(p, 2);
            double t = sigma(p) / (r * r);
            t = C * t * t;
            w0[j] = std::sqrt(t + pi43 * r);
            k[j] = kvv * std::pow(r, 1.0 / 6.0);
            rw[j] = r * grid.points(p, 3);
            owner[j] = grid.owner(p);
        }
        // Per point, then summed by owner in point order: no cross-thread
        // reduction, thread-count invariant.
        Eigen::MatrixXd per_point = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(np), 3);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (std::size_t i = 0; i < np; ++i)
        {
            double gx = 0.0, gy = 0.0, gz = 0.0;
            const double xi = x[i], yi = y[i], zi = z[i], w0i = w0[i], ki = k[i];
            const int oi = owner[i];
            for (std::size_t j = 0; j < np; ++j)
            {
                if (owner[j] == oi)
                    continue;
                const double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double g = r2 * w0i + ki;
                const double w0j = w0[j];
                const double gp = r2 * w0j + k[j];
                const double gt = g + gp;
                const double inv = 1.0 / (g * gp * gt);
                // Exact 1-division identity: w0i/g + w0j/gp + (w0i+w0j)/gt
                // = (gt*(w0i*gp + w0j*g) + (w0i + w0j)*g*gp) * inv.
                const double dphi = (1.5 * inv * inv) * (gt * (w0i * gp + w0j * g) + (w0i + w0j) * g * gp);
                const double f = 2.0 * rw[j] * dphi;
                gx += f * dx, gy += f * dy, gz += f * dz;
            }
            per_point(static_cast<Eigen::Index>(i), 0) = rw[i] * gx;
            per_point(static_cast<Eigen::Index>(i), 1) = rw[i] * gy;
            per_point(static_cast<Eigen::Index>(i), 2) = rw[i] * gz;
        }
        Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(natoms, 3);
        for (std::size_t i = 0; i < np; ++i)
        {
            if (owner[i] < 0 || owner[i] >= natoms)
                return std::unexpected("VV10 gradient: grid point without a valid owner atom");
            grad.row(owner[i]) += per_point.row(static_cast<Eigen::Index>(i));
        }
        return grad;
    }
} // namespace DFT::Gradient
