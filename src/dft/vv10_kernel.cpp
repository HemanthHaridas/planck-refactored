#include "vv10_kernel.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "xc_grid.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace DFT
{
    namespace
    {
        struct ClusterNode
        {
            // Contiguous slice [begin, end) in the active-point reordered arrays.
            std::size_t begin = 0;
            std::size_t end = 0;
            int left = -1;
            int right = -1;
            int depth = 0;
            Eigen::Vector3d bmin = Eigen::Vector3d::Zero();
            Eigen::Vector3d bmax = Eigen::Vector3d::Zero();
            double diam = 0.0;

            [[nodiscard]] bool is_leaf() const noexcept { return left < 0; }
            [[nodiscard]] std::size_t size() const noexcept { return end - begin; }
        };

        struct FarBlock
        {
            int node_a = -1;
            int node_b = -1;
            // K_AB ≈ U * V^T (3*|A| x r and 3*|B| x r); K_BA = V * U^T.
            Eigen::MatrixXd U;
            Eigen::MatrixXd V;
        };

        struct IncidentFar
        {
            std::size_t block_idx = 0;
            bool is_side_a = true; // true: target is node_a (Y_a += U * V^T X_b)
        };

        double box_distance(const ClusterNode &a, const ClusterNode &b) noexcept
        {
            double d2 = 0.0;
            for (int c = 0; c < 3; ++c)
            {
                double d = 0.0;
                if (a.bmax(c) < b.bmin(c))
                    d = b.bmin(c) - a.bmax(c);
                else if (b.bmax(c) < a.bmin(c))
                    d = a.bmin(c) - b.bmax(c);
                d2 += d * d;
            }
            return std::sqrt(d2);
        }

        void compute_bounds(const std::vector<Eigen::Index> &order,
                            std::size_t begin, std::size_t end,
                            const Eigen::MatrixXd &points,
                            Eigen::Vector3d &bmin, Eigen::Vector3d &bmax)
        {
            bmin.setConstant(std::numeric_limits<double>::infinity());
            bmax.setConstant(-std::numeric_limits<double>::infinity());
            for (std::size_t k = begin; k < end; ++k)
            {
                const Eigen::Index p = order[k];
                for (int c = 0; c < 3; ++c)
                {
                    const double v = points(p, c);
                    if (v < bmin(c))
                        bmin(c) = v;
                    if (v > bmax(c))
                        bmax(c) = v;
                }
            }
        }

        // Recursive median-split binary cluster tree over active grid points.
        // Retains all internal nodes so admissible subtrees interact as single
        // H-matrix blocks (O(L log L) blocks instead of O(L^2) leaf pairs).
        int build_cluster_tree(std::vector<Eigen::Index> &order,
                               std::size_t begin, std::size_t end,
                               int depth,
                               const Eigen::MatrixXd &points,
                               std::size_t max_leaf_size,
                               std::vector<ClusterNode> &nodes)
        {
            const int id = static_cast<int>(nodes.size());
            nodes.push_back(ClusterNode{});
            Eigen::Vector3d bmin, bmax;
            compute_bounds(order, begin, end, points, bmin, bmax);
            const Eigen::Vector3d extent = bmax - bmin;
            const double diam = extent.norm();
            nodes[static_cast<std::size_t>(id)] = ClusterNode{begin, end, -1, -1, depth, bmin, bmax, diam};

            if (end - begin <= max_leaf_size || diam <= 1e-12)
                return id;

            int axis = 0;
            if (extent(1) > extent(axis))
                axis = 1;
            if (extent(2) > extent(axis))
                axis = 2;
            const std::size_t mid = begin + (end - begin) / 2;
            std::nth_element(
                order.begin() + static_cast<std::ptrdiff_t>(begin),
                order.begin() + static_cast<std::ptrdiff_t>(mid),
                order.begin() + static_cast<std::ptrdiff_t>(end),
                [&](Eigen::Index a, Eigen::Index b) { return points(a, axis) < points(b, axis); });

            const int left = build_cluster_tree(order, begin, mid, depth + 1, points, max_leaf_size, nodes);
            const int right = build_cluster_tree(order, mid, end, depth + 1, points, max_leaf_size, nodes);
            nodes[static_cast<std::size_t>(id)].left = left;
            nodes[static_cast<std::size_t>(id)].right = right;
            return id;
        }

        void collect_leaves(int u, const std::vector<ClusterNode> &nodes, std::vector<int> &out)
        {
            const ClusterNode &nu = nodes[static_cast<std::size_t>(u)];
            if (nu.is_leaf())
            {
                out.push_back(u);
                return;
            }
            collect_leaves(nu.left, nodes, out);
            collect_leaves(nu.right, nodes, out);
        }

        // Emits all canonical leaf pairs (la <= lb) underneath node pair (u, v).
        void emit_leaf_pairs(int u, int v,
                             const std::vector<ClusterNode> &nodes,
                             std::vector<std::pair<int, int>> &near_pairs)
        {
            std::vector<int> lu, lv;
            collect_leaves(u, nodes, lu);
            if (u == v)
            {
                for (std::size_t i = 0; i < lu.size(); ++i)
                    for (std::size_t j = i; j < lu.size(); ++j)
                        near_pairs.emplace_back(lu[i], lu[j]);
                return;
            }
            collect_leaves(v, nodes, lv);
            for (int a : lu)
                for (int b : lv)
                    near_pairs.emplace_back(std::min(a, b), std::max(a, b));
        }

        // Top-down symmetric block-cluster classification (u <= v).
        void classify_pair(int u, int v,
                           const std::vector<ClusterNode> &nodes,
                           bool use_octree,
                           double eta,
                           std::vector<std::pair<int, int>> &near_pairs,
                           std::vector<std::pair<int, int>> &far_candidates)
        {
            if (u > v)
                std::swap(u, v);
            const ClusterNode &nu = nodes[static_cast<std::size_t>(u)];
            const ClusterNode &nv = nodes[static_cast<std::size_t>(v)];

            if (use_octree && u != v)
            {
                const double dist = box_distance(nu, nv);
                const double max_d = std::max(nu.diam, nv.diam);
                if (dist > 0.0 && max_d <= eta * dist)
                {
                    far_candidates.emplace_back(u, v);
                    return;
                }
            }

            if (nu.is_leaf() && nv.is_leaf())
            {
                near_pairs.emplace_back(u, v);
                return;
            }

            if (u == v)
            {
                classify_pair(nu.left, nu.left, nodes, use_octree, eta, near_pairs, far_candidates);
                classify_pair(nu.left, nu.right, nodes, use_octree, eta, near_pairs, far_candidates);
                classify_pair(nu.right, nu.right, nodes, use_octree, eta, near_pairs, far_candidates);
                return;
            }

            // Split the non-leaf with larger diameter (keeps block aspect ratio balanced).
            const bool split_u = !nu.is_leaf() && (nv.is_leaf() || nu.diam >= nv.diam);
            if (split_u)
            {
                classify_pair(nu.left, v, nodes, use_octree, eta, near_pairs, far_candidates);
                classify_pair(nu.right, v, nodes, use_octree, eta, near_pairs, far_candidates);
            }
            else
            {
                classify_pair(u, nv.left, nodes, use_octree, eta, near_pairs, far_candidates);
                classify_pair(u, nv.right, nodes, use_octree, eta, near_pairs, far_candidates);
            }
        }

        // Adds a block's product, over its kept AOs, into the nb x (nch nb)
        // accumulator (same layout as analytic_hessian.cpp).
        template <class Product>
        void add_block_product(Eigen::MatrixXd &Z, const AOBlockView &blk, Eigen::Index nbasis,
                               Eigen::Index nch, Eigen::MatrixXd &scratch, const Product &product)
        {
            const Eigen::Index kc = blk.ncols();
            if (kc == nbasis)
            {
                Z.noalias() += product;
                return;
            }
            scratch.noalias() = product;
            const auto &cols = *blk.cols;
            for (Eigen::Index t = 0; t < nch; ++t)
                for (Eigen::Index j = 0; j < kc; ++j)
                {
                    auto dst = Z.col(t * nbasis + cols[static_cast<std::size_t>(j)]);
                    const auto src = scratch.col(t * kc + j);
                    for (Eigen::Index i = 0; i < kc; ++i)
                        dst(cols[static_cast<std::size_t>(i)]) += src(i);
                }
        }
    } // namespace

    struct VV10KernelData
    {
        std::shared_ptr<const ScreenedAOGrid> ao;
        Eigen::Index total_points = 0;
        Eigen::Index nbasis = 0;

        // Active points, reordered into contiguous spatial cluster slices.
        std::vector<Eigen::Index> active_to_grid;
        std::vector<Eigen::Index> grid_to_active;

        // Coordinates, quadrature weights, and ground-state local quantities.
        std::vector<double> x, y, z, w;
        std::vector<double> rho, gx, gy, gz;
        std::vector<double> k, dk_dr, d2k_dr2;
        std::vector<double> w0, dw0_dr, dw0_ds, d2w0_dr2, d2w0_drds, d2w0_ds2;
        std::vector<double> F, U, W, A, B, C_g;
        std::vector<double> vsigma0;

        // Cluster tree, near-field leaf pairs (la <= lb), and tree-to-tree far blocks (u < v).
        std::vector<ClusterNode> nodes;
        std::vector<std::pair<int, int>> near_pairs;
        std::vector<FarBlock> far_blocks;

        // Depth-grouped node schedule for lock-free single-buffer Y_far accumulation:
        // nodes at the same depth have strictly disjoint [begin, end) ranges.
        std::vector<std::vector<int>> nodes_by_depth;
        std::vector<std::vector<IncidentFar>> incident_far;

        VV10KernelStats stats;
    };

    namespace
    {
        // Partial-pivoting ACA on the physically weighted 3|A| x 3|B| block
        //   M_tilde(r, c) = scale_a(r) * K_AB(r, c) * scale_b(c)
        // Returns true if converged within max_rank and compression saves work;
        // fills unscaled U = D_A^{-1} U_tilde and V = D_B^{-1} V_tilde so that
        // K_AB ≈ U * V^T and K_BA ≈ V * U^T exactly.
        bool compress_far_block_aca(
            const VV10KernelData &d,
            const ClusterNode &la,
            const ClusterNode &lb,
            const std::vector<double> &chan_scale,
            double tol,
            int max_rank,
            Eigen::MatrixXd &U_out,
            Eigen::MatrixXd &V_out)
        {
            const std::size_t na = la.size();
            const std::size_t nb = lb.size();
            const Eigen::Index m = static_cast<Eigen::Index>(3 * na);
            const Eigen::Index n = static_cast<Eigen::Index>(3 * nb);
            const int rmax = std::min<int>({max_rank, static_cast<int>(m), static_cast<int>(n)});
            if (rmax <= 0)
                return false;

            auto eval_row = [&](Eigen::Index row, Eigen::VectorXd &out)
            {
                const std::size_t ia = la.begin + static_cast<std::size_t>(row / 3);
                const int ci = static_cast<int>(row % 3);
                const double xi = d.x[ia], yi = d.y[ia], zi = d.z[ia], wi0 = d.w0[ia], ki = d.k[ia];
                const double sa = chan_scale[3 * ia + static_cast<std::size_t>(ci)];
                out.resize(n);
                for (std::size_t jb = 0; jb < nb; ++jb)
                {
                    const std::size_t j = lb.begin + jb;
                    const double dx = xi - d.x[j], dy = yi - d.y[j], dz = zi - d.z[j];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double gi = wi0 * r2 + ki;
                    const double gj = d.w0[j] * r2 + d.k[j];
                    const double gt = gi + gj;
                    const double inv_gi = 1.0 / gi;
                    const double inv_gj = 1.0 / gj;
                    const double inv_gt = 1.0 / gt;
                    const double phi = -1.5 * inv_gi * inv_gj * inv_gt;
                    double k0, k1, k2;
                    if (ci == 0)
                    {
                        const double phi_gj = -phi * (inv_gj + inv_gt);
                        k0 = phi;
                        k1 = phi_gj;
                        k2 = r2 * phi_gj;
                    }
                    else
                    {
                        const double phi_gi = -phi * (inv_gi + inv_gt);
                        const double phi_gigj =
                            phi * (inv_gi * inv_gj + inv_gi * inv_gt + inv_gj * inv_gt + 2.0 * inv_gt * inv_gt);
                        const double r2_scale = (ci == 2) ? r2 : 1.0;
                        k0 = r2_scale * phi_gi;
                        k1 = r2_scale * phi_gigj;
                        k2 = r2_scale * r2 * phi_gigj;
                    }
                    const Eigen::Index c0 = static_cast<Eigen::Index>(3 * jb);
                    out(c0 + 0) = sa * k0 * chan_scale[3 * j + 0];
                    out(c0 + 1) = sa * k1 * chan_scale[3 * j + 1];
                    out(c0 + 2) = sa * k2 * chan_scale[3 * j + 2];
                }
            };

            auto eval_col = [&](Eigen::Index col, Eigen::VectorXd &out)
            {
                const std::size_t jb = lb.begin + static_cast<std::size_t>(col / 3);
                const int cj = static_cast<int>(col % 3);
                const double xj = d.x[jb], yj = d.y[jb], zj = d.z[jb], wj0 = d.w0[jb], kj = d.k[jb];
                const double sb = chan_scale[3 * jb + static_cast<std::size_t>(cj)];
                out.resize(m);
                for (std::size_t ia = 0; ia < na; ++ia)
                {
                    const std::size_t i = la.begin + ia;
                    const double dx = d.x[i] - xj, dy = d.y[i] - yj, dz = d.z[i] - zj;
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    const double gi = d.w0[i] * r2 + d.k[i];
                    const double gj = wj0 * r2 + kj;
                    const double gt = gi + gj;
                    const double inv_gi = 1.0 / gi;
                    const double inv_gj = 1.0 / gj;
                    const double inv_gt = 1.0 / gt;
                    const double phi = -1.5 * inv_gi * inv_gj * inv_gt;
                    double k0, k1, k2;
                    if (cj == 0)
                    {
                        const double phi_gi = -phi * (inv_gi + inv_gt);
                        k0 = phi;
                        k1 = phi_gi;
                        k2 = r2 * phi_gi;
                    }
                    else
                    {
                        const double phi_gj = -phi * (inv_gj + inv_gt);
                        const double phi_gigj =
                            phi * (inv_gi * inv_gj + inv_gi * inv_gt + inv_gj * inv_gt + 2.0 * inv_gt * inv_gt);
                        const double r2_scale = (cj == 2) ? r2 : 1.0;
                        k0 = r2_scale * phi_gj;
                        k1 = r2_scale * phi_gigj;
                        k2 = r2_scale * r2 * phi_gigj;
                    }
                    const Eigen::Index r0 = static_cast<Eigen::Index>(3 * ia);
                    out(r0 + 0) = chan_scale[3 * i + 0] * k0 * sb;
                    out(r0 + 1) = chan_scale[3 * i + 1] * k1 * sb;
                    out(r0 + 2) = chan_scale[3 * i + 2] * k2 * sb;
                }
            };

            std::vector<Eigen::VectorXd> u_cols;
            std::vector<Eigen::VectorXd> v_cols;
            u_cols.reserve(static_cast<std::size_t>(rmax));
            v_cols.reserve(static_cast<std::size_t>(rmax));
            std::vector<bool> used_row(static_cast<std::size_t>(m), false);
            std::vector<bool> used_col(static_cast<std::size_t>(n), false);

            Eigen::Index pivot_row = 0;
            double best_init = -1.0;
            for (Eigen::Index r = 0; r < m; ++r)
            {
                const std::size_t ia = la.begin + static_cast<std::size_t>(r / 3);
                const double s = chan_scale[3 * ia + static_cast<std::size_t>(r % 3)];
                if (s > best_init)
                {
                    best_init = s;
                    pivot_row = r;
                }
            }

            double frob2 = 0.0;
            Eigen::VectorXd row_vec, col_vec;
            bool converged = false;

            for (int step = 0; step < rmax; ++step)
            {
                bool found_row = false;
                for (int tries = 0; tries < 4; ++tries)
                {
                    if (used_row[static_cast<std::size_t>(pivot_row)])
                    {
                        Eigen::Index next_r = -1;
                        for (Eigen::Index r = 0; r < m; ++r)
                            if (!used_row[static_cast<std::size_t>(r)])
                            {
                                next_r = r;
                                break;
                            }
                        if (next_r < 0)
                            break;
                        pivot_row = next_r;
                    }
                    used_row[static_cast<std::size_t>(pivot_row)] = true;
                    eval_row(pivot_row, row_vec);
                    for (std::size_t l = 0; l < u_cols.size(); ++l)
                        row_vec.noalias() -= u_cols[l](pivot_row) * v_cols[l];
                    if (row_vec.lpNorm<Eigen::Infinity>() > 1e-30)
                    {
                        found_row = true;
                        break;
                    }
                }
                if (!found_row)
                {
                    converged = true;
                    break;
                }

                Eigen::Index pivot_col = -1;
                double max_abs = 0.0;
                for (Eigen::Index c = 0; c < n; ++c)
                {
                    if (used_col[static_cast<std::size_t>(c)])
                        continue;
                    const double a = std::abs(row_vec(c));
                    if (a > max_abs)
                    {
                        max_abs = a;
                        pivot_col = c;
                    }
                }
                if (pivot_col < 0 || max_abs <= 1e-30)
                {
                    converged = true;
                    break;
                }
                used_col[static_cast<std::size_t>(pivot_col)] = true;

                Eigen::VectorXd v = row_vec / row_vec(pivot_col);
                eval_col(pivot_col, col_vec);
                for (std::size_t l = 0; l < u_cols.size(); ++l)
                    col_vec.noalias() -= v_cols[l](pivot_col) * u_cols[l];
                Eigen::VectorXd u = col_vec;

                const double u2 = u.squaredNorm();
                const double v2 = v.squaredNorm();
                const double uv2 = u2 * v2;
                double cross = 0.0;
                for (std::size_t l = 0; l < u_cols.size(); ++l)
                    cross += u_cols[l].dot(u) * v_cols[l].dot(v);
                frob2 += 2.0 * cross + uv2;
                if (frob2 < 0.0)
                    frob2 = uv2;

                u_cols.push_back(std::move(u));
                v_cols.push_back(std::move(v));

                if (uv2 <= (tol * tol) * frob2)
                {
                    converged = true;
                    break;
                }

                Eigen::Index next_row = -1;
                double best_u = -1.0;
                const Eigen::VectorXd &ulast = u_cols.back();
                for (Eigen::Index r = 0; r < m; ++r)
                {
                    if (used_row[static_cast<std::size_t>(r)])
                        continue;
                    const double a = std::abs(ulast(r));
                    if (a > best_u)
                    {
                        best_u = a;
                        next_row = r;
                    }
                }
                if (next_row < 0)
                {
                    converged = true;
                    break;
                }
                pivot_row = next_row;
            }

            if (!converged)
                return false;

            const Eigen::Index rank = static_cast<Eigen::Index>(u_cols.size());
            if (rank * (m + n) >= static_cast<Eigen::Index>(0.45 * static_cast<double>(m) * static_cast<double>(n)))
                return false;

            U_out.resize(m, rank);
            V_out.resize(n, rank);
            for (Eigen::Index r = 0; r < rank; ++r)
            {
                U_out.col(r) = u_cols[static_cast<std::size_t>(r)];
                V_out.col(r) = v_cols[static_cast<std::size_t>(r)];
            }
            for (Eigen::Index r = 0; r < m; ++r)
            {
                const std::size_t ia = la.begin + static_cast<std::size_t>(r / 3);
                const double s = chan_scale[3 * ia + static_cast<std::size_t>(r % 3)];
                if (s > 0.0)
                    U_out.row(r) /= s;
                else
                    U_out.row(r).setZero();
            }
            for (Eigen::Index c = 0; c < n; ++c)
            {
                const std::size_t jb = lb.begin + static_cast<std::size_t>(c / 3);
                const double s = chan_scale[3 * jb + static_cast<std::size_t>(c % 3)];
                if (s > 0.0)
                    V_out.row(c) /= s;
                else
                    V_out.row(c).setZero();
            }
            return true;
        }
    } // namespace

    std::expected<VV10Kernel, std::string> prepare_vv10_kernel(
        const MolecularGrid &grid,
        std::shared_ptr<const ScreenedAOGrid> ao,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_total_density,
        double b,
        double C,
        const VV10KernelOptions &options)
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (!ao || ao->nbasis() <= 0)
            return std::unexpected("VV10 kernel: invalid screened AO grid.");
        const Eigen::Index n = ao->npoints();
        const Eigen::Index nb = ao->nbasis();
        if (grid.points.rows() != n || grid.points.cols() != 4 || !grid.points.allFinite())
            return std::unexpected("VV10 kernel: grid dimensions or coordinates invalid.");
        if (ground_total_density.rows() != nb || ground_total_density.cols() != nb ||
            !ground_total_density.allFinite())
            return std::unexpected("VV10 kernel: ground density dimensions or values invalid.");
        if (b <= 0.0 || !std::isfinite(b) || !std::isfinite(C))
            return std::unexpected("VV10 kernel: invalid (b, C) parameters.");

        auto ground = evaluate_density_on_grid(*ao, ground_total_density);
        if (!ground)
            return std::unexpected("VV10 kernel ground density: " + ground.error());

        const auto &tot = ground->total;
        const double thresh = options.density_threshold > 0.0 ? options.density_threshold : 1e-8;

        std::vector<Eigen::Index> active_order;
        active_order.reserve(static_cast<std::size_t>(n));
        for (Eigen::Index p = 0; p < n; ++p)
            if (tot.rho(p) >= thresh)
                active_order.push_back(p);

        auto data = std::make_shared<VV10KernelData>();
        data->ao = std::move(ao);
        data->total_points = n;
        data->nbasis = nb;
        data->grid_to_active.assign(static_cast<std::size_t>(n), -1);

        const std::size_t na = active_order.size();
        const std::size_t leaf_cap = static_cast<std::size_t>(std::max(16, options.octree_leaf_size));
        if (na > 0)
            build_cluster_tree(active_order, 0, na, 0, grid.points, leaf_cap, data->nodes);

        data->active_to_grid = std::move(active_order);
        for (std::size_t a = 0; a < na; ++a)
            data->grid_to_active[static_cast<std::size_t>(data->active_to_grid[a])] = static_cast<Eigen::Index>(a);

        // Precompute smooth local quantities and derivatives on active points.
        constexpr double pi = 3.14159265358979323846;
        constexpr double pi43 = 4.0 * pi / 3.0;
        const double kvv = b * 1.5 * pi * std::pow(9.0 * pi, -1.0 / 6.0);

        data->x.resize(na);
        data->y.resize(na);
        data->z.resize(na);
        data->w.resize(na);
        data->rho.resize(na);
        data->gx.resize(na);
        data->gy.resize(na);
        data->gz.resize(na);
        data->k.resize(na);
        data->dk_dr.resize(na);
        data->d2k_dr2.resize(na);
        data->w0.resize(na);
        data->dw0_dr.resize(na);
        data->dw0_ds.resize(na);
        data->d2w0_dr2.resize(na);
        data->d2w0_drds.resize(na);
        data->d2w0_ds2.resize(na);

        std::vector<double> chan_scale(3 * na, 0.0);
        for (std::size_t a = 0; a < na; ++a)
        {
            const Eigen::Index p = data->active_to_grid[a];
            const double r = tot.rho(p);
            const double gxi = tot.grad_x(p);
            const double gyi = tot.grad_y(p);
            const double gzi = tot.grad_z(p);
            const double s = gxi * gxi + gyi * gyi + gzi * gzi;
            const double wi = grid.points(p, 3);

            data->x[a] = grid.points(p, 0);
            data->y[a] = grid.points(p, 1);
            data->z[a] = grid.points(p, 2);
            data->w[a] = wi;
            data->rho[a] = r;
            data->gx[a] = gxi;
            data->gy[a] = gyi;
            data->gz[a] = gzi;

            const double ki = kvv * std::pow(r, 1.0 / 6.0);
            const double inv_r = 1.0 / r;
            const double inv_r2 = inv_r * inv_r;
            const double inv_r4 = inv_r2 * inv_r2;
            const double inv_r5 = inv_r4 * inv_r;
            const double inv_r6 = inv_r4 * inv_r2;

            data->k[a] = ki;
            data->dk_dr[a] = ki * inv_r / 6.0;
            data->d2k_dr2[a] = -5.0 * ki * inv_r2 / 36.0;

            // w0^2 = f(r, s) = C * s^2 / r^4 + (4*pi/3) * r.
            // All derivatives are C^infinity smooth at s = 0 (no division by s).
            const double f = C * s * s * inv_r4 + pi43 * r;
            const double w0i = std::sqrt(f);
            const double inv_w0 = 1.0 / w0i;
            const double inv_w03 = inv_w0 * inv_w0 * inv_w0;

            const double df_dr = -4.0 * C * s * s * inv_r5 + pi43;
            const double df_ds = 2.0 * C * s * inv_r4;
            const double d2f_dr2 = 20.0 * C * s * s * inv_r6;
            const double d2f_drds = -8.0 * C * s * inv_r5;
            const double d2f_ds2 = 2.0 * C * inv_r4;

            data->w0[a] = w0i;
            data->dw0_dr[a] = 0.5 * df_dr * inv_w0;
            data->dw0_ds[a] = 0.5 * df_ds * inv_w0;
            data->d2w0_dr2[a] = 0.5 * d2f_dr2 * inv_w0 - 0.25 * df_dr * df_dr * inv_w03;
            data->d2w0_drds[a] = 0.5 * d2f_drds * inv_w0 - 0.25 * df_dr * df_ds * inv_w03;
            data->d2w0_ds2[a] = 0.5 * d2f_ds2 * inv_w0 - 0.25 * df_ds * df_ds * inv_w03;

            const double sw = std::sqrt(std::max(0.0, wi));
            chan_scale[3 * a + 0] = sw;
            chan_scale[3 * a + 1] = sw * r * std::abs(data->dk_dr[a]);
            chan_scale[3 * a + 2] =
                sw * r * std::sqrt(data->dw0_dr[a] * data->dw0_dr[a] + 4.0 * s * data->dw0_ds[a] * data->dw0_ds[a]);
        }

        // Exact ground-state F, U, W, A, B, C_g over all active points.
        data->F.assign(na, 0.0);
        data->U.assign(na, 0.0);
        data->W.assign(na, 0.0);
        data->A.assign(na, 0.0);
        data->B.assign(na, 0.0);
        data->C_g.assign(na, 0.0);

        std::vector<double> rw(na);
        for (std::size_t a = 0; a < na; ++a)
            rw[a] = data->rho[a] * data->w[a];

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 64) if (!omp_in_parallel())
#endif
        for (std::size_t i = 0; i < na; ++i)
        {
            const double xi = data->x[i], yi = data->y[i], zi = data->z[i];
            const double wi0 = data->w0[i], ki = data->k[i];
            double Fi = 0.0, Ui = 0.0, Wi = 0.0, Ai = 0.0, Bi = 0.0, Ci = 0.0;
            for (std::size_t j = 0; j < na; ++j)
            {
                const double dx = data->x[j] - xi;
                const double dy = data->y[j] - yi;
                const double dz = data->z[j] - zi;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double gi = wi0 * r2 + ki;
                const double gj = data->w0[j] * r2 + data->k[j];
                const double gt = gi + gj;
                const double inv_gi = 1.0 / gi;
                const double inv_gt = 1.0 / gt;
                const double phi_rw = (-1.5 * rw[j]) * inv_gi / (gj * gt);
                const double s1 = inv_gi + inv_gt;
                const double phi_gi_rw = -phi_rw * s1;
                const double phi_gigi_rw = 2.0 * phi_rw * (inv_gi * inv_gi + inv_gi * inv_gt + inv_gt * inv_gt);
                Fi += phi_rw;
                Ui += phi_gi_rw;
                Wi += phi_gi_rw * r2;
                Ai += phi_gigi_rw;
                Bi += phi_gigi_rw * r2;
                Ci += phi_gigi_rw * r2 * r2;
            }
            data->F[i] = Fi;
            data->U[i] = Ui;
            data->W[i] = Wi;
            data->A[i] = Ai;
            data->B[i] = Bi;
            data->C_g[i] = Ci;
        }

        data->vsigma0.resize(na);
        for (std::size_t i = 0; i < na; ++i)
            data->vsigma0[i] = data->rho[i] * data->W[i] * data->dw0_ds[i];

        // Top-down tree-to-tree H-matrix classification.
        std::vector<std::pair<int, int>> far_candidates;
        if (!data->nodes.empty())
            classify_pair(0, 0, data->nodes, options.use_octree, options.octree_eta,
                          data->near_pairs, far_candidates);

        // Compress far candidates (largest point-pair blocks prioritized) within
        // the configured far-field memory budget.
        std::size_t far_bytes = 0;
        const std::size_t max_far_bytes = options.max_far_memory_mb * 1024ULL * 1024ULL;
        if (!far_candidates.empty())
        {
            std::sort(far_candidates.begin(), far_candidates.end(),
                      [&](const auto &p1, const auto &p2)
                      {
                          const std::size_t s1 = data->nodes[static_cast<std::size_t>(p1.first)].size() *
                                                 data->nodes[static_cast<std::size_t>(p1.second)].size();
                          const std::size_t s2 = data->nodes[static_cast<std::size_t>(p2.first)].size() *
                                                 data->nodes[static_cast<std::size_t>(p2.second)].size();
                          return s1 > s2;
                      });

            const std::size_t ncand = far_candidates.size();
            std::vector<FarBlock> compressed(ncand);
            std::vector<char> ok(ncand, 0);

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
            for (std::size_t idx = 0; idx < ncand; ++idx)
            {
                const auto [u, v] = far_candidates[idx];
                Eigen::MatrixXd U, V;
                if (compress_far_block_aca(*data,
                                           data->nodes[static_cast<std::size_t>(u)],
                                           data->nodes[static_cast<std::size_t>(v)],
                                           chan_scale, options.far_field_tol, options.max_far_rank, U, V))
                {
                    compressed[idx] = FarBlock{u, v, std::move(U), std::move(V)};
                    ok[idx] = 1;
                }
            }

            for (std::size_t idx = 0; idx < ncand; ++idx)
            {
                const auto [u, v] = far_candidates[idx];
                if (ok[idx])
                {
                    const std::size_t blk_bytes =
                        static_cast<std::size_t>(compressed[idx].U.size() + compressed[idx].V.size()) * sizeof(double);
                    if (far_bytes + blk_bytes <= max_far_bytes)
                    {
                        far_bytes += blk_bytes;
                        data->far_blocks.push_back(std::move(compressed[idx]));
                        continue;
                    }
                }
                // Demote non-converged or over-budget block to near-field leaf tiles.
                emit_leaf_pairs(u, v, data->nodes, data->near_pairs);
            }
        }

        // Build depth-grouped incident far-block schedule for lock-free single-buffer Y_far.
        if (!data->far_blocks.empty())
        {
            const std::size_t nnodes = data->nodes.size();
            data->incident_far.resize(nnodes);
            int max_depth = 0;
            for (std::size_t bidx = 0; bidx < data->far_blocks.size(); ++bidx)
            {
                const FarBlock &fb = data->far_blocks[bidx];
                data->incident_far[static_cast<std::size_t>(fb.node_a)].push_back({bidx, true});
                data->incident_far[static_cast<std::size_t>(fb.node_b)].push_back({bidx, false});
                max_depth = std::max(max_depth, data->nodes[static_cast<std::size_t>(fb.node_a)].depth);
                max_depth = std::max(max_depth, data->nodes[static_cast<std::size_t>(fb.node_b)].depth);
            }
            data->nodes_by_depth.resize(static_cast<std::size_t>(max_depth + 1));
            for (std::size_t u = 0; u < nnodes; ++u)
            {
                if (!data->incident_far[u].empty())
                    data->nodes_by_depth[static_cast<std::size_t>(data->nodes[u].depth)].push_back(
                        static_cast<int>(u));
            }
        }

        // Populate diagnostics.
        VV10KernelStats st;
        st.total_points = n;
        st.active_points = static_cast<Eigen::Index>(na);
        st.node_count = data->nodes.size();
        for (const auto &nd : data->nodes)
            if (nd.is_leaf())
                ++st.leaf_count;
        st.near_tile_pairs = data->near_pairs.size();
        st.far_block_pairs = data->far_blocks.size();
        st.far_memory_bytes = far_bytes;
        for (const auto &[la, lb] : data->near_pairs)
        {
            const std::size_t sa = data->nodes[static_cast<std::size_t>(la)].size();
            const std::size_t sb = data->nodes[static_cast<std::size_t>(lb)].size();
            st.near_point_pairs += (la == lb) ? (sa * (sa + 1) / 2) : (sa * sb);
        }
        double rank_sum = 0.0;
        for (const auto &fb : data->far_blocks)
        {
            const std::size_t sa = data->nodes[static_cast<std::size_t>(fb.node_a)].size();
            const std::size_t sb = data->nodes[static_cast<std::size_t>(fb.node_b)].size();
            st.far_point_pairs += sa * sb;
            rank_sum += static_cast<double>(fb.U.cols());
        }
        if (!data->far_blocks.empty())
            st.avg_far_rank = rank_sum / static_cast<double>(data->far_blocks.size());
        st.prepare_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        data->stats = st;

        return VV10Kernel(std::move(data));
    }

    VV10KernelStats VV10Kernel::stats() const
    {
        return data_ ? data_->stats : VV10KernelStats{};
    }

    std::expected<Eigen::MatrixXd, std::string> VV10Kernel::apply(
        const Eigen::Ref<const Eigen::MatrixXd> &trial_total_density) const
    {
        auto out = apply_batch({Eigen::MatrixXd(trial_total_density)});
        if (!out)
            return std::unexpected(out.error());
        return std::move(out->front());
    }

    std::expected<std::vector<Eigen::MatrixXd>, std::string> VV10Kernel::apply_batch(
        const std::vector<Eigen::MatrixXd> &trial_total_densities) const
    {
        if (!data_)
            return std::unexpected("VV10 kernel: moved-from or empty kernel.");
        const auto &d = *data_;
        const std::size_t k = trial_total_densities.size();
        if (k == 0)
            return std::unexpected("VV10 kernel: empty trial batch.");

        const ScreenedAOGrid &ao = *d.ao;
        const Eigen::Index npoints = d.total_points;
        const Eigen::Index nbasis = d.nbasis;
        const std::size_t na = d.active_to_grid.size();

        std::vector<DensityOnGrid> trial;
        trial.reserve(k);
        for (const auto &D : trial_total_densities)
        {
            if (D.rows() != nbasis || D.cols() != nbasis || !D.allFinite())
                return std::unexpected("VV10 kernel: invalid trial density.");
            auto t = evaluate_density_on_grid(ao, D);
            if (!t)
                return std::unexpected("VV10 kernel trial density: " + t.error());
            trial.push_back(std::move(*t));
        }

        if (na == 0)
            return std::vector<Eigen::MatrixXd>(k, Eigen::MatrixXd::Zero(nbasis, nbasis));

        // Pack trial perturbations on active points in (3*na x k) column-major
        // matrix X (for BLAS-3 far-field GEMMs) AND point-major interleaved
        // buffers for SIMD-friendly near-field loops.
        Eigen::MatrixXd X(static_cast<Eigen::Index>(3 * na), static_cast<Eigen::Index>(k));
        std::vector<double> x0(na * k), x1(na * k), x2(na * k);
        std::vector<double> dr_buf(na * k), ds_buf(na * k), dk_buf(na * k), dw_buf(na * k);

        for (std::size_t t = 0; t < k; ++t)
        {
            const auto &tr = trial[t].total;
            for (std::size_t a = 0; a < na; ++a)
            {
                const Eigen::Index p = d.active_to_grid[a];
                const double dr = tr.rho(p);
                const double ds = 2.0 * (d.gx[a] * tr.grad_x(p) + d.gy[a] * tr.grad_y(p) + d.gz[a] * tr.grad_z(p));
                const double dk = d.dk_dr[a] * dr;
                const double dw = d.dw0_dr[a] * dr + d.dw0_ds[a] * ds;

                const std::size_t idx = a * k + t;
                dr_buf[idx] = dr;
                ds_buf[idx] = ds;
                dk_buf[idx] = dk;
                dw_buf[idx] = dw;

                const double v0 = d.w[a] * dr;
                const double v1 = d.w[a] * d.rho[a] * dk;
                const double v2 = d.w[a] * d.rho[a] * dw;
                x0[idx] = v0;
                x1[idx] = v1;
                x2[idx] = v2;
                X(static_cast<Eigen::Index>(3 * a + 0), static_cast<Eigen::Index>(t)) = v0;
                X(static_cast<Eigen::Index>(3 * a + 1), static_cast<Eigen::Index>(t)) = v1;
                X(static_cast<Eigen::Index>(3 * a + 2), static_cast<Eigen::Index>(t)) = v2;
            }
        }

        std::vector<double> yF(na * k, 0.0), yU(na * k, 0.0), yW(na * k, 0.0);

        // 1. Near-field symmetric upper-triangle leaf tiles (la <= lb) in fp64.
        const std::size_t n_near = d.near_pairs.size();
        int nthreads = 1;
#ifdef USE_OPENMP
        if (!omp_in_parallel())
            nthreads = std::max(1, omp_get_max_threads());
#endif
        std::vector<std::vector<double>> locF(static_cast<std::size_t>(nthreads));
        std::vector<std::vector<double>> locU(static_cast<std::size_t>(nthreads));
        std::vector<std::vector<double>> locW(static_cast<std::size_t>(nthreads));

#ifdef USE_OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
        {
            int tid = 0;
#ifdef USE_OPENMP
            tid = omp_get_thread_num();
#endif
            auto &tF = locF[static_cast<std::size_t>(tid)];
            auto &tU = locU[static_cast<std::size_t>(tid)];
            auto &tW = locW[static_cast<std::size_t>(tid)];
            tF.assign(na * k, 0.0);
            tU.assign(na * k, 0.0);
            tW.assign(na * k, 0.0);

#ifdef USE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::size_t pair_idx = 0; pair_idx < n_near; ++pair_idx)
            {
                const auto [la_id, lb_id] = d.near_pairs[pair_idx];
                const ClusterNode &la = d.nodes[static_cast<std::size_t>(la_id)];
                const ClusterNode &lb = d.nodes[static_cast<std::size_t>(lb_id)];
                const bool same_leaf = (la_id == lb_id);

                for (std::size_t i = la.begin; i < la.end; ++i)
                {
                    const double xi = d.x[i], yi = d.y[i], zi = d.z[i];
                    const double wi0 = d.w0[i], ki = d.k[i];
                    const double *x0i = &x0[i * k];
                    const double *x1i = &x1[i * k];
                    const double *x2i = &x2[i * k];
                    double *f_i = &tF[i * k];
                    double *u_i = &tU[i * k];
                    double *w_i = &tW[i * k];

                    if (same_leaf)
                    {
                        const double inv_k = 1.0 / ki;
                        const double inv_k3 = inv_k * inv_k * inv_k;
                        const double phi = -0.75 * inv_k3;
                        const double phi_g = 1.125 * inv_k3 * inv_k;
                        const double phi_gg = -1.875 * inv_k3 * inv_k * inv_k;
                        for (std::size_t t = 0; t < k; ++t)
                        {
                            f_i[t] += phi * x0i[t] + phi_g * x1i[t];
                            u_i[t] += phi_g * x0i[t] + phi_gg * x1i[t];
                        }
                    }

                    const std::size_t j_start = same_leaf ? (i + 1) : lb.begin;
                    for (std::size_t j = j_start; j < lb.end; ++j)
                    {
                        const double dx = d.x[j] - xi;
                        const double dy = d.y[j] - yi;
                        const double dz = d.z[j] - zi;
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        const double gi = wi0 * r2 + ki;
                        const double gj = d.w0[j] * r2 + d.k[j];
                        const double gt = gi + gj;
                        const double inv_gi = 1.0 / gi;
                        const double inv_gj = 1.0 / gj;
                        const double inv_gt = 1.0 / gt;
                        const double phi = -1.5 * inv_gi * inv_gj * inv_gt;
                        const double phi_gi = -phi * (inv_gi + inv_gt);
                        const double phi_gj = -phi * (inv_gj + inv_gt);
                        const double phi_gigj =
                            phi * (inv_gi * inv_gj + inv_gi * inv_gt + inv_gj * inv_gt + 2.0 * inv_gt * inv_gt);

                        const double *x0j = &x0[j * k];
                        const double *x1j = &x1[j * k];
                        const double *x2j = &x2[j * k];
                        double *f_j = &tF[j * k];
                        double *u_j = &tU[j * k];
                        double *w_j = &tW[j * k];

                        for (std::size_t t = 0; t < k; ++t)
                        {
                            const double sj = x1j[t] + r2 * x2j[t];
                            f_i[t] += phi * x0j[t] + phi_gj * sj;
                            const double tij = phi_gi * x0j[t] + phi_gigj * sj;
                            u_i[t] += tij;
                            w_i[t] += r2 * tij;

                            const double si = x1i[t] + r2 * x2i[t];
                            f_j[t] += phi * x0i[t] + phi_gi * si;
                            const double tji = phi_gj * x0i[t] + phi_gigj * si;
                            u_j[t] += tji;
                            w_j[t] += r2 * tji;
                        }
                    }
                }
            }
        }

        for (int tid = 0; tid < nthreads; ++tid)
        {
            const auto &tF = locF[static_cast<std::size_t>(tid)];
            const auto &tU = locU[static_cast<std::size_t>(tid)];
            const auto &tW = locW[static_cast<std::size_t>(tid)];
            for (std::size_t idx = 0; idx < na * k; ++idx)
            {
                yF[idx] += tF[idx];
                yU[idx] += tU[idx];
                yW[idx] += tW[idx];
            }
        }

        // 2. Far-field symmetric tree-to-tree low-rank blocks (u < v) via BLAS-3 GEMM.
        //    Level-by-level parallel accumulation into a single Y_far buffer:
        //    nodes at the same tree depth have strictly disjoint [begin, end) slices,
        //    so updates are lock-free, deterministic, and require 1x memory (not nthreads x).
        if (!d.far_blocks.empty())
        {
            Eigen::MatrixXd Y_far =
                Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(3 * na), static_cast<Eigen::Index>(k));

            for (const auto &level_nodes : d.nodes_by_depth)
            {
                if (level_nodes.empty())
                    continue;
                const std::size_t n_lvl = level_nodes.size();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads) if (nthreads > 1 && n_lvl > 1)
#endif
                for (std::size_t idx = 0; idx < n_lvl; ++idx)
                {
                    const int u = level_nodes[idx];
                    const ClusterNode &nu = d.nodes[static_cast<std::size_t>(u)];
                    const Eigen::Index row_u = static_cast<Eigen::Index>(3 * nu.begin);
                    const Eigen::Index len_u = static_cast<Eigen::Index>(3 * nu.size());
                    auto Y_u = Y_far.middleRows(row_u, len_u);
                    Eigen::MatrixXd tmp;

                    for (const IncidentFar &inc : d.incident_far[static_cast<std::size_t>(u)])
                    {
                        const FarBlock &fb = d.far_blocks[inc.block_idx];
                        if (inc.is_side_a)
                        {
                            const ClusterNode &nv = d.nodes[static_cast<std::size_t>(fb.node_b)];
                            const Eigen::Index row_v = static_cast<Eigen::Index>(3 * nv.begin);
                            const Eigen::Index len_v = static_cast<Eigen::Index>(3 * nv.size());
                            tmp.noalias() = fb.V.transpose() * X.middleRows(row_v, len_v);
                            Y_u.noalias() += fb.U * tmp;
                        }
                        else
                        {
                            const ClusterNode &nv = d.nodes[static_cast<std::size_t>(fb.node_a)];
                            const Eigen::Index row_v = static_cast<Eigen::Index>(3 * nv.begin);
                            const Eigen::Index len_v = static_cast<Eigen::Index>(3 * nv.size());
                            tmp.noalias() = fb.U.transpose() * X.middleRows(row_v, len_v);
                            Y_u.noalias() += fb.V * tmp;
                        }
                    }
                }
            }

            for (std::size_t t = 0; t < k; ++t)
                for (std::size_t a = 0; a < na; ++a)
                {
                    const std::size_t idx = a * k + t;
                    yF[idx] += Y_far(static_cast<Eigen::Index>(3 * a + 0), static_cast<Eigen::Index>(t));
                    yU[idx] += Y_far(static_cast<Eigen::Index>(3 * a + 1), static_cast<Eigen::Index>(t));
                    yW[idx] += Y_far(static_cast<Eigen::Index>(3 * a + 2), static_cast<Eigen::Index>(t));
                }
        }

        // 3. Combine local + nonlocal variations into per-active-point
        //    (dvrho, dvsigma) and project back into the AO basis via Z + Z^T.
        std::vector<double> dvrho_buf(na * k), dvsigma_buf(na * k);
        for (std::size_t a = 0; a < na; ++a)
        {
            const double r = d.rho[a];
            const double Ui = d.U[a], Wi = d.W[a], Ai = d.A[a], Bi = d.B[a], Ci = d.C_g[a];
            const double dkr = d.dk_dr[a], d2kr = d.d2k_dr2[a];
            const double dwr = d.dw0_dr[a], dws = d.dw0_ds[a];
            const double d2wrr = d.d2w0_dr2[a], d2wrs = d.d2w0_drds[a], d2wss = d.d2w0_ds2[a];
            const double u_dk_w_dw = Ui * dkr + Wi * dwr;
            const double w_dws = Wi * dws;

            for (std::size_t t = 0; t < k; ++t)
            {
                const std::size_t idx = a * k + t;
                const double dr = dr_buf[idx];
                const double ds = ds_buf[idx];
                const double dk = dk_buf[idx];
                const double dw = dw_buf[idx];

                const double dF = yF[idx] + Ui * dk + Wi * dw;
                const double dU = yU[idx] + Ai * dk + Bi * dw;
                const double dW = yW[idx] + Bi * dk + Ci * dw;

                const double d_dkr = d2kr * dr;
                const double d_dwr = d2wrr * dr + d2wrs * ds;
                const double d_dws = d2wrs * dr + d2wss * ds;

                dvrho_buf[idx] =
                    dF + dr * u_dk_w_dw + r * (dU * dkr + Ui * d_dkr + dW * dwr + Wi * d_dwr);
                dvsigma_buf[idx] =
                    dr * w_dws + r * (dW * dws + Wi * d_dws);
            }
        }

        // AO matrix projection (same fixed-bin pattern as RKSXCKernel::apply_batch).
        const Eigen::Index nblocks = ao_block_count(npoints);
        const Eigen::Index nch = static_cast<Eigen::Index>(k);
        const Eigen::Index nbins = fixed_bin_count(8.0 * static_cast<double>(nch * nbasis * nbasis), nblocks);
        const Eigen::Index blocks_per_bin = (nblocks + nbins - 1) / nbins;
        std::vector<Eigen::MatrixXd> partial(static_cast<std::size_t>(nbins));

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
        for (Eigen::Index bin = 0; bin < nbins; ++bin)
        {
            Eigen::MatrixXd &Z = partial[static_cast<std::size_t>(bin)];
            Z.setZero(nbasis, nch * nbasis);
            Eigen::MatrixXd rhs, product;
            Eigen::VectorXd coeff, tx, ty, tz;
            const Eigen::Index b_end = std::min(nblocks, (bin + 1) * blocks_per_bin);
            for (Eigen::Index blk = bin * blocks_per_bin; blk < b_end; ++blk)
            {
                const AOBlockView view = ao.block(blk);
                const Eigen::Index kc = view.ncols();
                if (kc == 0)
                    continue;
                const Eigen::Index first = view.p0;
                const Eigen::Index count = view.n;
                rhs.resize(count, nch * kc);
                coeff.resize(count);
                tx.resize(count);
                ty.resize(count);
                tz.resize(count);

                for (std::size_t t = 0; t < k; ++t)
                {
                    const auto &tr = trial[t].total;
                    for (Eigen::Index local = 0; local < count; ++local)
                    {
                        const Eigen::Index p = first + local;
                        const Eigen::Index act = d.grid_to_active[static_cast<std::size_t>(p)];
                        if (act < 0)
                        {
                            coeff(local) = 0.0;
                            tx(local) = 0.0;
                            ty(local) = 0.0;
                            tz(local) = 0.0;
                            continue;
                        }
                        const std::size_t a = static_cast<std::size_t>(act);
                        const std::size_t idx = a * k + t;
                        const double wp = d.w[a];
                        const double two_dvs = 2.0 * dvsigma_buf[idx];
                        const double two_vs0 = 2.0 * d.vsigma0[a];
                        coeff(local) = wp * dvrho_buf[idx];
                        tx(local) = wp * (two_dvs * d.gx[a] + two_vs0 * tr.grad_x(p));
                        ty(local) = wp * (two_dvs * d.gy[a] + two_vs0 * tr.grad_y(p));
                        tz(local) = wp * (two_dvs * d.gz[a] + two_vs0 * tr.grad_z(p));
                    }
                    rhs.middleCols(static_cast<Eigen::Index>(t) * kc, kc) =
                        (0.5 * coeff).asDiagonal() * view.phi +
                        tx.asDiagonal() * view.grad[0] +
                        ty.asDiagonal() * view.grad[1] +
                        tz.asDiagonal() * view.grad[2];
                }
                add_block_product(Z, view, nbasis, nch, product, view.phi.transpose() * rhs);
            }
        }

        Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(nbasis, nch * nbasis);
        for (const auto &part : partial)
            Z += part;

        std::vector<Eigen::MatrixXd> out(k);
        for (std::size_t t = 0; t < k; ++t)
        {
            const auto z = Z.middleCols(static_cast<Eigen::Index>(t) * nbasis, nbasis);
            out[t] = z + z.transpose();
        }
        return out;
    }

    std::expected<VV10ResponseGrid, std::string> build_vv10_response_grid(
        const HartreeFock::Molecule &molecule,
        const HartreeFock::Basis &basis,
        int pyscf_level)
    {
        if (pyscf_level < 0 || pyscf_level > 9)
            return std::unexpected("VV10 response grid: pyscf_level must be in [0, 9].");
        auto spec = resolve_grid_spec(GridRequest{
            GridLevel::Coarse, 0, 0, GridPruningPolicy::PySCFNWChem213});
        if (!spec)
            return std::unexpected("VV10 response grid spec: " + spec.error());
        spec->preset.pyscf_level = pyscf_level;
        auto grid = MakeMolecularGrid(molecule, *spec);
        if (!grid)
            return std::unexpected("VV10 response grid build: " + grid.error());
        auto ao = evaluate_screened_ao_basis_on_grid(basis, *grid);
        if (!ao)
            return std::unexpected("VV10 response AO grid: " + ao.error());
        return VV10ResponseGrid{std::move(*grid), std::make_shared<const ScreenedAOGrid>(std::move(*ao))};
    }

} // namespace DFT
