#include "orbital_hessian.h"

#include <limits>

#include "scf/scf.h"

namespace HartreeFock::Correlation
{
    namespace
    {
        using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // (e_a - e_i), packed a-major: one spin block.
        Eigen::VectorXd gap_diagonal(const Eigen::VectorXd &eps, int n_occ, int n_virt)
        {
            Eigen::VectorXd d(n_virt * n_occ);
            for (int a = 0; a < n_virt; ++a)
                for (int i = 0; i < n_occ; ++i)
                    d(a * n_occ + i) = eps(n_occ + a) - eps(i);
            return d;
        }

        // Symmetric AO density of a packed rotation block: C_v x C_oᵀ + transpose.
        Eigen::MatrixXd rotation_density(const double *x, const Eigen::MatrixXd &C_occ,
                                         const Eigen::MatrixXd &C_virt)
        {
            const Eigen::MatrixXd xm =
                Eigen::Map<const RowMajor>(x, C_virt.cols(), C_occ.cols());
            const Eigen::MatrixXd D = C_virt * xm * C_occ.transpose();
            return D + D.transpose();
        }

        // C_vᵀ G C_o, packed a-major.
        Eigen::VectorXd pack(const Eigen::MatrixXd &G, const Eigen::MatrixXd &C_occ,
                             const Eigen::MatrixXd &C_virt)
        {
            const RowMajor v = C_virt.transpose() * G * C_occ;
            return Eigen::Map<const Eigen::VectorXd>(v.data(), v.size());
        }
    } // namespace

    OrbitalHessian OrbitalHessian::rhf(const HartreeFock::Calculator &calculator,
                                       const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                       const Eigen::MatrixXd &C, const Eigen::VectorXd &eps, int n_occ)
    {
        OrbitalHessian h(calculator, shell_pairs);
        const int n_virt = static_cast<int>(C.cols()) - n_occ;
        h.restricted_ = true;
        h.Ca_occ_ = C.leftCols(n_occ);
        h.Ca_virt_ = C.middleCols(n_occ, n_virt);
        h.diagonal_ = gap_diagonal(eps, n_occ, n_virt);
        return h;
    }

    OrbitalHessian OrbitalHessian::uhf(const HartreeFock::Calculator &calculator,
                                       const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                       const Eigen::MatrixXd &Ca, const Eigen::MatrixXd &Cb,
                                       const Eigen::VectorXd &eps_a, const Eigen::VectorXd &eps_b,
                                       int n_occ_a, int n_occ_b)
    {
        OrbitalHessian h(calculator, shell_pairs);
        const int nva = static_cast<int>(Ca.cols()) - n_occ_a;
        const int nvb = static_cast<int>(Cb.cols()) - n_occ_b;
        h.restricted_ = false;
        h.Ca_occ_ = Ca.leftCols(n_occ_a);
        h.Ca_virt_ = Ca.middleCols(n_occ_a, nva);
        h.Cb_occ_ = Cb.leftCols(n_occ_b);
        h.Cb_virt_ = Cb.middleCols(n_occ_b, nvb);
        const Eigen::VectorXd da = gap_diagonal(eps_a, n_occ_a, nva);
        const Eigen::VectorXd db = gap_diagonal(eps_b, n_occ_b, nvb);
        h.diagonal_.resize(da.size() + db.size());
        h.diagonal_ << da, db;
        return h;
    }

    // One batched Fock build for all columns: per column the RHF channel
    // {D, 1, D, −½}, or the UHF pair {Dt, 1, Dσ, −1}, with D the symmetric
    // rotation density. Column c of the result is A X.col(c).
    Eigen::MatrixXd OrbitalHessian::apply(const Eigen::MatrixXd &X) const
    {
        using Integrals::FockChannel;
        const Eigen::Index k = X.cols();
        const Eigen::Index nova = Ca_virt_.cols() * Ca_occ_.cols();
        Eigen::MatrixXd Y = diagonal_.asDiagonal() * X;
        std::vector<Eigen::MatrixXd> D; // alpha, beta, total per column (UHF)
        std::vector<FockChannel> ch;
        D.reserve(static_cast<std::size_t>(3 * k));
        for (Eigen::Index c = 0; c < k; ++c)
        {
            if (restricted_)
            {
                D.push_back(rotation_density(X.col(c).data(), Ca_occ_, Ca_virt_));
                continue;
            }
            D.push_back(rotation_density(X.col(c).data(), Ca_occ_, Ca_virt_));
            D.push_back(rotation_density(X.col(c).data() + nova, Cb_occ_, Cb_virt_));
            D.push_back(D[D.size() - 2] + D.back());
        }
        for (Eigen::Index c = 0; c < k; ++c)
        {
            if (restricted_)
                ch.push_back({&D[c], 1.0, &D[c], -0.5});
            else
            {
                const std::size_t b = static_cast<std::size_t>(3 * c);
                ch.push_back({&D[b + 2], 1.0, &D[b], -1.0});
                ch.push_back({&D[b + 2], 1.0, &D[b + 1], -1.0});
            }
        }
        auto G = SCF::fock_batch(calculator_, shell_pairs_, ch);
        if (!G)
            return Eigen::MatrixXd::Constant(X.rows(), k, std::numeric_limits<double>::quiet_NaN());
        for (Eigen::Index c = 0; c < k; ++c)
        {
            if (restricted_)
            {
                Y.col(c) += pack(2.0 * (*G)[c], Ca_occ_, Ca_virt_);
                continue;
            }
            Y.col(c).head(nova) += pack((*G)[2 * c], Ca_occ_, Ca_virt_);
            Y.col(c).tail(Y.rows() - nova) += pack((*G)[2 * c + 1], Cb_occ_, Cb_virt_);
        }
        return Y;
    }

    // (A − B) X: raw K of each antisymmetric rotation density, all columns
    // and spins in one batched build.
    Eigen::MatrixXd OrbitalHessian::minus(const Eigen::MatrixXd &X) const
    {
        using Integrals::FockChannel;
        const Eigen::Index k = X.cols();
        const Eigen::Index nova = Ca_virt_.cols() * Ca_occ_.cols();
        const int spins = restricted_ ? 1 : 2;
        Eigen::MatrixXd Y = diagonal_.asDiagonal() * X;
        const auto anti = [](const double *xs, const Eigen::MatrixXd &Co, const Eigen::MatrixXd &Cv)
        {
            const Eigen::MatrixXd xm = Eigen::Map<const RowMajor>(xs, Cv.cols(), Co.cols());
            const Eigen::MatrixXd M = Cv * xm * Co.transpose();
            return Eigen::MatrixXd(M - M.transpose());
        };
        std::vector<Eigen::MatrixXd> D;
        D.reserve(static_cast<std::size_t>(spins * k));
        for (Eigen::Index c = 0; c < k; ++c)
        {
            D.push_back(anti(X.col(c).data(), Ca_occ_, Ca_virt_));
            if (!restricted_)
                D.push_back(anti(X.col(c).data() + nova, Cb_occ_, Cb_virt_));
        }
        std::vector<FockChannel> ch;
        for (const auto &M : D)
            ch.push_back({nullptr, 0.0, &M, 1.0});
        auto K = SCF::fock_batch(calculator_, shell_pairs_, ch);
        if (!K)
            return Eigen::MatrixXd::Constant(X.rows(), k, std::numeric_limits<double>::quiet_NaN());
        for (Eigen::Index c = 0; c < k; ++c)
        {
            const std::size_t b = static_cast<std::size_t>(spins * c);
            Y.col(c).head(nova) -= pack((*K)[b], Ca_occ_, Ca_virt_);
            if (!restricted_)
                Y.col(c).tail(Y.rows() - nova) -= pack((*K)[b + 1], Cb_occ_, Cb_virt_);
        }
        return Y;
    }

    Eigen::VectorXd OrbitalHessian::operator()(const Eigen::VectorXd &x) const
    {
        return apply(x).col(0);
    }

    Eigen::VectorXd OrbitalHessian::minus(const Eigen::VectorXd &x) const
    {
        return minus(Eigen::MatrixXd(x)).col(0);
    }

    Eigen::MatrixXd OrbitalHessian::materialize() const
    {
        const Eigen::Index n = size();
        Eigen::MatrixXd A(n, n);
        for (Eigen::Index col = 0; col < n; ++col)
            A.col(col) = (*this)(Eigen::VectorXd::Unit(n, col));
        return A;
    }
} // namespace HartreeFock::Correlation
