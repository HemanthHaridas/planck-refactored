#include "orbital_hessian.h"

#include <limits>

#include "base/rotation_block.h"
#include "scf/fock_build.h"

namespace HartreeFock::Correlation
{
    namespace
    {
        using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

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
        h.diagonal_ = RotationBlock{n_occ, n_virt}.gaps(eps);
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
        const Eigen::VectorXd da = RotationBlock{n_occ_a, nva}.gaps(eps_a);
        const Eigen::VectorXd db = RotationBlock{n_occ_b, nvb}.gaps(eps_b);
        h.diagonal_.resize(da.size() + db.size());
        h.diagonal_ << da, db;
        return h;
    }

    OrbitalHessian OrbitalHessian::rohf(const HartreeFock::Calculator &calculator,
                                        const std::vector<HartreeFock::ShellPair> &shell_pairs,
                                        const Eigen::MatrixXd &C, const Eigen::MatrixXd &F_alpha,
                                        const Eigen::MatrixXd &F_beta, int n_closed, int n_open)
    {
        OrbitalHessian h(calculator, shell_pairs);
        const int nocc = n_closed + n_open;
        const int nv = static_cast<int>(C.cols()) - nocc;
        h.restricted_ = false;
        h.n_closed_ = n_closed;
        h.n_open_ = n_open;
        h.C_ = C;
        h.Fa_mo_ = C.transpose() * F_alpha * C;
        h.Fb_mo_ = C.transpose() * F_beta * C;
        // The preconditioner: the Fock part of A's diagonal (the gaps of the
        // spins in which the rotation is occupied→virtual), as for RHF/UHF.
        const RotationBlock alpha{nocc, nv};
        const RotationBlock open{n_closed, n_open, alpha.size()};
        h.diagonal_.resize(open.end());
        for (int a = 0; a < nv; ++a)
            for (int i = 0; i < nocc; ++i)
            {
                const int p = nocc + a;
                double d = h.Fa_mo_(p, p) - h.Fa_mo_(i, i);
                if (i < n_closed)
                    d += h.Fb_mo_(p, p) - h.Fb_mo_(i, i);
                h.diagonal_(alpha.index(a, i)) = d;
            }
        for (int s = 0; s < n_open; ++s)
            for (int i = 0; i < n_closed; ++i)
                h.diagonal_(open.index(s, i)) = h.Fb_mo_(n_closed + s, n_closed + s) - h.Fb_mo_(i, i);
        return h;
    }

    // ROHF (A + B) Xp and (A − B) Xm in one batched Fock build. (A + B) is
    // the Hessian along a real rotation κ, (A − B) along an imaginary one iλ,
    // λ real symmetric over the same blocks (docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md
    // Part B). For iλ every factor of i is carried analytically: the rotation
    // densities are i[λ, n_σ], antisymmetric, so J vanishes and G_σ = −K(Dσ);
    // Y has the (A + B) form with λ for κ, and the packed result is
    // −½(Y_qp + Y_pq) where (A + B)'s is ½(Y_qp − Y_pq).
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> OrbitalHessian::apply_rohf_pair(const Eigen::MatrixXd &Xp,
                                                                              const Eigen::MatrixXd &Xm) const
    {
        using Integrals::FockChannel;
        const Eigen::Index nmo = C_.cols(), kp = Xp.cols(), km = Xm.cols();
        const int nocc = n_closed_ + n_open_;
        const RotationBlock alpha{nocc, nmo - nocc};
        const RotationBlock open{n_closed_, n_open_, alpha.size()};
        const Eigen::VectorXd na = (Eigen::VectorXd::LinSpaced(nmo, 0, nmo - 1).array() < nocc).cast<double>();
        const Eigen::VectorXd nb = (Eigen::VectorXd::LinSpaced(nmo, 0, nmo - 1).array() < n_closed_).cast<double>();
        const auto comm = [](const Eigen::MatrixXd &A, const Eigen::MatrixXd &B)
        { return Eigen::MatrixXd(A * B - B * A); };
        // κ (antisymmetric) for a plus column, λ (symmetric) for a minus one.
        // Both blocks put x in the strictly lower triangle (virtual ← occupied,
        // open ← closed); κ mirrors it with −, λ with +.
        const auto generator = [&](const Eigen::Ref<const Eigen::VectorXd> &x, bool symmetric)
        {
            Eigen::MatrixXd g = alpha.generator(x);
            g.topLeftCorner(nocc, nocc) += open.generator(x);
            if (symmetric)
            {
                const Eigen::MatrixXd lower = g.triangularView<Eigen::StrictlyLower>();
                g = lower + lower.transpose();
            }
            return g;
        };

        // Per column: the generator, the MO rotation densities [g, n_σ], and
        // AO Dα, Dβ (and Dt for plus columns).
        const Eigen::Index k = kp + km;
        std::vector<Eigen::MatrixXd> gen, d, D;
        gen.reserve(k);
        d.reserve(2 * k);
        D.reserve(3 * k); // stable addresses for the channels
        std::vector<FockChannel> ch;
        for (Eigen::Index c = 0; c < k; ++c)
        {
            const bool minus = c >= kp;
            Eigen::MatrixXd g = generator(minus ? Xm.col(c - kp) : Xp.col(c), minus);
            d.push_back(g * na.asDiagonal() - na.asDiagonal() * g);
            d.push_back(g * nb.asDiagonal() - nb.asDiagonal() * g);
            gen.push_back(std::move(g));
            D.push_back(C_ * d[2 * c] * C_.transpose());
            D.push_back(C_ * d[2 * c + 1] * C_.transpose());
            D.push_back(D[3 * c] + D[3 * c + 1]);
        }
        for (Eigen::Index c = 0; c < k; ++c)
        {
            if (c < kp)
            {
                ch.push_back({&D[3 * c + 2], 1.0, &D[3 * c], -1.0});
                ch.push_back({&D[3 * c + 2], 1.0, &D[3 * c + 1], -1.0});
            }
            else // raw K of the antisymmetric densities
            {
                ch.push_back({nullptr, 0.0, &D[3 * c], 1.0});
                ch.push_back({nullptr, 0.0, &D[3 * c + 1], 1.0});
            }
        }
        Eigen::MatrixXd Yp(Xp.rows(), kp), Ym(Xm.rows(), km);
        if (k == 0)
            return {std::move(Yp), std::move(Ym)};
        auto G = SCF::fock_batch(calculator_, shell_pairs_, ch);
        if (!G)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return {Eigen::MatrixXd::Constant(Xp.rows(), kp, nan), Eigen::MatrixXd::Constant(Xm.rows(), km, nan)};
        }
        for (Eigen::Index c = 0; c < k; ++c)
        {
            const bool minus = c >= kp;
            Eigen::MatrixXd y = Eigen::MatrixXd::Zero(nmo, nmo);
            for (int s = 0; s < 2; ++s)
            {
                const Eigen::MatrixXd &F = s == 0 ? Fa_mo_ : Fb_mo_;
                const Eigen::MatrixXd n = (s == 0 ? na : nb).asDiagonal();
                Eigen::MatrixXd Gmo = C_.transpose() * (*G)[2 * c + s] * C_;
                if (minus)
                    Gmo = -Gmo; // G_σ = −K(Dσ)
                y += 0.5 * (comm(d[2 * c + s], F) + comm(n, comm(F, gen[c]))) + comm(n, Gmo);
            }
            const Eigen::MatrixXd R = minus ? Eigen::MatrixXd(-0.5 * (y.transpose() + y))  // −½(Y_qp + Y_pq)
                                            : Eigen::MatrixXd(0.5 * (y.transpose() - y));  // ½(Y_qp − Y_pq)
            auto col = minus ? Ym.col(c - kp) : Yp.col(c);
            col << alpha.pack(R.bottomLeftCorner(nmo - nocc, nocc)), open.pack(R.block(n_closed_, 0, n_open_, n_closed_));
        }
        return {std::move(Yp), std::move(Ym)};
    }

    // (A + B) Xp and (A − B) Xm in one batched Fock build. (A + B), per
    // column: the RHF channel {D, 1, D, −½}, or the UHF pair {Dt, 1, Dσ, −1},
    // D the symmetric rotation density. (A − B), per column and spin: raw K
    // of the antisymmetric rotation density. Column c of each result is the
    // action on column c of its input; either input may have no columns.
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> OrbitalHessian::apply_pair(const Eigen::MatrixXd &Xp,
                                                                         const Eigen::MatrixXd &Xm) const
    {
        using Integrals::FockChannel;
        const Eigen::Index kp = Xp.cols(), km = Xm.cols();
        if (n_closed_ >= 0)
            return apply_rohf_pair(Xp, Xm);
        const Eigen::Index nova = Ca_virt_.cols() * Ca_occ_.cols();
        const std::size_t spins = restricted_ ? 1 : 2;
        const auto density = [](const double *xs, const Eigen::MatrixXd &Co, const Eigen::MatrixXd &Cv, double sign)
        {
            const Eigen::MatrixXd M = Cv * Eigen::Map<const RowMajor>(xs, Cv.cols(), Co.cols()) * Co.transpose();
            return Eigen::MatrixXd(M + sign * M.transpose());
        };
        // Plus densities (RHF: D; UHF: Dα, Dβ, Dt), then minus (per spin).
        const std::size_t per_plus = restricted_ ? 1 : 3;
        std::vector<Eigen::MatrixXd> D;
        D.reserve(per_plus * static_cast<std::size_t>(kp) + spins * static_cast<std::size_t>(km)); // stable addresses
        for (Eigen::Index c = 0; c < kp; ++c)
        {
            D.push_back(density(Xp.col(c).data(), Ca_occ_, Ca_virt_, 1.0));
            if (restricted_)
                continue;
            D.push_back(density(Xp.col(c).data() + nova, Cb_occ_, Cb_virt_, 1.0));
            D.push_back(D[D.size() - 2] + D.back());
        }
        for (Eigen::Index c = 0; c < km; ++c)
        {
            D.push_back(density(Xm.col(c).data(), Ca_occ_, Ca_virt_, -1.0));
            if (!restricted_)
                D.push_back(density(Xm.col(c).data() + nova, Cb_occ_, Cb_virt_, -1.0));
        }
        std::vector<FockChannel> ch;
        for (Eigen::Index c = 0; c < kp; ++c)
        {
            const std::size_t b = per_plus * static_cast<std::size_t>(c);
            if (restricted_)
                ch.push_back({&D[b], 1.0, &D[b], -0.5});
            else
            {
                ch.push_back({&D[b + 2], 1.0, &D[b], -1.0});
                ch.push_back({&D[b + 2], 1.0, &D[b + 1], -1.0});
            }
        }
        for (std::size_t m = per_plus * static_cast<std::size_t>(kp); m < D.size(); ++m)
            ch.push_back({nullptr, 0.0, &D[m], 1.0});

        Eigen::MatrixXd Yp = diagonal_.asDiagonal() * Xp;
        Eigen::MatrixXd Ym = diagonal_.asDiagonal() * Xm;
        if (ch.empty())
            return {std::move(Yp), std::move(Ym)};
        auto G = SCF::fock_batch(calculator_, shell_pairs_, ch);
        if (!G)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return {Eigen::MatrixXd::Constant(Xp.rows(), kp, nan), Eigen::MatrixXd::Constant(Xm.rows(), km, nan)};
        }
        for (Eigen::Index c = 0; c < kp; ++c)
        {
            if (restricted_)
            {
                Yp.col(c) += pack(2.0 * (*G)[c], Ca_occ_, Ca_virt_);
                continue;
            }
            Yp.col(c).head(nova) += pack((*G)[2 * c], Ca_occ_, Ca_virt_);
            Yp.col(c).tail(Yp.rows() - nova) += pack((*G)[2 * c + 1], Cb_occ_, Cb_virt_);
        }
        const std::size_t m0 = spins * static_cast<std::size_t>(kp);
        for (Eigen::Index c = 0; c < km; ++c)
        {
            const std::size_t b = m0 + spins * static_cast<std::size_t>(c);
            Ym.col(c).head(nova) -= pack((*G)[b], Ca_occ_, Ca_virt_);
            if (!restricted_)
                Ym.col(c).tail(Ym.rows() - nova) -= pack((*G)[b + 1], Cb_occ_, Cb_virt_);
        }
        return {std::move(Yp), std::move(Ym)};
    }

    Eigen::VectorXd OrbitalHessian::metric() const
    {
        if (n_closed_ < 0)
            return {};
        const int nocc = n_closed_ + n_open_;
        const RotationBlock alpha{nocc, C_.cols() - nocc};
        const RotationBlock open{n_closed_, n_open_, alpha.size()};
        Eigen::VectorXd m(open.end());
        for (Eigen::Index a = 0; a < alpha.n_virt; ++a)
            for (Eigen::Index i = 0; i < nocc; ++i)
                m(alpha.index(a, i)) = i < n_closed_ ? 2.0 : 1.0;
        m.tail(open.size()).setOnes();
        return m;
    }

    Eigen::MatrixXd OrbitalHessian::apply(const Eigen::MatrixXd &X) const
    {
        if (n_closed_ >= 0)
            return apply_rohf_pair(X, Eigen::MatrixXd(X.rows(), 0)).first;
        return apply_pair(X, Eigen::MatrixXd(X.rows(), 0)).first;
    }

    Eigen::VectorXd OrbitalHessian::operator()(const Eigen::VectorXd &x) const
    {
        return apply(x).col(0);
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
