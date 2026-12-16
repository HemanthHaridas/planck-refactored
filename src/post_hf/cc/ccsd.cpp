#include "post_hf/cc/ccsd.h"

#include <Eigen/Core>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>

#include "io/logging.h"
#include "post_hf/cc/cc_amplitude_checkpoint.h"
#include "post_hf/cc/determinant_space.h"

namespace
{
    using HartreeFock::Correlation::CC::MOBlockCache;
    using HartreeFock::Correlation::CC::RCCSDAmplitudes;
    using HartreeFock::Correlation::CC::RCCSDState;
    using HartreeFock::Correlation::CC::RHFReference;
    using HartreeFock::Correlation::CC::Tensor2D;
    using HartreeFock::Correlation::CC::Tensor4D;

    // The first RCCSD implementation works in spin-orbital form because the
    // algebra is easier to validate term by term. The surrounding driver still
    // starts from an RHF spatial-orbital reference, so these helpers perform the
    // explicit spin expansion once at the top of the solver.
    struct SpinOrbitalReference
    {
        int n_occ = 0;
        int n_virt = 0;
        Eigen::VectorXd eps_occ;
        Eigen::VectorXd eps_virt;
    };

    struct SpinOrbitalBlocks
    {
        Tensor4D oooo; // <ij||kl>
        Tensor4D ooov; // <ij||ka>
        Tensor4D oovv; // <ij||ab>
        Tensor4D ovov; // <ia||jb>
        Tensor4D ovvo; // <ia||bj>
        Tensor4D ovvv; // <ia||bc>
        Tensor4D vvvv; // <ab||cd>
    };

    // `tau` and `tau_tilde` appear in many CCSD intermediates. Caching them in
    // one place keeps the residual builder readable and avoids re-forming the
    // same disconnected combinations throughout the iteration.
    struct TauCache
    {
        Tensor4D tau;
        Tensor4D tau_tilde;
    };

    struct RCCSDIntermediates
    {
        Tensor2D fae;   // F_ae
        Tensor2D fmi;   // F_mi
        Tensor2D fme;   // F_me
        Tensor4D wmnij; // W_mnij
        Tensor4D wabef; // W_abef
        Tensor4D wmbej; // W_mbej
    };

    struct RCCSDResiduals
    {
        Tensor2D r1;
        Tensor4D r2;
    };

    [[nodiscard]] int spatial_index(int so_index) noexcept
    {
        return so_index / 2;
    }

    [[nodiscard]] int spin_index(int so_index) noexcept
    {
        return so_index % 2;
    }

    [[nodiscard]] bool same_spin(int lhs, int rhs) noexcept
    {
        return spin_index(lhs) == spin_index(rhs);
    }

    SpinOrbitalReference build_spin_orbital_reference(const RHFReference &reference)
    {
        SpinOrbitalReference so;
        so.n_occ = 2 * reference.n_occ;
        so.n_virt = 2 * reference.n_virt;
        so.eps_occ = Eigen::VectorXd(so.n_occ);
        so.eps_virt = Eigen::VectorXd(so.n_virt);

        for (int i = 0; i < so.n_occ; ++i)
            so.eps_occ(i) = reference.eps_occ(spatial_index(i));
        for (int a = 0; a < so.n_virt; ++a)
            so.eps_virt(a) = reference.eps_virt(spatial_index(a));

        return so;
    }

    SpinOrbitalBlocks build_spin_orbital_blocks(
        const RHFReference &reference,
        const MOBlockCache &spatial)
    {
        const SpinOrbitalReference so = build_spin_orbital_reference(reference);
        const auto mo = [&](int p, int q, int r, int s) -> double
        {
            return spatial.full(p, q, r, s);
        };
        const auto full_occ = [](int i) -> int
        {
            return spatial_index(i);
        };
        const auto full_virt = [&reference](int a) -> int
        {
            return reference.n_occ + spatial_index(a);
        };
        SpinOrbitalBlocks blocks{
            .oooo = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_occ, 0.0),
            .ooov = Tensor4D(so.n_occ, so.n_occ, so.n_occ, so.n_virt, 0.0),
            .oovv = Tensor4D(so.n_occ, so.n_occ, so.n_virt, so.n_virt, 0.0),
            .ovov = Tensor4D(so.n_occ, so.n_virt, so.n_occ, so.n_virt, 0.0),
            .ovvo = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_occ, 0.0),
            .ovvv = Tensor4D(so.n_occ, so.n_virt, so.n_virt, so.n_virt, 0.0),
            .vvvv = Tensor4D(so.n_virt, so.n_virt, so.n_virt, so.n_virt, 0.0),
        };

        // Expand the spatial chemists' integrals into antisymmetrized
        // spin-orbital blocks explicitly. This is not the most compact possible
        // code, but it makes the spin delta structure visible to readers.
        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int l = 0; l < so.n_occ; ++l)
                        blocks.oooo(i, j, k, l) =
                            (same_spin(i, k) && same_spin(j, l)
                                 ? mo(full_occ(i), full_occ(k), full_occ(j), full_occ(l))
                                 : 0.0) -
                            (same_spin(i, l) && same_spin(j, k)
                                 ? mo(full_occ(i), full_occ(l), full_occ(j), full_occ(k))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int k = 0; k < so.n_occ; ++k)
                    for (int a = 0; a < so.n_virt; ++a)
                        blocks.ooov(i, j, k, a) =
                            (same_spin(i, k) && same_spin(j, a)
                                 ? mo(full_occ(i), full_occ(k), full_occ(j), full_virt(a))
                                 : 0.0) -
                            (same_spin(i, a) && same_spin(j, k)
                                 ? mo(full_occ(i), full_virt(a), full_occ(j), full_occ(k))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int j = 0; j < so.n_occ; ++j)
                for (int a = 0; a < so.n_virt; ++a)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.oovv(i, j, a, b) =
                            (same_spin(i, a) && same_spin(j, b)
                                 ? mo(full_occ(i), full_virt(a), full_occ(j), full_virt(b))
                                 : 0.0) -
                            (same_spin(i, b) && same_spin(j, a)
                                 ? mo(full_occ(i), full_virt(b), full_occ(j), full_virt(a))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int j = 0; j < so.n_occ; ++j)
                    for (int b = 0; b < so.n_virt; ++b)
                        blocks.ovov(i, a, j, b) =
                            (same_spin(i, j) && same_spin(a, b)
                                 ? mo(full_occ(i), full_occ(j), full_virt(a), full_virt(b))
                                 : 0.0) -
                            (same_spin(i, b) && same_spin(a, j)
                                 ? mo(full_occ(i), full_virt(b), full_virt(a), full_occ(j))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int j = 0; j < so.n_occ; ++j)
                        blocks.ovvo(i, a, b, j) =
                            (same_spin(i, b) && same_spin(a, j)
                                 ? mo(full_occ(i), full_virt(b), full_virt(a), full_occ(j))
                                 : 0.0) -
                            (same_spin(i, j) && same_spin(a, b)
                                 ? mo(full_occ(i), full_occ(j), full_virt(a), full_virt(b))
                                 : 0.0);

        for (int i = 0; i < so.n_occ; ++i)
            for (int a = 0; a < so.n_virt; ++a)
                for (int b = 0; b < so.n_virt; ++b)
                    for (int c = 0; c < so.n_virt; ++c)
                        blocks.ovvv(i, a, b, c) =
                            (same_spin(i, b) && same_spin(a, c)
                                 ? mo(full_occ(i), full_virt(b), full_virt(a), full_virt(c))
                                 : 0.0) -
                            (same_spin(i, c) && same_spin(a, b)
                                 ? mo(full_occ(i), full_virt(c), full_virt(a), full_virt(b))
                                 : 0.0);

        for (int a = 0; a < so.n_virt; ++a)
            for (int b = 0; b < so.n_virt; ++b)
                for (int c = 0; c < so.n_virt; ++c)
                    for (int d = 0; d < so.n_virt; ++d)
                        blocks.vvvv(a, b, c, d) =
                            (same_spin(a, c) && same_spin(b, d)
                                 ? mo(full_virt(a), full_virt(c), full_virt(b), full_virt(d))
                                 : 0.0) -
                            (same_spin(a, d) && same_spin(b, c)
                                 ? mo(full_virt(a), full_virt(d), full_virt(b), full_virt(c))
                                 : 0.0);

        return blocks;
    }

    TauCache build_tau_cache(const RCCSDAmplitudes &amps)
    {
        TauCache out{
            .tau = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
            .tau_tilde = Tensor4D(amps.t2.dim1, amps.t2.dim2, amps.t2.dim3, amps.t2.dim4, 0.0),
        };

        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                    {
                        const double pair =
                            amps.t1(i, a) * amps.t1(j, b) -
                            amps.t1(i, b) * amps.t1(j, a);
                        out.tau(i, j, a, b) = amps.t2(i, j, a, b) + pair;
                        out.tau_tilde(i, j, a, b) = amps.t2(i, j, a, b) + 0.5 * pair;
                    }

        return out;
    }

    RCCSDIntermediates build_intermediates(
        const SpinOrbitalReference &reference,
        const SpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache)
    {
        RCCSDIntermediates out{
            .fae = Tensor2D(reference.n_virt, reference.n_virt, 0.0),
            .fmi = Tensor2D(reference.n_occ, reference.n_occ, 0.0),
            .fme = Tensor2D(reference.n_occ, reference.n_virt, 0.0),
            .wmnij = Tensor4D(reference.n_occ, reference.n_occ, reference.n_occ, reference.n_occ, 0.0),
            .wabef = Tensor4D(reference.n_virt, reference.n_virt, reference.n_virt, reference.n_virt, 0.0),
            .wmbej = Tensor4D(reference.n_occ, reference.n_virt, reference.n_virt, reference.n_occ, 0.0),
        };

        const int no = reference.n_occ;
        const int nv = reference.n_virt;
        const Eigen::Index no_i = no;
        const Eigen::Index nv_i = nv;
        const Eigen::Index no2 = no_i * no_i;
        const Eigen::Index nv2 = nv_i * nv_i;
        const Eigen::Index no3 = no2 * no_i;
        const Eigen::Index nv3 = nv2 * nv_i;
        const Eigen::Index nonv = no_i * nv_i;
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        const Eigen::Map<const RowMat> t1_mat(amps.t1.data.data(), no_i, nv_i);
        const Eigen::Map<const RowMat> oovv_mat(blocks.oovv.data.data(), no2, nv2);
        const Eigen::Map<const RowMat> tau_mat(tau_cache.tau.data.data(), no2, nv2);

        for (int m = 0; m < no; ++m)
            for (int e = 0; e < nv; ++e)
                for (int n = 0; n < no; ++n)
                    for (int f = 0; f < nv; ++f)
                        out.fme(m, e) += amps.t1(n, f) * blocks.oovv(m, n, e, f);

        for (int a = 0; a < nv; ++a)
            for (int e = 0; e < nv; ++e)
            {
                double value = (a == e) ? reference.eps_virt(a) : 0.0;
                for (int m = 0; m < no; ++m)
                    for (int f = 0; f < nv; ++f)
                        value += amps.t1(m, f) * blocks.ovvv(m, a, f, e);
                out.fae(a, e) = value;
            }
        {
            // -0.5 * sum_{m,n,f} tau_tilde(m,n,a,f) * oovv(m,n,e,f)
            RowMat tt_a(nv_i, no2 * nv_i), oo_e(nv_i, no2 * nv_i);
            for (int m = 0; m < no; ++m)
                for (int n = 0; n < no; ++n)
                {
                    const Eigen::Index mn = static_cast<Eigen::Index>(m) * no_i + n;
                    for (int a = 0; a < nv; ++a)
                        for (int f = 0; f < nv; ++f)
                            tt_a(a, mn * nv_i + f) = tau_cache.tau_tilde(m, n, a, f);
                    for (int e = 0; e < nv; ++e)
                        for (int f = 0; f < nv; ++f)
                            oo_e(e, mn * nv_i + f) = blocks.oovv(m, n, e, f);
                }
            Eigen::Map<RowMat> fae_mat(out.fae.data.data(), nv_i, nv_i);
            fae_mat.noalias() -= 0.5 * tt_a * oo_e.transpose();
        }

        for (int m = 0; m < no; ++m)
            for (int i = 0; i < no; ++i)
            {
                double value = (m == i) ? reference.eps_occ(i) : 0.0;
                for (int n = 0; n < no; ++n)
                    for (int e = 0; e < nv; ++e)
                        value += amps.t1(n, e) * blocks.ooov(m, n, i, e);
                for (int n = 0; n < no; ++n)
                    for (int e = 0; e < nv; ++e)
                        for (int f = 0; f < nv; ++f)
                            value += 0.5 * tau_cache.tau_tilde(i, n, e, f) * blocks.oovv(m, n, e, f);
                out.fmi(m, i) = value;
            }

        // wmnij(m, n, i, j)
        {
            out.wmnij.data = blocks.oooo.data;
            const Eigen::Map<const RowMat> ooov_mat(blocks.ooov.data.data(), no3, nv_i);
            RowMat t1_ooov = ooov_mat * t1_mat.transpose(); // (no^3, no)
            for (int m = 0; m < no; ++m)
                for (int n = 0; n < no; ++n)
                    for (int i = 0; i < no; ++i)
                        for (int j = 0; j < no; ++j)
                            out.wmnij(m, n, i, j) +=
                                t1_ooov((static_cast<Eigen::Index>(m) * no_i + n) * no_i + i, j) -
                                t1_ooov((static_cast<Eigen::Index>(m) * no_i + n) * no_i + j, i);
            Eigen::Map<RowMat> wmnij_mat(out.wmnij.data.data(), no2, no2);
            wmnij_mat.noalias() += 0.25 * oovv_mat * tau_mat.transpose();
        }

        // wabef(a, b, e, f)
        {
            out.wabef.data = blocks.vvvv.data;
            const Eigen::Map<const RowMat> ovvv_mat(blocks.ovvv.data.data(), no_i, nv3);
            RowMat t1_ovvv = t1_mat.transpose() * ovvv_mat; // (nv, nv^3) = (b, a*nv^2 + e*nv + f)
            for (int a = 0; a < nv; ++a)
                for (int b = 0; b < nv; ++b)
                    for (int e = 0; e < nv; ++e)
                        for (int f = 0; f < nv; ++f)
                        {
                            const Eigen::Index ef = static_cast<Eigen::Index>(e) * nv_i + f;
                            out.wabef(a, b, e, f) +=
                                t1_ovvv(b, static_cast<Eigen::Index>(a) * nv2 + ef) -
                                t1_ovvv(a, static_cast<Eigen::Index>(b) * nv2 + ef);
                        }
            Eigen::Map<RowMat> wabef_mat(out.wabef.data.data(), nv2, nv2);
            wabef_mat.noalias() += 0.25 * tau_mat.transpose() * oovv_mat;
        }

        // wmbej(m, b, e, j)
        {
            out.wmbej.data = blocks.ovvo.data;
            const Eigen::Map<const RowMat> ovvv_flat(blocks.ovvv.data.data(), no_i * nv2, nv_i);
            Eigen::Map<RowMat> wmbej_flat(out.wmbej.data.data(), no_i * nv2, no_i);
            wmbej_flat.noalias() += ovvv_flat * t1_mat.transpose();

            for (int m = 0; m < no; ++m)
                for (int b = 0; b < nv; ++b)
                    for (int e = 0; e < nv; ++e)
                        for (int j = 0; j < no; ++j)
                        {
                            double val = 0.0;
                            for (int n = 0; n < no; ++n)
                                val += amps.t1(n, b) * blocks.ooov(m, n, j, e);
                            out.wmbej(m, b, e, j) += val;
                        }

            RowMat O_mat(nonv, nonv), X_mat(nonv, nonv);
            for (int m = 0; m < no; ++m)
                for (int e = 0; e < nv; ++e)
                    for (int n = 0; n < no; ++n)
                        for (int f = 0; f < nv; ++f)
                            O_mat(static_cast<Eigen::Index>(m) * nv_i + e,
                                  static_cast<Eigen::Index>(n) * nv_i + f) = blocks.oovv(m, n, e, f);
            for (int n = 0; n < no; ++n)
                for (int f = 0; f < nv; ++f)
                    for (int j = 0; j < no; ++j)
                        for (int b = 0; b < nv; ++b)
                            X_mat(static_cast<Eigen::Index>(n) * nv_i + f,
                                  static_cast<Eigen::Index>(j) * nv_i + b) =
                                0.5 * amps.t2(j, n, f, b) + amps.t1(j, f) * amps.t1(n, b);
            RowMat P_mat = O_mat * X_mat;
            for (int m = 0; m < no; ++m)
                for (int b = 0; b < nv; ++b)
                    for (int e = 0; e < nv; ++e)
                        for (int j = 0; j < no; ++j)
                            out.wmbej(m, b, e, j) -=
                                P_mat(static_cast<Eigen::Index>(m) * nv_i + e,
                                      static_cast<Eigen::Index>(j) * nv_i + b);
        }

        return out;
    }

    RCCSDResiduals build_residuals(
        const SpinOrbitalReference &reference,
        const SpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps,
        const TauCache &tau_cache,
        const RCCSDIntermediates &ints)
    {
        RCCSDResiduals out{
            .r1 = Tensor2D(reference.n_occ, reference.n_virt, 0.0),
            .r2 = Tensor4D(reference.n_occ, reference.n_occ, reference.n_virt, reference.n_virt, 0.0),
        };

        const int no = reference.n_occ;
        const int nv = reference.n_virt;
        const Eigen::Index no_i = no;
        const Eigen::Index nv_i = nv;
        const Eigen::Index no2 = no_i * no_i;
        const Eigen::Index nv2 = nv_i * nv_i;
        const Eigen::Index nonv = no_i * nv_i;
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        for (int i = 0; i < no; ++i)
            for (int a = 0; a < nv; ++a)
            {
                double value = 0.0;
                for (int e = 0; e < nv; ++e)
                    value += amps.t1(i, e) * ints.fae(a, e);
                for (int m = 0; m < no; ++m)
                    value -= amps.t1(m, a) * ints.fmi(m, i);
                for (int m = 0; m < no; ++m)
                    for (int e = 0; e < nv; ++e)
                        value += amps.t2(i, m, a, e) * ints.fme(m, e);
                for (int n = 0; n < no; ++n)
                    for (int f = 0; f < nv; ++f)
                        value -= amps.t1(n, f) * blocks.ovov(n, a, i, f);
                for (int m = 0; m < no; ++m)
                    for (int e = 0; e < nv; ++e)
                        for (int f = 0; f < nv; ++f)
                            value -= 0.5 * amps.t2(i, m, e, f) * blocks.ovvv(m, a, e, f);
                for (int m = 0; m < no; ++m)
                    for (int n = 0; n < no; ++n)
                        for (int e = 0; e < nv; ++e)
                            value += 0.5 * amps.t2(m, n, a, e) * blocks.ooov(n, m, i, e);
                out.r1(i, a) = value;
            }

        // Stanton-Gauss doubles use F_be - 1/2 t_m^b F_me and F_mj + 1/2 t_j^e F_me.
        // f_ov = 0 for canonical RHF, but F_me = t_n^f <mn||ef> is not, so the
        // corrections are O(t1^2 t2) and must not be dropped.
        Tensor2D fae2 = ints.fae;
        Tensor2D fmi2 = ints.fmi;
        for (int m = 0; m < no; ++m)
            for (int e = 0; e < nv; ++e)
            {
                const double f = ints.fme(m, e);
                for (int b = 0; b < nv; ++b)
                    fae2(b, e) -= 0.5 * amps.t1(m, b) * f;
                for (int j = 0; j < no; ++j)
                    fmi2(m, j) += 0.5 * amps.t1(j, e) * f;
            }

        const Eigen::Map<const RowMat> t1_mat(amps.t1.data.data(), no_i, nv_i);
        const Eigen::Map<const RowMat> tau_mat(tau_cache.tau.data.data(), no2, nv2);
        const Eigen::Map<const RowMat> wmnij_mat(ints.wmnij.data.data(), no2, no2);
        const Eigen::Map<const RowMat> wabef_mat(ints.wabef.data.data(), nv2, nv2);
        const Eigen::Map<const RowMat> fae2_mat(fae2.data.data(), nv_i, nv_i);
        const Eigen::Map<const RowMat> fmi2_mat(fmi2.data.data(), no_i, no_i);

        out.r2.data = blocks.oovv.data;
        Eigen::Map<RowMat> r2_mat(out.r2.data.data(), no2, nv2);

        // + 0.5 * wmnij^T * tau + 0.5 * tau * wabef^T
        r2_mat.noalias() += 0.5 * wmnij_mat.transpose() * tau_mat;
        r2_mat.noalias() += 0.5 * tau_mat * wabef_mat.transpose();

        // + sum_e (t2(i,j,a,e)*fae2(b,e) - t2(i,j,b,e)*fae2(a,e))
        {
            const Eigen::Map<const RowMat> t2_flat(amps.t2.data.data(), no2 * nv_i, nv_i);
            RowMat T_fae = t2_flat * fae2_mat.transpose();
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                {
                    const Eigen::Index ij = static_cast<Eigen::Index>(i) * no_i + j;
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                            out.r2(i, j, a, b) +=
                                T_fae(ij * nv_i + a, b) - T_fae(ij * nv_i + b, a);
                }
        }

        // - sum_m (t2(i,m,a,b)*fmi2(m,j) - t2(j,m,a,b)*fmi2(m,i))
        {
            RowMat T_fmi(no2, nv2);
            for (int i = 0; i < no; ++i)
            {
                const Eigen::Map<const RowMat> t2_i(
                    amps.t2.data.data() + static_cast<std::size_t>(i) * no_i * nv2, no_i, nv2);
                T_fmi.middleRows(static_cast<Eigen::Index>(i) * no_i, no_i).noalias() =
                    fmi2_mat.transpose() * t2_i;
            }
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                {
                    const Eigen::Index ij = static_cast<Eigen::Index>(i) * no_i + j;
                    const Eigen::Index ji = static_cast<Eigen::Index>(j) * no_i + i;
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                        {
                            const Eigen::Index ab = static_cast<Eigen::Index>(a) * nv_i + b;
                            out.r2(i, j, a, b) -= T_fmi(ij, ab) - T_fmi(ji, ab);
                        }
                }
        }

        // + P(ij)P(ab) sum_{m,e} t2(i,m,a,e) * wmbej(m,b,e,j)
        {
            RowMat A_mat(nonv, nonv), W_mat(nonv, nonv);
            for (int i = 0; i < no; ++i)
                for (int a = 0; a < nv; ++a)
                    for (int m = 0; m < no; ++m)
                        for (int e = 0; e < nv; ++e)
                            A_mat(static_cast<Eigen::Index>(i) * nv_i + a,
                                  static_cast<Eigen::Index>(m) * nv_i + e) = amps.t2(i, m, a, e);
            for (int m = 0; m < no; ++m)
                for (int e = 0; e < nv; ++e)
                    for (int j = 0; j < no; ++j)
                        for (int b = 0; b < nv; ++b)
                            W_mat(static_cast<Eigen::Index>(m) * nv_i + e,
                                  static_cast<Eigen::Index>(j) * nv_i + b) = ints.wmbej(m, b, e, j);
            RowMat C1 = A_mat * W_mat;
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                        {
                            const Eigen::Index ia = static_cast<Eigen::Index>(i) * nv_i + a;
                            const Eigen::Index ib = static_cast<Eigen::Index>(i) * nv_i + b;
                            const Eigen::Index ja = static_cast<Eigen::Index>(j) * nv_i + a;
                            const Eigen::Index jb = static_cast<Eigen::Index>(j) * nv_i + b;
                            out.r2(i, j, a, b) += C1(ia, jb) - C1(ib, ja) - C1(ja, ib) + C1(jb, ia);
                        }
        }

        // + P(ij)P(ab) sum_{m,e} t1(i,e)*t1(m,a)*ovov(m,b,j,e)
        {
            const Eigen::Map<const RowMat> ovov_flat(blocks.ovov.data.data(), nonv * no_i, nv_i);
            RowMat K = ovov_flat * t1_mat.transpose(); // (m*nv*no, i)
            RowMat K_re(no_i, no_i * nv_i * no_i);     // (m, i*nv*no) -> i,b,j
            for (int m = 0; m < no; ++m)
                for (int b = 0; b < nv; ++b)
                    for (int j = 0; j < no; ++j)
                    {
                        const Eigen::Index mbj = (static_cast<Eigen::Index>(m) * nv_i + b) * no_i + j;
                        for (int i = 0; i < no; ++i)
                            K_re(m, (static_cast<Eigen::Index>(i) * nv_i + b) * no_i + j) = K(mbj, i);
                    }
            RowMat C2 = t1_mat.transpose() * K_re; // (a, i*nv*no) = (a, i*b*j)
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                        {
                            const double v =
                                C2(a, (static_cast<Eigen::Index>(i) * nv_i + b) * no_i + j) -
                                C2(b, (static_cast<Eigen::Index>(i) * nv_i + a) * no_i + j) -
                                C2(a, (static_cast<Eigen::Index>(j) * nv_i + b) * no_i + i) +
                                C2(b, (static_cast<Eigen::Index>(j) * nv_i + a) * no_i + i);
                            out.r2(i, j, a, b) += v;
                        }
        }

        // + sum_e (t1(i,e)*ovvv(j,e,b,a) - t1(j,e)*ovvv(i,e,b,a))
        {
            RowMat T_ovvv(no2, nv2);
            for (int j = 0; j < no; ++j)
            {
                const Eigen::Map<const RowMat> ovvv_j(
                    blocks.ovvv.data.data() + static_cast<std::size_t>(j) * nv_i * nv2, nv_i, nv2);
                T_ovvv.middleRows(static_cast<Eigen::Index>(j) * no_i, no_i).noalias() = t1_mat * ovvv_j;
            }
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                        {
                            const Eigen::Index ba = static_cast<Eigen::Index>(b) * nv_i + a;
                            out.r2(i, j, a, b) +=
                                T_ovvv(static_cast<Eigen::Index>(j) * no_i + i, ba) -
                                T_ovvv(static_cast<Eigen::Index>(i) * no_i + j, ba);
                        }
        }

        // - sum_m (t1(m,a)*ooov(i,j,m,b) - t1(m,b)*ooov(i,j,m,a))
        {
            for (int i = 0; i < no; ++i)
                for (int j = 0; j < no; ++j)
                {
                    const Eigen::Map<const RowMat> ooov_ij(
                        blocks.ooov.data.data() + (static_cast<std::size_t>(i) * no_i + j) * nonv, no_i, nv_i);
                    RowMat T_ij = t1_mat.transpose() * ooov_ij; // (a, b)
                    for (int a = 0; a < nv; ++a)
                        for (int b = 0; b < nv; ++b)
                            out.r2(i, j, a, b) -= T_ij(a, b) - T_ij(b, a);
                }
        }

        return out;
    }

    double compute_rccsd_correlation_energy(
        const SpinOrbitalReference &reference,
        const SpinOrbitalBlocks &blocks,
        const RCCSDAmplitudes &amps)
    {
        double energy = 0.0;
        for (int i = 0; i < reference.n_occ; ++i)
            for (int j = 0; j < reference.n_occ; ++j)
                for (int a = 0; a < reference.n_virt; ++a)
                    for (int b = 0; b < reference.n_virt; ++b)
                    {
                        const double gijab = blocks.oovv(i, j, a, b);
                        energy += 0.25 * gijab * amps.t2(i, j, a, b);
                        energy += 0.5 * gijab * amps.t1(i, a) * amps.t1(j, b);
                    }
        return energy;
    }

    Eigen::VectorXd pack_amplitudes(const RCCSDAmplitudes &amps)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(amps.t1.size() + amps.t2.size()));
        Eigen::Index offset = 0;
        for (const double value : amps.t1.data)
            packed(offset++) = value;
        for (const double value : amps.t2.data)
            packed(offset++) = value;
        return packed;
    }

    void unpack_amplitudes(const Eigen::VectorXd &packed, RCCSDAmplitudes &amps)
    {
        Eigen::Index offset = 0;
        for (double &value : amps.t1.data)
            value = packed(offset++);
        for (double &value : amps.t2.data)
            value = packed(offset++);
    }

    Eigen::VectorXd pack_residuals(const RCCSDResiduals &residuals)
    {
        Eigen::VectorXd packed(static_cast<Eigen::Index>(residuals.r1.size() + residuals.r2.size()));
        Eigen::Index offset = 0;
        for (const double value : residuals.r1.data)
            packed(offset++) = value;
        for (const double value : residuals.r2.data)
            packed(offset++) = value;
        return packed;
    }

    double rms_norm(const Eigen::VectorXd &vec)
    {
        if (vec.size() == 0)
            return 0.0;
        return std::sqrt(vec.squaredNorm() / static_cast<double>(vec.size()));
    }

    void initialize_mp2_guess(
        const SpinOrbitalReference &reference,
        const SpinOrbitalBlocks &blocks,
        const RCCSDState &prepared,
        RCCSDAmplitudes &amps)
    {
        // Canonical RHF implies Brillouin singles vanish at first order, so the
        // natural starting point is zero T1 and MP2 doubles.
        (void)reference;
        for (int i = 0; i < amps.t2.dim1; ++i)
            for (int j = 0; j < amps.t2.dim2; ++j)
                for (int a = 0; a < amps.t2.dim3; ++a)
                    for (int b = 0; b < amps.t2.dim4; ++b)
                        amps.t2(i, j, a, b) = blocks.oovv(i, j, a, b) /
                                              prepared.denominators.d2(
                                                  spatial_index(i), spatial_index(j),
                                                  spatial_index(a), spatial_index(b));
    }
} // namespace

namespace HartreeFock::Correlation::CC
{
    std::expected<RCCSDState, std::string> prepare_rccsd(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
            return std::unexpected("prepare_rccsd: RCCSD is currently available only for single-point calculations.");

        auto reference_res = build_rhf_reference(calculator);
        if (!reference_res)
            return std::unexpected(reference_res.error());

        auto block_res = build_mo_block_cache(calculator, shell_pairs, *reference_res, "RCCSD :");
        if (!block_res)
            return std::unexpected(block_res.error());

        auto denom_res = build_denominator_cache(*reference_res, false);
        if (!denom_res)
            return std::unexpected(denom_res.error());

        RCCSDAmplitudes amplitudes = make_zero_rccsd_amplitudes(*reference_res);
        RCCSDState state{
            .reference = std::move(*reference_res),
            .mo_blocks = std::move(*block_res),
            .denominators = std::move(*denom_res),
            .amplitudes = std::move(amplitudes),
        };
        return state;
    }

    std::expected<void, std::string> run_rccsd(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        auto state_res = prepare_rccsd(calculator, shell_pairs);
        if (!state_res)
            return std::unexpected(state_res.error());

        RCCSDState state = std::move(*state_res);
        const SpinOrbitalReference so_ref = build_spin_orbital_reference(state.reference);
        const SpinOrbitalBlocks so_blocks = build_spin_orbital_blocks(state.reference, state.mo_blocks);

        RCCSDAmplitudes so_amps{
            .t1 = Tensor2D(so_ref.n_occ, so_ref.n_virt, 0.0),
            .t2 = Tensor4D(so_ref.n_occ, so_ref.n_occ, so_ref.n_virt, so_ref.n_virt, 0.0),
        };
        initialize_mp2_guess(so_ref, so_blocks, state, so_amps);

        const unsigned int max_iter =
            std::max(calculator._scf.get_max_cycles(calculator._shells.nbasis()), 100u);
        const double tol_energy = calculator._scf._tol_energy;
        const double tol_residual = calculator._scf._tol_density;
        const bool use_diis = calculator._scf._use_DIIS;
        const double damping = std::clamp(calculator._scf._cc_damping, 0.0, 1.0);

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSD :",
            std::format("Spin-orbital solver dimensions: nocc={} nvirt={}", so_ref.n_occ, so_ref.n_virt));
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "RCCSD :",
            std::format("Convergence targets: |dE|<{:.1e}  rms(res)<{:.1e}", tol_energy, tol_residual));
        HartreeFock::Logger::blank();

        AmplitudeDIIS diis(static_cast<int>(std::max(2u, calculator._scf._DIIS_dim)));
        double energy = compute_rccsd_correlation_energy(so_ref, so_blocks, so_amps);
        double previous_energy = energy;

        for (unsigned int iter = 1; iter <= max_iter; ++iter)
        {
            const auto iter_start = std::chrono::steady_clock::now();

            // Each sweep follows the textbook CC pattern: build disconnected
            // combinations, form intermediates, evaluate residuals, then apply a
            // diagonal Jacobi-style update accelerated by DIIS.
            const TauCache tau_cache = build_tau_cache(so_amps);
            const RCCSDIntermediates ints = build_intermediates(so_ref, so_blocks, so_amps, tau_cache);
            const RCCSDResiduals residuals = build_residuals(so_ref, so_blocks, so_amps, tau_cache, ints);
            const Eigen::VectorXd residual_vec = pack_residuals(residuals);
            const double residual_rms = rms_norm(residual_vec);

            Eigen::VectorXd current = pack_amplitudes(so_amps);
            Eigen::VectorXd updated = current;

            Eigen::Index offset = 0;
            for (int i = 0; i < so_ref.n_occ; ++i)
                for (int a = 0; a < so_ref.n_virt; ++a)
                {
                    updated(offset) += damping * residuals.r1(i, a) /
                                       state.denominators.d1(spatial_index(i), spatial_index(a));
                    ++offset;
                }

            for (int i = 0; i < so_ref.n_occ; ++i)
                for (int j = 0; j < so_ref.n_occ; ++j)
                    for (int a = 0; a < so_ref.n_virt; ++a)
                        for (int b = 0; b < so_ref.n_virt; ++b)
                        {
                            updated(offset) += damping * residuals.r2(i, j, a, b) /
                                               state.denominators.d2(
                                                   spatial_index(i), spatial_index(j),
                                                   spatial_index(a), spatial_index(b));
                            ++offset;
                        }

            const Eigen::VectorXd update_delta = updated - current;
            const double update_rms = rms_norm(update_delta);

            diis.push(updated, residual_vec);
            if (use_diis && diis.ready())
            {
                auto diis_res = diis.extrapolate();
                if (diis_res)
                    updated = std::move(*diis_res);
            }

            unpack_amplitudes(updated, so_amps);
            energy = compute_rccsd_correlation_energy(so_ref, so_blocks, so_amps);
            const double delta_energy = energy - previous_energy;
            previous_energy = energy;

            const double time_sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - iter_start).count();

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "RCCSD Iter :",
                std::format(
                    "{:3d}  E_corr={:.10f}  dE={:+.3e}  rms(res)={:.3e}  rms(step)={:.3e}  diis={}  t={:.3f}s",
                    iter, energy, delta_energy, residual_rms, update_rms, diis.size(), time_sec));

            if (std::abs(delta_energy) < tol_energy && residual_rms < tol_residual)
            {
                calculator._results.correlation_energy = energy;
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "RCCSD :",
                    std::format("Converged in {} iterations.", iter));

                // X5.1: persist the converged amplitudes to a .ccamp sidecar,
                // projected to the spatial layout the generated arbitrary-order
                // path and the sidecar format both use (X5.0). Gated on the
                // same _save_checkpoint flag as the SCF checkpoint and the
                // arbitrary-order write site (rccgen.cpp); a write failure is a
                // warning, never a run failure -- the energy is already in
                // hand. `run_rccsd` is the tensor-based solver (there is no
                // determinant-space backend selector here, unlike run_rccsdt),
                // so this always has dense so_amps to project.
                if (calculator._scf._save_checkpoint && !calculator._checkpoint_path.empty())
                {
                    auto spatial = project_rccsd_amplitudes_to_spatial(so_amps);
                    if (!spatial)
                    {
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Warning, "RCCSD :",
                            std::format("Could not project amplitudes for checkpoint: {}",
                                        spatial.error()));
                    }
                    else
                    {
                        const std::string ccamp_path =
                            std::filesystem::path(calculator._checkpoint_path)
                                .replace_extension(".ccamp")
                                .string();
                        CCAmplitudeCheckpointMeta meta{
                            .max_rank = 2,
                            .method = "ccsd",
                            .basis_name = calculator._basis._basis_name,
                            .n_occ = static_cast<std::uint64_t>(state.reference.n_occ),
                            .n_virt = static_cast<std::uint64_t>(state.reference.n_virt),
                        };
                        auto saved = save_cc_amplitudes(ccamp_path, *spatial, meta);
                        if (!saved)
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Warning, "RCCSD :",
                                std::format("Could not write CC amplitude checkpoint: {}",
                                            saved.error()));
                        else
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Info, "RCCSD :",
                                std::format("Wrote CC amplitude checkpoint '{}' (rank 2).",
                                            ccamp_path));
                    }
                }

                return {};
            }
        }

        return std::unexpected(
            std::format("run_rccsd: failed to converge in {} iterations.", max_iter));
    }

    std::expected<UCCSDState, std::string> prepare_uccsd(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        (void)shell_pairs;
        if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
            return std::unexpected("prepare_uccsd: UCCSD is currently available only for single-point calculations.");

        auto reference_res = build_uhf_reference(calculator);
        if (!reference_res)
            return std::unexpected(reference_res.error());

        return UCCSDState{
            .reference = std::move(*reference_res),
        };
    }

    std::expected<void, std::string> run_uccsd(
        HartreeFock::Calculator &calculator,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        auto state_res = prepare_uccsd(calculator, shell_pairs);
        if (!state_res)
            return std::unexpected(state_res.error());

        auto system_res = build_uhf_spin_orbital_system(
            calculator, shell_pairs, state_res->reference, "UCCSD :");
        if (!system_res)
            return std::unexpected(system_res.error());

        auto corr_res = solve_determinant_cc(
            calculator, *system_res, 2, "UCCSD :");
        if (!corr_res)
            return std::unexpected("run_uccsd: " + corr_res.error());

        calculator._results.correlation_energy = *corr_res;
        return {};
    }
} // namespace HartreeFock::Correlation::CC
