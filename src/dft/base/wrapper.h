#ifndef DFT_LIBXC_WRAPPER_H
#define DFT_LIBXC_WRAPPER_H

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <expected>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef USE_OPENMP
#include <omp.h>
#endif

extern "C"
{
#include <xc.h>
}

namespace DFT
{
    namespace XC
    {
        enum class Spin
        {
            Unpolarized = XC_UNPOLARIZED,
            Polarized = XC_POLARIZED
        };

        // Grid points per libxc call when the exc_vxc evaluations are threaded.
        // Large enough that the per-call setup inside libxc stays amortized,
        // small enough to spread a typical molecular grid (~90k points at
        // `grid normal`) over the available cores.
        inline constexpr int xc_chunk_points = 4096;

        struct CAMCoefficients
        {
            double omega = 0.0;
            double alpha = 0.0;
            double beta = 0.0;
        };

        class Functional
        {
        public:
            static std::expected<Functional, std::string> create(int functional_id, Spin spin)
            {
                Functional functional(spin);
                if (xc_func_init(&functional.func_, functional_id, static_cast<int>(spin)) != 0)
                {
                    return std::unexpected(
                        "xc_func_init failed for functional id " + std::to_string(functional_id));
                }
                functional.initialized_ = true;
                return functional;
            }

            ~Functional()
            {
                if (initialized_)
                    xc_func_end(&func_);
            }

            Functional(const Functional &) = delete;
            Functional &operator=(const Functional &) = delete;

            Functional(Functional &&other) noexcept
                : func_(other.func_), initialized_(other.initialized_), spin_(other.spin_)
            {
                other.initialized_ = false;
                other.spin_ = Spin::Unpolarized;
                std::memset(&other.func_, 0, sizeof(other.func_));
            }

            Functional &operator=(Functional &&other) noexcept
            {
                if (this != &other)
                {
                    if (initialized_)
                        xc_func_end(&func_);
                    func_ = other.func_;
                    initialized_ = other.initialized_;
                    spin_ = other.spin_;
                    other.initialized_ = false;
                    other.spin_ = Spin::Unpolarized;
                    std::memset(&other.func_, 0, sizeof(other.func_));
                }
                return *this;
            }

            const xc_func_type *get() const noexcept
            {
                return &func_;
            }

            xc_func_type *get() noexcept
            {
                return &func_;
            }

            int family() const noexcept
            {
                return func_.info ? func_.info->family : XC_FAMILY_UNKNOWN;
            }

            Spin spin() const noexcept
            {
                return spin_;
            }

            int spin_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 2 : 1;
            }

            int sigma_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 3 : 1;
            }

            // Per-point component counts for libxc's SECOND derivative arrays
            // (docs/DFT_ANALYTIC_FXC_HESSIAN.md, F1). These are NOT the same
            // as spin_components()/sigma_components() -- libxc's internal
            // counters (src/util.c, internal_counters_set_lda/gga) size the
            // second-derivative blocks per the number of INDEPENDENT symmetric
            // pairs, not the number of spin/sigma channels themselves:
            // v2rho2 packs (aa,ab,bb) = 3 (not nspin=2), v2rhosigma packs the
            // 2 rho-channels x 3 sigma-channels = 6 (not nspin*nsigma
            // naively reduced), v2sigma2 packs the 6 independent
            // sigma-sigma pairs. Unpolarized: all three are 1 (nothing to pack).
            int v2rho2_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 3 : 1;
            }

            int v2rhosigma_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 6 : 1;
            }

            int v2sigma2_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 6 : 1;
            }

            // Per-point component counts for libxc's THIRD derivative arrays
            // (N3.5.7, docs/DOUBLE_HYBRID_GRADIENT_KS_VEFF_SCOPE.md). Same
            // "independent symmetric tuples" packing as the second-derivative
            // counts above; the polarized numbers are libxc's documented
            // kxc block sizes (src/util.c internal_counters_set_{lda,gga}).
            // Unpolarized: all 1. Only the unpolarized path is exercised by
            // the RKS double-hybrid gradient; polarized counts are here for
            // the future UKS extension (N3.7).
            int v3rho3_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 4 : 1;
            }

            int v3rho2sigma_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 9 : 1;
            }

            int v3rhosigma2_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 12 : 1;
            }

            int v3sigma3_components() const noexcept
            {
                return (spin_ == Spin::Polarized) ? 10 : 1;
            }

            int kind() const noexcept
            {
                return func_.info ? func_.info->kind : XC_EXCHANGE_CORRELATION;
            }

            std::string name() const
            {
                return (func_.info && func_.info->name) ? func_.info->name : "unknown";
            }

            double exact_exchange_coefficient() const
            {
                return xc_hyb_exx_coef(&func_);
            }

            int hybrid_type() const noexcept
            {
                return xc_hyb_type(&func_);
            }

            bool is_hybrid() const noexcept
            {
                return hybrid_type() != XC_HYB_SEMILOCAL;
            }

            bool is_global_hybrid() const noexcept
            {
                return hybrid_type() == XC_HYB_HYBRID;
            }

            bool is_range_separated() const noexcept
            {
                const int type = hybrid_type();
                if (type == XC_HYB_CAM || type == XC_HYB_CAMY || type == XC_HYB_CAMG)
                    return true;

                if (func_.hyb_type == nullptr)
                    return false;

                for (int term = 0; term < func_.hyb_number_terms; ++term)
                {
                    switch (func_.hyb_type[term])
                    {
                    case XC_HYB_ERF_SR:
                    case XC_HYB_YUKAWA_SR:
                    case XC_HYB_GAUSSIAN_SR:
                        return true;
                    default:
                        break;
                    }
                }
                return false;
            }

            // Yukawa / Gaussian screened exchange: the ERI engines evaluate
            // only the erf kernel, so callers must reject these rather than
            // let cam_coefficients() fold them in as if they were erf.
            bool has_non_erf_short_range_exchange() const noexcept
            {
                if (func_.hyb_type == nullptr)
                    return false;
                for (int term = 0; term < func_.hyb_number_terms; ++term)
                    if (func_.hyb_type[term] == XC_HYB_YUKAWA_SR ||
                        func_.hyb_type[term] == XC_HYB_GAUSSIAN_SR)
                        return true;
                return false;
            }

            // libxc's wPBEh exchange (the HSE family and the wPBEh-based LC
            // hybrids) rescales s with Henderson's first scaling, which jumps at
            // s = 1, so the energy and V_xc are discontinuous there and energy
            // finite differences are unreliable (docs/WPBEH_S_SCALING_SCOPE.md).
            bool uses_wpbeh_exchange() const noexcept
            {
                if (func_.info && func_.info->number == XC_GGA_X_WPBEH)
                    return true;
                for (int i = 0; i < func_.n_func_aux; ++i)
                    if (func_.func_aux[i] && func_.func_aux[i]->info &&
                        func_.func_aux[i]->info->number == XC_GGA_X_WPBEH)
                        return true;
                return false;
            }

            bool has_pt2_term() const noexcept
            {
                if (func_.hyb_type == nullptr || func_.hyb_coeff == nullptr)
                    return false;

                for (int term = 0; term < func_.hyb_number_terms; ++term)
                {
                    if (func_.hyb_type[term] == XC_HYB_PT2)
                        return true;
                }
                return false;
            }

            bool is_double_hybrid() const noexcept
            {
                return hybrid_type() == XC_HYB_DOUBLE_HYBRID || has_pt2_term();
            }

            CAMCoefficients cam_coefficients() const noexcept
            {
                // Collapse libxc's hybrid-term table into the three quantities
                // the rest of Planck actually needs for range-separated
                // functionals.
                CAMCoefficients coefficients;
                if (func_.hyb_type == nullptr || func_.hyb_coeff == nullptr || func_.hyb_omega == nullptr)
                    return coefficients;

                for (int term = 0; term < func_.hyb_number_terms; ++term)
                {
                    switch (func_.hyb_type[term])
                    {
                    case XC_HYB_FOCK:
                        coefficients.alpha += func_.hyb_coeff[term];
                        break;
                    case XC_HYB_ERF_SR:
                    case XC_HYB_YUKAWA_SR:
                    case XC_HYB_GAUSSIAN_SR:
                        coefficients.beta += func_.hyb_coeff[term];
                        if (std::abs(func_.hyb_omega[term]) > 0.0)
                            coefficients.omega = func_.hyb_omega[term];
                        break;
                    default:
                        break;
                    }
                }

                return coefficients;
            }

            double perturbative_correlation_coefficient() const noexcept
            {
                if (func_.hyb_type == nullptr || func_.hyb_coeff == nullptr)
                    return 0.0;

                for (int term = 0; term < func_.hyb_number_terms; ++term)
                {
                    if (func_.hyb_type[term] == XC_HYB_PT2)
                        return func_.hyb_coeff[term];
                }
                return 0.0;
            }

            double fock_exchange_coefficient() const noexcept
            {
                if (is_global_hybrid())
                    return exact_exchange_coefficient();

                if (func_.hyb_type == nullptr || func_.hyb_coeff == nullptr)
                    return 0.0;

                double coefficient = 0.0;
                for (int term = 0; term < func_.hyb_number_terms; ++term)
                {
                    if (func_.hyb_type[term] == XC_HYB_FOCK)
                        coefficient += func_.hyb_coeff[term];
                }
                return coefficient;
            }

            double short_range_exchange_coefficient() const noexcept
            {
                if (!is_range_separated())
                    return 0.0;

                return cam_coefficients().beta;
            }

            double range_separation_omega() const noexcept
            {
                if (!is_range_separated())
                    return 0.0;

                return cam_coefficients().omega;
            }

            bool is_combined_exchange_correlation() const noexcept
            {
                return kind() == XC_EXCHANGE_CORRELATION;
            }

            bool is_lda_like() const noexcept
            {
                return family() == XC_FAMILY_LDA;
            }

            bool is_gga_like() const noexcept
            {
                return family() == XC_FAMILY_GGA;
            }

            bool is_meta_gga_like() const noexcept
            {
                return family() == XC_FAMILY_MGGA;
            }

            // τ-only meta-GGAs are evaluated (docs/META_GGA_SCOPE.md step 1);
            // Laplacian-dependent ones are refused by name.
            bool is_supported_semilocal() const noexcept
            {
                return is_lda_like() || is_gga_like() || (is_meta_gga_like() && !needs_laplacian());
            }

            // The libxc id, for building the same functional in the other spin mode.
            int id() const noexcept
            {
                return func_.info ? func_.info->number : 0;
            }

            bool needs_laplacian() const noexcept
            {
                return func_.info && (func_.info->flags & XC_FLAGS_NEEDS_LAPLACIAN);
            }

            // VV10 nonlocal correlation (ωB97M-V, B97M-V, ωB97X-V): a separate
            // two-grid integral Planck does not evaluate (docs/META_GGA_SCOPE.md
            // step 4), so such a functional is refused rather than run without it.
            bool has_vv10() const noexcept
            {
                return func_.info && (func_.info->flags & XC_FLAGS_VV10);
            }

            // VV10 parameters (b, C) from libxc (wB97M-V: 6.0, 0.01).
            std::pair<double, double> vv10_coefficients() const
            {
                double b = 0.0, C = 0.0;
                if (has_vv10())
                    xc_nlc_coef(&func_, &b, &C);
                return {b, C};
            }

            // libxc exit(1)s inside xc_{lda,gga}_kxc if the functional was
            // built without third derivatives (DISABLE_KXC, the upstream
            // default -- Planck overrides it to OFF in CMakeLists.txt). Guard
            // every kxc call with this so a stray functional is a clean
            // std::unexpected, not a process abort.
            bool has_kxc() const noexcept
            {
                return func_.info && (func_.info->flags & XC_FLAGS_HAVE_KXC);
            }

            std::expected<void, std::string> evaluate_lda_exc_vxc(
                const std::vector<double> &rho,
                int npoints,
                std::vector<double> &exc,
                std::vector<double> &vrho) const
            {
                if (!is_lda_like())
                    return std::unexpected("evaluate_lda_exc_vxc requires an LDA functional");
                if (npoints <= 0)
                    return std::unexpected("evaluate_lda_exc_vxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_lda_exc_vxc received an invalid rho array size");

                exc.resize(static_cast<std::size_t>(npoints));
                vrho.resize(static_cast<std::size_t>(npoints * spin_components()));

                // libxc's exc_vxc routines are a pointwise map: output at point i
                // depends only on the inputs at point i.  Splitting the range into
                // contiguous chunks is therefore an exact partition, not a
                // reduction -- each chunk writes a disjoint output slice, so the
                // result is independent of thread count and scheduling.
                const int nspin = spin_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_lda_exc_vxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        exc.data() + static_cast<std::size_t>(start),
                        vrho.data() + static_cast<std::size_t>(start) * nspin);
                }
                return {};
            }

            std::expected<void, std::string> evaluate_gga_exc_vxc(
                const std::vector<double> &rho,
                const std::vector<double> &sigma,
                int npoints,
                std::vector<double> &exc,
                std::vector<double> &vrho,
                std::vector<double> &vsigma) const
            {
                if (!is_gga_like())
                    return std::unexpected("evaluate_gga_exc_vxc requires a GGA-like functional");
                if (npoints <= 0)
                    return std::unexpected("evaluate_gga_exc_vxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_gga_exc_vxc received an invalid rho array size");
                if (sigma.size() != static_cast<std::size_t>(npoints * sigma_components()))
                    return std::unexpected("evaluate_gga_exc_vxc received an invalid sigma array size");

                exc.resize(static_cast<std::size_t>(npoints));
                vrho.resize(static_cast<std::size_t>(npoints * spin_components()));
                vsigma.resize(static_cast<std::size_t>(npoints * sigma_components()));

                // Same pointwise-map partition as the LDA path above.  Note rho
                // and sigma stride differently (nspin vs nsigma per point), so
                // each chunk offsets its two input arrays by its own stride.
                const int nspin = spin_components();
                const int nsigma = sigma_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_gga_exc_vxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        const_cast<double *>(sigma.data()) + static_cast<std::size_t>(start) * nsigma,
                        exc.data() + static_cast<std::size_t>(start),
                        vrho.data() + static_cast<std::size_t>(start) * nspin,
                        vsigma.data() + static_cast<std::size_t>(start) * nsigma);
                }
                return {};
            }

            // τ-dependent meta-GGA (docs/META_GGA_SCOPE.md step 1). Same
            // chunked pointwise-map shape as the GGA path. lapl is passed as
            // zeros (Laplacian functionals are refused before this); vlapl is
            // a scratch output libxc may write and is discarded.
            std::expected<void, std::string> evaluate_mgga_exc_vxc(
                const std::vector<double> &rho,
                const std::vector<double> &sigma,
                const std::vector<double> &tau,
                int npoints,
                std::vector<double> &exc,
                std::vector<double> &vrho,
                std::vector<double> &vsigma,
                std::vector<double> &vtau) const
            {
                if (!is_meta_gga_like())
                    return std::unexpected("evaluate_mgga_exc_vxc requires a meta-GGA functional");
                if (needs_laplacian())
                    return std::unexpected("evaluate_mgga_exc_vxc: " + name() +
                                           " needs the density Laplacian, which is not evaluated");
                if (npoints <= 0)
                    return std::unexpected("evaluate_mgga_exc_vxc requires at least one grid point");
                const int nspin = spin_components();
                const int nsigma = sigma_components();
                if (rho.size() != static_cast<std::size_t>(npoints * nspin))
                    return std::unexpected("evaluate_mgga_exc_vxc received an invalid rho array size");
                if (sigma.size() != static_cast<std::size_t>(npoints * nsigma))
                    return std::unexpected("evaluate_mgga_exc_vxc received an invalid sigma array size");
                if (tau.size() != static_cast<std::size_t>(npoints * nspin))
                    return std::unexpected("evaluate_mgga_exc_vxc received an invalid tau array size");

                exc.resize(static_cast<std::size_t>(npoints));
                vrho.resize(static_cast<std::size_t>(npoints * nspin));
                vsigma.resize(static_cast<std::size_t>(npoints * nsigma));
                vtau.resize(static_cast<std::size_t>(npoints * nspin));
                const std::vector<double> lapl(static_cast<std::size_t>(npoints * nspin), 0.0);
                std::vector<double> vlapl(static_cast<std::size_t>(npoints * nspin), 0.0);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    const std::size_t s1 = static_cast<std::size_t>(start) * nspin;
                    const std::size_t s3 = static_cast<std::size_t>(start) * nsigma;
                    xc_mgga_exc_vxc(
                        &func_, count,
                        rho.data() + s1, sigma.data() + s3, lapl.data() + s1, tau.data() + s1,
                        exc.data() + static_cast<std::size_t>(start),
                        vrho.data() + s1, vsigma.data() + s3, vlapl.data() + s1, vtau.data() + s1);
                }
                return {};
            }

            // Meta-GGA second derivatives for the response kernel
            // (docs/META_GGA_SCOPE.md step 3). Same chunked shape as
            // evaluate_gga_fxc. Laplacian blocks are computed by libxc into
            // scratch and discarded (Laplacian functionals are refused).
            // Polarized layouts: v2rho2 3, v2rhosigma 6, v2rhotau 4
            // (a_a, a_b, b_a, b_b), v2sigma2 6, v2sigmatau 6 (aa_a, aa_b,
            // ab_a, ab_b, bb_a, bb_b), v2tau2 3 (aa, ab, bb).
            std::expected<void, std::string> evaluate_mgga_fxc(
                const std::vector<double> &rho,
                const std::vector<double> &sigma,
                const std::vector<double> &tau,
                int npoints,
                std::vector<double> &v2rho2,
                std::vector<double> &v2rhosigma,
                std::vector<double> &v2rhotau,
                std::vector<double> &v2sigma2,
                std::vector<double> &v2sigmatau,
                std::vector<double> &v2tau2) const
            {
                if (!is_meta_gga_like())
                    return std::unexpected("evaluate_mgga_fxc requires a meta-GGA functional");
                if (needs_laplacian())
                    return std::unexpected("evaluate_mgga_fxc: " + name() + " needs the density Laplacian");
                if (!func_.info || !(func_.info->flags & XC_FLAGS_HAVE_FXC))
                    return std::unexpected("evaluate_mgga_fxc: " + name() + " has no second derivatives in this libxc build");
                if (npoints <= 0)
                    return std::unexpected("evaluate_mgga_fxc requires at least one grid point");
                const bool pol = spin_ == Spin::Polarized;
                const int ns = spin_components(), nsg = sigma_components();
                const int n_rr = pol ? 3 : 1, n_rs = pol ? 6 : 1, n_rt = pol ? 4 : 1, n_ss = pol ? 6 : 1,
                          n_st = pol ? 6 : 1, n_tt = pol ? 3 : 1, n_rl = pol ? 4 : 1, n_sl = pol ? 6 : 1,
                          n_ll = pol ? 3 : 1, n_lt = pol ? 4 : 1;
                if (rho.size() != static_cast<std::size_t>(npoints * ns) ||
                    sigma.size() != static_cast<std::size_t>(npoints * nsg) ||
                    tau.size() != static_cast<std::size_t>(npoints * ns))
                    return std::unexpected("evaluate_mgga_fxc received an invalid input array size");
                const auto sz = [npoints](int c) { return static_cast<std::size_t>(npoints) * static_cast<std::size_t>(c); };
                v2rho2.assign(sz(n_rr), 0.0);
                v2rhosigma.assign(sz(n_rs), 0.0);
                v2rhotau.assign(sz(n_rt), 0.0);
                v2sigma2.assign(sz(n_ss), 0.0);
                v2sigmatau.assign(sz(n_st), 0.0);
                v2tau2.assign(sz(n_tt), 0.0);
                const std::vector<double> lapl(sz(ns), 0.0);
                std::vector<double> v2rholapl(sz(n_rl)), v2sigmalapl(sz(n_sl)), v2lapl2(sz(n_ll)), v2lapltau(sz(n_lt));
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    const std::size_t st = static_cast<std::size_t>(start);
                    xc_mgga_fxc(&func_, count, rho.data() + st * ns, sigma.data() + st * nsg, lapl.data() + st * ns,
                                tau.data() + st * ns, v2rho2.data() + st * n_rr, v2rhosigma.data() + st * n_rs,
                                v2rholapl.data() + st * n_rl, v2rhotau.data() + st * n_rt, v2sigma2.data() + st * n_ss,
                                v2sigmalapl.data() + st * n_sl, v2sigmatau.data() + st * n_st, v2lapl2.data() + st * n_ll,
                                v2lapltau.data() + st * n_lt, v2tau2.data() + st * n_tt);
                }
                return {};
            }

            // Analytic XC second derivative (docs/DFT_ANALYTIC_FXC_HESSIAN.md,
            // F1). Mirrors evaluate_lda_exc_vxc exactly -- same chunked/threaded
            // shape, same guards, same pointwise-map argument for thread-count
            // invariance (output at point i depends only on input at point i).
            std::expected<void, std::string> evaluate_lda_fxc(
                const std::vector<double> &rho,
                int npoints,
                std::vector<double> &v2rho2) const
            {
                if (!is_lda_like())
                    return std::unexpected("evaluate_lda_fxc requires an LDA functional");
                if (npoints <= 0)
                    return std::unexpected("evaluate_lda_fxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_lda_fxc received an invalid rho array size");

                v2rho2.resize(static_cast<std::size_t>(npoints * v2rho2_components()));

                const int nspin = spin_components();
                const int nv2rho2 = v2rho2_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_lda_fxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        v2rho2.data() + static_cast<std::size_t>(start) * nv2rho2);
                }
                return {};
            }

            std::expected<void, std::string> evaluate_gga_fxc(
                const std::vector<double> &rho,
                const std::vector<double> &sigma,
                int npoints,
                std::vector<double> &v2rho2,
                std::vector<double> &v2rhosigma,
                std::vector<double> &v2sigma2) const
            {
                if (!is_gga_like())
                    return std::unexpected("evaluate_gga_fxc requires a GGA-like functional");
                if (npoints <= 0)
                    return std::unexpected("evaluate_gga_fxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_gga_fxc received an invalid rho array size");
                if (sigma.size() != static_cast<std::size_t>(npoints * sigma_components()))
                    return std::unexpected("evaluate_gga_fxc received an invalid sigma array size");

                v2rho2.resize(static_cast<std::size_t>(npoints * v2rho2_components()));
                v2rhosigma.resize(static_cast<std::size_t>(npoints * v2rhosigma_components()));
                v2sigma2.resize(static_cast<std::size_t>(npoints * v2sigma2_components()));

                const int nspin = spin_components();
                const int nsigma = sigma_components();
                const int nv2rho2 = v2rho2_components();
                const int nv2rhosigma = v2rhosigma_components();
                const int nv2sigma2 = v2sigma2_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_gga_fxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        const_cast<double *>(sigma.data()) + static_cast<std::size_t>(start) * nsigma,
                        v2rho2.data() + static_cast<std::size_t>(start) * nv2rho2,
                        v2rhosigma.data() + static_cast<std::size_t>(start) * nv2rhosigma,
                        v2sigma2.data() + static_cast<std::size_t>(start) * nv2sigma2);
                }
                return {};
            }

            // Analytic XC THIRD derivative (N3.5.7,
            // docs/DOUBLE_HYBRID_GRADIENT_KS_VEFF_SCOPE.md). Eq. 33's Term 1
            // of the double-hybrid PT2 gradient differentiates the response
            // operator R(D'), which already carries f^(2), so it needs
            // f^(3). Mirrors evaluate_lda_fxc/evaluate_gga_fxc exactly --
            // same chunked/threaded shape, guards, pointwise-map argument.
            std::expected<void, std::string> evaluate_lda_kxc(
                const std::vector<double> &rho,
                int npoints,
                std::vector<double> &v3rho3) const
            {
                if (!is_lda_like())
                    return std::unexpected("evaluate_lda_kxc requires an LDA functional");
                if (!has_kxc())
                    return std::unexpected("evaluate_lda_kxc: functional '" + name() +
                                           "' was built without third derivatives (kxc)");
                if (npoints <= 0)
                    return std::unexpected("evaluate_lda_kxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_lda_kxc received an invalid rho array size");

                v3rho3.resize(static_cast<std::size_t>(npoints * v3rho3_components()));

                const int nspin = spin_components();
                const int nv3rho3 = v3rho3_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_lda_kxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        v3rho3.data() + static_cast<std::size_t>(start) * nv3rho3);
                }
                return {};
            }

            std::expected<void, std::string> evaluate_gga_kxc(
                const std::vector<double> &rho,
                const std::vector<double> &sigma,
                int npoints,
                std::vector<double> &v3rho3,
                std::vector<double> &v3rho2sigma,
                std::vector<double> &v3rhosigma2,
                std::vector<double> &v3sigma3) const
            {
                if (!is_gga_like())
                    return std::unexpected("evaluate_gga_kxc requires a GGA-like functional");
                if (!has_kxc())
                    return std::unexpected("evaluate_gga_kxc: functional '" + name() +
                                           "' was built without third derivatives (kxc)");
                if (npoints <= 0)
                    return std::unexpected("evaluate_gga_kxc requires at least one grid point");
                if (rho.size() != static_cast<std::size_t>(npoints * spin_components()))
                    return std::unexpected("evaluate_gga_kxc received an invalid rho array size");
                if (sigma.size() != static_cast<std::size_t>(npoints * sigma_components()))
                    return std::unexpected("evaluate_gga_kxc received an invalid sigma array size");

                v3rho3.resize(static_cast<std::size_t>(npoints * v3rho3_components()));
                v3rho2sigma.resize(static_cast<std::size_t>(npoints * v3rho2sigma_components()));
                v3rhosigma2.resize(static_cast<std::size_t>(npoints * v3rhosigma2_components()));
                v3sigma3.resize(static_cast<std::size_t>(npoints * v3sigma3_components()));

                const int nspin = spin_components();
                const int nsigma = sigma_components();
                const int nv3rho3 = v3rho3_components();
                const int nv3rho2sigma = v3rho2sigma_components();
                const int nv3rhosigma2 = v3rhosigma2_components();
                const int nv3sigma3 = v3sigma3_components();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int start = 0; start < npoints; start += xc_chunk_points)
                {
                    const int count = std::min(xc_chunk_points, npoints - start);
                    xc_gga_kxc(
                        &func_,
                        count,
                        const_cast<double *>(rho.data()) + static_cast<std::size_t>(start) * nspin,
                        const_cast<double *>(sigma.data()) + static_cast<std::size_t>(start) * nsigma,
                        v3rho3.data() + static_cast<std::size_t>(start) * nv3rho3,
                        v3rho2sigma.data() + static_cast<std::size_t>(start) * nv3rho2sigma,
                        v3rhosigma2.data() + static_cast<std::size_t>(start) * nv3rhosigma2,
                        v3sigma3.data() + static_cast<std::size_t>(start) * nv3sigma3);
                }
                return {};
            }

        private:
            explicit Functional(Spin spin) : spin_(spin)
            {
                std::memset(&func_, 0, sizeof(func_));
            }

            xc_func_type func_{};
            bool initialized_ = false;
            Spin spin_ = Spin::Unpolarized;
        };

        inline std::string version_string()
        {
            return xc_version_string();
        }

        inline std::expected<int, std::string> functional_id(std::string_view name)
        {
            if (name.empty())
                return std::unexpected("libxc functional name must not be empty");

            const bool numeric = std::all_of(name.begin(), name.end(),
                                             [](unsigned char c)
                                             { return std::isdigit(c) != 0; });
            if (numeric)
            {
                int parsed = 0;
                const char *begin = name.data();
                const char *end = begin + name.size();
                const auto [ptr, ec] = std::from_chars(begin, end, parsed);
                if (ec != std::errc{} || ptr != end || parsed <= 0)
                {
                    return std::unexpected("Invalid numeric libxc functional id: " +
                                           std::string(name));
                }
                return parsed;
            }

            std::string normalized(name);
            std::transform(
                normalized.begin(),
                normalized.end(),
                normalized.begin(),
                [](unsigned char c)
                {
                    if (c == '-' || std::isspace(c))
                        return '_';
                    return static_cast<char>(std::tolower(c));
                });

            std::vector<std::string> candidates = {normalized};
            // Be forgiving about user-facing names and try the common libxc
            // prefixes before declaring the functional unknown.
            const auto starts_with = [&normalized](std::string_view prefix)
            {
                return normalized.rfind(prefix, 0) == 0;
            };

            if (!starts_with("lda_") &&
                !starts_with("gga_") &&
                !starts_with("hyb_") &&
                !starts_with("mgga_") &&
                !starts_with("hyb_mgga_"))
            {
                candidates.push_back("hyb_gga_xc_" + normalized);
                candidates.push_back("gga_xc_" + normalized);
                candidates.push_back("hyb_gga_x_" + normalized);
                candidates.push_back("gga_x_" + normalized);
                candidates.push_back("gga_c_" + normalized);
                candidates.push_back("hyb_mgga_xc_" + normalized);
                candidates.push_back("mgga_xc_" + normalized);
            }

            for (const auto &candidate : candidates)
            {
                const int id = xc_functional_get_number(candidate.c_str());
                if (id > 0)
                    return id;
            }

            return std::unexpected("Unknown libxc functional: " + std::string(name));
        }

        inline std::expected<std::string, std::string> functional_name(int functional_id)
        {
            const char *name = xc_functional_get_name(functional_id);
            if (!name)
            {
                return std::unexpected(
                    "Unknown libxc functional id: " + std::to_string(functional_id));
            }
            return name;
        }

        inline std::string reference()
        {
            return xc_reference();
        }

    } // namespace XC

} // namespace DFT

#endif // DFT_LIBXC_WRAPPER_H
