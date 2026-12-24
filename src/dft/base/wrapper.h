#ifndef DFT_LIBXC_WRAPPER_H
#define DFT_LIBXC_WRAPPER_H

#include <algorithm>
#include <array>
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
#include <xc_funcs.h> // libxc 7 no longer includes the ids from xc.h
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

        // A functional libxc 7 no longer defines: a weighted sum of libxc
        // semilocal functionals plus exact exchange and a PT2 fraction
        // (docs/LIBXC_MIGRATION_SCOPE.md). The double hybrids live here; their
        // ids and names are the ones libxc used before 7.0, so inputs and
        // checkpoints keep working, and their definitions reproduce libxc's
        // hyb_gga_xc_b2plyp.c and hyb_gga_xc_pbe_dh.c term for term.
        struct PlanckTerm
        {
            int id = 0;
            double weight = 0.0;
            double omega = 0.0; // the term's "_omega" ext param, when non-zero
        };

        struct PlanckFunctional
        {
            int id;
            const char *name;
            const char *description;
            std::array<PlanckTerm, 2> terms;
            double alpha; // full-range Fock fraction
            double beta;  // short-range-only (erf) Fock fraction
            double omega; // range separation of beta
            double pt2;   // PT2 correlation fraction
        };

        inline constexpr double pbe0_2_ax = 0.7937005259840997373758528196361541301957;   // cbrt(1/2)
        inline constexpr double pbe_qidh_ax = 0.6933612743506347048433522747859617954459; // 1/cbrt(3)

        inline constexpr std::array<PlanckFunctional, 8> planck_functionals{{
            {713, "hyb_gga_xc_b2plyp", "Double hybrid of Grimme",
             {{{XC_GGA_X_B88, 1.0 - 0.53}, {XC_GGA_C_LYP, 1.0 - 0.27}}}, 0.53, 0.0, 0.0, 0.27},
            {721, "hyb_gga_xc_b2gpplyp", "Double hybrid of Karton et al",
             {{{XC_GGA_X_B88, 1.0 - 0.65}, {XC_GGA_C_LYP, 1.0 - 0.36}}}, 0.65, 0.0, 0.0, 0.36},
            {722, "hyb_gga_xc_wb2plyp", "Double hybrid of Casanova-Paez, Dardis and Goerigk",
             {{{XC_GGA_X_ITYH, 1.0 - 0.53, 0.30}, {XC_GGA_C_LYP, 1.0 - 0.27}}}, 1.0, 0.53 - 1.0, 0.30, 0.27},
            {723, "hyb_gga_xc_wb2gpplyp", "Double hybrid of Casanova-Paez, Dardis and Goerigk",
             {{{XC_GGA_X_ITYH, 1.0 - 0.65, 0.27}, {XC_GGA_C_LYP, 1.0 - 0.36}}}, 1.0, 0.65 - 1.0, 0.27, 0.36},
            {725, "hyb_gga_xc_pbe0_dh", "Double hybrid of Bremond and Adamo",
             {{{XC_GGA_X_PBE, 1.0 - 0.50}, {XC_GGA_C_PBE, 1.0 - 0.125}}}, 0.50, 0.0, 0.0, 0.125},
            {726, "hyb_gga_xc_pbe0_2", "Double hybrid of Chai and Mao",
             {{{XC_GGA_X_PBE, 1.0 - pbe0_2_ax}, {XC_GGA_C_PBE, 1.0 - 0.50}}}, pbe0_2_ax, 0.0, 0.0, 0.50},
            {727, "hyb_gga_xc_pbe_qidh", "Double hybrid of Bremond et al",
             {{{XC_GGA_X_PBE, 1.0 - pbe_qidh_ax}, {XC_GGA_C_PBE, 1.0 - 1.0 / 3.0}}}, pbe_qidh_ax, 0.0, 0.0,
             1.0 / 3.0},
            {728, "hyb_gga_xc_ls1dh_pbe", "Double hybrid of Toulouse et al",
             {{{XC_GGA_X_PBE, 1.0 - 0.75}, {XC_GGA_C_PBE, 1.0 - 0.75 * 0.75 * 0.75}}}, 0.75, 0.0, 0.0,
             0.75 * 0.75 * 0.75},
        }};

        // libxc 7 files hybrids under their own families (HYB_GGA, ...); the
        // grid layer dispatches on the semilocal part, and hybridness is
        // carried by the (ω, α, β) triple, so the family is the semilocal one.
        inline constexpr int semilocal_family(int family) noexcept
        {
            switch (family)
            {
            case XC_FAMILY_HYB_LDA:
                return XC_FAMILY_LDA;
            case XC_FAMILY_HYB_GGA:
                return XC_FAMILY_GGA;
            case XC_FAMILY_HYB_MGGA:
                return XC_FAMILY_MGGA;
            default:
                return family;
            }
        }

        inline const PlanckFunctional *find_planck_functional(int id) noexcept
        {
            for (const auto &f : planck_functionals)
                if (f.id == id)
                    return &f;
            return nullptr;
        }

        class Functional
        {
        public:
            static std::expected<Functional, std::string> create(int functional_id, Spin spin)
            {
                Functional functional(spin);
                const PlanckFunctional *planck = find_planck_functional(functional_id);
                const std::size_t nterms = planck ? planck->terms.size() : 1;
                functional.terms_.reserve(nterms);
                for (std::size_t t = 0; t < nterms; ++t)
                {
                    const int id = planck ? planck->terms[t].id : functional_id;
                    functional.terms_.push_back(Term{});
                    Term &term = functional.terms_.back();
                    if (xc_func_init(&term.func, id, static_cast<int>(spin)) != 0)
                    {
                        functional.terms_.pop_back();
                        return std::unexpected("xc_func_init failed for functional id " + std::to_string(id));
                    }
                    term.weight = planck ? planck->terms[t].weight : 1.0;
                    if (planck && planck->terms[t].omega != 0.0)
                        xc_func_set_ext_params_name(&term.func, "_omega", planck->terms[t].omega);
                }

                const xc_func_info_type *first = functional.terms_.front().func.info;
                if (planck)
                {
                    functional.id_ = planck->id;
                    functional.name_ = planck->description;
                    functional.kind_ = XC_EXCHANGE_CORRELATION;
                    functional.family_ = semilocal_family(first->family);
                    // A term's derivatives exist only if every term has them;
                    // the other flags (Laplacian, VV10) if any term has them.
                    constexpr int have = XC_FLAGS_HAVE_EXC | XC_FLAGS_HAVE_VXC | XC_FLAGS_HAVE_FXC |
                                         XC_FLAGS_HAVE_KXC | XC_FLAGS_HAVE_LXC;
                    int all = have, any = 0;
                    for (const Term &term : functional.terms_)
                    {
                        if (semilocal_family(term.func.info->family) != functional.family_)
                            return std::unexpected(std::string("functional ") + planck->name +
                                                   " mixes libxc families");
                        all &= term.func.info->flags;
                        any |= term.func.info->flags;
                    }
                    functional.flags_ = (all & have) | (any & ~have & ~(XC_FLAGS_HYB_CAM | XC_FLAGS_HYB_CAMY));
                    functional.hybrid_ = {planck->omega, planck->alpha, planck->beta};
                    functional.pt2_ = planck->pt2;
                    functional.range_separated_ = planck->omega != 0.0 && planck->beta != 0.0;
                }
                else
                {
                    const xc_func_type &f = functional.terms_.front().func;
                    functional.id_ = first->number;
                    functional.name_ = first->name ? first->name : "unknown";
                    functional.kind_ = first->kind;
                    functional.family_ = semilocal_family(first->family);
                    functional.flags_ = first->flags;
                    xc_hyb_cam_coef(&f, &functional.hybrid_.omega, &functional.hybrid_.alpha,
                                    &functional.hybrid_.beta);
                    functional.range_separated_ =
                        (first->flags & (XC_FLAGS_HYB_CAM | XC_FLAGS_HYB_CAMY | XC_FLAGS_HYB_LC |
                                         XC_FLAGS_HYB_LCY)) != 0;
                }
                return functional;
            }

            ~Functional()
            {
                release();
            }

            Functional(const Functional &) = delete;
            Functional &operator=(const Functional &) = delete;

            Functional(Functional &&other) noexcept
                : terms_(std::move(other.terms_)), spin_(other.spin_), id_(other.id_), name_(std::move(other.name_)),
                  kind_(other.kind_), family_(other.family_), flags_(other.flags_), hybrid_(other.hybrid_),
                  pt2_(other.pt2_), range_separated_(other.range_separated_)
            {
                other.terms_.clear();
                other.spin_ = Spin::Unpolarized;
            }

            Functional &operator=(Functional &&other) noexcept
            {
                if (this != &other)
                {
                    release();
                    terms_ = std::move(other.terms_);
                    other.terms_.clear();
                    spin_ = other.spin_;
                    id_ = other.id_;
                    name_ = std::move(other.name_);
                    kind_ = other.kind_;
                    family_ = other.family_;
                    flags_ = other.flags_;
                    hybrid_ = other.hybrid_;
                    pt2_ = other.pt2_;
                    range_separated_ = other.range_separated_;
                    other.spin_ = Spin::Unpolarized;
                }
                return *this;
            }

            int family() const noexcept
            {
                return terms_.empty() ? XC_FAMILY_UNKNOWN : family_;
            }

            // libxc's XC_FLAGS_* of the functional (for a Planck functional,
            // combined over its terms).
            int flags() const noexcept
            {
                return terms_.empty() ? 0 : flags_;
            }

            Spin spin() const noexcept
            {
                return spin_;
            }

            // libxc's screening thresholds; for a Planck functional the largest
            // over its terms, the point below which some term is screened.
            double dens_threshold() const noexcept { return max_over_terms(&xc_func_type::dens_threshold); }
            double sigma_threshold() const noexcept { return max_over_terms(&xc_func_type::sigma_threshold); }
            double zeta_threshold() const noexcept { return max_over_terms(&xc_func_type::zeta_threshold); }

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
            // Unpolarized: all 1.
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
                return terms_.empty() ? XC_EXCHANGE_CORRELATION : kind_;
            }

            std::string name() const
            {
                return terms_.empty() ? "unknown" : name_;
            }

            // libxc 7 keeps one (ω, α, β) triple per functional: α is the
            // full-range Fock fraction, β the short-range-only (erf) one.
            double exact_exchange_coefficient() const noexcept
            {
                return hybrid_.alpha;
            }

            bool is_hybrid() const noexcept
            {
                return hybrid_.alpha != 0.0 || range_separated_ || pt2_ != 0.0;
            }

            bool is_global_hybrid() const noexcept
            {
                return is_hybrid() && !range_separated_ && pt2_ == 0.0;
            }

            bool is_range_separated() const noexcept
            {
                return range_separated_;
            }

            // Yukawa-screened exchange: the ERI engines evaluate only the erf
            // kernel, so callers must reject these rather than let
            // cam_coefficients() fold them in as if they were erf. libxc 7 has
            // no Gaussian-attenuated hybrid.
            bool has_non_erf_short_range_exchange() const noexcept
            {
                return (flags() & (XC_FLAGS_HYB_CAMY | XC_FLAGS_HYB_LCY)) != 0;
            }

            // libxc's wPBEh exchange (the HSE family and the wPBEh-based LC
            // hybrids) rescales s with Henderson's first scaling, which jumps at
            // s = 1, so the energy and V_xc are discontinuous there and energy
            // finite differences are unreliable (docs/WPBEH_S_SCALING_SCOPE.md).
            bool uses_wpbeh_exchange() const noexcept
            {
                for (const Term &term : terms_)
                {
                    const xc_func_type &f = term.func;
                    if (f.info && f.info->number == XC_GGA_X_WPBEH)
                        return true;
                    for (int i = 0; i < f.n_func_aux; ++i)
                        if (f.func_aux[i] && f.func_aux[i]->info && f.func_aux[i]->info->number == XC_GGA_X_WPBEH)
                            return true;
                }
                return false;
            }

            bool has_pt2_term() const noexcept
            {
                return pt2_ != 0.0;
            }

            bool is_double_hybrid() const noexcept
            {
                return has_pt2_term();
            }

            CAMCoefficients cam_coefficients() const noexcept
            {
                return hybrid_;
            }

            double perturbative_correlation_coefficient() const noexcept
            {
                return pt2_;
            }

            double fock_exchange_coefficient() const noexcept
            {
                return hybrid_.alpha;
            }

            double short_range_exchange_coefficient() const noexcept
            {
                return range_separated_ ? hybrid_.beta : 0.0;
            }

            double range_separation_omega() const noexcept
            {
                return range_separated_ ? hybrid_.omega : 0.0;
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

            // The functional's id (libxc's, or a Planck functional's), for
            // building the same functional in the other spin mode.
            int id() const noexcept
            {
                return terms_.empty() ? 0 : id_;
            }

            bool needs_laplacian() const noexcept
            {
                return (flags() & XC_FLAGS_NEEDS_LAPLACIAN) != 0;
            }

            // VV10 nonlocal correlation (ωB97M-V, B97M-V, ωB97X-V), evaluated on
            // its own grid (docs/META_GGA_SCOPE.md step 4).
            bool has_vv10() const noexcept
            {
                return (flags() & XC_FLAGS_VV10) != 0;
            }

            // VV10 parameters (b, C) from libxc (wB97M-V: 6.0, 0.01).
            std::pair<double, double> vv10_coefficients() const
            {
                double b = 0.0, C = 0.0;
                if (has_vv10() && terms_.size() == 1)
                    xc_nlc_coef(&terms_.front().func, &b, &C);
                return {b, C};
            }

            // libxc exit(1)s inside xc_{lda,gga}_kxc if the functional was
            // built without third derivatives (MAXORDER < 3; Planck builds
            // libxc with MAXORDER=3 in CMakeLists.txt). Guard every kxc call
            // with this so a stray functional is a clean std::unexpected, not a
            // process abort.
            bool has_kxc() const noexcept
            {
                return (flags() & XC_FLAGS_HAVE_KXC) != 0;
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
                accumulate<2>({&exc, &vrho}, [&](const xc_func_type *f, const std::array<double *, 2> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_lda_exc_vxc(f, count, rho.data() + st * nspin, out[0] + st, out[1] + st * nspin);
                    }
                });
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
                accumulate<3>({&exc, &vrho, &vsigma}, [&](const xc_func_type *f, const std::array<double *, 3> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_gga_exc_vxc(f, count, rho.data() + st * nspin, sigma.data() + st * nsigma, out[0] + st,
                                       out[1] + st * nspin, out[2] + st * nsigma);
                    }
                });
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
                accumulate<4>({&exc, &vrho, &vsigma, &vtau},
                              [&](const xc_func_type *f, const std::array<double *, 4> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t s1 = static_cast<std::size_t>(start) * nspin;
                        const std::size_t s3 = static_cast<std::size_t>(start) * nsigma;
                        xc_mgga_exc_vxc(f, count, rho.data() + s1, sigma.data() + s3, lapl.data() + s1,
                                        tau.data() + s1, out[0] + static_cast<std::size_t>(start), out[1] + s1,
                                        out[2] + s3, vlapl.data() + s1, out[3] + s1);
                    }
                });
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
                if (!(flags() & XC_FLAGS_HAVE_FXC))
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
                accumulate<6>({&v2rho2, &v2rhosigma, &v2rhotau, &v2sigma2, &v2sigmatau, &v2tau2},
                              [&](const xc_func_type *f, const std::array<double *, 6> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_mgga_fxc(f, count, rho.data() + st * ns, sigma.data() + st * nsg, lapl.data() + st * ns,
                                    tau.data() + st * ns, out[0] + st * n_rr, out[1] + st * n_rs,
                                    v2rholapl.data() + st * n_rl, out[2] + st * n_rt, out[3] + st * n_ss,
                                    v2sigmalapl.data() + st * n_sl, out[4] + st * n_st, v2lapl2.data() + st * n_ll,
                                    v2lapltau.data() + st * n_lt, out[5] + st * n_tt);
                    }
                });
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
                accumulate<1>({&v2rho2}, [&](const xc_func_type *f, const std::array<double *, 1> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_lda_fxc(f, count, rho.data() + st * nspin, out[0] + st * nv2rho2);
                    }
                });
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
                accumulate<3>({&v2rho2, &v2rhosigma, &v2sigma2},
                              [&](const xc_func_type *f, const std::array<double *, 3> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_gga_fxc(f, count, rho.data() + st * nspin, sigma.data() + st * nsigma,
                                   out[0] + st * nv2rho2, out[1] + st * nv2rhosigma, out[2] + st * nv2sigma2);
                    }
                });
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
                accumulate<1>({&v3rho3}, [&](const xc_func_type *f, const std::array<double *, 1> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_lda_kxc(f, count, rho.data() + st * nspin, out[0] + st * nv3rho3);
                    }
                });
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
                accumulate<4>({&v3rho3, &v3rho2sigma, &v3rhosigma2, &v3sigma3},
                              [&](const xc_func_type *f, const std::array<double *, 4> &out)
                {
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                    for (int start = 0; start < npoints; start += xc_chunk_points)
                    {
                        const int count = std::min(xc_chunk_points, npoints - start);
                        const std::size_t st = static_cast<std::size_t>(start);
                        xc_gga_kxc(f, count, rho.data() + st * nspin, sigma.data() + st * nsigma,
                                   out[0] + st * nv3rho3, out[1] + st * nv3rho2sigma, out[2] + st * nv3rhosigma2,
                                   out[3] + st * nv3sigma3);
                    }
                });
                return {};
            }

        private:
            struct Term
            {
                xc_func_type func{};
                double weight = 1.0;
            };

            explicit Functional(Spin spin) : spin_(spin) {}

            double max_over_terms(double xc_func_type::*field) const noexcept
            {
                double v = 0.0;
                for (const Term &term : terms_)
                    v = std::max(v, term.func.*field);
                return v;
            }

            void release() noexcept
            {
                for (Term &term : terms_)
                    xc_func_end(&term.func);
                terms_.clear();
            }

            // Runs `call` (libxc into the given output pointers) for each term
            // and forms Σ w_t out_t. Every libxc output is linear in the term
            // weight, so this is exact at every derivative order. A single term
            // of weight 1 (every libxc functional) writes straight into `outs`.
            template <std::size_t N, class Call>
            void accumulate(const std::array<std::vector<double> *, N> &outs, const Call &call) const
            {
                if (terms_.size() == 1 && terms_.front().weight == 1.0)
                {
                    std::array<double *, N> p{};
                    for (std::size_t k = 0; k < N; ++k)
                        p[k] = outs[k]->data();
                    call(&terms_.front().func, p);
                    return;
                }
                std::array<std::vector<double>, N> scratch;
                std::array<double *, N> p{};
                for (std::size_t k = 0; k < N; ++k)
                {
                    std::fill(outs[k]->begin(), outs[k]->end(), 0.0);
                    scratch[k].assign(outs[k]->size(), 0.0);
                    p[k] = scratch[k].data();
                }
                for (const Term &term : terms_)
                {
                    call(&term.func, p);
                    for (std::size_t k = 0; k < N; ++k)
                    {
                        double *o = outs[k]->data();
                        const double *s = scratch[k].data();
                        const std::size_t n = outs[k]->size();
                        for (std::size_t i = 0; i < n; ++i)
                            o[i] += term.weight * s[i];
                    }
                }
            }

            std::vector<Term> terms_;
            Spin spin_ = Spin::Unpolarized;
            int id_ = 0;
            std::string name_;
            int kind_ = XC_EXCHANGE_CORRELATION;
            int family_ = XC_FAMILY_UNKNOWN;
            int flags_ = 0;
            CAMCoefficients hybrid_;
            double pt2_ = 0.0;
            bool range_separated_ = false;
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
                for (const auto &planck : planck_functionals)
                    if (candidate == planck.name)
                        return planck.id;
                const int id = xc_functional_get_number(candidate.c_str());
                if (id > 0)
                    return id;
            }

            return std::unexpected("Unknown libxc functional: " + std::string(name));
        }

        inline std::expected<std::string, std::string> functional_name(int functional_id)
        {
            if (const PlanckFunctional *planck = find_planck_functional(functional_id))
                return std::string(planck->name);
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
