#include "tddft.h"

#include "analytic_hessian.h"
#include "ks_orbital_hessian.h"
#include "ks_potential.h"
#include "tddft_exchange.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>

#include "integrals/base.h"
#include "integrals/multipole.h"
#include "io/logging.h"
#include "post_hf/integrals.h"
#include "basis/spherical.h"

namespace DFT::Driver
{

    namespace
    {
        struct UVVisSpectrumPoint
        {
            double energy_ev = 0.0;
            double wavelength_nm = 0.0;
            double intensity = 0.0;
        };

        // Defined further down in this anonymous namespace (A3 S0: no caller
        // outside driver.cpp). ResponseExcitationSpace and ResponseEigenpair
        // stay in driver.h for response_packing.h and its test.
        Eigen::MatrixXd transition_density_matrix(
            const Eigen::Ref<const Eigen::VectorXd> &occupied,
            const Eigen::Ref<const Eigen::VectorXd> &virtual_orbital);

        // TDDFT XC kernel blocks: the analytic f_xc (prepare_uks_xc_kernel) applied
        // to each (occ,virt) transition density in `spaces`, projected onto every
        // target space. Expects polarized functionals and Cartesian AO quantities.
        // It used to be a central difference of V_xc, which broke on the
        // discontinuous wPBEh (HSE) potential (docs/WPBEH_S_SCALING_SCOPE.md).
        std::expected<std::vector<std::vector<Eigen::MatrixXd>>, std::string> build_unrestricted_xc_kernel_blocks(
            const PreparedSystem &prepared,
            const std::vector<ResponseExcitationSpace> &spaces,
            const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
            const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional);

        std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_closed_shell_xc_kernel_blocks(
            const PreparedSystem &prepared,
            const ResponseExcitationSpace &space,
            const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
            const XC::Functional &exchange_functional,
            const XC::Functional &correlation_functional);

        std::string linear_response_method_label(HartreeFock::LinearResponseMethod method)
        {
            switch (method)
            {
            case HartreeFock::LinearResponseMethod::TDA:
                return "TDA";
            case HartreeFock::LinearResponseMethod::Casida:
                return "full Casida";
            }

            return "unknown";
        }

        std::string linear_response_spin_label(HartreeFock::LinearResponseSpin spin)
        {
            switch (spin)
            {
            case HartreeFock::LinearResponseSpin::Auto:
                return "auto";
            case HartreeFock::LinearResponseSpin::Singlet:
                return "singlet";
            case HartreeFock::LinearResponseSpin::Triplet:
                return "triplet";
            case HartreeFock::LinearResponseSpin::SpinConserving:
                return "spin-conserving";
            }

            return "unknown";
        }

        constexpr double EV_NM_CONVERSION = 1239.8419843320026;
        constexpr double UVVIS_BROADENING_EV = 0.15;
        constexpr int UVVIS_SPECTRUM_POINTS = 400;

        double energy_ev_to_wavelength_nm(double energy_ev)
        {
            if (energy_ev <= 1.0e-12)
                return 0.0;
            return EV_NM_CONVERSION / energy_ev;
        }

        std::vector<UVVisSpectrumPoint> build_uvvis_spectrum(
            const std::vector<LinearResponseRoot> &roots,
            double sigma_ev = UVVIS_BROADENING_EV,
            int npoints = UVVIS_SPECTRUM_POINTS)
        {
            std::vector<UVVisSpectrumPoint> spectrum;
            if (roots.empty() || sigma_ev <= 0.0 || npoints < 2)
                return spectrum;

            double min_energy = std::numeric_limits<double>::infinity();
            double max_energy = 0.0;
            for (const LinearResponseRoot &root : roots)
            {
                if (root.excitation_energy_ev <= 1.0e-8)
                    continue;
                min_energy = std::min(min_energy, root.excitation_energy_ev);
                max_energy = std::max(max_energy, root.excitation_energy_ev);
            }

            if (!std::isfinite(min_energy) || max_energy <= 0.0)
                return spectrum;

            const double start_ev = std::max(0.05, min_energy - 4.0 * sigma_ev);
            const double end_ev = std::max(start_ev + 8.0 * sigma_ev, max_energy + 4.0 * sigma_ev);
            const double step_ev = (end_ev - start_ev) / static_cast<double>(npoints - 1);

            spectrum.reserve(static_cast<std::size_t>(npoints));
            for (int point = 0; point < npoints; ++point)
            {
                const double energy_ev = start_ev + step_ev * static_cast<double>(point);
                double intensity = 0.0;
                for (const LinearResponseRoot &root : roots)
                {
                    if (root.excitation_energy_ev <= 1.0e-8)
                        continue;
                    const double delta = (energy_ev - root.excitation_energy_ev) / sigma_ev;
                    intensity += root.oscillator_strength * std::exp(-0.5 * delta * delta);
                }

                spectrum.push_back(
                    UVVisSpectrumPoint{
                        .energy_ev = energy_ev,
                        .wavelength_nm = energy_ev_to_wavelength_nm(energy_ev),
                        .intensity = intensity});
            }

            return spectrum;
        }

        std::vector<UVVisSpectrumPoint> extract_uvvis_peaks(
            const std::vector<UVVisSpectrumPoint> &spectrum,
            std::size_t max_peaks = 5,
            double min_separation_ev = UVVIS_BROADENING_EV / 4.0)
        {
            std::vector<UVVisSpectrumPoint> peaks;
            if (spectrum.size() < 3)
                return peaks;

            for (std::size_t i = 1; i + 1 < spectrum.size(); ++i)
            {
                if (spectrum[i].intensity >= spectrum[i - 1].intensity &&
                    spectrum[i].intensity >= spectrum[i + 1].intensity &&
                    spectrum[i].intensity > 1.0e-12)
                {
                    peaks.push_back(spectrum[i]);
                }
            }

            std::ranges::sort(
                peaks,
                [](const UVVisSpectrumPoint &lhs, const UVVisSpectrumPoint &rhs)
                {
                    return lhs.intensity > rhs.intensity;
                });

            std::vector<UVVisSpectrumPoint> unique_peaks;
            unique_peaks.reserve(std::min(max_peaks, peaks.size()));
            for (const UVVisSpectrumPoint &peak : peaks)
            {
                const bool too_close = std::ranges::any_of(
                    unique_peaks,
                    [&](const UVVisSpectrumPoint &accepted)
                    {
                        return std::abs(accepted.energy_ev - peak.energy_ev) < min_separation_ev;
                    });
                if (too_close)
                    continue;

                unique_peaks.push_back(peak);
                if (unique_peaks.size() >= max_peaks)
                    break;
            }
            std::ranges::sort(
                unique_peaks,
                [](const UVVisSpectrumPoint &lhs, const UVVisSpectrumPoint &rhs)
                {
                    return lhs.energy_ev < rhs.energy_ev;
                });
            return unique_peaks;
        }

        std::expected<std::filesystem::path, std::string> write_uvvis_spectrum_file(
            const HartreeFock::Calculator &calculator,
            const std::vector<UVVisSpectrumPoint> &spectrum,
            double sigma_ev = UVVIS_BROADENING_EV)
        {
            if (spectrum.empty())
                return std::unexpected("no UV-Vis spectrum points were generated");

            std::filesystem::path path = calculator._checkpoint_path;
            path.replace_extension(".uvvis.dat");
            std::ofstream out(path);
            if (!out)
                return std::unexpected("failed to open UV-Vis spectrum output file");

            out << "# Gaussian-broadened UV-Vis spectrum\n";
            out << std::format("# sigma_eV = {:.6f}\n", sigma_ev);
            out << "# Energy_eV Wavelength_nm Intensity_arb\n";
            out << std::fixed << std::setprecision(8);
            for (const UVVisSpectrumPoint &point : spectrum)
            {
                out << std::setw(14) << point.energy_ev
                    << std::setw(16) << point.wavelength_nm
                    << std::setw(18) << point.intensity
                    << "\n";
            }

            return path;
        }

        void print_uvvis_spectrum_report(
            const HartreeFock::Calculator &calculator,
            const std::vector<LinearResponseRoot> &roots)
        {
            const std::vector<UVVisSpectrumPoint> spectrum = build_uvvis_spectrum(roots);
            if (spectrum.empty())
                return;

            auto spectrum_path = write_uvvis_spectrum_file(calculator, spectrum);
            if (spectrum_path)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "UV-Vis Spectrum :",
                    std::format(
                        "Wrote {} Gaussian-broadened points to {} (sigma = {:.3f} eV)",
                        spectrum.size(),
                        spectrum_path->string(),
                        UVVIS_BROADENING_EV));
            }
            else
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "UV-Vis Spectrum :",
                    "Spectrum file write failed: " + spectrum_path.error());
            }

            const std::vector<UVVisSpectrumPoint> peaks = extract_uvvis_peaks(spectrum);
            if (peaks.empty())
                return;

            std::cout << std::string(66, '-') << "\n"
                      << std::setw(14) << "Peak (eV)"
                      << std::setw(16) << "Lambda (nm)"
                      << std::setw(18) << "Intensity (arb)"
                      << "\n"
                      << std::string(66, '-') << "\n";
            for (const UVVisSpectrumPoint &peak : peaks)
            {
                std::cout << std::setw(14) << std::fixed << std::setprecision(6) << peak.energy_ev
                          << std::setw(16) << std::fixed << std::setprecision(3) << peak.wavelength_nm
                          << std::setw(18) << std::fixed << std::setprecision(6) << peak.intensity
                          << "\n";
            }
            std::cout << std::string(66, '-') << "\n";
            HartreeFock::Logger::blank();
        }

        std::expected<std::vector<ResponseEigenpair>, std::string> solve_response_problem(
            const Eigen::Ref<const Eigen::MatrixXd> &A,
            const Eigen::Ref<const Eigen::MatrixXd> &B,
            HartreeFock::LinearResponseMethod method,
            int nroots)
        {
            if (A.rows() != A.cols() || B.rows() != B.cols() || A.rows() != B.rows())
                return std::unexpected("TDDFT response matrices must be square and dimension-matched");

            const int dimension = static_cast<int>(A.rows());
            const int roots_to_keep = std::min(std::max(nroots, 1), dimension);
            std::vector<ResponseEigenpair> roots;
            roots.reserve(static_cast<std::size_t>(roots_to_keep));

            if (method == HartreeFock::LinearResponseMethod::TDA)
            {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(0.5 * (A + A.transpose()));
                if (solver.info() != Eigen::Success)
                    return std::unexpected("TDA diagonalization failed");

                for (int root = 0; root < roots_to_keep; ++root)
                {
                    roots.push_back(
                        ResponseEigenpair{
                            .omega = solver.eigenvalues()(root),
                            .x = solver.eigenvectors().col(root),
                            .y = Eigen::VectorXd::Zero(dimension)});
                }
                return roots;
            }

            const Eigen::MatrixXd S = 0.5 * ((A - B) + (A - B).transpose());
            const Eigen::MatrixXd T = 0.5 * ((A + B) + (A + B).transpose());

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> s_solver(S);
            if (s_solver.info() != Eigen::Success)
                return std::unexpected("Casida metric diagonalization failed");

            const Eigen::VectorXd s_evals = s_solver.eigenvalues();
            if (s_evals.minCoeff() <= 1.0e-10)
            {
                return std::unexpected(std::format(
                    "Casida metric A-B is not positive definite (min eigenvalue = {:.3e})",
                    s_evals.minCoeff()));
            }

            const Eigen::MatrixXd s_vectors = s_solver.eigenvectors();
            const Eigen::VectorXd s_sqrt_diag = s_evals.array().sqrt();
            const Eigen::VectorXd s_inv_sqrt_diag = s_sqrt_diag.array().inverse();
            const Eigen::MatrixXd s_sqrt =
                s_vectors * s_sqrt_diag.asDiagonal() * s_vectors.transpose();
            const Eigen::MatrixXd s_inv_sqrt =
                s_vectors * s_inv_sqrt_diag.asDiagonal() * s_vectors.transpose();

            Eigen::MatrixXd casida = s_sqrt * T * s_sqrt;
            casida = 0.5 * (casida + casida.transpose());

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(casida);
            if (solver.info() != Eigen::Success)
                return std::unexpected("Full Casida diagonalization failed");

            int accepted = 0;
            for (int root = 0; root < dimension && accepted < roots_to_keep; ++root)
            {
                const double omega_sq = solver.eigenvalues()(root);
                if (omega_sq <= 1.0e-12)
                    continue;

                const double omega = std::sqrt(omega_sq);
                const Eigen::VectorXd f = solver.eigenvectors().col(root);
                Eigen::VectorXd x_plus_y = (s_sqrt * f) / std::sqrt(omega);
                Eigen::VectorXd x_minus_y = (s_inv_sqrt * f) * std::sqrt(omega);
                Eigen::VectorXd x = 0.5 * (x_plus_y + x_minus_y);
                Eigen::VectorXd y = 0.5 * (x_plus_y - x_minus_y);

                const double norm = x.squaredNorm() - y.squaredNorm();
                if (std::abs(norm) > 1.0e-12)
                {
                    const double scale = 1.0 / std::sqrt(std::abs(norm));
                    x *= scale;
                    y *= scale;
                }

                roots.push_back(ResponseEigenpair{.omega = omega, .x = std::move(x), .y = std::move(y)});
                ++accepted;
            }

            if (roots.empty())
                return std::unexpected("Full Casida solve did not yield any positive excitation energies");

            return roots;
        }

        void print_linear_response_report(
            const std::vector<LinearResponseRoot> &roots,
            const std::string &method_label,
            const std::string &spin_label,
            bool includes_semilocal_xc,
            double exact_exchange_coefficient,
            double short_range_exchange_coefficient)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Linear Response :",
                short_range_exchange_coefficient == 0.0
                    ? std::format(
                          "{} {} solver with {:.6f} exact-exchange kernel coefficient",
                          method_label,
                          spin_label,
                          exact_exchange_coefficient)
                    : std::format(
                          "{} {} solver with {:.6f} full-range + {:.6f} short-range exact-exchange kernel coefficients",
                          method_label,
                          spin_label,
                          exact_exchange_coefficient,
                          short_range_exchange_coefficient));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Linear Response :",
                includes_semilocal_xc
                    ? "Semilocal XC response kernels are included"
                    : "Semilocal XC response kernels are not included");
            HartreeFock::Logger::blank();

            std::cout << std::string(132, '-') << "\n"
                      << std::setw(6) << "Root"
                      << std::setw(16) << "Omega (Eh)"
                      << std::setw(14) << "Omega (eV)"
                      << std::setw(14) << "Lambda (nm)"
                      << std::setw(14) << "f"
                      << std::setw(16) << "mu_x (au)"
                      << std::setw(16) << "mu_y (au)"
                      << std::setw(16) << "mu_z (au)"
                      << std::setw(20) << "|mu| (Debye)"
                      << "\n"
                      << std::string(132, '-') << "\n";

            for (const LinearResponseRoot &root : roots)
            {
                const double mu_norm_debye = root.transition_dipole.norm() * AU_TO_DEBYE;
                std::cout << std::setw(6) << root.root
                          << std::setw(16) << std::fixed << std::setprecision(8) << root.excitation_energy
                          << std::setw(14) << std::fixed << std::setprecision(7) << root.excitation_energy_ev
                          << std::setw(14) << std::fixed << std::setprecision(3) << root.wavelength_nm
                          << std::setw(14) << std::fixed << std::setprecision(6) << root.oscillator_strength
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.x()
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.y()
                          << std::setw(16) << std::fixed << std::setprecision(6) << root.transition_dipole.z()
                          << std::setw(20) << std::fixed << std::setprecision(6) << mu_norm_debye
                          << "\n";
            }

            std::cout << std::string(132, '-') << "\n";

            for (const LinearResponseRoot &root : roots)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format("  Root {:2d} dominant configurations:", root.root));

                for (const LinearResponseContribution &contribution : root.dominant_contributions)
                {
                    const std::string occupied_label =
                        contribution.occupied_symmetry.empty()
                            ? std::format("{} MO{}", contribution.spin_label, contribution.occupied)
                            : std::format("{} MO{} ({})", contribution.spin_label, contribution.occupied, contribution.occupied_symmetry);
                    const std::string virtual_label =
                        contribution.virtual_symmetry.empty()
                            ? std::format("{} MO{}", contribution.spin_label, contribution.virtual_orbital)
                            : std::format("{} MO{} ({})", contribution.spin_label, contribution.virtual_orbital, contribution.virtual_symmetry);

                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "",
                        std::format("    {:<18} -> {:<18} weight = {:.6f}",
                                    occupied_label,
                                    virtual_label,
                                    contribution.weight));
                }
            }
            HartreeFock::Logger::blank();
        }

    // Declared at the top of this anonymous namespace.
    Eigen::MatrixXd transition_density_matrix(
        const Eigen::Ref<const Eigen::VectorXd> &occupied,
        const Eigen::Ref<const Eigen::VectorXd> &virtual_orbital)
    {
        const Eigen::MatrixXd unsymmetrized = occupied * virtual_orbital.transpose();
        return (0.5 * (unsymmetrized + unsymmetrized.transpose())).eval();
    }

    std::expected<std::vector<std::vector<Eigen::MatrixXd>>, std::string> build_unrestricted_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const std::vector<ResponseExcitationSpace> &spaces,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_alpha_density,
        const Eigen::Ref<const Eigen::MatrixXd> &ground_beta_density,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        const int nspaces = static_cast<int>(spaces.size());
        std::vector<std::vector<Eigen::MatrixXd>> blocks(
            static_cast<std::size_t>(nspaces),
            std::vector<Eigen::MatrixXd>(static_cast<std::size_t>(nspaces)));

        for (int target = 0; target < nspaces; ++target)
            for (int source = 0; source < nspaces; ++source)
                blocks[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)] =
                    Eigen::MatrixXd::Zero(spaces[static_cast<std::size_t>(target)].nov(),
                                          spaces[static_cast<std::size_t>(source)].nov());

        // Analytic f_xc (libxc second derivatives), not a finite difference of
        // V_xc: wPBEh-based functionals (HSE family) have a discontinuous V_xc at
        // reduced gradient s = 1 (libxc s_scaling_2), and a central difference
        // straddling it put a spurious jump/(2 step) into the kernel, shifting
        // spherical water/6-31G* HSE06 roots by up to 4.4e-4 eV
        // (docs/WPBEH_S_SCALING_SCOPE.md).
        auto kernel = prepare_uks_xc_kernel(prepared.molecular_grid, prepared.dense_ao(), ground_alpha_density,
                                            ground_beta_density, exchange_functional, correlation_functional);
        if (!kernel)
            return std::unexpected("TDDFT XC kernel: " + kernel.error());
        const Eigen::Index nao = ground_alpha_density.rows();
        const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(nao, nao);

        // Batch transition densities into UKSXCKernel::apply_batch (up to 64 pairs
        // per grid pass) instead of running n_occ * n_virt separate grid passes.
        struct TrialMeta
        {
            int source;
            int source_column;
        };
        constexpr std::size_t kBatchSize = 64;
        std::vector<Eigen::MatrixXd> batch_alpha, batch_beta;
        std::vector<TrialMeta> batch_meta;
        batch_alpha.reserve(kBatchSize);
        batch_beta.reserve(kBatchSize);
        batch_meta.reserve(kBatchSize);

        auto flush_batch = [&]() -> std::expected<void, std::string>
        {
            if (batch_meta.empty())
                return {};
            auto responses = kernel->apply_batch(batch_alpha, batch_beta);
            if (!responses)
                return std::unexpected("TDDFT XC kernel: " + responses.error());
            for (std::size_t idx = 0; idx < batch_meta.size(); ++idx)
            {
                const int source = batch_meta[idx].source;
                const int source_column = batch_meta[idx].source_column;
                const Eigen::MatrixXd &delta_v_alpha = (*responses)[idx].first;
                const Eigen::MatrixXd &delta_v_beta = (*responses)[idx].second;
                for (int target = 0; target < nspaces; ++target)
                {
                    const ResponseExcitationSpace &target_space = spaces[static_cast<std::size_t>(target)];
                    const Eigen::MatrixXd &delta_v = (target == 0) ? delta_v_alpha : delta_v_beta;
                    const Eigen::MatrixXd projected =
                        target_space.C_occ.transpose() * delta_v * target_space.C_virt;

                    for (int i = 0; i < target_space.n_occ; ++i)
                        for (int a = 0; a < target_space.n_virt; ++a)
                            blocks[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                target_space.flat_index(i, a),
                                source_column) = projected(i, a);
                }
            }
            batch_alpha.clear();
            batch_beta.clear();
            batch_meta.clear();
            return {};
        };

        for (int source = 0; source < nspaces; ++source)
        {
            const ResponseExcitationSpace &source_space = spaces[static_cast<std::size_t>(source)];
            for (int j = 0; j < source_space.n_occ; ++j)
                for (int b = 0; b < source_space.n_virt; ++b)
                {
                    Eigen::MatrixXd delta_density =
                        transition_density_matrix(source_space.C_occ.col(j), source_space.C_virt.col(b));
                    if (source == 0)
                    {
                        batch_alpha.push_back(std::move(delta_density));
                        batch_beta.push_back(zero);
                    }
                    else
                    {
                        batch_alpha.push_back(zero);
                        batch_beta.push_back(std::move(delta_density));
                    }
                    batch_meta.push_back({source, source_space.flat_index(j, b)});
                    if (batch_meta.size() == kBatchSize)
                    {
                        if (auto ok = flush_batch(); !ok)
                            return std::unexpected(ok.error());
                    }
                }
        }
        if (auto ok = flush_batch(); !ok)
            return std::unexpected(ok.error());

        return blocks;
    }

    std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string> build_closed_shell_xc_kernel_blocks(
        const PreparedSystem &prepared,
        const ResponseExcitationSpace &space,
        const Eigen::Ref<const Eigen::MatrixXd> &restricted_density,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional)
    {
        const Eigen::MatrixXd ground_alpha = 0.5 * restricted_density;
        const Eigen::MatrixXd ground_beta = 0.5 * restricted_density;
        const std::vector<ResponseExcitationSpace> duplicated_spaces = {space, space};

        auto blocks = build_unrestricted_xc_kernel_blocks(
            prepared,
            duplicated_spaces,
            ground_alpha,
            ground_beta,
            exchange_functional,
            correlation_functional);
        if (!blocks)
            return std::unexpected(blocks.error());

        return std::make_pair(
            (*blocks)[0][0],
            (*blocks)[0][1]);
    }
    } // namespace

        std::expected<std::vector<LinearResponseRoot>, std::string> run_linear_response(
            HartreeFock::Calculator &calculator,
            const Options &options,
            const DFT::XC::Functional &exchange_functional,
            const DFT::XC::Functional &correlation_functional)
        {
            if (!calculator._info._is_converged)
                return std::unexpected("TDDFT / linear response requires a converged KS reference");

            PreparedSystem prepared;
            prepared.shell_pairs = build_shellpairs(calculator._shells);
            if (auto grids = build_prepared_grids(calculator, prepared); !grids)
                return std::unexpected("TDDFT: " + grids.error());

            const bool unrestricted = calculator._scf._scf == HartreeFock::SCFType::UHF;
            if (!unrestricted && calculator._scf._scf != HartreeFock::SCFType::RHF)
                return std::unexpected("TDDFT / linear response currently supports RKS and UKS references only");

            HartreeFock::LinearResponseSpin spin_mode = calculator._dft._lr_spin;
            if (spin_mode == HartreeFock::LinearResponseSpin::Auto)
                spin_mode = unrestricted ? HartreeFock::LinearResponseSpin::SpinConserving
                                         : HartreeFock::LinearResponseSpin::Singlet;

            if (unrestricted &&
                (spin_mode == HartreeFock::LinearResponseSpin::Singlet ||
                 spin_mode == HartreeFock::LinearResponseSpin::Triplet))
            {
                return std::unexpected(
                    "UKS linear response currently supports spin-conserving roots only; singlet/triplet spin adaptation is restricted to closed-shell RKS");
            }

            // The response runs entirely in the Cartesian AO basis (grid, ERIs,
            // dipoles). In a spherical basis the MO coefficients are lifted once,
            // C_cart = T^T C (T = _cart_to_sph), and the densities with
            // to_cartesian; MO counts come from the coefficient columns.
            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator._shells.nbasis());
            const bool spherical = calculator._shells._spherical;
            const auto cartesian_mos = [&](const Eigen::MatrixXd &C)
            { return HartreeFock::BasisFunctions::mos_to_cartesian(calculator._shells, C); };
            auto P_alpha = HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                     calculator._info._scf.alpha.density);
            if (!P_alpha)
                return std::unexpected("TDDFT: " + P_alpha.error());
            auto P_beta = unrestricted ? HartreeFock::BasisFunctions::to_cartesian(
                                             calculator._shells, calculator._info._scf.beta.density)
                                       : std::expected<Eigen::MatrixXd, std::string>(Eigen::MatrixXd());
            if (!P_beta)
                return std::unexpected("TDDFT: " + P_beta.error());
            std::vector<ResponseExcitationSpace> spaces;
            spaces.reserve(unrestricted ? 2 : 1);

            if (!unrestricted)
            {
                const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);
                if (n_electrons % 2 != 0)
                    return std::unexpected("Closed-shell RKS TDDFT / linear response requires an even number of electrons");

                const Eigen::MatrixXd coefficients = cartesian_mos(calculator._info._scf.alpha.mo_coefficients);
                const int n_occ = n_electrons / 2;
                const int n_virt = static_cast<int>(coefficients.cols()) - n_occ;
                if (n_occ <= 0 || n_virt <= 0)
                    return std::unexpected("TDDFT / linear response requires at least one occupied and one virtual orbital");

                const Eigen::VectorXd &energies = calculator._info._scf.alpha.mo_energies;
                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = (spin_mode == HartreeFock::LinearResponseSpin::Triplet) ? "T" : "S",
                        .n_occ = n_occ,
                        .n_virt = n_virt,
                        .mo_offset = 0,
                        .C_occ = coefficients.leftCols(n_occ),
                        .C_virt = coefficients.middleCols(n_occ, n_virt),
                        .occ_energies = energies.head(n_occ),
                        .virt_energies = energies.tail(n_virt),
                        .mo_symmetry = calculator._info._scf.alpha.mo_symmetry});
            }
            else
            {
                const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);
                const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
                const int n_alpha = (n_electrons + n_unpaired) / 2;
                const int n_beta = (n_electrons - n_unpaired) / 2;
                const Eigen::MatrixXd coeff_alpha = cartesian_mos(calculator._info._scf.alpha.mo_coefficients);
                const Eigen::MatrixXd coeff_beta = cartesian_mos(calculator._info._scf.beta.mo_coefficients);
                const int n_virt_alpha = static_cast<int>(coeff_alpha.cols()) - n_alpha;
                const int n_virt_beta = static_cast<int>(coeff_beta.cols()) - n_beta;
                if (n_alpha <= 0 || n_beta < 0 || n_virt_alpha <= 0 || n_virt_beta <= 0)
                    return std::unexpected("UKS TDDFT / linear response requires occupied and virtual alpha/beta spaces");

                const Eigen::VectorXd &eps_alpha = calculator._info._scf.alpha.mo_energies;
                const Eigen::VectorXd &eps_beta = calculator._info._scf.beta.mo_energies;

                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = "alpha",
                        .n_occ = n_alpha,
                        .n_virt = n_virt_alpha,
                        .mo_offset = 0,
                        .C_occ = coeff_alpha.leftCols(n_alpha),
                        .C_virt = coeff_alpha.middleCols(n_alpha, n_virt_alpha),
                        .occ_energies = eps_alpha.head(n_alpha),
                        .virt_energies = eps_alpha.tail(n_virt_alpha),
                        .mo_symmetry = calculator._info._scf.alpha.mo_symmetry});
                spaces.push_back(
                    ResponseExcitationSpace{
                        .spin_label = "beta",
                        .n_occ = n_beta,
                        .n_virt = n_virt_beta,
                        .mo_offset = 0,
                        .C_occ = coeff_beta.leftCols(n_beta),
                        .C_virt = coeff_beta.middleCols(n_beta, n_virt_beta),
                        .occ_energies = eps_beta.head(n_beta),
                        .virt_energies = eps_beta.tail(n_virt_beta),
                        .mo_symmetry = calculator._info._scf.beta.mo_symmetry});
            }

            const int total_dimension = std::accumulate(
                spaces.begin(),
                spaces.end(),
                0,
                [](int acc, const ResponseExcitationSpace &space)
                { return acc + space.nov(); });
            if (total_dimension <= 0)
                return std::unexpected("TDDFT / linear response built an empty excitation space");

            int offset = 0;
            for (ResponseExcitationSpace &space : spaces)
            {
                space.mo_offset = offset;
                offset += space.nov();
            }

            const int requested_nroots = std::max(calculator._dft._lr_nstates, 1);
            const int requested_root = calculator._dft._lr_root;
            if (requested_root > 0 && requested_root > total_dimension)
            {
                return std::unexpected(std::format(
                    "Requested TDDFT root {} exceeds the excitation-space dimension {}",
                    requested_root,
                    total_dimension));
            }

            const int nroots = std::min(
                std::max(requested_nroots, std::max(requested_root, 1)),
                total_dimension);
            const auto shell_pairs = build_shellpairs(calculator._shells);
            // ensure_eri returns the working-basis (spherical) tensor; the lifted
            // MOs need the Cartesian one.
            std::vector<double> eri_local;
            if (spherical)
                eri_local = _compute_2e(
                    shell_pairs, static_cast<std::size_t>(nbasis), calculator._integral._engine,
                    HartreeFock::ERIKernel::Coulomb, 0.0, calculator._integral._tol_eri,
                    calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
            const std::vector<double> &eri =
                spherical ? eri_local
                          : HartreeFock::Correlation::ensure_eri(calculator, shell_pairs, eri_local,
                                                                 "TDDFT / Linear Response :");

            // Same coefficient source as the SCF (xc_grid.cpp): c_fr K[Coulomb]
            // + c_sr K[erf short-range, omega].  For a global hybrid c_sr = 0
            // and c_fr == exact_exchange_coefficient().
            const double full_range_exchange_coefficient = exchange_functional.fock_exchange_coefficient();
            const double short_range_exchange_coefficient = exchange_functional.short_range_exchange_coefficient();

            // ponytail: a second dense nb^4 AO tensor, matching the dense response design.
            std::vector<double> eri_short_range;
            if (short_range_exchange_coefficient != 0.0)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "TDDFT / Linear Response :",
                    std::format("Building short-range AO ERI tensor (omega = {:.4f})",
                                exchange_functional.range_separation_omega()));
                eri_short_range = _compute_2e(
                    shell_pairs, static_cast<std::size_t>(nbasis), calculator._integral._engine,
                    HartreeFock::ERIKernel::ShortRange, exchange_functional.range_separation_omega(),
                    calculator._integral._tol_eri,
                    calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
            }


            Eigen::MatrixXd A = Eigen::MatrixXd::Zero(total_dimension, total_dimension);
            Eigen::MatrixXd B = Eigen::MatrixXd::Zero(total_dimension, total_dimension);

            const auto add_exact_exchange = [&](const ResponseExcitationSpace &space)
            {
                const auto add_term = [&](const std::vector<double> &ao_eri, double coefficient)
                {
                    if (coefficient == 0.0)
                        return;
                    const std::vector<double> k_a = HartreeFock::Correlation::transform_eri(
                        ao_eri, static_cast<std::size_t>(nbasis),
                        space.C_occ, space.C_occ, space.C_virt, space.C_virt);
                    const std::vector<double> k_b = HartreeFock::Correlation::transform_eri(
                        ao_eri, static_cast<std::size_t>(nbasis),
                        space.C_occ, space.C_virt, space.C_virt, space.C_occ);
                    DFT::LinearResponse::add_same_spin_exact_exchange(
                        A, B, space.mo_offset, space.n_occ, space.n_virt, coefficient, k_a, k_b);
                };
                add_term(eri, full_range_exchange_coefficient);
                add_term(eri_short_range, short_range_exchange_coefficient);
            };

            const auto fill_diagonal_gap = [&](const ResponseExcitationSpace &space)
            {
                for (int i = 0; i < space.n_occ; ++i)
                    for (int a = 0; a < space.n_virt; ++a)
                        A(space.mo_offset + space.flat_index(i, a), space.mo_offset + space.flat_index(i, a)) =
                            space.virt_energies(a) - space.occ_energies(i);
            };

            if (!unrestricted)
            {
                const ResponseExcitationSpace &space = spaces.front();
                fill_diagonal_gap(space);

                const std::vector<double> j_a = HartreeFock::Correlation::transform_eri(
                    eri,
                    static_cast<std::size_t>(nbasis),
                    space.C_occ,
                    space.C_virt,
                    space.C_occ,
                    space.C_virt);
                const std::vector<double> j_b = HartreeFock::Correlation::transform_eri(
                    eri,
                    static_cast<std::size_t>(nbasis),
                    space.C_occ,
                    space.C_virt,
                    space.C_virt,
                    space.C_occ);

                auto response_exchange = DFT::XC::Functional::create(
                    calculator._dft._exchange_id,
                    DFT::XC::Spin::Polarized);
                if (!response_exchange)
                    return std::unexpected("TDDFT response exchange-functional initialization failed: " + response_exchange.error());

                auto response_correlation = DFT::XC::Functional::create(
                    calculator._dft._correlation_id,
                    DFT::XC::Spin::Polarized);
                if (!response_correlation)
                    return std::unexpected("TDDFT response correlation-functional initialization failed: " + response_correlation.error());

                auto kxc_blocks = build_closed_shell_xc_kernel_blocks(
                    prepared,
                    space,
                    *P_alpha,
                    *response_exchange,
                    *response_correlation);
                if (!kxc_blocks)
                    return std::unexpected(kxc_blocks.error());
                auto [kxc_same, kxc_cross] = *kxc_blocks;

                const Eigen::MatrixXd kxc =
                    (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                        ? (kxc_same - kxc_cross).eval()
                        : (kxc_same + kxc_cross).eval();
                const double coulomb_factor =
                    (spin_mode == HartreeFock::LinearResponseSpin::Triplet) ? 0.0 : 2.0;

                auto idx_j = [&](int i, int a, int j, int b) -> std::size_t
                {
                    return ((static_cast<std::size_t>(i) * space.n_virt + a) * space.n_occ + j) * space.n_virt + b;
                };
                // j_b / k_b are transform_eri(...,C_virt,C_occ) so they have shape
                // (nocc, nv, nv, nocc); index (i,a,b,j) uses nv as the third stride
                // and nocc as the fourth.
                auto idx_j_b = [&](int i, int a, int b, int j) -> std::size_t
                {
                    return ((static_cast<std::size_t>(i) * space.n_virt + a) * space.n_virt + b) * space.n_occ + j;
                };
                for (int i = 0; i < space.n_occ; ++i)
                    for (int a = 0; a < space.n_virt; ++a)
                    {
                        const int ia = space.mo_offset + space.flat_index(i, a);
                        for (int j = 0; j < space.n_occ; ++j)
                            for (int b = 0; b < space.n_virt; ++b)
                            {
                                const int jb = space.mo_offset + space.flat_index(j, b);
                                A(ia, jb) += coulomb_factor * j_a[idx_j(i, a, j, b)];
                                B(ia, jb) += coulomb_factor * j_b[idx_j_b(i, a, b, j)];
                                A(ia, jb) += kxc(space.flat_index(i, a), space.flat_index(j, b));
                                B(ia, jb) += kxc(space.flat_index(i, a), space.flat_index(j, b));
                            }
                    }
                add_exact_exchange(space);
            }
            else
            {
                for (const ResponseExcitationSpace &space : spaces)
                    fill_diagonal_gap(space);

                auto kxc_blocks = build_unrestricted_xc_kernel_blocks(
                    prepared,
                    spaces,
                    *P_alpha,
                    *P_beta,
                    exchange_functional,
                    correlation_functional);
                if (!kxc_blocks)
                    return std::unexpected(kxc_blocks.error());

                for (int target = 0; target < static_cast<int>(spaces.size()); ++target)
                {
                    const ResponseExcitationSpace &target_space = spaces[static_cast<std::size_t>(target)];
                    for (int source = 0; source < static_cast<int>(spaces.size()); ++source)
                    {
                        const ResponseExcitationSpace &source_space = spaces[static_cast<std::size_t>(source)];
                        const std::vector<double> j_a = HartreeFock::Correlation::transform_eri(
                            eri,
                            static_cast<std::size_t>(nbasis),
                            target_space.C_occ,
                            target_space.C_virt,
                            source_space.C_occ,
                            source_space.C_virt);
                        const std::vector<double> j_b = HartreeFock::Correlation::transform_eri(
                            eri,
                            static_cast<std::size_t>(nbasis),
                            target_space.C_occ,
                            target_space.C_virt,
                            source_space.C_virt,
                            source_space.C_occ);

                        auto idx_j = [&](int i, int a, int j, int b) -> std::size_t
                        {
                            return ((static_cast<std::size_t>(i) * target_space.n_virt + a) * source_space.n_occ + j) * source_space.n_virt + b;
                        };
                        // j_b is transform_eri(C_occ_t, C_virt_t, C_virt_s, C_occ_s)
                        // so its shape is (nocc_t, nv_t, nv_s, nocc_s); index (i,a,b,j)
                        // uses nv_s as the third stride and nocc_s as the fourth.
                        auto idx_j_b = [&](int i, int a, int b, int j) -> std::size_t
                        {
                            return ((static_cast<std::size_t>(i) * target_space.n_virt + a) * source_space.n_virt + b) * source_space.n_occ + j;
                        };
                        for (int i = 0; i < target_space.n_occ; ++i)
                            for (int a = 0; a < target_space.n_virt; ++a)
                            {
                                const int ia = target_space.mo_offset + target_space.flat_index(i, a);
                                for (int j = 0; j < source_space.n_occ; ++j)
                                    for (int b = 0; b < source_space.n_virt; ++b)
                                    {
                                        const int jb = source_space.mo_offset + source_space.flat_index(j, b);
                                        A(ia, jb) += j_a[idx_j(i, a, j, b)];
                                        B(ia, jb) += j_b[idx_j_b(i, a, b, j)];
                                        A(ia, jb) += (*kxc_blocks)[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                            target_space.flat_index(i, a),
                                            source_space.flat_index(j, b));
                                        B(ia, jb) += (*kxc_blocks)[static_cast<std::size_t>(target)][static_cast<std::size_t>(source)](
                                            target_space.flat_index(i, a),
                                            source_space.flat_index(j, b));
                                    }
                            }
                        if (target == source)
                            add_exact_exchange(target_space);
                    }
                }
            }

            A = 0.5 * (A + A.transpose());
            B = 0.5 * (B + B.transpose());

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "TDDFT / Dense Solve :",
                std::format(
                    "Building {} {} response with {} solved roots in a {}-dimensional excitation space",
                    linear_response_method_label(calculator._dft._lr_method),
                    linear_response_spin_label(spin_mode),
                    nroots,
                    total_dimension));

            auto eigenpairs = solve_response_problem(A, B, calculator._dft._lr_method, nroots);
            if (!eigenpairs)
                return std::unexpected(eigenpairs.error());

            const HartreeFock::MultipoleMatrices multipoles =
                HartreeFock::ObaraSaika::_compute_multipole_matrices(
                    shell_pairs,
                    static_cast<std::size_t>(nbasis),
                    Eigen::Vector3d::Zero());

            std::vector<std::array<Eigen::MatrixXd, 3>> mo_dipole_ov;
            mo_dipole_ov.reserve(spaces.size());
            for (const ResponseExcitationSpace &space : spaces)
            {
                mo_dipole_ov.push_back(
                    {space.C_occ.transpose() * multipoles.dipole[0] * space.C_virt,
                     space.C_occ.transpose() * multipoles.dipole[1] * space.C_virt,
                     space.C_occ.transpose() * multipoles.dipole[2] * space.C_virt});
            }

            std::vector<LinearResponseRoot> roots;
            roots.reserve(eigenpairs->size());

            for (int root_index = 0; root_index < static_cast<int>(eigenpairs->size()); ++root_index)
            {
                const ResponseEigenpair &pair = (*eigenpairs)[static_cast<std::size_t>(root_index)];
                const Eigen::VectorXd transition_amplitudes = pair.x + pair.y;
                Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
                std::vector<LinearResponseContribution> contributions;
                contributions.reserve(static_cast<std::size_t>(total_dimension));

                for (std::size_t space_index = 0; space_index < spaces.size(); ++space_index)
                {
                    const ResponseExcitationSpace &space = spaces[space_index];
                    const auto &dipoles = mo_dipole_ov[space_index];
                    for (int i = 0; i < space.n_occ; ++i)
                        for (int a = 0; a < space.n_virt; ++a)
                        {
                            const int flat = space.mo_offset + space.flat_index(i, a);
                            const double amplitude = transition_amplitudes(flat);
                            if (!unrestricted)
                            {
                                if (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                                {
                                    // Electric dipole transitions vanish in the spin-adapted triplet block.
                                }
                                else
                                {
                                    transition_dipole.x() += std::sqrt(2.0) * amplitude * dipoles[0](i, a);
                                    transition_dipole.y() += std::sqrt(2.0) * amplitude * dipoles[1](i, a);
                                    transition_dipole.z() += std::sqrt(2.0) * amplitude * dipoles[2](i, a);
                                }
                            }
                            else
                            {
                                transition_dipole.x() += amplitude * dipoles[0](i, a);
                                transition_dipole.y() += amplitude * dipoles[1](i, a);
                                transition_dipole.z() += amplitude * dipoles[2](i, a);
                            }

                            const double contribution_weight = pair.x(flat) * pair.x(flat) + pair.y(flat) * pair.y(flat);
                            contributions.push_back(
                                LinearResponseContribution{
                                    .occupied = i + 1,
                                    .virtual_orbital = space.n_occ + a + 1,
                                    .weight = contribution_weight,
                                    .spin_label = space.spin_label,
                                    .occupied_symmetry =
                                        (static_cast<std::size_t>(i) < space.mo_symmetry.size()) ? space.mo_symmetry[static_cast<std::size_t>(i)] : "",
                                    .virtual_symmetry =
                                        (static_cast<std::size_t>(space.n_occ + a) < space.mo_symmetry.size()) ? space.mo_symmetry[static_cast<std::size_t>(space.n_occ + a)] : ""});
                        }
                }

                const double total_weight = std::accumulate(
                    contributions.begin(),
                    contributions.end(),
                    0.0,
                    [](double acc, const LinearResponseContribution &contribution)
                    { return acc + contribution.weight; });
                if (total_weight > 1.0e-12)
                {
                    for (LinearResponseContribution &contribution : contributions)
                        contribution.weight /= total_weight;
                }

                std::ranges::sort(
                    contributions,
                    [](const LinearResponseContribution &lhs, const LinearResponseContribution &rhs)
                    {
                        return lhs.weight > rhs.weight;
                    });
                if (contributions.size() > 3)
                    contributions.resize(3);

                const double oscillator_strength =
                    (spin_mode == HartreeFock::LinearResponseSpin::Triplet)
                        ? 0.0
                        : std::max(0.0, (2.0 / 3.0) * pair.omega * transition_dipole.squaredNorm());

                roots.push_back(
                    LinearResponseRoot{
                        .root = root_index + 1,
                        .excitation_energy = pair.omega,
                        .excitation_energy_ev = pair.omega * HARTREE_TO_EV,
                        .wavelength_nm = energy_ev_to_wavelength_nm(pair.omega * HARTREE_TO_EV),
                        .transition_dipole = transition_dipole,
                        .oscillator_strength = oscillator_strength,
                        .dominant_contributions = std::move(contributions)});
            }

            std::vector<LinearResponseRoot> reported_roots = roots;
            if (requested_root > 0)
            {
                if (requested_root > static_cast<int>(roots.size()))
                {
                    return std::unexpected(std::format(
                        "Requested TDDFT root {} was not found among the {} solved roots",
                        requested_root,
                        roots.size()));
                }

                reported_roots = {roots[static_cast<std::size_t>(requested_root - 1)]};
            }

            print_linear_response_report(
                reported_roots,
                linear_response_method_label(calculator._dft._lr_method),
                linear_response_spin_label(spin_mode),
                true,
                full_range_exchange_coefficient,
                short_range_exchange_coefficient);
            print_uvvis_spectrum_report(calculator, roots);
            return reported_roots;
        }

} // namespace DFT::Driver
