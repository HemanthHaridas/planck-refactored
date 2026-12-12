#include "driver.h"

#include "analytic_hessian.h"
#include "bsse/counterpoise.h"
#include "post_hf/ri/ri_eri.h"
#include "dispersion.h"
#include "ks_orbital_hessian.h"
#include "response_gmres.h"
#include "tddft_exchange.h"
#include "uks_level_shift.h"
#include "post_hf/casscf/aug-hessian.h"
#include "post_hf/casscf/orbital.h"

#include <Eigen/QR>
#include <Eigen/Eigenvalues>

#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>

#include "base/mpi_env.h"
#include "base/wrapper.h"
#include "basis/basis.h"
#include "dft_gradient.h"
#include "freq/hessian.h"
#include "gradient/gradient.h"
#include "integrals/base.h"
#include "integrals/os.h"
#include "io/checkpoint.h"
#include "io/logging.h"
#include "io/results_json.h"
#include "opt/geomopt.h"
#include "populations/esp.h"
#include "populations/multipole.h"
#include "populations/polarizability.h"
#include "post_hf/integrals.h"
#include "post_hf/mp2.h"
#include "basis/spherical.h"
#include "scf/sad.h"
#include "scf/stability.h"
#include "scf/working_state.h"
#include "scf/scf.h"
#include "symmetry/integral_symmetry.h"
#include "symmetry/mo_symmetry.h"
#include "symmetry/symmetry.h"

namespace DFT::Driver
{

    // MPI grid partition: this rank's contiguous slice [begin, end) of the
    // npoints grid points, split as evenly as possible. Serial builds get
    // rank 0 / size 1 => [0, npoints), i.e. all points, so the sliced grid
    // calls degrade to the whole-grid form. The remainder (npoints % size) is
    // spread one-per-rank across the low ranks so slices differ by at most one
    // point. Contiguous (not strided) keeps each rank's points spatially
    // coherent for AO screening; the reduce is a sum so order does not matter.
    inline std::pair<Eigen::Index, Eigen::Index>
    mpi_grid_slice(Eigen::Index npoints)
    {
        const Eigen::Index size = static_cast<Eigen::Index>(HartreeFock::Mpi::size());
        const Eigen::Index rank = static_cast<Eigen::Index>(HartreeFock::Mpi::rank());
        if (size <= 1)
            return {0, npoints};
        const Eigen::Index base = npoints / size;
        const Eigen::Index rem = npoints % size;
        const Eigen::Index begin = rank * base + std::min(rank, rem);
        const Eigen::Index end = begin + base + (rank < rem ? 1 : 0);
        return {begin, end};
    }

    // Sum the slice-local XC energy scalars across ranks so the full-grid totals
    // feed the SCF energy and the electron-count check. Per-point arrays inside
    // xc_grid stay slice-local (each rank only assembles its own points), so
    // ONLY these reduced scalars are touched. No-op when serial.
    inline void reduce_partial_xc_scalars(XCGridEvaluation &xc_grid)
    {
        if (!HartreeFock::Mpi::distributed())
            return;
        double scalars[5] = {
            xc_grid.total_energy, xc_grid.exchange_energy,
            xc_grid.correlation_energy, xc_grid.integrated_electrons, xc_grid.nlc_energy};
        HartreeFock::Mpi::allreduce_inplace(scalars, 5);
        xc_grid.total_energy = scalars[0];
        xc_grid.exchange_energy = scalars[1];
        xc_grid.correlation_energy = scalars[2];
        xc_grid.integrated_electrons = scalars[3];
        xc_grid.nlc_energy = scalars[4];
    }

    namespace
    {
        // DIIS-residual stall floor for the KS SCF (SCF::is_converged). Above
        // HF's 1e-10: the pure-SOSCF deadband stops at a KS residual of 4.1e-10
        // (water_rks_pbe_soscf_puredeadband_631g); the lone-He hcore stall it
        // must catch sits at ~1e-3 (he2_rks_b3lyp_cp_ccpvdz).
        constexpr double kKsDiisStallFloor = 1E-8;

        DFT::GridLevel to_grid_level(HartreeFock::DFTGridQuality quality)
        {
            switch (quality)
            {
            case HartreeFock::DFTGridQuality::Coarse:
                return DFT::GridLevel::Coarse;
            case HartreeFock::DFTGridQuality::Normal:
                return DFT::GridLevel::Normal;
            case HartreeFock::DFTGridQuality::Fine:
                return DFT::GridLevel::Fine;
            case HartreeFock::DFTGridQuality::UltraFine:
                return DFT::GridLevel::UltraFine;
            }

            return DFT::GridLevel::Normal;
        }

        std::expected<DFT::ResolvedGridSpec, std::string> resolve_calculator_grid_spec(
            const HartreeFock::Calculator &calculator)
        {
            const auto policy = DFT::grid_pruning_policy_from_name(calculator._dft._grid_policy);
            if (!policy)
                return std::unexpected(policy.error());
            return DFT::resolve_grid_spec(DFT::GridRequest{
                to_grid_level(calculator._dft._grid),
                calculator._dft._grid_angular_points,
                calculator._dft._grid_radial_points,
                *policy});
        }

        // The KS quadrature of a prepared system: the main grid and its
        // screened AOs at the calculator's spec and the current geometry, and
        // the VV10 grid when the functional carries VV10. Every prepare path
        // (SCF, TDDFT, displaced geometries) builds its grids here.
        std::expected<void, std::string> build_prepared_grids(
            const HartreeFock::Calculator &calculator, PreparedSystem &prepared)
        {
            auto grid_spec = resolve_calculator_grid_spec(calculator);
            if (!grid_spec)
                return std::unexpected(grid_spec.error());
            prepared.grid_spec = *grid_spec;
            prepared.grid_preset = grid_spec->preset;
            auto molecular_grid = MakeMolecularGrid(calculator._molecule, *grid_spec);
            if (!molecular_grid)
                return std::unexpected("DFT molecular grid construction failed: " + molecular_grid.error());
            prepared.molecular_grid = std::move(*molecular_grid);
            auto ao_grid = evaluate_screened_ao_basis_on_grid(calculator._shells, prepared.molecular_grid);
            if (!ao_grid)
                return std::unexpected("DFT AO grid evaluation failed: " + ao_grid.error());
            prepared.set_ao_blocks(std::move(*ao_grid));

            // The exchange id is resolved by initialize_functionals before any
            // prepare path runs; the VV10 flag does not depend on the spin mode.
            prepared.vv10.reset();
            std::optional<XC::Functional> exchange;
            if (calculator._dft._exchange_id > 0)
                if (auto x = XC::Functional::create(calculator._dft._exchange_id, XC::Spin::Unpolarized))
                    exchange = std::move(*x);
            if (exchange && exchange->has_vv10())
            {
                auto vv10_spec = DFT::resolve_grid_spec(DFT::GridRequest{
                    DFT::GridLevel::Normal, 0, 0, DFT::GridPruningPolicy::PySCFNWChem213});
                if (!vv10_spec)
                    return std::unexpected("VV10 grid specification failed: " + vv10_spec.error());
                auto vv10_grid = MakeMolecularGrid(calculator._molecule, *vv10_spec);
                if (!vv10_grid)
                    return std::unexpected("VV10 grid construction failed: " + vv10_grid.error());
                auto vv10_ao = evaluate_screened_ao_basis_on_grid(calculator._shells, *vv10_grid);
                if (!vv10_ao)
                    return std::unexpected("VV10 AO grid evaluation failed: " + vv10_ao.error());
                const auto [b, C] = exchange->vv10_coefficients();
                prepared.vv10 = PreparedSystem::VV10Grid{std::move(*vv10_grid), std::move(*vv10_ao), b, C};
            }
            return {};
        }

        // UKS global-double-hybrid gradients are qualified only on the fixed
        // V4 physical-radius quadrature.  Requiring the explicit radial
        // override and no angular override prevents a superficially similar
        // input from silently selecting a different grid in displaced runs.
        std::expected<void, std::string> validate_qualified_uks_dh_grid(
            const HartreeFock::Calculator &calculator)
        {
            const auto grid = resolve_calculator_grid_spec(calculator);
            if (!grid)
                return std::unexpected("UKS double-hybrid gradient grid resolution failed: " + grid.error());
            if (grid->pruning_policy != DFT::GridPruningPolicy::G43V4QualifiedV1 ||
                grid->request.radial_points != 135 || grid->request.angular_points != 0)
            {
                return std::unexpected(
                    "UKS double-hybrid gradients require grid_policy g4-3-v4, "
                    "grid_radial_points 135, and no grid_angular_points override.");
            }
            return {};
        }

        // Meta-GGA analytic gradients (docs/META_GGA_SCOPE.md step 2): the
        // orientation audit passed the default tier (3e-5 Ha/Bohr) on every
        // fixture only at pyscf-nwchem-2.13@ultrafine (worst: benzene M06-L
        // 9.8e-6). The default @fine fails it (benzene M06-L 4.9e-5), and so
        // does an unpruned 590 grid on the default radial count (H2O2+ M06-L
        // 3.8e-5). A tau-aware pruning rule is the long-term replacement.
        std::expected<void, std::string> validate_qualified_meta_gga_grid(
            const HartreeFock::Calculator &calculator)
        {
            const auto grid = resolve_calculator_grid_spec(calculator);
            if (!grid)
                return std::unexpected("meta-GGA gradient grid resolution failed: " + grid.error());
            if (grid->pruning_policy != DFT::GridPruningPolicy::PySCFNWChem213 ||
                grid->request.level != DFT::GridLevel::UltraFine ||
                grid->request.radial_points != 0 || grid->request.angular_points != 0)
            {
                return std::unexpected(
                    "meta-GGA analytic gradients require grid ultrafine with the default grid_policy "
                    "(pyscf-nwchem-2.13) and no grid_radial_points / grid_angular_points override: "
                    "only that grid passed the gradient orientation audit for meta-GGAs "
                    "(docs/META_GGA_SCOPE.md step 2).");
            }
            return {};
        }

        constexpr double NUMERICAL_GRADIENT_STEP_BOHR = 1.0e-3;

        bool dft_gradient_debug_enabled()
        {
            const char *value = std::getenv("PLANCK_DFT_GRADIENT_DEBUG");
            return value != nullptr && std::string(value) != "0";
        }

        Eigen::MatrixXd rotate_gradient_rows(
            const Eigen::Ref<const Eigen::MatrixXd> &gradient,
            const Eigen::Matrix3d &rotation)
        {
            return (gradient * rotation).eval();
        }

        struct LinearResponseContribution
        {
            int occupied = 0;
            int virtual_orbital = 0;
            double weight = 0.0;
            std::string spin_label;
            std::string occupied_symmetry;
            std::string virtual_symmetry;
        };

        struct LinearResponseRoot
        {
            int root = 0;
            double excitation_energy = 0.0;
            double excitation_energy_ev = 0.0;
            double wavelength_nm = 0.0;
            Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
            double oscillator_strength = 0.0;
            std::vector<LinearResponseContribution> dominant_contributions;
        };

        struct UVVisSpectrumPoint
        {
            double energy_ev = 0.0;
            double wavelength_nm = 0.0;
            double intensity = 0.0;
        };

        struct DavidsonEigenpairResult
        {
            Eigen::VectorXd eigenvalues;
            Eigen::MatrixXd eigenvectors;
            Eigen::VectorXd residual_norms;
            int iterations = 0;
            bool converged = false;
        };

        template <typename Apply>
        std::expected<DavidsonEigenpairResult, std::string> davidson_lowest_eigenpairs(
            int dimension,
            int nroots,
            const Eigen::VectorXd &diagonal,
            Apply &&apply,
            double tolerance,
            int max_iterations,
            int max_subspace_dimension)
        {
            if (dimension <= 0 || nroots <= 0)
            {
                return DavidsonEigenpairResult{
                    .eigenvalues = Eigen::VectorXd(),
                    .eigenvectors = Eigen::MatrixXd(dimension, 0),
                    .residual_norms = Eigen::VectorXd(),
                    .iterations = 0,
                    .converged = true};
            }

            if (diagonal.size() != dimension)
                return std::unexpected("Davidson solver received a diagonal with inconsistent dimension");

            const int nr = std::min(nroots, dimension);
            const int initial_subspace = std::min(dimension, std::max(2 * nr, 4));
            const int subspace_limit = std::max(initial_subspace + 1, max_subspace_dimension);

            Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(dimension, initial_subspace);
            std::vector<int> order(static_cast<std::size_t>(dimension));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int lhs, int rhs)
                             { return diagonal(lhs) < diagonal(rhs); });
            for (int col = 0; col < initial_subspace; ++col)
                basis(order[static_cast<std::size_t>(col)], col) = 1.0;

            {
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(basis);
                basis = qr.householderQ() * Eigen::MatrixXd::Identity(dimension, initial_subspace);
            }

            DavidsonEigenpairResult result{
                .eigenvalues = Eigen::VectorXd::Zero(nr),
                .eigenvectors = Eigen::MatrixXd::Zero(dimension, nr),
                .residual_norms = Eigen::VectorXd::Constant(nr, std::numeric_limits<double>::infinity()),
                .iterations = 0,
                .converged = false};

            // sigma_basis caches apply(basis) column by column: a basis vector,
            // once added, is never modified until a restart, so only new columns
            // cost an operator application (one per vector, not one per vector
            // per iteration).
            Eigen::MatrixXd sigma_basis(dimension, 0);
            for (int iteration = 0; iteration < max_iterations; ++iteration)
            {
                const int m = static_cast<int>(basis.cols());
                const int have = static_cast<int>(sigma_basis.cols());
                sigma_basis.conservativeResize(Eigen::NoChange, m);
                for (int col = have; col < m; ++col)
                    sigma_basis.col(col) = apply(basis.col(col));

                const Eigen::MatrixXd projected = basis.transpose() * sigma_basis;
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> projected_solver(projected);
                if (projected_solver.info() != Eigen::Success)
                    return std::unexpected("TDDFT / Davidson projected diagonalization failed");

                result.iterations = iteration + 1;
                result.eigenvalues = projected_solver.eigenvalues().head(nr);
                const Eigen::MatrixXd projected_vectors = projected_solver.eigenvectors().leftCols(nr);
                result.eigenvectors = basis * projected_vectors;

                double max_residual = 0.0;
                std::vector<Eigen::VectorXd> corrections;
                corrections.reserve(static_cast<std::size_t>(nr));

                for (int root = 0; root < nr; ++root)
                {
                    Eigen::VectorXd residual =
                        sigma_basis * projected_vectors.col(root) -
                        result.eigenvalues(root) * result.eigenvectors.col(root);
                    result.residual_norms(root) = residual.norm();
                    max_residual = std::max(max_residual, result.residual_norms(root));
                    if (result.residual_norms(root) <= tolerance)
                        continue;

                    for (int idx = 0; idx < dimension; ++idx)
                    {
                        double denom = result.eigenvalues(root) - diagonal(idx);
                        if (std::abs(denom) < 1e-10)
                            denom = (denom >= 0.0) ? 1e-10 : -1e-10;
                        residual(idx) /= denom;
                    }

                    for (int col = 0; col < m; ++col)
                        residual -= basis.col(col).dot(residual) * basis.col(col);
                    for (const Eigen::VectorXd &accepted : corrections)
                        residual -= accepted.dot(residual) * accepted;

                    const double norm = residual.norm();
                    if (norm > 1e-12)
                        corrections.push_back(residual / norm);
                }

                if (max_residual <= tolerance)
                {
                    result.converged = true;
                    return result;
                }

                if (corrections.empty())
                    return result;

                int first_new = m; // columns before this keep their cached sigma
                if (m + static_cast<int>(corrections.size()) > subspace_limit)
                {
                    sigma_basis.resize(dimension, 0); // restart: basis changes, recompute
                    first_new = 0;
                    basis = result.eigenvectors.leftCols(nr);
                    for (int col = 0; col < static_cast<int>(basis.cols()); ++col)
                    {
                        for (int prev = 0; prev < col; ++prev)
                            basis.col(col) -= basis.col(prev).dot(basis.col(col)) * basis.col(prev);
                        const double norm = basis.col(col).norm();
                        if (norm > 1e-12)
                            basis.col(col) /= norm;
                    }
                    const int restart_cols = static_cast<int>(basis.cols());
                    basis.conservativeResize(Eigen::NoChange, restart_cols + static_cast<int>(corrections.size()));
                    for (int idx = 0; idx < static_cast<int>(corrections.size()); ++idx)
                        basis.col(restart_cols + idx) = corrections[static_cast<std::size_t>(idx)];
                }
                else
                {
                    const int old_cols = m;
                    basis.conservativeResize(Eigen::NoChange, old_cols + static_cast<int>(corrections.size()));
                    for (int idx = 0; idx < static_cast<int>(corrections.size()); ++idx)
                        basis.col(old_cols + idx) = corrections[static_cast<std::size_t>(idx)];
                }

                // Re-orthogonalize only the new columns; the cached ones are
                // already orthonormal and must not change.
                for (int col = first_new; col < static_cast<int>(basis.cols()); ++col)
                {
                    for (int prev = 0; prev < col; ++prev)
                        basis.col(col) -= basis.col(prev).dot(basis.col(col)) * basis.col(prev);
                    const double norm = basis.col(col).norm();
                    if (norm < 1e-12)
                    {
                        if (col + 1 < static_cast<int>(basis.cols()))
                            basis.col(col) = basis.col(basis.cols() - 1);
                        basis.conservativeResize(Eigen::NoChange, basis.cols() - 1);
                        --col;
                    }
                    else
                    {
                        basis.col(col) /= norm;
                    }
                }
            }

            return result;
        }

        std::expected<int, std::string> resolve_functional_id(
            HartreeFock::XCExchangeFunctional functional,
            int explicit_id)
        {
            // The input layer can name a functional symbolically (PBE, B3LYP,
            // ...) or pass a raw libxc id.  Normalize both cases here so the
            // rest of the driver only deals with resolved libxc identifiers.
            if (explicit_id > 0)
                return explicit_id;

            const char *functional_name = nullptr;
            switch (functional)
            {
            case HartreeFock::XCExchangeFunctional::Custom:
                return std::unexpected("No explicit libxc exchange functional id was provided for Custom exchange");
            case HartreeFock::XCExchangeFunctional::Slater:
                functional_name = "lda_x";
                break;
            case HartreeFock::XCExchangeFunctional::B88:
                functional_name = "gga_x_b88";
                break;
            case HartreeFock::XCExchangeFunctional::PW91:
                functional_name = "gga_x_pw91";
                break;
            case HartreeFock::XCExchangeFunctional::PBE:
                functional_name = "gga_x_pbe";
                break;
            case HartreeFock::XCExchangeFunctional::B3LYP:
                functional_name = "hyb_gga_xc_b3lyp";
                break;
            case HartreeFock::XCExchangeFunctional::PBE0:
                functional_name = "hyb_gga_xc_pbeh";
                break;
            }

            return DFT::XC::functional_id(functional_name);
        }

        std::expected<int, std::string> resolve_functional_id(
            HartreeFock::XCCorrelationFunctional functional,
            int explicit_id)
        {
            if (explicit_id > 0)
                return explicit_id;

            const char *functional_name = nullptr;
            switch (functional)
            {
            case HartreeFock::XCCorrelationFunctional::Custom:
                return std::unexpected("No explicit libxc correlation functional id was provided for Custom correlation");
            case HartreeFock::XCCorrelationFunctional::VWN5:
                // libxc names VWN5 plain "lda_c_vwn" (id 7); "lda_c_vwn_5"
                // does not exist in libxc's functional table at all (verified
                // against src/external/libxc/install/include/xc_funcs.h --
                // VWN1-4 are lda_c_vwn_{1,2,3,4}, VWN5 has no numeric suffix).
                // Found while building the F3.1 verification probe
                // (docs/DFT_ANALYTIC_FXC_HESSIAN.md): `correlation vwn5`
                // has never resolved to a real functional, and nothing in the
                // regression suite exercises VWN5 to have caught it.
                functional_name = "lda_c_vwn";
                break;
            case HartreeFock::XCCorrelationFunctional::LYP:
                functional_name = "gga_c_lyp";
                break;
            case HartreeFock::XCCorrelationFunctional::P86:
                functional_name = "gga_c_p86";
                break;
            case HartreeFock::XCCorrelationFunctional::PW91:
                functional_name = "gga_c_pw91";
                break;
            case HartreeFock::XCCorrelationFunctional::PBE:
                functional_name = "gga_c_pbe";
                break;
            }

            return DFT::XC::functional_id(functional_name);
        }

        std::expected<void, std::string> setup_symmetry(
            HartreeFock::Calculator &calculator,
            const Options &options,
            bool preserve_checkpoint_ao_frame)
        {
            // Full restarts are special: the checkpoint density and orbitals
            // live in the original AO frame used when they were written.  If
            // we re-standardized the molecule before loading them, every AO-
            // indexed quantity would silently refer to the wrong frame.
            if (preserve_checkpoint_ao_frame)
            {
                calculator._molecule._point_group = "C1";
                calculator._molecule._symmetry = false;
                calculator._molecule._symmetry_alignment_transform.setIdentity();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Symmetry :",
                    "Skipped for guess full restart to preserve checkpoint AO frame");
                return {};
            }

            // Ghost atoms and external fields break the point group
            // (Molecule::symmetry_blocker). Same rule as hf_driver.cpp.
            if (calculator._molecule.has_electric_field())
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "Electric Field :",
                    std::format("({:.6f}, {:.6f}, {:.6f}) a.u., input frame, origin (0, 0, 0)",
                                calculator._molecule._electric_field[0],
                                calculator._molecule._electric_field[1],
                                calculator._molecule._electric_field[2]));
            if (const char *why = calculator._molecule.symmetry_blocker(); why && calculator._geometry._use_symm)
            {
                calculator._geometry._use_symm = false;
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, "DFT Symmetry :",
                    std::string("Disabled because ") + why);
            }

            if (!options.use_symmetry || !calculator._geometry._use_symm)
            {
                calculator._molecule.set_standard_from_bohr(calculator._molecule._coordinates);
                calculator._molecule._symmetry = false;
                calculator._molecule._point_group = "C1";
                calculator._molecule._symmetry_alignment_transform.setIdentity();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Symmetry :",
                    "Skipped; using input orientation");
                return {};
            }

            if (auto res = HartreeFock::Symmetry::detectSymmetry(
                    calculator._molecule,
                    calculator._geometry._units);
                !res)
                return std::unexpected("DFT symmetry detection failed: " + res.error());

            // Keep every downstream DFT subsystem in the same frame. Basis
            // construction and nuclear-derivative code use molecule._standard,
            // while grid generation prefers molecule._coordinates.
            calculator.sync_coordinate_frames_from_standard();

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Symmetry :",
                std::format("Detected point group {}", calculator._molecule._point_group));
            return {};
        }

        bool wants_checkpoint_restart(const HartreeFock::Calculator &calculator) noexcept
        {
            return calculator._scf._guess == HartreeFock::SCFGuess::ReadDensity ||
                   calculator._scf._guess == HartreeFock::SCFGuess::ReadFull;
        }

        struct RestartState
        {
            bool density_loaded = false;
            bool one_e_ready = false;
        };

        std::expected<bool, std::string> restore_geometry_for_full_restart(
            HartreeFock::Calculator &calculator)
        {
            if (calculator._scf._guess != HartreeFock::SCFGuess::ReadFull)
                return false;

            // ReadFull tries to restore the complete SCF state, including the
            // geometry that defined the checkpoint AO basis.  If geometry load
            // fails we degrade gracefully to ReadDensity, which can still reuse
            // a density matrix when the current geometry/basis are compatible.
            auto geometry = HartreeFock::Checkpoint::load_geometry(calculator._checkpoint_path);
            if (!geometry)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "DFT Checkpoint :",
                    std::format("Could not read geometry: {} - falling back to guess density",
                                geometry.error()));
                calculator._scf._guess = HartreeFock::SCFGuess::ReadDensity;
                return false;
            }

            if (geometry->natoms != calculator._molecule.natoms)
            {
                return std::unexpected(std::format(
                    "Checkpoint atom count mismatch: checkpoint has {}, input has {}",
                    geometry->natoms,
                    calculator._molecule.natoms));
            }

            calculator._molecule.set_standard_from_bohr(geometry->coords_bohr);
            calculator._molecule._coordinates = geometry->coords_bohr;
            calculator._molecule.coordinates = geometry->coords_bohr / ANGSTROM_TO_BOHR;
            calculator._molecule.charge = geometry->charge;
            calculator._molecule.multiplicity = geometry->multiplicity;
            calculator._molecule.atomic_numbers = geometry->atomic_numbers;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Checkpoint :",
                std::format(
                    "Restoring {} geometry from {}{}",
                    geometry->has_opt_coords ? "optimized" : "input",
                    calculator._checkpoint_path,
                    geometry->has_opt_coords ? " (converged geomopt)" : ""));
            return true;
        }

        std::expected<void, std::string> read_basis_and_initialize(HartreeFock::Calculator &calculator)
        {
            const std::string gbs_path =
                calculator._basis._basis_path + "/" + calculator._basis._basis_name;
            auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
                gbs_path,
                calculator._molecule,
                calculator._basis._basis);
            if (!basis_res)
                return std::unexpected("DFT basis setup failed: " + basis_res.error());
            calculator._shells = std::move(*basis_res);
            calculator.sync_ecp_core_electrons();
            calculator.initialize();
            return {};
        }

        void maybe_build_sao_basis(HartreeFock::Calculator &calculator, const Options &options)
        {
            // SAO blocking only helps when symmetry is both enabled and
            // non-trivial.  In C1 or linear infinite groups there is no useful
            // irrep partition to exploit, so keep the ordinary AO machinery.
            if (!calculator._dft._use_sao_blocking ||
                !options.use_sao_blocking ||
                !calculator._molecule._symmetry ||
                calculator._molecule._point_group == "C1" ||
                calculator._molecule._point_group.find("inf") != std::string::npos)
                return;

            // Suppressed under PCM: the cavity is tessellated with a Fibonacci
            // (golden-angle) sphere (src/solvation/pcm.cpp) and carries no
            // point-group symmetry, so V_pcm is not symmetry-adapted. Block
            // diagonalization reads only the diagonal irrep blocks of the KS
            // matrix and silently discards the off-block reaction-field elements,
            // converging to a symmetry-projected solution. Unlike HF (whose DIIS
            // gate catches it) the KS convergence test would report success on
            // the wrong energy: water/STO-3G/PBE/C-PCM gave -75.2062610742
            // (projected) vs the true -75.2062005342.
            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, "DFT SAO :",
                    "Disabled: the PCM cavity tessellation is not symmetry-adapted, "
                    "so symmetry-blocked diagonalization would project away part of "
                    "the reaction field. Running without SAO blocking.");
                return;
            }

            auto sao = HartreeFock::Symmetry::build_sao_basis(calculator);
            if (!sao)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "DFT SAO :",
                    std::format("Skipped: {}", sao.error()));
                return;
            }

            if (!sao->valid)
                return;

            calculator._sao_transform = std::move(sao->transform);
            calculator._sao_irrep_index = std::move(sao->sao_irrep_index);
            calculator._sao_irrep_names = std::move(sao->irrep_names);
            calculator._sao_block_sizes = std::move(sao->block_sizes);
            calculator._sao_block_offsets = std::move(sao->block_offsets);
            calculator._use_sao_blocking = true;
        }

        void reset_sao_state(HartreeFock::Calculator &calculator)
        {
            calculator._sao_transform.resize(0, 0);
            calculator._sao_irrep_index.clear();
            calculator._sao_irrep_names.clear();
            calculator._sao_block_sizes.clear();
            calculator._sao_block_offsets.clear();
            calculator._use_sao_blocking = false;
        }

        std::expected<void, std::string> initialize_ks_guess(HartreeFock::Calculator &calculator)
        {
            const auto X = HartreeFock::SCF::build_orthogonalizer(calculator._overlap);
            if (!X)
                return std::unexpected("DFT orthogonalizer build failed: " + X.error());

            int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;

            const auto make_spin_density = [&calculator, &X](std::size_t n_occ, bool doubled_occupancy) -> Eigen::MatrixXd
            {
                // The fallback KS guess is the diagonalized core Hamiltonian in
                // the orthonormal AO basis, identical in spirit to the HCore
                // SCF guess used on the Hartree-Fock side.
                const Eigen::MatrixXd Hprime = X->transpose() * calculator._hcore * (*X);
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(Hprime);
                const Eigen::MatrixXd C = (*X) * solver.eigenvectors();
                const Eigen::MatrixXd C_occ = C.leftCols(n_occ);
                const double occupancy = doubled_occupancy ? 2.0 : 1.0;
                return (occupancy * C_occ * C_occ.transpose()).eval();
            };

            const bool want_sad = calculator._scf._guess == HartreeFock::SCFGuess::SAD;

            const bool is_uhf = calculator._scf._scf == HartreeFock::SCFType::UHF;

            const std::size_t n_occ = static_cast<std::size_t>(std::max(0, n_electrons / 2));
            if (want_sad && !is_uhf)
            {
                auto sad = HartreeFock::SCF::compute_sad_guess_rhf(calculator);
                if (!sad)
                    return std::unexpected("RKS SAD guess failed: " + sad.error());
                calculator._info._scf.alpha.density = std::move(*sad);
            }
            else
                calculator._info._scf.alpha.density = make_spin_density(n_occ, true);

            if (is_uhf)
            {
                const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
                const std::size_t n_alpha = static_cast<std::size_t>((n_electrons + n_unpaired) / 2);
                const std::size_t n_beta = static_cast<std::size_t>((n_electrons - n_unpaired) / 2);

                if (want_sad)
                {
                    // Same call the UHF/ROHF SCF paths use (scf.cpp); SAD builds its
                    // atomic densities in the Cartesian basis and maps the assembled
                    // guess into the working basis itself, against calculator._overlap.
                    auto sad = HartreeFock::SCF::compute_sad_guess_open_shell(
                        calculator, static_cast<int>(n_alpha), static_cast<int>(n_beta));
                    if (!sad)
                        return std::unexpected("UKS SAD guess failed: " + sad.error());
                    calculator._info._scf.alpha.density = std::move(sad->first);
                    calculator._info._scf.beta.density = std::move(sad->second);
                }
                else
                {
                    calculator._info._scf.alpha.density = make_spin_density(n_alpha, false);
                    calculator._info._scf.beta.density = make_spin_density(n_beta, false);
                }
            }

            return {};
        }

        std::expected<bool, std::string> project_ks_restart_density(
            HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs)
        {
            auto mos = HartreeFock::Checkpoint::load_mos(calculator._checkpoint_path);
            if (!mos)
                return std::unexpected(mos.error());

            if (mos->nbasis == calculator.working_nbasis())
                return false;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Checkpoint :",
                std::format("Basis change detected ({} -> {}); projecting density",
                            mos->basis_name,
                            calculator._basis._basis_name));

            if (auto one_e = HartreeFock::SCF::compute_working_one_electron(calculator, shell_pairs); !one_e)
                return std::unexpected("Current-basis 1e integral build failed before density projection: " + one_e.error());
            if (auto projected = HartreeFock::SCF::project_checkpoint_density(calculator, *mos); !projected)
                return std::unexpected(projected.error());

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Checkpoint :",
                "Density projection successful");
            return true;
        }

        std::expected<RestartState, std::string> load_ks_restart_state(
            HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs)
        {
            if (!wants_checkpoint_restart(calculator))
                return RestartState{};

            const bool load_1e_matrices = (calculator._scf._guess == HartreeFock::SCFGuess::ReadFull);
            const auto load = HartreeFock::Checkpoint::load(
                calculator,
                calculator._checkpoint_path,
                load_1e_matrices);
            if (load)
            {
                calculator.initialize();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Checkpoint :",
                    std::format(
                        "Loaded from {} ({})",
                        calculator._checkpoint_path,
                        load_1e_matrices ? "geometry + density" : "density only"));
                return RestartState{
                    .density_loaded = true,
                    .one_e_ready = load_1e_matrices};
            }

            auto projected = project_ks_restart_density(calculator, shell_pairs);
            if (projected && *projected)
            {
                return RestartState{
                    .density_loaded = true,
                    .one_e_ready = true};
            }

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning,
                "DFT Checkpoint :",
                std::format("Restart load failed: {} - using HCore guess",
                            load.error()));
            if (!projected)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "DFT Checkpoint :",
                    std::format("Density projection failed: {} - using HCore guess",
                                projected.error()));
            }

            calculator._scf._guess = HartreeFock::SCFGuess::HCore;
            return RestartState{};
        }
        double density_trace_product(
            const Eigen::Ref<const Eigen::MatrixXd> &density,
            const Eigen::Ref<const Eigen::MatrixXd> &matrix)
        {
            return (density.array() * matrix.array()).sum();
        }


        struct DiagonalizationResult
        {
            Eigen::MatrixXd coefficients;
            Eigen::VectorXd energies;
            std::vector<std::string> mo_symmetry;
        };

        std::expected<DiagonalizationResult, std::string> diagonalize_in_ao_basis(
            const HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &orthogonalizer,
            const Eigen::Ref<const Eigen::MatrixXd> &fock,
            const std::string &label)
        {
            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator.working_nbasis());
            const bool sao_active = calculator._use_sao_blocking &&
                                    calculator._sao_transform.rows() == nbasis &&
                                    calculator._sao_transform.cols() == nbasis &&
                                    !calculator._sao_block_sizes.empty();

            if (!sao_active)
            {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
                    orthogonalizer.transpose() * fock * orthogonalizer);
                if (solver.info() != Eigen::Success)
                    return std::unexpected(label + " Fock diagonalization failed");

                return DiagonalizationResult{
                    .coefficients = orthogonalizer * solver.eigenvectors(),
                    .energies = solver.eigenvalues(),
                    .mo_symmetry = {}};
            }

            const Eigen::MatrixXd fock_sao =
                calculator._sao_transform.transpose() * fock * calculator._sao_transform;
            const int n_blocks = static_cast<int>(calculator._sao_block_sizes.size());

            Eigen::VectorXd energies_sao(nbasis);
            Eigen::MatrixXd coefficients_sao = Eigen::MatrixXd::Zero(nbasis, nbasis);
            std::vector<int> mo_irrep_index(static_cast<std::size_t>(nbasis), 0);

            for (int block = 0; block < n_blocks; ++block)
            {
                const int offset = calculator._sao_block_offsets[block];
                const int size = calculator._sao_block_sizes[block];
                if (size == 0)
                    continue;

                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
                    fock_sao.block(offset, offset, size, size));
                if (solver.info() != Eigen::Success)
                    return std::unexpected(std::format(
                        "{} SAO block diagonalization failed (block {})",
                        label,
                        block));

                energies_sao.segment(offset, size) = solver.eigenvalues();
                coefficients_sao.block(offset, offset, size, size) = solver.eigenvectors();
                for (int column = 0; column < size; ++column)
                    mo_irrep_index[static_cast<std::size_t>(offset + column)] =
                        calculator._sao_irrep_index[static_cast<std::size_t>(offset + column)];
            }

            std::vector<int> order(static_cast<std::size_t>(nbasis));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int left, int right)
                             { return energies_sao[left] < energies_sao[right]; });

            Eigen::VectorXd energies_sorted(nbasis);
            Eigen::MatrixXd coefficients_sao_sorted(nbasis, nbasis);
            std::vector<std::string> mo_symmetry(static_cast<std::size_t>(nbasis));

            for (Eigen::Index column = 0; column < nbasis; ++column)
            {
                const int source = order[static_cast<std::size_t>(column)];
                energies_sorted[column] = energies_sao[source];
                coefficients_sao_sorted.col(column) = coefficients_sao.col(source);
                mo_symmetry[static_cast<std::size_t>(column)] =
                    calculator._sao_irrep_names[static_cast<std::size_t>(mo_irrep_index[static_cast<std::size_t>(source)])];
            }

            return DiagonalizationResult{
                .coefficients = calculator._sao_transform * coefficients_sao_sorted,
                .energies = energies_sorted,
                .mo_symmetry = std::move(mo_symmetry)};
        }

        Eigen::MatrixXd density_from_orbitals(
            const Eigen::Ref<const Eigen::MatrixXd> &coefficients,
            std::size_t n_occ,
            double occupancy)
        {
            const Eigen::MatrixXd occupied = coefficients.leftCols(static_cast<Eigen::Index>(n_occ));
            return occupancy * occupied * occupied.transpose();
        }

        // ResponseExcitationSpace, ResponseEigenpair, transition_density_matrix,
        // build_unrestricted_xc_kernel_blocks,
        // and build_closed_shell_xc_kernel_blocks moved to driver.h/below the
        // anonymous namespace (F3.1, docs/DFT_ANALYTIC_FXC_HESSIAN.md) so
        // F3's verification can call the kernel builders from a standalone
        // test binary. driver.h is included at the top of this file, so their
        // declarations are visible here unchanged.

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

        std::expected<Result, std::string> run_ks_scf_scaffold(
            HartreeFock::Calculator &calculator,
            PreparedSystem &prepared,
            const DFT::XC::Functional &x_functional,
            const DFT::XC::Functional &c_functional)
        {
            // This routine is the shared KS-SCF engine used for the initial
            // single-point, displaced geometries in numerical derivatives, and
            // repeated geometry-optimization/frequency evaluations.
            if (prepared.ao_blocks.npoints() != prepared.molecular_grid.points.rows())
                return std::unexpected("DFT KS-SCF scaffold reached with inconsistent AO/grid dimensions");

            if (prepared.ao_blocks.nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
                return std::unexpected("DFT KS-SCF scaffold reached with inconsistent AO/basis dimensions");

            const std::size_t nbasis = calculator.working_nbasis();
            const bool unrestricted = calculator._scf._scf == HartreeFock::SCFType::UHF;
            const int n_electrons = static_cast<int>(calculator._molecule.total_nuclear_charge() - calculator._molecule.charge);

            if (!unrestricted && (n_electrons % 2 != 0))
                return std::unexpected("RKS requires an even number of electrons; use UKS for open-shell systems");

            const auto orthogonalizer = HartreeFock::SCF::build_orthogonalizer(calculator._overlap);
            if (!orthogonalizer)
                return std::unexpected("DFT orthogonalizer build failed inside KS loop: " + orthogonalizer.error());
            const Eigen::MatrixXd X = *orthogonalizer;

            calculator._info._is_converged = false;

            // Geometry-only, like nuclear repulsion: one value per scaffold call.
            auto dispersion = DFT::Dispersion::compute(calculator);
            if (!dispersion)
                return std::unexpected(dispersion.error());
            const double dispersion_energy = dispersion->energy;

            const unsigned int max_iter = calculator._scf.get_max_cycles(nbasis);
            HartreeFock::Logger::scf_header();

            Result result;
            result.dispersion_energy = dispersion_energy;
            calculator._dispersion_energy = dispersion_energy; // results JSON

            if (!unrestricted)
            {
                const std::size_t n_occ = static_cast<std::size_t>(n_electrons / 2);
                Eigen::MatrixXd density = calculator._info._scf.alpha.density;
                if (density.rows() != static_cast<Eigen::Index>(nbasis) ||
                    density.cols() != static_cast<Eigen::Index>(nbasis))
                    density = HartreeFock::SCF::initial_density(calculator._hcore, X, n_occ);

                HartreeFock::DIISState diis;
                const double restart_factor = calculator._scf._diis_restart_factor;
                double diis_err_prev = std::numeric_limits<double>::max();
                diis.max_vecs = calculator._scf._DIIS_dim;
                const bool use_diis = calculator._scf._use_DIIS;
                double previous_total_energy = 0.0;

                // SOSCF (D2.2.3, docs/SOSCF_DFT.md): reference
                // orbitals persisted across iterations, mirroring RHF's
                // C_soscf_prev/eps_soscf_prev (src/scf/scf.cpp) exactly --
                // the orbital gradient/Hessian at a SOSCF iteration are
                // evaluated in the PREVIOUS iteration's MO basis against
                // THIS iteration's Fock, which is what is actually
                // stationary at convergence.
                Eigen::MatrixXd C_soscf_prev;
                Eigen::VectorXd eps_soscf_prev;
                unsigned int soscf_window_start = 0;
                // SOSCF_DFT.md invariant 3 (RKS hybrids): RKS hybrids -- global (B3LYP,
                // PBE0) and range-separated (HSE06, CAM-B3LYP) -- are now
                // supported. The exact-exchange (K) response is one more
                // linear-in-density term in h_op (c_fr*Coulomb + c_sr*ShortRange,
                // scaled -0.5 like the KS build); verified to ratio 1.000000 by
                // the scale probe (LDA + combined-XC hard assertion). The only
                // remaining RKS scope cuts are PCM and SAO, handled below.
                // D2.2.4: a user requesting SOSCF (either trigger keyword)
                // must be told when the request cannot be honored, rather
                // than silently running plain DIIS the whole time -- the
                // exact failure mode this step exists to close. Emitted
                // once, before the loop, so it is not spammy per-iteration.
                if ((calculator._scf._scf_soscf_diis_tol > 0.0 ||
                     calculator._scf._scf_soscf_start > 0))
                {
                    std::string reason;
                    if (prepared.pcm)
                        reason = "PCM solvation (not yet wired through DFT SOSCF)";
                    else if (calculator._use_sao_blocking)
                        reason = "SAO/symmetry blocking (not yet wired through DFT SOSCF)";
                    if (!reason.empty())
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Warning,
                            "DFT SOSCF :",
                            std::format(
                                "scf_soscf_start/scf_soscf_diis_tol requested but disabled for this "
                                "run: {} -- running with plain DIIS only",
                                reason));
                }

                for (unsigned int iter = 1; iter <= max_iter; ++iter)
                {
                    const auto iter_start = std::chrono::steady_clock::now();
                    calculator._info._scf.alpha.density = density;

                    // DFT replaces the HF Coulomb/exchange build with a grid
                    // loop that evaluates the current density, queries libxc
                    // for the semilocal derivatives, and assembles the AO-space
                    // KS potential for the present density matrix.
                    // MPI: this rank's grid-point slice, shared by the density/XC
                    // eval and the XC matrix assembly. Serial => whole grid.
                    const auto [xc_lo, xc_hi] =
                        mpi_grid_slice(prepared.molecular_grid.points.rows());

                    auto xc_grid = evaluate_current_density_and_xc(
                        calculator,
                        prepared,
                        x_functional,
                        c_functional,
                        xc_lo, xc_hi);
                    if (!xc_grid)
                        return std::unexpected("DFT density/XC evaluation failed: " + xc_grid.error());

                    // xc_grid's energy/electron scalars are this rank's slice
                    // only; sum them across ranks before they feed the SCF energy
                    // and the electron-count check below.
                    reduce_partial_xc_scalars(*xc_grid);

                    auto ks_potential =
                        assemble_current_ks_potential(calculator, prepared, *xc_grid, xc_lo, xc_hi);
                    if (!ks_potential)
                        return std::unexpected("DFT KS potential assembly failed: " + ks_potential.error());

                    Eigen::MatrixXd pcm_potential = Eigen::MatrixXd::Zero(nbasis, nbasis);
                    double pcm_energy = 0.0;
                    if (prepared.pcm && prepared.pcm->enabled())
                    {
                        auto pcm_result = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                            calculator,
                            prepared.shell_pairs,
                            *prepared.pcm,
                            density);
                        if (!pcm_result)
                            return std::unexpected("DFT PCM reaction-field build failed: " + pcm_result.error());
                        pcm_potential = std::move(pcm_result->reaction_potential);
                        pcm_energy = pcm_result->solvation_energy;
                    }

                    const Eigen::MatrixXd fock = calculator._hcore + ks_potential->alpha + pcm_potential;
                    const double electronic_energy_gas =
                        (density.array() * calculator._hcore.array()).sum() +
                        0.5 * (density.array() * ks_potential->coulomb.array()).sum() +
                        xc_grid->total_energy +
                        ks_potential->exact_exchange_energy;
                    const double electronic_energy = electronic_energy_gas + pcm_energy;
                    const double total_energy = electronic_energy + calculator._nuclear_repulsion + dispersion_energy;

                    double diis_error = 0.0;
                    if (use_diis)
                    {
                        // Reuse the standard commutator error in the orthogonal
                        // AO basis so KS and HF share the same convergence
                        // acceleration machinery.
                        const Eigen::MatrixXd error =
                            X.transpose() *
                            (fock * density * calculator._overlap - calculator._overlap * density * fock) *
                            X;
                        // DIIS restart, matching run_rhf/run_uhf (src/scf/scf.cpp).
                        // A subspace that has accumulated bad vectors extrapolates
                        // away from the solution; clearing it is the only escape.
                        // planck-dft had no restart at all, so the KS SCF could
                        // not recover from a poisoned subspace the way HF does.
                        const double cur_err = std::sqrt(
                            error.squaredNorm() / static_cast<double>(error.size()));
                        if (restart_factor > 0.0 && iter > 2 &&
                            cur_err > diis_err_prev * restart_factor)
                        {
                            diis.clear();
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Info, "DIIS :",
                                std::format("Subspace restarted at iter {} (error grew {:.1f}x)",
                                            iter, cur_err / diis_err_prev));
                        }
                        diis.push(fock, error);
                        diis_error = diis.error_norm();
                        diis_err_prev = cur_err;
                    }

                    // SOSCF (D2.2.3): same criterion-or-fixed-iteration gate
                    // RHF/UHF already use (src/scf/scf.cpp), sharing the
                    // scf_soscf_* keywords. SAO-active and PCM are excluded
                    // exactly like RHF/UHF's own guard (neither is wired
                    // through this Hessian yet); hybrids are excluded per
                    // D2.2's own scope cut, enforced separately at D2.2.4.
                    const bool sao_active_rks = calculator._use_sao_blocking &&
                                                calculator._sao_transform.rows() ==
                                                    static_cast<Eigen::Index>(nbasis) &&
                                                calculator._sao_transform.cols() ==
                                                    static_cast<Eigen::Index>(nbasis) &&
                                                !calculator._sao_block_sizes.empty();
                    const bool soscf_enabled =
                        (calculator._scf._scf_soscf_diis_tol > 0.0 ||
                         calculator._scf._scf_soscf_start > 0) &&
                        !sao_active_rks && !prepared.pcm;
                    if (soscf_enabled && soscf_window_start == 0)
                    {
                        const bool criterion_fires =
                            calculator._scf._scf_soscf_diis_tol > 0.0
                                ? (use_diis && diis_error > 0.0 &&
                                   diis_error < calculator._scf._scf_soscf_diis_tol &&
                                   iter >= calculator._scf._scf_soscf_min_iter)
                                : (iter >= calculator._scf._scf_soscf_start);
                        if (criterion_fires)
                            soscf_window_start = iter;
                    }
                    const bool soscf_active =
                        soscf_enabled && soscf_window_start > 0 &&
                        iter < soscf_window_start + calculator._scf._scf_soscf_cycles &&
                        C_soscf_prev.size() > 0;
                    if (soscf_window_start > 0 &&
                        iter == soscf_window_start + calculator._scf._scf_soscf_cycles)
                    {
                        // Subspace dropped: reset the growth tracker too, or the next
                        // (legitimately large) error reads as a restart trigger.
                        diis.clear();
                        diis_err_prev = std::numeric_limits<double>::max();
                    }
                    const bool do_diis = use_diis && diis.ready() && !soscf_active;
                    const Eigen::MatrixXd fock_for_diagonalization =
                        do_diis ? diis.extrapolate() : fock;

                    Eigen::MatrixXd C_new;
                    Eigen::VectorXd eps_new;
                    if (soscf_active)
                    {
                        // ── SOSCF (D2.2.3) ──────────────────────────────────
                        // Closed-shell RKS. The exact Newton step is
                        // -H_true^-1 g_true with, in the kappa parametrization
                        // (occupancy-2 density, dP/dkappa = [R,P0] = 2*dP):
                        //   g_true      = 4 * F_mo(a,i)
                        //   H_true * x  = 4 * diag(eps_a-eps_i) .* x
                        //               + 8 * (J + V_xc + K)[dP]
                        // Dividing both by 4: g = F_mo (unscaled, as before) and
                        //   h_op(x) = diag .* x + 2 * (J + V_xc + K)[dP].
                        // The old code used a bare (J+V_xc), i.e. the kernel was
                        // half-weighted relative to the diagonal -- the Newton
                        // DIRECTION was slightly wrong (magnitude was fine because
                        // the diagonal dominates). See
                        // docs/SOSCF_DFT.md (invariant 2); LDA-verified
                        // to ratio 1.000000 by the S1 probe.
                        // (UKS is unaffected -- occupancy-1 makes diag and kernel
                        // scale identically there; do NOT add a 2x to UKS.)
                        const int n_occ_i = static_cast<int>(n_occ);
                        const int n_virt_i = static_cast<int>(nbasis) - n_occ_i;
                        const Eigen::MatrixXd C_occ_prev = C_soscf_prev.leftCols(n_occ_i);
                        const Eigen::MatrixXd C_virt_prev = C_soscf_prev.rightCols(n_virt_i);

                        const Eigen::MatrixXd F_mo = C_soscf_prev.transpose() * fock * C_soscf_prev;
                        Eigen::VectorXd g(n_virt_i * n_occ_i);
                        for (int a = 0; a < n_virt_i; ++a)
                            for (int i = 0; i < n_occ_i; ++i)
                                g(a * n_occ_i + i) = F_mo(n_occ_i + a, i);

                        // The KS orbital Hessian h_op is lifted into its own TU
                        // (src/dft/ks_orbital_hessian.{h,cpp}) so the analytic
                        // double-hybrid gradient's Z-vector solve uses the exact
                        // same operator. This branch is a pure caller: same
                        // diag + s*(J + xc + K) with s = 2 for RKS
                        // (docs/SOSCF_DFT.md invariant 2/3).
                        DFT::Driver::KsOrbitalHessianInputs h_in;
                        h_in.basis = &calculator._shells;
                        h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
                        h_in.shell_pairs = &prepared.shell_pairs;
                        h_in.molecular_grid = &prepared.molecular_grid;
                        h_in.ao_grid = &prepared.dense_ao();
                        h_in.density = density;
                        h_in.C_occ = C_occ_prev;
                        h_in.C_virt = C_virt_prev;
                        h_in.eps = eps_soscf_prev;
                        h_in.x_functional = &x_functional;
                        h_in.c_functional = &c_functional;
                        h_in.engine = calculator._integral._engine;
                        h_in.tol_eri = calculator._integral._tol_eri;
                        h_in.sym_ops = calculator._use_integral_symmetry
                                           ? &calculator._integral_symmetry_ops
                                           : nullptr;
                        h_in.full_range_exchange_coefficient =
                            xc_grid->full_range_exchange_coefficient;
                        h_in.short_range_exchange_coefficient =
                            xc_grid->short_range_exchange_coefficient;
                        h_in.range_separation_omega = xc_grid->range_separation_omega;
                        h_in.kernel_scale = 2.0; // RKS
                        auto h_op_res = DFT::Driver::build_ks_orbital_hessian_op(h_in);
                        if (!h_op_res)
                            return std::unexpected("DFT RKS SOSCF: " + h_op_res.error());
                        const auto &h_op = *h_op_res;
                        const auto g_op = [&g]() -> Eigen::VectorXd
                        { return g; };

                        HartreeFock::Correlation::CASSCF::AugHessianOptions ah_opts;
                        ah_opts.ah_start_tol = std::max(1e-8, 0.1 * g.norm());
                        Eigen::VectorXd x0 = -g;
                        const double x0_norm = x0.norm();
                        if (std::isfinite(x0_norm) && x0_norm > 0.0)
                            x0 /= x0_norm;
                        const HartreeFock::Correlation::CASSCF::AugHessianResult ah =
                            HartreeFock::Correlation::CASSCF::solve_augmented_hessian(
                                h_op, g_op, nullptr, x0, ah_opts);

                        // Deadband: once the Newton step is at the density-tolerance
                        // scale, applying it just cycles the density at ~1e-10 (the
                        // AH solve returns a nonzero step for any g != 0, and a
                        // full-convergence SOSCF window has no DIIS to damp it).
                        // Pass the reference orbitals through unchanged so
                        // next_density == density and is_converged can fire. The
                        // DIIS-handoff mode never reaches this -- it hands back
                        // long before. See SOSCF_DFT.md invariant 2.
                        if (ah.x.allFinite() &&
                            ah.x.cwiseAbs().maxCoeff() < calculator._scf._tol_density)
                        {
                            C_new = C_soscf_prev;
                            eps_new = eps_soscf_prev;
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Info, "DFT SOSCF :",
                                std::format("step at iter {}: |g|={:.3e} step below tol_density "
                                            "-- holding orbitals (deadband)",
                                            iter, g.norm()));
                        }
                        else
                        {

                        // Trust-region cap, same constant RHF/UHF SOSCF use.
                        constexpr double kSoscfMaxRot = 0.20;
                        Eigen::MatrixXd kappa = Eigen::MatrixXd::Zero(nbasis, nbasis);
                        bool cap_fired = false;
                        if (ah.x.size() == n_virt_i * n_occ_i && ah.x.allFinite())
                        {
                            Eigen::VectorXd step = ah.x;
                            const double max_elem = step.cwiseAbs().maxCoeff();
                            if (max_elem > kSoscfMaxRot)
                            {
                                step *= kSoscfMaxRot / max_elem;
                                cap_fired = true;
                            }
                            for (int a = 0; a < n_virt_i; ++a)
                                for (int i = 0; i < n_occ_i; ++i)
                                {
                                    const double v = step(a * n_occ_i + i);
                                    kappa(n_occ_i + a, i) = v;
                                    kappa(i, n_occ_i + a) = -v;
                                }
                        }
                        C_new = HartreeFock::Correlation::CASSCF::apply_orbital_rotation(
                            C_soscf_prev, kappa, calculator._overlap);
                        if (!C_new.allFinite())
                            return std::unexpected(std::format(
                                "DFT SOSCF: orbital rotation produced non-finite coefficients at "
                                "iteration {}",
                                iter));

                        // Semicanonicalize occ-occ/virt-virt blocks separately
                        // -- pure gauge freedom, same as RHF/UHF SOSCF.
                        const Eigen::MatrixXd F_mo_new = C_new.transpose() * fock * C_new;
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> occ_solver(
                            F_mo_new.topLeftCorner(n_occ_i, n_occ_i));
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> virt_solver(
                            F_mo_new.bottomRightCorner(n_virt_i, n_virt_i));
                        if (occ_solver.info() != Eigen::Success || virt_solver.info() != Eigen::Success)
                            return std::unexpected(std::format(
                                "DFT SOSCF: semicanonicalization eigensolve failed at iteration {}",
                                iter));

                        Eigen::MatrixXd C_canon(nbasis, nbasis);
                        C_canon.leftCols(n_occ_i) = C_new.leftCols(n_occ_i) * occ_solver.eigenvectors();
                        C_canon.rightCols(n_virt_i) = C_new.rightCols(n_virt_i) * virt_solver.eigenvectors();
                        C_new = C_canon;

                        eps_new.resize(nbasis);
                        eps_new.head(n_occ_i) = occ_solver.eigenvalues();
                        eps_new.tail(n_virt_i) = virt_solver.eigenvalues();

                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DFT SOSCF :",
                            std::format(
                                "step at iter {}: |g|={:.3e} v0={:.4f} eig={:.4e} converged={} "
                                "ah_iters={} ah_residual={:.3e} cap_fired={}",
                                iter, g.norm(), ah.v0, ah.eigenvalue, ah.converged, ah.iterations,
                                ah.residual_norm, cap_fired));
                        } // end deadband else
                    }
                    else
                    {
                        auto diagonalization = diagonalize_in_ao_basis(
                            calculator,
                            X,
                            fock_for_diagonalization,
                            "KS");
                        if (!diagonalization)
                            return std::unexpected(diagonalization.error());
                        C_new = diagonalization->coefficients;
                        eps_new = diagonalization->energies;
                        calculator._info._scf.alpha.mo_symmetry = diagonalization->mo_symmetry;
                    }

                    const Eigen::MatrixXd next_density = density_from_orbitals(C_new, n_occ, 2.0);
                    auto metrics = HartreeFock::SCF::restricted_iteration_metrics(
                        density,
                        next_density,
                        previous_total_energy,
                        total_energy);
                    // Gate convergence on the DIIS residual as run_rhf does: a lone
                    // He from hcore otherwise stops at a stalled step (dP = 0,
                    // FPS-SPF ~1e-3), 6.2e-7 Eh above the minimum.
                    metrics.diis_error = diis_error;

                    const double iter_time = std::chrono::duration<double>(
                                                 std::chrono::steady_clock::now() - iter_start)
                                                 .count();
                    HartreeFock::Logger::scf_iteration(
                        iter,
                        total_energy,
                        metrics.delta_energy,
                        metrics.delta_density_rms,
                        metrics.delta_density_max,
                        diis_error,
                        0.0,
                        iter_time);

                    density = next_density;
                    previous_total_energy = total_energy;
                    // SOSCF: keep the reference basis current every
                    // iteration (not just while active), so the switch
                    // iteration always has a valid C_soscf_prev the moment
                    // it fires -- same discipline RHF/UHF SOSCF use.
                    C_soscf_prev = C_new;
                    eps_soscf_prev = eps_new;

                    HartreeFock::SCF::store_restricted_iteration(
                        calculator,
                        HartreeFock::SCF::RestrictedIterationData{
                            .density = density,
                            .fock = fock,
                            .mo_energies = eps_new,
                            .mo_coefficients = C_new,
                            .electronic_energy = electronic_energy,
                            .total_energy = total_energy},
                        metrics);

                    result.total_energy = total_energy;
                    result.xc_energy = xc_grid->total_energy + ks_potential->exact_exchange_energy;
                    result.integrated_electrons = xc_grid->integrated_electrons;
                    // PLANCK_DEBUG_GRID_ACC: absolute grid-accuracy probe.
                    // int rho dr must equal the electron count EXACTLY, so the
                    // deviation is a reference-free measure of the quadrature's
                    // own error -- no PySCF, no FD, no fitting.
                    if (std::getenv("PLANCK_DEBUG_GRID_ACC"))
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "Grid Accuracy :",
                            std::format("integrated_electrons = {:.10f}, deviation = {:.3e}",
                                        xc_grid->integrated_electrons,
                                        std::abs(xc_grid->integrated_electrons -
                                                 static_cast<double>(calculator._molecule.total_nuclear_charge() -
                                                                     calculator._molecule.charge))));
                    result.solvation_energy = pcm_energy;
                    calculator._solvation_energy = pcm_energy; // results JSON

                    if (HartreeFock::SCF::is_converged(calculator._scf, metrics, iter, kKsDiisStallFloor))
                    {
                        // Store orbitals of the true KS matrix, not the DIIS
                        // extrapolation (same reason as run_rhf: with ~0 error
                        // vectors the extrapolated eigenvalues are arbitrary,
                        // and the gradient's W is built from them).
                        if (do_diis)
                        {
                            auto final_diag = diagonalize_in_ao_basis(calculator, X, fock, "KS");
                            if (!final_diag)
                                return std::unexpected(final_diag.error());
                            auto &alpha = calculator._info._scf.alpha;
                            alpha.mo_coefficients = final_diag->coefficients;
                            alpha.mo_energies = final_diag->energies;
                            alpha.mo_symmetry = final_diag->mo_symmetry;
                            alpha.density = density_from_orbitals(alpha.mo_coefficients, n_occ, 2.0);
                        }
                        calculator._info._is_converged = true;
                        result.converged = true;
                        HartreeFock::Logger::scf_footer();
                        HartreeFock::Logger::blank();
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info,
                            "RKS Converged :",
                            std::format("E = {:.10f} Eh after {} iterations", total_energy, iter));
                        HartreeFock::Logger::blank();

                        return result;
                    }
                }

                HartreeFock::Logger::scf_footer();
                return std::unexpected(std::format("RKS did not converge in {} iterations", max_iter));
            }

            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            if (n_unpaired < 0 || n_unpaired > n_electrons)
                return std::unexpected("Invalid multiplicity for UKS");
            if ((n_electrons - n_unpaired) % 2 != 0)
                return std::unexpected("Multiplicity inconsistent with electron count parity for UKS");

            const std::size_t n_alpha = static_cast<std::size_t>((n_electrons + n_unpaired) / 2);
            const std::size_t n_beta = static_cast<std::size_t>((n_electrons - n_unpaired) / 2);

            const double requested_level_shift = calculator._scf._level_shift;
            if (!std::isfinite(requested_level_shift) || requested_level_shift < 0.0)
                return std::unexpected("UKS level_shift must be finite and nonnegative (Hartree)");
            double active_level_shift = requested_level_shift;
            bool unshifted_polish = false;
            // The shifted fixed point is NOT the answer -- the shift is a
            // convergence aid, and removing it moves the density a long way
            // (measured: dP jumps to 1.4 on water-triplet/PBE the iteration the
            // shift comes off). Converging the shifted phase to the user's full
            // tol_density is therefore wasted work on a result about to be
            // discarded: on that case it spent 56 of its 70 shifted iterations
            // polishing below dP 1e-5, then had only 10 of an 80-iteration
            // budget left for the real, unshifted solve -- so the run failed
            // while converging correctly. Release the shift once the shifted
            // phase is merely STABLE and spend the budget where it counts.
            const double shift_release_tol =
                std::max(calculator._scf._tol_density * 1E3, 1E-6);

            if (requested_level_shift > 0.0)
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                    std::format("Applying {:.6f} Eh to the iteration virtual spaces; physical energy is unchanged",
                                requested_level_shift));

            Eigen::MatrixXd alpha_density = calculator._info._scf.alpha.density;
            Eigen::MatrixXd beta_density = calculator._info._scf.beta.density;
            const Eigen::MatrixXd hcore_prime = X.transpose() * calculator._hcore * X;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> hcore_solver(hcore_prime);
            if (hcore_solver.info() != Eigen::Success)
                return std::unexpected("UKS initial HCore diagonalization failed");
            const Eigen::MatrixXd hcore_coefficients = X * hcore_solver.eigenvectors();
            if (alpha_density.rows() != static_cast<Eigen::Index>(nbasis) ||
                alpha_density.cols() != static_cast<Eigen::Index>(nbasis))
                alpha_density = density_from_orbitals(hcore_coefficients, n_alpha, 1.0);
            if (beta_density.rows() != static_cast<Eigen::Index>(nbasis) ||
                beta_density.cols() != static_cast<Eigen::Index>(nbasis))
                beta_density = density_from_orbitals(hcore_coefficients, n_beta, 1.0);

            // J and polarized XC couple both spins: extrapolate each physical
            // Fock pair with ONE coefficient vector, as in the UHF baseline.
            HartreeFock::UHFDIISState diis;
            const double restart_factor = calculator._scf._diis_restart_factor;
            double diis_err_prev = std::numeric_limits<double>::max();
            diis.max_vecs = calculator._scf._DIIS_dim;
            const bool use_diis = calculator._scf._use_DIIS;
            double previous_total_energy = 0.0;

            // Both energy and gradient DH calls must hand the same stationary
            // physical KS state to PT2. A small DIIS step alone is insufficient.
            const bool require_pt2_stationarity =
                std::abs(x_functional.perturbative_correlation_coefficient()) > 1e-14;

            // SOSCF (D3.2, docs/SOSCF_DFT.md): the UKS analogue of
            // the RKS branch above, generalized to the coupled alpha/beta
            // step exactly the way U2 generalized S2 for UHF. Per-spin
            // reference orbitals persisted every iteration; the (a,i)
            // gradient/Hessian are evaluated in the PREVIOUS iteration's MO
            // basis against THIS iteration's Fock. Packing convention:
            // OrbitalHessian's UHF [0,nova) alpha + [nova,nova+novb)
            // beta, virtual-major (a*n_occ + i) within each block -- NOT a
            // third convention.
            Eigen::MatrixXd Ca_soscf_prev, Cb_soscf_prev;
            Eigen::VectorXd epsa_soscf_prev, epsb_soscf_prev;
            unsigned int soscf_window_start = 0;
            unsigned int soscf_stall_streak = 0;
            double soscf_auto_prev_err = std::numeric_limits<double>::max();
            // SOSCF_DFT.md invariant 3 (UKS hybrids): UKS hybrids -- global and
            // range-separated -- are now supported. The polarized h_op gains
            // the spin-resolved K response (-1*(c_fr*K_C + c_sr*K_SR) per
            // spin, from _compute_2e_k_uhf_direct); UKS h_op stays uniform 1x
            // (no RKS-style 2x on the kernel). PCM, SAO and an explicitly
            // requested level shift exclude SOSCF; do not mix a shifted
            // iteration with the unshifted SOSCF Hessian.
            // D3.2.1: same one-time diagnostic D2.2.4 built for RKS -- a
            // user requesting SOSCF (either trigger keyword) is told when
            // the request cannot be honored rather than silently running
            // plain DIIS.
            if ((calculator._scf._scf_soscf_diis_tol > 0.0 ||
                 calculator._scf._scf_soscf_start > 0))
            {
                std::string reason;
                if (prepared.pcm)
                    reason = "PCM solvation (not yet wired through DFT SOSCF)";
                else if (calculator._use_sao_blocking)
                    reason = "SAO/symmetry blocking (not yet wired through DFT SOSCF)";
                else if (requested_level_shift > 0.0)
                    reason = "UKS level shifting (SOSCF is deferred until physical-Fock polishing)";
                if (!reason.empty())
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning,
                        "DFT SOSCF :",
                        std::format(
                            "scf_soscf_start/scf_soscf_diis_tol requested but disabled for this "
                            "run: {} -- running with plain DIIS only",
                            reason));
            }

            for (unsigned int iter = 1; iter <= max_iter; ++iter)
            {
                const auto iter_start = std::chrono::steady_clock::now();
                calculator._info._scf.alpha.density = alpha_density;
                calculator._info._scf.beta.density = beta_density;

                const auto [xc_lo, xc_hi] =
                    mpi_grid_slice(prepared.molecular_grid.points.rows());

                auto xc_grid = evaluate_current_density_and_xc(
                    calculator,
                    prepared,
                    x_functional,
                    c_functional,
                    xc_lo, xc_hi);
                if (!xc_grid)
                    return std::unexpected("DFT density/XC evaluation failed: " + xc_grid.error());

                reduce_partial_xc_scalars(*xc_grid);

                auto ks_potential =
                    assemble_current_ks_potential(calculator, prepared, *xc_grid, xc_lo, xc_hi);
                if (!ks_potential)
                    return std::unexpected("DFT KS potential assembly failed: " + ks_potential.error());

                const Eigen::MatrixXd total_density = alpha_density + beta_density;
                Eigen::MatrixXd pcm_potential = Eigen::MatrixXd::Zero(nbasis, nbasis);
                double pcm_energy = 0.0;
                if (prepared.pcm && prepared.pcm->enabled())
                {
                    auto pcm_result = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                        calculator,
                        prepared.shell_pairs,
                        *prepared.pcm,
                        total_density);
                    if (!pcm_result)
                        return std::unexpected("DFT PCM reaction-field build failed: " + pcm_result.error());
                    pcm_potential = std::move(pcm_result->reaction_potential);
                    pcm_energy = pcm_result->solvation_energy;
                }

                const Eigen::MatrixXd fock_alpha = calculator._hcore + ks_potential->alpha + pcm_potential;
                const Eigen::MatrixXd fock_beta = calculator._hcore + ks_potential->beta + pcm_potential;

                const double electronic_energy_gas =
                    (total_density.array() * calculator._hcore.array()).sum() +
                    0.5 * (total_density.array() * ks_potential->coulomb.array()).sum() +
                    xc_grid->total_energy +
                    ks_potential->exact_exchange_energy;
                const double electronic_energy = electronic_energy_gas + pcm_energy;
                const double total_energy = electronic_energy + calculator._nuclear_repulsion + dispersion_energy;

                // Keep physical F/energy untouched. Shift the iteration
                // matrices before DIIS, separately for occupancy-one spins.
                Eigen::MatrixXd fock_alpha_iteration = fock_alpha;
                Eigen::MatrixXd fock_beta_iteration = fock_beta;
                if (active_level_shift > 0.0)
                {
                    const auto shift_a = build_uks_level_shift_matrix(
                        calculator._overlap, alpha_density, active_level_shift);
                    const auto shift_b = build_uks_level_shift_matrix(
                        calculator._overlap, beta_density, active_level_shift);
                    if (!shift_a) return std::unexpected(shift_a.error());
                    if (!shift_b) return std::unexpected(shift_b.error());
                    fock_alpha_iteration += *shift_a;
                    fock_beta_iteration += *shift_b;
                }

                double diis_error = 0.0;
                if (use_diis || requested_level_shift > 0.0 || require_pt2_stationarity)
                {
                    const Eigen::MatrixXd error_alpha =
                        X.transpose() *
                        (fock_alpha * alpha_density * calculator._overlap - calculator._overlap * alpha_density * fock_alpha) * X;
                    const Eigen::MatrixXd error_beta =
                        X.transpose() *
                        (fock_beta * beta_density * calculator._overlap - calculator._overlap * beta_density * fock_beta) * X;
                    // `unshifted_polish` means only that the old shifted
                    // history was discarded.  It must not suppress a new DIIS
                    // history built from physical-Fock iterations: after the
                    // transient SOSCF window ends, plain Roothaan updates can
                    // otherwise enter a two-cycle.
                    if (use_diis)
                    {
                        // DIIS restart, matching run_uhf (src/scf/scf.cpp): one
                        // combined RMS over both spins, so the two channels are
                        // restarted together and keep a common history length.
                        const double cur_err = std::sqrt(
                            (error_alpha.squaredNorm() + error_beta.squaredNorm()) /
                            static_cast<double>(error_alpha.size() + error_beta.size()));
                        if (restart_factor > 0.0 && iter > 2 &&
                            cur_err > diis_err_prev * restart_factor)
                        {
                            diis.clear();
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Info, "DIIS :",
                                std::format("Subspace restarted at iter {} (error grew {:.1f}x)",
                                            iter, cur_err / diis_err_prev));
                        }
                        diis.push(fock_alpha_iteration, fock_beta_iteration, error_alpha, error_beta);
                        diis_err_prev = cur_err;
                    }
                    // Keep the stricter maximum-spin physical residual for
                    // convergence/SOSCF gates; the combined RMS is only DIIS's
                    // minimization/restart objective, not a relaxed SCF limit.
                    diis_error = std::max(error_alpha.norm(), error_beta.norm()) / static_cast<double>(nbasis);
                }

                // ── SOSCF window selection (D3.2) ────────────────────────
                // Structural copy of the RKS branch's own gate, which is
                // itself a copy of RHF/UHF's -- same scf_soscf_* keywords,
                // same criterion-or-fixed-iteration logic, same three
                // exclusions (hybrid / PCM / SAO).
                const bool sao_active_uks = calculator._use_sao_blocking &&
                                            calculator._sao_transform.rows() ==
                                                static_cast<Eigen::Index>(nbasis) &&
                                            calculator._sao_transform.cols() ==
                                                static_cast<Eigen::Index>(nbasis) &&
                                            !calculator._sao_block_sizes.empty();
                const bool soscf_enabled =
                    (calculator._scf._scf_soscf_diis_tol > 0.0 ||
                     calculator._scf._scf_soscf_start > 0 ||
                     calculator._scf._scf_soscf_auto_stall > 0) &&
                    !sao_active_uks && !prepared.pcm && active_level_shift == 0.0;

                // Auto-SOSCF stagnation counter: consecutive iterations whose
                // DIIS error failed to improve by the required factor.
                if (diis_error > 0.0)
                {
                    if (diis_error > soscf_auto_prev_err * calculator._scf._scf_soscf_auto_factor)
                        ++soscf_stall_streak;
                    else
                        soscf_stall_streak = 0;
                    soscf_auto_prev_err = diis_error;
                }

                if (soscf_enabled && soscf_window_start == 0)
                {
                    const bool criterion_fires =
                        calculator._scf._scf_soscf_diis_tol > 0.0
                            ? (use_diis && diis_error > 0.0 &&
                               diis_error < calculator._scf._scf_soscf_diis_tol &&
                               iter >= calculator._scf._scf_soscf_min_iter)
                            : (calculator._scf._scf_soscf_start > 0 &&
                               iter >= calculator._scf._scf_soscf_start);
                    const bool auto_fires =
                        calculator._scf._scf_soscf_auto_stall > 0 &&
                        soscf_stall_streak >= calculator._scf._scf_soscf_auto_stall &&
                        iter >= calculator._scf._scf_soscf_min_iter;
                    if (criterion_fires || auto_fires)
                    {
                        soscf_window_start = iter;
                        if (auto_fires && !criterion_fires)
                            HartreeFock::Logger::logging(
                                HartreeFock::LogLevel::Info, "DFT UKS SOSCF :",
                                std::format("Auto-engaged at iter {} after {} stagnant "
                                            "iterations (DIIS error {:.3e})",
                                            iter, soscf_stall_streak, diis_error));
                    }
                }
                const bool soscf_active =
                    soscf_enabled && soscf_window_start > 0 &&
                    iter < soscf_window_start + calculator._scf._scf_soscf_cycles &&
                    Ca_soscf_prev.size() > 0;
                if (soscf_window_start > 0 &&
                    iter == soscf_window_start + calculator._scf._scf_soscf_cycles)
                {
                    diis.clear();
                    diis_err_prev = std::numeric_limits<double>::max();
                }

                const bool do_diis_uks = use_diis && !soscf_active;
                const bool uks_extrapolated = do_diis_uks && diis.ready();
                const auto fock_pair_diag = uks_extrapolated
                    ? diis.extrapolate() : std::make_pair(fock_alpha_iteration, fock_beta_iteration);
                const Eigen::MatrixXd &fock_alpha_diag = fock_pair_diag.first;
                const Eigen::MatrixXd &fock_beta_diag = fock_pair_diag.second;

                Eigen::MatrixXd Ca_new, Cb_new;
                Eigen::VectorXd epsa_new, epsb_new;
                std::vector<std::string> mo_sym_a_new, mo_sym_b_new;
                if (soscf_active)
                {
                    // ── SOSCF (D3.2) ────────────────────────────────────
                    // g_ai^sigma = F_mo^sigma(a,i), paired with the composed
                    // polarized h_op UNSCALED. D3.1 measured the scale
                    // convention against the true UKS E(kappa):
                    // d2E_total/dkappa2 = 2 * H_bare_polarized with the
                    // UHF-convention unscaled dP = C_a*C_i^T + C_i*C_a^T
                    // (no closed-shell 2x). Since a Newton step depends only
                    // on the ratio g/H and g_true = 2*g_bare, using
                    // g = F_mo against the unscaled h_op reproduces the true
                    // step -- exactly UHF's own conclusion.
                    const int n_alpha_i = static_cast<int>(n_alpha);
                    const int n_beta_i = static_cast<int>(n_beta);
                    const int n_virt_a_i = static_cast<int>(nbasis) - n_alpha_i;
                    const int n_virt_b_i = static_cast<int>(nbasis) - n_beta_i;
                    const int nova = n_virt_a_i * n_alpha_i;
                    const int novb = n_virt_b_i * n_beta_i;

                    const Eigen::MatrixXd Ca_occ = Ca_soscf_prev.leftCols(n_alpha_i);
                    const Eigen::MatrixXd Ca_virt = Ca_soscf_prev.rightCols(n_virt_a_i);
                    const Eigen::MatrixXd Cb_occ = Cb_soscf_prev.leftCols(n_beta_i);
                    const Eigen::MatrixXd Cb_virt = Cb_soscf_prev.rightCols(n_virt_b_i);

                    const Eigen::MatrixXd Fa_mo =
                        Ca_soscf_prev.transpose() * fock_alpha * Ca_soscf_prev;
                    const Eigen::MatrixXd Fb_mo =
                        Cb_soscf_prev.transpose() * fock_beta * Cb_soscf_prev;
                    Eigen::VectorXd g(nova + novb);
                    for (int a = 0; a < n_virt_a_i; ++a)
                        for (int i = 0; i < n_alpha_i; ++i)
                            g(a * n_alpha_i + i) = Fa_mo(n_alpha_i + a, i);
                    for (int a = 0; a < n_virt_b_i; ++a)
                        for (int i = 0; i < n_beta_i; ++i)
                            g(nova + a * n_beta_i + i) = Fb_mo(n_beta_i + a, i);

                    DFT::Driver::UksOrbitalHessianInputs h_in;
                    h_in.basis = &calculator._shells;
                    h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
                    h_in.shell_pairs = &prepared.shell_pairs;
                    h_in.molecular_grid = &prepared.molecular_grid;
                    h_in.ao_grid = &prepared.dense_ao();
                    h_in.alpha_density = alpha_density;
                    h_in.beta_density = beta_density;
                    h_in.Ca_occ = Ca_occ;
                    h_in.Ca_virt = Ca_virt;
                    h_in.Cb_occ = Cb_occ;
                    h_in.Cb_virt = Cb_virt;
                    h_in.eps_a = epsa_soscf_prev;
                    h_in.eps_b = epsb_soscf_prev;
                    h_in.x_functional = &x_functional;
                    h_in.c_functional = &c_functional;
                    h_in.engine = calculator._integral._engine;
                    h_in.tol_eri = calculator._integral._tol_eri;
                    h_in.sym_ops = calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr;
                    h_in.full_range_exchange_coefficient = xc_grid->full_range_exchange_coefficient;
                    h_in.short_range_exchange_coefficient = xc_grid->short_range_exchange_coefficient;
                    h_in.range_separation_omega = xc_grid->range_separation_omega;
                    auto h_op_res = DFT::Driver::build_uks_orbital_hessian_op(h_in);
                    if (!h_op_res)
                        return std::unexpected("DFT UKS SOSCF: " + h_op_res.error());
                    const auto &h_op = *h_op_res;
                    const auto g_op = [&g]() -> Eigen::VectorXd
                    { return g; };

                    HartreeFock::Correlation::CASSCF::AugHessianOptions ah_opts;
                    ah_opts.ah_start_tol = std::max(1e-8, 0.1 * g.norm());
                    Eigen::VectorXd x0 = -g;
                    const double x0_norm = x0.norm();
                    if (std::isfinite(x0_norm) && x0_norm > 0.0)
                        x0 /= x0_norm;
                    const HartreeFock::Correlation::CASSCF::AugHessianResult ah =
                        HartreeFock::Correlation::CASSCF::solve_augmented_hessian(
                            h_op, g_op, nullptr, x0, ah_opts);

                    constexpr double kSoscfMaxRot = 0.20;
                    Eigen::MatrixXd kappa_a = Eigen::MatrixXd::Zero(nbasis, nbasis);
                    Eigen::MatrixXd kappa_b = Eigen::MatrixXd::Zero(nbasis, nbasis);
                    bool cap_fired = false;
                    if (ah.x.size() == nova + novb && ah.x.allFinite())
                    {
                        Eigen::VectorXd step = ah.x;
                        const double max_elem = step.cwiseAbs().maxCoeff();
                        if (max_elem > kSoscfMaxRot)
                        {
                            step *= kSoscfMaxRot / max_elem;
                            cap_fired = true;
                        }
                        for (int a = 0; a < n_virt_a_i; ++a)
                            for (int i = 0; i < n_alpha_i; ++i)
                            {
                                const double v = step(a * n_alpha_i + i);
                                kappa_a(n_alpha_i + a, i) = v;
                                kappa_a(i, n_alpha_i + a) = -v;
                            }
                        for (int a = 0; a < n_virt_b_i; ++a)
                            for (int i = 0; i < n_beta_i; ++i)
                            {
                                const double v = step(nova + a * n_beta_i + i);
                                kappa_b(n_beta_i + a, i) = v;
                                kappa_b(i, n_beta_i + a) = -v;
                            }
                    }
                    Ca_new = HartreeFock::Correlation::CASSCF::apply_orbital_rotation(
                        Ca_soscf_prev, kappa_a, calculator._overlap);
                    Cb_new = HartreeFock::Correlation::CASSCF::apply_orbital_rotation(
                        Cb_soscf_prev, kappa_b, calculator._overlap);
                    if (!Ca_new.allFinite() || !Cb_new.allFinite())
                        return std::unexpected(std::format(
                            "DFT UKS SOSCF: orbital rotation produced non-finite coefficients at "
                            "iteration {}",
                            iter));

                    // Semicanonicalize each spin channel separately -- pure
                    // gauge freedom, same as RHF/UHF/RKS SOSCF.
                    auto semicanon = [&](const Eigen::MatrixXd &C_in, const Eigen::MatrixXd &F_in,
                                         int n_occ_s, int n_virt_s, const char *tag)
                        -> std::expected<std::pair<Eigen::MatrixXd, Eigen::VectorXd>, std::string>
                    {
                        const Eigen::MatrixXd F_mo_new = C_in.transpose() * F_in * C_in;
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> occ_solver(
                            F_mo_new.topLeftCorner(n_occ_s, n_occ_s));
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> virt_solver(
                            F_mo_new.bottomRightCorner(n_virt_s, n_virt_s));
                        if (occ_solver.info() != Eigen::Success || virt_solver.info() != Eigen::Success)
                            return std::unexpected(std::format(
                                "DFT UKS SOSCF: {} semicanonicalization eigensolve failed at "
                                "iteration {}",
                                tag, iter));
                        Eigen::MatrixXd C_canon(nbasis, nbasis);
                        C_canon.leftCols(n_occ_s) = C_in.leftCols(n_occ_s) * occ_solver.eigenvectors();
                        C_canon.rightCols(n_virt_s) = C_in.rightCols(n_virt_s) * virt_solver.eigenvectors();
                        Eigen::VectorXd eps_out(nbasis);
                        eps_out.head(n_occ_s) = occ_solver.eigenvalues();
                        eps_out.tail(n_virt_s) = virt_solver.eigenvalues();
                        return std::make_pair(C_canon, eps_out);
                    };
                    auto canon_a = semicanon(Ca_new, fock_alpha, n_alpha_i, n_virt_a_i, "alpha");
                    if (!canon_a)
                        return std::unexpected(canon_a.error());
                    Ca_new = std::move(canon_a->first);
                    epsa_new = std::move(canon_a->second);
                    auto canon_b = semicanon(Cb_new, fock_beta, n_beta_i, n_virt_b_i, "beta");
                    if (!canon_b)
                        return std::unexpected(canon_b.error());
                    Cb_new = std::move(canon_b->first);
                    epsb_new = std::move(canon_b->second);

                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "DFT UKS SOSCF :",
                        std::format(
                            "step at iter {}: |g|={:.3e} v0={:.4f} eig={:.4e} converged={} "
                            "ah_iters={} ah_residual={:.3e} cap_fired={}",
                            iter, g.norm(), ah.v0, ah.eigenvalue, ah.converged, ah.iterations,
                            ah.residual_norm, cap_fired));
                }
                else
                {
                    auto alpha_diagonalization = diagonalize_in_ao_basis(
                        calculator,
                        X,
                        fock_alpha_diag,
                        "Alpha KS");
                    if (!alpha_diagonalization)
                        return std::unexpected(alpha_diagonalization.error());
                    auto beta_diagonalization = diagonalize_in_ao_basis(
                        calculator,
                        X,
                        fock_beta_diag,
                        "Beta KS");
                    if (!beta_diagonalization)
                        return std::unexpected(beta_diagonalization.error());
                    Ca_new = std::move(alpha_diagonalization->coefficients);
                    epsa_new = std::move(alpha_diagonalization->energies);
                    Cb_new = std::move(beta_diagonalization->coefficients);
                    epsb_new = std::move(beta_diagonalization->energies);
                    mo_sym_a_new = std::move(alpha_diagonalization->mo_symmetry);
                    mo_sym_b_new = std::move(beta_diagonalization->mo_symmetry);
                }

                const Eigen::MatrixXd next_alpha_density =
                    density_from_orbitals(Ca_new, n_alpha, 1.0);
                const Eigen::MatrixXd next_beta_density =
                    density_from_orbitals(Cb_new, n_beta, 1.0);
                auto metrics = HartreeFock::SCF::unrestricted_iteration_metrics(
                    alpha_density,
                    beta_density,
                    next_alpha_density,
                    next_beta_density,
                    previous_total_energy,
                    total_energy);
                metrics.diis_error = diis_error; // stalled-step guard, as run_uhf
                if (requested_level_shift > 0.0 || require_pt2_stationarity)
                {
                    // Opposite alpha/beta changes must not cancel in the
                    // total-density convergence metric during this handoff.
                    const Eigen::MatrixXd da = next_alpha_density - alpha_density;
                    const Eigen::MatrixXd db = next_beta_density - beta_density;
                    metrics.delta_density_max = std::max(da.cwiseAbs().maxCoeff(), db.cwiseAbs().maxCoeff());
                    metrics.delta_density_rms = std::max(da.norm(), db.norm()) / static_cast<double>(nbasis);
                }

                const double iter_time = std::chrono::duration<double>(
                                             std::chrono::steady_clock::now() - iter_start)
                                             .count();
                HartreeFock::Logger::scf_iteration(
                    iter,
                    total_energy,
                    metrics.delta_energy,
                    metrics.delta_density_rms,
                    metrics.delta_density_max,
                    diis_error,
                    0.0,
                    iter_time);

                alpha_density = next_alpha_density;
                beta_density = next_beta_density;
                previous_total_energy = total_energy;
                // SOSCF (D3.2): keep the per-spin reference basis current
                // every iteration so the switch iteration always has a valid
                // Ca_soscf_prev/Cb_soscf_prev the moment it fires -- same
                // discipline RHF/UHF/RKS SOSCF use.
                Ca_soscf_prev = Ca_new;
                Cb_soscf_prev = Cb_new;
                epsa_soscf_prev = epsa_new;
                epsb_soscf_prev = epsb_new;

                HartreeFock::SCF::store_unrestricted_iteration(
                    calculator,
                    HartreeFock::SCF::UnrestrictedIterationData{
                        .alpha_density = alpha_density,
                        .beta_density = beta_density,
                        .alpha_fock = fock_alpha,
                        .beta_fock = fock_beta,
                        .alpha_mo_energies = epsa_new,
                        .beta_mo_energies = epsb_new,
                        .alpha_mo_coefficients = Ca_new,
                        .beta_mo_coefficients = Cb_new,
                        .electronic_energy = electronic_energy,
                        .total_energy = total_energy},
                    metrics);
                calculator._info._scf.alpha.mo_symmetry = mo_sym_a_new;
                calculator._info._scf.beta.mo_symmetry = mo_sym_b_new;

                result.total_energy = total_energy;
                result.xc_energy = xc_grid->total_energy + ks_potential->exact_exchange_energy;
                result.integrated_electrons = xc_grid->integrated_electrons;
                result.solvation_energy = pcm_energy;
                calculator._solvation_energy = pcm_energy; // results JSON

                // Release the shift on a loose stability test, well before the
                // full convergence gate: see shift_release_tol above.
                //
                // Deliberately NOT also released on stagnation. That was tried:
                // on the h2o2 cation the shifted phase never reaches
                // shift_release_tol, so a stall-based release looks like the
                // obvious fix -- but releasing there DIVERGES the run, walking a
                // nearly-converged -148.90347 out to -142.36 over ~20 iterations
                // into a period-2 limit cycle. Measured both ways: with the
                // stall release the run ends at -142.36 |dP| 1.68; without it,
                // at -148.9035 |dP| 7e-6, still converging. The shift is doing
                // load-bearing work on this system and must not be dropped early.
                if (active_level_shift > 0.0 && iter > 1 &&
                    metrics.delta_density_max < shift_release_tol)
                {
                    // A shifted fixed point is not a post-KS handoff.
                    // Rebuild physical F at the new density next iteration,
                    // diagonalize it without extrapolation, and reconverge.
                    active_level_shift = 0.0;
                    unshifted_polish = true;
                    diis.clear();
                    diis_err_prev = std::numeric_limits<double>::max();
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                        std::format("Shift released at dP {:.3e}; reconverging physical Fock "
                                    "before post-KS handoff", metrics.delta_density_max));
                    continue;
                }

                if (HartreeFock::SCF::is_converged(calculator._scf, metrics, iter, kKsDiisStallFloor))
                {
                    if (active_level_shift > 0.0)
                    {
                        // Fallback: converged while still shifted (a tol_density
                        // looser than shift_release_tol). Same handoff.
                        active_level_shift = 0.0;
                        unshifted_polish = true;
                        diis.clear();
                        diis_err_prev = std::numeric_limits<double>::max();
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                            "Shift removed; reconverging physical Fock before post-KS handoff");
                        continue;
                    }
                    if(require_pt2_stationarity)
                    {
                        // DIIS's extrapolated F may reproduce P while retaining
                        // nonphysical oo/vv energies. If necessary finish with
                        // the existing unshifted physical-Fock iteration path,
                        // within the user's original max_iter budget.
                        const double canonical_error=std::max(
                            (Ca_new.transpose()*fock_alpha*Ca_new-Eigen::MatrixXd(epsa_new.asDiagonal())).cwiseAbs().maxCoeff(),
                            (Cb_new.transpose()*fock_beta*Cb_new-Eigen::MatrixXd(epsb_new.asDiagonal())).cwiseAbs().maxCoeff());
                        if(!std::isfinite(canonical_error))
                            return std::unexpected("UKS PT2 handoff: nonfinite physical canonical residual.");
                        if(canonical_error>1e-9)
                        {
                            if(!unshifted_polish)
                                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,"DFT UKS PT2 handoff :",
                                    std::format("Physical canonical residual {:.3e}; continuing unshifted SCF within max_cycles",canonical_error));
                            unshifted_polish=true;
                            diis.clear();
                            diis_err_prev=std::numeric_limits<double>::max();
                            continue;
                        }
                    }
                    if (unshifted_polish)
                    {
                        const auto canonical_a = validate_uks_unshifted_orbitals(
                            fock_alpha, calculator._overlap, Ca_new, epsa_new);
                        const auto canonical_b = validate_uks_unshifted_orbitals(
                            fock_beta, calculator._overlap, Cb_new, epsb_new);
                        if (!canonical_a) return std::unexpected(canonical_a.error());
                        if (!canonical_b) return std::unexpected(canonical_b.error());
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Info, "DFT UKS level shift :",
                            "Unshifted canonical orbitals verified for post-KS handoff");
                    }
                    // Store orbitals of the true KS matrices, not the DIIS
                    // extrapolation (same reason as run_uhf; the PT2 check above
                    // guards the same defect for double hybrids only).
                    if (uks_extrapolated)
                    {
                        auto final_a = diagonalize_in_ao_basis(calculator, X, fock_alpha, "Alpha KS");
                        if (!final_a)
                            return std::unexpected(final_a.error());
                        auto final_b = diagonalize_in_ao_basis(calculator, X, fock_beta, "Beta KS");
                        if (!final_b)
                            return std::unexpected(final_b.error());
                        auto &alpha = calculator._info._scf.alpha;
                        auto &beta = calculator._info._scf.beta;
                        alpha.mo_coefficients = std::move(final_a->coefficients);
                        alpha.mo_energies = std::move(final_a->energies);
                        alpha.mo_symmetry = std::move(final_a->mo_symmetry);
                        beta.mo_coefficients = std::move(final_b->coefficients);
                        beta.mo_energies = std::move(final_b->energies);
                        beta.mo_symmetry = std::move(final_b->mo_symmetry);
                        alpha.density = density_from_orbitals(alpha.mo_coefficients, n_alpha, 1.0);
                        beta.density = density_from_orbitals(beta.mo_coefficients, n_beta, 1.0);
                    }
                    calculator._info._is_converged = true;
                    result.converged = true;
                    HartreeFock::Logger::scf_footer();
                    HartreeFock::Logger::blank();
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "UKS Converged :",
                        std::format("E = {:.10f} Eh after {} iterations", total_energy, iter));
                    HartreeFock::Logger::blank();

                    return result;
                }
            }

            HartreeFock::Logger::scf_footer();
            return std::unexpected(std::format("UKS did not converge in {} iterations{}", max_iter,
                unshifted_polish ? " (unshifted level-shift handoff incomplete)" : ""));
        }

        std::expected<DFT::XC::Functional, std::string> initialize_functional(
            int functional_id,
            DFT::XC::Spin spin)
        {
            return DFT::XC::Functional::create(functional_id, spin);
        }

        struct InitializedFunctionals
        {
            DFT::XC::Functional exchange;
            DFT::XC::Functional correlation;
            double implemented_exact_exchange_coefficient = 0.0;
            double perturbative_correlation_coefficient = 0.0;
            bool has_range_separation = false;
            bool has_double_hybrid_pt2 = false;
            bool has_meta_gga = false;
            bool has_vv10 = false;
        };

        std::string workflow_label(HartreeFock::CalculationType calculation)
        {
            switch (calculation)
            {
            case HartreeFock::CalculationType::SinglePoint:
                return "single-point energies";
            case HartreeFock::CalculationType::LinearResponse:
                return "linear-response / TDDFT";
            case HartreeFock::CalculationType::Gradient:
                return "analytic gradients";
            case HartreeFock::CalculationType::GeomOpt:
                return "geometry optimization";
            case HartreeFock::CalculationType::Frequency:
                return "frequency analysis";
            case HartreeFock::CalculationType::GeomOptFrequency:
                return "geometry optimization + frequency analysis";
            case HartreeFock::CalculationType::ImaginaryFollow:
                return "imaginary-mode following";
            }

            return "this workflow";
        }

        // Spherical (basis_type spherical) KS runs: what is wired and gated so far
        // (docs/SPHERICAL_DFT.md). Everything else is refused by name.
        std::expected<void, std::string> validate_spherical_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (calculator._basis._basis != HartreeFock::BasisType::Spherical)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected(what + " is not yet supported by planck-dft with basis_type spherical "
                                              "(docs/SPHERICAL_DFT.md); spherical RKS/UKS single points (double "
                                              "hybrids included), gradients, geometry optimization, frequencies, "
                                              "TDDFT, SOSCF, stability analysis, checkpoint restart and PCM single points are. Use basis_type cartesian for this calculation.");
            };
            if (calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow)
                return refuse(workflow_label(calculator._calculation));
            if (functionals.has_double_hybrid_pt2 &&
                calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return refuse("A double-hybrid functional with " + workflow_label(calculator._calculation));
            return {};
        }

        // Meta-GGA (docs/META_GGA_SCOPE.md): τ and V^τ in the KS SCF (step 1),
        // the τ term of the XC nuclear gradient (step 2) and the τ response
        // kernel (step 3, prepare_uks_xc_kernel). The gradient and the
        // workflows built on it (geomopt, frequencies from FD of the gradient)
        // run only on the qualified grid (validate_qualified_meta_gga_grid).
        // Double hybrids with meta-GGA parts are refused by name.
        // VV10 (docs/META_GGA_SCOPE.md step 4): the energy and potential are
        // in the KS SCF (add_vv10) and the gradient carries the VV10 terms
        // (compute_analytic_ks_gradient), so geomopt and frequencies follow.
        // The response kernels do not carry VV10 yet: those workflows are
        // refused by name rather than run without it.
        std::expected<void, std::string> validate_vv10_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!functionals.has_vv10)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected("VV10 functionals (e.g. wB97M-V) support RKS/UKS single points, gradients, "
                                       "geometry optimization and frequencies only (docs/META_GGA_SCOPE.md step 4), "
                                       "not " + what + ".");
            };
            const auto calc = calculator._calculation;
            if (calc == HartreeFock::CalculationType::LinearResponse ||
                calc == HartreeFock::CalculationType::ImaginaryFollow)
                return refuse(workflow_label(calc));
            const auto &scf = calculator._scf;
            if (scf._scf_soscf_diis_tol > 0.0 || scf._scf_soscf_start > 0 || scf._scf_soscf_auto_stall > 0)
                return refuse("SOSCF");
            if (scf._stability_check || scf._stability_follow)
                return refuse("stability analysis");
            if (calculator._output._polarizability || calculator._output._raman)
                return refuse("polarizability or Raman");
            return {};
        }

        std::expected<void, std::string> validate_meta_gga_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!functionals.has_meta_gga)
                return {};
            const auto calc = calculator._calculation;
            if (calc == HartreeFock::CalculationType::Gradient || calc == HartreeFock::CalculationType::GeomOpt ||
                calc == HartreeFock::CalculationType::Frequency ||
                calc == HartreeFock::CalculationType::GeomOptFrequency)
            {
                if (auto qualified = validate_qualified_meta_gga_grid(calculator); !qualified)
                    return qualified;
            }
            if (functionals.has_double_hybrid_pt2)
                return std::unexpected("meta-GGA parts in a double-hybrid functional are not supported "
                                       "(docs/META_GGA_SCOPE.md, out of scope).");
            return {};
        }

        // RI-JK in planck-dft (docs/RI_JK_ROUTINE.md steps 12-17): the
        // fitted J and K replace the direct ones for pure, global-hybrid and
        // range-separated functionals.
        // Everything that would still build exact J or K is refused by name.
        std::expected<void, std::string> validate_ri_jk_support(
            const HartreeFock::Calculator &calculator, const InitializedFunctionals &functionals)
        {
            if (!calculator._scf._ri_jk)
                return {};
            const auto refuse = [](const std::string &what) -> std::expected<void, std::string>
            {
                return std::unexpected("RI-JK (scf_ri_jk) in planck-dft supports pure, global-hybrid and "
                                       "range-separated functionals, derivatives, SOSCF and stability, not " + what +
                                       ". Disable RI-JK (scf_ri_jk false).");
            };
            if (calculator._mp2.ri_basis_name.empty())
                return std::unexpected("RI-JK SCF (scf_ri_jk) needs an auxiliary basis: set mp2_ri_basis.");
            if (functionals.has_double_hybrid_pt2)
                return refuse("a double-hybrid functional");
            // Gradients, geomopt and frequencies: the KS gradient takes the
            // fitted 2e term under RI (steps 15-17), Cartesian or spherical,
            // each exchange term in its own (attenuated) fit.
            const auto calc = calculator._calculation;
            const bool derivative =
                calc == HartreeFock::CalculationType::Gradient ||
                calc == HartreeFock::CalculationType::GeomOpt ||
                calc == HartreeFock::CalculationType::Frequency ||
                calc == HartreeFock::CalculationType::GeomOptFrequency;
            if (calc != HartreeFock::CalculationType::SinglePoint && !derivative)
                return refuse(workflow_label(calc));
            // SOSCF and stability: the KS orbital Hessian takes the fitted J/K
            // under RI (KsOrbitalHessianInputs::ri, step 14).
            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                return refuse("PCM");
            return {};
        }

        // The DH gradient Lagrangian (RKS and UKS) is all-active, conventional,
        // unshifted PT2 with stored T2. Any other PT2 option changes the energy
        // but not the gradient: frozen core missed its own energy FD by 6.2e-5
        // Ha/Bohr and RI by 4.8e-7 on water/STO-3G B2PLYP before this check.
        std::expected<void, std::string> validate_dh_gradient_pt2_options(
            const HartreeFock::Calculator &calculator, std::string_view label)
        {
            const auto &mp2 = calculator._mp2;
            const char *reason = !mp2.frozen.empty()       ? "mp2_frozen (frozen-core PT2)"
                                 : mp2.use_ri              ? "mp2_use_ri (RI PT2)"
                                 : mp2.level_shift != 0.0  ? "mp2_level_shift"
                                 : !mp2.with_t2            ? "mp2_with_t2 .false."
                                                           : nullptr;
            if (reason == nullptr)
                return {};
            return std::unexpected(std::format(
                "{} double-hybrid analytic gradients do not support {}; they require "
                "all-active conventional unshifted PT2 with stored T2.",
                label, reason));
        }

        std::expected<void, std::string> validate_workflow_support(
            const HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,const Options &options)
        {
            // A double-hybrid polarizability needs the PT2 response, not CPKS.
            if ((calculator._output._polarizability || calculator._output._raman) && functionals.has_double_hybrid_pt2)
                return std::unexpected("polarizability and raman are not available for double-hybrid functionals "
                                       "(they need the PT2 response; only the KS CPKS part exists).");
            if (calculator._calculation == HartreeFock::CalculationType::SinglePoint)
                return {};

            // Analytic gradients and gradient-driven workflows for
            // range-separated (non-double-hybrid) functionals are validated
            // end-to-end against PySCF on water/STO-3G HSE06:
            //   - Gradient components agree at <1e-6 Ha/Bohr for HF-2e-Exchange-LR
            //     (water STO-3G + 6-31G*); FD self-consistency <3e-7 Ha/Bohr.
            //   - Freq @ input geometry: max |Δ| = 2.17 cm^-1 vs PySCF analytic Hessian.
            //   - GeomOpt: final geometry within ~7e-4 Å, final energy within ~2e-5 Eh.
            //   - GeomOptFreq @ optimized geometry: max |Δ| = 6.78 cm^-1.
            // LinearResponse (RKS singlet/triplet, UKS spin-conserving, TDA
            // and Casida) agrees with PySCF 2.13.0 within 1e-4 eV per root on
            // water/STO-3G for HSE06, CAM-B3LYP and wB97X
            // (docs/RS_TDDFT.md, tests/pyscf/rs_tddft_references.py).
            // Double-hybrid PT2 paths and ImaginaryFollow for range-separated
            // functionals remain unvalidated.
            if (functionals.has_range_separation &&
                !functionals.has_double_hybrid_pt2)
            {
                switch (calculator._calculation)
                {
                case HartreeFock::CalculationType::LinearResponse:
                case HartreeFock::CalculationType::Gradient:
                case HartreeFock::CalculationType::Frequency:
                case HartreeFock::CalculationType::GeomOpt:
                case HartreeFock::CalculationType::GeomOptFrequency:
                    return {};
                default:
                    break;
                }
            }

            if (!functionals.has_range_separation &&
                !functionals.has_double_hybrid_pt2)
                return {};

            // U10 access is programmatic and Gradient-only. Neither normal
            // CLI supplies this ledger pointer; U11 acceptance precedes promotion.
            if(options.udh_gradient_validation && functionals.has_double_hybrid_pt2 &&
                !functionals.has_range_separation && calculator._scf._scf==HartreeFock::SCFType::UHF &&
                calculator._calculation==HartreeFock::CalculationType::Gradient)
            {
                if(calculator._solvation._model!=HartreeFock::SolvationModel::None)
                    return std::unexpected("UDH validation does not implement solvent response.");
                if(!calculator._mp2.frozen.empty() || calculator._mp2.use_ri ||
                    calculator._mp2.level_shift!=0.0 || !calculator._mp2.with_t2)
                    return std::unexpected("UDH validation requires all-active conventional unshifted PT2 with stored T2.");
                return {};
            }

            // Production UKS global-double-hybrid gradients are deliberately
            // narrower than the validation sidecar: only the conventional,
            // all-active UMP2 implementation and the independently qualified
            // V4 grid are admitted, for the gradient and the geometry
            // optimization and frequency workflows built on it.
            const bool gradient_workflow =
                calculator._calculation == HartreeFock::CalculationType::Gradient ||
                calculator._calculation == HartreeFock::CalculationType::GeomOpt ||
                calculator._calculation == HartreeFock::CalculationType::Frequency ||
                calculator._calculation == HartreeFock::CalculationType::GeomOptFrequency;
            if (functionals.has_double_hybrid_pt2 && !functionals.has_range_separation &&
                calculator._scf._scf == HartreeFock::SCFType::UHF && gradient_workflow)
            {
                if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                    return std::unexpected("UKS double-hybrid analytic gradients do not implement solvent response.");
                if (auto pt2 = validate_dh_gradient_pt2_options(calculator, "UKS"); !pt2)
                    return pt2;
                return validate_qualified_uks_dh_grid(calculator);
            }

            // Restricted global-double-hybrid Cartesian derivatives use the
            // validated literal Eq. (47) RHS/overlap and hybrid Eq. (46)
            // complement. Range-separated and UKS variants remain excluded.
            if (functionals.has_double_hybrid_pt2 && !functionals.has_range_separation &&
                calculator._scf._scf != HartreeFock::SCFType::UHF)
            {
                switch (calculator._calculation)
                {
                case HartreeFock::CalculationType::Gradient:
                case HartreeFock::CalculationType::GeomOpt:
                case HartreeFock::CalculationType::Frequency:
                case HartreeFock::CalculationType::GeomOptFrequency:
                    if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                        return std::unexpected("DFT double-hybrid analytic gradients do not implement solvent response.");
                    return validate_dh_gradient_pt2_options(calculator, "RKS");
                default:
                    break;
                }
            }

            return std::unexpected(
                std::format(
                    "{} currently supports only single-point energies for range-separated and double-hybrid functionals",
                    workflow_label(calculator._calculation)));
        }

        std::expected<void, std::string> apply_post_ks_double_hybrid_correction(
            HartreeFock::Calculator &calculator,
            const std::vector<HartreeFock::ShellPair> &shell_pairs,
            const InitializedFunctionals &functionals,
            Result &result,
            HartreeFock::Correlation::RMP2Result *restricted_pt2_result = nullptr,
            HartreeFock::Correlation::UMP2Result *unrestricted_pt2_result = nullptr)
        {
            if (std::abs(functionals.perturbative_correlation_coefficient) <= 1.0e-14 &&
                restricted_pt2_result==nullptr && unrestricted_pt2_result==nullptr)
                return {};

            std::expected<void, std::string> correction =
                calculator._scf._scf == HartreeFock::SCFType::UHF
                    ? [&]() -> std::expected<void, std::string>
                      {
                          if (restricted_pt2_result != nullptr)
                              return std::unexpected("DFT double-hybrid gradients support RKS only.");
                          auto mp2_res = HartreeFock::Correlation::ump2_kernel(calculator, shell_pairs, calculator._mp2);
                          if(mp2_res && unrestricted_pt2_result)
                              *unrestricted_pt2_result=*mp2_res;
                          return mp2_res
                                     ? HartreeFock::Correlation::apply_ump2_result(calculator, *mp2_res)
                                     : std::unexpected(mp2_res.error());
                      }()
                    : [&]() -> std::expected<void, std::string>
                      {
                          auto mp2_options=calculator._mp2;
                          mp2_options.compact_t2_storage=restricted_pt2_result!=nullptr;
                          auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calculator, shell_pairs, mp2_options);
                          if (!mp2_res) return std::unexpected(mp2_res.error());
                          auto applied=HartreeFock::Correlation::apply_rmp2_result(
                              calculator,*mp2_res,restricted_pt2_result==nullptr);
                          if (!applied) return std::unexpected(applied.error());
                          // Transfer rather than copy the sole amplitude owner
                          // into the gradient snapshot after its energy fields
                          // have been recorded on Calculator.
                          if (restricted_pt2_result != nullptr)
                              *restricted_pt2_result=std::move(*mp2_res);
                          return {};
                      }();
            if (!correction)
            {
                return std::unexpected(
                    "DFT double-hybrid perturbative correction failed: " + correction.error());
            }

            const double bare_pt2 = calculator._correlation_energy;
            const double scaled_pt2 =
                functionals.perturbative_correlation_coefficient * bare_pt2;

            calculator._correlation_energy = scaled_pt2;
            calculator._correlated_total_energy = calculator._total_energy + scaled_pt2;
            calculator._have_correlated_total_energy = true;

            result.total_energy += scaled_pt2;
            result.xc_energy += scaled_pt2;
            result.pt2_energy += scaled_pt2;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Double Hybrid :",
                std::format(
                    "{} PT2 coefficient = {:.6f}; bare MP2-like correction = {:.10f} Eh; scaled contribution = {:.10f} Eh",
                    functionals.exchange.name(),
                    functionals.perturbative_correlation_coefficient,
                    bare_pt2,
                    scaled_pt2));

            return {};
        }

        std::expected<InitializedFunctionals, std::string> initialize_functionals(
            HartreeFock::Calculator &calculator)
        {
            const DFT::XC::Spin spin = (calculator._scf._scf == HartreeFock::SCFType::UHF)
                                           ? DFT::XC::Spin::Polarized
                                           : DFT::XC::Spin::Unpolarized;

            const auto exchange_id = resolve_functional_id(
                calculator._dft._exchange,
                calculator._dft._exchange_id);
            if (!exchange_id)
                return std::unexpected("DFT exchange functional resolution failed: " + exchange_id.error());
            calculator._dft._exchange_id = *exchange_id;

            const auto correlation_id = resolve_functional_id(
                calculator._dft._correlation,
                calculator._dft._correlation_id);
            if (!correlation_id)
                return std::unexpected("DFT correlation functional resolution failed: " + correlation_id.error());
            calculator._dft._correlation_id = *correlation_id;

            auto exchange = initialize_functional(calculator._dft._exchange_id, spin);
            if (!exchange)
                return std::unexpected("DFT exchange functional initialization failed: " + exchange.error());

            auto correlation = initialize_functional(calculator._dft._correlation_id, spin);
            if (!correlation)
                return std::unexpected("DFT correlation functional initialization failed: " + correlation.error());

            // cam_coefficients() would fold these into the erf short-range
            // term, which is a different functional from the one named.
            if (exchange->has_non_erf_short_range_exchange())
                return std::unexpected(std::format(
                    "{} uses Yukawa or Gaussian screened exchange; "
                    "only erf range separation is implemented",
                    exchange->name()));

            const bool has_range_separation = exchange->is_range_separated();
            // Read before exchange is moved into the result below.
            const bool has_vv10 = exchange->has_vv10();
            const bool has_meta_gga = exchange->is_meta_gga_like() ||
                                      (!exchange->is_combined_exchange_correlation() && correlation->is_meta_gga_like());
            const double implemented_exact_exchange_coefficient =
                exchange->fock_exchange_coefficient();
            const double perturbative_correlation_coefficient =
                exchange->perturbative_correlation_coefficient();

            if (exchange->is_global_hybrid())
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format("{} exact exchange coefficient = {:.6f}",
                                exchange->name(),
                                exchange->exact_exchange_coefficient()));
            }
            else if (exchange->is_range_separated())
            {
                const auto cam = exchange->cam_coefficients();
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format(
                        "{} range-separated exchange uses alpha(full-range) = {:.6f}, beta(short-range) = {:.6f}, omega = {:.6f}",
                        exchange->name(),
                        cam.alpha,
                        cam.beta,
                        cam.omega));
            }
            else if (std::abs(implemented_exact_exchange_coefficient) > 1.0e-14)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Hybrid XC :",
                    std::format("{} exact exchange coefficient = {:.6f}",
                                exchange->name(),
                                implemented_exact_exchange_coefficient));
            }

            if (std::abs(perturbative_correlation_coefficient) > 1.0e-14)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Double Hybrid :",
                    std::format("{} PT2 correlation coefficient = {:.6f}",
                                exchange->name(),
                                perturbative_correlation_coefficient));
            }

            if (exchange->is_combined_exchange_correlation())
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "DFT Correlation :",
                    std::format("Using {} as a combined XC functional; configured correlation is ignored",
                                exchange->name()));
            }

            return InitializedFunctionals{
                .exchange = std::move(*exchange),
                .correlation = std::move(*correlation),
                .implemented_exact_exchange_coefficient = implemented_exact_exchange_coefficient,
                .perturbative_correlation_coefficient = perturbative_correlation_coefficient,
                .has_range_separation = has_range_separation,
                .has_double_hybrid_pt2 = std::abs(perturbative_correlation_coefficient) > 1.0e-14,
                .has_meta_gga = has_meta_gga,
                .has_vv10 = has_vv10};
        }

        std::expected<Eigen::MatrixXd, std::string> compute_analytic_ks_gradient(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals);

        std::expected<PreparedSystem, std::string> prepare_current_geometry(
            HartreeFock::Calculator &calculator,
            bool preserve_previous_density)
        {
            calculator.sync_coordinate_frames_from_standard();
            calculator._molecule._symmetry = false;
            calculator._molecule._point_group = "C1";
            reset_sao_state(calculator);

            const Eigen::MatrixXd previous_alpha_density = calculator._info._scf.alpha.density;
            const Eigen::MatrixXd previous_beta_density = calculator._info._scf.beta.density;

            const std::string gbs_path =
                calculator._basis._basis_path + "/" + calculator._basis._basis_name;
            auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
                gbs_path,
                calculator._molecule,
                calculator._basis._basis);
            if (!basis_res)
                return std::unexpected("DFT basis setup failed: " + basis_res.error());
            calculator._shells = std::move(*basis_res);

            calculator._info._scf = HartreeFock::DataSCF(
                calculator._scf._scf == HartreeFock::SCFType::UHF);
            calculator._info._scf.initialize(calculator.working_nbasis());
            // Cartesian count, as Calculator::initialize: the ERIs are built in Cartesian.
            calculator._scf.set_scf_mode_auto(calculator._shells.nbasis());
            // Match Calculator::initialize(): displacements must not replace
            // an explicit user SCF limit with the size-based default.
            if (calculator._scf._max_cycles == 0)
                calculator._scf.set_max_cycles_auto(calculator._shells.nbasis());
            calculator._info._is_converged = false;
            calculator._eri.clear();
            if (auto nuclear_repulsion = calculator.recompute_nuclear_repulsion(); !nuclear_repulsion)
                return std::unexpected("DFT geometry preparation failed: " + nuclear_repulsion.error());

            PreparedSystem prepared;
            prepared.shell_pairs = build_shellpairs(calculator._shells);

            if (auto res = HartreeFock::SCF::compute_working_one_electron(calculator, prepared.shell_pairs); !res)
                return std::unexpected(res.error());

            if (auto grids = build_prepared_grids(calculator, prepared); !grids)
                return std::unexpected(grids.error());

            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
            {
                auto pcm = HartreeFock::Solvation::build_pcm_state(calculator);
                if (!pcm)
                    return std::unexpected("DFT PCM setup failed: " + pcm.error());
                prepared.pcm = std::move(*pcm);
            }

            const Eigen::Index nbasis = static_cast<Eigen::Index>(calculator.working_nbasis());
            const bool can_reuse_alpha =
                preserve_previous_density &&
                previous_alpha_density.rows() == nbasis &&
                previous_alpha_density.cols() == nbasis;
            const bool can_reuse_beta =
                preserve_previous_density &&
                previous_beta_density.rows() == nbasis &&
                previous_beta_density.cols() == nbasis;

            if (can_reuse_alpha)
                calculator._info._scf.alpha.density = previous_alpha_density;
            if (calculator._scf._scf == HartreeFock::SCFType::UHF && can_reuse_beta)
                calculator._info._scf.beta.density = previous_beta_density;

            if (!can_reuse_alpha ||
                (calculator._scf._scf == HartreeFock::SCFType::UHF && !can_reuse_beta))
            {
                if (auto res = initialize_ks_guess(calculator); !res)
                    return std::unexpected(res.error());
            }

            return prepared;
        }

        // Rebuild Lebedev/Becke quadrature and AO values without disturbing the SCF
        // wavefunction — required for analytic gradients after KS convergence.
        std::expected<PreparedSystem, std::string> prepare_quadrature_for_calculator(
            HartreeFock::Calculator &calculator)
        {
            PreparedSystem prepared;
            prepared.shell_pairs = build_shellpairs(calculator._shells);
            if (auto grids = build_prepared_grids(calculator, prepared); !grids)
                return std::unexpected(grids.error());

            if (calculator._solvation._model != HartreeFock::SolvationModel::None)
            {
                auto pcm = HartreeFock::Solvation::build_pcm_state(calculator);
                if (!pcm)
                    return std::unexpected("DFT PCM setup failed: " + pcm.error());
                prepared.pcm = std::move(*pcm);
            }

            return prepared;
        }

        std::expected<Result, std::string> run_single_point_current_geometry(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            bool preserve_previous_density)
        {
            // Geometry-derivative code paths call back into the driver many
            // times.  This helper rebuilds only geometry-dependent objects and
            // optionally seeds the next SCF with the density from the previous
            // nearby geometry for faster convergence.
            auto prepared = prepare_current_geometry(calculator, preserve_previous_density);
            if (!prepared)
                return std::unexpected(prepared.error());

            auto result = run_ks_scf_scaffold(
                calculator,
                *prepared,
                functionals.exchange,
                functionals.correlation);
            if (!result)
                return result;

            if (auto correction = apply_post_ks_double_hybrid_correction(
                    calculator,
                    prepared->shell_pairs,
                    functionals,
                    *result);
                !correction)
            {
                return std::unexpected(correction.error());
            }

            return result;
        }

        // One converged geometry, one PT2 amplitude snapshot. Returns rows in
        // the current working frame; only the standalone gradient caller rotates.
        std::expected<Eigen::MatrixXd, std::string> compute_analytic_dh_gradient(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            const HartreeFock::Correlation::RMP2Result &pt2_result)
        {
            // Default options: matrix-free GMRES. The dense backend is a test oracle only.
            const Gradient::DHZVectorOptions z_options;
            auto zvector = build_dh_eq41_response_and_solve_zvector(
                calculator, prepared, functionals.exchange, functionals.correlation,
                functionals.implemented_exact_exchange_coefficient,
                pt2_result, functionals.perturbative_correlation_coefficient, z_options);
            if (!zvector)
                return std::unexpected("DFT double-hybrid Z-vector construction failed: " + zvector.error());
            auto derivatives = build_dh_eq33_derivative_integrals(calculator);
            if (!derivatives)
                return std::unexpected("DFT double-hybrid derivative-integral construction failed: " + derivatives.error());
            const auto ao_hessian = evaluate_ao_hessian_on_grid(
                calculator._shells, prepared.molecular_grid);
            if (!ao_hessian)
                return std::unexpected("DFT double-hybrid XC-II AO Hessian construction failed: " + ao_hessian.error());
            const Gradient::DHEq33XCFixedDensityInputs xc_inputs{
                &calculator._molecule, &calculator._shells, &prepared.molecular_grid,
                &prepared.dense_ao(), &*ao_hessian, calculator._info._scf.alpha.density,
                &functionals.exchange, &functionals.correlation};
            const auto workspace = std::make_shared<const Gradient::DHGradientGeometryWorkspace>(
                Gradient::DHGradientGeometryWorkspace{{}, std::move(*derivatives)});
            const Gradient::DHGradientDriverInputs contract_inputs{
                &pt2_result, functionals.perturbative_correlation_coefficient,
                pt2_result.mo_coeff, pt2_result.mo_energy, workspace,
                zvector->response_operator, zvector->z_ai, xc_inputs};
            const auto contract = Gradient::build_dh_gradient_driver_contract(contract_inputs,
                std::move(static_cast<Gradient::DHStationaryProducts &>(*zvector)));
            if (!contract)
                return std::unexpected("DFT double-hybrid gradient contract failed: " + contract.error());
            const auto contract_action = Gradient::apply_dh_eq27_hessian(
                zvector->z_ai, pt2_result.mo_coeff.leftCols(pt2_result.n_occ),
                pt2_result.mo_coeff.rightCols(pt2_result.n_virt), pt2_result.mo_energy,
                zvector->response_operator);
            if (!contract_action) return std::unexpected(contract_action.error());
            const double contract_residual = (contract_action->total_ai +
                contract->lagrangian_rhs.total_ai).cwiseAbs().maxCoeff();
            if (!std::isfinite(contract_residual) || contract_residual > 1e-9)
                return std::unexpected("DH contract Z residual failure.");
            const auto pt2_correction = Gradient::build_dh_eq33_pt2_correction_gradient(*contract);
            if (!pt2_correction)
                return std::unexpected("DFT double-hybrid Eq. 33 correction assembly failed: " + pt2_correction.error());
            auto ks_gradient = compute_analytic_ks_gradient(calculator, prepared, functionals);
            if (!ks_gradient)
                return std::unexpected("DFT double-hybrid KS gradient failed: " + ks_gradient.error());
            if (ks_gradient->rows() != pt2_correction->total.rows() ||
                ks_gradient->cols() != 3 || pt2_correction->total.cols() != 3 ||
                !ks_gradient->allFinite() || !pt2_correction->total.allFinite())
                return std::unexpected("DFT double-hybrid gradient has invalid dimensions or values.");
            return Eigen::MatrixXd(*ks_gradient + pt2_correction->total);
        }

        // UKS counterpart of compute_analytic_dh_gradient: KS gradient plus the
        // UMP2 correction, both in the current working frame. Returns the whole
        // result because the validation sidecar reads its pieces.
        std::expected<UDHGradientResult, std::string> compute_analytic_udh_gradient(
            HartreeFock::Calculator &calculator,
            PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            const HartreeFock::Correlation::UMP2Result &pt2)
        {
            auto correction = build_udh_gradient_correction(calculator, prepared, functionals.exchange,
                functionals.correlation, pt2, functionals.perturbative_correlation_coefficient);
            if (!correction) return std::unexpected(correction.error());
            auto ks = compute_analytic_ks_gradient(calculator, prepared, functionals);
            if (!ks) return std::unexpected(ks.error());
            if (ks->rows() != correction->correction.rows() || ks->cols() != 3 || !ks->allFinite())
                return std::unexpected("UDH driver: invalid KS/correction result shape");
            correction->ks = *ks;
            correction->total = *ks + correction->correction;
            return correction;
        }

        // Optimizers read current_total_energy() after this callback. Keep the
        // scaled PT2 energy and its full derivative at exactly the same geometry.
        // No C, epsilon, amplitudes, Z or derivative arrays survive a displacement.
        std::expected<Eigen::Matrix3d, std::string> compute_ks_polarizability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals);

        // `properties` non-null: also the IR/Raman property vector of this
        // SCF (Freq::vibrational_properties: the dipole, plus the CPKS α when
        // `raman`), left empty for a double hybrid, whose dipole needs the PT2
        // relaxed density (docs/IR_RAMAN_SPECTRA.md).
        std::expected<Eigen::MatrixXd, std::string> run_analytic_gradient_current_geometry(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            Eigen::VectorXd *properties = nullptr)
        {
            auto prepared = prepare_current_geometry(calculator, true);
            if (!prepared)
                return std::unexpected(prepared.error());
            auto result = run_ks_scf_scaffold(
                calculator, *prepared, functionals.exchange, functionals.correlation);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return std::unexpected("KS-SCF did not converge during analytic gradient evaluation");

            if (functionals.has_double_hybrid_pt2 &&
                calculator._scf._scf == HartreeFock::SCFType::UHF)
            {
                HartreeFock::Correlation::UMP2Result pt2;
                if (auto applied = apply_post_ks_double_hybrid_correction(
                        calculator, prepared->shell_pairs, functionals, *result, nullptr, &pt2);
                    !applied)
                    return std::unexpected(applied.error());
                auto udh = compute_analytic_udh_gradient(calculator, *prepared, functionals, pt2);
                if (!udh)
                    return std::unexpected(udh.error());
                calculator._gradient = udh->total;
                return udh->total;
            }

            HartreeFock::Correlation::RMP2Result pt2_result;
            if (auto correction = apply_post_ks_double_hybrid_correction(
                    calculator, prepared->shell_pairs, functionals, *result,
                    functionals.has_double_hybrid_pt2 ? &pt2_result : nullptr);
                !correction)
                return std::unexpected(correction.error());

            auto gradient = functionals.has_double_hybrid_pt2
                ? compute_analytic_dh_gradient(calculator, *prepared, functionals, pt2_result)
                : compute_analytic_ks_gradient(calculator, *prepared, functionals);
            if (!gradient)
                return std::unexpected(gradient.error());
            calculator._gradient = *gradient;
            if (properties && !functionals.has_double_hybrid_pt2)
            {
                const std::function<std::expected<Eigen::Matrix3d, std::string>()> alpha = [&]
                { return compute_ks_polarizability(calculator, *prepared, functionals); };
                auto p = HartreeFock::Freq::vibrational_properties(
                    calculator, calculator._output._raman ? &alpha : nullptr);
                if (!p)
                    return std::unexpected(p.error());
                *properties = std::move(*p);
            }
            return gradient;
        }

        // Lowest eigenpair of a stability operator by matrix-free Davidson.
        // Several roots: a symmetry-breaking mode is reached only from start
        // vectors that touch it, and the lowest few orbital-gap sectors do.
        std::expected<std::pair<double, Eigen::VectorXd>, std::string> lowest_hessian_root(
            const std::string &tag, int dim, const Eigen::VectorXd &diagonal,
            const std::function<Eigen::VectorXd(const Eigen::VectorXd &)> &h_op)
        {
            const int nroots = std::min(4, dim);
            int products = 0;
            const auto t0 = std::chrono::steady_clock::now();
            const auto counted = [&](const Eigen::VectorXd &x)
            {
                ++products;
                return h_op(x);
            };
            auto eig = davidson_lowest_eigenpairs(dim, nroots, diagonal, counted, 1e-4, 100,
                                                  std::min(dim, 20 * nroots));
            if (!eig)
                return std::unexpected(eig.error());
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Stability :",
                std::format("{} Davidson: {} iterations, {} Hessian products, {:.2f} s ({:.3f} s per product)",
                            tag, eig->iterations, products, seconds, products ? seconds / products : 0.0));
            if (!eig->converged)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Stability :",
                                             tag + " Davidson did not reach 1e-4; reporting its lowest estimate");
            Eigen::Index k = 0;
            eig->eigenvalues.minCoeff(&k);
            return std::pair<double, Eigen::VectorXd>{eig->eigenvalues(k), eig->eigenvectors.col(k)};
        }

        // The spin-conserving KS orbital Hessian (A + B) at the converged
        // reference, on packed rotations [alpha (a*n_alpha + i) | beta]. A UKS
        // reference uses its own spins; an RKS one is the same operator at the
        // closed-shell point (C_a = C_b, P_a = P_b = P/2) with polarized libxc
        // handles, which this object owns behind stable pointers. The one
        // construction behind KS stability (both references) and the KS
        // polarizability (CPKS). `op` is empty when there are no rotations.
        struct SpinConservingKsHessian
        {
            std::unique_ptr<DFT::XC::Functional> x_pol, c_pol; // RKS only
            std::function<Eigen::VectorXd(const Eigen::VectorXd &)> op;
            DFT::Driver::UksBatchOp op_batch;    // the same (A + B) on every column at once
            DFT::Driver::UksPairOp pair;         // ((A + B) X, (A − B) Y) in one pass, dynamic α
            int n_alpha = 0, n_beta = 0, nva = 0, nvb = 0;
            Eigen::VectorXd diagonal; // orbital-energy differences, the preconditioner
        };

        std::expected<SpinConservingKsHessian, std::string> build_spin_conserving_ks_hessian(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals)
        {
            const auto &scf = calculator._info._scf;
            const bool restricted = calculator._scf._scf != HartreeFock::SCFType::UHF;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            if (restricted && n_electrons % 2 != 0)
                return std::unexpected("closed-shell reference required.");
            SpinConservingKsHessian h;
            h.n_alpha = (n_electrons + n_unpaired) / 2;
            h.n_beta = (n_electrons - n_unpaired) / 2;
            if (h.n_alpha <= 0 || h.n_beta < 0)
                return std::unexpected("needs at least one alpha electron.");
            const auto &Ca = scf.alpha.mo_coefficients;
            const auto &Cb = restricted ? scf.alpha.mo_coefficients : scf.beta.mo_coefficients;
            const auto &ea = scf.alpha.mo_energies;
            const auto &eb = restricted ? scf.alpha.mo_energies : scf.beta.mo_energies;
            h.nva = static_cast<int>(Ca.cols()) - h.n_alpha;
            h.nvb = static_cast<int>(Cb.cols()) - h.n_beta;
            if (h.nva * h.n_alpha + h.nvb * h.n_beta == 0)
                return h;

            auto xc_grid = evaluate_current_density_and_xc(
                calculator, prepared, functionals.exchange, functionals.correlation);
            if (!xc_grid)
                return std::unexpected("XC evaluation failed: " + xc_grid.error());

            DFT::Driver::UksOrbitalHessianInputs h_in;
            if (restricted)
            {
                // The polarized kernel needs polarized libxc handles (as RKS TDDFT).
                auto x_pol = DFT::XC::Functional::create(calculator._dft._exchange_id, DFT::XC::Spin::Polarized);
                auto c_pol = DFT::XC::Functional::create(calculator._dft._correlation_id, DFT::XC::Spin::Polarized);
                if (!x_pol || !c_pol)
                    return std::unexpected("polarized functional initialization failed: " +
                                           (x_pol ? c_pol.error() : x_pol.error()));
                h.x_pol = std::make_unique<DFT::XC::Functional>(std::move(*x_pol));
                h.c_pol = std::make_unique<DFT::XC::Functional>(std::move(*c_pol));
                h_in.alpha_density = 0.5 * scf.alpha.density; // RKS stores the total density
                h_in.beta_density = h_in.alpha_density;
                h_in.x_functional = h.x_pol.get();
                h_in.c_functional = h.c_pol.get();
            }
            else
            {
                h_in.alpha_density = scf.alpha.density;
                h_in.beta_density = scf.beta.density;
                h_in.x_functional = &functionals.exchange;
                h_in.c_functional = &functionals.correlation;
            }
            h_in.basis = &calculator._shells;
            h_in.ri = calculator._scf._ri_jk ? &calculator : nullptr;
            h_in.shell_pairs = &prepared.shell_pairs;
            h_in.molecular_grid = &prepared.molecular_grid;
            h_in.ao_grid = &prepared.dense_ao();
            h_in.Ca_occ = Ca.leftCols(h.n_alpha);
            h_in.Ca_virt = Ca.rightCols(h.nva);
            h_in.Cb_occ = Cb.leftCols(h.n_beta);
            h_in.Cb_virt = Cb.rightCols(h.nvb);
            h_in.eps_a = ea;
            h_in.eps_b = eb;
            h_in.engine = calculator._integral._engine;
            h_in.tol_eri = calculator._integral._tol_eri;
            h_in.sym_ops = calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr;
            h_in.full_range_exchange_coefficient = xc_grid->full_range_exchange_coefficient;
            h_in.short_range_exchange_coefficient = xc_grid->short_range_exchange_coefficient;
            h_in.range_separation_omega = xc_grid->range_separation_omega;
            // One prepared kernel behind every form.
            auto pair = DFT::Driver::build_uks_orbital_hessian_pair_op(h_in);
            if (!pair)
                return std::unexpected(pair.error());
            h.pair = std::move(*pair);
            h.op_batch = [pair = h.pair](const Eigen::MatrixXd &X) { return pair(X, Eigen::MatrixXd(X.rows(), 0)).first; };
            h.op = [batch = h.op_batch](const Eigen::VectorXd &x) -> Eigen::VectorXd
            { return batch(Eigen::MatrixXd(x)).col(0); };
            h.diagonal.resize(h.nva * h.n_alpha + h.nvb * h.n_beta);
            h.diagonal << DFT::Driver::orbital_energy_difference_diagonal(ea, h.n_alpha),
                DFT::Driver::orbital_energy_difference_diagonal(eb, h.n_beta);
            return h;
        }

        // Static KS polarizability by CPKS (docs/IR_RAMAN_SPECTRA.md step 3): the
        // same assembly as the SCF path (Properties::polarizability_from_response)
        // with the spin-conserving KS (A + B), solved by GMRES. The operator has
        // the HF orbital Hessian's convention (first-order Fock = A U), so
        // A U = -(D_l)_vo here too. RKS solves the stacked system with equal
        // right-hand sides, so U^alpha = U^beta.
        std::expected<Eigen::Matrix3d, std::string> compute_ks_polarizability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals)
        {
            auto h = build_spin_conserving_ks_hessian(calculator, prepared, functionals);
            if (!h)
                return std::unexpected("KS response: " + h.error());
            if (!h->op)
                return std::unexpected("no occupied-virtual rotations.");
            // Stacked α/β even for RKS (equal right-hand sides). Every
            // action covers all field directions: one XC grid pass and one
            // integral pass per kernel (ANALYTIC_HESSIAN step 4).
            const auto finite = [](Eigen::MatrixXd Y) -> std::expected<Eigen::MatrixXd, std::string>
            {
                if (!Y.allFinite())
                    return std::unexpected("KS orbital Hessian action failed");
                return Y;
            };
            HartreeFock::Properties::ResponsePair pair;
            pair.plus = [op = h->op_batch, finite](const Eigen::MatrixXd &X) { return finite(op(X)); };
            pair.paired = [op = h->pair](const Eigen::MatrixXd &Xp, const Eigen::MatrixXd &Xm)
                -> std::expected<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>, std::string>
            {
                auto Y = op(Xp, Xm);
                if (!Y.first.allFinite() || !Y.second.allFinite())
                    return std::unexpected("KS orbital Hessian action failed");
                return Y;
            };
            pair.diagonal = h->diagonal;
            pair.n_occ_a = h->n_alpha, pair.n_virt_a = h->nva, pair.n_occ_b = h->n_beta, pair.n_virt_b = h->nvb;
            const double omega = HartreeFock::Properties::laser_frequency(calculator);
            return HartreeFock::Properties::polarizability_from_response(
                calculator, prepared.shell_pairs,
                omega > 0.0 ? HartreeFock::Properties::frequency_response_solver(pair, omega)
                            : HartreeFock::Properties::static_response_solver(pair));
        }

        // UKS internal (spin-conserving) stability: lowest eigenvalue of the UKS
        // orbital Hessian (A + B), the operator UKS SOSCF uses, by Davidson.
        // Same convention as the UHF analysis (SCF::analyze_uhf_stability).
        std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_uks_stability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            double tol = 1e-5)
        {
            const auto &scf = calculator._info._scf;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            const int n_alpha = (n_electrons + n_unpaired) / 2;
            const int n_beta = (n_electrons - n_unpaired) / 2;
            const int nmo_a = static_cast<int>(scf.alpha.mo_coefficients.cols());
            const int nmo_b = static_cast<int>(scf.beta.mo_coefficients.cols());
            const int nva = nmo_a - n_alpha, nvb = nmo_b - n_beta;
            if (n_alpha <= 0 || n_beta < 0)
                return std::unexpected("UKS stability: needs at least one alpha electron.");
            if (nva * n_alpha + nvb * n_beta == 0)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                             "No occupied-virtual rotations; nothing to analyze.");
                return HartreeFock::SCF::StabilityReport{};
            }

            auto h = build_spin_conserving_ks_hessian(calculator, prepared, functionals);
            if (!h)
                return std::unexpected("UKS stability: " + h.error());
            const auto &h_op = h->op;
            const int nova = nva * n_alpha, novb = nvb * n_beta;
            const Eigen::VectorXd &diagonal = h->diagonal;
            auto root = lowest_hessian_root("UKS", nova + novb, diagonal, h_op);
            if (!root)
                return std::unexpected("UKS stability: " + root.error());
            const auto &[lambda, v] = *root;
            HartreeFock::SCF::StabilityChannel ch;
            ch.label = "UKS -> UKS (spin-conserving, internal)";
            ch.lowest_eigenvalue = lambda;
            ch.is_unstable = ch.lowest_eigenvalue < -tol;
            ch.lowest_mode = Eigen::Map<const Eigen::MatrixXd>(v.head(nova).data(), n_alpha, nva).transpose();
            ch.lowest_mode_beta = Eigen::Map<const Eigen::MatrixXd>(v.tail(novb).data(), n_beta, nvb).transpose();
            HartreeFock::SCF::StabilityReport report;
            report.any_unstable = ch.is_unstable;
            report.channels.push_back(std::move(ch));
            return report;
        }

        // RKS stability, both channels from the UKS operator at the closed-shell
        // reference (C_a = C_b = C, P_a = P_b = P/2): on [k, k] its alpha block is
        // the singlet A + B (RKS -> RKS), on [k, -k] the triplet A + B (RKS -> UKS),
        // in the HF analysis's convention (SCF::analyze_rhf_stability).
        std::expected<HartreeFock::SCF::StabilityReport, std::string> analyze_rks_stability(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals,
            double tol = 1e-5)
        {
            const auto &scf = calculator._info._scf;
            const int n_electrons = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            const int nocc = n_electrons / 2;
            const int nvirt = static_cast<int>(scf.alpha.mo_coefficients.cols()) - nocc;
            if (n_electrons % 2 != 0 || nocc <= 0)
                return std::unexpected("RKS stability: closed-shell reference required.");
            if (nvirt <= 0)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                             "No occupied-virtual rotations; nothing to analyze.");
                return HartreeFock::SCF::StabilityReport{};
            }

            auto uks_op = build_spin_conserving_ks_hessian(calculator, prepared, functionals);
            if (!uks_op)
                return std::unexpected("RKS stability: " + uks_op.error());
            const int nov = nocc * nvirt;
            const Eigen::VectorXd diagonal = DFT::Driver::orbital_energy_difference_diagonal(scf.alpha.mo_energies, nocc);
            HartreeFock::SCF::StabilityReport report;
            for (const double beta_sign : {1.0, -1.0})
            {
                const auto channel_op = [&](const Eigen::VectorXd &x)
                {
                    Eigen::VectorXd xx(2 * nov);
                    xx << x, beta_sign * x;
                    return Eigen::VectorXd(uks_op->op(xx).head(nov));
                };
                const bool singlet = beta_sign > 0.0;
                auto root = lowest_hessian_root(singlet ? "RKS singlet" : "RKS triplet", nov, diagonal, channel_op);
                if (!root)
                    return std::unexpected("RKS stability: " + root.error());
                HartreeFock::SCF::StabilityChannel ch;
                // "RKS -> UKS" selects the triplet follow in run_initial_single_point.
                ch.label = singlet ? "RKS -> RKS (real, internal)" : "RKS -> UKS (triplet, external)";
                ch.lowest_eigenvalue = root->first;
                ch.is_unstable = ch.lowest_eigenvalue < -tol;
                ch.lowest_mode = Eigen::Map<const Eigen::MatrixXd>(root->second.data(), nocc, nvirt).transpose();
                report.any_unstable = report.any_unstable || ch.is_unstable;
                report.channels.push_back(std::move(ch));
            }
            return report;
        }

        void log_stability_report(const HartreeFock::SCF::StabilityReport &report)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                         "Wavefunction stability analysis:");
            for (const auto &ch : report.channels)
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "Stability :",
                    std::format("  {:<48}  λ_min = {:+.6e}  [{}]", ch.label, ch.lowest_eigenvalue,
                                ch.is_unstable ? "UNSTABLE" : "stable"));
        }

        std::expected<Result, std::string> run_initial_single_point(
            HartreeFock::Calculator &calculator,
            const Options &options,
            InitializedFunctionals &functionals)
        {
            auto prepared = prepare(calculator, options);
            if (!prepared)
                return std::unexpected(prepared.error());

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Driver :",
                "Preparation complete; entering KS-SCF");
            HartreeFock::SCF::warn_open_shell_hcore_guess(calculator);

            auto result = run_ks_scf_scaffold(
                calculator,
                *prepared,
                functionals.exchange,
                functionals.correlation);
            if (!result)
                return result;

            if (calculator._scf._stability_check && result->converged)
            {
                const auto analyze = [&]
                {
                    return calculator._scf._scf == HartreeFock::SCFType::UHF
                               ? analyze_uks_stability(calculator, *prepared, functionals)
                               : analyze_rks_stability(calculator, *prepared, functionals);
                };
                auto report = analyze();
                if (!report)
                    return std::unexpected(report.error());
                log_stability_report(*report);
                if (report->any_unstable && calculator._scf._stability_follow)
                {
                    // Follow the most negative channel once, as HF does: rotate (or,
                    // for RKS -> UKS, promote to UKS), re-converge, re-check.
                    const auto &ch = *std::min_element(
                        report->channels.begin(), report->channels.end(),
                        [](const auto &x, const auto &y) { return x.lowest_eigenvalue < y.lowest_eigenvalue; });
                    auto moved = ch.label.find("RKS -> UKS") != std::string::npos
                                     ? HartreeFock::SCF::promote_rhf_to_uhf_along_triplet_mode(calculator, ch)
                                     : HartreeFock::SCF::rotate_along_internal_mode(calculator, ch);
                    if (!moved)
                        return std::unexpected("KS stability follow: " + moved.error());
                    if (ch.label.find("RKS -> UKS") != std::string::npos)
                    {
                        // Now UKS for the rest of the run: polarized handles, and the
                        // workflow re-validated for a UKS reference.
                        auto polarized = initialize_functionals(calculator);
                        if (!polarized)
                            return std::unexpected("KS stability follow: " + polarized.error());
                        functionals = std::move(*polarized);
                        if (auto ok = validate_workflow_support(calculator, functionals, options); !ok)
                            return std::unexpected("after the RKS -> UKS stability follow: " + ok.error());
                    }
                    result = run_ks_scf_scaffold(calculator, *prepared, functionals.exchange,
                                                 functionals.correlation);
                    if (!result)
                        return result;
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info, "Stability :",
                        std::format("Re-converged after follow: E = {:.10f} Eh", result->total_energy));
                    if (result->converged)
                    {
                        if (auto again = analyze(); again)
                            log_stability_report(*again);
                    }
                }
                else if (report->any_unstable)
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning, "Stability :",
                        "Wavefunction is unstable. Set 'stability_follow true' to follow the lowest mode.");
            }

            if (calculator._output._polarizability && result->converged)
                HartreeFock::Properties::log_polarizability(
                    calculator, compute_ks_polarizability(calculator, *prepared, functionals), "KS (CPKS)");

            if (auto correction = apply_post_ks_double_hybrid_correction(
                    calculator,
                    prepared->shell_pairs,
                    functionals,
                    *result);
                !correction)
            {
                return std::unexpected(correction.error());
            }

            if ((calculator._dft._save_checkpoint || options.save_checkpoint) && result->converged)
            {
                if (auto save = HartreeFock::Checkpoint::save(calculator, calculator._checkpoint_path); !save)
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning,
                        "DFT Checkpoint :",
                        std::format("Save failed: {}", save.error()));
            }

            return result;
        }

        Eigen::VectorXd flatten_gradient_atom_major(const Eigen::Ref<const Eigen::MatrixXd> &gradient)
        {
            Eigen::VectorXd flattened(gradient.rows() * gradient.cols());
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
                for (Eigen::Index axis = 0; axis < gradient.cols(); ++axis)
                    flattened(atom * gradient.cols() + axis) = gradient(atom, axis);
            return flattened;
        }

        std::expected<Eigen::MatrixXd, std::string> compute_numeric_gradient(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals,
            double step_bohr = NUMERICAL_GRADIENT_STEP_BOHR)
        {
            if (step_bohr <= 0.0)
                return std::unexpected("DFT numerical gradient step must be positive");

            const Eigen::MatrixXd reference_geometry = calculator._molecule._standard;
            const bool reference_symmetry = calculator._molecule._symmetry;
            const std::string reference_point_group = calculator._molecule._point_group;
            const std::size_t natoms = calculator._molecule.natoms;
            Eigen::MatrixXd gradient = Eigen::MatrixXd::Zero(
                static_cast<Eigen::Index>(natoms),
                3);

            auto energy_at = [&](const Eigen::MatrixXd &geometry) -> std::expected<double, std::string>
            {
                // Each displaced-point energy is a full DFT single-point at a
                // new geometry.  Silence the nested SCF logging so the user sees
                // the final derivative report rather than dozens of inner traces.
                calculator._molecule.set_standard_from_bohr(geometry);
                HartreeFock::Logger::ScopedSilence silence;
                auto result = run_single_point_current_geometry(
                    calculator,
                    functionals,
                    true);
                if (!result)
                    return std::unexpected(result.error());
                return result->total_energy;
            };

            for (std::size_t atom = 0; atom < natoms; ++atom)
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    Eigen::MatrixXd geometry_plus = reference_geometry;
                    Eigen::MatrixXd geometry_minus = reference_geometry;
                    geometry_plus(static_cast<Eigen::Index>(atom), axis) += step_bohr;
                    geometry_minus(static_cast<Eigen::Index>(atom), axis) -= step_bohr;

                    auto energy_plus = energy_at(geometry_plus);
                    if (!energy_plus)
                        return std::unexpected("DFT +h energy evaluation failed: " + energy_plus.error());

                    auto energy_minus = energy_at(geometry_minus);
                    if (!energy_minus)
                        return std::unexpected("DFT -h energy evaluation failed: " + energy_minus.error());

                    gradient(static_cast<Eigen::Index>(atom), axis) =
                        (*energy_plus - *energy_minus) / (2.0 * step_bohr);
                }
            }

            calculator._molecule.set_standard_from_bohr(reference_geometry);
            {
                HartreeFock::Logger::ScopedSilence silence;
                auto reference = run_single_point_current_geometry(
                    calculator,
                    functionals,
                    true);
                if (!reference)
                    return std::unexpected("DFT reference energy restoration failed: " + reference.error());
            }

            calculator._molecule._symmetry = reference_symmetry;
            calculator._molecule._point_group = reference_point_group;
            calculator.sync_coordinate_frames_from_standard();

            calculator._gradient = gradient;
            return gradient;
        }

        void print_gradient_report(const Eigen::Ref<const Eigen::MatrixXd> &gradient)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Nuclear Gradient (Ha/Bohr) :",
                "");
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format(
                        // This report is also consumed by the molecular
                        // finite-difference harness.  Eight decimal places
                        // quantize a Cartesian component at 1e-8 Ha/Bohr,
                        // which is too coarse for its 5e-8 Ha/Bohr
                        // acceptance criterion after component-wise
                        // subtraction.  Keep the human-readable fixed-point
                        // layout, but retain sufficient numerical precision
                        // for that machine consumer.
                        "  Atom {:3d}: {:20.12f}  {:20.12f}  {:20.12f}",
                        static_cast<int>(atom + 1),
                        gradient(atom, 0),
                        gradient(atom, 1),
                        gradient(atom, 2)));
            }

            const double gmax = gradient.cwiseAbs().maxCoeff();
            const double grms =
                std::sqrt(gradient.squaredNorm() / static_cast<double>(gradient.size()));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Gradient max|g| :",
                std::format("{:.6e} Ha/Bohr", gmax));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Gradient rms|g| :",
                std::format("{:.6e} Ha/Bohr", grms));
            HartreeFock::Logger::blank();
        }

        void print_gradient_component_report(
            const std::string &label,
            const Eigen::Ref<const Eigen::MatrixXd> &gradient)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Gradient Debug :",
                std::format("{} component (Ha/Bohr)", label));
            for (Eigen::Index atom = 0; atom < gradient.rows(); ++atom)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format(
                        "  Atom {:3d}: {:14.8f}  {:14.8f}  {:14.8f}",
                        static_cast<int>(atom + 1),
                        gradient(atom, 0),
                        gradient(atom, 1),
                        gradient(atom, 2)));
            }

            const double gmax = gradient.cwiseAbs().maxCoeff();
            const double grms =
                std::sqrt(gradient.squaredNorm() / static_cast<double>(gradient.size()));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Gradient Debug :",
                std::format("{} max|g| = {:.6e} Ha/Bohr", label, gmax));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Gradient Debug :",
                std::format("{} rms|g| = {:.6e} Ha/Bohr", label, grms));
            HartreeFock::Logger::blank();
        }

        Eigen::MatrixXd rotate_gradient_to_requested_frame_if_needed(
            HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &gradient_standard_frame,
            const Eigen::Ref<const Eigen::MatrixXd> &requested_frame_bohr)
        {
            if (!calculator._geometry._use_symm || !calculator._molecule._symmetry)
                return gradient_standard_frame;

            (void)requested_frame_bohr;
            return rotate_gradient_rows(
                gradient_standard_frame,
                calculator._molecule._symmetry_alignment_transform);
        }

        void store_frequency_result(
            HartreeFock::Calculator &calculator,
            const HartreeFock::Freq::HessianResult &freq_result)
        {
            calculator._hessian = freq_result.hessian;
            calculator._frequencies = freq_result.frequencies;
            calculator._normal_modes = freq_result.normal_modes;
            calculator._vibrational_symmetry = freq_result.mode_symmetry;
            calculator._zpe = freq_result.zpe;
            calculator._ir_intensities = freq_result.ir_intensities;
            calculator._raman_activities = freq_result.raman_activities;
            calculator._depolarization_ratios = freq_result.depolarization;
            calculator._raman_cross_sections = freq_result.raman_cross_sections;
        }

        void print_frequency_report(
            const HartreeFock::Calculator &calculator,
            const HartreeFock::Freq::HessianResult &freq_result)
        {
            HartreeFock::Logger::blank();
            const int n_vib = freq_result.n_vib;
            const int n_tr = static_cast<int>(calculator._molecule.natoms * 3) - n_vib;
            const std::string geo_label = freq_result.is_linear ? "linear" : "non-linear";

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Vibrational Frequencies :",
                "");
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                std::format(
                    "  Molecule: {} ({} T+R modes removed, {} vibrational modes)",
                    geo_label,
                    n_tr,
                    n_vib));
            const bool have_mode_symmetry =
                freq_result.mode_symmetry.size() == static_cast<std::size_t>(n_vib) &&
                !freq_result.mode_symmetry.empty();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                have_mode_symmetry
                    ? "  ─────────────────────────────────────────────────────"
                    : "  ──────────────────────────────────────────");
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                have_mode_symmetry
                    ? "    Mode    Symmetry    Frequency (cm⁻¹)"
                    : "    Mode    Frequency (cm⁻¹)");
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                have_mode_symmetry
                    ? "  ─────────────────────────────────────────────────────"
                    : "  ────────────────────────────────────────────");

            for (int i = 0; i < n_vib; ++i)
            {
                const double freq = freq_result.frequencies[i];
                if (freq < 0.0)
                {
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "",
                        have_mode_symmetry
                            ? std::format(
                                  "  {:6d}  {:10s}  {:14.2f}i  (imaginary)",
                                  i + 1,
                                  freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                                  -freq)
                            : std::format(
                                  "  {:6d}  {:14.2f}i  (imaginary)",
                                  i + 1,
                                  -freq));
                }
                else
                {
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Info,
                        "",
                        have_mode_symmetry
                            ? std::format(
                                  "  {:6d}  {:10s}  {:14.2f}",
                                  i + 1,
                                  freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                                  freq)
                            : std::format("  {:6d}  {:14.2f}", i + 1, freq));
                }
            }

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "",
                have_mode_symmetry
                    ? "  ─────────────────────────────────────────────────────"
                    : "  ────────────────────────────────────────────");

            if (freq_result.n_imaginary > 0)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning,
                    "Frequency :",
                    std::format(
                        "{} imaginary frequency(ies) — structure may be a saddle point",
                        freq_result.n_imaginary));
            }

            const double zpe_kcal = freq_result.zpe * HARTREE_TO_KCALMOL;
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Zero-point energy :",
                std::format("{:.6f} Eh  ({:.2f} kcal/mol)", freq_result.zpe, zpe_kcal));
            HartreeFock::Freq::log_vibrational_spectrum(freq_result);
            HartreeFock::Logger::blank();
        }

        std::expected<HartreeFock::Freq::HessianResult, std::string> run_frequency_analysis(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Frequency :",
                std::format(
                    "Computing numerical Hessian via analytic {} gradients (central differences, step = {:.4f} Bohr)",
                    functionals.has_double_hybrid_pt2 ? "double-hybrid" : "KS",
                    calculator._hessian_step));

            auto runner = [&](HartreeFock::Calculator &inner)
                -> std::expected<HartreeFock::Freq::DisplacedResult, std::string>
            {
                HartreeFock::Freq::DisplacedResult r;
                auto g = run_analytic_gradient_current_geometry(inner, functionals, &r.properties);
                if (!g)
                    return std::unexpected(g.error());
                r.gradient = std::move(*g);
                return r;
            };

            const Eigen::MatrixXd reference_geometry = calculator._molecule._standard;
            auto result = HartreeFock::Freq::compute_hessian(calculator, runner);
            calculator._molecule.set_standard_from_bohr(reference_geometry);
            calculator.sync_coordinate_frames_from_standard();
            if (!result)
                return std::unexpected(result.error());
            // compute_hessian rebuilds the reference wavefunction, energy and
            // gradient before returning.
            store_frequency_result(calculator, *result);
            print_frequency_report(calculator, *result);
            return result;
        }

        std::expected<Result, std::string> run_geometry_optimization(
            HartreeFock::Calculator &calculator,
            const InitializedFunctionals &functionals)
        {
            calculator.prepare_coordinates();
            calculator._molecule.set_standard_from_bohr(calculator._molecule._coordinates);

            if (!calculator._constraints.empty())
            {
                if (calculator._opt_coords != HartreeFock::OptCoords::Internal)
                {
                    return std::unexpected(
                        "Constrained optimization requires opt_coords internal");
                }
                if (calculator._geometry._type != HartreeFock::CoordType::ZMatrix)
                {
                    return std::unexpected(
                        "Constrained optimization requires coord_type zmatrix");
                }
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "Constraints :",
                    std::format("{} constraint(s) active", calculator._constraints.size()));
            }

            const bool use_internal_coordinates =
                calculator._opt_coords == HartreeFock::OptCoords::Internal;
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Geometry Optimization :",
                std::format("Starting {} optimizer with analytic {} gradients",
                    use_internal_coordinates ? "IC-BFGS" : "L-BFGS",
                    functionals.has_double_hybrid_pt2 ? "double-hybrid" : "KS"));
            HartreeFock::Logger::blank();

            auto gradient_runner = [&](HartreeFock::Calculator &inner) -> std::expected<Eigen::VectorXd, std::string>
            {
                auto gradient = run_analytic_gradient_current_geometry(inner, functionals);
                if (!gradient)
                    return std::unexpected(gradient.error());
                return flatten_gradient_atom_major(*gradient);
            };

            auto opt_result = use_internal_coordinates
                                  ? HartreeFock::Opt::run_geomopt_ic(calculator, gradient_runner)
                                  : HartreeFock::Opt::run_geomopt(calculator, gradient_runner);
            if (!opt_result)
                return std::unexpected(opt_result.error());

            HartreeFock::Logger::blank();
            HartreeFock::Logger::logging(
                opt_result->converged ? HartreeFock::LogLevel::Info : HartreeFock::LogLevel::Warning,
                "Geometry Optimization :",
                opt_result->converged
                    ? std::format("Converged in {} steps", opt_result->iterations)
                    : std::format("Did NOT converge after {} steps", opt_result->iterations));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Final Energy :",
                std::format("{:.10f} Eh", opt_result->energy));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Final max|g| :",
                std::format("{:.6e} Ha/Bohr", opt_result->grad_max));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Optimized Geometry (Angstrom) :",
                "");
            for (std::size_t atom = 0; atom < calculator._molecule.natoms; ++atom)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info,
                    "",
                    std::format(
                        "  Atom {:3d}:  {:14d}  {:14.8f}  {:14.8f}  {:14.8f}",
                        static_cast<int>(atom + 1),
                        static_cast<int>(calculator._molecule.atomic_numbers[atom]),
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 0) * BOHR_TO_ANGSTROM,
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 1) * BOHR_TO_ANGSTROM,
                        opt_result->final_coords(static_cast<Eigen::Index>(atom), 2) * BOHR_TO_ANGSTROM));
            }
            HartreeFock::Logger::blank();

            // The optimizer's last SCF is at the optimized geometry and set
            // these on the calculator (as the results JSON already assumes).
            return Result{
                .total_energy = opt_result->energy,
                .xc_energy = 0.0,
                .integrated_electrons = 0.0,
                .solvation_energy = calculator._solvation_energy,
                .dispersion_energy = calculator._dispersion_energy,
                .converged = opt_result->converged};
        }

    } // namespace

    // Moved out of the anonymous namespace above (F3.1,
    // docs/DFT_ANALYTIC_FXC_HESSIAN.md) so F3's own Hessian-vector-
    // product verification can call the FD-kernel oracle directly from a
    // standalone test binary. Declared in driver.h; bodies unchanged from
    // their original internal-linkage form.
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

        for (int source = 0; source < nspaces; ++source)
        {
            const ResponseExcitationSpace &source_space = spaces[static_cast<std::size_t>(source)];
            for (int j = 0; j < source_space.n_occ; ++j)
                for (int b = 0; b < source_space.n_virt; ++b)
                {
                    const Eigen::MatrixXd delta_density =
                        transition_density_matrix(source_space.C_occ.col(j), source_space.C_virt.col(b));
                    auto response = (source == 0) ? kernel->apply(delta_density, zero)
                                                  : kernel->apply(zero, delta_density);
                    if (!response)
                        return std::unexpected("TDDFT XC kernel: " + response.error());
                    const Eigen::MatrixXd &delta_v_alpha = response->first;
                    const Eigen::MatrixXd &delta_v_beta = response->second;

                    const int source_column = source_space.flat_index(j, b);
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
        }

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

    namespace
    {
        // VV10 on its own grid for the total Cartesian density: the energy
        // into the XC totals and the GGA-shaped potential matrix (same for
        // both spins) into xc.nlc_matrix. Under MPI (sliced) each rank takes
        // its slice of the VV10 outer points, so the existing energy and
        // matrix reductions sum the slices; every rank needs the density on
        // the whole VV10 grid for the inner sum.
        std::expected<void, std::string> add_vv10(
            const PreparedSystem &prepared, const Eigen::MatrixXd &total_density, bool sliced, XCGridEvaluation &xc)
        {
            if (!prepared.vv10)
                return {};
            const auto &vv = *prepared.vv10;
            auto density = evaluate_density_on_grid(vv.ao, total_density);
            if (!density)
                return std::unexpected("VV10 density: " + density.error());
            const Eigen::Index n = vv.grid.points.rows();
            const auto [lo, hi] = sliced ? mpi_grid_slice(n) : std::pair<Eigen::Index, Eigen::Index>{0, n};
            auto nlc = evaluate_vv10(vv.grid, density->total, vv.b, vv.C, lo, hi);
            if (!nlc)
                return std::unexpected(nlc.error());
            XCGridEvaluation shaped;
            shaped.density = std::move(*density);
            shaped.vrho = nlc->vrho;
            shaped.vsigma = nlc->vsigma;
            shaped.vtau.resize(n, 0);
            auto matrix = assemble_xc_matrix(vv.grid, vv.ao, shaped, lo, hi);
            if (!matrix)
                return std::unexpected("VV10 matrix: " + matrix.error());
            xc.nlc_matrix = std::move(matrix->alpha);
            xc.nlc_energy = nlc->energy;
            xc.correlation_energy += nlc->energy;
            xc.total_energy += nlc->energy;
            return {};
        }
    } // namespace

    std::expected<XCGridEvaluation, std::string>
    evaluate_current_density_and_xc(
        const HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        Eigen::Index slice_begin,
        Eigen::Index slice_end)
    {
        if (prepared.ao_blocks.npoints() != prepared.molecular_grid.points.rows())
            return std::unexpected("AO grid and molecular grid point counts do not match");

        if (prepared.ao_blocks.nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
            return std::unexpected("AO grid basis dimension does not match the calculator basis");

        // The grid is Cartesian; the stored densities are in the working basis.
        const Eigen::Index nbasis = prepared.ao_blocks.nbasis();
        auto alpha_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.alpha.density);
        if (!alpha_lifted)
            return std::unexpected("alpha density: " + alpha_lifted.error());
        const Eigen::MatrixXd &alpha_density = *alpha_lifted;
        if (alpha_density.rows() != nbasis || alpha_density.cols() != nbasis)
            return std::unexpected("alpha density matrix is not initialized for the current basis size");

        if (calculator._scf._scf == HartreeFock::SCFType::UHF)
        {
            auto beta_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.beta.density);
            if (!beta_lifted)
                return std::unexpected("beta density: " + beta_lifted.error());
            const Eigen::MatrixXd &beta_density = *beta_lifted;
            if (beta_density.rows() != nbasis || beta_density.cols() != nbasis)
                return std::unexpected("beta density matrix is not initialized for the current basis size");

            auto xc = evaluate_xc_on_grid(
                prepared.molecular_grid,
                prepared.ao_blocks,
                alpha_density,
                beta_density,
                exchange_functional,
                correlation_functional,
                slice_begin,
                slice_end);
            if (!xc)
                return xc;
            if (auto nlc = add_vv10(prepared, alpha_density + beta_density, slice_end >= 0, *xc); !nlc)
                return std::unexpected(nlc.error());
            return xc;
        }

        auto xc = evaluate_xc_on_grid(
            prepared.molecular_grid,
            prepared.ao_blocks,
            alpha_density,
            exchange_functional,
            correlation_functional,
            slice_begin,
            slice_end);
        if (!xc)
            return xc;
        if (auto nlc = add_vv10(prepared, alpha_density, slice_end >= 0, *xc); !nlc)
            return std::unexpected(nlc.error());
        return xc;
    }

    namespace
    {

        std::expected<Eigen::MatrixXd, std::string> compute_analytic_ks_gradient(
            HartreeFock::Calculator &calculator,
            const PreparedSystem &prepared,
            const InitializedFunctionals &functionals)
        {
            auto xc_grid = evaluate_current_density_and_xc(
                calculator,
                prepared,
                functionals.exchange,
                functionals.correlation);
            if (!xc_grid)
                return std::unexpected("DFT analytic gradient: XC evaluation failed: " + xc_grid.error());

            const HartreeFock::Gradient::ExchangeGradientKernel exchange_kernel{
                .full_range_exchange_coefficient = xc_grid->full_range_exchange_coefficient,
                .short_range_exchange_coefficient = xc_grid->short_range_exchange_coefficient,
                .range_separation_omega = xc_grid->range_separation_omega};

            // Assemble the KS gradient as HF-like derivative terms plus the XC
            // grid derivative. Range separation only changes the exchange-kernel
            // metadata passed into the HF-like piece.
            const bool with_breakdown = dft_gradient_debug_enabled();
            auto wf_grad =
                calculator._scf._scf == HartreeFock::SCFType::UHF
                    ? HartreeFock::Gradient::compute_uks_gradient(calculator, prepared.shell_pairs, exchange_kernel, with_breakdown)
                    : HartreeFock::Gradient::compute_rks_gradient(calculator, prepared.shell_pairs, exchange_kernel, with_breakdown);
            if (!wf_grad)
                return std::unexpected("DFT Coulomb/exchange gradient failed: " + wf_grad.error());

            if (dft_gradient_debug_enabled())
            {
                if (const auto &breakdown = HartreeFock::Gradient::last_wavefunction_gradient_breakdown();
                    breakdown)
                {
                    print_gradient_component_report("HF-core+Pulay", breakdown->core_pulay);
                    print_gradient_component_report("HF-2e-Coulomb", breakdown->coulomb_two_electron);
                    print_gradient_component_report("HF-2e-Exchange-Full", breakdown->exchange_full_range);
                    print_gradient_component_report("HF-2e-Exchange-LR", breakdown->exchange_long_range_correction);
                    print_gradient_component_report("HF-2e-Exchange", breakdown->exchange_two_electron);
                    print_gradient_component_report("HF-2e", breakdown->two_electron);
                    print_gradient_component_report("HF-nuclear", breakdown->nuclear_repulsion);
                }
            }

            // The XC derivative runs on the Cartesian grid AOs: lift the stored
            // working-basis densities (identity in a Cartesian basis).
            auto P_alpha = HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                     calculator._info._scf.alpha.density);
            const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
            auto P_beta = uks ? HartreeFock::BasisFunctions::to_cartesian(calculator._shells,
                                                                          calculator._info._scf.beta.density)
                              : std::expected<Eigen::MatrixXd, std::string>(Eigen::MatrixXd());
            if (!P_alpha || !P_beta)
                return std::unexpected("DFT XC nuclear gradient: " +
                                       (P_alpha ? P_beta.error() : P_alpha.error()));
            auto xc_grad =
                uks ? DFT::Gradient::compute_xc_nuclear_gradient_uks(
                          calculator._molecule,
                          calculator._shells,
                          prepared.molecular_grid,
                          prepared.ao_blocks,
                          *xc_grid,
                          *P_alpha,
                          *P_beta)
                    : DFT::Gradient::compute_xc_nuclear_gradient_rks(
                          calculator._molecule,
                          calculator._shells,
                          prepared.molecular_grid,
                          prepared.ao_blocks,
                          *xc_grid,
                          *P_alpha);
            if (!xc_grad)
                return std::unexpected("DFT XC nuclear gradient failed: " + xc_grad.error());

            // VV10 (docs/META_GGA_SCOPE.md step 4) on its own grid, for the
            // total density: the ordinary XC nuclear gradient with the VV10
            // vrho / vsigma (basis-function motion, density at the moving
            // points, grid weights with dE/dw_i = rho_i (beta + F_i) =
            // rho_i (2 exc_i - beta)), plus the kernel's explicit dependence on
            // the point positions.
            if (prepared.vv10)
            {
                const auto &vv = *prepared.vv10;
                const Eigen::MatrixXd P_total = uks ? Eigen::MatrixXd(*P_alpha + *P_beta) : *P_alpha;
                auto density = evaluate_density_on_grid(vv.ao, P_total);
                if (!density)
                    return std::unexpected("VV10 gradient density: " + density.error());
                auto nlc = evaluate_vv10(vv.grid, density->total, vv.b, vv.C);
                if (!nlc)
                    return std::unexpected(nlc.error());
                const double beta = std::pow(3.0 / (vv.b * vv.b), 0.75) / 32.0;
                XCGridEvaluation shaped;
                shaped.density = *density;
                shaped.vrho = nlc->vrho;
                shaped.vsigma = nlc->vsigma;
                shaped.vtau.resize(vv.grid.points.rows(), 0);
                shaped.energy_density =
                    (density->total.rho.array() * (2.0 * nlc->exc.array() - beta)).matrix();
                // Points below the VV10 density threshold carry no VV10 energy.
                for (Eigen::Index p = 0; p < shaped.energy_density.size(); ++p)
                    if (density->total.rho(p) < 1e-8)
                        shaped.energy_density(p) = 0.0;
                auto basis_term = DFT::Gradient::compute_xc_nuclear_gradient_rks(
                    calculator._molecule, calculator._shells, vv.grid, vv.ao, shaped, P_total);
                if (!basis_term)
                    return std::unexpected("VV10 gradient: " + basis_term.error());
                auto coordinate_term = DFT::Gradient::compute_vv10_coordinate_gradient(
                    calculator._molecule, vv.grid, density->total, vv.b, vv.C);
                if (!coordinate_term)
                    return std::unexpected(coordinate_term.error());
                if (dft_gradient_debug_enabled())
                {
                    print_gradient_component_report("VV10-basis+weights", *basis_term);
                    print_gradient_component_report("VV10-coordinates", *coordinate_term);
                }
                *xc_grad += *basis_term + *coordinate_term;
            }

            if (dft_gradient_debug_enabled())
            {
                print_gradient_component_report("HF-like", *wf_grad);
                print_gradient_component_report("XC-grid", *xc_grad);
            }

            auto dispersion = DFT::Dispersion::compute(calculator);
            if (!dispersion)
                return std::unexpected(dispersion.error());
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("D3", dispersion->gradient);

            // C-PCM geometry response (docs/PCM_GEOMETRY.md step 4).
            auto pcm_grad = HartreeFock::Gradient::pcm_gradient(
                calculator, prepared.shell_pairs, prepared.pcm ? &*prepared.pcm : nullptr);
            if (!pcm_grad)
                return std::unexpected(pcm_grad.error());
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("PCM", *pcm_grad);

            calculator._gradient = *wf_grad + *xc_grad + dispersion->gradient + *pcm_grad;
            if (dft_gradient_debug_enabled())
                print_gradient_component_report("KS-total", calculator._gradient);

            return calculator._gradient;
        }

    } // namespace

    std::expected<KSPotentialMatrices, std::string>
    assemble_current_ks_potential(
        HartreeFock::Calculator &calculator,
        PreparedSystem &prepared,
        const XCGridEvaluation &xc_grid,
        Eigen::Index xc_point_begin,
        Eigen::Index xc_point_end)
    {
        if (prepared.ao_blocks.nbasis() != static_cast<Eigen::Index>(calculator._shells.nbasis()))
            return std::unexpected("AO grid basis dimension does not match the calculator basis");

        // No ERI tensor is built here any more: the J and K builds below are
        // memory-direct. calculator._eri stays in the Calculator because TDDFT
        // still needs the dense tensor for its AO->MO transform, but it is no
        // longer populated for the SCF loop.

        // MPI grid partition: assemble only this rank's XC point slice, then
        // reduce the nb^2 XC contribution HERE -- before J/K are built and
        // combined below. J/K are already MPI-reduced inside their own direct
        // builders, so reducing the whole KS potential later would double-count
        // them; reducing XC in isolation at the point of assembly avoids that.
        // xc_point_end < 0 (default) = whole grid, so the gradient/TDDFT callers
        // that pass no slice are byte-identical.
        auto xc_matrix = assemble_xc_matrix(
            prepared.molecular_grid,
            prepared.ao_blocks,
            xc_grid,
            xc_point_begin,
            xc_point_end);
        if (!xc_matrix)
            return std::unexpected(xc_matrix.error());
        // VV10 (this rank's slice when sliced), the same for both spins,
        // reduced with the semilocal matrix below.
        if (xc_grid.nlc_matrix.size() != 0)
        {
            xc_matrix->alpha += xc_grid.nlc_matrix;
            xc_matrix->beta += xc_grid.nlc_matrix;
        }

        if (xc_point_end >= 0 && HartreeFock::Mpi::distributed())
        {
            // Disjoint point slices => MPI_SUM reassembles the full XC matrix.
            // Same reduce pattern as the Fock build (fused_fock.h), already
            // gated bitwise across ranks. Both spin channels always exist
            // (beta == alpha shape for RKS), so reduce both unconditionally.
            HartreeFock::Mpi::allreduce_inplace(
                xc_matrix->alpha.data(), static_cast<std::size_t>(xc_matrix->alpha.size()));
            HartreeFock::Mpi::allreduce_inplace(
                xc_matrix->beta.data(), static_cast<std::size_t>(xc_matrix->beta.size()));
        }

        // J, K and V_xc are built in Cartesian from lifted densities and the
        // result is projected to the working basis on return.
        const Eigen::Index nbasis = prepared.ao_blocks.nbasis();
        auto alpha_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.alpha.density);
        if (!alpha_lifted)
            return std::unexpected("alpha density: " + alpha_lifted.error());
        const Eigen::MatrixXd &alpha_density = *alpha_lifted;
        if (alpha_density.rows() != nbasis || alpha_density.cols() != nbasis)
            return std::unexpected("alpha density matrix is not initialized for KS matrix assembly");

        Eigen::MatrixXd total_density = alpha_density;
        Eigen::MatrixXd beta_density;
        if (calculator._scf._scf == HartreeFock::SCFType::UHF)
        {
            auto beta_lifted = HartreeFock::BasisFunctions::to_cartesian(calculator._shells, calculator._info._scf.beta.density);
            if (!beta_lifted)
                return std::unexpected("beta density: " + beta_lifted.error());
            beta_density = std::move(*beta_lifted);
            if (beta_density.rows() != nbasis || beta_density.cols() != nbasis)
                return std::unexpected("beta density matrix is not initialized for KS matrix assembly");
            total_density += beta_density;
        }

        // Memory-direct Coulomb: contract each canonical quartet straight into
        // J instead of sweeping the nb^4 tensor. Same loop the HF Fock build
        // uses, so this inherits block-level Schwarz, the fixed-order OpenMP
        // reduction, the MPI bra-stripe, and native sym_ops handling.
        //
        // Raw J — no coefficient. See the prefactor contract in
        // fock_accumulate.h.
        //
        // RI-JK: the fitted J is built in the working basis below, after the
        // projection, so the direct build is skipped here.
        const bool ri_j = calculator._scf._ri_jk;
        const Eigen::MatrixXd coulomb =
            ri_j ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(nbasis, nbasis))
                 : _compute_2e_j_direct(
                       prepared.shell_pairs,
                       total_density,
                       calculator._shells.nbasis(),
                       calculator._integral._engine,
                       HartreeFock::ERIKernel::Coulomb,
                       0.0,
                       calculator._integral._tol_eri,
                       calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);

        const double full_range_exchange_coefficient = xc_grid.full_range_exchange_coefficient;
        const double short_range_exchange_coefficient = xc_grid.short_range_exchange_coefficient;
        const double exact_exchange_coefficient =
            full_range_exchange_coefficient + short_range_exchange_coefficient;
        Eigen::MatrixXd exact_exchange_alpha;
        Eigen::MatrixXd exact_exchange_beta;
        double exact_exchange_energy = 0.0;

        // Range-separated functionals no longer build a SECOND nb^4 tensor at
        // the screened omega either — the short-range K calls below pass the
        // omega straight to the fused loop.

        // RI-K is added in the working basis after the projection below.
        // Test the two coefficients, not their sum: a long-range-corrected
        // functional (wB97, LC-wPBE) has c_fr = 1, c_sr = -1, sum zero, and
        // its exchange K_full - K_erfc = K_erf is not zero. Guarding on the
        // sum dropped it (water/6-31G* wB97 at -74.3401 instead of -76.3858).
        if (!ri_j && (std::abs(full_range_exchange_coefficient) > 1.0e-14 ||
                      std::abs(short_range_exchange_coefficient) > 1.0e-14))
        {
            if (calculator._scf._scf == HartreeFock::SCFType::UHF)
            {
                Eigen::MatrixXd exchange_alpha = Eigen::MatrixXd::Zero(nbasis, nbasis);
                Eigen::MatrixXd exchange_beta = Eigen::MatrixXd::Zero(nbasis, nbasis);

                // Both spin channels from ONE quartet sweep per kernel — the UHF
                // entry fills K_alpha from Pa and K_beta from Pb together, so a
                // UKS hybrid does not pay the traversal twice.
                if (std::abs(full_range_exchange_coefficient) > 1.0e-14)
                {
                    const auto [Ka, Kb] = _compute_2e_k_uhf_direct(
                        prepared.shell_pairs, alpha_density, beta_density,
                        calculator._shells.nbasis(), calculator._integral._engine,
                        HartreeFock::ERIKernel::Coulomb, 0.0,
                        calculator._integral._tol_eri,
                        calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
                    exchange_alpha.noalias() += full_range_exchange_coefficient * Ka;
                    exchange_beta.noalias() += full_range_exchange_coefficient * Kb;
                }

                if (std::abs(short_range_exchange_coefficient) > 1.0e-14)
                {
                    const auto [Ka, Kb] = _compute_2e_k_uhf_direct(
                        prepared.shell_pairs, alpha_density, beta_density,
                        calculator._shells.nbasis(), calculator._integral._engine,
                        HartreeFock::ERIKernel::ShortRange,
                        xc_grid.range_separation_omega,
                        calculator._integral._tol_eri,
                        calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
                    exchange_alpha.noalias() += short_range_exchange_coefficient * Ka;
                    exchange_beta.noalias() += short_range_exchange_coefficient * Kb;
                }

                exact_exchange_alpha = -exchange_alpha;
                exact_exchange_beta = -exchange_beta;
                exact_exchange_energy =
                    -0.5 *
                    (density_trace_product(alpha_density, exchange_alpha) +
                     density_trace_product(beta_density, exchange_beta));
            }
            else
            {
                Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(nbasis, nbasis);
                if (std::abs(full_range_exchange_coefficient) > 1.0e-14)
                {
                    exchange.noalias() +=
                        full_range_exchange_coefficient *
                        _compute_2e_k_direct(
                            prepared.shell_pairs, alpha_density,
                            calculator._shells.nbasis(), calculator._integral._engine,
                            HartreeFock::ERIKernel::Coulomb, 0.0,
                            calculator._integral._tol_eri,
                            calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
                }
                if (std::abs(short_range_exchange_coefficient) > 1.0e-14)
                {
                    exchange.noalias() +=
                        short_range_exchange_coefficient *
                        _compute_2e_k_direct(
                            prepared.shell_pairs, alpha_density,
                            calculator._shells.nbasis(), calculator._integral._engine,
                            HartreeFock::ERIKernel::ShortRange,
                            xc_grid.range_separation_omega,
                            calculator._integral._tol_eri,
                            calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
                }

                exact_exchange_alpha = -0.5 * exchange;
                exact_exchange_beta = exact_exchange_alpha;
                exact_exchange_energy =
                    -0.25 *
                    density_trace_product(alpha_density, exchange);
            }
        }

        KSPotentialMatrices potential = combine_ks_potential(
            coulomb,
            *xc_matrix,
            exact_exchange_coefficient,
            exact_exchange_alpha,
            exact_exchange_beta,
            exact_exchange_energy);
        if (calculator._shells._spherical)
            for (Eigen::MatrixXd *M : {&potential.coulomb, &potential.xc_alpha, &potential.xc_beta,
                                       &potential.exact_exchange_alpha, &potential.exact_exchange_beta,
                                       &potential.alpha, &potential.beta})
            {
                auto M_w = HartreeFock::BasisFunctions::to_working(calculator._shells, *M);
                if (!M_w)
                    return std::unexpected("KS potential: " + M_w.error());
                *M = std::move(*M_w);
            }

        // RI-J and RI-K (docs/RI_JK_ROUTINE.md steps 12-13). The RI
        // builders take and return working-basis matrices, so this uses the
        // stored working densities and is added after the projection above,
        // never before it. K is unscaled from build_ri_k; the prefactors and
        // the energy are the direct path's (-1/2 c for RKS, -c per spin for
        // UKS), range-separated terms included (step 17).
        if (ri_j)
        {
            namespace RI = HartreeFock::Correlation::RI;
            if (auto ready = RI::ensure_ri_3c_ready(calculator); !ready)
                return std::unexpected("RI-JK: " + ready.error());
            const bool uks = calculator._scf._scf == HartreeFock::SCFType::UHF;
            const Eigen::MatrixXd &Pa = calculator._info._scf.alpha.density;
            const Eigen::MatrixXd P_working = uks ? Eigen::MatrixXd(Pa + calculator._info._scf.beta.density) : Pa;
            const Eigen::MatrixXd J = RI::build_ri_j(calculator, P_working);
            potential.coulomb += J;
            potential.alpha += J;
            potential.beta += J;

            // Exchange as PySCF splits it under density fitting, each term
            // fitted in its own attenuated metric (RI::ri_exchange_terms).
            const auto terms = RI::ri_exchange_terms(
                full_range_exchange_coefficient, short_range_exchange_coefficient,
                xc_grid.range_separation_omega);
            if (!terms.empty())
            {
                const Eigen::Index nw = Pa.rows();
                Eigen::MatrixXd Ka = Eigen::MatrixXd::Zero(nw, nw), Kb = Ka;
                for (const auto &[kernel, c, omega] : terms)
                {
                    auto B = RI::ensure_ri_pair_factors(calculator, kernel, omega);
                    if (!B)
                        return std::unexpected("RI-JK: " + B.error());
                    const std::vector<Eigen::MatrixXd> unpacked = RI::build_ri_3index_unpacked(calculator, **B);
                    Ka.noalias() += c * RI::build_ri_k(calculator, Pa, &unpacked);
                    if (uks)
                        Kb.noalias() += c * RI::build_ri_k(calculator, calculator._info._scf.beta.density, &unpacked);
                }
                Eigen::MatrixXd Xa, Xb;
                double energy = 0.0;
                if (uks)
                {
                    const Eigen::MatrixXd &Pb = calculator._info._scf.beta.density;
                    Xa = -Ka;
                    Xb = -Kb;
                    energy = -0.5 * (density_trace_product(Pa, Ka) + density_trace_product(Pb, Kb));
                }
                else
                {
                    Xa = Xb = -0.5 * Ka;
                    energy = -0.25 * density_trace_product(Pa, Ka);
                }
                potential.exact_exchange_alpha += Xa;
                potential.exact_exchange_beta += Xb;
                potential.alpha += Xa;
                potential.beta += Xb;
                potential.exact_exchange_energy += energy;
            }
        }
        return potential;
    }

    namespace
    {
        std::expected<std::vector<int>, std::string>
        dh_eq33_basis_function_atoms(const HartreeFock::Calculator &calculator)
        {
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            const auto &basis_functions = calculator._shells._basis_functions;
            if (static_cast<int>(basis_functions.size()) != nbasis)
                return std::unexpected("DH Eq. 33 derivatives: basis-function list does not match AO dimension.");
            std::vector<int> bf_atom(static_cast<std::size_t>(nbasis), -1);
            for (int mu = 0; mu < nbasis; ++mu)
            {
                const Eigen::Vector3d center = basis_functions[static_cast<std::size_t>(mu)]._shell->_center;
                double closest_distance_squared = std::numeric_limits<double>::infinity();
                int closest_atom = -1;
                for (std::size_t atom = 0; atom < calculator._molecule.natoms; ++atom)
                {
                    const Eigen::Vector3d atom_center = calculator._molecule._standard.row(
                        static_cast<Eigen::Index>(atom)).transpose();
                    const double distance_squared = (center - atom_center).squaredNorm();
                    if (distance_squared < closest_distance_squared)
                    {
                        closest_distance_squared = distance_squared;
                        closest_atom = static_cast<int>(atom);
                    }
                }
                if (closest_atom < 0 || closest_distance_squared > 1e-18)
                    return std::unexpected("DH Eq. 33 derivatives: could not assign AO basis function to a nucleus.");
                bf_atom[static_cast<std::size_t>(mu)] = closest_atom;
            }
            return bf_atom;
        }

        std::expected<Gradient::DHEq33OneElectronOverlapGradient, std::string>
        contract_dh_eq33_one_electron_overlap_direct(
            const HartreeFock::Calculator &calculator,
            const Eigen::Ref<const Eigen::MatrixXd> &relaxed_ao,
            const Eigen::Ref<const Eigen::MatrixXd> &overlap_ao)
        {
            if (calculator._basis._basis != HartreeFock::BasisType::Cartesian ||
                calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
                return std::unexpected("DH Eq. 33 direct h/S contraction requires a nonempty Cartesian AO basis and molecule.");
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            if (relaxed_ao.rows() != nbasis || relaxed_ao.cols() != nbasis ||
                overlap_ao.rows() != nbasis || overlap_ao.cols() != nbasis ||
                !relaxed_ao.allFinite() || !overlap_ao.allFinite())
                return std::unexpected("DH Eq. 33 direct h/S contraction: invalid AO density dimensions.");
            // Σ D dh/dR and Σ W dS/dR; only the symmetric parts of D and W enter.
            auto g = HartreeFock::Gradient::one_electron_gradient(
                calculator, build_shellpairs(calculator._shells), relaxed_ao, overlap_ao);
            if (!g) return std::unexpected("DH Eq. 33 direct h/S contraction: " + g.error());

            const int ncoord = static_cast<int>(3 * calculator._molecule.natoms);
            Gradient::DHEq33OneElectronOverlapGradient out{
                Eigen::VectorXd::Zero(ncoord), Eigen::VectorXd::Zero(ncoord)};
            const Eigen::MatrixXd core = g->core();
            for (Eigen::Index atom = 0; atom < core.rows(); ++atom)
                for (int q = 0; q < 3; ++q)
                {
                    out.one_electron(3 * atom + q) = core(atom, q);
                    out.overlap(3 * atom + q) = g->overlap(atom, q);
                }
            return out;
        }

        std::expected<Gradient::DHEq33TwoElectronGradient, std::string>
        contract_dh_eq33_two_electron_direct(
            const HartreeFock::Calculator &calculator,
            const Gradient::DHEq33TwoParticleSource &source)
        {
            if (calculator._basis._basis != HartreeFock::BasisType::Cartesian ||
                calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
                return std::unexpected("DH Eq. 33 direct ERI contraction requires a nonempty Cartesian AO basis and molecule.");
            const int nbasis = static_cast<int>(calculator._shells.nbasis());
            if (source.n_ao != nbasis || !source.well_formed())
                return std::unexpected("DH Eq. 33 direct ERI contraction: invalid AO two-particle source.");
            auto bf_atom = dh_eq33_basis_function_atoms(calculator);
            if (!bf_atom) return std::unexpected(bf_atom.error());

            const int ncoord = static_cast<int>(3 * calculator._molecule.natoms);
            Gradient::DHEq33TwoElectronGradient out{
                Eigen::VectorXd::Zero(ncoord), Eigen::VectorXd::Zero(ncoord)};
            const auto &basis_functions = calculator._shells._basis_functions;
            const auto accumulate = [&](int mu, int nu, int ka, int ta, double pair)
            {
                const HartreeFock::ShellPair left(
                    basis_functions[static_cast<std::size_t>(mu)], basis_functions[static_cast<std::size_t>(nu)]);
                const HartreeFock::ShellPair right(
                    basis_functions[static_cast<std::size_t>(ka)], basis_functions[static_cast<std::size_t>(ta)]);
                const auto derivative = HartreeFock::ObaraSaika::_compute_eri_deriv_elem(left, right);
                const int centers[4] = {
                    (*bf_atom)[static_cast<std::size_t>(mu)], (*bf_atom)[static_cast<std::size_t>(nu)],
                    (*bf_atom)[static_cast<std::size_t>(ka)], (*bf_atom)[static_cast<std::size_t>(ta)]};
                // d(ERI) is eightfold symmetric, so contracting it with the
                // literal raw coefficient needs no symmetrized tensor.
                const double separable = source.separable(mu, nu, ka, ta);
                for (int center = 0; center < 4; ++center)
                    for (int q = 0; q < 3; ++q)
                    {
                        const Eigen::Index coordinate = 3 * static_cast<Eigen::Index>(centers[center]) + q;
                        out.separable(coordinate) += separable * derivative[3 * center + q];
                        out.nonseparable(coordinate) += pair * derivative[3 * center + q];
                    }
            };
            const auto tiled = Gradient::for_each_dh_pair_ao_block(
                nbasis, source.pair,
                source.occupied_tile, source.mu_tile, source.nu_tile, source.kappa_tile, source.tau_tile,
                [&accumulate](int mu_begin, int mu_count, int nu_begin, int nu_count,
                    int kappa_begin, int kappa_count, int tau_begin, int tau_count,
                    const std::vector<double> &tile)
                -> std::expected<void, std::string>
                {
                    const std::size_t suffix = static_cast<std::size_t>(nu_count)*kappa_count*tau_count;
                    if (tile.size() != static_cast<std::size_t>(mu_count) * suffix)
                        return std::unexpected("DH Eq. 33 direct ERI contraction: invalid pair tile extent.");
                    for (int local_mu = 0; local_mu < mu_count; ++local_mu)
                        for (int local_nu = 0; local_nu < nu_count; ++local_nu)
                            for (int local_ka = 0; local_ka < kappa_count; ++local_ka)
                                for (int local_ta = 0; local_ta < tau_count; ++local_ta)
                                {
                                    const std::size_t index =
                                        ((static_cast<std::size_t>(local_mu) * nu_count + local_nu) * kappa_count + local_ka) * tau_count + local_ta;
                                    accumulate(mu_begin + local_mu, nu_begin + local_nu,
                                        kappa_begin + local_ka, tau_begin + local_ta, tile[index]);
                                }
                    return {};
                }, source.workspace);
            if (!tiled) return std::unexpected(tiled.error());
            return out;
        }
    }

    std::expected<Gradient::DHEq33NonXCDerivatives, std::string>
    build_dh_eq33_derivative_integrals(const HartreeFock::Calculator &calculator)
    {
        if (calculator._basis._basis != HartreeFock::BasisType::Cartesian ||
            calculator._molecule.natoms == 0 || calculator._shells.nbasis() == 0)
            return std::unexpected("DH Eq. 33 derivatives require a nonempty Cartesian AO basis and molecule.");
        Gradient::DHEq33NonXCDerivatives out;
        out.direct_one_electron_overlap = [&calculator](
            const Eigen::Ref<const Eigen::MatrixXd> &relaxed_ao,
            const Eigen::Ref<const Eigen::MatrixXd> &overlap_ao)
        { return contract_dh_eq33_one_electron_overlap_direct(calculator, relaxed_ao, overlap_ao); };
        out.direct_two_electron = [&calculator](const Gradient::DHEq33TwoParticleSource &source)
        { return contract_dh_eq33_two_electron_direct(calculator, source); };
        return out;
    }

    std::expected<Gradient::DHMolecularERIBlocks, std::string>
    build_dh_eq40_mo_eri_blocks_direct(const std::vector<double> &eri_ao, std::size_t nao,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt,
        const Eigen::Ref<const Eigen::MatrixXd> &c_occ_2,
        const Eigen::Ref<const Eigen::MatrixXd> &c_virt_2)
    {
        const auto rows=static_cast<Eigen::Index>(nao);
        if (nao==0 || eri_ao.size()!=nao*nao*nao*nao || c_occ.rows()!=rows || c_virt.rows()!=rows ||
            c_occ_2.rows()!=rows || c_virt_2.rows()!=rows)
            return std::unexpected("DH Eq. 40 direct MO sectors: invalid AO ERIs or coefficient dimensions.");
        Gradient::DHMolecularERIBlocks out;
        out.n_occ=static_cast<int>(c_occ.cols()); out.n_virt=static_cast<int>(c_virt.cols());
        out.n_occ_2=static_cast<int>(c_occ_2.cols()); out.n_virt_2=static_cast<int>(c_virt_2.cols());
        // An empty frame (e.g. a spin with no electrons) gives an empty sector.
        const auto sector=[&](const Eigen::MatrixXd &c1,const Eigen::MatrixXd &c2,
            const Eigen::MatrixXd &c3,const Eigen::MatrixXd &c4)
        {
            if (!c1.cols() || !c2.cols() || !c3.cols() || !c4.cols()) return std::vector<double>();
            return HartreeFock::Correlation::transform_eri(eri_ao,nao,c1,c2,c3,c4);
        };
        const Eigen::MatrixXd o1=c_occ,v1=c_virt,o2=c_occ_2,v2=c_virt_2;
        out.ovov=sector(o1,v1,o2,v2);
        out.vvov=sector(v1,v1,o2,v2);
        out.ooov=sector(o1,o1,o2,v2);
        out.ovvv=sector(o1,v1,v2,v2);
        out.ovoo=sector(o1,v1,o2,o2);
        return out;
    }

    std::expected<DHEq41ZVectorProducts, std::string>
    build_dh_eq41_response_and_solve_zvector(
        HartreeFock::Calculator &calculator,
        const PreparedSystem &prepared,
        const XC::Functional &exchange_functional,
        const XC::Functional &correlation_functional,
        double exact_exchange_coefficient,
        const HartreeFock::Correlation::RMP2Result &pt2_result,
        double c_pt2,
        const Gradient::DHZVectorOptions &solver_options)
    {
        if (calculator._scf._scf == HartreeFock::SCFType::UHF || calculator._info._scf.is_uhf ||
            !calculator._info._is_converged || !std::isfinite(exact_exchange_coefficient) ||
            exact_exchange_coefficient < 0.0 || !std::isfinite(c_pt2))
            return std::unexpected("DH Eq. 41/Z-vector: converged restricted KS inputs are required.");
        const Eigen::MatrixXd &density = calculator._info._scf.alpha.density;
        const Eigen::Index nao = static_cast<Eigen::Index>(calculator._shells.nbasis());
        const int nocc = pt2_result.n_occ;
        const int nvirt = pt2_result.n_virt;
        if (nocc <= 0 || nvirt <= 0 || density.rows() != nao || density.cols() != nao ||
            pt2_result.mo_coeff.rows() != nao || pt2_result.mo_coeff.cols() != nocc + nvirt ||
            pt2_result.mo_energy.size() != nocc + nvirt)
            return std::unexpected("DH Eq. 41/Z-vector: inconsistent KS density or PT2 orbital dimensions.");

        const Gradient::DHEq41XCInputs xc_inputs{
            &prepared.molecular_grid, &prepared.dense_ao(), density,
            &exchange_functional, &correlation_functional};
        const auto xc_response = Gradient::make_dh_eq41_xc_response_callback(xc_inputs);
        if (!xc_response)
            return std::unexpected("DH Eq. 41/Z-vector: XC response construction failed: " + xc_response.error());
        const auto response = Gradient::make_dh_eq41_direct_eri_response_operator({
            &prepared.shell_pairs, static_cast<std::size_t>(nao), calculator._integral._engine,
            calculator._integral._tol_eri,
            calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr,
            exact_exchange_coefficient, *xc_response});
        if (!response)
            return std::unexpected("DH Eq. 41/Z-vector: direct response construction failed: " + response.error());

        DHEq41ZVectorProducts out;
        out.response_operator = *response;

        std::vector<double> eri_local;
        const std::vector<double> &eri_ao = HartreeFock::Correlation::ensure_eri(
            calculator, prepared.shell_pairs, eri_local, "DH Eq. 40:");
        auto direct_blocks=build_dh_eq40_mo_eri_blocks_direct(eri_ao,static_cast<std::size_t>(nao),
            pt2_result.mo_coeff.leftCols(nocc),pt2_result.mo_coeff.rightCols(nvirt),
            pt2_result.mo_coeff.leftCols(nocc),pt2_result.mo_coeff.rightCols(nvirt));
        if(!direct_blocks) return std::unexpected("DH Eq. 40 direct MO sector construction failed.");
        auto stationary = Gradient::build_dh_stationary_products(
            pt2_result, c_pt2, pt2_result.mo_coeff, out.response_operator, *direct_blocks);
        if (!stationary) return std::unexpected(stationary.error());
        // The production compact path must transfer amplitudes through the
        // non-resident canonical tile source. Keep this guard at the driver
        // boundary: lower-level stationary builders also support deliberately
        // noncanonical raw tensors used by algebraic component tests.
        const auto amplitude_ownership=Gradient::audit_dh_amplitude_ownership(
            pt2_result,stationary->amplitudes);
        if (!amplitude_ownership.passes_production())
            return std::unexpected("DH amplitude ownership contract failed: canonical compact "
                                   "PT2 data must not retain raw, packed, or tilde amplitudes.");
        static_cast<Gradient::DHStationaryProducts &>(out) = std::move(*stationary);
        // Eq. (40)'s compressed external plus internal form is equivalent to
        // the literal four-coefficient Eq. (47) derivative.  The builder
        // above returns that literal derivative in `three_external`; adding
        // `three_internal` once more double-counts it. The production call
        // skips that excluded bracket and uses the validated literal RHS.
        const Eigen::MatrixXd c_occ = pt2_result.mo_coeff.leftCols(nocc);
        const Eigen::MatrixXd c_virt = pt2_result.mo_coeff.rightCols(nvirt);

        auto solved=Gradient::solve_dh_zvector(out.lagrangian_rhs.total_ai,
            c_occ,c_virt,pt2_result.mo_energy,out.response_operator,solver_options);
        if (!solved) return std::unexpected(solved.error());
        out.z_ai=std::move(solved->z_ai);
        out.residual_max_abs=solved->residual_max_abs;
        out.solver=std::move(static_cast<Gradient::DHZVectorStatistics &>(*solved));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,"DH Z-vector :",
            std::format("GMRES pairs={} iterations={} actions={} restarts={} residual={:.3e} "
                        "krylov_matrix_bytes={} seconds={:.6f}",
                nocc*nvirt,out.solver.iterations,out.solver.action_count,out.solver.restarts,
                out.residual_max_abs,out.solver.krylov_matrix_bytes,out.solver.elapsed_seconds));
        return out;
    }

    std::expected<PreparedSystem, std::string>
    prepare(HartreeFock::Calculator &calculator, const Options &options)
    {
        // Central DFT rebuild path for a given geometry/orientation.
        // Everything that depends on nuclear positions is refreshed here before
        // any KS iterations begin.
        calculator.prepare_coordinates();
        calculator._eri.clear();
        reset_sao_state(calculator);

        auto preserve_checkpoint_ao_frame = restore_geometry_for_full_restart(calculator);
        if (!preserve_checkpoint_ao_frame)
            return std::unexpected("DFT checkpoint geometry restore failed: " + preserve_checkpoint_ao_frame.error());

        if (auto res = setup_symmetry(calculator, options, *preserve_checkpoint_ao_frame); !res)
            return std::unexpected(res.error());

        if (auto res = read_basis_and_initialize(calculator); !res)
            return std::unexpected(res.error());

        PreparedSystem prepared;
        prepared.shell_pairs = build_shellpairs(calculator._shells);

        RestartState restart_state;
        if (wants_checkpoint_restart(calculator))
        {
            auto restart_loaded = load_ks_restart_state(calculator, prepared.shell_pairs);
            if (!restart_loaded)
                return std::unexpected("DFT checkpoint restart failed: " + restart_loaded.error());
            restart_state = *restart_loaded;
        }

        if (!restart_state.one_e_ready)
        {
            if (auto res = HartreeFock::SCF::compute_working_one_electron(calculator, prepared.shell_pairs); !res)
                return std::unexpected(res.error());
        }

        maybe_build_sao_basis(calculator, options);

        if (auto grids = build_prepared_grids(calculator, prepared); !grids)
            return std::unexpected(grids.error());

        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            auto pcm = HartreeFock::Solvation::build_pcm_state(calculator);
            if (!pcm)
                return std::unexpected("DFT PCM setup failed: " + pcm.error());
            prepared.pcm = std::move(*pcm);
        }

        const bool restart_loaded = restart_state.density_loaded;
        if (!restart_loaded)
        {
            if (auto res = initialize_ks_guess(calculator); !res)
                return std::unexpected(res.error());
        }

        // The KS density carries XC quadrature noise, so |dP| between iterations
        // cannot be driven below a grid-dependent floor -- a tol_density under
        // that floor is unreachable by construction and the run reports failure
        // while sitting on the converged answer. This is the same defect class
        // as the DIIS residual floor in SCF::is_converged (see its diis_stall_floor):
        // a threshold compared against a quantity whose numerical floor is
        // higher than it.
        //
        // Measured on HO2/STO-3G/B2PLYP, min achievable |dP|_max by grid:
        //   coarse 9.1e-12 | normal 8.7e-12 | fine 2.6e-11 | ultrafine 3.6e-11
        // The floor rises with grid size but not as a clean power of the point
        // count (it is non-monotone from coarse to normal), so a fixed
        // conservative bound is used rather than a fitted formula. 1e-10 clears
        // every measured case with ~3x margin and is loose enough to be
        // physically meaningless for a density, while 24 of the 31 committed
        // DFT regression inputs already ask for only 1e-8.
        constexpr double kDftDensityFloor = 1E-10;
        if (calculator._scf._tol_density < kDftDensityFloor)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning, "DFT SCF :",
                std::format("tol_density {:.1e} is below the XC-grid density noise floor; "
                            "using {:.1e}", calculator._scf._tol_density, kDftDensityFloor));
            calculator._scf._tol_density = kDftDensityFloor;
        }

        if (calculator._dft._print_grid_summary && options.print_grid_summary)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Grid policy :",
                prepared.grid_spec.fingerprint());
            if (calculator._dft._grid_angular_points > 0)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "DFT Angular grid :",
                    std::format("{} points per radial shell, unpruned; radial preset unchanged",
                                calculator._dft._grid_angular_points));
            if (calculator._dft._grid_radial_points > 0)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "DFT Radial grid :",
                    std::format("{} shells per atom, fixed; angular policy unchanged",
                                calculator._dft._grid_radial_points));
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT Grid :",
                std::format(
                    "{} points, {} basis functions, {} shell pairs",
                    prepared.molecular_grid.points.rows(),
                    prepared.ao_blocks.nbasis(),
                    prepared.shell_pairs.size()));
            const double dense = static_cast<double>(prepared.ao_blocks.npoints()) * prepared.ao_blocks.nbasis();
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "DFT AO screening :",
                std::format("{:.1f} % of point x AO entries kept (tolerance {:.0e}, {}-point blocks)",
                            dense > 0 ? 100.0 * prepared.ao_blocks.stored_entries() / dense : 100.0,
                            kAOScreenTolerance, kAOBlock));
        }

        return prepared;
    }

    std::expected<Result, std::string>
    run(HartreeFock::Calculator &calculator, const Options &options)
    {
        if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
            return std::unexpected("ROKS/ROHF DFT references are not implemented; use UKS for open-shell DFT");

        auto functionals = initialize_functionals(calculator);
        if (!functionals)
            return std::unexpected(functionals.error());
        if (auto spherical = validate_spherical_support(calculator, *functionals); !spherical)
            return std::unexpected(spherical.error());
        if (auto meta = validate_meta_gga_support(calculator, *functionals); !meta)
            return std::unexpected(meta.error());
        if (auto vv10 = validate_vv10_support(calculator, *functionals); !vv10)
            return std::unexpected(vv10.error());

        if(options.udh_gradient_validation && options.udh_pt2_scale_validation)
        {
            if(!functionals->has_double_hybrid_pt2 || !std::isfinite(*options.udh_pt2_scale_validation))
                return std::unexpected("UDH coefficient sweep requires a finite scale and a double-hybrid parent functional.");
            functionals->perturbative_correlation_coefficient=*options.udh_pt2_scale_validation;
        }

        if (auto workflow_support = validate_workflow_support(calculator, *functionals,options); !workflow_support)
            return std::unexpected(workflow_support.error());
        if (auto ri = validate_ri_jk_support(calculator, *functionals); !ri)
            return std::unexpected(ri.error());

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Libxc :",
            std::format(
                "Using {} with {} + {}",
                DFT::XC::version_string(),
                functionals->exchange.name(),
                functionals->correlation.name()));
        if (functionals->exchange.uses_wpbeh_exchange() || functionals->correlation.uses_wpbeh_exchange())
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Libxc :",
                "wPBEh exchange: the energy is discontinuous at reduced gradient s = 1 "
                "(libxc s_scaling_2), so energy finite differences cannot validate gradients "
                "(docs/WPBEH_S_SCALING_SCOPE.md)");

        // All higher-level DFT workflows start from the same converged KS
        // reference.  Gradient, optimization, and frequency branches then build
        // their derivative-specific machinery on top of that shared entry step.
        switch (calculator._calculation)
        {
        case HartreeFock::CalculationType::SinglePoint:
            return run_initial_single_point(calculator, options, *functionals);

        case HartreeFock::CalculationType::LinearResponse:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto response = run_linear_response(
                calculator,
                options,
                functionals->exchange,
                functionals->correlation);
            if (!response)
                return std::unexpected(response.error());
            return *result;
        }

        case HartreeFock::CalculationType::Gradient:
        {
            const Eigen::MatrixXd requested_gradient_frame_bohr =
                calculator._molecule._coordinates;
            if (functionals->has_double_hybrid_pt2)
            {
                if (calculator._solvation._model != HartreeFock::SolvationModel::None)
                    return std::unexpected("DFT double-hybrid analytic gradients do not implement solvent response.");
                auto prepared = prepare(calculator, options);
                if (!prepared)
                    return std::unexpected(prepared.error());
                auto result = run_ks_scf_scaffold(
                    calculator, *prepared, functionals->exchange, functionals->correlation);
                if (!result)
                    return std::unexpected(result.error());
                if (!result->converged)
                    return *result;
                if(calculator._scf._scf==HartreeFock::SCFType::UHF)
                {
                    HartreeFock::Correlation::UMP2Result pt2;
                    if(auto applied=apply_post_ks_double_hybrid_correction(calculator,prepared->shell_pairs,
                        *functionals,*result,nullptr,&pt2); !applied) return std::unexpected(applied.error());
                    auto correction=compute_analytic_udh_gradient(calculator,*prepared,*functionals,pt2);
                    if(!correction) return std::unexpected(correction.error());
                    calculator._gradient=rotate_gradient_to_requested_frame_if_needed(
                        calculator,correction->total,requested_gradient_frame_bohr);
                    if (options.udh_gradient_validation)
                        *options.udh_gradient_validation=std::move(*correction);
                    print_gradient_report(calculator._gradient);
                    return *result;
                }
                HartreeFock::Correlation::RMP2Result pt2_result;
                if (auto correction = apply_post_ks_double_hybrid_correction(
                        calculator, prepared->shell_pairs, *functionals, *result, &pt2_result);
                    !correction)
                    return std::unexpected(correction.error());
                auto total_gradient = compute_analytic_dh_gradient(
                    calculator, *prepared, *functionals, pt2_result);
                if (!total_gradient)
                    return std::unexpected(total_gradient.error());
                calculator._gradient = rotate_gradient_to_requested_frame_if_needed(
                    calculator, *total_gradient, requested_gradient_frame_bohr);
                print_gradient_report(calculator._gradient);
                return *result;
            }
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info,
                "Gradient :",
                "Computing analytic nuclear gradient (Kohn-Sham + grid XC)");

            auto prepared_grad = prepare_quadrature_for_calculator(calculator);
            if (!prepared_grad)
                return std::unexpected("DFT analytic gradient quadrature preparation failed: " +
                                       prepared_grad.error());

            auto gradient = compute_analytic_ks_gradient(calculator, *prepared_grad, *functionals);
            if (!gradient)
                return std::unexpected("DFT analytic gradient failed: " + gradient.error());

            calculator._gradient = rotate_gradient_to_requested_frame_if_needed(
                calculator,
                *gradient,
                requested_gradient_frame_bohr);
            print_gradient_report(calculator._gradient);
            return *result;
        }

        case HartreeFock::CalculationType::GeomOpt:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            return run_geometry_optimization(calculator, *functionals);
        }

        case HartreeFock::CalculationType::Frequency:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto frequency = run_frequency_analysis(calculator, *functionals);
            if (!frequency)
                return std::unexpected("DFT frequency analysis failed: " + frequency.error());
            return *result;
        }

        case HartreeFock::CalculationType::GeomOptFrequency:
        {
            auto result = run_initial_single_point(calculator, options, *functionals);
            if (!result)
                return std::unexpected(result.error());
            if (!result->converged)
                return *result;

            auto geomopt = run_geometry_optimization(calculator, *functionals);
            if (!geomopt)
                return std::unexpected(geomopt.error());
            if (!geomopt->converged)
                return *geomopt;

            auto frequency = run_frequency_analysis(calculator, *functionals);
            if (!frequency)
                return std::unexpected("DFT frequency analysis failed: " + frequency.error());
            return *geomopt;
        }

        case HartreeFock::CalculationType::ImaginaryFollow:
            return std::unexpected("DFT imaginary-mode following is not implemented yet");
        }

        return std::unexpected("Unsupported DFT calculation type");
    }

    // ── CLI entry (peer of HartreeFock::Driver::run) ──────────────────────────
    namespace
    {
        using CliSystemClock = std::chrono::system_clock;

        std::string cli_format_time(CliSystemClock::time_point tp)
        {
            const std::time_t t = CliSystemClock::to_time_t(tp);
            std::tm tm{};
#if defined(_WIN32)
            localtime_s(&tm, &t);
#else
            localtime_r(&t, &tm);
#endif
            std::ostringstream os;
            os << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
            return os.str();
        }

        std::string dft_reference_label(HartreeFock::SCFType scf_type)
        {
            switch (scf_type)
            {
            case HartreeFock::SCFType::RHF:
                return "RKS";
            case HartreeFock::SCFType::ROHF:
                return "ROKS";
            case HartreeFock::SCFType::UHF:
                return "UKS";
            }
            return "Unknown";
        }

        // Converged KS orbital energies, in the same table the HF driver prints
        // (Logger::mo_header / mo_energies / mo_energies_uhf, reused as-is so the
        // two binaries' output stays identical). planck-dft previously printed no
        // orbital energies at ANY verbosity, which made an SCF convergence stall
        // impossible to attribute without patching the source -- diagnosing the
        // h2o2-cation UKS stall needed a temporary probe for exactly this.
        void log_mo_energy_report(HartreeFock::Calculator &calculator)
        {
            int n_elec = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;
            if (n_elec <= 0)
                return;

            const auto &alpha = calculator._info._scf.alpha;
            if (alpha.mo_energies.size() == 0)
                return;
            const bool have_symm = !alpha.mo_symmetry.empty();

            if (calculator._scf._scf != HartreeFock::SCFType::UHF)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "RKS MOs :", "");
                HartreeFock::Logger::mo_header(have_symm);
                HartreeFock::Logger::mo_energies(
                    alpha.mo_energies, static_cast<std::size_t>(n_elec), alpha.mo_symmetry);
                HartreeFock::Logger::blank();
                return;
            }

            const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
            const std::size_t n_alpha = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
            const std::size_t n_beta = static_cast<std::size_t>((n_elec - n_unpaired) / 2);
            const auto &beta = calculator._info._scf.beta;

            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Alpha MOs :", "");
            HartreeFock::Logger::mo_header(have_symm);
            HartreeFock::Logger::mo_energies_uhf(alpha.mo_energies, n_alpha, alpha.mo_symmetry);
            HartreeFock::Logger::blank();

            if (beta.mo_energies.size() == 0)
                return;
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Beta MOs :", "");
            HartreeFock::Logger::mo_header(!beta.mo_symmetry.empty());
            HartreeFock::Logger::mo_energies_uhf(beta.mo_energies, n_beta, beta.mo_symmetry);
            HartreeFock::Logger::blank();
        }

        // ESP/RESP report. The reporter itself is shared with hartree-fock
        // (src/populations/esp.cpp); what is driver-specific is obtaining its
        // two inputs, because `prepared` -- which held both the shell pairs and
        // the PCM state -- is local to the inner run() and already dead here.
        //
        // Both are therefore rebuilt, the shell pairs exactly as
        // log_multipole_report does. Rebuilding the cavity is the more
        // expensive of the two (it precomputes one AO matrix per tessera), but
        // it happens once, post-SCF, and only when %begin_esp actually asks for
        // the reaction field.
        //
        // Measured rather than assumed, because the scope for this work named
        // the cost as the one thing that would justify restructuring run() to
        // carry `prepared` out instead: water/STO-3G B3LYP with 24 points/atom
        // goes 0.3473 s -> 0.3621 s (mean of 5), so the rebuild plus the PCM
        // solve plus phi_rxn together cost ~15 ms, about 4% of the run. That is
        // milliseconds against a converged DFT calculation, so the simple
        // rebuild stands. Worth re-measuring before trusting it on a much
        // larger cavity, where the per-tessera AO matrices dominate.
        void log_esp_report_dft(HartreeFock::Calculator &calculator)
        {
            if (!calculator._esp._enabled)
                return;

            auto shell_pairs = build_shellpairs(calculator._shells);

            std::optional<HartreeFock::Solvation::PCMState> pcm_state;
            std::optional<Eigen::VectorXd> apparent_charges;
            if (calculator._solvation._model != HartreeFock::SolvationModel::None &&
                calculator._esp._include_reaction_field)
            {
                auto state =
                    HartreeFock::Solvation::build_pcm_state(calculator);
                if (!state)
                    // Degrade to the solute potential rather than failing the
                    // run; log_esp_report labels whichever it actually printed.
                    HartreeFock::Logger::logging(
                        HartreeFock::LogLevel::Warning, "ESP Reaction Field :",
                        "PCM cavity rebuild failed: " + state.error());
                else if (state->enabled())
                {
                    pcm_state = std::move(*state);

                    const Eigen::MatrixXd pcm_density =
                        HartreeFock::Solvation::pcm_total_density(calculator);

                    auto pcm = HartreeFock::Solvation::evaluate_pcm_reaction_field(
                        calculator, shell_pairs, *pcm_state, pcm_density);
                    if (!pcm)
                        HartreeFock::Logger::logging(
                            HartreeFock::LogLevel::Warning, "ESP Reaction Field :",
                            "unavailable: " + pcm.error());
                    else
                        apparent_charges = std::move(pcm->apparent_charges);
                }
            }

            HartreeFock::SCF::log_esp_report(
                calculator, shell_pairs,
                pcm_state ? &pcm_state->surface_points : nullptr,
                apparent_charges ? &*apparent_charges : nullptr);
        }

        void log_multipole_report(HartreeFock::Calculator &calculator)
        {
            auto shell_pairs = build_shellpairs(calculator._shells);
            auto moments = HartreeFock::ObaraSaika::_compute_multipole_moments(
                calculator, shell_pairs, Eigen::Vector3d::Zero());
            if (!moments)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Warning, "Multipole Moments :",
                    "Unavailable: " + moments.error());
                HartreeFock::Logger::blank();
                return;
            }
            calculator._multipole = *moments; // cache for the JSON results dump
            calculator._have_multipole = true;
            HartreeFock::Logger::multipole_moments(*moments);
            HartreeFock::Logger::blank();
        }
    } // namespace

    std::expected<int, std::string> run(
        HartreeFock::Calculator &calculator,
        [[maybe_unused]] const std::string &input_file,
        const std::string &json_path)
    {
        const auto program_start = CliSystemClock::now();

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Input Parsing :", "Successful");

        // RI-JK: the workflow checks live in validate_ri_jk_support, which runs
        // once the functional is known. Counterpoise is refused here, before the
        // sub-calculations (ghost atoms carry no fitting functions yet).
        if (calculator._scf._ri_jk && calculator._bsse._enabled)
            return std::unexpected(
                "RI-JK SCF (scf_ri_jk) does not support counterpoise in planck-dft yet. "
                "Disable RI-JK (scf_ri_jk false).");

        // Counterpoise: the shared five-calculation driver, each sub-calculation
        // a KS single point (docs/DFT_COUNTERPOISE.md §1).
        if (calculator._bsse._enabled)
        {
            if (calculator._calculation != HartreeFock::CalculationType::SinglePoint)
                return std::unexpected("counterpoise in planck-dft supports single-point energies only");
            calculator.prepare_coordinates(); // the sub-calculation builder needs Bohr
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :",
                                         "BSSE counterpoise correction requested (Kohn-Sham)");
            auto cp = HartreeFock::BSSE::run_counterpoise(
                calculator, [](HartreeFock::Calculator &sub) -> std::expected<double, std::string> {
                    auto r = run(sub);
                    if (!r)
                        return std::unexpected(r.error());
                    if (!r->converged)
                        return std::unexpected("KS SCF did not converge");
                    return r->total_energy;
                });
            if (!cp)
                return std::unexpected("counterpoise failed: " + cp.error());
            return EXIT_SUCCESS;
        }
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Calculation Type :", map_enum(calculator._calculation));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Theory :", "Kohn-Sham DFT");
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Reference :", dft_reference_label(calculator._scf._scf));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Basis :", calculator._basis._basis_name);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "DFT Grid :", map_enum(calculator._dft._grid));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Exchange :", map_enum(calculator._dft._exchange));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Correlation :", map_enum(calculator._dft._correlation));
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Charge :", calculator._molecule.charge);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Multiplicity :", calculator._molecule.multiplicity);
        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Solvation :",
                std::format("PCM (epsilon = {:.4f}, points/atom = {})",
                            calculator._solvation._dielectric,
                            calculator._solvation._surface_points_per_atom));
        }
        HartreeFock::Logger::blank();

        const auto result = run(calculator);
        if (!result)
            return std::unexpected(result.error());

        if (result->converged)
        {
            log_mo_energy_report(calculator);
            // Same rebuild log_multipole_report does, and for the same reason:
            // `prepared` is local to the inner run() and already dead here.
            log_esp_report_dft(calculator);
            log_multipole_report(calculator);
        }

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "DFT Energy :",
            // Energy-only displaced calculations feed the molecular
            // finite-difference gradient harness.  Ten fractional places
            // induce a 1e-7 Ha/Bohr quantization error at its 5e-4 Bohr
            // stencil; retain enough digits for a 5e-8 comparison.
            std::format("{:.14f} Eh", result->total_energy));
        if (calculator._dft._dispersion != "none")
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "Dispersion Energy :",
                std::format("{:.14f} Eh ({}, included above)", result->dispersion_energy,
                            calculator._dft._dispersion));
        }
        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Info, "PCM Solvation Energy :",
                std::format("{:.10f} Eh", result->solvation_energy));
        }
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Converged :",
            result->converged ? "true" : "false");
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Wall Time :",
            std::format("{} ({} seconds)",
                        cli_format_time(CliSystemClock::now()),
                        std::chrono::duration<double>(CliSystemClock::now() - program_start).count()));

        if (!json_path.empty())
        {
            // The DFT total lives in the driver Result, not on the Calculator;
            // copy it in so the shared serializer reports the log's energy.
            // _total_energy is the KS total: a double hybrid's PT2 belongs to
            // the correlated total, which the correction already set.
            calculator._total_energy = result->total_energy - result->pt2_energy;
            // _dispersion_energy and _solvation_energy are set by the KS SCF
            // itself, so they belong to the last SCF (the optimized geometry
            // after geomopt, the reference after frequencies).
            if (auto res = HartreeFock::IO::dump_results_json(calculator, json_path); !res)
            {
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Error, "JSON Output Failed :", res.error());
                return EXIT_FAILURE;
            }
        }

        return EXIT_SUCCESS;
    }

} // namespace DFT::Driver
