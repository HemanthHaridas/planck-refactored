#include "prepared_system.h"

#include <algorithm>
#include <format>
#include <string>

#include <Eigen/Eigenvalues>

#include "base/wrapper.h"
#include "basis/basis.h"
#include "io/checkpoint.h"
#include "io/logging.h"
#include "scf/sad.h"
#include "scf/scf.h"
#include "scf/working_state.h"
#include "symmetry/mo_symmetry.h"
#include "symmetry/symmetry.h"

namespace DFT::Driver
{
    namespace
    {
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
    } // namespace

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

    namespace
    {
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

        using HartreeFock::SCF::reset_sao_state;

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
    } // namespace

    std::expected<PreparedSystem, std::string> prepare_current_geometry(
        HartreeFock::Calculator &calculator,
        bool preserve_previous_density)
    {
        // Displaced geometries run without symmetry (ROKS is refused, so
        // the transition's unrestricted test is the UKS test).
        calculator._molecule._symmetry = false;
        calculator._molecule._point_group = "C1";
        auto move = HartreeFock::SCF::move_to_geometry(
            calculator, preserve_previous_density ? HartreeFock::SCF::DensityReuse::IfCompatible
                                                  : HartreeFock::SCF::DensityReuse::None);
        if (!move)
            return std::unexpected("DFT geometry preparation failed: " + move.error());

        PreparedSystem prepared;
        prepared.shell_pairs = std::move(move->shell_pairs);

        if (auto grids = build_prepared_grids(calculator, prepared); !grids)
            return std::unexpected(grids.error());

        if (calculator._solvation._model != HartreeFock::SolvationModel::None)
        {
            auto pcm = HartreeFock::Solvation::build_pcm_state(calculator);
            if (!pcm)
                return std::unexpected("DFT PCM setup failed: " + pcm.error());
            prepared.pcm = std::move(*pcm);
        }

        if (!move->density_reused)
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

} // namespace DFT::Driver
