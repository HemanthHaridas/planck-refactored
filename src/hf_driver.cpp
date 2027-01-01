#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

#include <Eigen/SVD>

#include "driver.h"
#include "hf_report.h"

#include "base/types.h"
#include "basis/spherical.h"
#include "basis/basis.h"
#include "bsse/counterpoise.h"
#include "freq/analytic_hessian.h"
#include "opt/irc.h"
#include "freq/hessian.h"
#include "gradient/gradient.h"
#include "post_hf/mp2_gradient.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/checkpoint.h"
#include "io/fcidump.h"
#include "io/io.h"
#include "io/results_json.h"
#include "io/logging.h"
#include "opt/geomopt.h"
#include "populations/esp.h"
#include "populations/polarizability.h"
#include "post_hf/casscf/follow.h"
#include "post_hf/casscf/gradient.h"
#include "post_hf/dispatch.h"
#include "post_hf/integrals.h"
#include "scf/capabilities.h"
#include "scf/scf.h"
#include "scf/working_state.h"
#include "scf/stability.h"
#include "solvation/pcm.h"
#include "symmetry/group_operations.h"
#include "symmetry/integral_symmetry.h"
#include "symmetry/mo_symmetry.h"
#include "symmetry/symmetry.h"

using namespace HartreeFock::Driver;
using SystemClock = std::chrono::system_clock;

// The SAO basis and, on it, the full point-group operations, both built in the
// current standard frame. Called at setup and by the post-optimization symmetry
// SCF, whose frame and point group may differ from the setup's.
static void enable_symmetry_blocking(HartreeFock::Calculator &calculator)
{
    auto sao = HartreeFock::Symmetry::build_sao_basis(calculator);
    if (!sao)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                     "SAO Basis :", std::format("Skipped: {}", sao.error()));
    }
    else if (sao->valid)
    {
        calculator._sao_transform = std::move(sao->transform);
        calculator._sao_irrep_index = std::move(sao->sao_irrep_index);
        calculator._sao_irrep_names = std::move(sao->irrep_names);
        calculator._sao_block_sizes = std::move(sao->block_sizes);
        calculator._sao_block_offsets = std::move(sao->block_offsets);
        calculator._use_sao_blocking = true;

        // Log irrep distribution, e.g. "A1(4)  B1(1)  B2(2)"
        std::string dist;
        for (std::size_t g = 0; g < calculator._sao_irrep_names.size(); ++g)
        {
            if (g > 0)
                dist += "  ";
            dist += calculator._sao_irrep_names[g] + "(" +
                    std::to_string(calculator._sao_block_sizes[g]) + ")";
        }
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "SAO Basis :", dist);
        HartreeFock::Logger::blank();

        // ── Full point-group operation matrices for direct-SCF ERI reduction ──
        // Only meaningful when SAO blocking is active (it guarantees the
        // symmetry-adapted density the skeleton+symmetrization scheme requires).
        // Works in BOTH Cartesian and spherical mode: build_group_operations emits
        // the correct spherical O_R (= S_sph⁻¹ C S_cart O_cart Cᵀ) when the basis
        // is spherical (Step 1'); the SCF loop dispatches to the spherical Fock
        // pipeline (Step 2). The direct-vs-conventional decision is made in the
        // SCF loop, so we build the operations whenever the prerequisites hold.
        // Not under RI-JK: its fitted Fock build does not fold symmetry orbits
        // and runs first in every SCF loop, so the operations (and the exact
        // skeleton ERI a direct SCF would build from them) would go unused.
        if (!calculator._scf._ri_jk)
        {
            auto ops = HartreeFock::Symmetry::build_group_operations(calculator);
            if (!ops)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                             "Full Symmetry :", std::format("Skipped: {}", ops.error()));
            }
            else if (ops->valid)
            {
                calculator._group_operations = std::move(*ops);
                calculator._use_full_symmetry = true;
                HartreeFock::Logger::logging(
                    HartreeFock::LogLevel::Info, "Full Symmetry :",
                    std::format("{} point-group operations enabled for direct-SCF ERI reduction (|G| = {})",
                                calculator._group_operations.order, calculator._group_operations.order));
                HartreeFock::Logger::blank();
            }
        }
    }
}

// Every phase of run() returns the process exit code: EXIT_FAILURE after it has
// logged why, or an error for a setup-level failure (driver.h).
using PhaseStatus = std::expected<int, std::string>;

static bool stopped(const PhaseStatus &status)
{
    return !status || *status != EXIT_SUCCESS;
}

// When the user requests guess full, the molecule geometry, charge, and
// multiplicity are taken from the checkpoint (e.g. an optimized geometry)
// rather than the input file.  This must happen before detectSymmetry() and
// read_gbs_basis() so that they operate on the checkpoint geometry.
static PhaseStatus restore_checkpoint_geometry(
    HartreeFock::Calculator &calculator,
    bool &preserve_checkpoint_ao_frame)
{
    if (auto geo = HartreeFock::Checkpoint::load_geometry(calculator._checkpoint_path); geo)
    {
        // Validate atom count matches
        if (geo->natoms != calculator._molecule.natoms)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Checkpoint :",
                                         std::format("Atom count mismatch: checkpoint has {}, input has {}",
                                                     geo->natoms, calculator._molecule.natoms));
            return EXIT_FAILURE;
        }

        // Override geometry, charge, and multiplicity
        calculator._molecule.set_standard_from_bohr(geo->coords_bohr);
        calculator._molecule._coordinates = geo->coords_bohr;
        calculator._molecule.coordinates = geo->coords_bohr / ANGSTROM_TO_BOHR;
        calculator._molecule.charge = geo->charge;
        calculator._molecule.multiplicity = geo->multiplicity;
        calculator._molecule.atomic_numbers = geo->atomic_numbers;
        preserve_checkpoint_ao_frame = true;

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :",
                                     std::format("Restoring {} geometry from {}{}",
                                                 geo->has_opt_coords ? "optimized" : "input",
                                                 calculator._checkpoint_path,
                                                 geo->has_opt_coords ? " (converged geomopt)" : ""));
    }
    else
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                     std::format("Could not read geometry: {} — falling back to guess density",
                                                 geo.error()));
        // Downgrade to density-only restart
        calculator._scf._guess = HartreeFock::SCFGuess::ReadDensity;
    }
    return EXIT_SUCCESS;
}

// Point group and standard frame, then the coordinates in both frames.
static PhaseStatus setup_symmetry(
    HartreeFock::Calculator &calculator,
    const bool preserve_checkpoint_ao_frame)
{
    // Ghost atoms and external fields break the point group libmsym would
    // detect from the nuclei (Molecule::symmetry_blocker); force symmetry off.
    if (const char *why = calculator._molecule.symmetry_blocker(); why && calculator._geometry._use_symm)
    {
        calculator._geometry._use_symm = false;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Symmetry Detection :",
                                     std::string("Disabled because ") + why);
    }

    // With symmetry on, CASSCF can stop at a solution that is stationary only
    // under the restriction; a displaced geometry has none and leaves it.
    const bool moves_atoms = calculator._calculation != HartreeFock::CalculationType::SinglePoint &&
                             calculator._calculation != HartreeFock::CalculationType::Gradient;
    if (moves_atoms && calculator._correlation == HartreeFock::PostHF::CASSCF && calculator._geometry._use_symm)
    {
        calculator._geometry._use_symm = false;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Symmetry Detection :",
                                     "Disabled because CASSCF is followed across geometries without symmetry");
    }

    // Detect Symmetry
    if (preserve_checkpoint_ao_frame)
    {
        calculator._molecule._point_group = "C1";
        calculator._molecule._symmetry = false;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Symmetry Detection :",
                                     "Skipped for guess full restart to preserve checkpoint AO frame");
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Symmetry Detection :",
                                     "Checkpoint density and 1e matrices are reused in the stored standard orientation");
        HartreeFock::Logger::blank();
    }

    else if (!calculator._geometry._use_symm)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Symmetry Detection :", "Symmetry detection is turned off by request");
        // No reorientation — standard frame equals input frame.
        calculator._molecule.set_standard_from_bohr(calculator._molecule._coordinates);
        HartreeFock::Logger::blank();
    }

    else
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Symmetry Detection :", "We use libmsym library to detect point groups");

        if (auto res = HartreeFock::Symmetry::detectSymmetry(
                calculator._molecule,
                calculator._geometry._units);
            !res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Symmetry Detection Failed :", res.error());
            return EXIT_FAILURE;
        }

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Symmetry Detection :", "Successful");
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Point Group :", calculator._molecule._point_group);
        HartreeFock::Logger::blank();
    }
    log_coordinates(calculator);
    return EXIT_SUCCESS;
}

// The basis set and its effective core potentials.
static PhaseStatus read_basis(
    HartreeFock::Calculator &calculator)
{
    std::filesystem::path gbs_path = calculator._basis._basis_path + "/" + calculator._basis._basis_name;
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Reading Basis Set :", gbs_path.string());

    auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
        gbs_path.string(), calculator._molecule, calculator._basis._basis);
    if (!basis_res)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Basis Parsing Failed :", basis_res.error());
        return EXIT_FAILURE;
    }
    calculator._shells = std::move(*basis_res);
    calculator.sync_ecp_core_electrons();
    // Every non-single-point workflow takes nuclear gradients (frequencies by
    // finite differences of them), which need the ECP derivative.
    const int ecp_deriv = calculator._calculation == HartreeFock::CalculationType::SinglePoint ? 0 : 1;
    if (auto ecp = HartreeFock::ECP::describe_ecps(calculator._shells, calculator._molecule, ecp_deriv); !ecp)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "ECP :", ecp.error());
        return EXIT_FAILURE;
    }
    else if (!ecp->empty())
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "ECP :", *ecp);
    return EXIT_SUCCESS;
}

// Refuse, by name, the combinations the HF workflows do not support.
static PhaseStatus check_capabilities(
    const HartreeFock::Calculator &calculator)
{
    const auto refused = [](const std::string &tag, const std::expected<void, std::string> &check) {
        if (!check)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, tag, check.error());
        return !check;
    };
    if (refused("Method :", HartreeFock::SCF::validate_method_support(calculator)))
        return EXIT_FAILURE;

    const bool hessian_workflow = HartreeFock::uses_hessian(calculator._calculation);
    if (hessian_workflow && calculator._geometry._hessian == HartreeFock::OptionsGeometry::HessianMethod::Analytic)
        if (auto why = HartreeFock::Freq::analytic_hessian_input_refusal(calculator))
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Frequency :",
                                         "hessian analytic: " + *why + "; use hessian numerical.");
            return EXIT_FAILURE;
        }

    return EXIT_SUCCESS;
}

// Overlap and core Hamiltonian in the working basis, computed or restored from
// the checkpoint, and the initial density a restart supplies.
static PhaseStatus setup_one_electron(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs)
{
    bool loaded_from_checkpoint = false;

    const bool want_checkpoint =
        (calculator._scf._guess == HartreeFock::SCFGuess::ReadDensity ||
         calculator._scf._guess == HartreeFock::SCFGuess::ReadFull);

    if (want_checkpoint)
    {
        // guess full:    load 1e matrices (geometry matches checkpoint) — skips integral recompute
        // guess density: load density only (geometry from input) — integrals recomputed below
        const bool load_1e = (calculator._scf._guess == HartreeFock::SCFGuess::ReadFull);

        if (auto res = HartreeFock::Checkpoint::load(
                calculator, calculator._checkpoint_path, load_1e);
            res)
        {
            // For guess full the 1e matrices are valid → skip recompute.
            // For guess density we still need to compute fresh integrals.
            loaded_from_checkpoint = load_1e;
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :",
                                         std::format("Loaded from {} ({})",
                                                     calculator._checkpoint_path,
                                                     load_1e ? "geometry + density" : "density only"));
            HartreeFock::Logger::blank();
        }
        else
        {
            // ── Cross-basis projection path ────────────────────────────────────
            auto mos_res = HartreeFock::Checkpoint::load_mos(calculator._checkpoint_path);

            if (mos_res && mos_res->nbasis != calculator.working_nbasis())
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :",
                                             std::format("Basis change detected ({} → {}); projecting density",
                                                         mos_res->basis_name, calculator._basis._basis_name));

                // Working-basis 1e matrices in the current (large) basis, then the
                // shared projection (also used by planck-dft).
                auto projected = HartreeFock::SCF::compute_working_one_electron(calculator, shellpairs)
                                     .and_then([&]
                                               { return HartreeFock::SCF::project_checkpoint_density(
                                                     calculator, *mos_res); });
                if (projected)
                {
                    loaded_from_checkpoint = true; // skip the unconditional 1e block below
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :", "Density projection successful");
                    HartreeFock::Logger::blank();
                }
                else
                {
                    // Let the normal 1e block below rebuild the matrices.
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                                 std::format("Projection failed: {} — using H_core guess", projected.error()));
                    calculator._scf._guess = HartreeFock::SCFGuess::HCore;
                    loaded_from_checkpoint = false;
                }
            }
            else
            {
                // Same basis or checkpoint unreadable — full fallback to H_core
                calculator._scf._guess = HartreeFock::SCFGuess::HCore;
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                             std::format("Could not load '{}': {} — computing integrals from scratch",
                                                         calculator._checkpoint_path, res.error()));
            }
        }
    }

    if (!loaded_from_checkpoint)
    {
        HartreeFock::Symmetry::update_integral_symmetry(calculator);
        if (calculator._use_integral_symmetry)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Integral Symmetry :",
                                         std::format("{} signed AO symmetry operations enabled",
                                                     calculator._integral_symmetry_ops.size()));
        }

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "1e Integrals :", "Computing overlap and kinetic energy matrices");

        auto [S, T] = _compute_1e(shellpairs, calculator._shells.nbasis(), calculator._integral._engine,
                                  calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "1e Integrals :", "Overlap and kinetic done");

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "1e Integrals :", "Computing nuclear attraction matrix");
        Eigen::MatrixXd V = _compute_potential(shellpairs, calculator._shells,
                                                        calculator._molecule, calculator._integral._engine,
                                                        calculator._use_integral_symmetry ? &calculator._integral_symmetry_ops : nullptr);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "1e Integrals :", "Nuclear attraction done");
        HartreeFock::Logger::blank();

        // F2 debug dump: CARTESIAN S,T,V (pre cart→sph), where the AO component
        // order is standard and there is no spherical-convention confound. Lets us
        // split kinetic vs nuclear at the f-block vs PySCF int1e_kin/int1e_nuc.
        if (const char *ao_dir = std::getenv("PLANCK_DUMP_AO_INTEGRALS"))
        {
            auto dc = [&](const char *name, const Eigen::MatrixXd &M) {
                std::ofstream f(std::string(ao_dir) + "/" + name + ".txt");
                f.precision(16);
                f << M.rows() << " " << M.cols() << "\n";
                for (int i = 0; i < M.rows(); ++i)
                    for (int j = 0; j < M.cols(); ++j)
                        f << std::scientific << M(i, j) << "\n";
            };
            dc("Scart", S);
            dc("Tcart", T);
            dc("Vcart", V);
        }

        // One-electron integrals are computed in the Cartesian basis. In spherical
        // mode, map them into the (2L+1)-per-shell spherical basis with the block-
        // diagonal transform C: M_sph = C · M_cart · Cᵀ. C was normalized right after
        // the basis was built (above), so diag(_overlap) = 1 and SCF works entirely in
        // the spherical basis. (Step 2.2; the Cartesian path is unchanged.)
        auto S_w = HartreeFock::BasisFunctions::to_working(calculator._shells, S);
        auto H_w = HartreeFock::BasisFunctions::to_working(calculator._shells, T + V);
        if (!S_w || !H_w)
            return std::unexpected(!S_w ? S_w.error() : H_w.error());
        calculator._overlap = std::move(*S_w);
        calculator._hcore = std::move(*H_w);

        // F1 debug dump (env-gated): write the WORKING-basis overlap (spherical
        // after the cart→sph transform, or Cartesian) for f-block inspection vs
        // PySCF. diag must be 1; a contaminated f-transform breaks that.
        if (const char *ao_dir = std::getenv("PLANCK_DUMP_AO_INTEGRALS"))
        {
            auto dumpM = [&](const char *name, const Eigen::MatrixXd &M) {
                std::ofstream f(std::string(ao_dir) + "/" + name + ".txt");
                f.precision(16);
                f << M.rows() << " " << M.cols() << "\n";
                for (int i = 0; i < M.rows(); ++i)
                    for (int j = 0; j < M.cols(); ++j)
                        f << std::scientific << M(i, j) << "\n";
            };
            dumpM("Sw", calculator._overlap);
            dumpM("Hw", calculator._hcore);
            // G1: dump the runtime cart→sph transform C so Python can recompute
            // C·S_cart·Cᵀ / C·H_cart·Cᵀ and check they equal Sw/Hw (same C for both).
            dumpM("Cw", calculator._shells._cart_to_sph);
        }
    }
    return EXIT_SUCCESS;
}

// What the SCF needs besides the integrals: symmetry blocking and the PCM cavity.
static PhaseStatus setup_scf(
    HartreeFock::Calculator &calculator,
    std::optional<HartreeFock::Solvation::PCMState> &pcm_state)
{
    // ── SAO basis for symmetry-blocked Fock diagonalization ──────────────────
    //
    // Suppressed under PCM. The SWIG cavity (src/solvation/pcm.cpp) samples
    // each atomic sphere with a Lebedev grid in the lab frame, which does not
    // carry the molecule's point group, so the reaction potential V_pcm is not
    // symmetry-adapted (docs/PCM_ROTATIONAL_INVARIANCE.md). (The numbers
    // below were measured on the earlier Fibonacci cavity, which had the same
    // property.) SAO block-diagonalization reads only the diagonal irrep
    // blocks of F and silently discards the off-block elements V_pcm puts there:
    // the SCF then converges to a fixed point of a symmetry-PROJECTED problem
    // (ΔE = ΔP = 0 exactly) while ‖FPS-SPF‖ stays pinned at ~4e-5 forever,
    // because the DIIS error is built from the full F. Water/STO-3G/C-PCM gave
    // -74.9516348658 (projected, never converged) vs the true -74.9515732413.
    // Full point-group ERI reduction (_use_full_symmetry, set inside this block)
    // makes the same symmetry-adapted-density assumption, so it goes too.
    const bool pcm_active =
        calculator._solvation._model != HartreeFock::SolvationModel::None;
    if (pcm_active && calculator._molecule._symmetry &&
        calculator._molecule._point_group != "C1")
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning, "SAO Basis :",
            "Disabled: the PCM cavity tessellation is not symmetry-adapted, so "
            "symmetry-blocked diagonalization would project away part of the "
            "reaction field. Running without SAO blocking; MO irrep labels are "
            "unavailable (the PCM wavefunction is genuinely not symmetry-adapted).");
    }
    if (!pcm_active &&
        calculator._molecule._symmetry &&
        calculator._molecule._point_group != "C1" &&
        calculator._molecule._point_group != "Kh" &&
        calculator._molecule._point_group.find("inf") == std::string::npos)
    {
        enable_symmetry_blocking(calculator);
    }

    if (calculator._output._print_matrices)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Overlap Matrix S :", "");
        std::cout << calculator._overlap << "\n";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Core Hamiltonian H :", "");
        std::cout << calculator._hcore << "\n";
        HartreeFock::Logger::blank();
    }

    if (calculator._solvation._model != HartreeFock::SolvationModel::None)
    {
        auto pcm_res = HartreeFock::Solvation::build_pcm_state(calculator);
        if (!pcm_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "PCM Failed :", pcm_res.error());
            return EXIT_FAILURE;
        }
        pcm_state = std::move(*pcm_res);
    }
    return EXIT_SUCCESS;
}

// Converge the RHF, ROHF or UHF equations.
static PhaseStatus converge_scf(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs,
    std::optional<HartreeFock::Solvation::PCMState> &pcm_state)
{
    if (calculator._scf._scf == HartreeFock::SCFType::RHF)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Begin SCF Cycles :", "");
        if (auto res = HartreeFock::SCF::run_rhf(calculator, shellpairs, pcm_state ? &*pcm_state : nullptr); !res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "SCF Failed :", res.error());
            return EXIT_FAILURE;
        }
    }
    else if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Begin ROHF SCF Cycles :", "");
        if (auto res = HartreeFock::SCF::run_rohf(calculator, shellpairs, pcm_state ? &*pcm_state : nullptr); !res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "SCF Failed :", res.error());
            return EXIT_FAILURE;
        }
    }
    else
    {
        HartreeFock::SCF::warn_open_shell_hcore_guess(calculator);
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Begin UHF SCF Cycles :", "");
        if (auto res = HartreeFock::SCF::run_uhf(calculator, shellpairs, pcm_state ? &*pcm_state : nullptr); !res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "SCF Failed :", res.error());
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}

// Optional: build the orbital Hessian, look for negative eigenvalues, and
// optionally rotate along the lowest unstable mode and re-converge SCF. A
// follow can land on another saddle (NO2 / STO-3G ROHF takes two), so the
// analysis is repeated after each one, up to kMaxFollows.
static void check_stability(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs)
{
    constexpr int kMaxFollows = 4;
    for (int follows = 0;; ++follows)
    {
        const auto reference = calculator._scf._scf; // a triplet follow makes RHF UHF
        auto stab_res = reference == HartreeFock::SCFType::RHF
                            ? HartreeFock::SCF::analyze_rhf_stability(calculator, shellpairs)
                        : reference == HartreeFock::SCFType::ROHF
                            ? HartreeFock::SCF::analyze_rohf_stability(calculator, shellpairs)
                            : HartreeFock::SCF::analyze_uhf_stability(calculator, shellpairs);
        if (!stab_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         "Stability :", "Skipped: " + stab_res.error());
            return;
        }
        log_stability_report(*stab_res);
        if (!stab_res->any_unstable)
            return;
        if (!calculator._scf._stability_follow)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning, "Stability :",
                "Wavefunction is unstable. Set 'stability_follow true' to "
                "rotate and re-converge.");
            return;
        }
        if (follows == kMaxFollows)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning, "Stability :",
                std::format("Still unstable after {} follows; stopping.", kMaxFollows));
            return;
        }

        // Pick which unstable channel to follow. When the RHF→UHF (triplet
        // external) channel is unstable, prefer it: the promotion to UHF is
        // the most general escape and is what users almost always mean.
        // Otherwise follow the unstable channel with the most negative
        // eigenvalue.
        const auto &channels = stab_res->channels;
        std::size_t pick = channels.size();
        for (std::size_t k = 0; k < channels.size(); ++k)
            if (channels[k].is_unstable &&
                channels[k].label.find("RHF -> UHF") != std::string::npos)
            {
                pick = k;
                break;
            }
        if (pick == channels.size())
        {
            pick = 0;
            for (std::size_t k = 1; k < channels.size(); ++k)
                if (channels[k].is_unstable &&
                    channels[k].lowest_eigenvalue < channels[pick].lowest_eigenvalue)
                    pick = k;
        }

        auto follow_res = HartreeFock::SCF::follow_instability_and_rerun(
            calculator, shellpairs, channels[pick]);
        if (!follow_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         "Stability :",
                                         "Follow failed: " + follow_res.error());
            return;
        }
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Stability :",
            std::format("Re-converged after follow: E = {:.10f} Eh", *follow_res));
    }
}

// Irrep labels of the MOs, when the molecule has symmetry.
static void assign_mo_labels(
    HartreeFock::Calculator &calculator)
{
    // Assign irrep labels when molecule has non-trivial symmetry.
    // When SAO blocking is active, labels are already filled during SCF.
    if (calculator._molecule._symmetry && !calculator._use_sao_blocking)
    {
        if (auto symm_res = HartreeFock::Symmetry::assign_mo_symmetry(calculator); !symm_res)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         "MO Symmetry :", std::format("Skipped: {}", symm_res.error()));
    }
}

// Populations, ESP, multipoles and polarizability of the converged density.
static void log_properties(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs,
    std::optional<HartreeFock::Solvation::PCMState> &pcm_state)
{
    log_population_report(calculator);
    // Apparent charges for `include_reaction_field`. evaluate_pcm_reaction_field
    // is a pure function of (state, density), so the converged charges come back
    // from one post-SCF call -- nothing had to be cached during the SCF.
    std::optional<Eigen::VectorXd> esp_apparent_charges;
    if (calculator._esp._enabled && calculator._esp._include_reaction_field &&
        pcm_state && pcm_state->enabled())
    {
        const Eigen::MatrixXd pcm_density = HartreeFock::Solvation::pcm_total_density(calculator);

        auto pcm = HartreeFock::Solvation::evaluate_pcm_reaction_field(
            calculator, shellpairs, *pcm_state, pcm_density);
        if (!pcm)
            // Degrade to the solute potential; log_esp_report labels whichever
            // quantity it actually printed.
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning, "ESP Reaction Field :",
                "unavailable: " + pcm.error());
        else
            esp_apparent_charges = std::move(pcm->apparent_charges);
    }

    HartreeFock::SCF::log_esp_report(
        calculator, shellpairs,
        pcm_state ? &pcm_state->surface_points : nullptr,
        esp_apparent_charges ? &*esp_apparent_charges : nullptr);
    log_multipole_report(calculator, shellpairs);
    if (calculator._output._polarizability)
        HartreeFock::Properties::log_polarizability_report(calculator, shellpairs);
}

// Independent of the post-HF method: when an output path is configured, hand
// the converged MO-basis Hamiltonian off to an external FCI/DMRG/selected-CI
// solver. Done before the post-HF dispatch so it runs even with
// `correlation none`, and shares the same SCF orbitals any in-house FCI uses.
static PhaseStatus export_fcidump(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs)
{
    auto dump_res = HartreeFock::IO::write_fcidump(
        calculator,
        [&](const Eigen::MatrixXd &C)
        {
            std::vector<double> eri_local;
            const std::vector<double> &eri = HartreeFock::Correlation::ensure_eri(
                calculator, shellpairs, eri_local, "FCIDUMP :");
            return HartreeFock::Correlation::transform_eri_internal(
                eri, calculator.working_nbasis(), C);
        },
        calculator._active_space.fcidump_path);
    if (!dump_res)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error,
                                     "FCIDUMP : Failed :", dump_res.error());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

// Analytic nuclear gradient at the input geometry.
static PhaseStatus run_gradient(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs,
    std::optional<HartreeFock::Solvation::PCMState> &pcm_state)
{
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient :", "Computing analytic nuclear gradient");

    Eigen::MatrixXd grad;
    const bool mp2 = calculator._correlation == HartreeFock::PostHF::RMP2 ||
                     calculator._correlation == HartreeFock::PostHF::UMP2;
    if (mp2 && calculator._scf._scf == HartreeFock::SCFType::ROHF)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient :",
                                     "Using analytic ROMP2 gradient (semicanonical orbital Lagrangian + ROHF Z-vector)");
        auto grad_res = HartreeFock::Gradient::compute_romp2_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else if (calculator._correlation == HartreeFock::PostHF::RMP2)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient :",
                                     "Using analytic RMP2 gradient (relaxed density + pair density + Z-vector)");
        auto grad_res = HartreeFock::Gradient::compute_rmp2_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else if (calculator._correlation == HartreeFock::PostHF::UMP2)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient :",
                                     "Using analytic UMP2 gradient (spin-resolved density + pair density)");
        auto grad_res = HartreeFock::Gradient::compute_ump2_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else if (calculator._correlation == HartreeFock::PostHF::CASSCF)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient :",
                                     "Using analytic state-specific CASSCF gradient");
        auto grad_res = HartreeFock::Gradient::compute_casscf_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else if (calculator._correlation != HartreeFock::PostHF::None)
    {
        // Never fall through to the SCF gradient below.
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :",
                                     "This post-HF method has no nuclear gradient");
        return EXIT_FAILURE;
    }
    else if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
    {
        auto grad_res = HartreeFock::Gradient::compute_rohf_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else if (calculator._info._scf.is_uhf)
    {
        auto grad_res = HartreeFock::Gradient::compute_uhf_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    else
    {
        auto grad_res = HartreeFock::Gradient::compute_rhf_gradient(calculator, shellpairs);
        if (!grad_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", grad_res.error());
            return EXIT_FAILURE;
        }
        grad = std::move(*grad_res);
    }
    // C-PCM geometry response (docs/PCM_GEOMETRY.md step 4); zero
    // without solvation. io.cpp admits PCM gradients for RHF/UHF only.
    {
        auto pcm_grad = HartreeFock::Gradient::pcm_gradient(
            calculator, shellpairs, pcm_state ? &*pcm_state : nullptr);
        if (!pcm_grad)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Gradient :", pcm_grad.error());
            return EXIT_FAILURE;
        }
        grad += *pcm_grad;
    }
    calculator._results.gradient = grad;

    log_gradient_report(grad);
    return EXIT_SUCCESS;
}

// Constrained optimization needs internal coordinates and a Z-matrix.
static PhaseStatus check_constraints(
    HartreeFock::Calculator &calculator)
{
    if (calculator._opt_coords != HartreeFock::OptCoords::Internal)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Constraints :",
                                     "Constrained optimization requires opt_coords internal");
        return EXIT_FAILURE;
    }
    if (calculator._geometry._type != HartreeFock::CoordType::ZMatrix)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Constraints :",
                                     "Constrained optimization requires coord_type zmatrix");
        return EXIT_FAILURE;
    }
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Constraints :",
                                 std::format("{} constraint(s) active", calculator._constraints.size()));
    return EXIT_SUCCESS;
}

// The method's Hessian: CASSCF follows its solution, everything else takes the
// `hessian` keyword's choice.
static std::expected<HartreeFock::Freq::HessianResult, std::string> compute_method_hessian(
    HartreeFock::Calculator &calculator,
    const std::string &label)
{
    if (calculator._correlation != HartreeFock::PostHF::CASSCF)
        return HartreeFock::Freq::compute_selected_hessian(calculator, label);
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, label,
                                 "Computing semi-numerical Hessian (analytic CASSCF gradients)");
    return HartreeFock::Correlation::compute_casscf_hessian(calculator);
}

// Hessian, then a step along its largest imaginary mode. Sets displaced when
// there is one to follow, so that the geometry optimization runs from there.
static PhaseStatus follow_imaginary_mode(
    HartreeFock::Calculator &calculator,
    bool &displaced)
{
    HartreeFock::Logger::blank();
    auto freq_result = compute_method_hessian(calculator, "Imaginary Follow :");
    if (!freq_result)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error,
                                     "Imaginary Follow :", freq_result.error());
        return EXIT_FAILURE;
    }

    // Store for completeness
    calculator._results.hessian = freq_result->hessian;
    calculator._results.frequencies = freq_result->frequencies;
    calculator._results.normal_modes = freq_result->normal_modes;
    calculator._results.vibrational_symmetry = freq_result->mode_symmetry;
    calculator._results.zpe = freq_result->zpe;

    if (freq_result->n_imaginary == 0)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                     "Imaginary Follow :",
                                     "No imaginary frequencies found — structure is a minimum; skipping optimization.");
    }
    else
    {
        // frequencies[] is sorted ascending; imaginary modes are negative and first.
        // Scan to find the one with the largest absolute value.
        int imag_idx = 0;
        double max_abs = std::abs(freq_result->frequencies[0]);
        for (int i = 1; i < freq_result->n_vib; ++i)
        {
            if (freq_result->frequencies[i] >= 0.0)
                break;
            const double a = std::abs(freq_result->frequencies[i]);
            if (a > max_abs)
            {
                max_abs = a;
                imag_idx = i;
            }
        }

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                     "Imaginary Follow :",
                                     std::format("{} imaginary mode(s); following mode {} ({:.2f}i cm\u207b\u00b9), step {:.4f} Bohr",
                                                 freq_result->n_imaginary, imag_idx + 1,
                                                 -freq_result->frequencies[imag_idx],
                                                 calculator._imag_follow_step));

        // Displace _standard (Bohr) along the chosen mode column.
        // normal_modes is 3N×n_vib, unit-norm Cartesian columns, mass-unweighted.
        const std::size_t N_if = calculator._molecule.natoms;
        const double stp = calculator._imag_follow_step;
        for (std::size_t a = 0; a < N_if; ++a)
            for (int d = 0; d < 3; ++d)
                calculator._molecule._standard(a, d) +=
                    stp * freq_result->normal_modes(static_cast<int>(a) * 3 + d, imag_idx);

        // Keep all three coordinate frames in sync
        calculator.sync_coordinate_frames_from_standard();

        // Log displaced geometry
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                     "Displaced Geometry (Angstrom) :", "");
        for (std::size_t a = 0; a < N_if; ++a)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                         std::format("  Atom {:3d}:  {:14d}  {:14.8f}  {:14.8f}  {:14.8f}",
                                                     static_cast<int>(a + 1),
                                                     static_cast<int>(calculator._molecule.atomic_numbers[a]),
                                                     calculator._molecule.coordinates(a, 0),
                                                     calculator._molecule.coordinates(a, 1),
                                                     calculator._molecule.coordinates(a, 2)));
        HartreeFock::Logger::blank();

        displaced = true;
    }
    return EXIT_SUCCESS;
}

// The orthogonal matrix that carries the centred geometry `from` onto `to`, both
// natoms × 3 and the same molecule. An axis no atom extends along (a planar or
// linear molecule) is mapped arbitrarily; a gradient has no component there.
static Eigen::Matrix3d frame_rotation(const Eigen::MatrixXd &from, const Eigen::MatrixXd &to)
{
    const Eigen::MatrixXd a = from.rowwise() - from.colwise().mean();
    const Eigen::MatrixXd b = to.rowwise() - to.colwise().mean();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(Eigen::Matrix3d(b.transpose() * a),
                                                Eigen::ComputeFullU | Eigen::ComputeFullV);
    return svd.matrixU() * svd.matrixV().transpose();
}

// Final SCF at the optimized geometry with symmetry enabled.
// Run detectSymmetry on the converged structure, then rebuild
// basis/integrals/SCF and print the point group and MO table.
static void run_final_symmetry_scf(
    HartreeFock::Calculator &calculator)
{
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                 "Final Symmetry SCF :", "Re-running SCF at optimized geometry with symmetry");
    HartreeFock::Logger::blank();

    // Detect point group of the optimized structure
    const Eigen::MatrixXd optimizer_frame = calculator._molecule._standard;
    if (auto res = HartreeFock::Symmetry::detectSymmetry(
            calculator._molecule,
            calculator._geometry._units);
        !res)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                     "Symmetry Detection :", std::format("Failed: {} — skipping symmetry SCF", res.error()));
    }
    else
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                     "Point Group :", calculator._molecule._point_group);
        HartreeFock::Logger::blank();

        // The optimizer's gradient turns with the molecule: the results JSON
        // reports it beside the reoriented coordinates.
        if (auto &gradient = calculator._results.gradient; gradient.size() != 0)
            gradient = (gradient * frame_rotation(optimizer_frame, calculator._molecule._standard).transpose()).eval();

        // Move to the symmetry-reoriented standard frame, from a fresh guess.
        // The geometry is the optimized one, only reoriented, so the
        // optimization's results stay published; the symmetric SCF below
        // replaces its SCF energy.
        auto optimized = std::move(calculator._results);
        auto sym_move = HartreeFock::SCF::move_to_geometry(
            calculator, HartreeFock::SCF::DensityReuse::None);
        calculator._results = std::move(optimized);
        if (!sym_move)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         "Final Symmetry SCF :", sym_move.error());
            return;
        }
        std::vector<HartreeFock::ShellPair> sp_sym = std::move(sym_move->shell_pairs);

        // The final SCF runs in the symmetry-reoriented frame, so the PCM
        // cavity is rebuilt there (a disabled state without solvation);
        // without it a PCM optimization would end on a gas-phase energy.
        auto pcm_sym = HartreeFock::Solvation::build_pcm_state(calculator);
        if (!pcm_sym)
        {
            HartreeFock::Logger::logging(
                HartreeFock::LogLevel::Warning,
                "Final Symmetry SCF :",
                std::format("PCM setup failed: {}", pcm_sym.error()));
            return;
        }

        // Try SAO symmetry blocking. Suppressed under PCM for the same reason
        // as the startup path above: the cavity is not symmetry-adapted.
        if (calculator._solvation._model == HartreeFock::SolvationModel::None &&
            calculator._molecule._point_group != "C1" &&
            calculator._molecule._point_group != "Kh" &&
            calculator._molecule._point_group.find("inf") == std::string::npos)
        {
            enable_symmetry_blocking(calculator);
        }

        // Run SCF
        std::expected<void, std::string> scf_sym_res;
        if (calculator._scf._scf == HartreeFock::SCFType::UHF)
            scf_sym_res = HartreeFock::SCF::run_uhf(calculator, sp_sym, &*pcm_sym);
        else if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
            scf_sym_res = HartreeFock::SCF::run_rohf(calculator, sp_sym, &*pcm_sym);
        else
            scf_sym_res = HartreeFock::SCF::run_rhf(calculator, sp_sym, &*pcm_sym);

        if (!scf_sym_res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                         "Final Symmetry SCF :",
                                         std::format("SCF failed: {}", scf_sym_res.error()));
        }
        else
        {
            assign_mo_labels(calculator);
            log_mo_table(calculator);

            HartreeFock::Logger::converged_energy(calculator._results.total_energy, calculator._nuclear_repulsion);
            log_multipole_report(calculator, sp_sym);
            HartreeFock::Logger::blank();

            // ── Save checkpoint with optimized geometry ───────────────────
            // Re-save after the final symmetry SCF so the checkpoint holds
            // the converged geometry, the symmetry-frame density, and has
            // has_opt_coords = 1.  This allows "guess full" on a later run.
            if (calculator._scf._save_checkpoint)
            {
                if (auto cres = HartreeFock::Checkpoint::save(
                        calculator, calculator._checkpoint_path);
                    cres)
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                                 "Checkpoint :", std::format("Updated with optimized geometry: {}", calculator._checkpoint_path));
                else
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                                 "Checkpoint :", std::format("Save failed: {}", cres.error()));
            }
        }
    }
}

// CASSCF follows its own solution across geometries; every other method uses
// Opt::run_scf_gradient, which an empty runner selects.
static std::expected<HartreeFock::Opt::GradientRunner, std::string> method_gradient_runner(
    HartreeFock::Calculator &calculator)
{
    if (calculator._correlation != HartreeFock::PostHF::CASSCF)
        return HartreeFock::Opt::GradientRunner{};
    return HartreeFock::Correlation::casscf_gradient_runner(calculator);
}

// After an optimization: the symmetry SCF at the result, or for CASSCF the
// optimized wavefunction kept and checkpointed.
static void finish_at_optimized_geometry(
    HartreeFock::Calculator &calculator)
{
    if (calculator._correlation == HartreeFock::PostHF::CASSCF)
    {
        // The symmetry SCF would publish the Hartree-Fock energy over the CASSCF
        // one and rotate the frame away from the CASSCF orbitals.
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Final Symmetry SCF :",
                                     "Skipped: the optimized CASSCF wavefunction is kept");
        if (calculator._scf._save_checkpoint)
            if (auto res = HartreeFock::Checkpoint::save(calculator, calculator._checkpoint_path); !res)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                             std::format("Save failed: {}", res.error()));
        return;
    }
    run_final_symmetry_scf(calculator);
}

// Optimize the geometry and report it.
static PhaseStatus run_geometry_optimization(
    HartreeFock::Calculator &calculator)
{
    const bool use_ic = (calculator._opt_coords == HartreeFock::OptCoords::Internal);
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Geometry Optimization :",
                                 use_ic ? "Starting IC-BFGS optimizer" : "Starting L-BFGS optimizer");
    HartreeFock::Logger::blank();

    auto runner = method_gradient_runner(calculator);
    if (!runner)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Geometry Optimization :", runner.error());
        return EXIT_FAILURE;
    }
    auto opt_result = *runner ? (use_ic ? HartreeFock::Opt::run_geomopt_ic(calculator, *runner)
                                        : HartreeFock::Opt::run_geomopt(calculator, *runner))
                      : use_ic ? HartreeFock::Opt::run_geomopt_ic(calculator)
                               : HartreeFock::Opt::run_geomopt(calculator);
    if (!opt_result)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Geometry Optimization :",
                                     opt_result.error());
        return EXIT_FAILURE;
    }

    log_geometry_optimization_report(calculator, *opt_result);
    finish_at_optimized_geometry(calculator);
    return EXIT_SUCCESS;
}

// Harmonic frequencies, normal modes and the vibrational spectrum.
// `out`, when given, receives the Hessian and its vibrational analysis.
static PhaseStatus run_frequencies(
    HartreeFock::Calculator &calculator,
    HartreeFock::Freq::HessianResult *out = nullptr)
{
    // Ensure gradient has been computed for the reference geometry.
    // (For a frequency-only run the analytic gradient was not computed above;
    //  the Hessian routine will call _run_sp_gradient_freq internally which
    //  also updates _gradient, so we don't need a separate gradient call here.)

    HartreeFock::Logger::blank();
    auto freq_result = compute_method_hessian(calculator, "Frequency :");
    if (!freq_result)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error,
                                     "Frequency Failed :", freq_result.error());
        return EXIT_FAILURE;
    }

    HartreeFock::Freq::store_hessian_result(calculator, *freq_result);
    log_frequency_report(calculator, *freq_result);
    if (out)
        *out = std::move(*freq_result);
    return EXIT_SUCCESS;
}

// The reaction path (docs/IRC_SCOPE.md step 2) from the saddle at the current
// geometry, whose frequency run is `ts`: GS2 both ways, endpoint minima, and
// the path, the TS frequencies and the endpoints on the results.
static PhaseStatus run_reaction_path(
    HartreeFock::Calculator &calculator,
    const HartreeFock::Freq::HessianResult &ts)
{
    auto runner = method_gradient_runner(calculator);
    if (!runner)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "IRC :", runner.error());
        return EXIT_FAILURE;
    }
    HartreeFock::Logger::blank();
    auto path = HartreeFock::Opt::run_irc(calculator, *runner ? *runner : HartreeFock::Opt::scf_gradient_runner(), ts);
    if (!path)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "IRC :", path.error());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

// The IRC from the input geometry: its Hessian, the saddle check, the path.
static PhaseStatus run_irc_from_input(
    HartreeFock::Calculator &calculator)
{
    HartreeFock::Freq::HessianResult ts;
    if (auto status = run_frequencies(calculator, &ts); stopped(status))
        return status;
    return run_reaction_path(calculator, ts);
}

// Transition-state search (docs/IRC_SCOPE.md step 1): the Hessian at the
// start, P-RFO, the symmetry SCF, then a frequency run that must find exactly
// one imaginary mode.
static PhaseStatus run_transition_state(
    HartreeFock::Calculator &calculator)
{
    const auto failed = [](const std::string &why) {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Transition State :", why);
        return EXIT_FAILURE;
    };
    HartreeFock::Logger::blank();
    auto start = compute_method_hessian(calculator, "Transition State :");
    if (!start)
        return failed(start.error());
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Transition State :",
                                 std::format("P-RFO from a starting Hessian with {} imaginary mode(s)",
                                             start->n_imaginary));
    HartreeFock::Logger::blank();

    auto runner = method_gradient_runner(calculator);
    if (!runner)
        return failed(runner.error());
    auto ts = *runner ? HartreeFock::Opt::run_tsopt(calculator, *runner, start->hessian)
                      : HartreeFock::Opt::run_tsopt(calculator, start->hessian);
    if (!ts)
        return failed(ts.error());
    log_geometry_optimization_report(calculator, *ts);
    if (!ts->converged)
        return failed("the saddle search did not converge; no frequency check was run.");

    finish_at_optimized_geometry(calculator);
    HartreeFock::Freq::HessianResult freq;
    if (auto status = run_frequencies(calculator, &freq); stopped(status))
        return status;
    if (auto mode = HartreeFock::Opt::saddle_mode(freq); !mode)
        return failed("the stationary point " + mode.error());
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Transition State :",
                                 std::format("First-order saddle point, imaginary frequency {:.2f}i cm\u207b\u00b9",
                                             -freq.frequencies.minCoeff()));
    if (calculator._calculation == HartreeFock::CalculationType::TsIrc)
        return run_reaction_path(calculator, freq);
    return EXIT_SUCCESS;
}

// Read the basis and converge the SCF for a molecule whose frame is set. This is
// the reference every workflow starts from, and each counterpoise fragment.
static PhaseStatus converge_reference(
    HartreeFock::Calculator &calculator,
    std::vector<HartreeFock::ShellPair> &shellpairs,
    std::optional<HartreeFock::Solvation::PCMState> &pcm_state)
{
    const bool qmc_profile = calculator._correlation == HartreeFock::PostHF::FCIQMC &&
                             calculator._fciqmc.profile;
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_time = [qmc_profile] {
        return qmc_profile ? ProfileClock::now() : ProfileClock::time_point{};
    };
    const auto basis_start = profile_time();

    if (auto status = read_basis(calculator); stopped(status))
        return status;
    if (auto status = check_capabilities(calculator); stopped(status))
        return status;

    // Now initialize SCF data structures
    if (auto ready = calculator.initialize(); !ready)
        return std::unexpected(ready.error());
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Basis Construction :", std::format("Generated {} Shells and {} contracted functions", calculator._shells.nshells(), calculator._shells.nbasis()));

    // Now generate shell pairs
    shellpairs = build_shellpairs(calculator._shells);
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Number of Shell pairs :", shellpairs.size());
    HartreeFock::Logger::blank();

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "SCF Mode :", map_enum<HartreeFock::SCFMode>(calculator._scf._mode));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Nuclear Repulsion :", std::format("{:.10f} Eh", calculator._nuclear_repulsion));
    HartreeFock::Logger::blank();

    const auto one_electron_start = profile_time();
    if (auto status = setup_one_electron(calculator, shellpairs); stopped(status))
        return status;

    const auto scf_setup_start = profile_time();
    if (auto status = setup_scf(calculator, pcm_state); stopped(status))
        return status;

    const auto scf_start = profile_time();
    if (auto status = converge_scf(calculator, shellpairs, pcm_state); stopped(status))
        return status;

    if (qmc_profile)
    {
        using Seconds = std::chrono::duration<double>;
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "FCIQMC_PROFILE:",
            std::format("phase=hf basis_setup_s={:.6f} one_electron_s={:.6f} "
                        "scf_setup_s={:.6f} scf_s={:.6f}",
                        Seconds(one_electron_start - basis_start).count(),
                        Seconds(scf_setup_start - one_electron_start).count(),
                        Seconds(scf_start - scf_setup_start).count(),
                        Seconds(ProfileClock::now() - scf_start).count()));
    }

    return EXIT_SUCCESS;
}

// One counterpoise fragment: the same reference and post-HF method as a full run.
static std::expected<double, std::string> fragment_energy(HartreeFock::Calculator &fragment)
{
    std::vector<HartreeFock::ShellPair> shellpairs;
    std::optional<HartreeFock::Solvation::PCMState> pcm_state;
    auto status = converge_reference(fragment, shellpairs, pcm_state);
    if (!stopped(status))
        status = HartreeFock::Correlation::run_post_hf(fragment, shellpairs);
    if (!status)
        return std::unexpected(status.error());
    if (stopped(status))
        return std::unexpected("see the error above");
    return fragment.current_total_energy();
}

std::expected<int, std::string> HartreeFock::Driver::run(
    HartreeFock::Calculator &calculator,
    [[maybe_unused]] const std::string &input_file,
    const std::string &json_path)
{
    const auto program_start = SystemClock::now(); // Start time
    // The caller (main) has already parsed the input into `calculator` and
    // derived the checkpoint path; this driver owns the workflow from here.

    if (auto request = HartreeFock::SCF::validate_request_support(calculator); !request)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Request :", request.error());
        return EXIT_FAILURE;
    }

    // Convert input coordinates to Bohr immediately — must happen before symmetry
    // detection and basis reading, both of which need _coordinates in Bohr.
    calculator.prepare_coordinates();

    // ── Counterpoise / BSSE: self-contained multi-SCF driver ────────────────────
    // When a %begin_bsse section is present, run the Boys–Bernardi counterpoise
    // procedure (dimer + monomers + ghosted monomers) and exit. It builds and runs
    // its own sub-calculations off the parent Calculator, so it must precede the
    // single-calculation checkpoint / symmetry / basis setup below. _coordinates
    // are already in Bohr (prepare_coordinates above), which the CP sub-calc
    // builder relies on.
    if (calculator._bsse._enabled)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :",
                                     "BSSE counterpoise correction requested");
        auto res = HartreeFock::BSSE::run_counterpoise(calculator, fragment_energy);
        if (!res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "Counterpoise Failed :", res.error());
            return EXIT_FAILURE;
        }
        if (!json_path.empty())
            if (auto written = HartreeFock::BSSE::dump_counterpoise_json(calculator, *res, json_path, "hartree-fock"); !written)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "JSON Output Failed :", written.error());
                return EXIT_FAILURE;
            }
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :", "Done");
        return EXIT_SUCCESS;
    }

    bool preserve_checkpoint_ao_frame = false;
    if (calculator._scf._guess == HartreeFock::SCFGuess::ReadFull)
    {
        if (auto status = restore_checkpoint_geometry(calculator, preserve_checkpoint_ao_frame); stopped(status))
            return status;
    }

    log_input_options(calculator);
    if (auto status = setup_symmetry(calculator, preserve_checkpoint_ao_frame); stopped(status))
        return status;
    std::vector<HartreeFock::ShellPair> shellpairs;
    std::optional<HartreeFock::Solvation::PCMState> pcm_state;
    if (auto status = converge_reference(calculator, shellpairs, pcm_state); stopped(status))
        return status;

    if (calculator._scf._stability_check && calculator._info._is_converged)
    {
        check_stability(calculator, shellpairs);
    }

    if (calculator._info._is_converged)
    {
        assign_mo_labels(calculator);
        log_mo_table(calculator);
    }

    // ── Save checkpoint ───────────────────────────────────────────────────────
    if (calculator._scf._save_checkpoint && calculator._info._is_converged)
    {
        if (auto res = HartreeFock::Checkpoint::save(calculator, calculator._checkpoint_path); res)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :",
                                         std::format("Saved to {}", calculator._checkpoint_path));
        else
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                         std::format("Save failed: {}", res.error()));
    }

    HartreeFock::Logger::converged_energy(calculator._results.total_energy, calculator._nuclear_repulsion);
    log_properties(calculator, shellpairs, pcm_state);

    if (calculator._info._is_converged && !calculator._active_space.fcidump_path.empty())
    {
        if (auto status = export_fcidump(calculator, shellpairs); stopped(status))
            return status;
    }

    if (calculator._info._is_converged)
    {
        if (auto status = HartreeFock::Correlation::run_post_hf(calculator, shellpairs); stopped(status))
            return status;
    }

    if (calculator._info._is_converged &&
        (calculator._calculation == HartreeFock::CalculationType::Gradient ||
         calculator._calculation == HartreeFock::CalculationType::GeomOpt))
    {
        if (auto status = run_gradient(calculator, shellpairs, pcm_state); stopped(status))
            return status;
    }

    if (!calculator._constraints.empty())
    {
        if (auto status = check_constraints(calculator); stopped(status))
            return status;
    }

    bool imag_follow_armed = false;
    if (calculator._info._is_converged &&
        calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow)
    {
        if (auto status = follow_imaginary_mode(calculator, imag_follow_armed); stopped(status))
            return status;
    }

    if (calculator._info._is_converged &&
        (calculator._calculation == HartreeFock::CalculationType::GeomOpt ||
         calculator._calculation == HartreeFock::CalculationType::GeomOptFrequency ||
         (calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow && imag_follow_armed)))
    {
        if (auto status = run_geometry_optimization(calculator); stopped(status))
            return status;
    }

    if (calculator._info._is_converged &&
        (calculator._calculation == HartreeFock::CalculationType::TransitionState ||
         calculator._calculation == HartreeFock::CalculationType::TsIrc))
    {
        if (auto status = run_transition_state(calculator); stopped(status))
            return status;
    }

    if (calculator._info._is_converged && calculator._calculation == HartreeFock::CalculationType::Irc)
    {
        if (auto status = run_irc_from_input(calculator); stopped(status))
            return status;
    }

    if (calculator._info._is_converged &&
        (calculator._calculation == HartreeFock::CalculationType::Frequency ||
         calculator._calculation == HartreeFock::CalculationType::GeomOptFrequency))
    {
        if (auto status = run_frequencies(calculator); stopped(status))
            return status;
    }

    if (!json_path.empty())
    {
        if (auto res = HartreeFock::IO::dump_results_json(calculator, json_path, "hartree-fock"); !res)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Error, "JSON Output Failed :", res.error());
            return EXIT_FAILURE;
        }
    }

    const auto program_end = SystemClock::now();
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Wall Time :", std::format("{:.3f} s", std::chrono::duration<double>(program_end - program_start).count()));
    return EXIT_SUCCESS;
}
