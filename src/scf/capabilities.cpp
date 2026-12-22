#include "scf/capabilities.h"

#include <algorithm>
#include <numeric>
#include <utility>

#include "io/logging.h"

std::expected<void, std::string> HartreeFock::SCF::validate_request_support(
    const HartreeFock::Calculator &calculator)
{
    const auto calc = calculator._calculation;
    const bool single_point = calc == HartreeFock::CalculationType::SinglePoint;
    const bool rohf = calculator._scf._scf == HartreeFock::SCFType::ROHF;
    const bool pcm = calculator._solvation._model != HartreeFock::SolvationModel::None;
    const bool correlated = calculator._correlation != HartreeFock::PostHF::None;

    if (calculator._molecule.has_electric_field())
    {
        // The field term has no nuclear gradient yet (it needs dipole
        // derivative integrals), and a full restart reuses the checkpoint's
        // H_core, which carries whatever field it was written with.
        if (!single_point)
            return std::unexpected(
                "electric_field is currently available only for single-point energies; "
                "gradients, geometry optimization and frequencies in a field are not implemented.");
        if (calculator._scf._guess == HartreeFock::SCFGuess::ReadFull)
            return std::unexpected(
                "electric_field cannot be combined with guess full (the checkpoint's core "
                "Hamiltonian would be reused); use guess density.");
        if (calculator._bsse._enabled)
            return std::unexpected("electric_field is not supported with counterpoise (bsse).");
    }

    if (calculator._output._polarizability)
    {
        // docs/IR_RAMAN_SPECTRA.md: SCF (CPHF, step 2) and KS (CPKS, step 3)
        // single points.
        if (!single_point)
            return std::unexpected("polarizability is currently available only for single-point calculations.");
        if (rohf)
            return std::unexpected("polarizability is not supported for ROHF (no ROHF orbital Hessian).");
        if (pcm)
            return std::unexpected("polarizability is not supported with PCM (the CPHF operator has no PCM response).");
    }

    if (calculator._output._laser_wavelength_nm > 0.0 && !calculator._output._polarizability &&
        !calculator._output._raman)
        return std::unexpected("laser_wavelength applies to polarizability or raman; set one of them.");

    if (calculator._output._raman)
    {
        // docs/IR_RAMAN_SPECTRA.md step 5: the static α (CPHF/CPKS) at every
        // displaced geometry of a frequency run, so its refusals apply.
        if (calc != HartreeFock::CalculationType::Frequency &&
            calc != HartreeFock::CalculationType::GeomOptFrequency)
            return std::unexpected("raman needs calculation frequency (or geomoptfreq).");
        if (rohf)
            return std::unexpected("raman is not supported for ROHF (no ROHF orbital Hessian for the polarizability).");
        if (pcm)
            return std::unexpected("raman is not supported with PCM (the CPHF operator has no PCM response).");
        if (correlated)
            return std::unexpected("raman is available for HF and KS references only (a correlated "
                                   "polarizability is not implemented).");
    }

    // Counterpoise runs five single points with the same options
    // (BSSE::run_counterpoise, docs/HF_COUNTERPOISE_SCOPE.md), so whatever means
    // something else in a fragment than in the dimer is refused.
    if (calculator._bsse._enabled)
    {
        const auto method = calculator._correlation;
        // One mp2_frozen entry is a count; the fragments' counts must add up to it.
        const auto &frozen = calculator._mp2.frozen;
        const int frozen_count = frozen.size() == 1 ? frozen[0] : 0;
        const auto &fragment_frozen = calculator._bsse._frozen;
        const int fragment_frozen_sum = std::accumulate(fragment_frozen.begin(), fragment_frozen.end(), 0);
        const auto &multiplicities = calculator._bsse._multiplicities;
        const bool open_shell_fragment =
            std::any_of(multiplicities.begin(), multiplicities.end(), [](int m) { return m > 1; });
        const char *refused =
            !single_point ? "a calculation other than energy"
            : method == HartreeFock::PostHF::CASSCF || method == HartreeFock::PostHF::RASSCF
                ? "CASSCF or RASSCF (each fragment needs its own active space)"
            : method == HartreeFock::PostHF::FCIQMC ? "FCIQMC (its error bar hides the superposition error)"
            : calculator._output._polarizability    ? "polarizability"
            : calculator._scf._stability_check || calculator._scf._stability_follow ? "stability analysis"
            : !calculator._active_space.fcidump_path.empty()                         ? "fcidump"
            : calculator._scf._ri_jk || calculator._mp2.use_ri ? "RI (fitting functions on ghost atoms are not validated)"
            : frozen.size() > 1 ? "an mp2_frozen orbital list (give a count, and each fragment's in a `frozen a b` line)"
            : frozen_count != 0 && fragment_frozen.empty()
                ? "mp2_frozen without a `frozen a b` line in %begin_bsse (each fragment needs its own frozen core)"
            : fragment_frozen_sum != frozen_count ? "a `frozen a b` line whose counts do not add up to mp2_frozen"
            : correlated && open_shell_fragment && calculator._scf._scf == HartreeFock::SCFType::RHF
                ? "a correlated method on an rhf reference with an open-shell fragment (use scf_type uhf and the "
                  "unrestricted method)"
                : nullptr;
        if (refused != nullptr)
            return std::unexpected(std::string("counterpoise (%begin_bsse) does not support ") + refused + ".");
    }

    if (pcm)
    {
        // Analytic PCM gradients (docs/PCM_GEOMETRY.md step 4) drive geometry
        // optimization and frequencies; every inner loop rebuilds the cavity
        // at its geometry (step 5). Imaginary-mode following is not gated yet.
        if (calc == HartreeFock::CalculationType::ImaginaryFollow)
            return std::unexpected("PCM is not yet supported with imaginary-mode following.");
        if (calc == HartreeFock::CalculationType::LinearResponse)
            return std::unexpected("PCM is not supported with TDDFT (the response kernel has no solvent term).");
        if (calculator._scf._stability_check || calculator._scf._stability_follow)
            return std::unexpected("PCM is not supported with stability analysis (the orbital Hessian has no solvent term).");
        if (correlated)
            return std::unexpected(
                "PCM is currently available only for SCF/DFT references without post-HF correlation.");
        if (rohf)
            return std::unexpected("PCM is not implemented for ROHF references");
    }
    return {};
}

// The spherical path covers single-point RHF/UHF/ROHF energies (Conventional and
// Direct) plus the MP2/CASSCF/RASSCF/FCI post-HF energy methods, all of which
// consume only the SCF's self-consistent spherical ERI + MO coefficients.
// The remaining unsupported workflows still consume Cartesian-only quantities
// somewhere downstream (today: non-single-point calculations, DFT grid paths,
// PCM, and related consumers), so we hard
// error here — naming the specific unsupported feature — rather than risk a
// silent wrong answer. Features graduate out of this gate one by one as their
// downstream consumers become spherical-aware. The whole block is inert in
// Cartesian mode.
std::expected<void, std::string> HartreeFock::SCF::validate_spherical_support(
    const HartreeFock::Calculator &calculator)
{
    if (!calculator._shells._spherical)
        return {};

    const auto reject = [](const std::string &what) -> std::expected<void, std::string> {
        return std::unexpected(
            what + " is not yet supported with a spherical basis "
                   "(basis_type spherical); currently single-point RHF/UHF/ROHF "
                   "energies (Conventional or Direct), with MP2, CASSCF/RASSCF, "
                   "FCI, or coupled cluster (hand-written and generated), "
                   "RHF/UHF/ROHF and dense RMP2/UMP2 analytic gradients, geometry optimization, "
                   "frequencies, geomopt+freq, and imaginary-mode following, "
                   "and point-group symmetry / SAO blocking are available. Use "
                   "basis_type cartesian for this calculation.");
    };

    // Spherical Phase 3: SinglePoint, analytic Gradient, and the
    // gradient-consuming workflows (GeomOpt / Frequency / GeomOptFrequency /
    // ImaginaryFollow) for RHF/UHF. The geomopt and freq inner loops now
    // call SCF::rebuild_basis_dependent_state per step, so the spherical
    // _cart_to_sph normalization and the C·(T+V)·Cᵀ working-basis lift
    // re-run at every displaced geometry (src/scf/working_state.{h,cpp}).
    if (calculator._calculation != HartreeFock::CalculationType::SinglePoint &&
        calculator._calculation != HartreeFock::CalculationType::Gradient &&
        calculator._calculation != HartreeFock::CalculationType::GeomOpt &&
        calculator._calculation != HartreeFock::CalculationType::Frequency &&
        calculator._calculation != HartreeFock::CalculationType::GeomOptFrequency &&
        calculator._calculation != HartreeFock::CalculationType::ImaginaryFollow)
        return reject("Calculation type " + map_enum(calculator._calculation));
    if (calculator._scf._scf != HartreeFock::SCFType::RHF &&
        calculator._scf._scf != HartreeFock::SCFType::UHF &&
        calculator._scf._scf != HartreeFock::SCFType::ROHF)
        return reject("SCF type " + map_enum(calculator._scf._scf));
    // ROHF, dense and RI RMP2/UMP2 gradients all run in the spherical basis:
    // the MP2 Lagrangian stays in the working basis and the derivative-kernel
    // inputs are lifted once (docs/SPHERICAL_MP2_GRADIENT_SCOPE.md,
    // docs/RI_JK_ROUTINE.md step 16).
    // Post-HF energy paths consume only the SCF's spherical AO ERI and spherical
    // MO coefficients: the AO→MO transform is self-consistent in the spherical
    // basis (no C needed), and every AO/MO dimension keys off working_nbasis().
    // Coupled cluster routes through build_{rhf,uhf}_reference (which now size n_ao
    // off working_nbasis()) and ensure_eri (which returns the cached spherical
    // tensor), so all five CC methods are supported in the spherical basis.
    switch (calculator._correlation)
    {
    case HartreeFock::PostHF::None:
    case HartreeFock::PostHF::RMP2:
    case HartreeFock::PostHF::UMP2:
    case HartreeFock::PostHF::CASSCF:
    case HartreeFock::PostHF::RASSCF:
    case HartreeFock::PostHF::FCI:
    case HartreeFock::PostHF::RCCSD:
    case HartreeFock::PostHF::UCCSD:
    case HartreeFock::PostHF::RCCSDT:
    case HartreeFock::PostHF::UCCSDT:
    case HartreeFock::PostHF::RCCGEN:
    case HartreeFock::PostHF::UCCGEN:
        break;
    }
    // Symmetry / SAO blocking is supported in the spherical basis: build_sao_basis
    // now uses the same metric-correct spherical AO representation as the
    // full-symmetry direct-SCF path and returns a working_nbasis()-sized
    // transform; assign_mo_symmetry consumes the already-spherical MO
    // coefficients directly. Linear groups (C∞v/D∞h) and C1 still short-circuit
    // inside those functions, so no guard is needed here.
    // Checkpoint restart for spherical is supported both for the same-basis
    // case and, when the checkpoint carries spherical basis_type metadata,
    // for cross-basis density projection in the spherical working basis.
    return {};
}

// The RI front-end caches the auxiliary basis, the 2-center Coulomb metric,
// and the packed 3-center tensor on the Calculator (_ri_aux_basis / _ri_j2c /
// _ri_j3c). The caches self-invalidate when the geometry, orbital basis,
// auxiliary basis or ri_lindep changes (Calculator::_ri_cache_key +
// ri_invalidate_if_key_changed in ri_eri.cpp); the geomopt inner loop moves
// _molecule._standard at every step. So RI energies and gradients are correct
// at every displaced geometry.
//
// Admitted, for both RHF and UHF:
//   * Gradient — single-shot analytic derivatives at the input geometry. The
//     RI gradient is RI-consistent end-to-end (2e-term + RI CPHF/Z-vector +
//     RI Lagrangian + RI veff): RHF via RG2/RG3, UHF via RG4. Each is FD-gated
//     against a finite difference of the RI-MP2 energy itself
//     (water_ri_rmp2_gradient_fd, water_radical_cation_ri_ump2_gradient_fd).
//   * GeomOpt  — geomopt.cpp calls compute_{r,u}mp2_gradient directly at each
//     step; nothing RI-specific is needed there, G1 handles the caches. Gated
//     by water_ri_rmp2_geomopt_sto3g and
//     water_radical_cation_ri_ump2_geomopt_sto3g, each with a stationary-point
//     FD check against its own RI surface.
//
//   * Frequency / GeomOptFreq / ImaginaryFollow — the semi-numerical Hessian
//     differences the same per-geometry SCF + MP2 + gradient step
//     (Opt::run_scf_gradient), G1 again handling the caches. Gated against a
//     PySCF Hessian from second differences of the RI-MP2 energy
//     (water_ri_rmp2_freq_sto3g, water_radical_cation_ri_ump2_freq_sto3g).
//
// ROHF is excluded: there is no ROHF-MP2 gradient at all, dense or RI.
// Basis-agnostic.
std::expected<void, std::string> HartreeFock::SCF::validate_ri_mp2_support(
    const HartreeFock::Calculator &calculator)
{
    const bool ri_workflow_ok =
        (calculator._scf._scf == HartreeFock::SCFType::RHF ||
         calculator._scf._scf == HartreeFock::SCFType::UHF) &&
        (calculator._calculation == HartreeFock::CalculationType::Gradient ||
         calculator._calculation == HartreeFock::CalculationType::GeomOpt ||
         calculator._calculation == HartreeFock::CalculationType::Frequency ||
         calculator._calculation == HartreeFock::CalculationType::GeomOptFrequency ||
         calculator._calculation == HartreeFock::CalculationType::ImaginaryFollow);
    if (calculator._mp2.use_ri &&
        calculator._calculation != HartreeFock::CalculationType::SinglePoint &&
        !ri_workflow_ok)
    {
        return std::unexpected(
            "RI-MP2 (mp2_use_ri) supports single-point energies plus RHF/UHF "
            "gradients, geometry optimization and frequencies. Use an RHF or UHF "
            "reference, or disable RI (mp2_use_ri false) "
            "for " + map_enum(calculator._calculation) + ".");
    }
    return {};
}

// The RI J/K builders take and return working-basis matrices (the fitted
// 3-center tensor is already in the working basis, spherical included).
// RHF, UHF and ROHF (whose Roothaan Fock is assembled from the same
// (Ga, Gb)) are wired. They have no symmetry-orbit folding.
// Derivative workflows: the RI-JK gradient (build_ri_scf_two_electron_
// gradient) is gated for RHF, UHF and ROHF, Cartesian and spherical
// (docs/RI_JK_ROUTINE.md steps 9-10, 16). Everything else stays
// refused, because the exact-integral gradient at RI orbitals is
// inconsistent with the RI energy (water/def2-universal-JKFIT: 9.9e-6
// Ha/Bohr off its FD, inside the geomopt threshold): a correlated gradient
// (its reference terms assume exact integrals), and PCM (not gated).
// Reject rather than silently returning a wrong answer; each names its reason.
std::expected<void, std::string> HartreeFock::SCF::validate_ri_jk_support(
    const HartreeFock::Calculator &calculator)
{
    if (!calculator._scf._ri_jk)
        return {};

    const auto calc = calculator._calculation;
    const bool derivative_workflow =
        calc == HartreeFock::CalculationType::Gradient ||
        calc == HartreeFock::CalculationType::GeomOpt ||
        calc == HartreeFock::CalculationType::Frequency ||
        calc == HartreeFock::CalculationType::GeomOptFrequency ||
        calc == HartreeFock::CalculationType::ImaginaryFollow;
    const char *derivative_gap =
        calculator._correlation != HartreeFock::PostHF::None
            ? "correlated gradient"
        : calculator._solvation._model != HartreeFock::SolvationModel::None
            ? "PCM"
            : nullptr;
    std::string reason;
    if (derivative_workflow && derivative_gap != nullptr)
        reason = std::string("gradients, geometry optimization or frequencies with a ") +
                 derivative_gap + " (the RI-JK gradient covers HF references without correlation or PCM)";
    if (!reason.empty())
        return std::unexpected(
            std::string("RI-JK SCF (scf_ri_jk) does not support ") + reason +
                ". Use a supported combination, or disable RI-JK (scf_ri_jk false).");
    if (calculator._mp2.ri_basis_name.empty())
        return std::unexpected(
            "RI-JK SCF (scf_ri_jk) needs an auxiliary basis: set mp2_ri_basis "
            "(the same fitting basis RI-MP2 uses).");
    return {};
}

namespace
{
    using HartreeFock::PostHF;

    // B2 (docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md): what each method runs
    // with. A new method needs a row; one without is refused.
    struct MethodSupport
    {
        PostHF method;
        const char *name;
        bool rhf, uhf, rohf; // references
        bool derivatives;    // gradient, and the workflows built on it
    };

    constexpr MethodSupport METHOD_SUPPORT[] = {
        // method         name                                  rhf    uhf    rohf   derivatives
        {PostHF::None, "Hartree-Fock", true, true, true, true},
        {PostHF::RMP2, "RMP2", true, false, true, true},
        {PostHF::UMP2, "UMP2", false, true, true, true},
        {PostHF::RCCSD, "RCCSD", true, false, false, false},
        {PostHF::UCCSD, "UCCSD", false, true, false, false},
        {PostHF::RCCSDT, "RCCSDT", true, false, false, false},
        {PostHF::UCCSDT, "UCCSDT", false, true, false, false},
        {PostHF::RCCGEN, "Generated restricted coupled cluster", true, false, false, false},
        {PostHF::UCCGEN, "Generated unrestricted coupled cluster", false, true, false, false},
        {PostHF::CASSCF, "CASSCF", true, false, true, true},
        {PostHF::RASSCF, "RASSCF", true, false, true, false},
        {PostHF::FCI, "FCI", true, false, true, false},
        {PostHF::FCIQMC, "FCIQMC", true, false, true, false},
    };
} // namespace

std::expected<void, std::string> HartreeFock::SCF::validate_method_support(
    const HartreeFock::Calculator &calculator)
{
    const MethodSupport *row = nullptr;
    for (const MethodSupport &candidate : METHOD_SUPPORT)
        if (candidate.method == calculator._correlation)
            row = &candidate;
    if (row == nullptr)
        return std::unexpected("The requested post-HF method has no entry in the support table.");

    if (calculator._calculation == HartreeFock::CalculationType::LinearResponse)
        return std::unexpected(
            "Linear response (TDDFT) needs a density functional: add a %begin_dft section and run planck-dft.");

    const auto reference = calculator._scf._scf;
    // stability_follow can promote an unstable RHF reference to UHF before the
    // method runs, so an unrestricted method may still get its reference; the
    // method checks again when it starts.
    const bool may_become_uhf = reference == HartreeFock::SCFType::RHF && calculator._scf._stability_follow;
    const bool supported = reference == HartreeFock::SCFType::RHF    ? row->rhf || (row->uhf && may_become_uhf)
                           : reference == HartreeFock::SCFType::UHF  ? row->uhf
                           : reference == HartreeFock::SCFType::ROHF ? row->rohf
                                                                     : false;
    if (!supported)
    {
        std::string references;
        for (const auto &[ok, name] : {std::pair{row->rhf, "rhf"}, std::pair{row->uhf, "uhf"}, std::pair{row->rohf, "rohf"}})
            if (ok)
                references += (references.empty() ? "" : " or ") + std::string(name);
        return std::unexpected(std::string(row->name) + " needs scf_type " + references + ", not " +
                               map_enum(reference) + ".");
    }

    const bool derivative = calculator._calculation != HartreeFock::CalculationType::SinglePoint;
    // ROMP2 gradients need a three-block ROHF CPHF solver
    // (docs/ROHF_CORRELATION_SCOPE.md step 2b).
    if (derivative && reference == HartreeFock::SCFType::ROHF &&
        (calculator._correlation == PostHF::RMP2 || calculator._correlation == PostHF::UMP2))
        return std::unexpected("ROHF-MP2 is currently available only for single-point energies; "
                               "ROHF-MP2 gradients are not implemented.");
    if (derivative && !row->derivatives)
        return std::unexpected(std::string(row->name) + " runs single points only: it has no nuclear gradient, so " +
                               map_enum(calculator._calculation) + " is not available.");
    // docs/CASSCF_GRADIENTS_SCOPE.md steps 3 and 5.
    if (derivative && calculator._correlation == PostHF::CASSCF && calculator._active_space.nroots != 1)
        return std::unexpected("State-averaged CASSCF has no nuclear gradient: use nroots 1.");
    if (derivative && calculator._correlation == PostHF::CASSCF && calculator._mp2.use_ri)
        return std::unexpected("RI-CASSCF has no nuclear gradient: use mp2_use_ri false.");
    const auto &active = calculator._active_space;
    if (derivative && calculator._calculation != HartreeFock::CalculationType::Gradient &&
        calculator._correlation == PostHF::CASSCF &&
        (!active.target_irrep.empty() || !active.core_irrep_counts.empty() || !active.active_irrep_counts.empty()))
        return std::unexpected("CASSCF is followed across geometries without symmetry, so target_irrep and the "
                               "irrep counts cannot be used with " +
                               map_enum(calculator._calculation) + ".");

    // One entry is a count, so `mp2_frozen 0` freezes nothing (resolve_*_dims).
    const auto &frozen = calculator._mp2.frozen;
    const bool freezes_orbitals = frozen.size() > 1 || (frozen.size() == 1 && frozen[0] != 0);
    if (calculator._calculation != HartreeFock::CalculationType::SinglePoint &&
        calculator._correlation != PostHF::None && freezes_orbitals)
        return std::unexpected("mp2_frozen: frozen-orbital gradients are not implemented.");
    return {};
}
