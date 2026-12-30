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

    // P-RFO steps in Cartesians with no constraint projection (docs/IRC_SCOPE.md).
    if (HartreeFock::uses_saddle(calc) && !calculator._constraints.empty())
        return std::unexpected("transition-state optimization and the IRC do not support constraints.");

    if (calculator._output._polarizability)
    {
        // docs/IR_RAMAN_SPECTRA.md: SCF (CPHF, step 2) and KS (CPKS, step 3)
        // single points.
        if (!single_point)
            return std::unexpected("polarizability is currently available only for single-point calculations.");
        if (pcm)
            return std::unexpected("polarizability is not supported with PCM (the CPHF operator has no PCM response).");
    }

    if (calculator._output._laser_wavelength_nm > 0.0 && !calculator._output._polarizability &&
        !calculator._output._raman)
        return std::unexpected("laser_wavelength applies to polarizability or raman; set one of them.");

    if (calculator._output._raman)
    {
        // docs/IR_RAMAN_SPECTRA.md step 5: α (CPHF/CPKS, or ROHF's own
        // response, static or at the laser frequency) at every displaced
        // geometry of a frequency run, so its refusals apply. ROHF Raman is
        // semi-numerical (analytic_hessian_input_refusal keeps hessian auto
        // off the analytic Hessian; docs/ROHF_RESPONSE_A_MINUS_B_SCOPE.md Part A).
        if (calc != HartreeFock::CalculationType::Frequency &&
            calc != HartreeFock::CalculationType::GeomOptFrequency)
            return std::unexpected("raman needs calculation frequency (or geomoptfreq).");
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
        if (HartreeFock::uses_saddle(calc))
            return std::unexpected("PCM is not yet supported with transition-state optimization or the IRC.");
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

namespace
{
    using HartreeFock::PostHF;

    // B2 (docs/INFRASTRUCTURE_DESIGN_AUDIT_SCOPE.md, docs/CAPABILITIES.md):
    // what each method runs with. A new method needs a row; one without is
    // refused. Every refusal message is generated from the row and the column.
    struct References
    {
        bool rhf, uhf, rohf;
    };
    struct MethodSupport
    {
        PostHF method;
        const char *name;
        References references; // its energy
        bool derivatives;      // gradient, and the workflows built on it
        // Derivatives under mp2_use_ri (RI-MP2, docs/RI_MP2_GRADIENT*): the
        // fitted gradient exists for RHF and UHF; there is no RI-ROMP2 and no
        // RI-CASSCF gradient. Hartree-Fock keeps the RHF/UHF rule it had.
        References ri_derivatives;
        // Derivatives under scf_ri_jk: the RI-JK gradient covers uncorrelated
        // references only; a correlated gradient's reference terms assume
        // exact integrals (water / def2-universal-JKFIT: 9.9e-6 Ha/Bohr off).
        bool ri_jk_derivatives;
    };

    constexpr References RHF{true, false, false}, UHF{false, true, false}, NONE{false, false, false};
    constexpr MethodSupport METHOD_SUPPORT[] = {
        // method         name                                     references          derivs  RI-MP2 derivs        RI-JK derivs
        {PostHF::None, "Hartree-Fock", {true, true, true}, true, {true, true, false}, true},
        {PostHF::RMP2, "RMP2", {true, false, true}, true, RHF, false},
        {PostHF::UMP2, "UMP2", {false, true, true}, true, UHF, false},
        {PostHF::RCCSD, "RCCSD", RHF, false, NONE, false},
        {PostHF::UCCSD, "UCCSD", {false, true, true}, false, NONE, false}, // ROHF: determinant space only
        {PostHF::RCCSDT, "RCCSDT", RHF, false, NONE, false},
        {PostHF::UCCSDT, "UCCSDT", UHF, false, NONE, false},
        {PostHF::RCCGEN, "Generated restricted coupled cluster", RHF, false, NONE, false},
        {PostHF::UCCGEN, "Generated unrestricted coupled cluster", {false, true, true}, false, NONE, false}, // ROHF: general-Fock kernels
        {PostHF::CASSCF, "CASSCF", {true, false, true}, true, NONE, false},
        {PostHF::RASSCF, "RASSCF", {true, false, true}, false, NONE, false},
        {PostHF::FCI, "FCI", {true, false, true}, false, NONE, false},
        {PostHF::FCIQMC, "FCIQMC", {true, false, true}, false, NONE, false},
    };

    bool has(const References &r, HartreeFock::SCFType reference)
    {
        return reference == HartreeFock::SCFType::RHF    ? r.rhf
               : reference == HartreeFock::SCFType::UHF  ? r.uhf
               : reference == HartreeFock::SCFType::ROHF ? r.rohf
                                                         : false;
    }

    std::string names(const References &r)
    {
        std::string out;
        for (const auto &[ok, name] : {std::pair{r.rhf, "rhf"}, std::pair{r.uhf, "uhf"}, std::pair{r.rohf, "rohf"}})
            if (ok)
                out += (out.empty() ? "" : " or ") + std::string(name);
        return out;
    }
} // namespace

// Workflow, reference, method, and the method's derivatives under RI-MP2 and
// RI-JK, from the table above; then the RI-JK and CASSCF preconditions that do
// not depend on the method row. The spherical basis needs no rule: every
// method and every workflow hartree-fock runs is supported in it (the
// spherical gate it had refused only TDDFT, which is refused here for every
// basis).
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
    const auto runs_on = [&](const References &r) { return has(r, reference) || (may_become_uhf && r.uhf); };
    if (!runs_on(row->references))
        return std::unexpected(std::string(row->name) + " needs scf_type " + names(row->references) + ", not " +
                               map_enum(reference) + ".");

    const auto calc = calculator._calculation;
    const bool derivative = calc != HartreeFock::CalculationType::SinglePoint;
    if (derivative && !row->derivatives)
        return std::unexpected(std::string(row->name) + " runs single points only: it has no nuclear gradient, so " +
                               map_enum(calc) + " is not available.");
    if (derivative && calculator._mp2.use_ri && !runs_on(row->ri_derivatives))
        return std::unexpected(
            std::string(row->name) + " with RI (mp2_use_ri) has no nuclear gradient" +
            (names(row->ri_derivatives).empty() ? std::string()
                                                 : " on scf_type " + map_enum(reference) + " (it has one on " +
                                                       names(row->ri_derivatives) + ")") +
            ", so " + map_enum(calc) + " is not available; disable RI (mp2_use_ri false).");
    if (derivative && calculator._scf._ri_jk && !row->ri_jk_derivatives)
        return std::unexpected(std::string("RI-JK SCF (scf_ri_jk) has no ") + row->name +
                               " gradient: the RI-JK gradient covers Hartree-Fock references without correlation, "
                               "so " + map_enum(calc) + " is not available; disable RI-JK (scf_ri_jk false).");

    // Preconditions outside the method row.
    if (derivative && calculator._scf._ri_jk && calculator._solvation._model != HartreeFock::SolvationModel::None)
        return std::unexpected("RI-JK SCF (scf_ri_jk) has no gradient with PCM, so " + map_enum(calc) +
                               " is not available; disable RI-JK (scf_ri_jk false).");
    if (calculator._scf._ri_jk && calculator._mp2.ri_basis_name.empty())
        return std::unexpected("RI-JK SCF (scf_ri_jk) needs an auxiliary basis: set mp2_ri_basis "
                               "(the same fitting basis RI-MP2 uses).");
    // ROHF-(T) needs the f_ov term of V and semicanonical denominators
    // (docs/ROHF_CC_GENERATED_SCOPE.md step 3); the UHF (T) has neither.
    if (reference == HartreeFock::SCFType::ROHF && calculator._scf._cc_triples)
        return std::unexpected("(T) is not implemented for ROHF references: run uccsd or ucc2 for the "
                               "ROHF-CCSD energy.");
    // docs/CASSCF_GRADIENTS_SCOPE.md steps 3 and 5.
    if (derivative && calculator._correlation == PostHF::CASSCF && calculator._active_space.nroots != 1)
        return std::unexpected("State-averaged CASSCF has no nuclear gradient: use nroots 1.");
    const auto &active = calculator._active_space;
    if (derivative && calc != HartreeFock::CalculationType::Gradient && calculator._correlation == PostHF::CASSCF &&
        (!active.target_irrep.empty() || !active.core_irrep_counts.empty() || !active.active_irrep_counts.empty()))
        return std::unexpected("CASSCF is followed across geometries without symmetry, so target_irrep and the "
                               "irrep counts cannot be used with " +
                               map_enum(calc) + ".");

    return {};
}
