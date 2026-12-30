// What hartree-fock accepts, from the input alone: every workflow x reference
// x method, against expectations written out here rather than read from the
// table in src/scf/capabilities.cpp. The accepted set was confirmed by running
// each combination on LiH / LiH+ (B2).
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "scf/capabilities.h"

using HartreeFock::CalculationType;
using HartreeFock::PostHF;
using HartreeFock::SCFType;

namespace
{
    int failures = 0, checked = 0, accepted = 0;

    // References with which a method's energy runs: R, U, O = rhf, uhf, rohf.
    std::string energy_references(PostHF method)
    {
        switch (method)
        {
        case PostHF::None:
            return "RUO";
        case PostHF::RMP2:
        case PostHF::CASSCF:
        case PostHF::RASSCF:
        case PostHF::FCI:
        case PostHF::FCIQMC:
            return "RO";
        case PostHF::UMP2:
            return "UO";
        case PostHF::RCCSD:
        case PostHF::RCCSDT:
        case PostHF::RCCGEN:
            return "R";
        case PostHF::UCCSD:
            return "UO"; // ROHF in determinant space (docs/ROHF_CORRELATION_SCOPE.md step 3)
        case PostHF::UCCGEN:
            return "UO"; // ROHF on general-Fock kernels (docs/ROHF_CC_GENERATED_SCOPE.md step 1)
        case PostHF::UCCSDT:
            return "U";
        }
        return "";
    }

    void check(CalculationType calculation, SCFType reference, PostHF method, bool follow, bool expected)
    {
        HartreeFock::Calculator calculator;
        calculator._calculation = calculation;
        calculator._scf._scf = reference;
        calculator._scf._stability_follow = follow;
        calculator._correlation = method;
        const auto result = HartreeFock::SCF::validate_method_support(calculator);
        ++checked;
        accepted += result.has_value();
        if (result.has_value() == expected && (result || !result.error().empty()))
            return;
        ++failures;
        std::fprintf(stderr, "FAIL: workflow %d, reference %d, method %d, follow %d: %s\n",
                     static_cast<int>(calculation), static_cast<int>(reference), static_cast<int>(method), follow,
                     result ? "accepted" : result.error().c_str());
    }
} // namespace

int main()
{
    const std::pair<SCFType, char> references[] = {{SCFType::RHF, 'R'}, {SCFType::UHF, 'U'}, {SCFType::ROHF, 'O'}};
    // Every workflow, through the last enumerator (TsIrc).
    for (int c = 0; c <= static_cast<int>(CalculationType::TsIrc); ++c)
        for (const auto &[reference, letter] : references)
            for (int m = 0; m <= static_cast<int>(PostHF::FCIQMC); ++m)
                for (const bool follow : {false, true})
                {
                    const auto calculation = static_cast<CalculationType>(c);
                    const auto method = static_cast<PostHF>(m);
                    const std::string runs_with = energy_references(method);
                    // An unstable RHF may be followed to UHF before the method runs.
                    const bool reference_ok = runs_with.contains(letter) ||
                                              (follow && letter == 'R' && runs_with.contains('U'));
                    const bool every_workflow = method == PostHF::None || method == PostHF::RMP2 ||
                                                method == PostHF::UMP2 || method == PostHF::CASSCF;
                    const bool workflow_ok = calculation == CalculationType::SinglePoint ||
                                             (calculation != CalculationType::LinearResponse && every_workflow);
                    check(calculation, reference, method, follow, reference_ok && workflow_ok);
                }

    // The CASSCF gradient is state-specific with exact integrals; the refusal
    // names what is missing.
    HartreeFock::Calculator calculator;
    calculator._calculation = CalculationType::Gradient;
    calculator._correlation = PostHF::CASSCF;
    const auto refuses = [&](const char *message)
    {
        const auto result = HartreeFock::SCF::validate_method_support(calculator);
        if (result || !result.error().contains(message))
            ++failures, std::fprintf(stderr, "FAIL: expected \"%s\"\n", message);
    };
    calculator._active_space.nroots = 2;
    refuses("State-averaged CASSCF");
    calculator._active_space.nroots = 1;
    calculator._mp2.use_ri = true;
    refuses("CASSCF with RI (mp2_use_ri) has no nuclear gradient");
    calculator._mp2.use_ri = false;
    calculator._calculation = CalculationType::GeomOpt;
    calculator._active_space.nroots = 2;
    refuses("State-averaged CASSCF");
    calculator._active_space.nroots = 1;
    calculator._active_space.target_irrep = "B1";
    refuses("followed across geometries without symmetry");
    calculator._calculation = CalculationType::Gradient; // one geometry keeps its symmetry
    if (!HartreeFock::SCF::validate_method_support(calculator))
        ++failures, std::fprintf(stderr, "FAIL: a CASSCF gradient with target_irrep is refused\n");
    calculator._calculation = CalculationType::GeomOpt;
    calculator._active_space.target_irrep.clear();
    calculator._correlation = PostHF::RASSCF;
    refuses("RASSCF runs single points only");

    // Frozen-core MP2 has energies and gradients as a count or an orbital list
    // (`mp2_frozen 0` freezes nothing), on RHF/UHF (docs/FROZEN_CORE_MP2_GRADIENT.md)
    // and, since 2026-12-28, on ROHF (ROMP2, docs/ROMP2_FROZEN_CORE_GRADIENT.md).
    calculator._correlation = PostHF::RMP2;
    for (const SCFType reference : {SCFType::RHF, SCFType::ROHF})
    {
        calculator._scf._scf = reference;
        for (const auto &frozen : {std::vector<int>{}, std::vector<int>{0}, std::vector<int>{1}, std::vector<int>{0, 1}})
        {
            calculator._mp2.frozen = frozen;
            calculator._calculation = CalculationType::Gradient;
            const bool gradient = HartreeFock::SCF::validate_method_support(calculator).has_value();
            calculator._calculation = CalculationType::SinglePoint;
            const bool energy = HartreeFock::SCF::validate_method_support(calculator).has_value();
            if (!gradient || !energy)
                ++failures, std::fprintf(stderr, "FAIL: %s frozen core with %zu entries\n",
                                         reference == SCFType::ROHF ? "ROMP2" : "RMP2", frozen.size());
        }
    }
    calculator._scf._scf = SCFType::RHF;
    calculator._mp2.frozen.clear();

    // ROHF generated UCC runs with and without (T) (docs/ROHF_CC_GENERATED_SCOPE.md).
    calculator._calculation = CalculationType::SinglePoint;
    calculator._correlation = PostHF::UCCGEN;
    calculator._scf._scf = SCFType::ROHF;
    for (const bool triples : {false, true})
    {
        calculator._scf._cc_triples = triples;
        if (!HartreeFock::SCF::validate_method_support(calculator))
            ++failures, std::fprintf(stderr, "FAIL: ROHF generated UCC (triples %d) is refused\n", triples);
    }
    calculator._scf._cc_triples = false;
    calculator._scf._scf = SCFType::RHF;

    // Requests that exclude each other, whatever the method or functional.
    const auto request = [&](const char *message, auto &&set)
    {
        HartreeFock::Calculator c;
        set(c);
        const auto result = HartreeFock::SCF::validate_request_support(c);
        if (message == nullptr ? !result : (result || !result.error().contains(message)))
            ++failures, std::fprintf(stderr, "FAIL: expected \"%s\", got \"%s\"\n", message ? message : "accepted",
                                     result ? "accepted" : result.error().c_str());
    };
    using Calc = HartreeFock::Calculator;
    const auto pcm = [](Calc &c) { c._solvation._model = HartreeFock::SolvationModel::PCM; };
    request(nullptr, [](Calc &) {});
    request(nullptr, pcm);
    request(nullptr, [&](Calc &c) { pcm(c); c._calculation = CalculationType::GeomOptFrequency; });
    request("imaginary-mode following", [&](Calc &c) { pcm(c); c._calculation = CalculationType::ImaginaryFollow; });
    request("PCM is not supported with TDDFT", [&](Calc &c) { pcm(c); c._calculation = CalculationType::LinearResponse; });
    request("PCM is not supported with stability", [&](Calc &c) { pcm(c); c._scf._stability_check = true; });
    request("PCM is not supported with stability", [&](Calc &c) { pcm(c); c._scf._stability_follow = true; });
    request("without post-HF correlation", [&](Calc &c) { pcm(c); c._correlation = PostHF::RMP2; });
    request("PCM is not implemented for ROHF", [&](Calc &c) { pcm(c); c._scf._scf = SCFType::ROHF; });

    const auto bsse = [](Calc &c) { c._bsse._enabled = true; };
    request(nullptr, bsse);
    for (const PostHF method : {PostHF::RMP2, PostHF::UMP2, PostHF::RCCSD, PostHF::RCCGEN, PostHF::FCI})
        request(nullptr, [&](Calc &c) { bsse(c); c._correlation = method; });
    request("its own active space", [&](Calc &c) { bsse(c); c._correlation = PostHF::CASSCF; });
    request("its own active space", [&](Calc &c) { bsse(c); c._correlation = PostHF::RASSCF; });
    request("support FCIQMC", [&](Calc &c) { bsse(c); c._correlation = PostHF::FCIQMC; });
    request("support fcidump", [&](Calc &c) { bsse(c); c._active_space.fcidump_path = "x"; });
    request("support RI", [&](Calc &c) { bsse(c); c._mp2.use_ri = true; });
    request("support RI", [&](Calc &c) { bsse(c); c._scf._ri_jk = true; });
    // Each fragment freezes its own core: `frozen a b` with a + b = mp2_frozen.
    const auto frozen = [&](Calc &c, std::vector<int> count, std::vector<int> fragments) {
        bsse(c);
        c._correlation = PostHF::RMP2;
        c._mp2.frozen = std::move(count);
        c._bsse._frozen = std::move(fragments);
    };
    request("its own frozen core", [&](Calc &c) { frozen(c, {2}, {}); });
    request(nullptr, [&](Calc &c) { frozen(c, {0}, {}); });
    request(nullptr, [&](Calc &c) { frozen(c, {2}, {1, 1}); });
    request(nullptr, [&](Calc &c) { frozen(c, {1}, {1, 0}); });
    request("do not add up to mp2_frozen", [&](Calc &c) { frozen(c, {2}, {1, 0}); });
    request("do not add up to mp2_frozen", [&](Calc &c) { frozen(c, {}, {1, 1}); });
    request("orbital list", [&](Calc &c) { frozen(c, {0, 1}, {1, 1}); });
    // An open-shell fragment turns RHF into UHF, which RMP2 cannot use.
    const auto radical = [&](Calc &c) { bsse(c); c._bsse._multiplicities = {2, 1}; };
    request(nullptr, radical);
    request("open-shell fragment", [&](Calc &c) { radical(c); c._correlation = PostHF::RMP2; });
    request(nullptr, [&](Calc &c) { radical(c); c._correlation = PostHF::UMP2; c._scf._scf = SCFType::UHF; });
    request("other than energy", [&](Calc &c) { bsse(c); c._calculation = CalculationType::Frequency; });
    request("support polarizability", [&](Calc &c) { bsse(c); c._output._polarizability = true; });
    request("support stability analysis", [&](Calc &c) { bsse(c); c._scf._stability_check = true; });

    const auto polar = [](Calc &c) { c._output._polarizability = true; };
    request(nullptr, polar);
    request("only for single-point", [&](Calc &c) { polar(c); c._calculation = CalculationType::Gradient; });
    request(nullptr, [&](Calc &c) { polar(c); c._scf._scf = SCFType::ROHF; });
    request(nullptr, [&](Calc &c) { polar(c); c._scf._scf = SCFType::ROHF; c._output._laser_wavelength_nm = 532.0; });
    request("not supported with PCM", [&](Calc &c) { polar(c); pcm(c); });
    request("laser_wavelength applies", [](Calc &c) { c._output._laser_wavelength_nm = 532.0; });

    const auto raman = [](Calc &c) { c._output._raman = true; c._calculation = CalculationType::Frequency; };
    request(nullptr, [&](Calc &c) { raman(c); c._output._laser_wavelength_nm = 532.0; });
    request("raman needs calculation frequency", [&](Calc &c) { raman(c); c._calculation = CalculationType::SinglePoint; });
    request(nullptr, [&](Calc &c) { raman(c); c._scf._scf = SCFType::ROHF; });
    request(nullptr, [&](Calc &c) { raman(c); c._scf._scf = SCFType::ROHF; c._output._laser_wavelength_nm = 532.0; });
    request("raman is not supported with PCM", [&](Calc &c) { raman(c); pcm(c); });
    request("HF and KS references only", [&](Calc &c) { raman(c); c._correlation = PostHF::RMP2; });

    const auto field = [](Calc &c) { c._molecule._electric_field[2] = 0.001; };
    request(nullptr, field);
    request("electric_field is currently", [&](Calc &c) { field(c); c._calculation = CalculationType::Gradient; });
    request("cannot be combined with guess full", [&](Calc &c) { field(c); c._scf._guess = HartreeFock::SCFGuess::ReadFull; });
    request("not supported with counterpoise", [&](Calc &c) { field(c); bsse(c); });

    std::printf("hf capabilities: %d combinations, %d accepted, %d failures\n", checked, accepted, failures);
    return failures == 0 ? 0 : 1;
}
