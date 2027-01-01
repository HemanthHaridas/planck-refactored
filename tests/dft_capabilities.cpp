// What planck-dft accepts, from the input and the functional: every workflow x
// reference x functional class x option, against expectations written out here
// rather than read from the table in src/dft/capabilities.cpp (B2).
#include <cstdio>
#include <string>
#include <vector>

#include "dft/capabilities.h"

using HartreeFock::CalculationType;
using HartreeFock::SCFType;

namespace
{
    int failures = 0, checked = 0, accepted = 0;

    struct Case
    {
        const char *name;
        bool range_separated, double_hybrid, meta, vv10;
    };
    constexpr Case CASES[] = {
        {"gga_x_pbe", false, false, false, false},
        {"hyb_gga_xc_b3lyp", false, false, false, false},
        {"hyb_gga_xc_cam_b3lyp", true, false, false, false},
        {"mgga_x_r2scan", false, false, true, false},
        {"hyb_gga_xc_wb97x_v", true, false, false, true},
        {"hyb_mgga_xc_wb97m_v", true, false, true, true},
        {"hyb_gga_xc_b2plyp", false, true, false, false},
        {"hyb_gga_xc_wb2plyp", true, true, false, false},
    };

    enum Option { Nothing, SOSCF, Stability, Follow, Polarizability, Spherical, RIJK, RIJKNoAux, PCM, Frozen, RIPT2, OptionCount };
    enum Grid { Default, UltraFine, V4, GridCount };

    bool expected(const Case &f, CalculationType calc, SCFType reference, Option option, Grid grid)
    {
        const bool tddft = calc == CalculationType::LinearResponse;
        const bool derivative = HartreeFock::uses_nuclear_gradient(calc);
        if (calc == CalculationType::ImaginaryFollow || option == RIJKNoAux)
            return false;
        // Global double hybrids take RI-JK since docs/RI_DH_GRADIENT.md step 6,
        // TDDFT since docs/TDDFT_MATRIX_FREE_SCOPE.md step 4.
        if (option == RIJK && f.double_hybrid && f.range_separated)
            return false;
        if (f.vv10 && (tddft || option == SOSCF || option == Stability || option == Follow || option == Polarizability))
            return false;
        if (f.meta && derivative && grid != UltraFine)
            return false;
        if (!f.double_hybrid)
            return true;
        if (tddft || option == Polarizability)
            return false;
        if (!derivative)
            return true;
        // Spherical runs since docs/DH_GRADIENT_EXTENSIONS_SCOPE.md step 1; frozen-core
        // PT2 since step 2; RI PT2 since docs/RI_DH_GRADIENT.md step 5.
        return !f.range_separated && option != PCM &&
               (reference == SCFType::RHF || grid == V4);
    }

    HartreeFock::Calculator request(CalculationType calc, SCFType reference, Option option, Grid grid)
    {
        HartreeFock::Calculator c;
        c._calculation = calc;
        c._scf._scf = reference;
        c._basis._basis = option == Spherical ? HartreeFock::BasisType::Spherical : HartreeFock::BasisType::Cartesian;
        c._scf._scf_soscf_start = option == SOSCF ? 3 : 0;
        c._scf._stability_check = option == Stability;
        c._scf._stability_follow = option == Follow;
        c._output._polarizability = option == Polarizability;
        c._scf._ri_jk = option == RIJK || option == RIJKNoAux;
        if (option == RIJK)
            c._mp2.ri_basis_name = "def2-universal-jkfit";
        if (option == PCM)
            c._solvation._model = HartreeFock::SolvationModel::PCM;
        if (option == Frozen)
            c._mp2.frozen = {1};
        c._mp2.use_ri = option == RIPT2;
        if (grid == UltraFine)
            c._dft._grid = HartreeFock::DFTGridQuality::UltraFine;
        if (grid == V4)
        {
            c._dft._grid_policy = "g4-3-v4";
            c._dft._grid_radial_points = 135;
        }
        return c;
    }

    void refuses(const HartreeFock::Calculator &c, const DFT::InitializedFunctionals &f, const char *message)
    {
        const auto result = DFT::Driver::validate_functional_support(c, f, {});
        if (result || !result.error().contains(message))
            ++failures, std::fprintf(stderr, "FAIL: expected \"%s\", got \"%s\"\n", message,
                                     result ? "accepted" : result.error().c_str());
    }
} // namespace

int main()
{
    for (const Case &f : CASES)
        for (const SCFType reference : {SCFType::RHF, SCFType::UHF})
        {
            const auto id = DFT::XC::functional_id(f.name);
            HartreeFock::Calculator setup;
            setup._scf._scf = reference;
            setup._dft._exchange_id = id ? *id : -1;
            setup._dft._correlation = HartreeFock::XCCorrelationFunctional::PBE;
            auto functionals = DFT::Driver::initialize_functionals(setup);
            if (!id || !functionals)
            {
                std::fprintf(stderr, "FAIL: %s: %s\n", f.name, id ? functionals.error().c_str() : id.error().c_str());
                return 1;
            }
            if (functionals->has_range_separation != f.range_separated || functionals->has_meta_gga != f.meta ||
                functionals->has_double_hybrid_pt2 != f.double_hybrid || functionals->has_vv10 != f.vv10)
                ++failures, std::fprintf(stderr, "FAIL: %s is classified differently\n", f.name);

            // Every workflow, through the last enumerator (TsIrc).
            for (int calc = 0; calc <= static_cast<int>(CalculationType::TsIrc); ++calc)
                for (int option = 0; option < OptionCount; ++option)
                    for (int grid = 0; grid < GridCount; ++grid)
                    {
                        const auto workflow = static_cast<CalculationType>(calc);
                        const auto c = request(workflow, reference, static_cast<Option>(option), static_cast<Grid>(grid));
                        const auto result = DFT::Driver::validate_functional_support(c, *functionals, {});
                        ++checked;
                        accepted += result.has_value();
                        if (result.has_value() != expected(f, workflow, reference, static_cast<Option>(option), static_cast<Grid>(grid)) ||
                            (!result && result.error().empty()))
                            ++failures, std::fprintf(stderr, "FAIL: %s, workflow %d, reference %d, option %d, grid %d: %s\n",
                                                     f.name, calc, static_cast<int>(reference), option, grid,
                                                     result ? "accepted" : result.error().c_str());
                    }

            // No libxc functional here is a meta-GGA double hybrid.
            if (f.double_hybrid)
            {
                functionals->has_meta_gga = true;
                refuses(request(CalculationType::SinglePoint, reference, Nothing, UltraFine), *functionals,
                        "meta-GGA parts in a double-hybrid");
            }
        }

    std::printf("dft capabilities: %d combinations, %d accepted, %d failures\n", checked, accepted, failures);
    return failures == 0 ? 0 : 1;
}
