// A3 S3 (docs/DRIVER_SERVICES_SCOPE.md): the KS SCF through its own library,
// planck_dft_scf_*, without the DFT workflow. Water/STO-3G RKS and UKS with
// PBE and B3LYP, converged by run_ks_scf alone, against the planck-dft energies.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "base/types.h"
#include "dft/base/wrapper.h"
#include "dft/ks_scf.h"
#include "dft/prepared_system.h"
#include "io/io.h"
#include "require_boys_library.h"

namespace
{
    // RKS: water_rks_b3lyp_esp_sto3g's input (grid fine, no symmetry, H_core).
    constexpr const char *kRks = R"(%begin_control
    basis       sto-3g
    calculation energy
    basis_type  cartesian
%end_control
%begin_scf
    scf_type    rhf
    diis_dim    8
    engine      os
    guess       hcore
    max_cycles  50
    tol_energy  1.0e-8
    tol_density 1.0e-8
%end_scf
%begin_dft
    grid                fine
    exchange            {}
    correlation         pbe
    print_grid_summary  .false.
%end_dft
%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .false.
%end_geom
%begin_coords
3
0   1
O      0.000000     0.000000     0.000000
H      0.758602     0.000000     0.504284
H     -0.758602     0.000000     0.504284
%end_coords
)";

    // UKS: water_triplet_uks_pbe_sto3g's input (ultrafine, C2v, level shift).
    constexpr const char *kUks = R"(%begin_control
    basis       sto-3g
    calculation energy
    basis_type  cartesian
%end_control
%begin_scf
    scf_type    uhf
    diis_dim    6
    engine      os
    guess       hcore
    level_shift 0.3
    max_cycles  80
    tol_energy  1.0e-8
    tol_density 1.0e-8
%end_scf
%begin_dft
    grid                ultrafine
    exchange            {}
    correlation         pbe
    print_grid_summary  .false.
%end_dft
%begin_geom
    coord_type  cartesian
    coord_units angstrom
    use_symm    .true.
%end_geom
%begin_coords
3
0   3
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
)";

    bool converge(const char *input_template, const char *exchange, double expected)
    {
        const std::string label = std::string(input_template == kRks ? "RKS " : "UKS ") + exchange;
        std::string text = input_template;
        text.replace(text.find("{}"), 2, exchange);
        const auto path = std::filesystem::temp_directory_path() / "planck_dft_ks_scf.hfinp";
        std::ofstream(path) << text;
        HartreeFock::Calculator calculator;
        std::ifstream input(path);
        auto parsed = HartreeFock::IO::parse_input(input, calculator, DFT::XC::functional_id);
        std::filesystem::remove(path);
        if (!parsed)
        {
            std::cerr << "FAIL: " << label << " parse: " << parsed.error() << '\n';
            return false;
        }

        auto prepared = DFT::Driver::prepare(calculator);
        if (!prepared)
        {
            std::cerr << "FAIL: " << label << " prepare: " << prepared.error() << '\n';
            return false;
        }

        // The driver's functional resolution (S6) for these two names.
        const auto spin = calculator._scf._scf == HartreeFock::SCFType::UHF ? DFT::XC::Spin::Polarized
                                                                          : DFT::XC::Spin::Unpolarized;
        const std::string x_name = std::string(exchange) == "pbe" ? "gga_x_pbe" : "hyb_gga_xc_b3lyp";
        auto x = DFT::XC::Functional::create(*DFT::XC::functional_id(x_name), spin);
        auto c = DFT::XC::Functional::create(*DFT::XC::functional_id("gga_c_pbe"), spin);
        if (!x || !c)
        {
            std::cerr << "FAIL: " << label << " functionals\n";
            return false;
        }

        auto result = DFT::Driver::run_ks_scf(calculator, *prepared, *x, *c, DFT::Driver::KsScfInputs{});
        if (!result)
        {
            std::cerr << "FAIL: " << label << " SCF: " << result.error() << '\n';
            return false;
        }
        std::printf("%s: E = %.10f (expected %.10f)\n", label.c_str(), result->total_energy, expected);
        const bool ok = result->converged && std::abs(result->total_energy - expected) < 1e-9;
        if (!ok)
            std::cerr << "FAIL: " << label << " energy\n";
        return ok;
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return 1;

    // RKS B3LYP and UKS PBE: the regression references. RKS PBE and UKS B3LYP:
    // planck-dft on the same inputs, 2026-12-15.
    bool ok = converge(kRks, "b3lyp", -75.2893391573);
    ok = converge(kRks, "pbe", -75.2007046557) && ok;
    ok = converge(kUks, "pbe", -74.8423097562) && ok;
    ok = converge(kUks, "b3lyp", -74.9272466044) && ok;

    std::cout << (ok ? "PASS\n" : "");
    return ok ? 0 : 1;
}
