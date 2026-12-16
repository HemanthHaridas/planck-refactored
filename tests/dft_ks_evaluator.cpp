// A3 S4 (docs/DRIVER_SERVICES_SCOPE.md): the KS evaluator's displacement runner
// drives Freq::compute_hessian without DFT::Driver::run. Water/STO-3G PBE, the
// frequencies against planck-dft's frequency run on the same input.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "base/types.h"
#include "dft/base/wrapper.h"
#include "dft/ks_evaluator.h"
#include "dft/prepared_system.h"
#include "freq/hessian.h"
#include "io/io.h"
#include "require_boys_library.h"

namespace
{
    constexpr const char *kInput = R"(%begin_control
    basis       sto-3g
    calculation frequency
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
    exchange            pbe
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
} // namespace

int main()
{
    if (!require_boys_library())
        return 1;

    const auto path = std::filesystem::temp_directory_path() / "planck_dft_ks_evaluator.hfinp";
    std::ofstream(path) << kInput;
    HartreeFock::Calculator calculator;
    std::ifstream input(path);
    auto parsed = HartreeFock::IO::parse_input(input, calculator, DFT::XC::functional_id);
    std::filesystem::remove(path);
    if (!parsed)
    {
        std::cerr << "FAIL: parse: " << parsed.error() << '\n';
        return 1;
    }

    // The driver's functional resolution (S6) for PBE.
    auto x = DFT::XC::Functional::create(*DFT::XC::functional_id("gga_x_pbe"), DFT::XC::Spin::Unpolarized);
    auto c = DFT::XC::Functional::create(*DFT::XC::functional_id("gga_c_pbe"), DFT::XC::Spin::Unpolarized);
    if (!x || !c)
    {
        std::cerr << "FAIL: functionals\n";
        return 1;
    }
    const DFT::Driver::InitializedFunctionals functionals{.exchange = std::move(*x), .correlation = std::move(*c)};

    // The reference SCF, as run_initial_single_point does before frequencies.
    auto prepared = DFT::Driver::prepare(calculator);
    if (!prepared)
    {
        std::cerr << "FAIL: prepare: " << prepared.error() << '\n';
        return 1;
    }
    auto reference = DFT::Driver::run_ks_scf_scaffold(calculator, *prepared, functionals.exchange,
                                                      functionals.correlation);
    if (!reference || !reference->converged)
    {
        std::cerr << "FAIL: reference SCF\n";
        return 1;
    }

    auto hessian = HartreeFock::Freq::compute_hessian(calculator, DFT::Driver::make_displacement_runner(functionals));
    if (!hessian)
    {
        std::cerr << "FAIL: compute_hessian: " << hessian.error() << '\n';
        return 1;
    }

    // planck-dft on the same input, 2026-12-15 (frequencies printed to 0.01).
    const double expected[] = {1202.61, 4897.47, 5329.51};
    bool ok = hessian->frequencies.size() == 3;
    for (int i = 0; ok && i < 3; ++i)
    {
        std::printf("mode %d: %.4f cm^-1 (expected %.2f)\n", i + 1, hessian->frequencies(i), expected[i]);
        ok = std::abs(hessian->frequencies(i) - expected[i]) < 0.006 && ok;
    }
    if (!ok)
        std::cerr << "FAIL: frequencies\n";
    std::cout << (ok ? "PASS\n" : "");
    return ok ? 0 : 1;
}
