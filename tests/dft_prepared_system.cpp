// A3 S2 (docs/DRIVER_SERVICES_SCOPE.md): the prepared system built through its
// own library, planck_dft_scf_*, without the DFT workflow. Water/STO-3G PBE with
// symmetry: the point group, the basis and shell pairs, the grid and its
// screened AO blocks, the SAO blocking and the H_core guess density.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>

#include "base/types.h"
#include "dft/base/wrapper.h"
#include "dft/prepared_system.h"
#include "io/io.h"
#include "require_boys_library.h"

namespace
{
    bool g_ok = true;
    // pyscf-nwchem-2.13@fine (the default) on water, as built on 2026-12-14.
    constexpr long long kExpectedGridPoints = 90058;

    void check(bool condition, const std::string &what)
    {
        if (!condition)
        {
            std::cerr << "FAIL: " << what << '\n';
            g_ok = false;
        }
    }

    constexpr const char *kWater = R"(%begin_control
    basis       sto-3g
    calculation energy
    basis_type  cartesian
%end_control
%begin_scf
    scf_type    rhf
    guess       hcore
%end_scf
%begin_dft
    exchange            pbe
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
0   1
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
)";
} // namespace

int main()
{
    if (!require_boys_library())
        return 1;

    const auto path = std::filesystem::temp_directory_path() / "planck_dft_prepared_system.hfinp";
    std::ofstream(path) << kWater;
    HartreeFock::Calculator calculator;
    std::ifstream input(path);
    if (auto parsed = HartreeFock::IO::parse_input(input, calculator, DFT::XC::functional_id); !parsed)
    {
        std::cerr << "FAIL: parse: " << parsed.error() << '\n';
        return 1;
    }
    std::filesystem::remove(path);

    auto prepared = DFT::Driver::prepare(calculator);
    if (!prepared)
    {
        std::cerr << "FAIL: prepare: " << prepared.error() << '\n';
        return 1;
    }

    check(calculator._molecule._point_group == "C2v", "point group " + calculator._molecule._point_group);
    check(calculator.working_nbasis() == 7, "STO-3G water has 7 basis functions");
    check(prepared->shell_pairs.size() == 28, "7 AOs give 28 AO pairs");

    const auto npoints = prepared->molecular_grid.points.rows();
    std::printf("grid points %lld, AO entries kept %zu\n", static_cast<long long>(npoints),
                static_cast<std::size_t>(prepared->ao_blocks.stored_entries()));
    check(static_cast<long long>(npoints) == kExpectedGridPoints, "grid size");
    check(prepared->ao_blocks.npoints() == npoints, "AO blocks cover the grid");
    check(prepared->ao_blocks.nbasis() == 7, "AO blocks span the basis");
    check(prepared->grid_spec.fingerprint().find("pyscf-nwchem-2.13") != std::string::npos,
          "default grid policy");
    check(!prepared->vv10 && !prepared->pcm, "no VV10 grid or PCM state");

    check(calculator._use_sao_blocking, "SAO blocking on in C2v");
    check(std::accumulate(calculator._sao_block_sizes.begin(), calculator._sao_block_sizes.end(), 0) == 7,
          "SAO blocks partition the basis");

    // The H_core guess holds the 10 electrons: tr(P S) = N.
    const double electrons = (calculator._info._scf.alpha.density.array() * calculator._overlap.array()).sum();
    check(std::abs(electrons - 10.0) < 1e-10, "guess density holds 10 electrons");

    std::cout << (g_ok ? "PASS\n" : "");
    return g_ok ? 0 : 1;
}
