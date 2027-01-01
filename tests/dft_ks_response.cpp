// A3 S5 (docs/DRIVER_SERVICES.md): KS response through planck_dft_scf_*,
// without the DFT workflow. Water/STO-3G RKS B3LYP (water_tddft_b3lyp_casida_sto3g's
// input) converged by run_ks_scf, then KS stability, the static CPKS
// polarizability and Casida TDDFT, against planck-dft on the same input.
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "base/types.h"
#include "dft/base/wrapper.h"
#include "dft/ks_response.h"
#include "dft/ks_scf.h"
#include "dft/prepared_system.h"
#include "dft/tddft.h"
#include "io/io.h"
#include "require_boys_library.h"

namespace
{
    constexpr const char *kInput = R"(%begin_control
    basis       sto-3g
    calculation tddft
    basis_type  cartesian
%end_control
%begin_scf
    scf_type    rhf
    diis_dim    6
    engine      os
    guess       hcore
    max_cycles  80
    tol_energy  1.0e-10
    tol_density 1.0e-10
%end_scf
%begin_dft
    grid                ultrafine
    exchange            b3lyp
    correlation         pbe
    lr_nstates          4
    lr_spin             singlet
    lr_method           casida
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
O     0.000000    0.000000     0.117176
H     0.000000    0.756950    -0.468703
H     0.000000   -0.756950    -0.468703
%end_coords
)";

    bool check(const char *label, double value, double expected, double tol)
    {
        const bool ok = std::abs(value - expected) < tol;
        std::printf("%-28s %.10f (expected %.10f)%s\n", label, value, expected, ok ? "" : "  FAIL");
        return ok;
    }
} // namespace

int main()
{
    if (!require_boys_library())
        return 1;

    const auto path = std::filesystem::temp_directory_path() / "planck_dft_ks_response.hfinp";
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

    auto prepared = DFT::prepare(calculator);
    if (!prepared)
    {
        std::cerr << "FAIL: prepare: " << prepared.error() << '\n';
        return 1;
    }

    // The driver's functional resolution (S6) for these names, as in
    // planck-dft-ks-scf; it records the ids, which the RKS response reads to
    // build polarized handles.
    calculator._dft._exchange_id = *DFT::XC::functional_id("hyb_gga_xc_b3lyp");
    calculator._dft._correlation_id = *DFT::XC::functional_id("gga_c_pbe");
    auto x = DFT::XC::Functional::create(calculator._dft._exchange_id, DFT::XC::Spin::Unpolarized);
    auto c = DFT::XC::Functional::create(calculator._dft._correlation_id, DFT::XC::Spin::Unpolarized);
    if (!x || !c)
    {
        std::cerr << "FAIL: functionals\n";
        return 1;
    }
    DFT::InitializedFunctionals functionals{.exchange = std::move(*x), .correlation = std::move(*c)};

    auto scf = DFT::run_ks_scf(calculator, *prepared, functionals.exchange, functionals.correlation,
                               DFT::KsScfInputs{});
    if (!scf || !scf->converged)
    {
        std::cerr << "FAIL: SCF " << (scf ? "did not converge" : scf.error()) << '\n';
        return 1;
    }

    // planck-dft on the same input (stability_check / polarizability added), 2026-12-16.
    bool ok = check("E", scf->total_energy, -75.3123498173, 1e-9);

    auto stability = DFT::analyze_rks_stability(calculator, *prepared, functionals);
    if (!stability || stability->channels.size() != 2)
    {
        std::cerr << "FAIL: stability " << (stability ? "channels" : stability.error()) << '\n';
        return 1;
    }
    ok = check("lambda RKS -> RKS", stability->channels[0].lowest_eigenvalue, 4.723280e-01, 1e-6) && ok;
    ok = check("lambda RKS -> UKS", stability->channels[1].lowest_eigenvalue, 3.291172e-01, 1e-6) && ok;
    ok = !stability->any_unstable && ok;

    auto alpha = DFT::compute_ks_polarizability(calculator, *prepared, functionals);
    if (!alpha)
    {
        std::cerr << "FAIL: polarizability: " << alpha.error() << '\n';
        return 1;
    }
    ok = check("alpha_xx", (*alpha)(0, 0), 0.03824405, 1e-7) && ok;
    ok = check("alpha_yy", (*alpha)(1, 1), 5.02728972, 1e-7) && ok;
    ok = check("alpha_zz", (*alpha)(2, 2), 2.20457399, 1e-7) && ok;

    auto response = DFT::run_linear_response(calculator, {}, functionals.exchange, functionals.correlation);
    if (!response || response->reported_roots.size() != 4)
    {
        std::cerr << "FAIL: TDDFT " << (response ? "root count" : response.error()) << '\n';
        return 1;
    }
    const auto *roots = &response->reported_roots;
    constexpr std::array<double, 4> omega = {0.42900247, 0.51399495, 0.53336254, 0.65709234};
    constexpr std::array<double, 4> f = {0.002346, 0.000000, 0.063815, 0.060541};
    for (std::size_t k = 0; k < omega.size(); ++k)
    {
        const std::string root = "root " + std::to_string(k + 1);
        ok = check((root + " omega").c_str(), (*roots)[k].excitation_energy, omega[k], 1e-8) && ok;
        ok = check((root + " f").c_str(), (*roots)[k].oscillator_strength, f[k], 1e-6) && ok;
    }

    // Matrix-free against the dense A and B, until step 3 of
    // docs/TDDFT_MATRIX_FREE_SCOPE.md deletes the dense route.
    using Method = HartreeFock::LinearResponseMethod;
    using Spin = HartreeFock::LinearResponseSpin;
    for (const Method method : {Method::TDA, Method::Casida})
        for (const Spin spin : {Spin::Singlet, Spin::Triplet})
            for (const int nroots : {1, 4, 10})
            {
                calculator._dft._lr_method = method;
                calculator._dft._lr_spin = spin;
                calculator._dft._lr_nstates = nroots;
                const auto free = DFT::run_linear_response(calculator, {}, functionals.exchange, functionals.correlation);
                const auto dense =
                    DFT::run_linear_response(calculator, {}, functionals.exchange, functionals.correlation, true);
                if (!free || !dense || free->roots.size() != dense->roots.size())
                {
                    std::cerr << "FAIL: matrix-free TDDFT: " << (free ? "root count" : free.error()) << '\n';
                    return 1;
                }
                for (std::size_t k = 0; k < dense->roots.size(); ++k)
                {
                    const auto &a = free->roots[k], &b = dense->roots[k];
                    const auto &ca = a.dominant_contributions.front(), &cb = b.dominant_contributions.front();
                    ok = std::abs(a.excitation_energy - b.excitation_energy) < 1e-8 &&
                         std::abs(a.oscillator_strength - b.oscillator_strength) < 1e-6 &&
                         ca.occupied == cb.occupied && ca.virtual_orbital == cb.virtual_orbital && ok;
                }
            }
    std::cout << (ok ? "matrix-free = dense\n" : "FAIL: see above, or matrix-free != dense\n");

    std::cout << (ok ? "PASS\n" : "");
    return ok ? 0 : 1;
}
