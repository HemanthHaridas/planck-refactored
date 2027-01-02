// Verification gates and timing benchmarks for DFT::VV10Kernel
// (docs/VV10_RESPONSE.md, docs/VV10_HMATRIX_TREE.md):
//   1. Central difference of Planck's own evaluate_vv10 potential matrix.
//   2. Exact symmetry |<a|K|b> - <b|K|a>| < 1e-13 (direct tiled and octree).
//   3. Octree H-matrix vs. direct tiled on water dimer (< 0.01 meV).
//   4. Level 1 vs. Level 3 on water (< 0.01 meV).
//   5. Optional --benchmark mode: timings across systems, grids, and batch sizes.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "base/types.h"
#include "dft/base/wrapper.h"
#include "dft/ks_matrix.h"
#include "dft/ks_scf.h"
#include "dft/prepared_system.h"
#include "dft/vv10_kernel.h"
#include "dft/xc_grid.h"
#include "io/io.h"
#include "require_boys_library.h"

namespace
{
    constexpr double kHaToMeV = 27211.386245988;

    std::string make_input(const std::string &basis, const std::string &coords_block)
    {
        return "%begin_control\n"
               "    basis       " + basis + "\n"
               "    calculation energy\n"
               "    basis_type  cartesian\n"
               "%end_control\n"
               "%begin_scf\n"
               "    scf_type    rhf\n"
               "    diis_dim    6\n"
               "    engine      os\n"
               "    guess       sad\n"
               "    max_cycles  80\n"
               "    tol_energy  1.0e-10\n"
               "    tol_density 1.0e-10\n"
               "%end_scf\n"
               "%begin_dft\n"
               "    grid                normal\n"
               "    exchange            wb97m_v\n"
               "    correlation         pbe\n"
               "    print_grid_summary  .false.\n"
               "%end_dft\n"
               "%begin_geom\n"
               "    coord_type  cartesian\n"
               "    coord_units angstrom\n"
               "    use_symm    .false.\n"
               "%end_geom\n"
               "%begin_coords\n" + coords_block + "%end_coords\n";
    }

    const char *kWaterCoords =
        "3\n"
        "0 1\n"
        "O  0.000000  0.000000  0.117176\n"
        "H  0.000000  0.756950 -0.468703\n"
        "H  0.000000 -0.756950 -0.468703\n";

    const char *kWaterDimerCoords =
        "6\n"
        "0 1\n"
        "O  -1.551  -0.114   0.000\n"
        "H  -1.934   0.762   0.000\n"
        "H  -0.599   0.041   0.000\n"
        "O   1.351   0.085   0.000\n"
        "H   1.680  -0.374  -0.759\n"
        "H   1.680  -0.374   0.759\n";

    const char *kBenzeneCoords =
        "12\n"
        "0 1\n"
        "C   1.396000  0.000000  0.000000\n"
        "C   0.698000  1.208971  0.000000\n"
        "C  -0.698000  1.208971  0.000000\n"
        "C  -1.396000  0.000000  0.000000\n"
        "C  -0.698000 -1.208971  0.000000\n"
        "C   0.698000 -1.208971  0.000000\n"
        "H   2.482000  0.000000  0.000000\n"
        "H   1.241000  2.149475  0.000000\n"
        "H  -1.241000  2.149475  0.000000\n"
        "H  -2.482000  0.000000  0.000000\n"
        "H  -1.241000 -2.149475  0.000000\n"
        "H   1.241000 -2.149475  0.000000\n";

    const char *kMethaneDimerCoords =
        "10\n"
        "0 1\n"
        "C  -1.900   0.000   0.000\n"
        "H  -2.529   0.629   0.629\n"
        "H  -2.529  -0.629  -0.629\n"
        "H  -1.271   0.629  -0.629\n"
        "H  -1.271  -0.629   0.629\n"
        "C   1.900   0.000   0.000\n"
        "H   2.529   0.629   0.629\n"
        "H   2.529  -0.629  -0.629\n"
        "H   1.271   0.629  -0.629\n"
        "H   1.271  -0.629   0.629\n";

    struct ConvergedSystem
    {
        HartreeFock::Calculator calc;
        DFT::PreparedSystem prepared;
        Eigen::MatrixXd ground_density;
        std::vector<Eigen::MatrixXd> trials;
        double b = 0.0, C = 0.0;
    };

    std::expected<ConvergedSystem, std::string> converge_system(
        const std::string &tag, const std::string &basis, const std::string &coords, int n_trials = 6)
    {
        const auto tmp = std::filesystem::temp_directory_path() / ("planck_vv10_" + tag + ".inp");
        {
            std::ofstream out(tmp);
            out << make_input(basis, coords);
        }
        HartreeFock::Calculator calc;
        {
            std::ifstream in(tmp);
            if (auto ok = HartreeFock::IO::parse_input(in, calc, DFT::XC::functional_id); !ok)
            {
                std::filesystem::remove(tmp);
                return std::unexpected("parse: " + ok.error());
            }
        }
        std::filesystem::remove(tmp);

        const auto id = DFT::XC::functional_id("hyb_mgga_xc_wb97m_v");
        if (!id)
            return std::unexpected(id.error());
        calc._dft._exchange_id = *id;
        calc._dft._correlation_id = *DFT::XC::functional_id("gga_c_pbe");

        auto x = DFT::XC::Functional::create(calc._dft._exchange_id, DFT::XC::Spin::Unpolarized);
        auto c = DFT::XC::Functional::create(calc._dft._correlation_id, DFT::XC::Spin::Unpolarized);
        if (!x || !c)
            return std::unexpected("functional init failed");

        auto prep = DFT::prepare(calc);
        if (!prep)
            return std::unexpected("prepare: " + prep.error());

        auto scf = DFT::run_ks_scf(calc, *prep, *x, *c, DFT::KsScfInputs{});
        if (!scf || !scf->converged)
            return std::unexpected("scf: " + (scf ? std::string("did not converge") : scf.error()));

        ConvergedSystem sys;
        sys.calc = std::move(calc);
        sys.prepared = std::move(*prep);
        sys.ground_density = sys.calc._info._scf.alpha.density; // RKS stores total density
        std::tie(sys.b, sys.C) = x->vv10_coefficients();

        const auto &mo = sys.calc._info._scf.alpha.mo_coefficients;
        const int nocc = (sys.calc._molecule.total_nuclear_charge() - sys.calc._molecule.charge) / 2;
        const int nvirt = static_cast<int>(mo.cols()) - nocc;
        for (int idx = 0; idx < n_trials; ++idx)
        {
            const int o = nocc - 1 - (idx % nocc);
            const int v = nocc + ((idx / nocc + idx) % nvirt);
            const Eigen::MatrixXd m = mo.col(v) * mo.col(o).transpose();
            sys.trials.push_back(m + m.transpose());
        }
        return sys;
    }

    Eigen::MatrixXd vv10_potential_matrix(
        const DFT::MolecularGrid &grid,
        const DFT::ScreenedAOGrid &ao,
        const Eigen::MatrixXd &density,
        double b, double C)
    {
        auto dens = DFT::evaluate_density_on_grid(ao, density).value();
        auto nlc = DFT::evaluate_vv10(grid, dens.total, b, C).value();
        DFT::XCGridEvaluation shaped;
        shaped.density = std::move(dens);
        shaped.vrho = nlc.vrho;
        shaped.vsigma = nlc.vsigma;
        shaped.vtau.resize(grid.points.rows(), 0);
        return DFT::assemble_xc_matrix(grid, ao, shaped).value().alpha;
    }

    void run_benchmarks()
    {
        std::printf("\n==================== VV10 KERNEL BENCHMARKS ====================\n");
        struct BenchSpec
        {
            const char *name;
            const char *basis;
            const char *coords;
            std::vector<int> levels;
        };
        const std::vector<BenchSpec> specs = {
            {"Water", "6-31g*", kWaterCoords, {0, 1, 3}},
            {"Water Dimer", "6-31g*", kWaterDimerCoords, {0, 1}},
            {"Methane Dimer", "6-31g*", kMethaneDimerCoords, {0, 1}},
            {"Benzene", "6-31g", kBenzeneCoords, {0, 1}},
        };

        for (const auto &sp : specs)
        {
            auto sys_res = converge_system(std::string("bench_") + sp.name, sp.basis, sp.coords, 36);
            if (!sys_res)
            {
                std::fprintf(stderr, "Benchmark %s failed: %s\n", sp.name, sys_res.error().c_str());
                continue;
            }
            const auto &sys = *sys_res;

            // Measure one SCF VV10 evaluation on level 3 for reference.
            const auto t_scf0 = std::chrono::steady_clock::now();
            auto dens_scf = DFT::evaluate_density_on_grid(sys.prepared.vv10->ao, sys.ground_density).value();
            auto nlc_scf = DFT::evaluate_vv10(sys.prepared.vv10->grid, dens_scf.total, sys.b, sys.C).value();
            const double t_scf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_scf0).count();
            std::printf("\n--- %s / %s (SCF VV10 level 3: %ld pts, %.3f s, E_nlc=%.6f Ha) ---\n",
                        sp.name, sp.basis, static_cast<long>(sys.prepared.vv10->grid.points.rows()),
                        t_scf, nlc_scf.energy);

            for (int lvl : sp.levels)
            {
                auto vg = DFT::build_vv10_response_grid(sys.calc._molecule, sys.calc._shells, lvl).value();
                for (bool octree : {false, true})
                {
                    DFT::VV10KernelOptions opts;
                    opts.density_threshold = 1e-6;
                    opts.use_octree = octree;
                    auto kern = DFT::prepare_vv10_kernel(vg.grid, vg.ao, sys.ground_density, sys.b, sys.C, opts).value();
                    const auto st = kern.stats();

                    auto time_batch = [&](int k)
                    {
                        std::vector<Eigen::MatrixXd> batch(sys.trials.begin(), sys.trials.begin() + k);
                        const auto t0 = std::chrono::steady_clock::now();
                        auto res = kern.apply_batch(batch).value();
                        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        const double d2e = (batch[0].array() * res[0].array()).sum() * kHaToMeV;
                        return std::pair{dt, d2e};
                    };

                    const auto [t1, e1] = time_batch(1);
                    const auto [t18, e18] = time_batch(18);
                    const auto [t36, e36] = time_batch(36);
                    (void)e18;
                    (void)e36;

                    const double far_pct = (st.near_point_pairs + st.far_point_pairs) > 0
                                               ? 100.0 * static_cast<double>(st.far_point_pairs) /
                                                     static_cast<double>(st.near_point_pairs + st.far_point_pairs)
                                               : 0.0;
                    const double far_mb = static_cast<double>(st.far_memory_bytes) / (1024.0 * 1024.0);
                    std::printf("  L%d %-6s | active=%5ld | far=%5.1f%% (blks=%4zu, r=%4.1f, %5.1fMB) | prep=%6.3fs | "
                                "k=1: %6.3fs | k=18: %6.3fs | k=36: %6.3fs | d2E[0]=%+.5f meV\n",
                                lvl, octree ? "octree" : "direct",
                                static_cast<long>(st.active_points), far_pct,
                                st.far_block_pairs, st.avg_far_rank, far_mb,
                                st.prepare_seconds, t1, t18, t36, e1);
                }
            }
        }
    }
} // namespace

int main(int argc, char **argv)
{
    if (!require_boys_library())
        return 1;

    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--benchmark") == 0)
            do_bench = true;

    int failures = 0;

    // 1. Water / 6-31G* ωB97M-V: finite-difference, symmetry, and Level 1 vs Level 3.
    auto water = converge_system("water", "6-31g*", kWaterCoords, 3);
    if (!water)
    {
        std::fprintf(stderr, "FAIL: water setup: %s\n", water.error().c_str());
        return 1;
    }

    auto vg0 = DFT::build_vv10_response_grid(water->calc._molecule, water->calc._shells, 0).value();
    DFT::VV10KernelOptions opts_exact;
    opts_exact.density_threshold = 1e-8;
    opts_exact.use_octree = false;
    auto k0_direct = DFT::prepare_vv10_kernel(
                         vg0.grid, vg0.ao, water->ground_density, water->b, water->C, opts_exact)
                         .value();

    // Gate 1: Central difference of evaluate_vv10 on the exact same Level-0 grid.
    const double eps = 1e-5;
    const Eigen::MatrixXd &dP0 = water->trials[0];
    const Eigen::MatrixXd Vp = vv10_potential_matrix(vg0.grid, *vg0.ao, water->ground_density + eps * dP0, water->b, water->C);
    const Eigen::MatrixXd Vm = vv10_potential_matrix(vg0.grid, *vg0.ao, water->ground_density - eps * dP0, water->b, water->C);
    const Eigen::MatrixXd dV_fd = (Vp - Vm) / (2.0 * eps);
    const Eigen::MatrixXd dV_an = k0_direct.apply(dP0).value();
    const double fd_rel = (dV_an - dV_fd).norm() / dV_fd.norm();
    const bool ok_fd = fd_rel < 1e-7;
    std::printf("[Gate 1] Water L0 FD vs analytic dV_vv10: rel_err = %.3e %s\n", fd_rel, ok_fd ? "PASS" : "FAIL");
    if (!ok_fd)
        ++failures;

    // Gate 2: Exact symmetry <a|K|b> == <b|K|a> on direct tiled.
    auto dV_batch = k0_direct.apply_batch({water->trials[0], water->trials[1]}).value();
    const double ab = (water->trials[0].array() * dV_batch[1].array()).sum();
    const double ba = (water->trials[1].array() * dV_batch[0].array()).sum();
    const double sym_err = std::abs(ab - ba);
    const bool ok_sym = sym_err < 1e-13;
    std::printf("[Gate 2] Water L0 direct symmetry |<a|K|b>-<b|K|a>| = %.3e %s\n", sym_err, ok_sym ? "PASS" : "FAIL");
    if (!ok_sym)
        ++failures;

    // Gate 4: Level 1 vs Level 3 on water (< 0.01 meV).
    auto vg1 = DFT::build_vv10_response_grid(water->calc._molecule, water->calc._shells, 1).value();
    auto vg3 = DFT::build_vv10_response_grid(water->calc._molecule, water->calc._shells, 3).value();
    DFT::VV10KernelOptions opts_prod;
    opts_prod.density_threshold = 1e-6;
    opts_prod.use_octree = true;
    auto k1 = DFT::prepare_vv10_kernel(vg1.grid, vg1.ao, water->ground_density, water->b, water->C, opts_prod).value();
    auto k3 = DFT::prepare_vv10_kernel(vg3.grid, vg3.ao, water->ground_density, water->b, water->C, opts_exact).value();
    const auto out1 = k1.apply_batch(water->trials).value();
    const auto out3 = k3.apply_batch(water->trials).value();
    double max_l1_l3_mev = 0.0;
    for (std::size_t i = 0; i < water->trials.size(); ++i)
    {
        const double e1 = (water->trials[i].array() * out1[i].array()).sum() * kHaToMeV;
        const double e3 = (water->trials[i].array() * out3[i].array()).sum() * kHaToMeV;
        max_l1_l3_mev = std::max(max_l1_l3_mev, std::abs(e1 - e3));
    }
    const bool ok_grid = max_l1_l3_mev < 0.01;
    std::printf("[Gate 4] Water L1 vs L3 max |d2E| diff = %.6f meV (< 0.01 meV) %s\n",
                max_l1_l3_mev, ok_grid ? "PASS" : "FAIL");
    if (!ok_grid)
        ++failures;

    // Gate 2b & 3: Water dimer octree H-matrix symmetry and accuracy vs exact direct (< 0.01 meV).
    auto dimer = converge_system("water_dimer", "6-31g*", kWaterDimerCoords, 4);
    if (!dimer)
    {
        std::fprintf(stderr, "FAIL: water dimer setup: %s\n", dimer.error().c_str());
        return 1;
    }
    auto dg0 = DFT::build_vv10_response_grid(dimer->calc._molecule, dimer->calc._shells, 0).value();
    DFT::VV10KernelOptions opts_dir, opts_oct;
    opts_dir.density_threshold = 1e-6;
    opts_dir.use_octree = false;
    opts_oct.density_threshold = 1e-6;
    opts_oct.use_octree = true;
    auto kd_dir = DFT::prepare_vv10_kernel(dg0.grid, dg0.ao, dimer->ground_density, dimer->b, dimer->C, opts_dir).value();
    auto kd_oct = DFT::prepare_vv10_kernel(dg0.grid, dg0.ao, dimer->ground_density, dimer->b, dimer->C, opts_oct).value();
    const auto d_out_dir = kd_dir.apply_batch(dimer->trials).value();
    const auto d_out_oct = kd_oct.apply_batch(dimer->trials).value();

    const double dab = (dimer->trials[0].array() * d_out_oct[1].array()).sum();
    const double dba = (dimer->trials[1].array() * d_out_oct[0].array()).sum();
    const double oct_sym_err = std::abs(dab - dba);
    const bool ok_oct_sym = oct_sym_err < 1e-13;
    std::printf("[Gate 2b] Water dimer octree symmetry |<a|K|b>-<b|K|a>| = %.3e %s\n",
                oct_sym_err, ok_oct_sym ? "PASS" : "FAIL");
    if (!ok_oct_sym)
        ++failures;

    double max_oct_mev = 0.0;
    for (std::size_t i = 0; i < dimer->trials.size(); ++i)
    {
        const double ed = (dimer->trials[i].array() * d_out_dir[i].array()).sum() * kHaToMeV;
        const double eo = (dimer->trials[i].array() * d_out_oct[i].array()).sum() * kHaToMeV;
        max_oct_mev = std::max(max_oct_mev, std::abs(ed - eo));
    }
    const auto st_oct = kd_oct.stats();
    const bool ok_oct = max_oct_mev < 0.01 && st_oct.far_block_pairs > 0;
    std::printf("[Gate 3] Water dimer octree vs direct: max |d2E| diff = %.6f meV (far blocks=%zu, avg_r=%.1f, %.2f MB) %s\n",
                max_oct_mev, st_oct.far_block_pairs, st_oct.avg_far_rank,
                static_cast<double>(st_oct.far_memory_bytes) / (1024.0 * 1024.0),
                ok_oct ? "PASS" : "FAIL");
    if (!ok_oct)
        ++failures;

    // Gate 3b: Memory-cap fallback (max_far_memory_mb = 1) stays within budget and preserves accuracy + symmetry.
    DFT::VV10KernelOptions opts_cap = opts_oct;
    opts_cap.max_far_memory_mb = 1;
    auto kd_cap = DFT::prepare_vv10_kernel(dg0.grid, dg0.ao, dimer->ground_density, dimer->b, dimer->C, opts_cap).value();
    const auto d_out_cap = kd_cap.apply_batch(dimer->trials).value();
    double max_cap_mev = 0.0;
    for (std::size_t i = 0; i < dimer->trials.size(); ++i)
    {
        const double ed = (dimer->trials[i].array() * d_out_dir[i].array()).sum() * kHaToMeV;
        const double ec = (dimer->trials[i].array() * d_out_cap[i].array()).sum() * kHaToMeV;
        max_cap_mev = std::max(max_cap_mev, std::abs(ed - ec));
    }
    const double cap_sym = std::abs((dimer->trials[0].array() * d_out_cap[1].array()).sum() -
                                    (dimer->trials[1].array() * d_out_cap[0].array()).sum());
    const auto st_cap = kd_cap.stats();
    const bool ok_cap = st_cap.far_memory_bytes <= 1024ULL * 1024ULL && max_cap_mev < 0.01 && cap_sym < 1e-13;
    std::printf("[Gate 3b] Water dimer memory-cap (1 MB): mem=%.2f MB, max |d2E| diff=%.6f meV, sym=%.2e %s\n",
                static_cast<double>(st_cap.far_memory_bytes) / (1024.0 * 1024.0),
                max_cap_mev, cap_sym, ok_cap ? "PASS" : "FAIL");
    if (!ok_cap)
        ++failures;

    if (do_bench)
        run_benchmarks();

    return failures == 0 ? 0 : 1;
}
