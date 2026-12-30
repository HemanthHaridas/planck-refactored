// Independent coupled-cluster residual and energy validation (P1-02 / V04-V06).
//
// Validates Planck's spin-adapted compiled C++ CC kernels (CCSD, CCSDT, CCSDTQ)
// against:
//   1. Exact determinant-space similarity transformation
//        R_mu = <Phi_mu| e^{-T} H e^{T} |Phi_0>
//      evaluated via evaluate_determinant_rcc_residuals at identical nonzero
//      trial amplitudes across all excitation ranks (1..4) and higher-Sz sectors.
//   2. Converged FCI energies on:
//        - H2 / cc-pVDZ (CCSD == FCI, 2-electron exactness)
//        - LiH / STO-3G (generated CCSDT vs determinant-space CCSDT)
//        - H4 / STO-3G  (4-electron strongly correlated model, CCSDTQ == FCI)
//        - H4 / 6-31G   (4-electron model with 6 virtual spatial MOs, CCSDTQ == FCI)
//
// Optional `--dump-dir <dir>` writes the MO integrals, nonzero trial amplitudes,
// and compiled C++ residuals as IEEE-754 float64 binaries + metadata.json so
// Python (tests/pyscf/cc_residual_equivalence.py) can verify elementwise
// agreement across all four representations:
//   (1) independent Python determinant-space e^{-T} H e^T |Phi_0>,
//   (2) Wick-generated expressions,
//   (3) Diagram-generated expressions, and
//   (4) Spin-adapted compiled C++ kernels.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "io/logging.h"
#include "lookup/elements.h"
#include "post_hf/cc/determinant_space.h"
#include "post_hf/cc/generated_arbitrary_runtime.h"
#include "post_hf/cc/generated_kernel_registry.h"
#include "post_hf/cc/mo_blocks.h"
#include "post_hf/cc/solver_arbitrary.h"
#include "post_hf/fci.h"
#include "require_boys_library.h"
#include "scf/scf.h"

#ifndef PLANCK_CC_MAXORDER
#define PLANCK_CC_MAXORDER 3
#endif
#ifndef PLANCK_CC_ARBITRARY_LOWER_RANKS
#define PLANCK_CC_ARBITRARY_LOWER_RANKS 0
#endif

namespace
{
    using namespace HartreeFock::Correlation::CC;

    struct ResidualErrorMetrics
    {
        double max_abs = 0.0;
        double norm_rel = 0.0;
        double max_signal = 0.0;
    };

    ResidualErrorMetrics compare_flat(const std::vector<double> &a,
                                      const std::vector<double> &ref)
    {
        ResidualErrorMetrics m;
        double diff2 = 0.0;
        double ref2 = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i)
        {
            const double d = a[i] - ref[i];
            m.max_abs = std::max(m.max_abs, std::abs(d));
            m.max_signal = std::max(m.max_signal, std::abs(ref[i]));
            diff2 += d * d;
            ref2 += ref[i] * ref[i];
        }
        m.norm_rel = std::sqrt(diff2) / std::max(1.0, std::sqrt(ref2));
        return m;
    }

    double compute_nuclear_repulsion(const HartreeFock::Molecule &mol)
    {
        double e_nuc = 0.0;
        for (int a = 0; a < mol.natoms; ++a)
            for (int b = a + 1; b < mol.natoms; ++b)
            {
                const double r = (mol._standard.row(a) - mol._standard.row(b)).norm();
                e_nuc += static_cast<double>(mol.atomic_numbers(a) * mol.atomic_numbers(b)) / r;
            }
        return e_nuc;
    }

    std::expected<std::pair<HartreeFock::Calculator, std::vector<HartreeFock::ShellPair>>, std::string>
    setup_and_run_rhf(
        const std::vector<int> &Z,
        const Eigen::MatrixXd &coords_bohr,
        const std::string &basis_name,
        HartreeFock::BasisType basis_type)
    {
        HartreeFock::Calculator calc;
        HartreeFock::Molecule &mol = calc._molecule;
        const int natoms = static_cast<int>(Z.size());
        mol.natoms = natoms;
        mol.charge = 0;
        mol.multiplicity = 1;
        mol.atomic_numbers.resize(natoms);
        mol.atomic_masses.resize(natoms);
        for (int a = 0; a < natoms; ++a)
        {
            mol.atomic_numbers(a) = Z[static_cast<std::size_t>(a)];
            mol.atomic_masses(a) = element_from_z(static_cast<std::uint64_t>(Z[static_cast<std::size_t>(a)]))->mass;
        }
        mol.set_standard_from_bohr(coords_bohr);

        calc._basis._basis = basis_type;
        calc._basis._basis_name = basis_name;
        const std::filesystem::path gbs =
            std::filesystem::path(get_basis_path()) / basis_name;
        auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
            gbs.string(), mol, basis_type);
        if (!basis_res)
            return std::unexpected("read_gbs_basis: " + basis_res.error());
        calc._shells = std::move(*basis_res);
        calc._nuclear_repulsion = compute_nuclear_repulsion(mol);

        calc._scf._scf = HartreeFock::SCFType::RHF;
        calc._scf._mode = HartreeFock::SCFMode::Conventional;
        calc._scf._guess = HartreeFock::SCFGuess::HCore;
        calc._scf._use_DIIS = true;
        calc._scf._DIIS_dim = 8;
        calc._scf._max_cycles = 200;
        calc._scf._tol_energy = 1e-13;
        calc._scf._tol_density = 1e-12;
        calc._scf._cc_damping = 0.7;
        calc._integral._engine = HartreeFock::IntegralMethod::Auto;
        calc._integral._tol_eri = 1e-14;

        auto shell_pairs = build_shellpairs(calc._shells);
        const std::size_t n_cart = calc._shells.nbasis();
        auto [S_c, T_c] = _compute_1e(shell_pairs, n_cart, calc._integral._engine, nullptr);
        Eigen::MatrixXd V_c = _compute_nuclear_attraction(shell_pairs, n_cart, mol, calc._integral._engine, nullptr);
        auto S_w = HartreeFock::BasisFunctions::to_working(calc._shells, S_c);
        auto H_w = HartreeFock::BasisFunctions::to_working(calc._shells, T_c + V_c);
        if (!S_w || !H_w)
            return std::unexpected(!S_w ? S_w.error() : H_w.error());
        calc._overlap = std::move(*S_w);
        calc._hcore = std::move(*H_w);

        auto rhf_res = HartreeFock::SCF::run_rhf(calc, shell_pairs, nullptr);
        if (!rhf_res)
            return std::unexpected("run_rhf: " + rhf_res.error());
        return std::make_pair(std::move(calc), std::move(shell_pairs));
    }

    // Build seeded nonzero spin-adapted trial amplitudes satisfying all within-spin
    // antisymmetries and closed-shell spin-flip symmetry up to `max_rank`.
    void populate_trial_amplitudes(
        ArbitraryOrderRCCAmplitudes &amps,
        int n_occ,
        int n_virt,
        int max_rank,
        std::uint64_t seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);

        if (max_rank >= 1)
        {
            auto &t1 = amps.by_rank[0];
            for (double &v : t1.data)
                v = 0.05 * dist(rng);
        }

        if (max_rank >= 2)
        {
            TensorND raw({n_occ, n_occ, n_virt, n_virt}, 0.0);
            for (double &v : raw.data)
                v = 0.04 * dist(rng);
            auto idx2 = [&](int i, int j, int a, int b) -> std::size_t
            {
                return static_cast<std::size_t>(((i * n_occ + j) * n_virt + a) * n_virt + b);
            };
            auto &t2 = amps.by_rank[1];
            for (int i = 0; i < n_occ; ++i)
                for (int j = 0; j < n_occ; ++j)
                    for (int a = 0; a < n_virt; ++a)
                        for (int b = 0; b < n_virt; ++b)
                            t2.data[idx2(i, j, a, b)] =
                                0.5 * (raw.data[idx2(i, j, a, b)] + raw.data[idx2(j, i, b, a)]);
        }

        if (max_rank >= 3)
        {
            // Generate a spin-free particle-exchange-symmetric amplitude tensor tau3
            // so all closed-shell spin sectors (aabaab and reconstructed aaaaaa)
            // arise from the same fully antisymmetric spin-orbital T3 operator.
            TensorND raw({n_occ, n_occ, n_occ, n_virt, n_virt, n_virt}, 0.0);
            for (double &v : raw.data)
                v = 0.02 * dist(rng);
            auto idx3 = [&](int i, int j, int k, int a, int b, int c) -> std::size_t
            {
                return static_cast<std::size_t>(
                    ((((i * n_occ + j) * n_occ + k) * n_virt + a) * n_virt + b) * n_virt + c);
            };
            TensorND tau3({n_occ, n_occ, n_occ, n_virt, n_virt, n_virt}, 0.0);
            static constexpr int kP3[6][3] = {
                {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
            for (int i = 0; i < n_occ; ++i)
                for (int j = 0; j < n_occ; ++j)
                    for (int k = 0; k < n_occ; ++k)
                        for (int a = 0; a < n_virt; ++a)
                            for (int b = 0; b < n_virt; ++b)
                                for (int c = 0; c < n_virt; ++c)
                                {
                                    const int oo[3] = {i, j, k};
                                    const int vv[3] = {a, b, c};
                                    double acc = 0.0;
                                    for (int p = 0; p < 6; ++p)
                                        acc += raw.data[idx3(oo[kP3[p][0]], oo[kP3[p][1]], oo[kP3[p][2]],
                                                             vv[kP3[p][0]], vv[kP3[p][1]], vv[kP3[p][2]])];
                                    tau3.data[idx3(i, j, k, a, b, c)] = acc / 6.0;
                                }
            auto &t3 = amps.by_rank[2];
            for (int i = 0; i < n_occ; ++i)
                for (int j = 0; j < n_occ; ++j)
                    for (int k = 0; k < n_occ; ++k)
                        for (int a = 0; a < n_virt; ++a)
                            for (int b = 0; b < n_virt; ++b)
                                for (int c = 0; c < n_virt; ++c)
                                    t3.data[idx3(i, j, k, a, b, c)] =
                                        tau3.data[idx3(i, j, k, a, b, c)] - tau3.data[idx3(i, j, k, b, a, c)];
        }

        if (max_rank >= 4)
        {
            auto idx4 = [&](int i, int j, int k, int l, int a, int b, int c, int d) -> std::size_t
            {
                std::size_t lin = static_cast<std::size_t>(i);
                lin = lin * static_cast<std::size_t>(n_occ) + static_cast<std::size_t>(j);
                lin = lin * static_cast<std::size_t>(n_occ) + static_cast<std::size_t>(k);
                lin = lin * static_cast<std::size_t>(n_occ) + static_cast<std::size_t>(l);
                lin = lin * static_cast<std::size_t>(n_virt) + static_cast<std::size_t>(a);
                lin = lin * static_cast<std::size_t>(n_virt) + static_cast<std::size_t>(b);
                lin = lin * static_cast<std::size_t>(n_virt) + static_cast<std::size_t>(c);
                lin = lin * static_cast<std::size_t>(n_virt) + static_cast<std::size_t>(d);
                return lin;
            };

            // Generate one spin-free particle-exchange-symmetric tau4 and project
            // both aabbaabb and aaabaaab from it so all spin blocks (including
            // reconstructed aaaaaaaa) belong to a single antisymmetric T4 operator.
            TensorND raw(std::vector<int>{n_occ, n_occ, n_occ, n_occ, n_virt, n_virt, n_virt, n_virt}, 0.0);
            for (double &v : raw.data)
                v = 0.01 * dist(rng);
            TensorND tau4(std::vector<int>{n_occ, n_occ, n_occ, n_occ, n_virt, n_virt, n_virt, n_virt}, 0.0);
            std::array<int, 4> perm4 = {0, 1, 2, 3};
            std::vector<std::array<int, 4>> all_p4;
            do
            {
                all_p4.push_back(perm4);
            } while (std::next_permutation(perm4.begin(), perm4.end()));

            for (int i = 0; i < n_occ; ++i)
                for (int j = 0; j < n_occ; ++j)
                    for (int k = 0; k < n_occ; ++k)
                        for (int l = 0; l < n_occ; ++l)
                            for (int a = 0; a < n_virt; ++a)
                                for (int b = 0; b < n_virt; ++b)
                                    for (int c = 0; c < n_virt; ++c)
                                        for (int d = 0; d < n_virt; ++d)
                                        {
                                            const int oo[4] = {i, j, k, l};
                                            const int vv[4] = {a, b, c, d};
                                            double acc = 0.0;
                                            for (const auto &p : all_p4)
                                                acc += raw.data[idx4(oo[p[0]], oo[p[1]], oo[p[2]], oo[p[3]],
                                                                     vv[p[0]], vv[p[1]], vv[p[2]], vv[p[3]])];
                                            tau4.data[idx4(i, j, k, l, a, b, c, d)] = acc / 24.0;
                                        }

            // Reference sector: aabbaabb
            {
                auto &t4 = amps.by_rank[3];
                for (int i = 0; i < n_occ; ++i)
                    for (int j = 0; j < n_occ; ++j)
                        for (int k = 0; k < n_occ; ++k)
                            for (int l = 0; l < n_occ; ++l)
                                for (int a = 0; a < n_virt; ++a)
                                    for (int b = 0; b < n_virt; ++b)
                                        for (int c = 0; c < n_virt; ++c)
                                            for (int d = 0; d < n_virt; ++d)
                                            {
                                                t4.data[idx4(i, j, k, l, a, b, c, d)] =
                                                    tau4.data[idx4(i, j, k, l, a, b, c, d)] -
                                                    tau4.data[idx4(i, j, k, l, b, a, c, d)] -
                                                    tau4.data[idx4(i, j, k, l, a, b, d, c)] +
                                                    tau4.data[idx4(i, j, k, l, b, a, d, c)];
                                            }
            }

            // Higher Sz sector: aaabaaab (if present)
            for (auto &[sec_key, sec_t4] : amps.sectors)
            {
                if (sec_key.first == 4 && sec_key.second == "aaabaaab")
                {
                    static constexpr int kPerms[6][3] = {
                        {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                        {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
                    static constexpr double kSigns[6] = {1.0, -1.0, -1.0, 1.0, 1.0, -1.0};
                    for (int i = 0; i < n_occ; ++i)
                        for (int j = 0; j < n_occ; ++j)
                            for (int k = 0; k < n_occ; ++k)
                                for (int l = 0; l < n_occ; ++l)
                                    for (int a = 0; a < n_virt; ++a)
                                        for (int b = 0; b < n_virt; ++b)
                                            for (int c = 0; c < n_virt; ++c)
                                                for (int d = 0; d < n_virt; ++d)
                                                {
                                                    const int vir3[3] = {a, b, c};
                                                    double acc = 0.0;
                                                    for (int pv = 0; pv < 6; ++pv)
                                                        acc += kSigns[pv] *
                                                               tau4.data[idx4(
                                                                   i, j, k, l,
                                                                   vir3[kPerms[pv][0]], vir3[kPerms[pv][1]], vir3[kPerms[pv][2]], d)];
                                                    sec_t4.data[idx4(i, j, k, l, a, b, c, d)] = acc;
                                                }
                }
            }
        }
    }

    void write_f64(const std::filesystem::path &path, const std::vector<double> &buf)
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(double)));
    }

    bool verify_trial_residuals(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        const std::string &case_name,
        int rank,
        std::uint64_t seed,
        const std::filesystem::path &dump_dir)
    {
        auto state_res = prepare_generated_arbitrary_order_state(calc, shell_pairs, rank, case_name);
        if (!state_res)
        {
            std::cerr << "FAIL(" << case_name << "): prepare_generated_arbitrary_order_state: "
                      << state_res.error() << '\n';
            return false;
        }
        auto kernels_res = make_generated_rcc_kernels(rank);
        if (!kernels_res)
        {
            std::cerr << "FAIL(" << case_name << "): make_generated_rcc_kernels(" << rank << "): "
                      << kernels_res.error() << '\n';
            return false;
        }
        ArbitraryOrderTensorCCState<RCCReference> state = std::move(*state_res);
        const GeneratedArbitraryOrderKernels<RCCReference> kernels = std::move(*kernels_res);
        ensure_amplitude_sectors(state, kernels);

        const int n_occ = state.reference.orbital_partition.n_occ;
        const int n_virt = state.reference.orbital_partition.n_virt;
        populate_trial_amplitudes(state.amplitudes, n_occ, n_virt, rank, seed);

        auto cpp_eval = evaluate_generated_arbitrary_order_residuals(state, kernels);
        if (!cpp_eval)
        {
            std::cerr << "FAIL(" << case_name << "): evaluate_generated_arbitrary_order_residuals: "
                      << cpp_eval.error() << '\n';
            return false;
        }

        auto mo_blocks_res = build_mo_block_cache(calc, shell_pairs, state.reference.orbital_partition, case_name);
        if (!mo_blocks_res)
        {
            std::cerr << "FAIL(" << case_name << "): build_mo_block_cache: " << mo_blocks_res.error() << '\n';
            return false;
        }
        auto so_res = build_rhf_spin_orbital_system(calc, state.reference.orbital_partition, *mo_blocks_res);
        if (!so_res)
        {
            std::cerr << "FAIL(" << case_name << "): build_rhf_spin_orbital_system: " << so_res.error() << '\n';
            return false;
        }
        auto det_eval = evaluate_determinant_rcc_residuals(*so_res, state.amplitudes, rank);
        if (!det_eval)
        {
            std::cerr << "FAIL(" << case_name << "): evaluate_determinant_rcc_residuals: "
                      << det_eval.error() << '\n';
            return false;
        }

        const double e_cpp = kernels.energy(
            state.reference, state.mo_blocks, state.denominators, state.amplitudes);
        const double e_det = det_eval->electronic_energy + calc._nuclear_repulsion - calc._results.total_energy;
        const double e_diff = std::abs(e_cpp - e_det);
        std::printf("[trial] %-16s rank=%d | E_corr cpp=%.12f det=%.12f |dE|=%.3e\n",
                    case_name.c_str(), rank, e_cpp, e_det, e_diff);

        bool ok = true;
        if (e_diff > 1e-12)
        {
            std::cerr << "FAIL(" << case_name << "): correlation energy mismatch\n";
            ok = false;
        }
        for (int r = 1; r <= rank; ++r)
        {
            const auto m = compare_flat(
                cpp_eval->by_rank[static_cast<std::size_t>(r - 1)].data,
                det_eval->residuals_by_rank[static_cast<std::size_t>(r - 1)].data);
            std::printf("  rank %d ref block : max_abs=%.3e  rel=%.3e  max_signal=%.3e\n",
                        r, m.max_abs, m.norm_rel, m.max_signal);
            if (m.max_abs > 1e-11 || m.norm_rel > 1e-11 || m.max_signal <= 1e-6)
            {
                std::cerr << "FAIL(" << case_name << "): rank " << r << " residual mismatch\n";
                ok = false;
            }
        }
        for (std::size_t s = 0; s < cpp_eval->sectors.size(); ++s)
        {
            const auto &cpp_sec = cpp_eval->sectors[s];
            const auto &det_sec = det_eval->sector_residuals[s];
            const auto m = compare_flat(cpp_sec.second.data, det_sec.second.data);
            const std::string &tag = cpp_sec.first.second;
            const int r_sec = cpp_sec.first.first;
            int n_a_sec = 0;
            for (int k = 0; k < r_sec; ++k)
                if (tag[static_cast<std::size_t>(k)] == 'a')
                    ++n_a_sec;
            const int n_b_sec = r_sec - n_a_sec;
            const bool physically_populated = (n_occ >= n_a_sec && n_occ >= n_b_sec &&
                                               n_virt >= n_a_sec && n_virt >= n_b_sec);
            std::printf("  sector (%d, %s): max_abs=%.3e  rel=%.3e  max_signal=%.3e%s\n",
                        r_sec, tag.c_str(),
                        m.max_abs, m.norm_rel, m.max_signal,
                        physically_populated ? "" : "  [pauli-empty for n_occ<3]");
            if (m.max_abs > 1e-11 || m.norm_rel > 1e-11 ||
                (physically_populated && m.max_signal <= 1e-6))
            {
                std::cerr << "FAIL(" << case_name << "): sector " << tag << " mismatch\n";
                ok = false;
            }
        }

        if (!dump_dir.empty())
        {
            const std::filesystem::path cdir = dump_dir / case_name;
            std::filesystem::create_directories(cdir);

            // Spatial Fock matrix in MO basis (n_mo x n_mo)
            const auto &ref = state.reference.orbital_partition;
            const int n_mo = ref.n_mo;
            Eigen::MatrixXd C_full(ref.n_ao, n_mo);
            C_full.leftCols(n_occ) = ref.C_occ;
            C_full.rightCols(n_virt) = ref.C_virt;
            const Eigen::MatrixXd f_spatial = C_full.transpose() * calc._info._scf.alpha.fock * C_full;
            std::vector<double> f_vec(static_cast<std::size_t>(n_mo * n_mo));
            for (int p = 0; p < n_mo; ++p)
                for (int q = 0; q < n_mo; ++q)
                    f_vec[static_cast<std::size_t>(p * n_mo + q)] = f_spatial(p, q);
            write_f64(cdir / "fock_spatial.bin", f_vec);
            write_f64(cdir / "eri_chem.bin", mo_blocks_res->full.data);

            for (int r = 1; r <= rank; ++r)
            {
                write_f64(cdir / ("t" + std::to_string(r) + ".bin"),
                          state.amplitudes.by_rank[static_cast<std::size_t>(r - 1)].data);
                write_f64(cdir / ("r" + std::to_string(r) + "_cpp.bin"),
                          cpp_eval->by_rank[static_cast<std::size_t>(r - 1)].data);
                write_f64(cdir / ("r" + std::to_string(r) + "_det.bin"),
                          det_eval->residuals_by_rank[static_cast<std::size_t>(r - 1)].data);
            }
            for (std::size_t s = 0; s < state.amplitudes.sectors.size(); ++s)
            {
                const std::string &tag = state.amplitudes.sectors[s].first.second;
                write_f64(cdir / ("t_" + tag + ".bin"), state.amplitudes.sectors[s].second.data);
                write_f64(cdir / ("r_" + tag + "_cpp.bin"), cpp_eval->sectors[s].second.data);
                write_f64(cdir / ("r_" + tag + "_det.bin"), det_eval->sector_residuals[s].second.data);
            }

            std::ofstream meta(cdir / "meta.json");
            meta << "{\n"
                 << "  \"name\": \"" << case_name << "\",\n"
                 << "  \"rank\": " << rank << ",\n"
                 << "  \"n_occ\": " << n_occ << ",\n"
                 << "  \"n_virt\": " << n_virt << ",\n"
                 << "  \"n_mo\": " << n_mo << ",\n"
                 << "  \"e_scf\": " << std::format("{:.17g}", calc._results.total_energy) << ",\n"
                 << "  \"e_corr_cpp\": " << std::format("{:.17g}", e_cpp) << ",\n"
                 << "  \"e_corr_det\": " << std::format("{:.17g}", e_det) << ",\n"
                 << "  \"sectors\": [";
            for (std::size_t s = 0; s < state.amplitudes.sectors.size(); ++s)
            {
                meta << (s ? ", " : "") << "\"" << state.amplitudes.sectors[s].first.second << "\"";
            }
            meta << "]\n}\n";
        }
        return ok;
    }

    std::expected<double, std::string> solve_generated_cc_energy(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs,
        int rank,
        const std::string &tag)
    {
        auto state_res = prepare_generated_arbitrary_order_state(calc, shell_pairs, rank, tag);
        if (!state_res)
            return std::unexpected(state_res.error());
        auto kernels_res = make_generated_rcc_kernels(rank);
        if (!kernels_res)
            return std::unexpected(kernels_res.error());
        ensure_amplitude_sectors(*state_res, *kernels_res);
        auto solve_res = run_generated_arbitrary_order_iterations(
            std::move(*state_res), *kernels_res, 200, 1e-12, 1e-11, 0.7, true, 8, tag);
        if (!solve_res)
            return std::unexpected(solve_res.error());
        if (!solve_res->converged)
            return std::unexpected(tag + ": did not converge");
        return calc._results.total_energy + solve_res->correlation_energy;
    }

    std::expected<double, std::string> solve_fci_energy(
        HartreeFock::Calculator calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs)
    {
        calc._active_space.nroots = 1;
        auto res = HartreeFock::Correlation::run_fci(calc, shell_pairs);
        if (!res)
            return std::unexpected(res.error());
        return calc._results.correlated_total_energy;
    }
} // namespace

int main(int argc, char **argv)
{
    HartreeFock::Logger::ScopedSilence silence_logs;
    if (!require_boys_library())
        return 1;

    std::filesystem::path dump_dir;
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--dump-dir" && i + 1 < argc)
            dump_dir = argv[++i];
    }

    bool ok = true;

    // 1. H2 / cc-pVDZ: CCSD == FCI (2-electron limit)
    {
        Eigen::MatrixXd h2(2, 3);
        h2 << 0.0, 0.0, 0.0,
            0.0, 0.0, 0.741 * ANGSTROM_TO_BOHR;
        auto sys = setup_and_run_rhf({1, 1}, h2, "cc-pVDZ", HartreeFock::BasisType::Spherical);
        if (!sys)
        {
            std::cerr << "FAIL(H2): " << sys.error() << '\n';
            return 1;
        }
        auto e_ccsd = solve_generated_cc_energy(sys->first, sys->second, 2, "H2-CCSD");
        auto e_fci = solve_fci_energy(sys->first, sys->second);
        if (!e_ccsd || !e_fci)
        {
            std::cerr << "FAIL(H2): " << (!e_ccsd ? e_ccsd.error() : e_fci.error()) << '\n';
            return 1;
        }
        const double diff = std::abs(*e_ccsd - *e_fci);
        std::printf("[energy] H2/cc-pVDZ   CCSD=%.12f  FCI=%.12f  |dE|=%.3e\n", *e_ccsd, *e_fci, diff);
        if (diff > 1e-10)
            ok = false;
    }

    // 2. LiH / STO-3G: generated CCSD (always) and CCSDT (when lower ranks enabled)
    //    vs determinant-space reference + trial residuals
    {
        Eigen::MatrixXd lih(2, 3);
        lih << 0.0, 0.0, 0.0,
            0.0, 0.0, 1.600 * ANGSTROM_TO_BOHR;
        auto sys = setup_and_run_rhf({3, 1}, lih, "sto-3g", HartreeFock::BasisType::Cartesian);
        if (!sys)
        {
            std::cerr << "FAIL(LiH): " << sys.error() << '\n';
            return 1;
        }
        ok = verify_trial_residuals(sys->first, sys->second, "lih_sto3g_ccsd", 2, 11, dump_dir) && ok;
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
        auto e_gen = solve_generated_cc_energy(sys->first, sys->second, 3, "LiH-CCSDT");
        auto ref_res = build_canonical_rhf_cc_reference(sys->first);
        auto blk_res = ref_res ? build_mo_block_cache(sys->first, sys->second, ref_res->orbital_partition, "LiH-det")
                               : std::unexpected(ref_res.error());
        auto so_res = blk_res ? build_rhf_spin_orbital_system(sys->first, ref_res->orbital_partition, *blk_res)
                              : std::unexpected(blk_res.error());
        auto det_corr = so_res ? solve_determinant_cc(sys->first, *so_res, 3, "LiH-det")
                               : std::unexpected(so_res.error());
        if (!e_gen || !det_corr)
        {
            std::cerr << "FAIL(LiH): " << (!e_gen ? e_gen.error() : det_corr.error()) << '\n';
            return 1;
        }
        const double e_det = sys->first._results.total_energy + *det_corr;
        const double diff = std::abs(*e_gen - e_det);
        std::printf("[energy] LiH/STO-3G   CCSDT(gen)=%.12f  CCSDT(det)=%.12f  |dE|=%.3e\n",
                    *e_gen, e_det, diff);
        if (diff > 1e-10)
            ok = false;
        ok = verify_trial_residuals(sys->first, sys->second, "lih_sto3g_ccsdt", 3, 17, dump_dir) && ok;
#else
        std::puts("[skip]   LiH/STO-3G   CCSDT skipped (requires -DPLANCK_CC_ARBITRARY_LOWER_RANKS=ON)");
#endif
    }

#if PLANCK_CC_MAXORDER >= 4
    // 3. H4 / STO-3G: 4-electron rectangular model, CCSDTQ == FCI + rank-4 residuals
    {
        Eigen::MatrixXd h4(4, 3);
        h4 << -1.0, -1.25, 0.0,
            1.0, -1.25, 0.0,
            1.0, 1.25, 0.0,
            -1.0, 1.25, 0.0;
        auto sys = setup_and_run_rhf({1, 1, 1, 1}, h4, "sto-3g", HartreeFock::BasisType::Cartesian);
        if (!sys)
        {
            std::cerr << "FAIL(H4/STO-3G): " << sys.error() << '\n';
            return 1;
        }
        auto e_ccsd = solve_generated_cc_energy(sys->first, sys->second, 2, "H4-STO3G-CCSD");
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
        auto e_ccsdt = solve_generated_cc_energy(sys->first, sys->second, 3, "H4-STO3G-CCSDT");
#endif
        auto e_ccsdtq = solve_generated_cc_energy(sys->first, sys->second, 4, "H4-STO3G-CCSDTQ");
        auto e_fci = solve_fci_energy(sys->first, sys->second);
        if (!e_ccsd
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
            || !e_ccsdt
#endif
            || !e_ccsdtq || !e_fci)
        {
            std::cerr << "FAIL(H4/STO-3G): solver error\n";
            return 1;
        }
        const double diff = std::abs(*e_ccsdtq - *e_fci);
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
        std::printf("[energy] H4/STO-3G    CCSD=%.12f  CCSDT=%.12f  CCSDTQ=%.12f  FCI=%.12f  |dE_Q|=%.3e\n",
                    *e_ccsd, *e_ccsdt, *e_ccsdtq, *e_fci, diff);
#else
        std::printf("[energy] H4/STO-3G    CCSD=%.12f  CCSDTQ=%.12f  FCI=%.12f  |dE_Q|=%.3e\n",
                    *e_ccsd, *e_ccsdtq, *e_fci, diff);
#endif
        if (diff > 1e-8)
            ok = false;
        ok = verify_trial_residuals(sys->first, sys->second, "h4_sto3g_ccsdtq", 4, 29, dump_dir) && ok;
    }

    // 4. H4 / 6-31G: 4-electron model with 6 spatial virtual orbitals (16 spin orbitals),
    //    CCSDTQ == FCI + rank-4 nonzero trial residuals
    {
        Eigen::MatrixXd h4(4, 3);
        h4 << -1.0, -1.25, 0.0,
            1.0, -1.25, 0.0,
            1.0, 1.25, 0.0,
            -1.0, 1.25, 0.0;
        auto sys = setup_and_run_rhf({1, 1, 1, 1}, h4, "6-31g", HartreeFock::BasisType::Cartesian);
        if (!sys)
        {
            std::cerr << "FAIL(H4/6-31G): " << sys.error() << '\n';
            return 1;
        }
        auto e_ccsd = solve_generated_cc_energy(sys->first, sys->second, 2, "H4-631G-CCSD");
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
        auto e_ccsdt = solve_generated_cc_energy(sys->first, sys->second, 3, "H4-631G-CCSDT");
#endif
        auto e_ccsdtq = solve_generated_cc_energy(sys->first, sys->second, 4, "H4-631G-CCSDTQ");
        auto e_fci = solve_fci_energy(sys->first, sys->second);
        if (!e_ccsd
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
            || !e_ccsdt
#endif
            || !e_ccsdtq || !e_fci)
        {
            std::cerr << "FAIL(H4/6-31G): solver error\n";
            return 1;
        }
        const double diff = std::abs(*e_ccsdtq - *e_fci);
#if PLANCK_CC_ARBITRARY_LOWER_RANKS
        std::printf("[energy] H4/6-31G     CCSD=%.12f  CCSDT=%.12f  CCSDTQ=%.12f  FCI=%.12f  |dE_Q|=%.3e\n",
                    *e_ccsd, *e_ccsdt, *e_ccsdtq, *e_fci, diff);
#else
        std::printf("[energy] H4/6-31G     CCSD=%.12f  CCSDTQ=%.12f  FCI=%.12f  |dE_Q|=%.3e\n",
                    *e_ccsd, *e_ccsdtq, *e_fci, diff);
#endif
        if (diff > 1e-8)
            ok = false;
        ok = verify_trial_residuals(sys->first, sys->second, "h4_631g_ccsdtq", 4, 43, dump_dir) && ok;
    }

    // 5. H6 / STO-3G: 6-electron ring (n_occ=3, n_virt=3, 12 spin orbitals,
    //    924 determinants) so higher-Sz sector (4, aaabaaab) is physically non-zero.
    {
        Eigen::MatrixXd h6(6, 3);
        const double r = 2.0;
        for (int a = 0; a < 6; ++a)
        {
            const double ang = (2.0 * M_PI * static_cast<double>(a)) / 6.0;
            h6(a, 0) = r * std::cos(ang);
            h6(a, 1) = r * std::sin(ang);
            h6(a, 2) = 0.0;
        }
        auto sys = setup_and_run_rhf({1, 1, 1, 1, 1, 1}, h6, "sto-3g", HartreeFock::BasisType::Cartesian);
        if (!sys)
        {
            std::cerr << "FAIL(H6/STO-3G): " << sys.error() << '\n';
            return 1;
        }
        ok = verify_trial_residuals(sys->first, sys->second, "h6_sto3g_ccsdtq", 4, 61, dump_dir) && ok;
    }
#else
    std::puts("[skip]   H4/H6        CCSDTQ skipped (requires -DPLANCK_CC_MAXORDER>=4)");
#endif

    if (!ok)
    {
        std::puts("planck-cc-residual-validation: FAILED");
        return 1;
    }
    std::puts("planck-cc-residual-validation: ALL CHECKS PASSED");
    return 0;
}
