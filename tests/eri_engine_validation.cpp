// Direct validation of Planck's native Gaussian integral algorithms (V02 / P1-07).
//
// Compares Obara-Saika (OS), Head-Gordon-Pople (HGP), Rys quadrature, and
// Auto across their overlapping domains:
//   - s, p, d, f angular momenta (STO-3G, 6-31G*, aug-cc-pVDZ, cc-pVTZ)
//   - diffuse and compact primitive exponents, varied contraction lengths
//   - coincident (R = 0), nearby (R = 1.4 Bohr), and well-separated (R = 15 Bohr) centers
//   - Cartesian and real-spherical harmonic representations
//   - Coulomb, long-range (omega = 0.4), and short-range (omega = 0.4) kernels
//   - full 8-fold permutational symmetry of the ERI tensor
//
// Optional `--dump-dir <dir>` writes geometries, 1e matrices (S, T, V), and full
// 2e ERI tensors (as exact IEEE-754 float64 .bin + metadata.json) so an
// independent Python test (tests/pyscf/eri_libcint_validation.py) can compare
// every element directly against Libcint.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <planck/config/basis.h>
#include "base/tables.h"
#include "base/types.h"
#include "basis/basis.h"
#include "basis/spherical.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "lookup/elements.h"
#include "require_boys_library.h"

namespace
{
    using HartreeFock::BasisType;
    using HartreeFock::ERIKernel;
    using HartreeFock::IntegralMethod;

    struct CaseSpec
    {
        std::string name;
        std::vector<int> Z;
        Eigen::MatrixXd coords_bohr;
        std::string basis_name;
        BasisType basis_type;
        ERIKernel kernel = ERIKernel::Coulomb;
        double omega = 0.0;
        double tol_abs = 1e-11;
        double tol_rel = 1e-11;
        bool dump_for_libcint = false;
    };

    struct DiffMetrics
    {
        double max_abs = 0.0;
        double norm_rel = 0.0;
        double max_sym = 0.0;
    };

    std::expected<HartreeFock::Calculator, std::string> build_system(
        const CaseSpec &spec)
    {
        HartreeFock::Calculator calc;
        HartreeFock::Molecule &mol = calc._molecule;
        const int natoms = static_cast<int>(spec.Z.size());
        mol.natoms = natoms;
        mol.charge = 0;
        mol.multiplicity = 1;
        mol.atomic_numbers.resize(natoms);
        mol.atomic_masses.resize(natoms);
        for (int a = 0; a < natoms; ++a)
        {
            mol.atomic_numbers(a) = spec.Z[static_cast<std::size_t>(a)];
            mol.atomic_masses(a) = element_from_z(static_cast<std::uint64_t>(spec.Z[static_cast<std::size_t>(a)]))->mass;
        }
        mol.set_standard_from_bohr(spec.coords_bohr);

        calc._basis._basis = spec.basis_type;
        const std::filesystem::path gbs =
            std::filesystem::path(get_basis_path()) / spec.basis_name;
        auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
            gbs.string(), mol, spec.basis_type);
        if (!basis_res)
            return std::unexpected("read_gbs_basis(" + spec.basis_name + "): " + basis_res.error());
        calc._shells = std::move(*basis_res);
        return calc;
    }

    double check_8fold_symmetry(const std::vector<double> &eri, std::size_t nb)
    {
        auto at = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) -> double
        {
            return eri[((i * nb + j) * nb + k) * nb + l];
        };
        double max_err = 0.0;
        for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                for (std::size_t k = 0; k < nb; ++k)
                    for (std::size_t l = 0; l <= k; ++l)
                    {
                        const double ref = at(i, j, k, l);
                        max_err = std::max(max_err, std::abs(at(j, i, k, l) - ref));
                        max_err = std::max(max_err, std::abs(at(i, j, l, k) - ref));
                        max_err = std::max(max_err, std::abs(at(j, i, l, k) - ref));
                        max_err = std::max(max_err, std::abs(at(k, l, i, j) - ref));
                        max_err = std::max(max_err, std::abs(at(l, k, i, j) - ref));
                        max_err = std::max(max_err, std::abs(at(k, l, j, i) - ref));
                        max_err = std::max(max_err, std::abs(at(l, k, j, i) - ref));
                    }
        return max_err;
    }

    DiffMetrics compare_tensors(const std::vector<double> &a,
                                const std::vector<double> &ref,
                                std::size_t nb)
    {
        DiffMetrics m;
        double sum_diff2 = 0.0;
        double sum_ref2 = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i)
        {
            const double d = a[i] - ref[i];
            m.max_abs = std::max(m.max_abs, std::abs(d));
            sum_diff2 += d * d;
            sum_ref2 += ref[i] * ref[i];
        }
        const double denom = std::max(1.0, std::sqrt(sum_ref2));
        m.norm_rel = std::sqrt(sum_diff2) / denom;
        m.max_sym = check_8fold_symmetry(a, nb);
        return m;
    }

    void write_f64_bin(const std::filesystem::path &path, const double *data, std::size_t count)
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(data),
                  static_cast<std::streamsize>(count * sizeof(double)));
    }
} // namespace

int main(int argc, char **argv)
{
    if (!require_boys_library())
        return 1;

    std::filesystem::path dump_dir;
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--dump-dir" && i + 1 < argc)
            dump_dir = argv[++i];
    }
    if (!dump_dir.empty())
        std::filesystem::create_directories(dump_dir);

    // Coordinates in Bohr (exact frame shared with Python/Libcint).
    Eigen::MatrixXd h2o_bohr(3, 3);
    h2o_bohr << 0.0, 0.0, 0.221430547,
        0.0, 1.430900637, -0.885722188,
        0.0, -1.430900637, -0.885722188;

    Eigen::MatrixXd hf_bohr(2, 3);
    hf_bohr << 0.0, 0.0, 0.0,
        0.0, 0.0, 1.7328795;

    auto make_he2 = [](double r_bohr)
    {
        Eigen::MatrixXd coords(2, 3);
        coords << 0.0, 0.0, 0.0,
            0.0, 0.0, r_bohr;
        return coords;
    };

    const std::vector<CaseSpec> cases = {
        // 1. Standard s/p contracted basis + range-separated kernels
        {"h2o_sto3g_cart_coulomb", {8, 1, 1}, h2o_bohr, "sto-3g", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-12, 1e-12, false},
        {"h2o_sto3g_cart_lr", {8, 1, 1}, h2o_bohr, "sto-3g", BasisType::Cartesian, ERIKernel::LongRange, 0.4, 1e-11, 1e-11, false},
        {"h2o_sto3g_cart_sr", {8, 1, 1}, h2o_bohr, "sto-3g", BasisType::Cartesian, ERIKernel::ShortRange, 0.4, 1e-11, 1e-11, false},
        // 2. d-shells, Cartesian and Spherical
        {"h2o_631gs_cart", {8, 1, 1}, h2o_bohr, "6-31g*", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-11, 1e-11, true},
        {"h2o_631gs_sph", {8, 1, 1}, h2o_bohr, "6-31g*", BasisType::Spherical, ERIKernel::Coulomb, 0.0, 1e-11, 1e-11, true},
        // 3. Diffuse exponents (aug-cc-pVDZ)
        {"h2o_augccpvdz_cart", {8, 1, 1}, h2o_bohr, "aug-cc-pVDZ", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-11, 1e-11, false},
        {"h2o_augccpvdz_sph", {8, 1, 1}, h2o_bohr, "aug-cc-pVDZ", BasisType::Spherical, ERIKernel::Coulomb, 0.0, 1e-11, 1e-11, true},
        // 4. Compact + f-shells (HF / cc-pVTZ), Cartesian and Spherical
        {"hf_ccpvtz_cart", {9, 1}, hf_bohr, "cc-pVTZ", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-10, 1e-11, true},
        {"hf_ccpvtz_sph", {9, 1}, hf_bohr, "cc-pVTZ", BasisType::Spherical, ERIKernel::Coulomb, 0.0, 1e-10, 1e-11, true},
        // 5. Nuclear separation scan: coincident (R=0), nearby (R=1.4), well-separated (R=15)
        {"he2_ccpvtz_coincident", {2, 2}, make_he2(0.0), "cc-pVTZ", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-10, 1e-11, false},
        {"he2_ccpvtz_nearby", {2, 2}, make_he2(1.4), "cc-pVTZ", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-10, 1e-11, false},
        {"he2_ccpvtz_far", {2, 2}, make_he2(15.0), "cc-pVTZ", BasisType::Cartesian, ERIKernel::Coulomb, 0.0, 1e-10, 1e-11, false},
    };

    int failures = 0;
    std::ostringstream manifest;
    manifest << std::setprecision(17) << "{\n  \"cases\": [\n";
    bool first_manifest = true;

    for (const auto &spec : cases)
    {
        auto calc_res = build_system(spec);
        if (!calc_res)
        {
            std::cerr << "FAIL: " << calc_res.error() << '\n';
            return 1;
        }
        auto &calc = *calc_res;
        const auto shell_pairs = build_shellpairs(calc._shells);
        const std::size_t n_cart = calc._shells.nbasis();

        std::size_t nb = n_cart;
        const Eigen::MatrixXd &C_sph = calc._shells._cart_to_sph;
        if (spec.basis_type == BasisType::Spherical)
        {
            if (C_sph.rows() == 0 || static_cast<std::size_t>(C_sph.cols()) != n_cart)
            {
                std::cerr << "FAIL: missing normalized _cart_to_sph transform\n";
                return 1;
            }
            nb = static_cast<std::size_t>(C_sph.rows());
        }

        auto eval_engine = [&](IntegralMethod engine) -> std::vector<double>
        {
            if (spec.basis_type == BasisType::Cartesian)
                return _compute_2e(shell_pairs, n_cart, engine, spec.kernel, spec.omega, 0.0, nullptr);
            auto res = _compute_2e_spherical(shell_pairs, n_cart, C_sph, engine, 0.0, nullptr);
            if (!res)
            {
                std::cerr << "FAIL: _compute_2e_spherical: " << res.error() << '\n';
                std::exit(1);
            }
            return std::move(*res);
        };

        const std::vector<double> eri_os = eval_engine(IntegralMethod::ObaraSaika);
        const std::vector<double> eri_hgp = eval_engine(IntegralMethod::HeadGordonPople);
        const std::vector<double> eri_rys = eval_engine(IntegralMethod::RysQuadrature);
        const std::vector<double> eri_auto = eval_engine(IntegralMethod::Auto);

        const double os_sym = check_8fold_symmetry(eri_os, nb);
        const DiffMetrics m_hgp = compare_tensors(eri_hgp, eri_os, nb);
        const DiffMetrics m_rys = compare_tensors(eri_rys, eri_os, nb);
        const DiffMetrics m_auto = compare_tensors(eri_auto, eri_os, nb);

        std::printf(
            "%-24s nb=%2zu | sym=%.2e | HGP-OS max=%.2e rel=%.2e | Rys-OS max=%.2e rel=%.2e | Auto-OS max=%.2e rel=%.2e\n",
            spec.name.c_str(), nb, os_sym,
            m_hgp.max_abs, m_hgp.norm_rel,
            m_rys.max_abs, m_rys.norm_rel,
            m_auto.max_abs, m_auto.norm_rel);

        auto check_m = [&](const char *label, const DiffMetrics &m)
        {
            if (m.max_abs > spec.tol_abs || m.norm_rel > spec.tol_rel || m.max_sym > spec.tol_abs)
            {
                std::printf("FAIL: %s (%s) exceeded tolerance: max_abs=%.3e rel=%.3e sym=%.3e\n",
                            spec.name.c_str(), label, m.max_abs, m.norm_rel, m.max_sym);
                ++failures;
            }
        };
        if (os_sym > spec.tol_abs)
        {
            std::printf("FAIL: %s (OS sym) = %.3e\n", spec.name.c_str(), os_sym);
            ++failures;
        }
        check_m("HGP vs OS", m_hgp);
        check_m("Rys vs OS", m_rys);
        check_m("Auto vs OS", m_auto);

        if (!dump_dir.empty() && spec.dump_for_libcint)
        {
            auto [S_cart, T_cart] = _compute_1e(shell_pairs, n_cart, IntegralMethod::ObaraSaika, nullptr);
            Eigen::MatrixXd V_cart = _compute_nuclear_attraction(shell_pairs, n_cart, calc._molecule, IntegralMethod::ObaraSaika, nullptr);
            auto S_w = HartreeFock::BasisFunctions::to_working(calc._shells, S_cart);
            auto T_w = HartreeFock::BasisFunctions::to_working(calc._shells, T_cart);
            auto V_w = HartreeFock::BasisFunctions::to_working(calc._shells, V_cart);
            if (!S_w || !T_w || !V_w)
            {
                std::cerr << "FAIL: to_working failed\n";
                return 1;
            }
            const Eigen::MatrixXd &S = *S_w;
            const Eigen::MatrixXd &T = *T_w;
            const Eigen::MatrixXd &V = *V_w;

            // Convert Eigen column-major matrices to row-major flat vectors for NumPy.
            auto to_row_major = [](const Eigen::MatrixXd &M) -> std::vector<double>
            {
                std::vector<double> buf(static_cast<std::size_t>(M.rows() * M.cols()));
                for (Eigen::Index r = 0; r < M.rows(); ++r)
                    for (Eigen::Index c = 0; c < M.cols(); ++c)
                        buf[static_cast<std::size_t>(r * M.cols() + c)] = M(r, c);
                return buf;
            };
            const auto S_vec = to_row_major(S);
            const auto T_vec = to_row_major(T);
            const auto V_vec = to_row_major(V);

            const std::filesystem::path cdir = dump_dir / spec.name;
            std::filesystem::create_directories(cdir);
            write_f64_bin(cdir / "S.bin", S_vec.data(), S_vec.size());
            write_f64_bin(cdir / "T.bin", T_vec.data(), T_vec.size());
            write_f64_bin(cdir / "V.bin", V_vec.data(), V_vec.size());
            write_f64_bin(cdir / "eri_os.bin", eri_os.data(), eri_os.size());
            write_f64_bin(cdir / "eri_hgp.bin", eri_hgp.data(), eri_hgp.size());
            write_f64_bin(cdir / "eri_rys.bin", eri_rys.data(), eri_rys.size());
            write_f64_bin(cdir / "eri_auto.bin", eri_auto.data(), eri_auto.size());

            if (!first_manifest)
                manifest << ",\n";
            first_manifest = false;
            manifest << "    {\n"
                     << "      \"name\": \"" << spec.name << "\",\n"
                     << "      \"basis\": \"" << spec.basis_name << "\",\n"
                     << "      \"spherical\": " << (spec.basis_type == BasisType::Spherical ? "true" : "false") << ",\n"
                     << "      \"nb\": " << nb << ",\n"
                     << "      \"Z\": [";
            for (std::size_t a = 0; a < spec.Z.size(); ++a)
                manifest << (a ? ", " : "") << spec.Z[a];
            manifest << "],\n      \"coords_bohr\": [";
            for (Eigen::Index a = 0; a < spec.coords_bohr.rows(); ++a)
                manifest << (a ? ", " : "") << "[" << spec.coords_bohr(a, 0) << ", "
                         << spec.coords_bohr(a, 1) << ", " << spec.coords_bohr(a, 2) << "]";
            manifest << "]\n    }";
        }
    }

    manifest << "\n  ]\n}\n";
    if (!dump_dir.empty())
    {
        std::ofstream mf(dump_dir / "manifest.json");
        mf << manifest.str();
    }

    if (failures > 0)
    {
        std::printf("FAILED: %d integral checks failed\n", failures);
        return 1;
    }
    std::puts("planck-eri-engine-validation: ALL CHECKS PASSED");
    return 0;
}
