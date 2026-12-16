// Validates HartreeFock::SCF::rebuild_basis_dependent_state — the helper that
// will be wired into geomopt and freq in Phase 3 Step 2. Currently no live
// caller; this test is the contract.
//
// What we check:
//   1. Cartesian water/STO-3G: _overlap diagonal is 1.0 (basis normalization),
//      _overlap is symmetric, _hcore is symmetric, shape is nbasis × nbasis.
//   2. Spherical water/6-31g*: same checks at nbasis_sph × nbasis_sph. The
//      key property here is diag(_overlap) = 1 — the *whole point* of the
//      cart_to_sph row-normalization step inside the helper. If the helper
//      forgets the normalization, this assertion fails.
//   3. Idempotency in spherical mode: calling the helper twice in a row
//      yields the same _cart_to_sph (the second call sees the already-
//      normalized C and should leave it alone, since norm² = 1 already).
//      This is the property the geomopt inner loop relies on when the basis
//      object happens to be reused unchanged across a step.
//   4. read_gbs_basis normalizes C at read time from the closed-form
//      same-centre overlap (docs/SPHERICAL_DFT.md S0.5): it must match
//      the S_cart-based normalization, s through h (cc-pV5Z), and the C read
//      at one geometry must give diag(C S Cᵀ) = 1 at another.
//   5. move_to_geometry (A2 stage 1): it clears _eri, the SAO basis, the group
//      operations, the published results and the
//      convergence flag, and carries the density over only when its provenance
//      matches: a basis of equal size (3-21G against 6-31G on water), another
//      charge or multiplicity, or DensityReuse::None each start fresh.
//      The user's SCF cycle limit survives every move: initialize() resolves
//      0 to the size-based default once, and only 0.
//   6. The _eri cache key (CacheKey): ensure_eri returns the cached tensor
//      only while eri_cache_key() equals the key it was stored with; a change of
//      coordinates, basis name or type, engine, tol_eri or the integral-symmetry
//      flag drops it and builds afresh.

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <planck/config/basis.h>
#include "base/types.h"
#include "basis/basis.h"
#include "basis/spherical.h"
#include "integrals/base.h"
#include "integrals/shellpair.h"
#include "post_hf/integrals.h"
#include "scf/working_state.h"
#include "symmetry/symmetry.h"
#include "require_boys_library.h"

namespace
{
    bool g_ok = true;

    void fail(const std::string &msg)
    {
        std::cerr << "[FAIL] " << msg << '\n';
        g_ok = false;
    }

    std::expected<HartreeFock::Calculator, std::string> make_water_calculator(
        const std::string &basis_name,
        HartreeFock::BasisType basis_type,
        double h_shift = 0.0) // Å added to both H z coordinates
    {
        HartreeFock::Calculator calc;
        HartreeFock::Molecule &mol = calc._molecule;

        // Water geometry matching the spherical gradient regression fixture.
        const std::vector<int> Z = {8, 1, 1};
        const std::vector<std::array<double, 3>> xyz = {
            {0.000000, 0.000000, 0.117176},
            {0.000000, 0.757200, -0.468704},
            {0.000000, -0.757200, -0.468704},
        };

        const std::size_t n = Z.size();
        mol.natoms = n;
        mol.charge = 0;
        mol.multiplicity = 1;
        mol.atomic_numbers.resize(n);
        mol.atomic_masses.resize(n);
        mol.coordinates.resize(n, 3);
        for (std::size_t i = 0; i < n; ++i)
        {
            mol.atomic_numbers[static_cast<Eigen::Index>(i)] = Z[i];
            mol.atomic_masses[static_cast<Eigen::Index>(i)] = 1.0;
            for (int q = 0; q < 3; ++q)
                mol.coordinates(static_cast<Eigen::Index>(i), q) = xyz[i][q] + (q == 2 && Z[i] == 1 ? h_shift : 0.0);
        }

        calc._basis._basis = basis_type;
        calc._basis._basis_name = basis_name;
        calc.prepare_coordinates();

        if (auto r = HartreeFock::Symmetry::detectSymmetry(mol, HartreeFock::Units::Angstrom); !r)
            return std::unexpected("detectSymmetry: " + r.error());

        const std::filesystem::path gbs =
            std::filesystem::path(get_basis_path()) / basis_name;
        auto basis_res = HartreeFock::BasisFunctions::read_gbs_basis(
            gbs.string(), mol, calc._basis._basis);
        if (!basis_res)
            return std::unexpected("read_gbs_basis: " + basis_res.error());
        calc._shells = std::move(*basis_res);

        if (auto r = calc.initialize(); !r)
            return std::unexpected("initialize: " + r.error());

        return calc;
    }

    bool symmetric(const Eigen::MatrixXd &M, double tol)
    {
        if (M.rows() != M.cols())
            return false;
        return (M - M.transpose()).cwiseAbs().maxCoeff() < tol;
    }

    void check_cartesian()
    {
        auto calc_res = make_water_calculator("sto-3g", HartreeFock::BasisType::Cartesian);
        if (!calc_res)
        {
            fail("cartesian: setup failed: " + calc_res.error());
            return;
        }
        HartreeFock::Calculator calc = std::move(*calc_res);

        auto sp_res = HartreeFock::SCF::rebuild_basis_dependent_state(calc);
        if (!sp_res)
        {
            fail("cartesian: helper returned error: " + sp_res.error());
            return;
        }

        const auto nb = static_cast<Eigen::Index>(calc._shells.nbasis());
        if (calc._overlap.rows() != nb || calc._overlap.cols() != nb)
            fail("cartesian: _overlap shape is "
                 + std::to_string(calc._overlap.rows()) + "×"
                 + std::to_string(calc._overlap.cols()) + ", expected "
                 + std::to_string(nb) + "²");

        const double diag_err = (calc._overlap.diagonal() -
                                 Eigen::VectorXd::Ones(calc._overlap.rows())).cwiseAbs().maxCoeff();
        if (diag_err > 1e-12)
            fail("cartesian: diag(_overlap) deviates from 1 by " + std::to_string(diag_err));

        if (!symmetric(calc._overlap, 1e-12))
            fail("cartesian: _overlap is not symmetric");
        if (!symmetric(calc._hcore, 1e-12))
            fail("cartesian: _hcore is not symmetric");
        if (calc._hcore.rows() != nb || calc._hcore.cols() != nb)
            fail("cartesian: _hcore shape mismatch");
    }

    void check_spherical()
    {
        auto calc_res = make_water_calculator("6-31g*", HartreeFock::BasisType::Spherical);
        if (!calc_res)
        {
            fail("spherical: setup failed: " + calc_res.error());
            return;
        }
        HartreeFock::Calculator calc = std::move(*calc_res);

        if (!calc._shells._spherical)
        {
            fail("spherical: _shells._spherical not set after read_gbs_basis");
            return;
        }

        auto sp_res = HartreeFock::SCF::rebuild_basis_dependent_state(calc);
        if (!sp_res)
        {
            fail("spherical: helper returned error: " + sp_res.error());
            return;
        }

        const auto nb_sph = static_cast<Eigen::Index>(calc._shells.nbasis_sph());
        if (calc._overlap.rows() != nb_sph || calc._overlap.cols() != nb_sph)
            fail("spherical: _overlap shape is "
                 + std::to_string(calc._overlap.rows()) + "×"
                 + std::to_string(calc._overlap.cols()) + ", expected "
                 + std::to_string(nb_sph) + "² (nbasis_sph)");

        // The critical contract: diag(_overlap) = 1 after the helper runs.
        // This is what the row-normalization step inside the helper buys us.
        // Without normalization, d-shell entries drift to ~3/5 or similar.
        const double diag_err = (calc._overlap.diagonal() -
                                 Eigen::VectorXd::Ones(calc._overlap.rows())).cwiseAbs().maxCoeff();
        if (diag_err > 1e-12)
            fail("spherical: diag(_overlap) deviates from 1 by " + std::to_string(diag_err)
                 + " — the cart_to_sph row-normalization step may be missing");

        if (!symmetric(calc._overlap, 1e-12))
            fail("spherical: _overlap is not symmetric");
        if (!symmetric(calc._hcore, 1e-12))
            fail("spherical: _hcore is not symmetric");

        // _cart_to_sph still has the right outer shape [nbasis_sph × nbasis_cart].
        if (calc._shells._cart_to_sph.rows() != nb_sph ||
            calc._shells._cart_to_sph.cols() != static_cast<Eigen::Index>(calc._shells.nbasis()))
            fail("spherical: _cart_to_sph shape changed unexpectedly");

        // Idempotency: second call leaves _cart_to_sph and _overlap unchanged
        // (within floating-point reach), since the transform is already
        // normalized against the same S_cart.
        const Eigen::MatrixXd C_first = calc._shells._cart_to_sph;
        const Eigen::MatrixXd overlap_first = calc._overlap;
        auto sp2 = HartreeFock::SCF::rebuild_basis_dependent_state(calc);
        if (!sp2)
        {
            fail("spherical: second helper call failed: " + sp2.error());
            return;
        }
        const double dC = (calc._shells._cart_to_sph - C_first).cwiseAbs().maxCoeff();
        const double dS = (calc._overlap - overlap_first).cwiseAbs().maxCoeff();
        if (dC > 1e-14)
            fail("spherical: second call moved _cart_to_sph by " + std::to_string(dC)
                 + " — normalization is not idempotent");
        if (dS > 1e-14)
            fail("spherical: second call moved _overlap by " + std::to_string(dS));
    }

    Eigen::MatrixXd overlap_cart(const HartreeFock::Basis &basis)
    {
        return _compute_1e(build_shellpairs(basis), basis.nbasis(), HartreeFock::IntegralMethod::ObaraSaika,
                           nullptr)
            .first;
    }

    void check_read_time_normalization()
    {
        Eigen::MatrixXd C_first;
        for (const double shift : {0.0, 0.25})
        {
            auto calc_res = make_water_calculator("cc-pV5Z", HartreeFock::BasisType::Spherical, shift);
            if (!calc_res)
            {
                fail("read-time normalization: setup failed: " + calc_res.error());
                return;
            }
            const HartreeFock::Basis &basis = calc_res->_shells;
            const Eigen::MatrixXd S = overlap_cart(basis);

            // The pre-S0.5 normalization, applied to a freshly built C.
            auto C_raw = HartreeFock::BasisFunctions::build_cart_to_sph(basis);
            if (!C_raw)
            {
                fail("read-time normalization: build_cart_to_sph: " + C_raw.error());
                return;
            }
            Eigen::MatrixXd C_ref = *C_raw;
            const Eigen::MatrixXd CS = C_ref * S;
            for (Eigen::Index m = 0; m < C_ref.rows(); ++m)
                C_ref.row(m) /= std::sqrt(CS.row(m).dot(C_ref.row(m)));

            const Eigen::MatrixXd &C = basis._cart_to_sph;
            double worst = 0.0;
            for (Eigen::Index m = 0; m < C.rows(); ++m)
                worst = std::max(worst, (C.row(m) - C_ref.row(m)).cwiseAbs().maxCoeff() /
                                            C_ref.row(m).cwiseAbs().maxCoeff());
            if (worst > 1e-14)
                fail("read-time C differs from the S_cart normalization by " + std::to_string(worst) +
                     " (relative, worst row)");

            if (C_first.size() == 0)
                C_first = C;
            else
            {
                // C from the first geometry, overlap from the second.
                const double diag_err =
                    ((C_first * S * C_first.transpose()).diagonal() - Eigen::VectorXd::Ones(C.rows()))
                        .cwiseAbs()
                        .maxCoeff();
                if (diag_err > 1e-13)
                    fail("C read at one geometry is not normalized at another: diag error " +
                         std::to_string(diag_err));
                if ((C - C_first).cwiseAbs().maxCoeff() != 0.0)
                    fail("read-time C depends on the geometry");
            }
        }
    }

    void check_move_to_geometry()
    {
        using HartreeFock::SCF::DensityReuse;
        auto calc_res = make_water_calculator("6-31g", HartreeFock::BasisType::Cartesian);
        auto other_res = make_water_calculator("3-21g", HartreeFock::BasisType::Cartesian);
        if (!calc_res || !other_res)
        {
            fail("move: setup failed: " + (!calc_res ? calc_res.error() : other_res.error()));
            return;
        }
        HartreeFock::Calculator calc = std::move(*calc_res);
        const auto n = static_cast<Eigen::Index>(calc.working_nbasis());
        if (calc._scf._max_cycles != HartreeFock::OptionsSCF::max_cycles_for_nbasis(calc._shells.nbasis()))
            fail("initialize: an unset max_cycles was not resolved to the size-based default");
        {
            HartreeFock::Calculator user = *other_res;
            user._info._scf.is_init = false;
            user._scf._max_cycles = 7;
            if (auto r = user.initialize(); !r || user._scf._max_cycles != 7)
                fail("initialize: a user max_cycles was replaced");
        }
        if (other_res->working_nbasis() != calc.working_nbasis())
        {
            fail("move: fixture needs 3-21G and 6-31G of equal size on water");
            return;
        }
        const Eigen::MatrixXd marker = Eigen::MatrixXd::Constant(n, n, 0.5);
        const auto stage = [&]
        {
            calc._info._scf.alpha.density = marker;
            calc._info._is_converged = true;
            calc._eri.assign(4, 1.0);
            calc._sao_transform = Eigen::MatrixXd::Identity(n, n);
            calc._use_sao_blocking = true;
            calc._use_full_symmetry = true;
            calc._group_operations.order = 6;
            calc._scf._max_cycles = 7; // a user's limit
            // Results of the last geometry.
            calc._results.total_energy = -1.0;
            calc._results.have_correlated_total_energy = true;
            calc._results.gradient = Eigen::MatrixXd::Ones(3, 3);
            calc._results.have_multipole = true;
            calc._results.frequencies = Eigen::VectorXd::Ones(3);
        };
        const auto move = [&](DensityReuse reuse, const std::string &what, bool expect_reuse)
        {
            stage();
            auto moved = HartreeFock::SCF::move_to_geometry(calc, reuse);
            if (!moved)
            {
                fail("move (" + what + "): " + moved.error());
                return;
            }
            if (moved->density_reused != expect_reuse)
                fail("move (" + what + "): density_reused should be " + (expect_reuse ? "true" : "false"));
            const bool carried = calc._info._scf.alpha.density.isApprox(marker);
            if (carried != expect_reuse)
                fail("move (" + what + "): the stored density does not match density_reused");
            if (!expect_reuse && calc._info._scf.alpha.density.cwiseAbs().maxCoeff() != 0.0)
                fail("move (" + what + "): a refused density must leave a zero density");
            if (!calc._eri.empty() || calc._info._is_converged || calc._use_sao_blocking ||
                calc._sao_transform.size() != 0 || calc._use_full_symmetry || calc._group_operations.order != 0)
                fail("move (" + what + "): _eri, convergence, the SAO basis or the group operations survived the move");
            const auto &r = calc._results;
            if (r.total_energy != 0.0 || r.have_correlated_total_energy || r.gradient.size() != 0 ||
                r.have_multipole || r.frequencies.size() != 0)
                fail("move (" + what + "): a result of the last geometry is still published");
            if (moved->shell_pairs.empty() || calc._overlap.rows() != n)
                fail("move (" + what + "): working state not rebuilt");
            if (calc._scf._max_cycles != 7)
                fail("move (" + what + "): the user's max_cycles changed");
        };

        const double e_nuc = calc._nuclear_repulsion;
        Eigen::MatrixXd displaced = calc._molecule._standard;
        displaced(1, 2) += 0.01;
        calc._molecule.set_standard_from_bohr(displaced);
        move(DensityReuse::IfCompatible, "displaced", true);
        if (std::abs(calc._nuclear_repulsion - e_nuc) < 1e-6)
            fail("move: nuclear repulsion not recomputed at the displaced geometry");
        if ((calc._molecule._coordinates - displaced).cwiseAbs().maxCoeff() != 0.0)
            fail("move: coordinate frames not synced from _standard");

        move(DensityReuse::None, "no reuse", false);

        calc._basis._basis_name = "3-21g";
        move(DensityReuse::IfCompatible, "basis of equal size", false);
        move(DensityReuse::IfCompatible, "same basis again", true);

        calc._molecule.charge = 2;
        move(DensityReuse::IfCompatible, "charge", false);
        calc._molecule.charge = 0;
        move(DensityReuse::IfCompatible, "charge restored", false);
        calc._molecule.multiplicity = 3;
        move(DensityReuse::IfCompatible, "multiplicity", false);
    }

    void check_eri_cache_key()
    {
        using Mutation = std::pair<std::string, std::function<void(HartreeFock::Calculator &)>>;
        const std::vector<Mutation> mutations = {
            {"unchanged", [](HartreeFock::Calculator &) {}},
            {"coordinates", [](HartreeFock::Calculator &c) { c._molecule._standard(0, 2) += 0.01; }},
            {"basis name", [](HartreeFock::Calculator &c) { c._basis._basis_name = "3-21g"; }},
            {"basis type", [](HartreeFock::Calculator &c) { c._basis._basis = HartreeFock::BasisType::Spherical; }},
            {"engine", [](HartreeFock::Calculator &c) { c._integral._engine = HartreeFock::IntegralMethod::HeadGordonPople; }},
            {"tol_eri", [](HartreeFock::Calculator &c) { c._integral._tol_eri *= 10.0; }},
            {"integral symmetry", [](HartreeFock::Calculator &c) { c._use_integral_symmetry = !c._use_integral_symmetry; }},
        };
        for (const auto &[name, mutate] : mutations)
        {
            auto calc_res = make_water_calculator("sto-3g", HartreeFock::BasisType::Cartesian);
            if (!calc_res)
            {
                fail("eri key: setup failed: " + calc_res.error());
                return;
            }
            HartreeFock::Calculator &calc = *calc_res;
            const std::size_t nb = calc._shells.nbasis();
            // A sentinel tensor: only the cache could return these values.
            calc._eri.assign(nb * nb * nb * nb, 42.0);
            calc._eri_key = calc.eri_cache_key();
            mutate(calc);
            std::vector<double> local;
            const auto &eri = HartreeFock::Correlation::ensure_eri(calc, build_shellpairs(calc._shells), local, "test :");
            const bool reused = &eri == &calc._eri;
            if (name == "unchanged" ? !reused : (reused || !calc._eri.empty() || eri.empty() || eri[0] == 42.0))
                fail("eri key: " + name + (name == "unchanged" ? " key did not reuse the cache" : " change reused or kept the stale tensor"));
        }
    }
} // namespace

int main()
{
    if (!require_boys_library()) return 1;

    check_cartesian();
    check_spherical();
    check_read_time_normalization();
    check_move_to_geometry();
    check_eri_cache_key();

    if (g_ok)
    {
        std::cout << "working_state_rebuild: OK\n";
        return 0;
    }
    std::cout << "working_state_rebuild: FAIL\n";
    return 1;
}
