// RI-DH step 3 (docs/RI_DH_GRADIENT_SCOPE.md): the five Eq. 40 MO-ERI
// sectors from the fitted pair factors, build_dh_eq40_mo_eri_blocks with a
// pair_factors source, against the conventional builder run on the fitted AO
// tensor (mu nu|lambda sigma)_fit = sum_Q B[Q](mu,nu) B[Q](lambda,sigma),
// rebuilt here from the unpacked factors (build_ri_3index_unpacked), not from
// the packed ones the production path reads. Exact algebra: 1e-12.
//
// Two frames: one passed twice (RKS) and two different ones with unequal
// occupied/virtual counts (a UKS spin pair), plus an empty occupied space
// (a spin with no electrons), which must give empty sectors.

#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "base/types.h"
#include "basis/basis.h"
#include "basis/rifit.h"
#include "dft/dh_integrals.h"
#include "post_hf/ri/ri_eri.h"
#include "require_boys_library.h"

namespace
{
    bool g_ok = true;
    void fail(const std::string &m)
    {
        std::cerr << "FAIL: " << m << '\n';
        g_ok = false;
    }
    std::filesystem::path repo_root()
    {
        if (const char *env = std::getenv("BASIS_PATH"); env && *env)
            return std::filesystem::path(env).parent_path();
        return std::filesystem::current_path();
    }
    Eigen::MatrixXd synth(Eigen::Index r, Eigen::Index c, double seed)
    {
        Eigen::MatrixXd m(r, c);
        for (Eigen::Index i = 0; i < r; ++i)
            for (Eigen::Index j = 0; j < c; ++j)
                m(i, j) = std::sin(seed + 0.37 * i - 0.53 * j + 0.11 * i * j);
        return m;
    }
    double max_rel(const std::vector<double> &a, const std::vector<double> &b)
    {
        if (a.size() != b.size()) return 1e300;
        double d = 0.0, s = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            d = std::max(d, std::abs(a[k] - b[k]));
            s = std::max(s, std::abs(b[k]));
        }
        return d / std::max(1.0, s);
    }
}

int main()
{
    if (!require_boys_library()) return 1;

    using HartreeFock::BasisFunctions::read_gbs_basis;
    using HartreeFock::BasisFunctions::read_ri_basis;
    using namespace HartreeFock::Correlation::RI;

    const auto root = repo_root();
    HartreeFock::Molecule mol;
    mol.natoms = 3;
    mol.atomic_numbers.resize(3);
    mol.atomic_numbers << 8, 1, 1;
    mol._standard.resize(3, 3);
    mol._standard << 0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11;
    mol._standard_is_bohr = true;

    HartreeFock::Calculator calc;
    calc._molecule = mol;
    calc._basis._basis_name = "sto-3g";
    calc._basis._basis_path = (root / "basis-sets").string();
    calc._integral._engine = HartreeFock::IntegralMethod::HeadGordonPople;
    calc._mp2.use_ri = true;
    calc._mp2.ri_basis_name = "cc-pVDZ-RIFIT";
    calc._mp2.ri_basis_path = (root / "basis-sets").string();
    calc._mp2.ri_lindep = 1e-7;

    auto basis_res = read_gbs_basis((root / "basis-sets" / "sto-3g").string(),
                                    mol, HartreeFock::BasisType::Cartesian);
    if (!basis_res) { fail("read_gbs_basis: " + basis_res.error()); return 1; }
    calc._shells = std::move(*basis_res);
    auto aux_res = read_ri_basis((root / "basis-sets" / "cc-pVDZ-RIFIT").string(), mol);
    if (!aux_res) { fail("read_ri_basis: " + aux_res.error()); return 1; }
    calc._ri_aux_basis = std::make_shared<HartreeFock::AuxBasis>(std::move(*aux_res));
    if (auto p = ensure_ri_metric_ready(calc); !p) { fail(p.error()); return 1; }

    // The production source: fitted factors, no AO tensor.
    std::vector<double> unused;
    const auto source = DFT::dh_eq40_integral_source(calc, {}, unused);
    if (!source || source->pair_factors == nullptr || source->eri_ao != nullptr || !unused.empty())
    {
        fail("dh_eq40_integral_source under mp2_use_ri must give fitted factors and no AO tensor");
        return 1;
    }
    const auto nao = static_cast<std::size_t>(calc._shells.nbasis());
    if (source->nao != nao) { fail("source dimension"); return 1; }

    // The oracle: the fitted AO tensor from the unpacked factors.
    const std::vector<Eigen::MatrixXd> B = build_ri_3index_unpacked(calc);
    std::vector<double> fitted(nao * nao * nao * nao, 0.0);
    for (const auto &q : B)
        for (std::size_t p = 0; p < nao; ++p)
            for (std::size_t r = 0; r < nao; ++r)
            {
                const double bpr = q(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(r));
                if (bpr == 0.0) continue;
                for (std::size_t s = 0; s < nao; ++s)
                    for (std::size_t t = 0; t < nao; ++t)
                        fitted[((p * nao + r) * nao + s) * nao + t] +=
                            bpr * q(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(t));
            }
    const DFT::DHEq40IntegralSource dense{&fitted, nullptr, nao};

    const auto n = static_cast<Eigen::Index>(nao);
    const struct
    {
        const char *label;
        Eigen::MatrixXd o1, v1, o2, v2;
    } frames[] = {
        {"one frame twice (RKS)", synth(n, 3, 0.1), synth(n, 4, 0.2), synth(n, 3, 0.1), synth(n, 4, 0.2)},
        {"spin pair (UKS ab)", synth(n, 3, 0.3), synth(n, 4, 0.4), synth(n, 2, 0.5), synth(n, 5, 0.6)},
        {"empty occupied space", Eigen::MatrixXd(n, 0), synth(n, 7, 0.7), synth(n, 2, 0.8), synth(n, 5, 0.9)},
    };
    for (const auto &f : frames)
    {
        const auto ri = DFT::build_dh_eq40_mo_eri_blocks(*source, f.o1, f.v1, f.o2, f.v2);
        const auto ref = DFT::build_dh_eq40_mo_eri_blocks(dense, f.o1, f.v1, f.o2, f.v2);
        if (!ri || !ref) { fail(std::string(f.label) + ": builder failed"); continue; }
        const std::pair<const char *, double> d[] = {
            {"ovov", max_rel(ri->ovov, ref->ovov)}, {"vvov", max_rel(ri->vvov, ref->vvov)},
            {"ooov", max_rel(ri->ooov, ref->ooov)}, {"ovvv", max_rel(ri->ovvv, ref->ovvv)},
            {"ovoo", max_rel(ri->ovoo, ref->ovoo)}};
        std::cout << f.label << ":";
        for (const auto &[name, v] : d)
        {
            std::cout << ' ' << name << ' ' << v;
            if (!(v <= 1e-12)) fail(std::string(f.label) + ": sector " + name + " differs");
        }
        std::cout << '\n';
        const bool empty_occ = f.o1.cols() == 0;
        if (empty_occ != ri->ovov.empty() || ri->vvov.empty() || (empty_occ && !ri->ovoo.empty()))
            fail(std::string(f.label) + ": empty-sector pattern");
    }

    // Exactly one source must be set.
    if (DFT::build_dh_eq40_mo_eri_blocks({&fitted, source->pair_factors, nao},
                                         frames[0].o1, frames[0].v1, frames[0].o2, frames[0].v2))
        fail("a source with both the tensor and the factors must be refused");

    std::cout << (g_ok ? "DH Eq. 40 RI sectors: PASS\n" : "DH Eq. 40 RI sectors: FAIL\n");
    return g_ok ? 0 : 1;
}
