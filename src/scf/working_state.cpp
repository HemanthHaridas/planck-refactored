#include "working_state.h"

#include <Eigen/Core>
#include <utility>

#include "basis/basis.h"
#include "basis/spherical.h"
#include "integrals/os.h"
#include "integrals/base.h"
#include "io/logging.h"
#include "symmetry/integral_symmetry.h"

void HartreeFock::SCF::warn_open_shell_hcore_guess(const HartreeFock::Calculator &calc)
{
    if (calc._scf._scf != HartreeFock::SCFType::UHF || calc._molecule.multiplicity <= 1 ||
        calc._scf._guess != HartreeFock::SCFGuess::HCore || calc._scf._stability_check)
        return;
    HartreeFock::Logger::logging(
        HartreeFock::LogLevel::Warning, "SCF Guess :",
        "Open-shell run from 'guess hcore' can converge to a symmetry-trapped saddle. "
        "Use 'guess sad', or 'stability_check true' with 'stability_follow true'.");
}

std::expected<void, std::string>
HartreeFock::SCF::compute_working_one_electron(HartreeFock::Calculator &calc,
                                               const std::vector<HartreeFock::ShellPair> &shellpairs)
{
    // Refresh integral-symmetry ops against the (possibly new) geometry before
    // requesting the symmetry-aware compute path.
    HartreeFock::Symmetry::update_integral_symmetry(calc);

    auto [S, T] =
        _compute_1e(shellpairs, calc._shells.nbasis(), calc._integral._engine,
                    calc._use_integral_symmetry ? &calc._integral_symmetry_ops : nullptr);
    Eigen::MatrixXd V = _compute_potential(
        shellpairs, calc._shells, calc._molecule, calc._integral._engine,
        calc._use_integral_symmetry ? &calc._integral_symmetry_ops : nullptr);

    // Cartesian engine output -> working basis (C is normalized at basis read,
    // so diag(_overlap) = 1 in spherical mode).
    auto S_w = HartreeFock::BasisFunctions::to_working(calc._shells, S);
    auto H_w = HartreeFock::BasisFunctions::to_working(calc._shells, T + V);
    if (!S_w || !H_w)
        return std::unexpected(!S_w ? S_w.error() : H_w.error());
    calc._overlap = std::move(*S_w);
    calc._hcore = std::move(*H_w);
    return {};
}

std::expected<std::vector<HartreeFock::ShellPair>, std::string>
HartreeFock::SCF::rebuild_basis_dependent_state(HartreeFock::Calculator &calc)
{
    std::vector<HartreeFock::ShellPair> shellpairs = build_shellpairs(calc._shells);
    if (auto r = compute_working_one_electron(calc, shellpairs); !r)
        return std::unexpected(r.error());
    return shellpairs;
}

void HartreeFock::SCF::reset_sao_state(HartreeFock::Calculator &calc)
{
    calc._sao_transform.resize(0, 0);
    calc._sao_irrep_index.clear();
    calc._sao_irrep_names.clear();
    calc._sao_block_sizes.clear();
    calc._sao_block_offsets.clear();
    calc._use_sao_blocking = false;
    // The group operations are AO matrices in the same frame as the SAO basis.
    calc._group_operations = {};
    calc._use_full_symmetry = false;
}

std::expected<HartreeFock::SCF::GeometryMove, std::string>
HartreeFock::SCF::move_to_geometry(HartreeFock::Calculator &calc, DensityReuse reuse)
{
    calc.sync_coordinate_frames_from_standard();
    reset_sao_state(calc);

    const std::string gbs_path = calc._basis._basis_path + "/" + calc._basis._basis_name;
    auto basis = HartreeFock::BasisFunctions::read_gbs_basis(gbs_path, calc._molecule, calc._basis._basis);
    if (!basis)
        return std::unexpected("basis rebuild failed: " + basis.error());
    calc._shells = std::move(*basis);

    // A fresh SCF state; `previous` keeps the last one only long enough to
    // decide whether its density carries over. The SCF mode and cycle limit
    // were resolved once by Calculator::initialize() and do not change here.
    HartreeFock::DataSCF previous(calc._scf._scf != HartreeFock::SCFType::RHF);
    previous.initialize(calc.working_nbasis());
    previous.provenance = calc.density_provenance();
    std::swap(previous, calc._info._scf);
    calc._info._is_converged = false;
    // Post-HF reuses _eri whenever it is non-empty; a tensor of the last geometry must not survive.
    calc._eri.clear();
    // Nothing published at the last geometry may be read at this one (stage 3).
    calc._results = {};

    if (auto nuclear_repulsion = calc.recompute_nuclear_repulsion(); !nuclear_repulsion)
        return std::unexpected(nuclear_repulsion.error());

    auto shell_pairs = rebuild_basis_dependent_state(calc);
    if (!shell_pairs)
        return std::unexpected("working-state rebuild failed: " + shell_pairs.error());

    HartreeFock::DataSCF &current = calc._info._scf;
    const auto n = static_cast<Eigen::Index>(calc.working_nbasis());
    const auto square = [n](const Eigen::MatrixXd &m)
    { return m.rows() == n && m.cols() == n; };
    const bool reused = reuse == DensityReuse::IfCompatible &&
                        previous.provenance == current.provenance &&
                        square(previous.alpha.density) &&
                        (!current.is_uhf || square(previous.beta.density));
    if (reused)
    {
        current.alpha.density = std::move(previous.alpha.density);
        if (current.is_uhf)
            current.beta.density = std::move(previous.beta.density);
    }
    else if (reuse == DensityReuse::IfCompatible)
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning, "Geometry Move :",
            "previous density not carried over: built for another basis, charge, "
            "multiplicity or reference; starting from the default guess");
    return GeometryMove{std::move(*shell_pairs), reused};
}
