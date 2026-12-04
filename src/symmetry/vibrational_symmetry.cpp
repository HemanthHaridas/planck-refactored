#include "vibrational_symmetry.h"

#include <cmath>
#include <expected>
#include <limits>
#include <numbers>

#include "io/logging.h"
#include "wrapper.h"

namespace
{
    // Rebuild the same real 3×3 Cartesian operator matrix libmsym encodes for each
    // symmetry operation. Vibrational labeling works directly on 3N Cartesian normal
    // modes, so unlike the AO/MO paths there is no basis-function transform here —
    // we only need the nuclear-coordinate representation.
    static Eigen::Matrix3d sop_to_matrix(const msym_symmetry_operation_t &sop)
    {
        using M3d = Eigen::Matrix3d;
        using V3d = Eigen::Vector3d;

        switch (static_cast<int>(sop.type))
        {
        case 0:
            return M3d::Identity();
        case 4:
            return -M3d::Identity();
        case 3:
        {
            V3d n(sop.v[0], sop.v[1], sop.v[2]);
            n.normalize();
            return M3d::Identity() - 2.0 * n * n.transpose();
        }
        case 1:
        {
            V3d v(sop.v[0], sop.v[1], sop.v[2]);
            v.normalize();
            const double angle = 2.0 * std::numbers::pi * sop.power / sop.order;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            M3d K;
            K << 0, -v.z(), v.y(),
                v.z(), 0, -v.x(),
                -v.y(), v.x(), 0;
            return c * M3d::Identity() + (1.0 - c) * v * v.transpose() + s * K;
        }
        case 2:
        {
            V3d v(sop.v[0], sop.v[1], sop.v[2]);
            v.normalize();
            const double angle = 2.0 * std::numbers::pi * sop.power / sop.order;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            M3d K;
            K << 0, -v.z(), v.y(),
                v.z(), 0, -v.x(),
                -v.y(), v.x(), 0;
            const M3d Cn = c * M3d::Identity() + (1.0 - c) * v * v.transpose() + s * K;
            const M3d sigma_h = M3d::Identity() - 2.0 * v * v.transpose();
            return sigma_h * Cn;
        }
        default:
            return M3d::Identity();
        }
    }

    static bool is_all_1d_irreps(msym_point_group_type_t t, int n)
    {
        switch (static_cast<int>(t))
        {
        case 2:
        case 3:
            return true;
        case 4:
        case 5:
        case 6:
        case 7:
        case 8:
            return n <= 2;
        case 9:
            return n <= 1;
        case 10:
            return false;
        default:
            return false;
        }
    }

    static void normalize_e_labels(const msym_character_table_t *ct,
                                   std::vector<std::string> &labels)
    {
        const int nc = ct->d;
        for (int g = 0; g < nc; ++g)
        {
            const std::string name = ct->s[g].name;
            if (name.size() >= 2 && name[0] == 'E' && name[1] >= '2' && name[1] <= '9')
                return;
        }
        for (auto &lbl : labels)
            if (lbl.size() >= 2 && lbl[0] == 'E' && lbl[1] == '1')
                lbl = "E" + lbl.substr(2);
    }

    static void fix_b1b2_convention(const msym_character_table_t *ct,
                                    std::vector<std::string> &labels)
    {
        const int nc = ct->d;
        const double *table = static_cast<const double *>(ct->table);

        int b1_idx = -1;
        int b2_idx = -1;
        for (int g = 0; g < nc; ++g)
        {
            const std::string name = ct->s[g].name;
            if (name == "B1")
                b1_idx = g;
            if (name == "B2")
                b2_idx = g;
        }
        if (b1_idx < 0 || b2_idx < 0)
            return;

        for (int c = 0; c < nc; ++c)
        {
            const msym_symmetry_operation_t *sop = ct->sops[c];
            if (static_cast<int>(sop->type) != 3)
                continue;

            Eigen::Vector3d n(sop->v[0], sop->v[1], sop->v[2]);
            n.normalize();
            if (std::abs(std::abs(n[1]) - 1.0) > 0.1)
                continue;

            if (table[b2_idx * nc + c] > 0.5)
            {
                for (auto &lbl : labels)
                {
                    if (lbl == "B1")
                        lbl = "B2";
                    else if (lbl == "B2")
                        lbl = "B1";
                }
            }
            break;
        }
    }

    static int find_mapped_atom(const HartreeFock::Molecule &mol,
                                const Eigen::Vector3d &transformed,
                                int atomic_number,
                                std::vector<bool> &used)
    {
        int best = -1;
        double best_dist2 = std::numeric_limits<double>::max();
        for (std::size_t b = 0; b < mol.natoms; ++b)
        {
            if (used[b])
                continue;
            if (static_cast<int>(mol.atomic_numbers[b]) != atomic_number)
                continue;

            const Eigen::Vector3d rb = mol.standard.row(static_cast<int>(b)).transpose();
            const double dist2 = (rb - transformed).squaredNorm();
            if (dist2 < best_dist2)
            {
                best_dist2 = dist2;
                best = static_cast<int>(b);
            }
        }

        if (best >= 0 && best_dist2 < 1.0e-8)
        {
            used[static_cast<std::size_t>(best)] = true;
            return best;
        }
        return -1;
    }

    static std::expected<Eigen::MatrixXd, std::string> build_cartesian_representation(
        const HartreeFock::Molecule &mol,
        const msym_symmetry_operation_t &sop)
    {
        // Build the 3N×3N representation D_R acting on stacked Cartesian
        // displacements (x1,y1,z1,x2,...). Each atom block is permuted to its image
        // atom and rotated by the 3×3 operation matrix itself.
        const int n3 = static_cast<int>(3 * mol.natoms);
        Eigen::MatrixXd rep = Eigen::MatrixXd::Zero(n3, n3);
        const Eigen::Matrix3d M = sop_to_matrix(sop);
        std::vector<bool> used(mol.natoms, false);

        for (std::size_t a = 0; a < mol.natoms; ++a)
        {
            const Eigen::Vector3d ra = mol.standard.row(static_cast<int>(a)).transpose();
            const Eigen::Vector3d transformed = M * ra;
            const int b = find_mapped_atom(
                mol,
                transformed,
                static_cast<int>(mol.atomic_numbers[a]),
                used);
            if (b < 0)
                return std::unexpected("vibrational symmetry: failed to map transformed atom");

            rep.block<3, 3>(3 * b, 3 * static_cast<int>(a)) = M;
        }

        return rep;
    }
} // namespace

std::vector<Eigen::MatrixXd> HartreeFock::Symmetry::cartesian_symmetry_operations(
    const HartreeFock::Calculator &calc)
{
    if (!calc._molecule._symmetry || calc._molecule._point_group.find("inf") != std::string::npos)
        return {};

    auto ctx_result = HartreeFock::Symmetry::SymmetryContext::create();
    if (!ctx_result)
        return {};
    HartreeFock::Symmetry::SymmetryContext ctx = std::move(*ctx_result);
    // The Hessian displaces _standard (Bohr); build the operations on that frame.
    HartreeFock::Molecule mol = calc._molecule;
    mol.set_standard_from_bohr(calc._molecule._standard);
    HartreeFock::Symmetry::SymmetryElements atoms(mol.natoms);
    for (std::size_t i = 0; i < mol.natoms; ++i)
    {
        atoms.data()[i].m = mol.atomic_masses[i];
        atoms.data()[i].n = mol.atomic_numbers[i];
        for (int k = 0; k < 3; ++k)
            atoms.data()[i].v[k] = mol.standard(i, k);
    }
    if (MSYM_SUCCESS != msymSetElements(ctx.get(), atoms.size(), atoms.data()) ||
        MSYM_SUCCESS != msymFindSymmetry(ctx.get()))
        return {};

    int nsops = 0;
    const msym_symmetry_operation_t *sops = nullptr;
    if (MSYM_SUCCESS != msymGetSymmetryOperations(ctx.get(), &nsops, &sops) || sops == nullptr)
        return {};

    std::vector<Eigen::MatrixXd> reps;
    reps.reserve(static_cast<std::size_t>(nsops));
    for (int k = 0; k < nsops; ++k)
    {
        auto rep = build_cartesian_representation(mol, sops[k]);
        if (!rep)
            return {}; // an operation that does not map the geometry: use no symmetry
        reps.push_back(std::move(*rep));
    }
    return reps;
}

std::expected<std::vector<std::string>, std::string> HartreeFock::Symmetry::assign_vibrational_symmetry(
    const HartreeFock::Calculator &calc,
    const Eigen::MatrixXd &normal_modes)
{
    if (!calc._molecule._symmetry)
        return {};
    if (normal_modes.cols() == 0)
        return {};

    const std::string &pg = calc._molecule._point_group;
    // Linear groups would need the dedicated infinite-group machinery used by the
    // MO-label path; this helper only handles finite groups through libmsym.
    if (pg.find("inf") != std::string::npos)
        return {};

    // Rebuild libmsym on the symmetrized geometry, mirroring the MO-label path.
    // The returned character table and subgroup selection encode the labeling
    // convention; the mode vectors themselves are analyzed in plain Cartesian space.
    auto ctx_result = HartreeFock::Symmetry::SymmetryContext::create();
    if (!ctx_result)
        return std::unexpected(ctx_result.error());
    HartreeFock::Symmetry::SymmetryContext ctx = std::move(*ctx_result);
    HartreeFock::Symmetry::SymmetryElements atoms(calc._molecule.natoms);

    for (std::size_t i = 0; i < calc._molecule.natoms; ++i)
    {
        atoms.data()[i].m = calc._molecule.atomic_masses[i];
        atoms.data()[i].n = calc._molecule.atomic_numbers[i];
        atoms.data()[i].v[0] = calc._molecule.standard(i, 0);
        atoms.data()[i].v[1] = calc._molecule.standard(i, 1);
        atoms.data()[i].v[2] = calc._molecule.standard(i, 2);
    }

    if (MSYM_SUCCESS != msymSetElements(ctx.get(), atoms.size(), atoms.data()))
        return {};
    if (MSYM_SUCCESS != msymFindSymmetry(ctx.get()))
        return {};

    msym_point_group_type_t pg_type;
    int pg_n = 0;
    if (MSYM_SUCCESS != msymGetPointGroupType(ctx.get(), &pg_type, &pg_n))
        return {};

    // Just like MO labeling, we deliberately fall back to the largest Abelian
    // all-1D subgroup for non-Abelian groups. This gives every mode a unique scalar
    // Mulliken label at the cost of reporting subgroup labels rather than full-group
    // labels such as T2/Eg/T1u.
    if (!is_all_1d_irreps(pg_type, pg_n))
    {
        int nsg = 0;
        const msym_subgroup_t *sgs = nullptr;
        if (MSYM_SUCCESS != msymGetSubgroups(ctx.get(), &nsg, &sgs))
            return {};

        const msym_subgroup_t *best = nullptr;
        int best_order = 0;
        for (int k = 0; k < nsg; ++k)
        {
            if (is_all_1d_irreps(sgs[k].type, sgs[k].n) && sgs[k].order > best_order)
            {
                best_order = sgs[k].order;
                best = &sgs[k];
            }
        }

        if (best == nullptr)
            return {};
        const std::string subgroup_name = best->name;
        if (MSYM_SUCCESS != msymSelectSubgroup(ctx.get(), best))
            return {};

        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Vibrational Symmetry :",
            "Using Abelian subgroup " + subgroup_name +
                " of " + calc._molecule._point_group + " for mode labels");
    }

    const msym_character_table_t *ct = nullptr;
    if (MSYM_SUCCESS != msymGetCharacterTable(ctx.get(), &ct))
        return {};

    const int nc = ct->d;
    if (nc <= 0)
        return {};

    // Build D_R for every operation in the active (possibly subgroup-reduced)
    // character table. The mode classifier compares the observed action of each D_R
    // on a normal mode against the expected character of each irrep.
    std::vector<Eigen::MatrixXd> reps;
    reps.reserve(static_cast<std::size_t>(nc));
    for (int c = 0; c < nc; ++c)
    {
        auto rep = build_cartesian_representation(calc._molecule, *ct->sops[c]);
        if (!rep)
            return std::unexpected(rep.error());
        reps.push_back(std::move(*rep));
    }

    std::vector<std::string> labels(static_cast<std::size_t>(normal_modes.cols()));
    std::vector<std::string> irrep_names(static_cast<std::size_t>(nc));
    for (int g = 0; g < nc; ++g)
        irrep_names[static_cast<std::size_t>(g)] = ct->s[g].name;
    normalize_e_labels(ct, irrep_names);
    fix_b1b2_convention(ct, irrep_names);

    const double *table = static_cast<const double *>(ct->table);
    for (int mode = 0; mode < normal_modes.cols(); ++mode)
    {
        // Reduce each mode to a 1D character signature by taking the expectation
        // value <v|D_R|v> over every group operation. For a pure 1D irrep this
        // reproduces the character row exactly; for mixed/degenerate cases we choose
        // the closest row and fall back to "?" if the fit is too poor.
        const Eigen::VectorXd v = normal_modes.col(mode).normalized();
        int best_irrep = -1;
        double best_err = std::numeric_limits<double>::max();

        for (int g = 0; g < nc; ++g)
        {
            double err = 0.0;
            for (int c = 0; c < nc; ++c)
            {
                const double observed = v.dot(reps[static_cast<std::size_t>(c)] * v);
                const double expected = table[g * nc + c];
                const double diff = observed - expected;
                err += diff * diff;
            }
            if (err < best_err)
            {
                best_err = err;
                best_irrep = g;
            }
        }

        labels[static_cast<std::size_t>(mode)] =
            (best_irrep >= 0 && best_err < 0.25 * nc)
                ? irrep_names[static_cast<std::size_t>(best_irrep)]
                : "?";
    }

    return labels;
}
