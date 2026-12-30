#include "hf_report.h"

#include <cmath>
#include <format>
#include <iomanip>
#include <sstream>
#include <string>

#include "integrals/multipole.h"
#include "io/logging.h"
#include "lookup/elements.h"
#include "populations/population.h"

void HartreeFock::Driver::log_input_options(const HartreeFock::Calculator &calculator)
{
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Calculation Type :", map_enum(calculator._calculation));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Theory :", map_enum(calculator._scf._scf));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Basis :", calculator._basis._basis_name);
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Charge :", calculator._molecule.charge);
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Multiplicity :", calculator._molecule.multiplicity);
    if (calculator._solvation._model != HartreeFock::SolvationModel::None)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info,
            "Solvation :",
            std::format(
                "PCM (epsilon = {:.4f}, points/atom = {})",
                calculator._solvation._dielectric,
                calculator._solvation._surface_points_per_atom));
    }
    HartreeFock::Logger::blank();

    if (calculator._molecule.has_electric_field())
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Electric Field :",
                                     std::format("({:.6f}, {:.6f}, {:.6f}) a.u., input frame, origin (0, 0, 0)",
                                                 calculator._molecule._electric_field[0],
                                                 calculator._molecule._electric_field[1],
                                                 calculator._molecule._electric_field[2]));
}

void HartreeFock::Driver::log_coordinates(const HartreeFock::Calculator &calculator)
{
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Input Coordinates :", "");

    // get input coordinates
    for (std::size_t index = 0; index < calculator._molecule.natoms; ++index)
    {
        std::string cstr;
        std::ostringstream astream;
        astream << std::setw(5) << std::right << calculator._molecule.atomic_numbers[index];
        cstr += astream.str();

        for (std::size_t cindex = 0; cindex < 3; ++cindex)
        {
            std::ostringstream oss;
            oss << std::setw(10) << std::setprecision(3) << std::fixed << calculator._molecule.coordinates(index, cindex);
            cstr += oss.str();
        }
        // Mark ghost atoms (BSSE counterpoise): basis-only centers, no nuclear charge.
        if (index < calculator._molecule.is_ghost.size() && calculator._molecule.is_ghost[index])
            cstr += "   (ghost)";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "", cstr);
    }

    // get reoriented coordinates
    if (calculator._molecule._symmetry && calculator._output._print_geometry)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Standard Coordinates :", "");
        for (std::size_t index = 0; index < calculator._molecule.natoms; ++index)
        {
            std::string cstr;
            std::ostringstream astream;
            astream << std::setw(5) << std::right << calculator._molecule.atomic_numbers[index];
            cstr += astream.str();

            for (std::size_t cindex = 0; cindex < 3; ++cindex)
            {
                std::ostringstream oss;
                oss << std::setw(10) << std::setprecision(3) << std::fixed << calculator._molecule.standard(index, cindex);
                cstr += oss.str();
            }
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "", cstr);
        }
    }
    HartreeFock::Logger::blank();
}

void HartreeFock::Driver::log_stability_report(const HartreeFock::SCF::StabilityReport &report)
{
    HartreeFock::Logger::blank();
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Stability :",
                                 "Wavefunction stability analysis:");
    for (const auto &ch : report.channels)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Info, "Stability :",
            std::format("  {:<48s}  λ_min = {:+.6e}  [{}]",
                        ch.label, ch.lowest_eigenvalue,
                        ch.is_unstable ? "UNSTABLE" : "stable"));
    }
}

void HartreeFock::Driver::log_mo_table(const HartreeFock::Calculator &calculator)
{
    const bool have_symm = !calculator._info._scf.alpha.mo_symmetry.empty();
    int n_elec = calculator._molecule.total_nuclear_charge() - calculator._molecule.charge;

    if (calculator._scf._scf == HartreeFock::SCFType::RHF)
    {
        HartreeFock::Logger::mo_header(have_symm);
        HartreeFock::Logger::mo_energies(
            calculator._info._scf.alpha.mo_energies,
            static_cast<std::size_t>(n_elec),
            calculator._info._scf.alpha.mo_symmetry);
        HartreeFock::Logger::blank();
    }
    else if (calculator._scf._scf == HartreeFock::SCFType::ROHF)
    {
        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        const std::size_t n_alpha = static_cast<std::size_t>((n_elec + n_unpaired) / 2);

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "ROHF MOs :", "");
        HartreeFock::Logger::mo_header(have_symm);
        HartreeFock::Logger::mo_energies_uhf(
            calculator._info._scf.alpha.mo_energies, n_alpha,
            calculator._info._scf.alpha.mo_symmetry);
        HartreeFock::Logger::blank();
    }
    else
    {
        const int n_unpaired = static_cast<int>(calculator._molecule.multiplicity) - 1;
        const std::size_t n_alpha = static_cast<std::size_t>((n_elec + n_unpaired) / 2);
        const std::size_t n_beta = static_cast<std::size_t>((n_elec - n_unpaired) / 2);

        const bool have_symm_b = !calculator._info._scf.beta.mo_symmetry.empty();

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Alpha MOs :", "");
        HartreeFock::Logger::mo_header(have_symm);
        HartreeFock::Logger::mo_energies_uhf(
            calculator._info._scf.alpha.mo_energies, n_alpha,
            calculator._info._scf.alpha.mo_symmetry);
        HartreeFock::Logger::blank();

        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Beta MOs :", "");
        HartreeFock::Logger::mo_header(have_symm_b);
        HartreeFock::Logger::mo_energies_uhf(
            calculator._info._scf.beta.mo_energies, n_beta,
            calculator._info._scf.beta.mo_symmetry);
        HartreeFock::Logger::blank();
    }
}

void HartreeFock::Driver::log_population_report(HartreeFock::Calculator &calculator)
{
    const bool wants_population =
        calculator._output._print_populations ||
        calculator._output._verbosity == HartreeFock::Verbosity::Verbose ||
        calculator._output._verbosity == HartreeFock::Verbosity::Debug;
    if (!wants_population)
        return;

    auto print_population_table = [](const std::string &title,
                                     const HartreeFock::SCF::PopulationAnalysis &analysis)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, title + " :", "");
        const int line_width = analysis.has_spin_population ? 94 : 78;
        std::cout << std::string(line_width, '-') << "\n"
                  << std::setw(6) << std::right << "Atom"
                  << std::setw(8) << std::right << "Elem"
                  << std::setw(8) << std::right << "Z"
                  << std::setw(20) << std::right << "Population"
                  << std::setw(20) << std::right << "Charge";
        if (analysis.has_spin_population)
            std::cout << std::setw(16) << std::right << "Spin";
        std::cout << "\n"
                  << std::string(line_width, '-') << "\n";

        for (const auto &atom : analysis.atoms)
        {
            const auto element = element_from_z(static_cast<std::uint64_t>(atom.atomic_number));
            const std::string symbol = element ? std::string(element->symbol) : "?";
            std::cout << std::setw(6) << std::right << (atom.atom_index + 1)
                      << std::setw(8) << std::right << symbol
                      << std::setw(8) << std::right << atom.atomic_number
                      << std::setw(20) << std::right << std::fixed << std::setprecision(8) << atom.electron_population
                      << std::setw(20) << std::right << std::fixed << std::setprecision(8) << atom.net_charge;
            if (analysis.has_spin_population)
                std::cout << std::setw(16) << std::right << std::fixed << std::setprecision(8) << atom.spin_population;
            std::cout << "\n";
        }

        std::cout << std::string(line_width, '-') << "\n"
                  << std::setw(22) << std::left << "  Total"
                  << std::setw(20) << std::right << std::fixed << std::setprecision(8) << analysis.total_electrons
                  << std::setw(20) << std::right << std::fixed << std::setprecision(8) << analysis.total_charge;
        if (analysis.has_spin_population)
            std::cout << std::setw(16) << std::right << std::fixed << std::setprecision(8) << analysis.total_spin_population;
        std::cout << "\n"
                  << std::string(line_width, '-') << "\n";
        HartreeFock::Logger::blank();
    };

    auto print_mayer_bond_orders = [](const HartreeFock::Calculator &calculator,
                                      const HartreeFock::SCF::MayerBondOrderAnalysis &analysis)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Mayer Bond Orders :", "");
        constexpr int line_width = 54;
        std::cout << std::string(line_width, '-') << "\n"
                  << std::setw(8) << std::right << "Atom A"
                  << std::setw(8) << std::right << "Atom B"
                  << std::setw(10) << std::right << "Elem A"
                  << std::setw(10) << std::right << "Elem B"
                  << std::setw(18) << std::right << "Bond Order"
                  << "\n"
                  << std::string(line_width, '-') << "\n";

        for (std::size_t a = 0; a < calculator._molecule.natoms; ++a)
        {
            for (std::size_t b = a + 1; b < calculator._molecule.natoms; ++b)
            {
                const auto elem_a = element_from_z(static_cast<std::uint64_t>(
                    calculator._molecule.atomic_numbers(static_cast<Eigen::Index>(a))));
                const auto elem_b = element_from_z(static_cast<std::uint64_t>(
                    calculator._molecule.atomic_numbers(static_cast<Eigen::Index>(b))));
                const std::string sym_a = elem_a ? std::string(elem_a->symbol) : "?";
                const std::string sym_b = elem_b ? std::string(elem_b->symbol) : "?";

                std::cout << std::setw(8) << std::right << (a + 1)
                          << std::setw(8) << std::right << (b + 1)
                          << std::setw(10) << std::right << sym_a
                          << std::setw(10) << std::right << sym_b
                          << std::setw(18) << std::right << std::fixed << std::setprecision(8)
                          << analysis.bond_orders(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b))
                          << "\n";
            }
        }

        std::cout << std::string(line_width, '-') << "\n";
        HartreeFock::Logger::blank();
    };

    const bool has_spin_channels =
        calculator._scf._scf != HartreeFock::SCFType::RHF &&
        calculator._info._scf.beta.density.rows() == calculator._info._scf.alpha.density.rows();

    Eigen::MatrixXd total_density = calculator._info._scf.alpha.density;
    Eigen::MatrixXd spin_density;
    const Eigen::MatrixXd *spin_density_ptr = nullptr;
    const Eigen::MatrixXd *alpha_density_ptr = nullptr;
    const Eigen::MatrixXd *beta_density_ptr = nullptr;
    if (has_spin_channels)
    {
        total_density += calculator._info._scf.beta.density;
        spin_density = calculator._info._scf.alpha.density - calculator._info._scf.beta.density;
        spin_density_ptr = &spin_density;
        alpha_density_ptr = &calculator._info._scf.alpha.density;
        beta_density_ptr = &calculator._info._scf.beta.density;
    }

    auto mulliken = HartreeFock::SCF::mulliken_population_analysis(
        calculator._molecule,
        calculator._shells,
        calculator._overlap,
        total_density,
        spin_density_ptr);
    if (!mulliken)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning,
            "Population Analysis :",
            "Unavailable: " + mulliken.error());
        HartreeFock::Logger::blank();
        return;
    }
    print_population_table("Mulliken Population Analysis", *mulliken);
    calculator._results.mulliken_charges.resize(static_cast<Eigen::Index>(mulliken->atoms.size()));
    for (std::size_t i = 0; i < mulliken->atoms.size(); ++i)
        calculator._results.mulliken_charges(static_cast<Eigen::Index>(i)) = mulliken->atoms[i].net_charge;

    auto lowdin = HartreeFock::SCF::lowdin_population_analysis(
        calculator._molecule,
        calculator._shells,
        calculator._overlap,
        total_density,
        spin_density_ptr);
    if (!lowdin)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning,
            "Löwdin Population Analysis :",
            "Unavailable: " + lowdin.error());
        HartreeFock::Logger::blank();
    }
    else
    {
        print_population_table("Löwdin Population Analysis", *lowdin);
        calculator._results.lowdin_charges.resize(static_cast<Eigen::Index>(lowdin->atoms.size()));
        for (std::size_t i = 0; i < lowdin->atoms.size(); ++i)
            calculator._results.lowdin_charges(static_cast<Eigen::Index>(i)) = lowdin->atoms[i].net_charge;
    }

    auto mayer = HartreeFock::SCF::mayer_bond_order_analysis(
        calculator._molecule,
        calculator._shells,
        calculator._overlap,
        total_density,
        alpha_density_ptr,
        beta_density_ptr);
    if (!mayer)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning,
            "Mayer Bond Orders :",
            "Unavailable: " + mayer.error());
        HartreeFock::Logger::blank();
    }
    else
    {
        print_mayer_bond_orders(calculator, *mayer);
        calculator._results.mayer_bond_orders = mayer->bond_orders;
    }
}

void HartreeFock::Driver::log_multipole_report(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shell_pairs)
{
    auto moments = HartreeFock::ObaraSaika::_compute_multipole_moments(
        calculator,
        shell_pairs,
        Eigen::Vector3d::Zero());

    if (!moments)
    {
        HartreeFock::Logger::logging(
            HartreeFock::LogLevel::Warning,
            "Multipole Moments :",
            "Unavailable: " + moments.error());
        HartreeFock::Logger::blank();
        return;
    }

    calculator._results.multipole = *moments;   // cache for the JSON results dump
    calculator._results.have_multipole = true;
    HartreeFock::Logger::multipole_moments(*moments);
    HartreeFock::Logger::blank();
}

void HartreeFock::Driver::log_gradient_report(const Eigen::MatrixXd &grad)
{
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Nuclear Gradient (Ha/Bohr) :", "");
    const std::size_t natoms_g = static_cast<std::size_t>(grad.rows());
    for (std::size_t a = 0; a < natoms_g; ++a)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                     std::format("  Atom {:3d}: {:14.8f}  {:14.8f}  {:14.8f}",
                                                 static_cast<int>(a + 1),
                                                 grad(a, 0), grad(a, 1), grad(a, 2)));
    }
    const double gmax = grad.cwiseAbs().maxCoeff();
    const double grms = std::sqrt(grad.squaredNorm() / static_cast<double>(natoms_g * 3));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient max|g| :",
                                 std::format("{:.6e} Ha/Bohr", gmax));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Gradient rms|g| :",
                                 std::format("{:.6e} Ha/Bohr", grms));
    HartreeFock::Logger::blank();
}

void HartreeFock::Driver::log_geometry_optimization_report(
    const HartreeFock::Calculator &calculator,
    const HartreeFock::Opt::GeomOptResult &opt_result)
{
    HartreeFock::Logger::blank();
    if (opt_result.converged)
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Geometry Optimization :",
                                     std::format("Converged in {} steps", opt_result.iterations));
    else
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Geometry Optimization :",
                                     std::format("Did NOT converge after {} steps", opt_result.iterations));

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Final Energy :",
                                 std::format("{:.10f} Eh", opt_result.energy));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Final max|g| :",
                                 std::format("{:.6e} Ha/Bohr", opt_result.grad_max));
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Optimized Geometry (Angstrom) :", "");
    for (std::size_t a = 0; a < calculator._molecule.natoms; ++a)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                     std::format("  Atom {:3d}:  {:14d}  {:14.8f}  {:14.8f}  {:14.8f}",
                                                 static_cast<int>(a + 1),
                                                 static_cast<int>(calculator._molecule.atomic_numbers[a]),
                                                 opt_result.final_coords(a, 0) * BOHR_TO_ANGSTROM,
                                                 opt_result.final_coords(a, 1) * BOHR_TO_ANGSTROM,
                                                 opt_result.final_coords(a, 2) * BOHR_TO_ANGSTROM));
    }
    HartreeFock::Logger::blank();
}

void HartreeFock::Driver::log_frequency_report(
    const HartreeFock::Calculator &calculator,
    const HartreeFock::Freq::HessianResult &freq_result)
{
    // ── Print frequency table ─────────────────────────────────────────
    HartreeFock::Logger::blank();
    const int n_vib = freq_result.n_vib;
    const int n_tr = static_cast<int>(calculator._molecule.natoms * 3) - n_vib;
    const std::string geo_label = freq_result.is_linear ? "linear" : "non-linear";

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                 "Vibrational Frequencies :", "");
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 std::format("  Molecule: {} ({} T+R modes removed, {} vibrational modes)",
                                             geo_label, n_tr, n_vib));
    const bool have_mode_symmetry =
        freq_result.mode_symmetry.size() == static_cast<std::size_t>(n_vib) &&
        !freq_result.mode_symmetry.empty();
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 have_mode_symmetry
                                     ? "  ─────────────────────────────────────────────────────"
                                     : "  ──────────────────────────────────────────");
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 have_mode_symmetry
                                     ? "    Mode    Symmetry    Frequency (cm⁻¹)"
                                     : "    Mode    Frequency (cm⁻¹)");
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 have_mode_symmetry
                                     ? "  ─────────────────────────────────────────────────────"
                                     : "  ────────────────────────────────────────────");

    for (int i = 0; i < n_vib; ++i)
    {
        const double freq = freq_result.frequencies[i];
        if (freq < 0.0)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                         have_mode_symmetry
                                             ? std::format("  {:6d}  {:10s}  {:14.2f}i  (imaginary)",
                                                           i + 1,
                                                           freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                                                           -freq)
                                             : std::format("  {:6d}  {:14.2f}i  (imaginary)", i + 1, -freq));
        else
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                         have_mode_symmetry
                                             ? std::format("  {:6d}  {:10s}  {:14.2f}",
                                                           i + 1,
                                                           freq_result.mode_symmetry[static_cast<std::size_t>(i)],
                                                           freq)
                                             : std::format("  {:6d}  {:14.2f}", i + 1, freq));
    }

    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                 have_mode_symmetry
                                     ? "  ─────────────────────────────────────────────────────"
                                     : "  ────────────────────────────────────────────");

    if (freq_result.n_imaginary > 0)
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                     "Frequency :",
                                     std::format("{} imaginary frequency(ies) — structure may be a saddle point",
                                                 freq_result.n_imaginary));

    const double zpe_kcal = freq_result.zpe * 627.509474;
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                 "Zero-point energy :",
                                 std::format("{:.6f} Eh  ({:.2f} kcal/mol)",
                                             freq_result.zpe, zpe_kcal));
    HartreeFock::Freq::log_vibrational_spectrum(freq_result);
    if (freq_result.ir_intensities.size() == 0)
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Vibrational Spectrum :",
                                     "IR intensities need the correlated relaxed dipole; not computed for this method.");

    // ── Normal mode displacements (mass-unweighted, Cartesian-normalised) ──
    HartreeFock::Logger::blank();
    HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                 "Normal Mode Displacements :", "");
    for (int i = 0; i < n_vib; ++i)
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info,
                                     std::format("Normal Mode {:4d} :", i + 1),
                                     have_mode_symmetry
                                         ? freq_result.mode_symmetry[static_cast<std::size_t>(i)]
                                         : std::string{});
        for (std::size_t a = 0; a < calculator._molecule.natoms; ++a)
        {
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "",
                                         std::format("  {:4d}   {:12.8f}   {:12.8f}   {:12.8f}",
                                                     static_cast<int>(a + 1),
                                                     freq_result.normal_modes(static_cast<int>(a) * 3 + 0, i),
                                                     freq_result.normal_modes(static_cast<int>(a) * 3 + 1, i),
                                                     freq_result.normal_modes(static_cast<int>(a) * 3 + 2, i)));
        }
    }
    HartreeFock::Logger::blank();
}
