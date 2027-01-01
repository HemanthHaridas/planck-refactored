#include <format>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "io/results_json.h"
#include "bsse/counterpoise.h"

#include "base/tables.h"
#include "io/logging.h"

namespace HartreeFock
{
    namespace BSSE
    {
        namespace
        {
            // Specification of one SCF sub-calculation: which parent atoms are
            // kept as real atoms, which are kept as ghosts (basis only), and the
            // charge / multiplicity of the resulting (sub)system. Atoms not listed
            // in either set are dropped from the sub-calculation entirely.
            struct SubCalcSpec
            {
                std::string label;
                std::vector<int> real_atoms;  // parent indices kept as real atoms
                std::vector<int> ghost_atoms; // parent indices kept as ghosts
                int charge = 0;
                unsigned int multiplicity = 1;
                int frozen = 0; // frozen-core orbitals, when %begin_bsse gives `frozen a b`
            };

            // Build a fresh Calculator for one sub-calculation by copying the
            // parent's options and selecting / ghosting the requested atoms.
            // Symmetry and checkpointing are disabled; the geometry frame is taken
            // directly from the parent (already in Bohr) so no re-detection runs.
            HartreeFock::Calculator build_subcalculator(
                const HartreeFock::Calculator &parent, const SubCalcSpec &spec)
            {
                HartreeFock::Calculator sub;

                // Copy the option blocks that drive an energy. Deliberately do
                // NOT copy _bsse (avoid recursion), checkpoint path, or cached
                // matrices — the sub-calc rebuilds everything from scratch.
                sub._scf = parent._scf;
                sub._dft = parent._dft; // functional, grid, dispersion (planck-dft)
                sub._correlation = parent._correlation;
                sub._mp2 = parent._mp2;
                // The dimer's mp2_frozen counts both fragments' cores; each
                // fragment freezes only its own (docs/HF_COUNTERPOISE_SCOPE.md step 2).
                if (!parent._bsse._frozen.empty())
                    sub._mp2.frozen = {spec.frozen};
                sub._basis = parent._basis;
                sub._geometry = parent._geometry;
                sub._integral = parent._integral;
                sub._output = parent._output;
                sub._calculation = HartreeFock::CalculationType::SinglePoint;

                // Symmetry off, and a core-Hamiltonian guess for every sub-calc.
                // HCore is used (rather than carrying the parent's guess) for two
                // reasons: (1) counterpoise sub-calcs must never read a checkpoint,
                // which would collide across the five runs; (2) the SAD guess
                // false-converges to a wrong SCF minimum for small closed-shell
                // systems such as an isolated He atom (see docs/GHOST_ATOMS.md "SAD
                // caveat"), which would corrupt the monomer reference energies.
                // HCore reproduces the PySCF reference to 1e-10 for these small
                // fragments, and the CP sub-systems are small enough that the extra
                // SCF iterations are negligible.
                sub._geometry._use_symm = false;
                sub._scf._guess = HartreeFock::SCFGuess::HCore;
                sub._scf._save_checkpoint = false;

                // Spin treatment: a fragment with unpaired electrons (mult > 1)
                // forces UHF; a closed-shell fragment keeps the parent's RHF/UHF
                // type. ROHF requests are honored as-is.
                sub._scf._scf = parent._scf._scf;
                if (spec.multiplicity > 1 && sub._scf._scf == HartreeFock::SCFType::RHF)
                    sub._scf._scf = HartreeFock::SCFType::UHF;

                // ── Assemble the sub-molecule ────────────────────────────────────
                const std::size_t n_real = spec.real_atoms.size();
                const std::size_t n_ghost = spec.ghost_atoms.size();
                const std::size_t n = n_real + n_ghost;

                HartreeFock::Molecule &m = sub._molecule;
                m.natoms = n;
                m.charge = spec.charge;
                m.multiplicity = spec.multiplicity;
                m.atomic_numbers.resize(static_cast<Eigen::Index>(n));
                m.atomic_masses.resize(static_cast<Eigen::Index>(n));
                m.is_ghost.assign(n, false);
                m.coordinates.resize(static_cast<Eigen::Index>(n), 3);
                m._coordinates.resize(static_cast<Eigen::Index>(n), 3);

                const HartreeFock::Molecule &pm = parent._molecule;
                auto place = [&](std::size_t dst, int src, bool ghost) {
                    m.atomic_numbers[static_cast<Eigen::Index>(dst)] =
                        pm.atomic_numbers[static_cast<Eigen::Index>(src)];
                    m.atomic_masses[static_cast<Eigen::Index>(dst)] =
                        pm.atomic_masses[static_cast<Eigen::Index>(src)];
                    m.is_ghost[dst] = ghost;
                    // Parent _coordinates are already in Bohr (prepare_coordinates
                    // ran before the CP driver). Copy them straight across.
                    m.coordinates.row(static_cast<Eigen::Index>(dst)) =
                        pm._coordinates.row(static_cast<Eigen::Index>(src));
                };

                std::size_t dst = 0;
                for (int src : spec.real_atoms)
                    place(dst++, src, false);
                for (int src : spec.ghost_atoms)
                    place(dst++, src, true);

                // The parent's _coordinates are in Bohr, so the sub-molecule's
                // coordinates are too: mark them and set the standard frame
                // directly (no symmetry detection, no Angstrom conversion).
                m._is_bohr = true;
                m._coordinates = m.coordinates;
                m.set_standard_from_bohr(m.coordinates);
                m._symmetry = false;
                m._point_group = "C1";

                return sub;
            }

            // Run one SubCalcSpec end to end with a progress line. Returns its
            // total energy and its reference (SCF or KS) energy.
            std::expected<std::pair<double, double>, std::string> run_spec(
                const HartreeFock::Calculator &parent, const SubCalcSpec &spec,
                const SubCalcRunner &run_sub)
            {
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :",
                                             std::format("Running sub-calculation: {}", spec.label));
                HartreeFock::Calculator sub = build_subcalculator(parent, spec);
                auto e = [&] {
                    HartreeFock::Logger::ScopedSilence silence; // only the energy and errors matter
                    return run_sub(sub);
                }();
                if (!e)
                    return std::unexpected(std::format("{} failed: {}", spec.label, e.error()));
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Counterpoise :",
                                             std::format("  {} : {:.10f} Eh", spec.label, *e));
                // The reference part exists only where a correlation energy was
                // added on top of the SCF/KS one (post-HF, a double hybrid).
                const auto &res = sub._results;
                return std::pair{*e, res.have_correlated_total_energy ? res.total_energy : *e};
            }

            void derive(CounterpoiseEnergies &e)
            {
                e.bsse = (e.mono_a_cp - e.mono_a) + (e.mono_b_cp - e.mono_b);
                e.interaction_raw = e.dimer - e.mono_a - e.mono_b;
                e.interaction_cp = e.dimer - e.mono_a_cp - e.mono_b_cp;
            }

            void log_report(const CounterpoiseResult &result)
            {
                using HartreeFock::Logger::logging;
                const double kcal = HARTREE_TO_KCALMOL;
                const CounterpoiseEnergies &r = result.total;
                const auto line = [&](const char *label, double e) {
                    logging(HartreeFock::LogLevel::Info, "",
                            std::format("{:<26}: {:18.10f} Eh = {:10.4f} kcal/mol", label, e, e * kcal));
                };

                HartreeFock::Logger::blank();
                logging(HartreeFock::LogLevel::Info, "Counterpoise / BSSE Report :", "");
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("E(AB)  dimer basis        : {:18.10f} Eh", r.dimer));
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("E(A)   monomer basis      : {:18.10f} Eh", r.mono_a));
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("E(B)   monomer basis      : {:18.10f} Eh", r.mono_b));
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("E(A)*  dimer basis (CP)   : {:18.10f} Eh", r.mono_a_cp));
                logging(HartreeFock::LogLevel::Info, "",
                        std::format("E(B)*  dimer basis (CP)   : {:18.10f} Eh", r.mono_b_cp));
                HartreeFock::Logger::blank();
                line("BSSE", r.bsse);
                line("Interaction (uncorrected)", r.interaction_raw);
                line("Interaction (CP-corrected)", r.interaction_cp);
                HartreeFock::Logger::blank();

                // The SCF and correlation parts converge differently with the
                // basis; an extrapolation needs them apart.
                if (!result.correlated)
                    return;
                const CounterpoiseEnergies &s = result.reference;
                logging(HartreeFock::LogLevel::Info, "Counterpoise Parts :", "reference (SCF/KS) and correlation");
                line("BSSE (SCF)", s.bsse);
                line("BSSE (correlation)", r.bsse - s.bsse);
                line("Interaction, raw (SCF)", s.interaction_raw);
                line("Interaction, raw (corr.)", r.interaction_raw - s.interaction_raw);
                line("Interaction, CP (SCF)", s.interaction_cp);
                line("Interaction, CP (corr.)", r.interaction_cp - s.interaction_cp);
                HartreeFock::Logger::blank();
            }
        } // namespace

        std::expected<CounterpoiseResult, std::string>
        run_counterpoise(const HartreeFock::Calculator &parent, const SubCalcRunner &run_sub)
        {
            const auto &bsse = parent._bsse;
            if (bsse._fragments.size() != 2)
                return std::unexpected("counterpoise: expected exactly two fragments");
            // Sub-calculations do not copy _solvation: a PCM request would be
            // silently dropped, and a cavity around ghost atoms is undefined.
            if (parent._solvation._model != HartreeFock::SolvationModel::None)
                return std::unexpected("counterpoise with PCM solvation is not supported");

            const std::vector<int> &A = bsse._fragments[0];
            const std::vector<int> &B = bsse._fragments[1];

            auto frag_charge = [&](std::size_t f) -> int {
                return bsse._charges.empty() ? 0 : bsse._charges[f];
            };
            auto frag_mult = [&](std::size_t f) -> unsigned int {
                return bsse._multiplicities.empty()
                           ? 1u
                           : static_cast<unsigned int>(bsse._multiplicities[f]);
            };

            // Dimer uses the parent's own charge / multiplicity.
            std::vector<int> all_atoms = A;
            all_atoms.insert(all_atoms.end(), B.begin(), B.end());

            // Each fragment freezes its own core; the dimer freezes both.
            const auto frag_frozen = [&](std::size_t f) { return bsse._frozen.empty() ? 0 : bsse._frozen[f]; };
            SubCalcSpec dimer{"E(AB) dimer", all_atoms, {}, parent._molecule.charge,
                              parent._molecule.multiplicity, frag_frozen(0) + frag_frozen(1)};
            SubCalcSpec mono_a{"E(A) monomer", A, {}, frag_charge(0), frag_mult(0), frag_frozen(0)};
            SubCalcSpec mono_b{"E(B) monomer", B, {}, frag_charge(1), frag_mult(1), frag_frozen(1)};
            SubCalcSpec mono_a_cp{"E(A)* CP", A, B, frag_charge(0), frag_mult(0), frag_frozen(0)};
            SubCalcSpec mono_b_cp{"E(B)* CP", B, A, frag_charge(1), frag_mult(1), frag_frozen(1)};

            CounterpoiseResult r;
            const std::pair<const SubCalcSpec *, double CounterpoiseEnergies::*> runs[] = {
                {&dimer, &CounterpoiseEnergies::dimer},
                {&mono_a, &CounterpoiseEnergies::mono_a},
                {&mono_b, &CounterpoiseEnergies::mono_b},
                {&mono_a_cp, &CounterpoiseEnergies::mono_a_cp},
                {&mono_b_cp, &CounterpoiseEnergies::mono_b_cp},
            };
            for (const auto &[spec, field] : runs)
            {
                auto e = run_spec(parent, *spec, run_sub);
                if (!e)
                    return std::unexpected(e.error());
                r.total.*field = e->first;
                r.reference.*field = e->second;
                r.correlated = r.correlated || e->first != e->second;
            }
            derive(r.total);
            derive(r.reference);

            log_report(r);
            return r;
        }

        std::expected<void, std::string> dump_counterpoise_json(const HartreeFock::Calculator &calculator,
                                                                const CounterpoiseResult &result,
                                                                const std::string &path, std::string_view program)
        {
            std::ofstream out(path);
            if (!out)
                return std::unexpected("Failed to open JSON output file: " + path);
            const auto num = HartreeFock::IO::json_number;
            const std::pair<const char *, double CounterpoiseEnergies::*> fields[] = {
                {"dimer_energy", &CounterpoiseEnergies::dimer},
                {"monomer_a_energy", &CounterpoiseEnergies::mono_a},
                {"monomer_b_energy", &CounterpoiseEnergies::mono_b},
                {"monomer_a_cp_energy", &CounterpoiseEnergies::mono_a_cp},
                {"monomer_b_cp_energy", &CounterpoiseEnergies::mono_b_cp},
                {"bsse", &CounterpoiseEnergies::bsse},
                {"interaction_raw", &CounterpoiseEnergies::interaction_raw},
                {"interaction_cp", &CounterpoiseEnergies::interaction_cp},
            };
            out << "{\n" << HartreeFock::IO::results_identity(calculator, program);
            out << "  \"counterpoise\": true,\n  \"has_correlation\": " << (result.correlated ? "true" : "false");
            for (std::size_t i = 0; i < std::size(fields); ++i)
            {
                const auto &[key, field] = fields[i];
                out << ",\n  \"" << key << "\": " << num(result.total.*field);
                out << ",\n  \"" << key << "_scf\": " << num(result.reference.*field);
                if (i >= 5) // the differences; a fragment's correlation energy is total - _scf
                    out << ",\n  \"" << key << "_correlation\": "
                        << num(result.total.*field - result.reference.*field);
            }
            out << "\n}\n";
            return {};
        }
    } // namespace BSSE
} // namespace HartreeFock
