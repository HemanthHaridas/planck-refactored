#include "post_hf/dispatch.h"

#include <cstdlib>
#include <format>

#include "io/checkpoint.h"
#include "io/logging.h"
#include "post_hf/casscf.h"
#include "post_hf/cc.h"
#include "post_hf/fci.h"
#include "post_hf/fciqmc_driver.h"
#include "post_hf/mp2.h"

// Run the post-HF method, report its energy and update the checkpoint.
std::expected<int, std::string> HartreeFock::Correlation::run_post_hf(
    HartreeFock::Calculator &calculator,
    const std::vector<HartreeFock::ShellPair> &shellpairs)
{
    calculator._results.correlated_total_energy = 0.0;
    calculator._results.have_correlated_total_energy = false;
    calculator._have_ccsd_reference_energy = false;
    calculator._ccsd_reference_correlation_energy = 0.0;
    std::expected<void, std::string> corr_res;
    std::string corr_tag;

    if (calculator._scf._scf == HartreeFock::SCFType::ROHF &&
        calculator._correlation != HartreeFock::PostHF::None &&
        calculator._correlation != HartreeFock::PostHF::RMP2 &&
        calculator._correlation != HartreeFock::PostHF::UMP2 &&
        calculator._correlation != HartreeFock::PostHF::FCI &&
        calculator._correlation != HartreeFock::PostHF::FCIQMC &&
        calculator._correlation != HartreeFock::PostHF::CASSCF &&
        calculator._correlation != HartreeFock::PostHF::RASSCF)
    {
        // FCI, FCIQMC, CASSCF, and RASSCF are exempt: they consume the common
        // spatial-orbital set ROHF stores in the alpha channel directly. FCI
        // diagonalizes the full determinant space (reference-invariant); the
        // MCSCF methods carry open-shell occupation in the active-space spin
        // split and require the inactive core to stay closed-shell (gated by
        // the parity check in run_mcscf_loop). MP2 runs as semicanonical
        // ROMP2 (below). Other ROHF post-HF methods remain unimplemented
        // (docs/ROHF_CORRELATION_SCOPE.md).
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error,
                                     "Post-HF :", "ROHF post-HF references are not implemented");
        return EXIT_FAILURE;
    }

    if (calculator._scf._scf == HartreeFock::SCFType::ROHF &&
        (calculator._correlation == HartreeFock::PostHF::RMP2 ||
         calculator._correlation == HartreeFock::PostHF::UMP2))
    {
        // Either MP2 keyword on an ROHF reference means semicanonical ROMP2,
        // as PySCF's mp.MP2/mp.RMP2 on an ROHF object does.
        corr_tag = "ROMP2 :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                     "Semicanonical ROHF-MP2 (UMP2 doubles + singles from f_ov)");
        auto mp2_res = HartreeFock::Correlation::romp2_kernel(calculator, shellpairs, calculator._mp2);
        if (mp2_res)
            HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                         std::format("Singles correction : {:.10f} Eh", mp2_res->e_corr_singles));
        corr_res = mp2_res
                       ? HartreeFock::Correlation::apply_ump2_result(calculator, *mp2_res)
                       : std::unexpected(mp2_res.error());
    }
    else if (calculator._correlation == HartreeFock::PostHF::RMP2)
    {
        corr_tag = "RMP2 :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Computing MP2 correlation energy");
        auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calculator, shellpairs, calculator._mp2);
        corr_res = mp2_res
                       ? HartreeFock::Correlation::apply_rmp2_result(calculator, *mp2_res)
                       : std::unexpected(mp2_res.error());
    }
    else if (calculator._correlation == HartreeFock::PostHF::UMP2)
    {
        corr_tag = "UMP2 :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Computing MP2 correlation energy");
        auto mp2_res = HartreeFock::Correlation::ump2_kernel(calculator, shellpairs, calculator._mp2);
        corr_res = mp2_res
                       ? HartreeFock::Correlation::apply_ump2_result(calculator, *mp2_res)
                       : std::unexpected(mp2_res.error());
    }
    else if (calculator._correlation == HartreeFock::PostHF::RCCSD)
    {
        corr_tag = "RCCSD :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Preparing restricted CCSD infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_rccsd(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::UCCSD)
    {
        corr_tag = "UCCSD :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Preparing unrestricted CCSD infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_uccsd(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::RCCSDT)
    {
        corr_tag = "RCCSDT :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Preparing restricted CCSDT infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_rccsdt(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::UCCSDT)
    {
        corr_tag = "UCCSDT :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag, "Preparing unrestricted CCSDT infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_uccsdt(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::RCCGEN)
    {
        // U5.3c: rank-derived; rank 4 still reads "RCCSDTQ :".
        corr_tag = HartreeFock::Correlation::CC::rcc_method_label(
                       calculator._scf._cc_generated_rank) + " :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                     "Preparing generated restricted CC infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_rccgen(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::UCCGEN)
    {
        corr_tag = "UCC :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                     "Preparing generated unrestricted CC infrastructure");
        corr_res = HartreeFock::Correlation::CC::run_uccgen(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::CASSCF)
    {
        corr_tag = "CASSCF :";
        calculator._casscf_rhf_energy = calculator._results.total_energy;
        corr_res = HartreeFock::Correlation::run_casscf(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::RASSCF)
    {
        corr_tag = "RASSCF :";
        calculator._casscf_rhf_energy = calculator._results.total_energy;
        corr_res = HartreeFock::Correlation::run_rasscf(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::FCI)
    {
        corr_tag = "FCI :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                     "Computing full configuration interaction energy");
        corr_res = HartreeFock::Correlation::run_fci(calculator, shellpairs);
    }
    else if (calculator._correlation == HartreeFock::PostHF::FCIQMC)
    {
        corr_tag = "FCIQMC :";
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, corr_tag,
                                     "Sampling the CI wavefunction stochastically");
        corr_res = HartreeFock::Correlation::run_fciqmc(calculator, shellpairs);
    }

    if (corr_res.has_value() == false && !corr_tag.empty())
    {
        HartreeFock::Logger::logging(HartreeFock::LogLevel::Error,
                                     corr_tag + " Failed :", corr_res.error());
        return EXIT_FAILURE;
    }

    if (!corr_tag.empty())
    {
        HartreeFock::Logger::blank();
        if (calculator._correlation == HartreeFock::PostHF::CASSCF ||
            calculator._correlation == HartreeFock::PostHF::RASSCF)
        {
            HartreeFock::Logger::casscf_summary(
                calculator._casscf_rhf_energy,
                calculator._results.total_energy,
                calculator._results.cas_natural_occupations,
                calculator._active_space.nroots,
                calculator._active_space.nactorb,
                calculator._results.cas_root_energies,
                calculator._active_space.weights,
                calculator._results.cas_spin_s2,
                calculator._results.cas_root_spin_s2);
        }
        else
        {
            // MP2 and coupled cluster return a correction to the SCF energy.
            // FCI and FCIQMC already supply their own total directly.
            auto &results = calculator._results;
            if (!results.have_correlated_total_energy)
            {
                results.correlated_total_energy = results.total_energy + results.correlation_energy;
                results.have_correlated_total_energy = true;
            }

            if (calculator._correlation == HartreeFock::PostHF::RMP2)
            {
                auto mp2_res = HartreeFock::Correlation::rmp2_kernel(calculator, shellpairs, calculator._mp2);
                auto nat_res = mp2_res
                                   ? HartreeFock::Correlation::rmp2_make_natural_orbitals(*mp2_res)
                                   : std::unexpected(mp2_res.error());
                if (nat_res)
                    HartreeFock::Logger::mp2_natural_orbitals(
                        nat_res->occupations, nat_res->coefficients_mo);
                else
                    HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning,
                                                 "RMP2 :", "Natural orbitals unavailable: " + nat_res.error());
            }
            if ((calculator._correlation == HartreeFock::PostHF::RCCSDT ||
                 calculator._correlation == HartreeFock::PostHF::UCCSDT ||
                 calculator._correlation == HartreeFock::PostHF::RCCGEN) &&
                calculator._have_ccsd_reference_energy)
            {
                const std::string ccsd_label =
                    (calculator._correlation == HartreeFock::PostHF::UCCSDT) ? "UCCSD" : "CCSD";
                // The generated route's label follows its rank, without the
                // leading R ("CCSDT", "CCSDTQ", "CC5", ...).
                const std::string ccsdt_label =
                    (calculator._correlation == HartreeFock::PostHF::RCCSDT)   ? "CCSDT"
                    : (calculator._correlation == HartreeFock::PostHF::UCCSDT) ? "UCCSDT"
                                                                               : HartreeFock::Correlation::CC::rcc_method_label(
                                                                                     calculator._scf._cc_generated_rank)
                                                                                     .substr(1);
                HartreeFock::Logger::ccsdt_energy_summary(
                    calculator._results.total_energy,
                    calculator._ccsd_reference_correlation_energy,
                    calculator._results.correlation_energy,
                    ccsd_label,
                    ccsdt_label);
            }
            else
            {
                const std::string method_label =
                    (calculator._correlation == HartreeFock::PostHF::RMP2)      ? "MP2"
                    : (calculator._correlation == HartreeFock::PostHF::UMP2)    ? "MP2"
                    : (calculator._correlation == HartreeFock::PostHF::RCCGEN &&
                       calculator._scf._cc_triples)                             ? "RCCSD(T)"
                    : (calculator._correlation == HartreeFock::PostHF::RCCSD)   ? "RCCSD"
                    : (calculator._correlation == HartreeFock::PostHF::UCCSD)   ? "UCCSD"
                    : (calculator._correlation == HartreeFock::PostHF::RCCSDT)  ? "RCCSDT"
                    : (calculator._correlation == HartreeFock::PostHF::UCCSDT)  ? "UCCSDT"
                    // U5.3c: rank-derived, so a cc5/cc6 run stops announcing
                    // itself as RCCSDTQ. `rcc_method_label(4)` is "RCCSDTQ",
                    // so rank 4 -- the only rank the three string-parsing
                    // consumers exercise -- is unchanged.
                    : (calculator._correlation == HartreeFock::PostHF::RCCGEN)
                        ? HartreeFock::Correlation::CC::rcc_method_label(
                              calculator._scf._cc_generated_rank)
                    : (calculator._correlation == HartreeFock::PostHF::FCI)     ? "FCI"
                    // ucc2 keeps the generic label (the runner parses it as
                    // correlated_total_energy); only uccsd(t) gets its own.
                    : (calculator._correlation == HartreeFock::PostHF::UCCGEN &&
                       calculator._scf._cc_triples)                             ? "UCCSD(T)"
                                                                                : "Correlated";
                HartreeFock::Logger::correlation_energy(
                    calculator._results.total_energy, calculator._results.correlation_energy, method_label);
            }
        }

        // Re-save after converged post-HF runs so restartable correlated
        // orbitals/energies land in the checkpoint.
        if (calculator._scf._save_checkpoint)
        {
            if (auto res = HartreeFock::Checkpoint::save(calculator, calculator._checkpoint_path); res)
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Info, "Checkpoint :",
                                             std::format("Updated {}", calculator._checkpoint_path));
            else
                HartreeFock::Logger::logging(HartreeFock::LogLevel::Warning, "Checkpoint :",
                                             std::format("Post-HF save failed: {}", res.error()));
        }
    }
    return EXIT_SUCCESS;
}
