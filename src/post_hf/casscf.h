#ifndef HF_POSTHF_CASSCF_H
#define HF_POSTHF_CASSCF_H

#include <expected>
#include <string>
#include <vector>

#include "base/types.h"
#include "integrals/shellpair.h"

namespace HartreeFock::Correlation
{

    // Public entry points for the CASSCF layer. These are thin wrappers around
    // the shared MCSCF driver with either full CI or restricted-active-space
    // determinant selection.
    // ── CASSCF ────────────────────────────────────────────────────────────────────
    //
    // State-averaged (or single-state) Complete Active Space SCF.
    //
    // Reads from calc._active_space:
    //   nactele       — number of active electrons
    //   nactorb       — number of active orbitals
    //   nroots        — number of CI roots (1 = single-state)
    //   weights       — SA weights (empty → equal weights)
    //   mcscf_debug_numeric_newton — debug-only numeric Newton fallback toggle
    //   mcscf_debug_commutator_rhs — debug-only approximate commutator-only CI-response RHS
    //   mcscf_max_iter, mcscf_micro_per_macro, tol_mcscf_energy, tol_mcscf_grad
    //   ci_max_dim    — abort if CI space exceeds this
    //   target_irrep  — target CI state irrep (empty → totally symmetric)
    //
    // Writes to:
    //   calc._results.correlated_total_energy — final CASSCF total energy
    //   calc._results.correlation_energy   — E_CASSCF - E_SCF (total_energy, the
    //                                        reference, is left unchanged)
    //   calc._results.cas_natural_occupations — active natural occupations (descending)
    //   calc._cas_mo_coefficients  — converged MO coefficients [nb×nb] in the
    //                                 optimization basis
    //
    std::expected<void, std::string> run_casscf(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs);

    // RASSCF reuses the same optimizer but constrains the determinant space
    // through the RAS bookkeeping stored in the shared internal params.
    // ── RASSCF ────────────────────────────────────────────────────────────────────
    //
    // Restricted Active Space SCF.  Active space is partitioned as
    //   RAS1 (nras1 orbs, at most max_holes holes)
    //   RAS2 (nras2 orbs, full CI)
    //   RAS3 (nras3 orbs, at most max_elec electrons)
    //
    // nactorb must equal nras1 + nras2 + nras3.
    //
    std::expected<void, std::string> run_rasscf(
        HartreeFock::Calculator &calc,
        const std::vector<HartreeFock::ShellPair> &shell_pairs);

} // namespace HartreeFock::Correlation

#endif // HF_POSTHF_CASSCF_H
