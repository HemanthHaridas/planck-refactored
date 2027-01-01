#ifndef DFT_TDDFT_H
#define DFT_TDDFT_H

#include <expected>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "base/types.h"
#include "base/wrapper.h"
#include "prepared_system.h"
#include "response_eigensolver.h"

namespace DFT
{

    // The excitation space of the TDDFT and SOSCF response
    // (docs/DFT_ANALYTIC_FXC_HESSIAN.md, F3.1). The XC kernel-block builders
    // that consume them are file-local in tddft.cpp (A3 S0, S5): no test
    // calls them. ResponseExcitationSpace represents an arbitrary
    // occ-virt subset -- nothing here is TDDFT-specific, which is exactly why
    // F1's own scoping reused it as the SOSCF orbital-Hessian excitation
    // space rather than inventing a new type.
    struct ResponseExcitationSpace
    {
        std::string spin_label;
        int n_occ = 0;
        int n_virt = 0;
        int mo_offset = 0;
        Eigen::MatrixXd C_occ;
        Eigen::MatrixXd C_virt;
        Eigen::VectorXd occ_energies;
        Eigen::VectorXd virt_energies;
        std::vector<std::string> mo_symmetry;

        [[nodiscard]] int nov() const noexcept
        {
            return n_occ * n_virt;
        }

        [[nodiscard]] int flat_index(int i, int a) const noexcept
        {
            return i * n_virt + a;
        }
    };

        struct LinearResponseContribution
        {
            int occupied = 0;
            int virtual_orbital = 0;
            double weight = 0.0;
            std::string spin_label;
            std::string occupied_symmetry;
            std::string virtual_symmetry;
        };

        struct LinearResponseRoot
        {
            int root = 0;
            double excitation_energy = 0.0;
            double excitation_energy_ev = 0.0;
            double wavelength_nm = 0.0;
            Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
            double oscillator_strength = 0.0;
            std::vector<LinearResponseContribution> dominant_contributions;
        };

    // What a linear-response solve hands to the report (A3 S7): every solved
    // root (the UV-Vis spectrum uses all of them), the roots to tabulate (one
    // when `root` selects it), and the labels and exact-exchange kernel
    // coefficients the table header prints.
    struct LinearResponseResult
    {
        std::vector<LinearResponseRoot> roots;
        std::vector<LinearResponseRoot> reported_roots;
        std::string method_label;
        std::string spin_label;
        double full_range_exchange_coefficient = 0.0;
        double short_range_exchange_coefficient = 0.0;
    };

    // Photon wavelength in nm for an energy in eV (0 for a non-positive energy).
    double energy_ev_to_wavelength_nm(double energy_ev);

    // TDDFT / linear response (Casida or TDA) on a converged KS reference: the
    // lowest roots, matrix-free (docs/TDDFT_MATRIX_FREE_SCOPE.md). It prints
    // nothing of the result; print_linear_response_report (report.h) does.
    // `dense` builds A and B instead, for the comparison in
    // planck-dft-ks-response.
    std::expected<LinearResponseResult, std::string> run_linear_response(
        HartreeFock::Calculator &calculator,
        const Options &options,
        const DFT::XC::Functional &exchange_functional,
        const DFT::XC::Functional &correlation_functional,
        bool dense = false);

} // namespace DFT

#endif // DFT_TDDFT_H
