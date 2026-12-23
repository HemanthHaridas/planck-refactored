#ifndef HF_HESSIAN_H
#define HF_HESSIAN_H

#include "base/types.h"
#include <Eigen/Dense>
#include <expected>
#include <functional>
#include <string>
#include <vector>

namespace HartreeFock
{
    namespace Freq
    {
        // What one displaced geometry yields: the analytic gradient (natoms × 3,
        // Ha/Bohr) and, for IR and Raman (docs/IR_RAMAN_SPECTRA.md steps 4-5), the
        // property vector of the same SCF in the layout below, or empty.
        struct DisplacedResult
        {
            Eigen::MatrixXd gradient;
            Eigen::VectorXd properties;
        };
        using DisplacementRunner = std::function<std::expected<DisplacedResult, std::string>(HartreeFock::Calculator &)>;

        // Which atoms compute_hessian displaces. SymmetryUnique assumes the
        // wavefunction has the symmetry of the nuclei.
        enum class DisplacedAtoms
        {
            SymmetryUnique,
            All
        };

        // Property layout: the dipole μ (3, a.u.), then, with the
        // polarizability, α as (xx, xy, xz, yy, yz, zz) (6, a.u.).
        constexpr int kDipoleProperties = 3;
        constexpr int kDipolePolarizabilityProperties = 9;

        struct HessianResult
        {
            Eigen::MatrixXd hessian;                // 3N×3N Cartesian Hessian, Ha/Bohr²
            Eigen::VectorXd frequencies;            // n_vib, cm⁻¹ (negative = imaginary)
            Eigen::MatrixXd normal_modes;           // 3N × n_vib mass-unweighted, column-normalised
            Eigen::MatrixXd mass_weighted_modes;    // 3N × n_vib orthonormal eigenvectors of the mass-weighted Hessian
            std::vector<std::string> mode_symmetry; // n_vib Mulliken labels when symmetry analysis succeeds
            double zpe;                             // zero-point energy, Ha
            int n_imaginary;                        // count of imaginary frequencies
            bool is_linear;                         // molecule linearity flag
            int n_vib;                              // number of vibrational modes (3N-5 or 3N-6)

            // dp/dx over the Cartesian displacements (rows: the property
            // layout above, columns: 3N atom-major), when the runner returned
            // properties; the dipole rows are the atomic polar tensors.
            Eigen::MatrixXd property_derivatives;
            Eigen::VectorXd ir_intensities;  // n_vib, km/mol, with the dipole
            Eigen::VectorXd raman_activities; // n_vib, Å⁴/amu, with the polarizability
            Eigen::VectorXd depolarization;  // n_vib, plane-polarized depolarization ratio
            // n_vib, dσ/dΩ in 1e-30 cm²/sr (Stokes, 298.15 K), with raman and laser_wavelength
            Eigen::VectorXd raman_cross_sections;
        };

        // How the property vector (layout above) transforms under a symmetry
        // operation R of the nuclear frame: μ → R μ, α → R α Rᵀ.
        Eigen::MatrixXd property_transform(const Eigen::Matrix3d &R, Eigen::Index np);

        // The atoms' symmetry orbits under the point group, for building only
        // the Hessian columns of one atom per orbit. Atom b = R(a) with
        // source_atom[b] = a and source_op[b] = R (an index into ops, the
        // 3N × 3N Cartesian operations); −1 for the orbit's representative.
        struct SymmetryOrbits
        {
            std::vector<Eigen::MatrixXd> ops;
            std::vector<std::size_t> unique_atoms;
            std::vector<int> source_atom, source_op;
        };
        SymmetryOrbits symmetry_orbits(const HartreeFock::Calculator &calc);

        // Fill the columns of every image atom from its representative's,
        // H = D_R H D_Rᵀ: H[:, b] = D_R H[:, a] Rᵀ. M has 3N columns and its
        // rows transform as `row_transform(R)` (D_R itself for a Hessian).
        void fill_symmetry_images(Eigen::MatrixXd &M, const SymmetryOrbits &orbits,
                                  const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &D, const Eigen::Matrix3d &R)> &row_transform);

        // Compute the semi-numerical Hessian via central finite differences of
        // analytic gradients:  H[:,j] = (g(x+h·ê_j) - g(x-h·ê_j)) / (2h),
        // and the same for the runner's property vector. Requires a converged
        // SCF in calc. After building H, calls vibrational_analysis() and,
        // with properties, vibrational_intensities().
        //
        // The one-argument form is the HF/post-HF runner (Opt::run_scf_gradient)
        // with the SCF dipole for an HF reference (IR always) and the SCF
        // polarizability when calc._raman (Raman).
        std::expected<HessianResult, std::string> compute_hessian(HartreeFock::Calculator &calc);
        std::expected<HessianResult, std::string> compute_hessian(HartreeFock::Calculator &calc,
                                                                  const DisplacementRunner &runner,
                                                                  DisplacedAtoms atoms = DisplacedAtoms::SymmetryUnique);

        // The property vector of the current SCF: the dipole, plus α when
        // `polarizability` (computed by `alpha`, the method's response solver).
        std::expected<Eigen::VectorXd, std::string> vibrational_properties(
            HartreeFock::Calculator &calc,
            const std::function<std::expected<Eigen::Matrix3d, std::string>()> *alpha);

        // IR intensities and, with α, Raman activities and depolarization
        // ratios, from result.property_derivatives and the mass-weighted
        // normal modes.
        void vibrational_intensities(HessianResult &result, const HartreeFock::Calculator &calc);

        // The IR/Raman table ("Spectrum Mode N :" rows), shared by both drivers.
        void log_vibrational_spectrum(const HessianResult &result);

        // Mass-weight H, project out translations and rotations (Eckart conditions),
        // diagonalise, and convert eigenvalues to cm⁻¹.
        // Fills result.frequencies, result.normal_modes, result.zpe, result.n_imaginary.
        // Publishes a frequency run on calc._results: the Hessian, frequencies,
        // modes, symmetry labels, ZPE, and IR/Raman when present.
        void store_hessian_result(HartreeFock::Calculator &calc, const HessianResult &result);

        void vibrational_analysis(HessianResult &result,
                                  const HartreeFock::Calculator &calc);

    } // namespace Freq
} // namespace HartreeFock

#endif // HF_HESSIAN_H
