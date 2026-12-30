#ifndef HF_TYPES_H
#define HF_TYPES_H

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <expected>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <planck/config/basis.h>
#include "tables.h"
#include "diis_coefficients.h"

constexpr int MAX_L = 6;

namespace HartreeFock
{
    struct AuxBasis;
    namespace Correlation::RI
    {
        struct MetricFactorization;
    }

    using index_t = Eigen::Index;

    enum class BasisType
    {
        Cartesian, // Cartesian gaussians
        Spherical  // Spherical harmonics
    };

    enum class Units
    {
        Angstrom, // Angstrom
        Bohr      // Bohr
    };

    enum class CoordType
    {
        Cartesian, // Cartesian Coordinates
        ZMatrix    // ZMatrix
    };

    enum class ShellType
    {
        S, // L = 0
        P, // L = 1
        D, // L = 2
        F, // L = 3
        G, // L = 4
        H, // L = 5
        I  // L = 6  (spectroscopic series skips "J")
    };

    enum class SCFType
    {
        RHF,  // Restricted Hartree-Fock
        ROHF, // Restricted open-shell Hartree-Fock
        UHF   // Unrestricted Hartree-Fock
    };

    enum class PostHF
    {
        None,    // No Post-HF corrections
        RMP2,    // Restricted MP2
        UMP2,    // Unrestricted MP2
        RCCSD,   // Restricted CCSD
        UCCSD,   // Unrestricted CCSD
        RCCSDT,  // Restricted CCSDT
        UCCSDT,  // Unrestricted CCSDT
        RCCGEN,  // Restricted generated CC, any rank (ccsd_gen ... cc6); rank on _cc_generated_rank
        UCCGEN,  // Unrestricted generated CC, any rank (uccsd_gen ... ucc6); rank on _cc_generated_rank
        CASSCF,  // Complete active space SCF
        RASSCF,  // Restricted active space SCF
        FCI,     // Full configuration interaction (whole MO space, RHF reference)
        FCIQMC   // Stochastic FCI by walker sampling (same space, same integrals)
    };

    enum class CalculationType
    {
        SinglePoint,      // Single point Energy Calculation
        Gradient,         // Analytic nuclear gradient
        GeomOpt,          // Geometry Optimization
        Frequency,        // Frequency Calculation
        GeomOptFrequency, // Geometry optimization followed by frequency calculation
        ImaginaryFollow,  // Freq → displace along largest imaginary mode → geomopt
        LinearResponse,   // TDDFT / linear-response excited states
        TransitionState,  // Hessian → P-RFO saddle search → frequency check (docs/IRC_SCOPE.md step 1)
        Irc,              // Hessian at the input saddle → GS2 reaction path both ways → endpoint minima (step 2)
        TsIrc             // TransitionState, then Irc from its result with its frequency Hessian
    };

    // Workflows that differentiate the energy with respect to the nuclei, and
    // the subset that builds a Hessian. Capability checks ask these instead of
    // listing calculation types.
    constexpr bool uses_nuclear_gradient(CalculationType c) noexcept
    {
        return c != CalculationType::SinglePoint && c != CalculationType::LinearResponse;
    }
    constexpr bool uses_hessian(CalculationType c) noexcept
    {
        return c == CalculationType::Frequency || c == CalculationType::GeomOptFrequency ||
               c == CalculationType::ImaginaryFollow || c == CalculationType::TransitionState ||
               c == CalculationType::Irc || c == CalculationType::TsIrc;
    }
    // The saddle workflows (docs/IRC_SCOPE.md): Cartesian steps with no
    // constraint projection, one rule set for all three.
    constexpr bool uses_saddle(CalculationType c) noexcept
    {
        return c == CalculationType::TransitionState || c == CalculationType::Irc || c == CalculationType::TsIrc;
    }

    enum class SCFMode
    {
        Conventional, // Stores Matrices
        Direct,       // Recomputes Matrices at each step
        Auto          // Set automatically
    };

    enum class IntegralMethod
    {
        ObaraSaika,       // Obara-Saika recursion (default)
        RysQuadrature,    // Rys quadrature for all quartets
        HeadGordonPople,  // Head-Gordon-Pople recurrence engine
        Auto              // Block-kernel chain in the fused Fock loop, per-bucket table otherwise
    };

    enum class ERIKernel
    {
        Coulomb,   // 1 / r12
        LongRange, // erf(omega r12) / r12
        ShortRange // erfc(omega r12) / r12
    };

    enum class DFTGridQuality
    {
        Coarse,
        Normal,
        Fine,
        UltraFine
    };

    enum class XCExchangeFunctional
    {
        Custom,
        Slater,
        B88,
        PW91,
        PBE,
        B3LYP,
        PBE0
    };

    enum class XCCorrelationFunctional
    {
        Custom,
        VWN5,
        LYP,
        P86,
        PW91,
        PBE
    };

    enum class LinearResponseMethod
    {
        TDA,
        Casida
    };

    enum class LinearResponseSpin
    {
        Auto,
        Singlet,
        Triplet,
        SpinConserving
    };

    // Implicit solvation model selection. Only the conductor-like
    // polarizable continuum model (C-PCM) is currently implemented; the
    // input parser also accepts "cpcm" as an alias for "pcm".
    enum class SolvationModel
    {
        None,
        PCM
    };

    enum class OptCoords
    {
        Cartesian, // Optimize in Cartesian coordinates (L-BFGS, default)
        Internal   // Optimize in generalized internal coordinates (BFGS)
    };

    // ── Geometry constraint ───────────────────────────────────────────────────
    //
    // Specifies one constraint for a constrained IC-BFGS geometry optimization.
    // Atom indices are 1-based (as given in the input file); unused slots = -1.
    //
    //   Bond       — fix the distance between atoms[0] and atoms[1]
    //   Angle      — fix the angle atoms[0]–atoms[1]–atoms[2]
    //   Dihedral   — fix the dihedral atoms[0]–atoms[1]–atoms[2]–atoms[3]
    //   FrozenAtom — hold all 3 Cartesian DOFs of atoms[0] fixed
    struct GeomConstraint
    {
        enum class Type
        {
            Bond,
            Angle,
            Dihedral,
            FrozenAtom
        };
        Type type;
        std::array<int, 4> atoms = {-1, -1, -1, -1}; // 1-based indices
    };

    enum class Verbosity
    {
        Silent,  // No output
        Minimal, // Minimal output (final results only)
        Normal,  // Normal output (iteration info)
        Verbose, // Verbose output (detailed info)
        Debug    // Debug output (everything)
    };

    struct Molecule
    {
        Eigen::VectorXi atomic_numbers = {}; // Atomic numbers
        Eigen::VectorXd atomic_masses = {};  // Atomic masses

        // Per-atom ghost mask for counterpoise / BSSE corrections. A ghost atom
        // keeps its real atomic number (so the basis-set lookup in gaussian.cpp
        // still loads its shells) but contributes ZERO nuclear charge: it adds no
        // electrons, no nuclear repulsion, and no nuclear-attraction potential.
        // Empty or false => ordinary physical atom. Always kept the same length as
        // natoms once the molecule is parsed. Read nuclear charge through
        // nuclear_charge(a), never atomic_numbers[a], for any physical quantity.
        std::vector<bool> is_ghost = {};

        // Core electrons an ECP replaces on each atom; empty or 0 => all-electron.
        // Set from the basis by Calculator::sync_ecp_core_electrons().
        std::vector<int> ecp_core_electrons = {};

        // Effective nuclear charge of atom a: 0 for ghosts, else its atomic
        // number minus any ECP core electrons.
        double nuclear_charge(std::size_t a) const noexcept
        {
            if (a < is_ghost.size() && is_ghost[a])
                return 0.0;
            const int core = a < ecp_core_electrons.size() ? ecp_core_electrons[a] : 0;
            return static_cast<double>(atomic_numbers[static_cast<Eigen::Index>(a)] - core);
        }

        // True if any atom is a ghost (i.e. this is a counterpoise sub-calculation).
        bool has_ghost_atoms() const noexcept
        {
            for (bool g : is_ghost)
                if (g)
                    return true;
            return false;
        }

        // Sum of effective nuclear charges (ghosts excluded). This is the total
        // positive charge that electrons see; electron count is this minus the
        // molecular charge. Equals atomic_numbers.sum() when no ghosts are present.
        int total_nuclear_charge() const noexcept
        {
            int total = 0;
            for (std::size_t a = 0; a < natoms; ++a)
                total += static_cast<int>(nuclear_charge(a));
            return total;
        }

        Eigen::MatrixXd coordinates;  // natoms × 3, in Angstrom
        Eigen::MatrixXd _coordinates; // natoms × 3, in Bohr (internal use)

        Eigen::MatrixXd standard;  // reoriented coordinates in Angstrom
        Eigen::MatrixXd _standard; // reoriented coordinates in Bohr
        Eigen::Matrix3d _symmetry_alignment_transform = Eigen::Matrix3d::Identity(); // input-frame -> standard-frame rotation/reflection

        std::string _point_group = "C1"; // Point group symmetry

        std::size_t natoms = 0;        // Number of atoms
        unsigned int multiplicity = 1; // Spin multiplicity
        signed int charge = 0;         // Molecular charge

        // Uniform external electric field (atomic units, input frame) for
        // finite-field calculations. Enters H_core through _compute_potential
        // (+F·r) and the nuclear energy through _compute_nuclear_repulsion
        // (−F·Σ Z R), both about the coordinate origin the printed dipole
        // uses, so E(F) = E(0) − μ·F − ½ F·α·F − ...
        Eigen::Vector3d _electric_field = Eigen::Vector3d::Zero();
        bool has_electric_field() const noexcept { return _electric_field.squaredNorm() > 0.0; }

        // Why point-group symmetry must be off, or nullptr. Ghost atoms keep
        // their real Z, so libmsym would treat them as nuclei and mix ghost and
        // real centres; a field breaks the group and is given in the input frame.
        const char *symmetry_blocker() const noexcept
        {
            if (has_ghost_atoms())
                return "ghost atoms are present (counterpoise / BSSE)";
            if (has_electric_field())
                return "an external electric field is applied";
            return nullptr;
        }

        bool _symmetry = false; // Symmetry flag
        bool _is_bohr = false;
        bool standard_is_angstrom = false;
        bool _standard_is_bohr = false;

        void set_standard_from_angstrom(const Eigen::MatrixXd &coords_angstrom) noexcept
        {
            standard = coords_angstrom;
            _standard = coords_angstrom * ANGSTROM_TO_BOHR;
            standard_is_angstrom = true;
            _standard_is_bohr = true;
        }

        void set_standard_from_bohr(const Eigen::MatrixXd &coords_bohr) noexcept
        {
            _standard = coords_bohr;
            standard = coords_bohr * BOHR_TO_ANGSTROM;
            standard_is_angstrom = true;
            _standard_is_bohr = true;
        }

        void clear() noexcept
        {
            natoms = 0;
            charge = 0;
            multiplicity = 1;

            atomic_numbers.resize(0);
            atomic_masses.resize(0);
            is_ghost.clear();

            coordinates.resize(0, 3);
            standard.resize(0, 3);

            _coordinates.resize(0, 3);
            _standard.resize(0, 3);

            _point_group = "C1";
            _symmetry = false;
            _is_bohr = false;
            standard_is_angstrom = false;
            _standard_is_bohr = false;
            _symmetry_alignment_transform.setIdentity();
        }
    };

    // Generic point charge in space — used both for QM/MM-style external
    // charges and for the unit charges placed at PCM cavity tesserae when
    // the reaction-field operator is assembled (see src/solvation/pcm.cpp).
    // _compute_external_charge_attraction in the OS engine consumes a list
    // of these and returns the matching AO matrix.
    struct ExternalCharge
    {
        Eigen::Vector3d position = Eigen::Vector3d::Zero(); // Bohr
        double charge = 0.0;                                // Atomic units (e)
        double exponent = 0.0; // 0: point charge; > 0: normalized Gaussian exp(-exponent r^2)
    };

    struct Shell
    {
        Eigen::Vector3d _center = Eigen::Vector3d::Zero(); // Shell position (Bohr)
        ShellType _shell;
        unsigned int _atom_index = 0;

        Eigen::VectorXd _primitives;
        Eigen::VectorXd _coefficients;
        Eigen::VectorXd _normalizations;

        std::size_t nprimitives() const noexcept
        {
            return _primitives.size();
        }
    };

    struct ContractedView
    {
        const Shell *_shell = nullptr;
        std::size_t _index = 0;                               // position in Basis::_basis_functions
        double _component_norm = 1.0;                         // 1/sqrt((2lx-1)!! (2ly-1)!! (2lz-1)!!)
        Eigen::Vector3i _cartesian = Eigen::Vector3i::Zero(); // 4-byte tail padding follows

        std::span<const double> exponents() const noexcept
        {
            return std::span<const double>(_shell->_primitives.data(), _shell->_primitives.size());
        }

        std::span<const double> coefficients() const noexcept
        {
            return std::span<const double>(_shell->_coefficients.data(), _shell->_coefficients.size());
        }

        std::span<const double> normalizations() const noexcept
        {
            return std::span<const double>(_shell->_normalizations.data(), _shell->_normalizations.size());
        }

        const Eigen::Vector3d &center() const noexcept
        {
            return _shell->_center;
        }
    };

    // One ECP term c · r^(n-2) · exp(-ζ r²), n as written in the Gaussian94 file.
    struct ECPTerm
    {
        int n;
        double exponent;
        double coefficient;
    };

    // Semilocal ECP on one atom: U(r) = U_L(r) + Σ_{l<L} Σ_m |lm⟩ U_l(r) ⟨lm|,
    // where U_l is already the l - L difference the basis file stores.
    struct ECPPotential
    {
        Eigen::Vector3d _center = Eigen::Vector3d::Zero(); // Bohr, same frame as shells
        std::size_t _atom_index = 0;
        int _n_core = 0;
        std::vector<ECPTerm> _local;                 // U_L, L = _semilocal.size()
        std::vector<std::vector<ECPTerm>> _semilocal; // _semilocal[l], l < L
    };

    struct Basis
    {
        std::vector<ECPPotential> _ecps; // non-ghost atoms whose basis carries an ECP
        std::deque<Shell> _shells;                   // Shells; deque keeps Shell* stable across push_back
        std::deque<ContractedView> _basis_functions; // Basis functions; deque keeps references stable across push_back

        // Spherical-harmonic support (additive — the Cartesian path is untouched).
        // When _spherical is true, _cart_to_sph holds the block-diagonal transform C
        // [nbasis_sph × nbasis] that maps Cartesian AO quantities to the spherical
        // (2L+1 per shell) basis. The integral engine still works in the Cartesian
        // basis (nbasis()); the driver applies C to S/T/V/ERI before SCF. When false,
        // _cart_to_sph is empty and nbasis_sph() == nbasis().
        bool _spherical = false;
        Eigen::MatrixXd _cart_to_sph;

        std::size_t nshells() const noexcept
        {
            return _shells.size();
        }

        // Number of Cartesian basis functions ((L+1)(L+2)/2 per shell). This is the
        // dimension the integral engine and all existing AO matrices use.
        std::size_t nbasis() const noexcept
        {
            return _basis_functions.size();
        }

        // Number of spherical basis functions (2L+1 per shell) when in spherical mode;
        // identical to nbasis() in Cartesian mode. Derived from shell angular momenta
        // so it stays consistent regardless of how _cart_to_sph was built.
        std::size_t nbasis_sph() const noexcept
        {
            if (!_spherical)
                return nbasis();
            std::size_t n = 0;
            for (const Shell &sh : _shells)
                n += 2 * static_cast<std::size_t>(sh._shell) + 1;
            return n;
        }

        void clear()
        {
            _shells.clear();
            _basis_functions.clear();
            _spherical = false;
            _cart_to_sph = Eigen::MatrixXd();
            _ecps.clear();
        }
    };

    enum class SCFGuess
    {
        HCore,       // Diagonalize core Hamiltonian (default)
        SAD,         // Superposition of Atomic Densities
        ReadDensity, // Load only the density matrix from checkpoint (geometry from input)
        ReadFull,    // Load geometry + charge + multiplicity + density from checkpoint
    };

    struct OptionsSCF
    {
        double _tol_energy = 1E-10;        // Energy tolerance
        double _tol_density = 1E-10;       // Density tolerance
        double _level_shift = 0.0;         // Virtual orbital level shift in Hartree (0 = off)
        double _diis_restart_factor = 2.0; // Restart DIIS when error grows by this factor (0 = off)
        double _cc_damping = 0.8;          // Coupled-cluster damping factor for tensor CC iterations
        double _cc_max_memory_gb = 4.0;    // Soft cap for large tensor-CC intermediates (0 = off)
        int _cc_generated_rank = 4;        // Excitation rank for the generated RCCGEN/UCCGEN routes, set by the correlation keyword (io.cpp)
        bool _cc_triples = false;          // Add (T) after the generated rank-2 CCSD (correlation ccsd(t) / uccsd(t))
        bool _cc_warm_start = true;        // Warm-start the generated arbitrary-order RCC path from a rank-(n-1) solve (cc_warm_start .false. = cold)
        bool _cc_lambda = false;           // Solve the Λ equations after a generated RCC/UCC T solve (docs/CC_LAMBDA_SCOPE.md, 3c)
        bool _cc_density = false;          // Unrelaxed CC 1-RDM after Λ (generated RCC; implies Λ; docs/CC_LAMBDA_SCOPE.md, 3d)
        std::string _rccsdt_backend = "auto"; // RCCSDT backend: auto (size-based), determinant, tensor, optimized (generated kernels)

        // SOSCF (docs/SOSCF.md, S2/S3): fixed-iteration switch,
        // superseded by the DIIS-error criterion below once
        // _scf_soscf_diis_tol > 0. 0 = SOSCF off entirely (pure DIIS, the
        // unconditional default). Still honored directly when
        // _scf_soscf_diis_tol == 0, for the S2 fixed-iteration mode the
        // correctness work was originally verified against.
        unsigned int _scf_soscf_start = 0;
        // SOSCF is a transient accelerator, not a permanent replacement for
        // DIIS -- matching ORCA's own SOSCF/DIIS handoff: take a small,
        // fixed number of second-order steps to get close to the minimum,
        // then hand back to DIIS to finish convergence. (Pure SOSCF run to
        // full convergence with no handoff DOES reach the same minimum --
        // verified on water/6-31g and H2/6-31g after the S2 gradient/Hessian
        // scale fix -- but converges linearly rather than DIIS's faster
        // practical rate, so the transient-window default remains faster in
        // practice.)
        unsigned int _scf_soscf_cycles = 3;
        // S3: switch from DIIS to SOSCF once the DIIS error norm
        // (‖FPS-SPF‖, IterationMetrics::diis_error -- the same quantity
        // is_converged gates on) drops below this AND _scf_soscf_min_iter
        // iterations have passed. 0 = criterion off, fall back to the fixed
        // _scf_soscf_start trigger. Matches PySCF's own switch shape
        // (gradient threshold + minimum cycle count) rather than inventing
        // a new one, per the SOSCF scope doc's explicit instruction.
        double _scf_soscf_diis_tol = 0.0;
        unsigned int _scf_soscf_min_iter = 2;

        // Auto-SOSCF: engage SOSCF after this many consecutive iterations in
        // which the DIIS error fails to improve by _scf_soscf_auto_factor.
        // 0 = off. Unlike the two triggers above, this needs no prior knowledge
        // of WHEN a given system will stall, which is the case it exists for:
        // a slow orbital-rotation mode that first-order DIIS cannot resolve.
        // Measured on the h2o2-cation UKS double hybrid, where DIIS crawls for
        // 1417 iterations along a nearly-flat direction (SOSCF reports
        // curvature eig ~ -2e-4) while every frontier gap is large, so it is
        // not near-degeneracy: engaging SOSCF converges it in 58.
        unsigned int _scf_soscf_auto_stall = 0;
        double _scf_soscf_auto_factor = 0.9;

        SCFType _scf = SCFType::RHF;           // SCF Type (Default is RHF)
        SCFMode _mode = SCFMode::Conventional; // SCF Mode (Default is Conventional)
        SCFGuess _guess = SCFGuess::HCore;     // Initial guess

        unsigned int _max_cycles = 0;  // Maximum number of SCF Cycles
        unsigned int _threshold = 100; // Threshold before switching to Direct mode (Default is 100)
        unsigned int _DIIS_dim = 8;    // Dimension of DIIS Error Vector (Default is 8)

        bool _use_DIIS = true;          // Use DIIS (Default is true)
        // Build the SCF/KS two-electron Fock contribution from the density-fitted
        // (RI) J/K builders instead of the dense four-index quartet sweep. Reuses
        // the SAME auxiliary-basis configuration as RI-MP2 (_mp2.ri_basis_name /
        // ri_basis_path / ri_lindep) rather than introducing a second aux config:
        // there is one fitting basis per run, and splitting it into two keywords
        // would let them silently disagree. Off by default, so the dense path is
        // unchanged unless asked for.
        //
        // NOTE: with `_ri_jk` enabled, the SCF itself uses the density-fitted
        // J/K operator rather than exact four-index ERIs (see
        // docs/RI_JK_ROUTINE.md and docs/RI_MP2_GRADIENT_RESPONSE.md). With it
        // off, the SCF reference stays exact as before.
        bool _ri_jk = false;
        bool _save_checkpoint = true;   // Save checkpoint after convergence
        bool _stability_check = false;  // Run wavefunction stability analysis after SCF
        bool _stability_follow = false; // If unstable, rotate along the unstable mode and re-run SCF

        static unsigned int max_cycles_for_nbasis(std::size_t nbasis) noexcept
        {
            return (nbasis > 1000) ? 300 : (nbasis > 500) ? 200
                                       : (nbasis > 250)   ? 100
                                                          : 50;
        }

        // Automatic setter based on system size
        void set_max_cycles_auto(std::size_t nbasis) noexcept
        {
            _max_cycles = max_cycles_for_nbasis(nbasis);
        }

        // Getter (auto fallback if still 0)
        unsigned int get_max_cycles(std::size_t nbasis) const noexcept
        {
            if (_max_cycles != 0)
                return _max_cycles;

            return max_cycles_for_nbasis(nbasis);
        }

        // Resolve Auto mode based on system size; explicit Conventional/Direct are left unchanged.
        void set_scf_mode_auto(std::size_t nbasis)
        {
            if (_mode == SCFMode::Auto)
                _mode = (nbasis > _threshold) ? SCFMode::Direct : SCFMode::Conventional;
        }

        // Getter
        unsigned int get_threshold() const noexcept
        {
            return _threshold;
        }
    };

    struct OptionsBasis
    {
        std::string _basis_name;                    // Name of basis set
        std::string _basis_path = get_basis_path(); // Path to basis
        BasisType _basis = BasisType::Cartesian;    // Type of Basis (Only supports Cartesian)
    };

    struct OptionsGeometry
    {
        Units _units = Units::Angstrom;         // Coordinate units (Default is Angstrom)
        CoordType _type = CoordType::Cartesian; // Coordinate type (Default is Cartesian)
        bool _use_symm = true;                  // Detect point group symmetry
        // `hessian auto|analytic|numerical`: the frequency Hessian. `auto` (the
        // default) takes the analytic RHF Hessian (docs/ANALYTIC_HESSIAN.md)
        // wherever it applies and finite differences of analytic gradients
        // otherwise; `analytic` refuses what it cannot do; `numerical` always
        // differences gradients.
        enum class HessianMethod { Auto, Analytic, Numerical };
        HessianMethod _hessian = HessianMethod::Auto;
        // The reaction path (docs/IRC_SCOPE.md step 2): arc length per point in
        // mass-weighted Cartesians (amu^½·Bohr), points per direction, and
        // which directions (forward is the imaginary mode's sign rule).
        double _irc_step = 0.1;
        int _irc_max_points = 50;
        enum class IrcDirection { Both, Forward, Backward };
        IrcDirection _irc_direction = IrcDirection::Both;
    };

    // ── Counterpoise / BSSE specification (%begin_bsse) ──────────────────────
    // When _enabled, the driver runs the Boys–Bernardi counterpoise procedure
    // instead of a single SCF: the dimer, each isolated monomer, and each
    // monomer in the full dimer basis (partner atoms kept as ghosts). SCF-level
    // only (RHF/UHF/ROHF energies). See src/bsse/counterpoise.cpp.
    // Electrostatic-potential evaluation at explicitly listed points.
    // This is the validation surface for the ESP machinery that CHELPG/RESP
    // charge fitting is built on (docs/ESP_CHARGES.md): the points are
    // given directly rather than generated, so the printed potential can be
    // compared against an independent code point-for-point.
    struct OptionsESP
    {
        bool _enabled = false;
        // Evaluation points. Stored in BOHR; the parser converts from the
        // declared input units. Either listed explicitly with `point` lines or
        // generated by the CHELPG grid when `_grid` is set -- the consumer sees
        // one vector of points either way.
        std::vector<Eigen::Vector3d> _points;

        // Generate a grid instead of taking explicit points, and fit atomic
        // charges to the potential on it. Both kinds fill the same _points
        // vector, so there is one downstream path either way.
        enum class Grid
        {
            None,
            CHELPG,  // cubic lattice (Breneman & Wiberg 1990)
            Connolly // nested spherical shells (Merz-Kollman)
        };
        Grid _grid = Grid::None;

        // CHELPG. Breneman & Wiberg (1990) defaults, converted to Bohr at use.
        double _grid_spacing = 0.3;   // Angstrom
        double _grid_headspace = 2.8; // Angstrom beyond the vdW surface

        // Connolly. Merz-Kollman conventional shells; rotationally symmetric,
        // unlike the CHELPG lattice, so fitted charges do not depend on the
        // molecule's orientation.
        std::vector<double> _shell_scales = {1.4, 1.6, 1.8, 2.0};
        int _points_per_shell = 200;

        // Multiplies the tabulated vdW radius, mirroring
        // OptionsSolvation::_cavity_scale. Applies to both grid kinds.
        double _radius_scale = 1.0;

        // RESP: add the Bayly hyperbolic restraint to the charge fit. Off by
        // default, so `grid chelpg` / `grid connolly` alone stay the plain
        // least-squares fit and existing inputs are unaffected.
        bool _resp = false;
        double _resp_strength = 0.0005;  // a, atomic units (Bayly stage 1)
        double _resp_tightness = 0.1;    // b, atomic units
        bool _resp_exempt_hydrogen = true;
        // Groups of 0-based atom indices constrained to share one charge. The
        // parser converts from the 1-based indices the input uses.
        std::vector<std::vector<std::size_t>> _resp_equivalence;

        // Under PCM, add the reaction field sum_i q_i / |r - s_i| to the fitted
        // potential. Two different, both-legitimate quantities:
        //
        //   false (default) -- the SOLUTE potential of the solvent-polarized
        //     density. This is what force-field charge derivation wants: the
        //     AMBER/RESP convention fits the polarized solute WITHOUT the
        //     continuum, because the MD solvent supplies it explicitly.
        //   true -- the TOTAL in-solvent potential, for comparing against
        //     another code's in-solvent numbers or continuum interaction
        //     energies.
        //
        // Default false preserves both the existing numbers and the more common
        // use. Ignored without PCM, where there is no reaction field to add.
        bool _include_reaction_field = false;

        bool wants_grid() const noexcept { return _grid != Grid::None; }
    };

    struct OptionsBSSE
    {
        bool _enabled = false;
        // One entry per fragment; each holds the 0-based atom indices of that
        // fragment (parser converts from the 1-based input indices). Exactly two
        // fragments are supported (dimer counterpoise).
        std::vector<std::vector<int>> _fragments;
        // Optional per-fragment charge / multiplicity for the monomer sub-calcs.
        // Empty => 0 / 1 for every fragment. When non-empty, length must equal
        // the number of fragments (validated in the parser).
        std::vector<int> _charges;
        std::vector<int> _multiplicities;
        // Optional per-fragment frozen-core counts (`frozen a b`). The dimer
        // freezes a + b, which must equal mp2_frozen; each monomer, ghosted or
        // not, freezes its own. Empty => no frozen core.
        std::vector<int> _frozen;
    };

    struct OptionsIntegral
    {
        double _tol_eri = 1E-10;                       // ERI tolerance for Schwarz screening
        // Default to Auto. The fused Fock loop runs the block-kernel chain
        // (closed forms for total L <= 3, then the Rys2D and HGP blocks;
        // integrals/auto_block_eri.h), and per-component work takes the
        // per-(L_AB, L_CD) engine table (kAutoEngine, rys.cpp). Gradients run
        // the derivative chain (integrals/auto_deriv_block_eri.h). Set
        // `engine os/rys/hgp` explicitly to override.
        IntegralMethod _engine = IntegralMethod::Auto; // Integral Engine
    };

    struct OptionsDFT
    {
        DFTGridQuality _grid = DFTGridQuality::Fine;
        // 0 preserves preset pruning. A supported Lebedev size uses that
        // many points on EVERY radial shell, without light-atom reduction.
        // Radial quadrature and Becke partitioning are unchanged.
        int _grid_angular_points = 0;
        // 0 preserves the element/quality radial-table count. A positive value
        // fixes one radial shell count for every atom, for controlled radial
        // convergence studies; it never changes during SCF or displacements.
        int _grid_radial_points = 0;
        // Versioned angular schedule. The default with `fine` is the only
        // setting whose gradient orientation noise passes the default tier
        // (docs/DFT_DEFAULT_GRID_SCOPE.md); `legacy` stays selectable by name.
        std::string _grid_policy = "pyscf-nwchem-2.13";
        XCExchangeFunctional _exchange = XCExchangeFunctional::PBE;
        XCCorrelationFunctional _correlation = XCCorrelationFunctional::PBE;
        int _exchange_id = 0;    // 0 => resolve from _exchange through libxc
        int _correlation_id = 0; // 0 => resolve from _correlation through libxc
        int _lr_nstates = 5;
        int _lr_root = 0; // 0 => report all solved roots; otherwise select 1-based root index
        LinearResponseMethod _lr_method = LinearResponseMethod::Casida;
        LinearResponseSpin _lr_spin = LinearResponseSpin::Auto;
        bool _use_sao_blocking = true;
        bool _print_grid_summary = true;
        bool _save_checkpoint = false;
        // Grimme D3: none, d3bj, d3zero, d3bj-atm or d3zero-atm (src/dft/dispersion.cpp).
        std::string _dispersion = "none";
        // simple-dftd3 parameter-set name; empty derives it from the functional.
        std::string _dispersion_functional;
    };

    // User-controllable knobs for the polarizable continuum model. Currently
    // only C-PCM is implemented (see src/solvation/pcm.cpp); the model field
    // is kept as an enum so additional flavours (IEF-PCM, SS(V)PE) can be
    // dropped in without breaking the input format.
    //
    //   _model                    — None disables solvation entirely.
    //   _solvent                  — Optional named solvent (sets _dielectric
    //                               from a built-in table in src/io/io.cpp);
    //                               left empty when the user passes a raw
    //                               dielectric instead.
    //   _dielectric               — eps_r of the continuum. Default 1.0
    //                               (vacuum) means f(eps) = 0 and PCM is
    //                               effectively off even when _model = PCM.
    //   _cavity_scale             — Multiplier on each atom's vdW radius
    //                               when forming the cavity sphere. 1.2 is
    //                               the standard Bondi-radius PCM choice.
    //   _surface_points_per_atom  — Lebedev points per atomic sphere before
    //                               SWIG pruning (302 matches PySCF's default
    //                               lebedev_order 29).
    struct OptionsSolvation
    {
        SolvationModel _model = SolvationModel::None;
        std::string _solvent = "";
        double _dielectric = 1.0;
        double _cavity_scale = 1.2;
        int _surface_points_per_atom = 302;
    };

    // Optional symmetry-aware orbital selection metadata for active-space setup.
    // The parser accepts repeated "irrep count" pairs and stores them in the
    // order written by the input file.
    struct IrrepCount
    {
        std::string irrep;
        int count = 0;
    };

    // ── Active space specification (CASSCF / RASSCF) ─────────────────────────
    struct OptionsActiveSpace
    {
        // SA weights and symmetry filtering (24-byte heap types first)
        std::vector<double> weights; // SA weights (length nroots); empty → equal weights

        // Symmetry filtering: target CI state irrep (e.g. "A1", "B1g").
        // Empty string → use the totally-symmetric irrep of the detected point group.
        std::string target_irrep = "";

        // FCIDUMP export. When non-empty, the driver writes the MO-basis
        // one- and two-electron integrals (plus nuclear repulsion and, when
        // symmetry is available, per-orbital ORBSYM labels) to this path in the
        // standard MOLPRO FCIDUMP format so the Hamiltonian can be handed to an
        // external FCI/DMRG/selected-CI solver. Empty → no dump.
        std::string fcidump_path = "";

        // Optional symmetry-aware MO selection. If present, the parser records
        // explicit irrep quotas for the core and active blocks, and an optional
        // full MO permutation can override the automatic picker.
        std::vector<IrrepCount> core_irrep_counts;
        std::vector<IrrepCount> active_irrep_counts;
        std::vector<int> mo_permutation; // Full MO permutation as entered; selector normalizes 0- or 1-based input

        // MCSCF convergence tolerances
        double tol_mcscf_energy = 1e-8;
        double tol_mcscf_grad = 1e-5;

        // MCSCF orbital trust region. mcscf_max_rot caps the largest
        // element of κ in each macro step (default 0.20). The Frobenius
        // norm cap is held at 4× this value. Larger values let the
        // optimizer take larger core-active rotations and may reach
        // deeper SA basins; smaller values are more conservative.
        double mcscf_max_rot = 0.20;

        // CASSCF / SA-CASSCF
        int nactele = 0; // number of active electrons
        int nactorb = 0; // number of active orbitals
        int nroots = 1;  // number of CI roots for state averaging (1 = single-state)

        // RASSCF extensions (ignored for plain CASSCF)
        int nras1 = 0;     // RAS1 orbital count (high-occ. restricted space)
        int nras2 = 0;     // RAS2 orbital count (full CAS subspace)
        int nras3 = 0;     // RAS3 orbital count (low-virt. restricted space)
        int max_holes = 2; // max electrons removed from RAS1
        int max_elec = 2;  // max electrons added to RAS3

        // MCSCF iteration limits
        unsigned int mcscf_max_iter = 100;
        unsigned int mcscf_micro_per_macro = 4;
        unsigned int ci_max_dim = 10000; // abort if CI space exceeds this

        bool mcscf_debug_numeric_newton = false; // debug-only numeric Newton fallback
        bool mcscf_debug_commutator_rhs = false; // debug-only approximate commutator-only CI-response RHS

        // Opt-in CIAH-style uphill step acceptance for SA-CASSCF basin escape.
        // When false (default), the candidate selector is strictly monotone on
        // (energy, merit, gradient) and convergence is gated on the SA gradient
        // alone — bit-identical to historical behavior. When true, the selector
        // additionally accepts trial steps whose quadratic model predicts a
        // downhill move (model-trust filter), and convergence additionally
        // requires the maximum per-root orbital gradient to be small. Useful
        // for cases where the SA-weighted gradient vanishes while individual
        // roots are still far from stationary; the uphill-enabled SAD-start
        // validation case is tracked in vault/Status/Completion.md.
        bool mcscf_accept_uphill = false;
        // When mcscf_accept_uphill is on, this caps the largest uphill ΔE
        // (Hartree) the model-trust filter will tolerate per macro step.
        double mcscf_uphill_max_eh = 5e-3;
    };

    // FCIQMC sampling parameters.
    //
    // Every one of these changes the answer, so every one must be reachable from
    // an input file -- a keyword the parser accepts but ignores is worse than one
    // it rejects. Defaults are the values validated on the toy fixture; see
    // docs/FCIQMC_POPULATION_CONTROL.md for what each trades.
    struct OptionsFCIQMC
    {
        double target_walkers = 10000.0;   // population the shift steers toward
        double timestep = 0.001;           // dt; must stay well under the stability bound
        double shift_damping = 0.3;        // zeta -- stability of the shift feedback
        double shift_restoring = 0.05;     // xi  -- restoring force toward the target
        int shift_interval = 5;            // iterations between shift updates
        double walker_granularity = 1.0;   // spawn discretization; 0 disables
        double initiator_threshold = 0.0;  // n_add; 0 disables the initiator
        int equilibration_steps = 2000;    // discarded before averaging
        int sampling_steps = 8000;         // averaged
        int spawn_attempts = 1;            // draws per occupied determinant per iteration

        // Emit the opt-in scaling ledger.  This changes neither the stochastic
        // evolution nor the estimator; it only records work and wall-time
        // counters around the existing fixed-order propagation phases.
        bool profile = false;
        bool sample_low_weight_parents = false;

        // The seed is USER-VISIBLE on purpose. The reproducibility contract --
        // same seed reproduces the trajectory bitwise -- is worthless if the seed
        // cannot be set and is not recorded in the output.
        unsigned long long seed = 20250901ULL;
    };

    // MP2 options. Mirrors PySCF's mp.MP2Base attributes (frozen, level_shift,
    // max_cycle, conv_tol, conv_tol_normt, diis_space, with_t2). Defaults match
    // PySCF so behavior is unchanged when none of the keywords are supplied.
    struct OptionsMP2
    {
        // Frozen orbitals. Empty list means "no frozen orbitals". A list of
        // length 1 with a non-negative value is treated as the PySCF "freeze
        // the lowest N orbitals" shortcut. Otherwise it is a list of explicit
        // 0-based MO indices to freeze (alpha-channel indices for UMP2; the
        // same set is applied to both spin channels, matching PySCF when a
        // flat list is given).
        std::vector<int> frozen;

        double level_shift = 0.0;       // virtual-orbital level shift in iterative MP2
        double conv_tol = 1e-7;         // |ΔE| threshold for iterative MP2
        double conv_tol_normt = 1e-5;   // ‖ΔT2‖ threshold for iterative MP2
        int max_cycle = 50;             // maximum iterative MP2 cycles
        int diis_space = 6;             // DIIS subspace size for iterative MP2
        bool with_t2 = true;            // store T2 amplitudes (gradient/RDM consumers need them)
        bool compact_t2_storage = false; // DH-only exact pair-packed canonical T2 owner

        // Optional RI-MP2 front-end. When use_ri is true, the MP2 builder will
        // source its auxiliary basis from ri_basis_name/ri_basis_path instead of
        // the conventional AO ERI tensor once the RI path is wired through.
        bool use_ri = false;
        std::string ri_basis_name = "";
        std::string ri_basis_path = get_basis_path();
        double ri_lindep = 1e-7;        // PySCF-style drop threshold for near-dependent aux modes
    };

    struct OptionsOutput
    {
        Verbosity _verbosity = Verbosity::Minimal; // Default Verbosity is Minimal

        bool _print_orbitals = false;    // Print MO energies and coefficients
        bool _print_populations = false; // Print Mulliken populations
        bool _polarizability = false;    // Compute the static SCF polarizability (CPHF)
        bool _raman = false;             // Raman activities in a frequency run (α at every displacement)
        double _laser_wavelength_nm = 0.0; // α(ω) at this wavelength for polarizability/raman (0 = static)
        bool _print_geometry = true;     // Print molecular geometry
        bool _print_basis_info = true;   // Print basis set information
        bool _print_matrices = false;    // Print SCF matrices (S, H, F, etc.)
        bool _write_molden = false;      // Write Molden format file
        bool _write_cube = false;        // Write cube files for orbitals

        // Automatic setter
        void set_output_options(Verbosity verbosity)
        {
            switch (verbosity)
            {
            case Verbosity::Silent:
            {
                _print_orbitals = false;
                _print_populations = false;
                _print_geometry = false;
                _print_basis_info = false;
                _print_matrices = false;
                _write_molden = false;
                _write_cube = false;
                break;
            }
            case Verbosity::Minimal:
            {
                _print_orbitals = false;
                _print_populations = false;
                _print_geometry = true;
                _print_basis_info = true;
                _print_matrices = false;
                _write_molden = false;
                _write_cube = false;
                break;
            }
            case Verbosity::Normal:
            {
                _print_orbitals = true;
                _print_populations = false;
                _print_geometry = true;
                _print_basis_info = true;
                _print_matrices = false;
                _write_molden = false;
                _write_cube = false;
                break;
            }
            case Verbosity::Verbose:
            {
                _print_orbitals = true;
                _print_populations = true;
                _print_geometry = true;
                _print_basis_info = true;
                _print_matrices = false;
                _write_molden = false;
                _write_cube = false;
                break;
            }

            case Verbosity::Debug:
            {
                _print_orbitals = true;
                _print_populations = true;
                _print_geometry = true;
                _print_basis_info = true;
                _print_matrices = true;
                _write_molden = false;
                _write_cube = false;
                break;
            }
            }
        }
    };

    struct PrimitivePair
    {
        double alpha;           // exponent of primitive on A
        double beta;            // exponent of primitive on B
        double zeta;            // alpha + beta
        double inv_zeta;        // 1 / (alpha + beta)
        double prefactor;       // (pi/zeta)^1.5 * exp(-alpha*beta/zeta * R^2)
        double coeff_product;   // c_i * c_j * N_i * N_j
        Eigen::Vector3d center; // Gaussian product center P
        Eigen::Vector3d pA;     // P - A
        Eigen::Vector3d pB;     // P - B
    };

    struct ShellPair
    {
        const ContractedView &A; // Shell A
        const ContractedView &B; // Shell B

        Eigen::Vector3d R; // R_AB = A - B
        double R2;         // |R_AB|^2
        double Rnorm;      // |R_AB|
        double screening;  // Schwarz screening

        std::vector<PrimitivePair> primitive_pairs;

        // One primitive-pair loop for every ShellPair: the shell-level
        // prototype, scaled by this pair's component norms.
        explicit ShellPair(const ContractedView &sA, const ContractedView &sB)
            : ShellPair(sA, sB,
                        ShellPair(sA, sB, std::abs(sA._component_norm * sB._component_norm), true),
                        false)
        {
        }

        // Build a component-norm-free shell-level prototype for (sA, sB),
        // keeping all primitive pairs that could survive for any component pair
        // whose product of _component_norm <= max_comp_norm_product.
        static ShellPair build_shell_prototype(
            const ContractedView &sA,
            const ContractedView &sB,
            double max_comp_norm_product)
        {
            ShellPair proto(sA, sB, max_comp_norm_product, /*prototype_tag=*/true);
            return proto;
        }

        // Instantiate an AO-level ShellPair from a shell-level prototype
        // without recomputing exp, sqrt, inv_zeta, center, pA, or pB.
        static ShellPair from_prototype(
            const ShellPair &proto,
            const ContractedView &sA,
            const ContractedView &sB,
            bool unit_max_norm = false)
        {
            ShellPair sp(sA, sB, proto, unit_max_norm);
            return sp;
        }

    private:
        ShellPair(const ContractedView &sA, const ContractedView &sB,
                  double max_comp_norm_product, bool)
            : A(sA), B(sB), R(A._shell->_center - B._shell->_center),
              R2(R.squaredNorm()), Rnorm(std::sqrt(R2)), screening(0.0)
        {
            const std::size_t nA = A._shell->nprimitives();
            const std::size_t nB = B._shell->nprimitives();
            primitive_pairs.reserve(nA * nB);

            const double cutoff = (max_comp_norm_product > 1.0)
                                      ? (1e-24 / max_comp_norm_product)
                                      : 1e-24;
            for (std::size_t i = 0; i < nA; ++i)
            {
                const double alpha = A._shell->_primitives[i];
                const double cA = A._shell->_coefficients[i];
                for (std::size_t j = 0; j < nB; ++j)
                {
                    const double beta = B._shell->_primitives[j];
                    const double zeta = alpha + beta;
                    const double inv_zeta = 1.0 / zeta;
                    const double alpha_beta_over_zeta = alpha * beta * inv_zeta;

                    PrimitivePair pp;
                    pp.alpha = alpha;
                    pp.beta = beta;
                    pp.zeta = zeta;
                    pp.inv_zeta = inv_zeta;
                    // Left to right as the pre-prototype constructor did, so with
                    // the component norms applied below every pair rounds as before.
                    pp.coeff_product = cA * B._shell->_coefficients[j] * A._shell->_normalizations[i] *
                                       B._shell->_normalizations[j];
                    const double pi_inv_zeta = std::numbers::pi * inv_zeta;
                    pp.prefactor = pi_inv_zeta * std::sqrt(pi_inv_zeta) * std::exp(-alpha_beta_over_zeta * R2);

                    // Drop primitive pairs whose overlap prefactor has underflowed:
                    // tight primitives on distant atoms (exp(-alpha beta R^2 / zeta)
                    // ~e^-55). They contribute nothing at double precision and were
                    // ~19 % of ERI primitive quartets on water clusters
                    // (docs/ERI_SHELL_QUARTET_FOCK_BUILD.md, P1). The prototype keeps
                    // every pair that survives for some component pair; the AO pair
                    // applies the exact 1e-24 cutoff below.
                    // ponytail: fixed absolute cutoff, independent of tol_eri.
                    if (std::abs(pp.coeff_product * pp.prefactor) < cutoff)
                        continue;

                    pp.center = (alpha * A._shell->_center + beta * B._shell->_center) * inv_zeta;
                    pp.pA = pp.center - A._shell->_center;
                    pp.pB = pp.center - B._shell->_center;
                    primitive_pairs.emplace_back(pp);
                }
            }
        }

        ShellPair(const ContractedView &sA, const ContractedView &sB,
                  const ShellPair &proto, bool unit_max_norm)
            : A(sA), B(sB), R(proto.R), R2(proto.R2), Rnorm(proto.Rnorm), screening(0.0)
        {
            if (unit_max_norm && sA._component_norm == 1.0 && sB._component_norm == 1.0)
            {
                primitive_pairs = proto.primitive_pairs;
                return;
            }
            constexpr double kNegligiblePrimitivePair = 1e-24;
            primitive_pairs.reserve(proto.primitive_pairs.size());
            for (PrimitivePair pp : proto.primitive_pairs)
            {
                pp.coeff_product = pp.coeff_product * sA._component_norm * sB._component_norm;
                if (std::abs(pp.coeff_product * pp.prefactor) < kNegligiblePrimitivePair)
                    continue;
                primitive_pairs.emplace_back(pp);
            }
        }
    };

    struct SpinChannel
    {
        Eigen::MatrixXd density;
        Eigen::MatrixXd fock;
        Eigen::VectorXd mo_energies;
        Eigen::MatrixXd mo_coefficients;
        std::vector<std::string> mo_symmetry; // irrep labels (empty when symmetry is off)
    };

    // What a stored density was built for. A density carries over to another
    // geometry only when all of this matches (SCF::move_to_geometry); its size
    // alone does not tell a different basis of equal size or spin state apart.
    // ponytail: the frame is not recorded; no caller reuses a density across a
    // reorientation (the post-optimization symmetry SCF starts fresh).
    struct DensityProvenance
    {
        std::string basis_name;
        BasisType basis_type = BasisType::Cartesian;
        std::size_t nbasis = 0;
        int n_electrons = 0;
        unsigned int multiplicity = 0;
        bool unrestricted = false;

        bool operator==(const DensityProvenance &) const = default;
    };

    // What a reused cache (_eri, the RI caches) was built for. Stored with the
    // cache when it is built and compared where it is reused: any difference
    // means a rebuild (docs/CALCULATION_STATE_OWNERSHIP.md).
    // Fields a cache does not depend on stay at their defaults on both sides.
    struct CacheKey
    {
        Eigen::MatrixXd coordinates; // _molecule._standard, Bohr
        std::string basis_name;      // orbital basis (its ECPs come with it)
        BasisType basis_type = BasisType::Cartesian;
        std::size_t nbasis = 0; // working size
        // _eri only
        IntegralMethod engine = IntegralMethod::ObaraSaika;
        double tol_eri = 0.0;
        bool integral_symmetry = false;
        // RI only
        std::string aux_basis; // path/name of the auxiliary basis file
        double ri_lindep = 0.0;

        bool operator==(const CacheKey &o) const
        {
            return coordinates.rows() == o.coordinates.rows() && coordinates.cols() == o.coordinates.cols() &&
                   (coordinates.size() == 0 || coordinates == o.coordinates) && basis_name == o.basis_name &&
                   basis_type == o.basis_type && nbasis == o.nbasis && engine == o.engine &&
                   tol_eri == o.tol_eri && integral_symmetry == o.integral_symmetry &&
                   aux_basis == o.aux_basis && ri_lindep == o.ri_lindep;
        }
    };

    struct DataSCF
    {
        SpinChannel alpha;
        SpinChannel beta;

        bool is_uhf = false;
        bool is_init = false;
        DensityProvenance provenance; // set with the arrays by Calculator::initialize and SCF::move_to_geometry

        // Allow {} initialization
        DataSCF() = default;

        // Constructor
        explicit DataSCF(bool uhf)
            : is_uhf(uhf), is_init(false)
        {
            // Alpha channel always exists
            alpha.density = Eigen::MatrixXd{};
            alpha.fock = Eigen::MatrixXd{};
            alpha.mo_energies = Eigen::VectorXd{};
            alpha.mo_coefficients = Eigen::MatrixXd{};

            // Beta channel only meaningful for UHF
            if (is_uhf)
            {
                beta.density = Eigen::MatrixXd{};
                beta.fock = Eigen::MatrixXd{};
                beta.mo_energies = Eigen::VectorXd{};
                beta.mo_coefficients = Eigen::MatrixXd{};
            }
        }

        // Initialize the arrays
        void initialize(std::size_t nbasis)
        {
            alpha.density = Eigen::MatrixXd::Zero(nbasis, nbasis);
            alpha.fock = Eigen::MatrixXd::Zero(nbasis, nbasis);
            alpha.mo_energies = Eigen::VectorXd::Zero(nbasis);
            alpha.mo_coefficients = Eigen::MatrixXd::Zero(nbasis, nbasis);

            if (is_uhf)
            {
                beta.density = Eigen::MatrixXd::Zero(nbasis, nbasis);
                beta.fock = Eigen::MatrixXd::Zero(nbasis, nbasis);
                beta.mo_energies = Eigen::VectorXd::Zero(nbasis);
                beta.mo_coefficients = Eigen::MatrixXd::Zero(nbasis, nbasis);
            }

            is_init = true;
        }
    };

    struct InfoSCF
    {
        double _energy = 0;            // SCF Energy in Hartree
        double _delta_energy = 0;      // Difference in SCF energy
        double _delta_density_max = 0; // Difference in Max SCF Density
        double _delta_density_rms = 0; // Difference in RMS SCF Density
        bool _is_converged = false;    // Is convergence signalled
        DataSCF _scf;                  // SCF Data for current step
    };

    // ── DIIS working state for one spin channel ───────────────────────────────
    //
    // Implements Pulay's DIIS for SCF convergence acceleration.
    //
    // At each iteration, the caller supplies:
    //   F  — current Fock matrix (AO basis)
    //   e  — error matrix = X^T (F*P*S - S*P*F) X  (orthonormal basis)
    //        where X = S^{-1/2} is the orthogonalizer.
    //
    // Once at least 2 vectors are stored, extrapolate() returns a new Fock
    // matrix as a linear combination of the stored Fock matrices chosen to
    // minimise the DIIS error norm subject to sum(c_i)=1.
    struct DIISState
    {
        std::deque<Eigen::MatrixXd> fock_history;  // stored F matrices (AO basis)
        std::deque<Eigen::MatrixXd> error_history; // stored error matrices (orthonormal)
        std::size_t max_vecs = 8;                  // maximum subspace size

        // Append a new (F, e) pair, evicting the oldest if at capacity.
        void push(const Eigen::MatrixXd &F, const Eigen::MatrixXd &e)
        {
            fock_history.push_back(F);
            error_history.push_back(e);
            if (fock_history.size() > max_vecs)
            {
                fock_history.pop_front();
                error_history.pop_front();
            }
        }

        std::size_t size() const noexcept
        {
            return fock_history.size();
        }

        bool ready() const noexcept
        {
            return size() >= 2;
        }

        // Build the augmented B matrix and solve for DIIS coefficients, then
        // return the extrapolated Fock matrix.  Requires ready() == true.
        Eigen::MatrixXd extrapolate() const
        {
            const std::size_t m = size();

            // Solve the augmented DIIS system with the shared conditioning guard.
            // The Gram block G_{ij} = <e_i, e_j> is bordered with the Lagrange
            // row/column for sum(c)=1; ill-conditioned subspaces drop oldest
            // vectors before solving (those get coefficient 0 below).
            std::vector<const Eigen::MatrixXd *> errors(m);
            for (std::size_t i = 0; i < m; ++i)
                errors[i] = &error_history[i];
            const Eigen::VectorXd c = solve_diis_coefficients(errors);

            Eigen::MatrixXd F_extrap = Eigen::MatrixXd::Zero(fock_history[0].rows(),
                                                             fock_history[0].cols());
            for (std::size_t i = 0; i < m; ++i)
                F_extrap += c(static_cast<Eigen::Index>(i)) * fock_history[i];

            return F_extrap;
        }

        // Return the DIIS error norm (RMS of the most recent error matrix).
        double error_norm() const
        {
            if (error_history.empty())
                return 0.0;
            const auto &e = error_history.back();
            return std::sqrt(e.squaredNorm() / static_cast<double>(e.size()));
        }

        void clear() noexcept
        {
            fock_history.clear();
            error_history.clear();
        }
    };

    // Combined-spin DIIS for UHF.  Alpha and beta Fock matrices are coupled
    // through the shared Coulomb term, so they MUST be extrapolated with a single
    // set of coefficients.  This stores the (Fa, Fb) pair per iteration and builds
    // one B matrix from the stacked error e = [e_a; e_b]:
    //   B_{ij} = Tr(e_a,i^T e_a,j) + Tr(e_b,i^T e_b,j).
    // Extrapolating each spin separately (two independent DIISState objects)
    // produces a mutually inconsistent (Fa, Fb) pair and can stall convergence.
    struct UHFDIISState
    {
        std::deque<Eigen::MatrixXd> fock_a_history;
        std::deque<Eigen::MatrixXd> fock_b_history;
        std::deque<Eigen::MatrixXd> error_a_history;
        std::deque<Eigen::MatrixXd> error_b_history;
        std::size_t max_vecs = 8;

        void push(const Eigen::MatrixXd &Fa, const Eigen::MatrixXd &Fb,
                  const Eigen::MatrixXd &ea, const Eigen::MatrixXd &eb)
        {
            fock_a_history.push_back(Fa);
            fock_b_history.push_back(Fb);
            error_a_history.push_back(ea);
            error_b_history.push_back(eb);
            if (fock_a_history.size() > max_vecs)
            {
                fock_a_history.pop_front();
                fock_b_history.pop_front();
                error_a_history.pop_front();
                error_b_history.pop_front();
            }
        }

        std::size_t size() const noexcept { return fock_a_history.size(); }
        bool ready() const noexcept { return size() >= 2; }

        // Solve the augmented DIIS system for one shared coefficient vector and
        // return the extrapolated (Fa, Fb) pair.  Requires ready() == true.
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> extrapolate() const
        {
            const std::size_t m = size();

            // The UHF Gram element is the spin-summed overlap
            //   G_{ij} = <e_a,i, e_a,j> + <e_b,i, e_b,j>,
            // which is exactly <[e_a;e_b]_i, [e_a;e_b]_j>. Stack each iteration's
            // alpha/beta error matrices into one combined matrix and reuse the
            // shared conditioning-guarded solve. (Stacking column-wise keeps the
            // element-wise dot product the helper computes equal to the sum.)
            std::vector<Eigen::MatrixXd> stacked(m);
            std::vector<const Eigen::MatrixXd *> errors(m);
            for (std::size_t i = 0; i < m; ++i)
            {
                const auto &ea = error_a_history[i];
                const auto &eb = error_b_history[i];
                Eigen::MatrixXd s(ea.rows(), ea.cols() + eb.cols());
                s.leftCols(ea.cols()) = ea;
                s.rightCols(eb.cols()) = eb;
                stacked[i] = std::move(s);
                errors[i] = &stacked[i];
            }
            const Eigen::VectorXd c = solve_diis_coefficients(errors);

            Eigen::MatrixXd Fa = Eigen::MatrixXd::Zero(fock_a_history[0].rows(), fock_a_history[0].cols());
            Eigen::MatrixXd Fb = Eigen::MatrixXd::Zero(fock_b_history[0].rows(), fock_b_history[0].cols());
            for (std::size_t i = 0; i < m; ++i)
            {
                Fa += c(i) * fock_a_history[i];
                Fb += c(i) * fock_b_history[i];
            }
            return {std::move(Fa), std::move(Fb)};
        }

        // Combined RMS error of the most recent (e_a, e_b) pair.
        double error_norm() const
        {
            if (error_a_history.empty())
                return 0.0;
            const auto &ea = error_a_history.back();
            const auto &eb = error_b_history.back();
            const double sq = ea.squaredNorm() + eb.squaredNorm();
            const double n = static_cast<double>(ea.size() + eb.size());
            return std::sqrt(sq / n);
        }

        void clear() noexcept
        {
            fock_a_history.clear();
            fock_b_history.clear();
            error_a_history.clear();
            error_b_history.clear();
        }
    };

    struct SignedAOSymOp
    {
        std::vector<int> ao_map;     // mu -> nu under the symmetry operation
        std::vector<int8_t> ao_sign; // phase of the mapped Cartesian AO (+1 / -1)
    };

    // ── Full point-group AO operation matrices (full-symmetry ERI reduction) ──────
    // Defined here (not in symmetry/group_operations.h) so Calculator can hold a
    // GroupOperations by value without a circular include. group_operations.h only
    // declares build_group_operations(); see docs/FULL_SYMMETRY_ERI_DESIGN.md.
    // Namespaced HartreeFock::Symmetry to keep the existing public type names.
    //
    // Unlike the D2h-only SignedAOSymOp (a monomial map: one AO → one AO with a ±1
    // phase), O_R is a dense nb×nb matrix and so represents general operations
    // (C3, C4, σ_d, S4, …) that the monomial scheme cannot.
    namespace Symmetry
    {
        struct GroupOperation
        {
            std::string label; // e.g. "E", "C3", "sigma_v", "S4", "i"
            // O_R [nb×nb], dense AO representation of the operation. Metric-orthogonal
            // (O_Rᵀ S O_R = S); plain-orthogonal (O_Rᵀ O_R = I) only when the basis is
            // orthonormal — true for Cartesian s,p and for ALL spherical-harmonic
            // shells, but NOT for Cartesian d and higher (those are a non-orthonormal,
            // reducible set). In spherical mode the physical AO representation is the
            // metric-correct O_R = S_sph⁻¹ (C S_cart O_cart Cᵀ), so it is again only
            // metric-orthogonal in the general case. See docs/FULL_SYMMETRY_ERI_DESIGN.md
            // §3.1/§4 and the covariant-vs-contravariant note in scf.cpp.
            Eigen::MatrixXd matrix;

            // Shell permutation induced by R: shell_perm[s] = t means shell s maps
            // onto shell t (its atom maps under the nuclear permutation; the k-th
            // shell of angular type L at the source atom maps to the k-th such shell
            // at the image atom). Exact even though the within-shell mixing in
            // `matrix` is dense. The shell-quartet petite list (os_symm/rys_symm)
            // uses it to pick orbit representatives. Indexed by Basis::_shells pos.
            std::vector<int> shell_perm;

            // ── Monomial fast path (Item A, docs/FULL_SYMMETRY_PERF_SCOPE.md) ────────
            // Many O_R are MONOMIAL: each AO maps to exactly one AO with a ±1 phase
            // (true for the D2h-subgroup operations on s,p shells; false for C3/C4/S4/
            // σ_d and for any operation acting on Cartesian d⁺). When monomial, the
            // symmetrization term O_Rᵀ M O_R is a row/column permute-with-signs, doable
            // in O(nb²) instead of the dense O(nb³) matmul — see symmetrize_matrix.
            // Classified once at build time (classify_monomial in group_operations.cpp).
            // mono_map[mu] = nu, mono_sign[mu] = ±1 such that O_R(nu,mu) = sign, all
            // other entries of column mu zero. Only valid when is_monomial; `matrix` is
            // always populated and remains the source of truth (the monomial form is a
            // derived accelerator, verified == matrix at build time).
            bool is_monomial = false;
            std::vector<int> mono_map;      // column mu -> the single nonzero row nu
            std::vector<int8_t> mono_sign;  // sign of that nonzero entry (+1 / -1)
        };

        struct GroupOperations
        {
            std::vector<GroupOperation> operations; // includes identity at [0]
            std::string point_group;                // Mulliken name of the full group
            int order = 0;                          // |G| == operations.size()
            bool valid = false;                     // false ⇒ symmetry off / C1 / linear
        };
    } // namespace Symmetry

    struct MultipoleMatrices
    {
        std::array<Eigen::MatrixXd, 3> dipole;
        std::array<Eigen::MatrixXd, 6> quadrupole;
    };

    struct MultipoleMoments
    {
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();

        Eigen::Vector3d electronic_dipole = Eigen::Vector3d::Zero();
        Eigen::Vector3d nuclear_dipole = Eigen::Vector3d::Zero();
        Eigen::Vector3d total_dipole = Eigen::Vector3d::Zero();

        Eigen::Matrix3d electronic_quadrupole = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d nuclear_quadrupole = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d total_quadrupole = Eigen::Matrix3d::Zero();
    };

    struct Calculator
    {
        OptionsSCF _scf;
        OptionsBasis _basis;
        OptionsGeometry _geometry;
        OptionsIntegral _integral;
        OptionsDFT _dft;
        OptionsSolvation _solvation;
        OptionsBSSE _bsse;
        OptionsESP _esp;
        OptionsOutput _output;
        InfoSCF _info;
        Molecule _molecule;
        Basis _shells;

        // What a run publishes for its current geometry: the log and the results
        // JSON read these. SCF::move_to_geometry clears them, so a displaced or
        // failed run cannot publish the previous geometry's values
        // (docs/CALCULATION_STATE_OWNERSHIP.md).
        struct Results
        {
            double total_energy = 0.0;            // SCF total (SCF + nuclear repulsion)
            double dispersion_energy = 0.0;       // D3/D4 energy, included in total_energy (0 when off)
            double solvation_energy = 0.0;        // PCM solvation energy, included in total_energy (0 when off)
            double correlation_energy = 0.0;      // post-HF correlation energy (0 if not computed)
            double correlated_total_energy = 0.0; // when post-HF augments the SCF reference
            bool have_correlated_total_energy = false;

            Eigen::MatrixXd gradient; // natoms×3, Ha/Bohr

            // Hessian / frequency analysis
            Eigen::MatrixXd hessian;                       // 3N×3N Cartesian Hessian, Ha/Bohr²
            Eigen::VectorXd frequencies;                   // n_vib vibrational frequencies in cm⁻¹
            Eigen::MatrixXd normal_modes;                  // 3N × n_vib mass-unweighted normal modes
            Eigen::VectorXd ir_intensities;                // n_vib, km/mol (empty when not computed)
            Eigen::VectorXd raman_activities;              // n_vib, Å⁴/amu (empty unless `raman`)
            Eigen::VectorXd depolarization_ratios;         // n_vib, plane-polarized (empty unless `raman`)
            Eigen::VectorXd raman_cross_sections;          // n_vib, dσ/dΩ in 1e-30 cm²/sr (raman + laser_wavelength)
            std::vector<std::string> vibrational_symmetry; // n_vib Mulliken labels
            double zpe = 0.0;                              // zero-point energy in Ha

            // The reaction path (docs/IRC_SCOPE.md step 2): the TS (direction
            // 0), then each direction's points (+1 forward, −1 backward), with
            // the arc length from the TS in mass-weighted Cartesians
            // (amu^½·Bohr, negative backward); and each direction's minimum.
            struct IrcPoint
            {
                int direction = 0;
                int point = 0;
                double arc = 0.0;
                double energy = 0.0;
                double grad_max = 0.0;
                Eigen::MatrixXd coords; // natoms × 3, Bohr
            };
            std::vector<IrcPoint> irc;
            std::vector<IrcPoint> irc_endpoints;

            MultipoleMoments multipole; // dipole/quadrupole, from the multipole report
            bool have_multipole = false;
            Eigen::VectorXd mulliken_charges;  // natoms, atomic net charges (empty when not computed)
            Eigen::VectorXd lowdin_charges;    // natoms, atomic net charges (empty when not computed)
            Eigen::MatrixXd mayer_bond_orders; // natoms×natoms Mayer bond orders (empty when not computed)
            Eigen::Matrix3d polarizability = Eigen::Matrix3d::Zero(); // static, a.u., when requested
            bool have_polarizability = false;
            // Its rotational invariants, as the log and the results JSON report them.
            double polarizability_isotropic() const { return polarizability.trace() / 3.0; }
            double polarizability_anisotropy() const
            {
                const Eigen::Matrix3d &A = polarizability;
                return std::sqrt(0.5 * ((A(0, 0) - A(1, 1)) * (A(0, 0) - A(1, 1)) +
                                        (A(1, 1) - A(2, 2)) * (A(1, 1) - A(2, 2)) +
                                        (A(2, 2) - A(0, 0)) * (A(2, 2) - A(0, 0)) +
                                        6.0 * (A(0, 1) * A(0, 1) + A(1, 2) * A(1, 2) + A(0, 2) * A(0, 2))));
            }

            // <S^2> of the converged CASSCF/RASSCF state (weighted over roots
            // for SA) and of each root, and of each FCI root.
            double cas_spin_s2 = 0.0;
            bool have_cas_spin_s2 = false;
            Eigen::VectorXd cas_root_spin_s2;
            Eigen::VectorXd fci_root_spin_s2;
            // CASSCF/RASSCF active natural occupations (descending) and, for
            // state averaging, each root's total energy (empty for one root).
            Eigen::VectorXd cas_natural_occupations;
            Eigen::VectorXd cas_root_energies;

            // FCIQMC estimators (docs/FCIQMC_POPULATION_CONTROL.md): the mean,
            // its blocked standard error, and whether blocking reached a
            // plateau (if not, the error is underestimated). The shift is the
            // reported energy; the projected one is absent when it was
            // suppressed (reference too weakly occupied).
            struct Estimate
            {
                double value = 0.0, error = 0.0;
                bool plateau = false;
            };
            std::optional<Estimate> fciqmc_shift, fciqmc_projected;

            // Linear-response (TDDFT) roots, every solved one in ascending
            // order: excitation energy (Ha), oscillator strength, transition
            // dipole (a.u.).
            struct ExcitedState
            {
                double excitation_energy = 0.0, oscillator_strength = 0.0;
                Eigen::Vector3d transition_dipole = Eigen::Vector3d::Zero();
            };
            std::vector<ExcitedState> excited_states;

            // The dipole (a.u.) of the unrelaxed CC 1-RDM (cc_density).
            std::optional<Eigen::Vector3d> cc_dipole;

            // The converged CASSCF/RASSCF densities, for its nuclear gradient:
            // the active 1- and 2-RDM (Gamma(t,u,v,w) pairs with (tu|vw), packed
            // tuvw) and the generalized Fock matrix F(p, q) over the MOs of
            // _cas_mo_coefficients, zero for virtual q. n_act = 0 when absent.
            struct Mcscf
            {
                int n_core = 0, n_act = 0, n_roots = 0;
                Eigen::MatrixXd gamma;
                std::vector<double> Gamma;
                Eigen::MatrixXd generalized_fock;
            } mcscf;

            // A displacement series around a reference (the semi-numerical
            // Hessian, the DFT energy-FD gradient) moves away and reruns the
            // reference, which republishes its energies and gradient. The
            // properties the rerun does not recompute come back from `reference`.
            void keep_properties_from(const Results &reference)
            {
                if (!have_multipole && reference.have_multipole)
                {
                    multipole = reference.multipole;
                    have_multipole = true;
                }
                if (!have_polarizability && reference.have_polarizability)
                {
                    polarizability = reference.polarizability;
                    have_polarizability = true;
                }
            }
        };
        Results _results;

        // CASSCF / RASSCF results
        OptionsActiveSpace _active_space;     // active space specification
        OptionsFCIQMC _fciqmc;                // FCIQMC sampling parameters
        // Converged CASSCF MO coefficients [nb×nb] in the optimization basis:
        // orbital state (the checkpoint restores it as a guess, geometry
        // following starts from it), not a published result.
        Eigen::MatrixXd _cas_mo_coefficients;

        // Natural orbitals of a correlated 1-RDM (cc_density today), in the
        // working AO basis, S-orthonormal, sorted by descending occupation.
        // Written to the checkpoint (version 9) for chkdump --natural.
        Eigen::MatrixXd _natural_orbitals;
        Eigen::VectorXd _natural_occupations;
        std::string _natural_orbital_method; // e.g. "RCCSD unrelaxed"

        // MP2 options and cached results. _mp2 is the input-driven option block.
        // _mp2_result caches the last applied MP2 kernel result (amplitudes,
        // active-orbital masks, spin-resolved correlation energies) so gradient
        // and RDM consumers can reuse it without forcing the older driver-style
        // run_* wrappers.
        OptionsMP2 _mp2;

        // Grouped "last computed MP2 result" state. Written once per kernel run
        // in src/post_hf/mp2.cpp; read by the gradient/RDM reuse paths.
        struct MP2Result
        {
            int nocc = 0;
            int nvir = 0;
            int nocca = 0;
            int noccb = 0;
            int nvira = 0;
            int nvirb = 0;
            std::vector<int> active_mo;        // active (non-frozen) MO indices into the full MO list (RMP2)
            std::vector<int> active_mo_alpha;  // UMP2 alpha active mask
            std::vector<int> active_mo_beta;   // UMP2 beta active mask
            std::vector<double> t2;            // RMP2 T2[i,j,a,b] (row-major), empty if not computed
            double e_corr_ss = 0.0;            // same-spin correlation energy
            double e_corr_os = 0.0;            // opposite-spin correlation energy
            bool converged = true;             // iterative MP2 convergence flag (true = canonical or converged)
            int n_iter = 0;                    // iterative MP2 cycles taken (0 for canonical kernel)
        };
        MP2Result _mp2_result;

        Eigen::MatrixXd _overlap; // Overlap matrix S
        Eigen::MatrixXd _hcore;   // Core Hamiltonian H = T + V
        std::vector<double> _eri; // ERI
        CacheKey _eri_key;        // what _eri was built for (eri_cache_key()); compared on reuse

        // RI / density-fitting caches. The auxiliary basis and the 2-center
        // metric live separately from the orbital AO basis so later RI-MP2
        // work can prepare them once and reuse them across transforms.
        std::shared_ptr<AuxBasis> _ri_aux_basis;
        Eigen::MatrixXd _ri_j2c; // raw 2-center Coulomb metric (P|Q)
        Eigen::MatrixXd _ri_j3c; // packed 3-center tensor (AO-pair × aux), in working AO basis
        // Fitted pair factors B = J V^{-1/2} (packed AO pair × fitting mode),
        // built from _ri_j3c by ensure_ri_3c_ready and cleared with it. They do
        // not depend on the density, so the RI-JK Fock build reads them every
        // iteration instead of re-solving (docs/RI_JK_ROUTINE.md step 11).
        Eigen::MatrixXd _ri_pair_factors;
        // The same factors for an attenuated kernel (erf or erfc of ω r12),
        // each fitted in its own attenuated metric, for range-separated
        // exchange (ensure_ri_pair_factors). Cleared with the caches above.
        struct AttenuatedRIFactors
        {
            ERIKernel kernel = ERIKernel::Coulomb;
            double omega = 0.0;
            Eigen::MatrixXd factors;
            // The attenuated metric they were fitted in (the gradient needs V_ω^{-1}).
            std::shared_ptr<Correlation::RI::MetricFactorization> metric;
        };
        std::deque<AttenuatedRIFactors> _ri_pair_factors_attenuated; // deque: references stay valid on push_back
        std::shared_ptr<Correlation::RI::MetricFactorization> _ri_metric_factor;
        // What the RI caches above were built for (ri_cache_key()). The RI
        // ensure_* functions clear and rebuild all of them when it no longer
        // matches (ri_invalidate_if_key_changed in ri_eri.cpp). Single
        // invalidation key for every RI consumer (SCF, MP2, FCI, CASSCF).
        CacheKey _ri_cache_key;

        std::string _checkpoint_path; // Path to checkpoint file (set by driver)

        // Symmetry-adapted orbital (SAO) blocking — populated by build_sao_basis() pre-SCF.
        // When _use_sao_blocking is true, run_rhf/run_uhf use per-irrep block diagonalization.
        Eigen::MatrixXd _sao_transform;                    // U [nb×nb]: AO→SAO unitary
        std::vector<int> _sao_irrep_index;                 // irrep index per SAO column
        std::vector<std::string> _sao_irrep_names;         // Mulliken name per irrep index
        std::vector<int> _sao_block_sizes;                 // n_SAOs per irrep block
        std::vector<int> _sao_block_offsets;               // start offset per block in SAO ordering
        std::vector<SignedAOSymOp> _integral_symmetry_ops; // signed AO permutations used to reduce integral work (D2h-only)

        // Full point-group operation matrices for the direct-SCF full-symmetry ERI
        // reduction (os_symm/rys_symm). Populated by build_group_operations() pre-SCF
        // alongside build_sao_basis. Supersedes _integral_symmetry_ops (full group ⊇
        // D2h) when _use_full_symmetry is true. See docs/FULL_SYMMETRY_ERI_DESIGN.md §8.
        Symmetry::GroupOperations _group_operations;

        // Persisted (orbit-weighted) Cartesian skeleton ERI for the full-symmetry
        // direct Fock (C1, docs/FULL_SYMMETRY_PERF_SCOPE.md). The skeleton is density-
        // INDEPENDENT (geometry/basis/group only), so it is built ONCE before the SCF
        // loop and contracted each iteration via contract_symm_fock_* — turning the
        // _symm path from "rebuild nb⁴ every iteration" into "build once, contract
        // each". Always Cartesian-sized (nbasis_cart⁴), even in spherical mode (the
        // cart→sph transform stays in the per-iteration contraction). Empty ⇒ not
        // persisted (memory gate off / above cap, or symmetry not active) → SCF falls
        // back to the per-iteration build. MUST be cleared on any geometry change
        // (geomopt step, frequency displacement) so a stale-geometry skeleton is never
        // reused — see C1 Step 6.
        std::vector<double> _symm_skeleton_eri;

        // Geometry optimization
        std::vector<GeomConstraint> _constraints; // from %begin_constraints section

        double _nuclear_repulsion = 0;                   // Nuclear Repulsion Energy (Bohr)
        double _ccsd_reference_correlation_energy = 0.0; // CCSD correlation energy cached during CCSDT runs
        double _casscf_rhf_energy = 0.0;                 // RHF reference energy (for ΔE printout)
        double _geomopt_grad_tol = 3e-4;                 // convergence: max |∂E/∂x_i| in Ha/Bohr
        double _hessian_step = 5e-3;                     // finite-difference step in Bohr
        double _imag_follow_step = 0.2;                  // Cartesian displacement along imaginary mode, Bohr

        CalculationType _calculation = CalculationType::SinglePoint; // Default is Single point energy calculation
        PostHF _correlation = PostHF::None;                          // No Post HF corrections
        int _geomopt_max_iter = 50;                                  // maximum geometry steps
        int _geomopt_lbfgs_m = 10;                                   // L-BFGS history size
        OptCoords _opt_coords = OptCoords::Cartesian;                // coordinate system for optimization
        bool _have_ccsd_reference_energy = false;                    // Whether the cached CCSD correlation energy is valid
        bool _use_sao_blocking = false;
        bool _use_integral_symmetry = false;
        bool _use_full_symmetry = false; // full point-group direct-Fock reduction (os_symm/rys_symm)
        bool _is_dft = false;            // set by the parser when a %begin_dft section is present

        double current_total_energy() const noexcept
        {
            return _results.have_correlated_total_energy ? _results.correlated_total_energy : _results.total_energy;
        }

        // True when the input declared a DFT calculation (a %begin_dft section was
        // present). The method is declared by the input, not by which binary ran,
        // so a unified front end (planck-mpi) dispatches on this:
        //   is_dft_run() ? DFT::Driver::run(...) : HartreeFock::Driver::run(...)
        bool is_dft_run() const noexcept { return _is_dft; }

        // Working AO dimension the SCF operates in: the spherical count (2L+1 per
        // shell) when the basis is in spherical mode, else the Cartesian count. The
        // integral engine always works in the Cartesian basis (_shells.nbasis()); the
        // driver transforms S/H/ERI into the spherical basis, after which SCF must size
        // everything off this value. Equals _shells.nbasis() in Cartesian mode.
        std::size_t working_nbasis() const noexcept
        {
            return _shells.nbasis_sph();
        }

        // The provenance a density built now would carry (DensityProvenance).
        DensityProvenance density_provenance() const
        {
            return {_basis._basis_name, _basis._basis, working_nbasis(),
                    _molecule.total_nuclear_charge() - _molecule.charge,
                    _molecule.multiplicity, _scf._scf != SCFType::RHF};
        }

        // The keys a cache built now would carry (CacheKey).
        CacheKey eri_cache_key() const
        {
            CacheKey key{_molecule._standard, _basis._basis_name, _basis._basis, working_nbasis()};
            key.engine = _integral._engine;
            key.tol_eri = _integral._tol_eri;
            key.integral_symmetry = _use_integral_symmetry;
            return key;
        }
        CacheKey ri_cache_key() const
        {
            CacheKey key{_molecule._standard, _basis._basis_name, _basis._basis, working_nbasis()};
            key.aux_basis = _mp2.ri_basis_path + "/" + _mp2.ri_basis_name;
            key.ri_lindep = _mp2.ri_lindep;
            return key;
        }

        std::expected<void, std::string> _compute_nuclear_repulsion()
        {
            assert(_molecule._standard.rows() == static_cast<Eigen::Index>(_molecule.natoms) &&
                   _molecule._standard.cols() == 3 &&
                   _molecule._standard_is_bohr &&
                   "_compute_nuclear_repulsion requires molecule._standard to be initialized in Bohr");
            const std::size_t N = _molecule.natoms;
            double E_nuc = 0.0;
            for (std::size_t a = 0; a < N; a++)
            {
                for (std::size_t b = a + 1; b < N; b++)
                {
                    // nuclear_charge() returns 0 for ghost atoms, so ghost centers
                    // contribute nothing to nuclear repulsion (BSSE counterpoise).
                    const double Za = _molecule.nuclear_charge(a);
                    const double Zb = _molecule.nuclear_charge(b);
                    const double dx = _molecule._standard(a, 0) - _molecule._standard(b, 0);
                    const double dy = _molecule._standard(a, 1) - _molecule._standard(b, 1);
                    const double dz = _molecule._standard(a, 2) - _molecule._standard(b, 2);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    assert(r2 > 1.0e-24 &&
                           "_compute_nuclear_repulsion encountered overlapping nuclei");
                    if (r2 < 1.0e-24)
                    {
                        return std::unexpected(
                            "nuclear repulsion is undefined because two nuclei occupy the same position.");
                    }
                    E_nuc += Za * Zb / std::sqrt(r2);
                }
            }
            // Nuclei in the external field: −F·Σ Z_A R_A (see _electric_field).
            for (std::size_t a = 0; a < N; a++)
                E_nuc -= _molecule.nuclear_charge(a) *
                         _molecule._electric_field.dot(_molecule._standard.row(static_cast<Eigen::Index>(a)).transpose());
            _nuclear_repulsion = E_nuc;
            return {};
        }

        std::expected<void, std::string> recompute_nuclear_repulsion()
        {
            return _compute_nuclear_repulsion();
        }

    public:
        // Convert input coordinates to Bohr and store in _coordinates.
        // Must be called once, before detectSymmetry() and read_gbs_basis().
        void prepare_coordinates() noexcept
        {
            if (_molecule._is_bohr)
                return;
            if (_geometry._units == Units::Bohr)
            {
                _molecule._coordinates = _molecule.coordinates;
            }
            else
            {
                _molecule._coordinates = _molecule.coordinates * ANGSTROM_TO_BOHR;
            }
            _molecule._is_bohr = true;
        }

        // Copy the basis's per-atom ECP core counts onto the molecule, so
        // nuclear_charge() and every electron count see Z - n_core. Call once
        // after the primary read_gbs_basis(); geometry rebuilds keep it.
        void sync_ecp_core_electrons()
        {
            _molecule.ecp_core_electrons.assign(_molecule.natoms, 0);
            for (const ECPPotential &ecp : _shells._ecps)
                _molecule.ecp_core_electrons[ecp._atom_index] = ecp._n_core;
        }

        void sync_coordinate_frames_from_standard() noexcept
        {
            assert(_molecule._standard.rows() == static_cast<Eigen::Index>(_molecule.natoms) &&
                   _molecule._standard.cols() == 3 &&
                   _molecule._standard_is_bohr &&
                   "sync_coordinate_frames_from_standard requires molecule._standard in Bohr");
            _molecule._coordinates = _molecule._standard;
            if (_geometry._units == Units::Bohr)
                _molecule.coordinates = _molecule._standard;
            else
                _molecule.coordinates = _molecule._standard * BOHR_TO_ANGSTROM;
            _molecule._is_bohr = true;
            _molecule.set_standard_from_bohr(_molecule._standard);
        }

        // Getter
        Eigen::MatrixXd _bohr_to_angstrom() const noexcept
        {
            return _molecule._standard * BOHR_TO_ANGSTROM;
        }

        // Run Calculation
        std::expected<void, std::string> initialize()
        {
            if (!_info._scf.is_init)
            {
                // First set the spin channel information
                _info._scf = DataSCF(_scf._scf != SCFType::RHF);

                // Now initialize the matrices (working basis: spherical when
                // _shells._spherical).
                _info._scf.initialize(working_nbasis());
                _info._scf.provenance = density_provenance();

                // Set SCF Mode. Cartesian count on purpose: the ERIs are always
                // built in Cartesian, so that is what conventional mode costs.
                _scf.set_scf_mode_auto(_shells.nbasis());

                // Set Max SCF cycles (only if not explicitly set by the user)
                if (_scf._max_cycles == 0)
                    _scf.set_max_cycles_auto(_shells.nbasis());
            }

            // prepare_coordinates() must have been called before initialize().
            // Nothing to do here for coordinate conversion.

            auto nuclear_repulsion = recompute_nuclear_repulsion();
            if (!nuclear_repulsion)
                return std::unexpected("initialize: " + nuclear_repulsion.error());

            return {};
        }
    };
} // namespace HartreeFock

#endif // !HF_TYPES_H
