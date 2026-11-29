// SCF::semicanonicalize_rohf (docs/ROHF_CORRELATION_SCOPE.md step 1).
//
// Random symmetric spin Fock matrices in a random non-orthogonal-free
// orthonormal MO basis: after the transform, f_oo and f_vv are diagonal per
// spin, the occupied projector of each spin (hence its density and the ROHF
// energy) is unchanged, the columns stay orthonormal, and f_ov is the ov
// block of Cᵀ F C. Also: a zero-electron beta channel is accepted, bad
// dimensions are refused.
#include "scf/semicanonical.h"

#include <cassert>
#include <cmath>
#include <iostream>

namespace
{
    Eigen::MatrixXd random_symmetric(int n, unsigned seed)
    {
        std::srand(seed);
        const Eigen::MatrixXd a = Eigen::MatrixXd::Random(n, n);
        return 0.5 * (a + a.transpose());
    }

    double max_offdiag(const Eigen::MatrixXd &m)
    {
        double worst = 0.0;
        for (int i = 0; i < m.rows(); ++i)
            for (int j = 0; j < m.cols(); ++j)
                if (i != j)
                    worst = std::max(worst, std::abs(m(i, j)));
        return worst;
    }

    void check_spin(const HartreeFock::SCF::SemicanonicalSpin &s, const Eigen::MatrixXd &C0,
                    const Eigen::MatrixXd &F)
    {
        const int nocc = s.nocc, nmo = static_cast<int>(C0.cols()), nvir = nmo - nocc;
        const Eigen::MatrixXd &C = s.mo_coefficients;
        const Eigen::MatrixXd f = C.transpose() * F * C;
        assert(max_offdiag(f.topLeftCorner(nocc, nocc)) < 1e-12);
        assert(max_offdiag(f.bottomRightCorner(nvir, nvir)) < 1e-12);
        assert((f.diagonal() - s.mo_energies).cwiseAbs().maxCoeff() < 1e-12);
        assert((f.topRightCorner(nocc, nvir) - s.f_ov).cwiseAbs().maxCoeff() < 1e-12);
        assert((C.transpose() * C - Eigen::MatrixXd::Identity(nmo, nmo)).cwiseAbs().maxCoeff() < 1e-12);
        const Eigen::MatrixXd P0 = C0.leftCols(nocc) * C0.leftCols(nocc).transpose();
        const Eigen::MatrixXd P = C.leftCols(nocc) * C.leftCols(nocc).transpose();
        assert((P - P0).cwiseAbs().maxCoeff() < 1e-12);
        // Eigenvalues come out ascending within each block.
        for (int i = 1; i < nocc; ++i)
            assert(s.mo_energies(i) >= s.mo_energies(i - 1) - 1e-14);
        for (int a = nocc + 1; a < nmo; ++a)
            assert(s.mo_energies(a) >= s.mo_energies(a - 1) - 1e-14);
    }
} // namespace

int main()
{
    const int n = 9, n_alpha = 4, n_beta = 2;
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(Eigen::MatrixXd::Random(n, n));
    const Eigen::MatrixXd C = qr.householderQ();
    const Eigen::MatrixXd Fa = random_symmetric(n, 11), Fb = random_symmetric(n, 23);

    auto semi = HartreeFock::SCF::semicanonicalize_rohf(C, Fa, Fb, n_alpha, n_beta);
    assert(semi);
    check_spin(semi->alpha, C, Fa);
    check_spin(semi->beta, C, Fb);
    // A random F has a nonzero ov block: the transform must not drop it.
    assert(semi->alpha.f_ov.cwiseAbs().maxCoeff() > 1e-3);

    auto no_beta = HartreeFock::SCF::semicanonicalize_rohf(C, Fa, Fb, 1, 0);
    assert(no_beta && no_beta->beta.f_ov.rows() == 0);
    check_spin(no_beta->alpha, C, Fa);

    assert(!HartreeFock::SCF::semicanonicalize_rohf(C, Fa, Fb, 2, 3));
    assert(!HartreeFock::SCF::semicanonicalize_rohf(C, Fa.topLeftCorner(5, 5), Fb, 4, 2));

    std::cout << "semicanonical_rohf: all checks passed\n";
    return 0;
}
