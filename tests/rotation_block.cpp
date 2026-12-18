// The packed orbital-rotation layout (src/base/rotation_block.h) against
// independently written indices, with n_occ != n_virt and alpha != beta so a
// transposed or misplaced block cannot pass.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "base/rotation_block.h"

using HartreeFock::RotationBlock;

static void require(bool ok, const char *what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

int main()
{
    const RotationBlock alpha{3, 2};
    const RotationBlock beta{1, 4, alpha.size()};
    require(alpha.size() == 6 && beta.end() == 10, "block sizes");

    Eigen::MatrixXd va(2, 3), vb(4, 1);
    va << 1, 2, 3, 4, 5, 6;
    vb << 7, 8, 9, 10;
    Eigen::VectorXd x(10);
    x << alpha.pack(va), beta.pack(vb);
    for (int k = 0; k < 10; ++k)
        require(x(k) == k + 1, "virtual-major order, alpha then beta");
    require(x(alpha.index(1, 0)) == 4 && x(beta.index(2, 0)) == 9, "index");
    require(alpha.unpack(x) == va && beta.unpack(x) == vb, "round trip");

    // Occupied-major (TDDFT) differs: (a=1, i=0) is 3 here and 1 there.
    require(alpha.index(1, 0) == 3 && 0 * alpha.n_virt + 1 == 1, "not occupied-major");

    Eigen::VectorXd eps(5);
    eps << -5, -3, -1, 2, 7;
    Eigen::VectorXd gaps(6);
    gaps << 7, 5, 3, 12, 10, 8;
    require(alpha.gaps(eps) == gaps, "orbital gaps");

    const Eigen::MatrixXd kappa = alpha.generator(x);
    require(kappa.rows() == 5 && kappa == -kappa.transpose(), "antisymmetric generator");
    require(kappa(3, 1) == 2 && kappa(1, 3) == -2 && kappa(0, 1) == 0, "generator elements");

    // A wrong shape must be visible in a Release build.
    require(std::isnan(alpha.pack(va.transpose())(0)), "transposed input");
    require(std::isnan(beta.unpack(x.head(6))(0, 0)), "vector without the beta block");
    require(std::isnan(alpha.gaps(eps.head(4))(0)), "wrong orbital count");
    std::puts("rotation block: OK");
}
