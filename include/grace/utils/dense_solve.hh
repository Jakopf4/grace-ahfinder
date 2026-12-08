/**
 * @file dense_solve.hh
 * @brief Small runtime-sized dense linear algebra: LU with partial pivoting
 *        and Householder QR least-squares.
 *
 * GRACE's existing dense solvers (utils/LU_utils.hh, utils/rootfinding.hh) fix
 * the system size at compile time, which does not fit solves whose dimension
 * comes from a runtime parameter — for example a spectral surface with
 * (l_max+1)^2 unknowns.
 *
 * Deliberately three free functions over std::vector<double> and nothing else:
 * no matrix class, no expression templates, no external dependency. At the
 * sizes this targets (n of order 10^2, so an LU is ~10^5 flops) the arithmetic
 * is free, and the narrow surface means the implementation can later be swapped
 * for a BLAS/LAPACK or Kokkos-Kernels backend without any caller changing.
 *
 * Storage is row-major throughout, matching
 * spherical_harmonic_basis_t::Y_matrix().
 *
 * Host-only: these are not GRACE_HOST_DEVICE. They allocate, and the solves
 * they serve run once per Newton iteration on a surface of order 10^2 points,
 * far too little work to be worth a device launch.
 *
 * @copyright This file is part of GRACE.
 * GRACE is an evolution framework that uses Finite Difference
 * methods to simulate relativistic spacetimes and plasmas
 * Copyright (C) 2023-2026 Carlo Musolino and GRACE Contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef GRACE_UTILS_DENSE_SOLVE_HH
#define GRACE_UTILS_DENSE_SOLVE_HH

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace grace {

/**
 * @brief LU factorisation with partial pivoting, in place.
 *
 * @param[in,out] A   n x n row-major matrix, overwritten with the combined
 *                    L (unit diagonal, implicit) and U factors.
 * @param[in]     n   System size.
 * @param[out]    piv Row permutation, length n.
 * @param[out]    min_pivot  Smallest |pivot| encountered, relative to the
 *                    largest matrix entry. Callers can use it to distinguish a
 *                    merely ill-conditioned system from a usable one; it is a
 *                    cheap proxy for the condition number, not a substitute.
 * @return false if the matrix is numerically singular (a pivot underflowed),
 *         in which case A and piv are left in an unspecified state.
 *
 * Partial pivoting rather than the plain Cholesky-on-normal-equations that a
 * symmetric formulation might invite: forming A^T A squares the condition
 * number, and a non-positive pivot there reports "not positive definite" for
 * what is really just loss of precision.
 */
inline bool lu_factor(std::vector<double>& A, int n,
                      std::vector<int>& piv, double& min_pivot)
{
    piv.resize(n);
    for (int i = 0; i < n; ++i) piv[i] = i;

    double scale = 0.0;
    for (int i = 0; i < n * n; ++i) scale = std::max(scale, std::abs(A[i]));
    if (scale == 0.0) { min_pivot = 0.0; return false; }

    double const tol = 1e-14 * scale;
    min_pivot = scale;

    for (int k = 0; k < n; ++k) {
        // Select the pivot row.
        int    ipiv = k;
        double amax = std::abs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double const a = std::abs(A[i * n + k]);
            if (a > amax) { amax = a; ipiv = i; }
        }

        if (amax <= tol) { min_pivot = amax; return false; }
        min_pivot = std::min(min_pivot, amax);

        if (ipiv != k) {
            for (int j = 0; j < n; ++j) std::swap(A[k * n + j], A[ipiv * n + j]);
            std::swap(piv[k], piv[ipiv]);
        }

        double const inv_pivot = 1.0 / A[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double const factor = A[i * n + k] * inv_pivot;
            A[i * n + k] = factor;
            if (factor != 0.0)
                for (int j = k + 1; j < n; ++j)
                    A[i * n + j] -= factor * A[k * n + j];
        }
    }

    min_pivot /= scale;
    return true;
}

/**
 * @brief Solve A x = b given the factorisation produced by lu_factor().
 *
 * @param[in]     LU  Factored matrix from lu_factor().
 * @param[in]     n   System size.
 * @param[in]     piv Row permutation from lu_factor().
 * @param[in,out] b   Right-hand side, overwritten with the solution.
 */
inline void lu_solve(std::vector<double> const& LU, int n,
                     std::vector<int> const& piv, std::vector<double>& b)
{
    std::vector<double> y(n);

    // Forward substitution on the permuted right-hand side (L has unit diagonal).
    for (int i = 0; i < n; ++i) {
        double sum = b[piv[i]];
        for (int j = 0; j < i; ++j) sum -= LU[i * n + j] * y[j];
        y[i] = sum;
    }

    // Back substitution.
    for (int i = n - 1; i >= 0; --i) {
        double sum = y[i];
        for (int j = i + 1; j < n; ++j) sum -= LU[i * n + j] * b[j];
        b[i] = sum / LU[i * n + i];
    }
}

/**
 * @brief Convenience wrapper: factor and solve in one call.
 * @return false if the system is numerically singular.
 */
inline bool lu_solve_in_place(std::vector<double>& A, int n, std::vector<double>& b)
{
    std::vector<int> piv;
    double min_pivot = 0.0;
    if (!lu_factor(A, n, piv, min_pivot)) return false;
    lu_solve(A, n, piv, b);
    return true;
}

/**
 * @brief Householder QR least-squares: minimise ||A x - b||_2 for m >= n.
 *
 * @param[in,out] A m x n row-major matrix, destroyed.
 * @param[in]     m Row count (must be >= n).
 * @param[in]     n Column count.
 * @param[in,out] b Right-hand side of length m; on success the first n entries
 *                  hold the solution and the remainder holds the residual in
 *                  the orthogonal complement.
 * @return false if A is rank deficient.
 *
 * Kept even where the natural formulation gives a square system: it is the
 * fallback when a Jacobian loses rank, which is the normal outcome for
 * high-l coefficients on an under-resolved surface.
 */
inline bool qr_least_squares(std::vector<double>& A, int m, int n,
                             std::vector<double>& b)
{
    if (m < n) return false;

    double scale = 0.0;
    for (int i = 0; i < m * n; ++i) scale = std::max(scale, std::abs(A[i]));
    if (scale == 0.0) return false;
    double const tol = 1e-14 * scale;

    for (int k = 0; k < n; ++k) {
        // Householder vector for column k below the diagonal.
        double norm = 0.0;
        for (int i = k; i < m; ++i) norm += A[i * n + k] * A[i * n + k];
        norm = std::sqrt(norm);
        if (norm <= tol) return false;

        double const alpha = (A[k * n + k] > 0.0) ? -norm : norm;
        double const vk    = A[k * n + k] - alpha;

        std::vector<double> v(m - k);
        v[0] = vk;
        for (int i = k + 1; i < m; ++i) v[i - k] = A[i * n + k];

        double vnorm2 = 0.0;
        for (double vi : v) vnorm2 += vi * vi;
        if (vnorm2 <= tol * tol) { A[k * n + k] = alpha; continue; }

        // Apply H = I - 2 v v^T / (v^T v) to the trailing columns and to b.
        for (int j = k; j < n; ++j) {
            double dot = 0.0;
            for (int i = k; i < m; ++i) dot += v[i - k] * A[i * n + j];
            double const f = 2.0 * dot / vnorm2;
            for (int i = k; i < m; ++i) A[i * n + j] -= f * v[i - k];
        }
        {
            double dot = 0.0;
            for (int i = k; i < m; ++i) dot += v[i - k] * b[i];
            double const f = 2.0 * dot / vnorm2;
            for (int i = k; i < m; ++i) b[i] -= f * v[i - k];
        }
        A[k * n + k] = alpha;
    }

    // Back substitution against the upper-triangular R.
    for (int i = n - 1; i >= 0; --i) {
        if (std::abs(A[i * n + i]) <= tol) return false;
        double sum = b[i];
        for (int j = i + 1; j < n; ++j) sum -= A[i * n + j] * b[j];
        b[i] = sum / A[i * n + i];
    }

    return true;
}

/**
 * @brief Cholesky factorisation of a symmetric positive-definite matrix.
 *
 * @param[in,out] A n x n row-major; the lower triangle is overwritten with L.
 * @return false if A is not positive definite (which is itself useful
 *         information -- it usually means the caller's matrix is singular
 *         rather than merely ill-conditioned).
 */
inline bool cholesky_factor(std::vector<double>& A, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i*n + j];
            for (int k = 0; k < j; ++k) sum -= A[i*n + k] * A[j*n + k];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                A[i*n + i] = std::sqrt(sum);
            } else {
                A[i*n + j] = sum / A[j*n + j];
            }
        }
        for (int j = i + 1; j < n; ++j) A[i*n + j] = 0.0;
    }
    return true;
}

/**
 * @brief Eigen-decomposition of a real symmetric matrix.
 *
 * @param[in,out] A    n x n row-major symmetric, both triangles filled;
 *                     destroyed.
 * @param[out]    eval Eigenvalues, ascending.
 * @param[out]    evec n x n row-major; column j is the eigenvector for eval[j].
 * @return false if the QR iteration did not converge.
 *
 * The standard dense method, in three steps:
 *
 *  1. Householder reflections H_k reduce A to a tridiagonal T = Q^T A Q with
 *     Q = H_0 H_1 ... H_{n-3}.
 *  2. Q is formed explicitly.
 *  3. Implicit QR steps with Wilkinson shifts diagonalise T, each a chain of
 *     Givens rotations chasing a bulge down the band; the rotations are
 *     applied to Q as they go, which leaves the eigenvectors of A.
 *
 * O(n^3), with every O(n^3) loop running along rows of the row-major storage;
 * that is why the eigenvectors are carried transposed until the end. Measured
 * at n = 168: 2.8 ms on an Apple M5.
 *
 * Accuracy is the usual backward-stable one: eigenvalues to a few ulps of
 * ||A||, eigenvectors orthonormal to round-off. An eigenvalue far smaller
 * than ||A|| is therefore resolved absolutely, not relatively.
 */
inline bool symmetric_eigen(std::vector<double>& A, int n,
                            std::vector<double>& eval,
                            std::vector<double>& evec)
{
    auto const N = static_cast<std::size_t>(n);
    eval.assign(N, 0.0);
    evec.assign(N * N, 0.0);
    if (n == 0) return true;

    // T: diagonal d, and e[k] = T[k][k+1].
    std::vector<double> d(N), e(N, 0.0);

    //-----------------------------------------------------------------------
    // 1. Tridiagonalise. Step k annihilates row k beyond its first
    //    off-diagonal entry with H_k = I - beta v v^T acting on indices > k.
    //    The reflector v is left in that row, which is finished with.
    //-----------------------------------------------------------------------
    std::vector<double> beta(N, 0.0), w(N);
    for (int k = 0; k + 2 < n; ++k) {
        double* const v = &A[k * N];

        double tail2 = 0.0;
        for (int j = k + 2; j < n; ++j) tail2 += v[j] * v[j];
        double const x0 = v[k + 1];
        if (tail2 == 0.0) { e[k] = x0; continue; }      // already tridiagonal

        // v = x - alpha e_1 with alpha = -sign(x0) |x|, so no cancellation.
        double const norm  = std::sqrt(x0 * x0 + tail2);
        double const alpha = (x0 > 0.0) ? -norm : norm;
        v[k + 1] = x0 - alpha;
        beta[k]  = 2.0 / (v[k + 1] * v[k + 1] + tail2);
        e[k]     = alpha;

        // H A H = A - v w^T - w v^T  with  p = beta A v,
        //                                  w = p - (beta/2)(p.v) v.
        double pv = 0.0;
        for (int i = k + 1; i < n; ++i) {
            double const* Ai = &A[i * N];
            double sum = 0.0;
            for (int j = k + 1; j < n; ++j) sum += Ai[j] * v[j];
            w[i] = beta[k] * sum;
            pv  += w[i] * v[i];
        }
        double const half = 0.5 * beta[k] * pv;
        for (int i = k + 1; i < n; ++i) w[i] -= half * v[i];

        for (int i = k + 1; i < n; ++i) {
            double* Ai = &A[i * N];
            double const vi = v[i], wi = w[i];
            for (int j = k + 1; j < n; ++j) Ai[j] -= vi * w[j] + wi * v[j];
        }
    }
    for (int i = 0; i < n; ++i) d[i] = A[i * N + i];
    if (n >= 2) e[n - 2] = A[(N - 2) * N + (N - 1)];

    //-----------------------------------------------------------------------
    // 2. V = Q^T = H_{n-3} ... H_1 H_0, built from the left so that each
    //    product only touches the block the earlier ones have filled. The
    //    rows of V are the columns of Q.
    //-----------------------------------------------------------------------
    std::vector<double> V(N * N, 0.0);
    for (int i = 0; i < n; ++i) V[i * N + i] = 1.0;
    for (int k = n - 3; k >= 0; --k) {
        if (beta[k] == 0.0) continue;
        double const* v = &A[k * N];
        for (int i = k + 1; i < n; ++i) {
            double* Vi = &V[i * N];
            double sum = 0.0;
            for (int j = k + 1; j < n; ++j) sum += Vi[j] * v[j];
            sum *= beta[k];
            for (int j = k + 1; j < n; ++j) Vi[j] -= sum * v[j];
        }
    }

    //-----------------------------------------------------------------------
    // 3. Diagonalise T. The active block is [lo, hi]: the bottom-most stretch
    //    with no negligible off-diagonal entry. Each pass either deflates an
    //    eigenvalue off the bottom or does one QR step on the block.
    //-----------------------------------------------------------------------
    double const eps  = std::numeric_limits<double>::epsilon();
    double const tiny = std::numeric_limits<double>::min();
    auto negligible = [&](int i) {
        return std::abs(e[i]) <= eps * (std::abs(d[i]) + std::abs(d[i + 1])) + tiny;
    };

    int const max_steps = 60 * n;       // a few per eigenvalue is typical
    int steps = 0;
    for (int hi = n - 1; hi > 0; ) {
        if (negligible(hi - 1)) { e[hi - 1] = 0.0; --hi; continue; }

        int lo = hi - 1;
        while (lo > 0 && !negligible(lo - 1)) --lo;
        if (++steps > max_steps) return false;

        // Wilkinson shift: the eigenvalue of the trailing 2x2 nearer d[hi].
        double const delta = 0.5 * (d[hi - 1] - d[hi]);
        double const b     = e[hi - 1];
        double const mu    = d[hi]
            - b * b / (delta + std::copysign(std::hypot(delta, b), delta));

        // The first rotation is fixed by the shifted first column; each later
        // one annihilates the bulge the previous left at T[k-1][k+1].
        double x = d[lo] - mu;
        double z = e[lo];
        for (int k = lo; k < hi; ++k) {
            double const r = std::hypot(x, z);
            double const c = (r > 0.0) ?  x / r : 1.0;
            double const s = (r > 0.0) ? -z / r : 0.0;
            if (k > lo) e[k - 1] = r;

            // T <- G^T T G on rows and columns k, k+1, G = [[c, s], [-s, c]].
            double const a = d[k], f = e[k], g = d[k + 1];
            d[k]     = c * c * a - 2.0 * c * s * f + s * s * g;
            d[k + 1] = s * s * a + 2.0 * c * s * f + c * c * g;
            e[k]     = c * s * (a - g) + (c * c - s * s) * f;
            x = e[k];
            if (k + 1 < hi) {
                z         = -s * e[k + 1];
                e[k + 1] *= c;
            }

            // Eigenvectors <- eigenvectors * G, i.e. G^T on the rows of V.
            double* Vk = &V[static_cast<std::size_t>(k) * N];
            double* Vn = Vk + N;
            for (int j = 0; j < n; ++j) {
                double const vk = Vk[j], vn = Vn[j];
                Vk[j] = c * vk - s * vn;
                Vn[j] = s * vk + c * vn;
            }
        }
    }

    // Sort ascending and hand the eigenvectors back as columns.
    std::vector<int> order(N);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return d[a] < d[b]; });

    for (int j = 0; j < n; ++j) {
        eval[j] = d[order[j]];
        double const* Vj = &V[static_cast<std::size_t>(order[j]) * N];
        for (int i = 0; i < n; ++i) evec[i * N + j] = Vj[i];
    }
    return true;
}

/**
 * @brief Generalised symmetric eigenproblem  A v = lambda B v,  B positive definite.
 *
 * Reduced to standard form with a Cholesky factor of B: with B = L L^T,
 * C = L^-1 A L^-T is symmetric and shares the eigenvalues, and the generalised
 * eigenvectors are L^-T y.
 *
 * @return false if B is not positive definite or the eigen-solve fails.
 */
inline bool generalized_symmetric_eigen(std::vector<double> A,
                                        std::vector<double> B,
                                        int n,
                                        std::vector<double>& eval,
                                        std::vector<double>& evec)
{
    if (!cholesky_factor(B, n)) return false;   // B -> L (lower)

    auto const N = static_cast<std::size_t>(n);
    double const* const L = B.data();

    // The triangular solves below work on whole rows -- row i is finished by
    // subtracting multiples of rows already finished -- so that every inner
    // loop runs along contiguous memory.

    // F = L^-1 A, in place:  F_i = (A_i - sum_{k<i} L_ik F_k) / L_ii.
    std::vector<double>& F = A;
    for (int i = 0; i < n; ++i) {
        double* Fi = &F[i * N];
        for (int k = 0; k < i; ++k) {
            double const lik = L[i * N + k];
            double const* Fk = &F[k * N];
            for (int col = 0; col < n; ++col) Fi[col] -= lik * Fk[col];
        }
        for (int col = 0; col < n; ++col) Fi[col] /= L[i * N + i];
    }

    // C = F L^-T : forward substitution along each row.
    std::vector<double> C(N * N, 0.0);
    for (int row = 0; row < n; ++row)
        for (int j = 0; j < n; ++j) {
            double sum = F[row * N + j];
            for (int k = 0; k < j; ++k) sum -= L[j * N + k] * C[row * N + k];
            C[row * N + j] = sum / L[j * N + j];
        }

    // Symmetrise away the round-off asymmetry before the eigen-solve.
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double const m = 0.5 * (C[i*n + j] + C[j*n + i]);
            C[i*n + j] = C[j*n + i] = m;
        }

    if (!symmetric_eigen(C, n, eval, evec)) return false;

    // v = L^-T y, in place:  v_i = (y_i - sum_{k>i} L_ki v_k) / L_ii, where
    // row i holds component i of every eigenvector.
    for (int i = n - 1; i >= 0; --i) {
        double* vi = &evec[i * N];
        for (int k = i + 1; k < n; ++k) {
            double const lki = L[k * N + i];
            double const* vk = &evec[k * N];
            for (int col = 0; col < n; ++col) vi[col] -= lki * vk[col];
        }
        for (int col = 0; col < n; ++col) vi[col] /= L[i * N + i];
    }
    return true;
}

}  // namespace grace

#endif  // GRACE_UTILS_DENSE_SOLVE_HH
