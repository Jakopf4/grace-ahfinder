/**
 * @file killing_vector.hh
 * @brief Approximate axial Killing vector of a 2-surface (Cook-Whiting).
 *
 * The isolated-horizon angular momentum
 *
 *     J = (1/8 pi) integral_S  phi^i s^j K_ij  dA
 *
 * is only as meaningful as the rotational field phi. On a Kerr horizon a
 * coordinate rotation about the right axis happens to be the exact Killing
 * vector; on a tidally distorted horizon in a binary, nothing coordinate-based
 * is, and the number quietly stops meaning what it should.
 *
 * @par Formulation
 * Write the rotational field as `xi^A = eps^{AB} D_B z`, which is divergence
 * free for any potential `z`, so only the shear can obstruct the Killing
 * equation. Minimising the total shear at fixed normalisation,
 *
 *     I[z] = integral_S sigma_AB sigma^AB dA
 *          = integral_S [ (1/2)(Delta z)^2  -  K (Dz).(Dz) ] dA
 *
 * (the second form follows from the 2D Bochner identity) subject to
 * `integral_S (Dz).(Dz) dA` fixed, gives a symmetric generalised eigenproblem.
 * Expanded in the surface's own spherical-harmonic basis it is dense and small
 * -- `(l_max+1)^2` on a side -- and entirely parallel.
 *
 * Sanity check the derivation reproduces: on a round sphere of radius r,
 * `z = Y_1m` gives `I = 0` exactly, while `l >= 2` gives
 * `l(l+1)[l(l+1)/2 - 1]/r^4 > 0`. So the three `l = 1` rotations are the unique
 * minimisers, as they must be.
 *
 * @par Degenerate spectra
 * That sanity check is also the method's weak point. The functional sees the
 * intrinsic metric only, and on a nearly round surface the three rotations
 * minimise it almost equally: the smallest eigenvalue then belongs to whichever
 * the noise favoured, and J comes out as the projection of the spin on an
 * arbitrary axis. Nearly round is the common case, not the exception -- the
 * horizon of conformally flat initial data, and any Kerr horizon short of high
 * spin. Eigenvectors that tie within akv_degeneracy_tolerance are therefore
 * combined into the rotation about the angular-momentum axis, the one choice
 * among them that the data do determine.
 *
 * @par Relation to QuasiLocalMeasures
 * QLM's default is not this: it is Wald Killing *transport* around the
 * coordinate equator with a 3x3 monodromy eigensolve, which is serial, assumes
 * the symmetry axis is z, and which its own author records as "not ideal ... it
 * leads to large fluctuations in the phi direction". The variational form used
 * here has no preferred axis and no path integration.
 *
 * @par Normalisation
 * `xi` is fixed only up to scale by the eigenproblem, and J scales with it, so
 * the normalisation is not cosmetic. The generator of a 2 pi rotation must have
 * orbits of affine period 2 pi. For a Hamiltonian flow on a surface with
 * potential `z` and area form as the symplectic form, the orbit period is
 * `dA/dz`, so demanding `2 pi` is exactly
 *
 *     z_max - z_min = A / (2 pi).
 *
 * That replaces QLM's field-line geodesic integration (`killing_geodesic`,
 * which bails out with "does not enclose the pole" whenever the axis is not z)
 * with a condition read straight off the potential.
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

#ifndef GRACE_GEOMETRY_KILLING_VECTOR_HH
#define GRACE_GEOMETRY_KILLING_VECTOR_HH

#include <grace_config.h>

#include <grace/geometry/strahlkoerper.hh>
#include <grace/geometry/horizon_spin.hh>
#include <grace/geometry/surface_geometry.hh>
#include <grace/physics/adm_from_evolution.hh>
#include <grace/utils/dense_solve.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace grace {

struct akv_result_t {
    bool found = false;

    /// Minimised shear functional. Zero for a genuine Killing vector, so this
    /// is the quality measure: a J computed from an xi with a large value here
    /// should not be trusted.
    double shear_functional = 0.0;

    /// Potential z at the collocation points, normalised.
    std::vector<double> z;
    /// xi^A = (xi^theta, xi^phi) at the collocation points.
    std::vector<std::array<double,2>> xi;
    /// The same field pushed into 3-space, phi^i = e^i_A xi^A (tangent to S).
    std::vector<std::array<double,3>> phi;
    /// Invariant coordinate zeta = z/R^2, centred so that its area integral
    /// vanishes. Spans [-1, 1] on a Kerr horizon.
    std::vector<double> zeta;

    /// Dimensionless measure of how far xi is from Killing:
    ///     sqrt( integral sigma^2 dA / integral xi.xi dA ) * R_areal
    /// Zero for a genuine Killing vector. This is the number to check before
    /// trusting a spin computed from this field.
    double killing_defect = 0.0;

    /// Gap to the next eigenvalue. A small gap means the shape of the surface
    /// does not determine the rotation axis -- which is not a failure but a
    /// statement about the surface: a round sphere has three degenerate
    /// Killing vectors and no preferred axis at all. The axis is then taken
    /// from the angular momentum instead; see `degenerate_modes`.
    double eigenvalue_gap = 0.0;

    /// How many of the lowest eigenvectors were degenerate within tolerance
    /// (1 to 3). Above 1, the field is their combination about the
    /// angular-momentum axis rather than the single least-sheared one.
    int degenerate_modes = 1;
};

namespace detail {

/// Angular derivatives of a collocation field, by projection onto the basis.
inline void angular_derivatives(strahlkoerper_t const& surface,
                                std::vector<double> const& f,
                                std::vector<double>& dth,
                                std::vector<double>& dph)
{
    auto const& b  = surface.basis();
    int const   np = b.n_points();
    int const   nc = b.n_coeffs();

    auto const a = surface.project(f);

    double const* dYt = b.dY_dth_matrix();
    double const* dYp = b.dY_dph_matrix();

    dth.assign(np, 0.0);
    dph.assign(np, 0.0);
    for (int p = 0; p < np; ++p) {
        std::size_t const row = static_cast<std::size_t>(p) * nc;
        double s1 = 0.0, s2 = 0.0;
        for (int c = 0; c < nc; ++c) {
            s1 += dYt[row + c] * a[c];
            s2 += dYp[row + c] * a[c];
        }
        dth[p] = s1;
        dph[p] = s2;
    }
}

/**
 * @brief Extremum of a harmonic expansion, polished from a sampled estimate.
 *
 * Newton iteration on a quadratic fitted through nine values in the tangent
 * plane at the current direction. Unit vectors rather than (theta, phi) keep
 * it regular on the polar axis, which is exactly where the potential of an
 * axisymmetric horizon has its extrema.
 *
 * @param b         Basis the expansion is in.
 * @param a         Expansion coefficients.
 * @param th,ph     Starting direction, e.g. the best point of a sampling grid.
 * @param sign      +1 to refine a maximum, -1 a minimum.
 * @param max_step  Largest move per iteration [rad]; keeps the iteration in the
 *                  basin the starting point was sampled from.
 * @return The extreme value. Never worse than the value at the start: a step
 *         is only taken if it improves on the best seen so far.
 */
inline double refine_extremum(spherical_harmonic_basis_t const& b, const double* a,
                              double th, double ph, double sign, double max_step)
{
    using vec3 = std::array<double,3>;

    auto const value = [&](vec3 const& v) {
        // atan2 rather than acos: accurate to round-off right up to the pole.
        double const t = std::atan2(std::hypot(v[0], v[1]), v[2]);
        double const p = std::atan2(v[1], v[0]);
        return sign * b.evaluate_single(a, t, p);
    };

    vec3 n{ std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th) };
    double best = value(n);

    // Stencil half-width [rad]. The gradient's truncation error ~h^2 misplaces
    // the extremum by ~h^2, and the value there is second order in that.
    double const h = 1e-4;

    for (int iter = 0; iter < 8; ++iter) {
        // Orthonormal tangent frame, built from the axis least aligned with n.
        int k = 0;
        for (int i = 1; i < 3; ++i) if (std::fabs(n[i]) < std::fabs(n[k])) k = i;
        vec3 e1{ -n[k] * n[0], -n[k] * n[1], -n[k] * n[2] };
        e1[k] += 1.0;
        double const e1n = std::sqrt(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]);
        for (double& c : e1) c /= e1n;
        vec3 const e2{ n[1]*e1[2] - n[2]*e1[1],
                       n[2]*e1[0] - n[0]*e1[2],
                       n[0]*e1[1] - n[1]*e1[0] };

        auto const at = [&](double u, double v) {
            return value({ n[0] + u*e1[0] + v*e2[0],
                           n[1] + u*e1[1] + v*e2[1],
                           n[2] + u*e1[2] + v*e2[2] });
        };

        double const fp0 = at( h, 0.0), fm0 = at(-h, 0.0);
        double const f0p = at(0.0,  h), f0m = at(0.0, -h);
        double const g1  = (fp0 - fm0) / (2.0 * h);
        double const g2  = (f0p - f0m) / (2.0 * h);
        double const H11 = (fp0 - 2.0 * best + fm0) / (h * h);
        double const H22 = (f0p - 2.0 * best + f0m) / (h * h);
        double const H12 = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h))
                         / (4.0 * h * h);

        // A maximum of sign * f needs a negative-definite Hessian.
        double const det = H11 * H22 - H12 * H12;
        if (!(H11 < 0.0 && det > 0.0)) break;

        double du = -( H22 * g1 - H12 * g2) / det;
        double dv = -(-H12 * g1 + H11 * g2) / det;
        double const len = std::hypot(du, dv);
        if (len > max_step) { du *= max_step / len; dv *= max_step / len; }

        vec3 c{ n[0] + du*e1[0] + dv*e2[0],
                n[1] + du*e1[1] + dv*e2[1],
                n[2] + du*e1[2] + dv*e2[2] };
        double const cn = std::sqrt(c[0]*c[0] + c[1]*c[1] + c[2]*c[2]);
        for (double& x : c) x /= cn;

        double const fc = value(c);
        if (!(fc > best)) break;    // converged to round-off
        n    = c;
        best = fc;
    }
    return sign * best;
}

}  // namespace detail

/**
 * @brief How close two eigenvalues must be for the shear functional to count
 *        as not telling their eigenvectors apart.
 *
 * Measured against `12/R^4`, the l = 2 eigenvalue of the round sphere of the
 * same area: the shear of the first field that is not a rotation at all.
 *
 * On that scale a shape separates the rotations only weakly. Exact Kerr splits
 * them by 2e-4 at chi = 0.3, 4e-3 at chi = 0.6, 0.017 at chi = 0.8 and 0.034
 * at chi = 0.9; a spheroid flattened by a fraction f, by about 0.2 f^2. Noise
 * of relative size e in the matrix turns the least-sheared vector towards a
 * neighbour split by g through an angle ~ e/g, and J loses half its square.
 * On an evolved horizon at dx = M/16 the gap scattered by 5e-5 between
 * l_max = 12 and 16 once the data were smooth, and by 1e-3 on fresh initial
 * data. So below g ~ 1e-3 the bare eigenvector is arbitrary, while at 0.02 it
 * is good to 3e-6 on smooth data. The line is drawn there: anything rounder
 * than a chi = 0.82 Kerr horizon is treated as degenerate, which costs an
 * axisymmetric horizon nothing.
 */
inline constexpr double akv_degeneracy_tolerance = 0.02;

/**
 * @brief Solve for the approximate Killing vector of a surface.
 *
 * @param surface Surface to solve on.
 * @param geom    ADM data at its collocation points (needs `ddg`).
 * @param sg      Intrinsic geometry, from surface_geometry().
 * @param degeneracy_tolerance
 *                Eigenvalues within this fraction of the l = 2 scale `12/R^4`
 *                of the smallest count as degenerate with it; see
 *                akv_degeneracy_tolerance. Zero gives the bare least-sheared
 *                eigenvector.
 */
inline akv_result_t approximate_killing_vector(
    strahlkoerper_t const& surface,
    std::vector<adm_point_t> const& geom,
    std::vector<surface_point_geometry_t> const& sg,
    double degeneracy_tolerance = akv_degeneracy_tolerance)
{
    akv_result_t out;

    auto const& b  = surface.basis();
    int const   np = b.n_points();
    int const   nc = b.n_coeffs();
    if (static_cast<int>(sg.size()) != np ||
        static_cast<int>(geom.size()) != np) return out;

    //-----------------------------------------------------------------------
    // Per-point surface quantities.
    //-----------------------------------------------------------------------
    std::vector<double> W(np);        // quadrature weight including dA
    std::vector<double> Ktilde(np);   // Gaussian curvature
    std::vector<double> qtt(np), qtp(np), qpp(np), sq(np);

    for (int it = 0; it < b.n_theta(); ++it) {
        double const inv_st = 1.0 / b.sin_theta(it);
        for (int ip = 0; ip < b.n_phi(); ++ip) {
            int const p = b.point_index(it, ip);
            qtt[p]    = sg[p].qinv[0];
            qtp[p]    = sg[p].qinv[1];
            qpp[p]    = sg[p].qinv[2];
            sq[p]     = sg[p].sqrt_q;
            Ktilde[p] = sg[p].gauss_curvature;
            // strahlkoerper_t::integrate uses weight * f * dA / sin(theta);
            // the area element here is sqrt(det q).
            W[p] = b.weight(it, ip) * sg[p].sqrt_q * inv_st;
        }
    }

    double area = 0.0;
    for (int p = 0; p < np; ++p) area += W[p];

    //-----------------------------------------------------------------------
    // Laplacian of the basis functions:
    //
    //     Delta_q Y = q^AB ( d_A d_B Y  -  Gamma^C_AB d_C Y )
    //
    // The Christoffels need d_C q_AB, and that derivative is taken in closed
    // form from the embedding. With e^i_A = d_A x^i the tangents of the
    // surface x^i = c^i + h n^i,
    //
    //     q_AB     = gamma_ij e^i_A e^j_B
    //     d_C q_AB = d_k gamma_ij e^k_C e^i_A e^j_B
    //              + gamma_ij ( d_C e^i_A e^j_B + e^i_A d_C e^j_B ),
    //
    // where d_C e^i_A involves the shape only through h and its first two
    // angular derivatives, all of them spectral.
    //
    // Projecting the components q_AB onto the harmonic basis and
    // differentiating the expansion, which is what this used to do, is
    // accurate only by accident. The components of a tensor in the (theta,
    // phi) frame are not functions on the sphere: at a pole q_thth tends to
    // q_xx cos^2 phi + 2 q_xy sin phi cos phi + q_yy sin^2 phi, a different
    // value in every direction unless the metric there is isotropic. It is for
    // a surface that is axisymmetric about the polar axis and for no other, so
    // a horizon spinning about z converged spectrally while one tilted by
    // 37 degrees was stuck at 2e-4 in J whatever the resolution.
    //
    // The inverse metric still carries 1/sin^2 theta, but it is only ever
    // evaluated at collocation points, which Gauss-Legendre keeps off the axis.
    //-----------------------------------------------------------------------
    auto const shape = surface.evaluate();

    // Gt = q^AB Gamma^theta_AB ,  Gp = q^AB Gamma^phi_AB
    std::vector<double> Gt(np), Gp(np);
    for (int it = 0; it < b.n_theta(); ++it) {
        double const st = b.sin_theta(it), ct = b.cos_theta(it);
        for (int ip = 0; ip < b.n_phi(); ++ip) {
            int const p = b.point_index(it, ip);
            double const cp = std::cos(b.phi(ip)), sp = std::sin(b.phi(ip));

            // Unit radial vector and its angular derivatives.
            double const n  [3] = {  st*cp,  st*sp,  ct };
            double const nt [3] = {  ct*cp,  ct*sp, -st };
            double const nph[3] = { -st*sp,  st*cp, 0.0 };
            double const ntp[3] = { -ct*sp,  ct*cp, 0.0 };
            double const npp[3] = { -st*cp, -st*sp, 0.0 };

            double const h   = shape.h[p];
            double const ht  = shape.dth[p],   hp  = shape.dph[p];
            double const htt = shape.dthth[p], htp = shape.dthph[p], hpp = shape.dphph[p];

            // e[A][i] = d_A x^i and de[C][A][i] = d_C d_A x^i.
            double e[2][3], de[2][2][3];
            for (int i = 0; i < 3; ++i) {
                e[0][i] = ht * n[i] + h * nt[i];
                e[1][i] = hp * n[i] + h * nph[i];
                de[0][0][i] = htt * n[i] + 2.0 * ht * nt[i] - h * n[i];
                de[0][1][i] = htp * n[i] + ht * nph[i] + hp * nt[i] + h * ntp[i];
                de[1][0][i] = de[0][1][i];
                de[1][1][i] = hpp * n[i] + 2.0 * hp * nph[i] + h * npp[i];
            }

            // dq[C][A][B] = d_C q_AB
            double dq[2][2][2];
            for (int C = 0; C < 2; ++C)
                for (int A = 0; A < 2; ++A)
                    for (int Bx = A; Bx < 2; ++Bx) {
                        double acc = 0.0;
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j) {
                                double dgam = 0.0;
                                for (int k = 0; k < 3; ++k)
                                    dgam += geom[p].dg[k][adm_sym(i,j)] * e[C][k];
                                acc += dgam * e[A][i] * e[Bx][j]
                                     + geom[p].g[adm_sym(i,j)]
                                       * ( de[C][A][i] * e[Bx][j] + e[A][i] * de[C][Bx][j] );
                            }
                        dq[C][A][Bx] = acc;
                        dq[C][Bx][A] = acc;
                    }

            double const qu[2][2] = {{qtt[p], qtp[p]}, {qtp[p], qpp[p]}};

            double G[2] = {0.0, 0.0};
            for (int C = 0; C < 2; ++C)
                for (int A = 0; A < 2; ++A)
                    for (int Bx = 0; Bx < 2; ++Bx) {
                        double gamma = 0.0;
                        for (int D = 0; D < 2; ++D)
                            gamma += qu[C][D] * ( dq[A][D][Bx] + dq[Bx][D][A]
                                                - dq[D][A][Bx] );
                        G[C] += qu[A][Bx] * 0.5 * gamma;
                    }
            Gt[p] = G[0];
            Gp[p] = G[1];
        }
    }

    double const* Ym   = b.Y_matrix();
    double const* dYt  = b.dY_dth_matrix();
    double const* dYp  = b.dY_dph_matrix();
    double const* d2tt = b.d2Y_dth2_matrix();
    double const* d2tp = b.d2Y_dthdph_matrix();
    double const* d2pp = b.d2Y_dph2_matrix();

    // L[p][c] = Delta_q Y_c at p.
    std::vector<double> L(static_cast<std::size_t>(np) * nc);
    for (int p = 0; p < np; ++p) {
        std::size_t const row = static_cast<std::size_t>(p) * nc;
        for (int c = 0; c < nc; ++c) {
            L[row + c] = qtt[p] * d2tt[row + c]
                       + 2.0 * qtp[p] * d2tp[row + c]
                       + qpp[p] * d2pp[row + c]
                       - Gt[p] * dYt[row + c]
                       - Gp[p] * dYp[row + c];
        }
    }

    //-----------------------------------------------------------------------
    // Assemble the eigenproblem, dropping the constant mode (c = 0): it has
    // Dz = 0, which would make B singular.
    //-----------------------------------------------------------------------
    int const n = nc - 1;
    if (n < 3) return out;

    std::vector<double> A(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> B(static_cast<std::size_t>(n) * n, 0.0);

    for (int p = 0; p < np; ++p) {
        std::size_t const row = static_cast<std::size_t>(p) * nc;
        double const w = W[p];

        for (int i = 0; i < n; ++i) {
            int const ci = i + 1;
            double const Li  = L[row + ci];
            double const gti = dYt[row + ci];
            double const gpi = dYp[row + ci];

            for (int j = i; j < n; ++j) {
                int const cj = j + 1;
                double const Lj  = L[row + cj];
                double const gtj = dYt[row + cj];
                double const gpj = dYp[row + cj];

                // q^{AB} d_A Y_i d_B Y_j
                double const gg = qtt[p] * gti * gtj
                                + qtp[p] * (gti * gpj + gpi * gtj)
                                + qpp[p] * gpi * gpj;

                A[static_cast<std::size_t>(i)*n + j] +=
                    w * (0.5 * Li * Lj - Ktilde[p] * gg);
                B[static_cast<std::size_t>(i)*n + j] += w * gg;
            }
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            A[static_cast<std::size_t>(j)*n + i] = A[static_cast<std::size_t>(i)*n + j];
            B[static_cast<std::size_t>(j)*n + i] = B[static_cast<std::size_t>(i)*n + j];
        }

    std::vector<double> eval, evec;
    if (!generalized_symmetric_eigen(A, B, n, eval, evec)) return out;

    // z, xi^A = eps^{AB} D_B z (with eps^{tp} = 1/sqrt(q)) and its push-forward
    // phi^i = e^i_A xi^A, for a coefficient vector.
    std::vector<std::array<std::array<double,3>,2>> tang;
    surface_tangents(surface, tang);

    auto const fields = [&](std::vector<double> const& coeff,
                            std::vector<double>& z,
                            std::vector<std::array<double,2>>& xi,
                            std::vector<std::array<double,3>>& phi) {
        z.assign(np, 0.0);
        for (int p = 0; p < np; ++p) {
            std::size_t const row = static_cast<std::size_t>(p) * nc;
            double s = 0.0;
            for (int c = 0; c < nc; ++c) s += Ym[row + c] * coeff[c];
            z[p] = s;
        }
        std::vector<double> dzt, dzp;
        detail::angular_derivatives(surface, z, dzt, dzp);

        xi.assign(np, {0.0, 0.0});
        phi.assign(np, {0.0, 0.0, 0.0});
        for (int p = 0; p < np; ++p) {
            double const inv_sq = (sq[p] > 0.0) ? 1.0 / sq[p] : 0.0;
            xi[p][0] =  dzp[p] * inv_sq;   // xi^theta
            xi[p][1] = -dzt[p] * inv_sq;   // xi^phi
            for (int i = 0; i < 3; ++i)
                phi[p][i] = tang[p][0][i] * xi[p][0] + tang[p][1][i] * xi[p][1];
        }
    };

    // Smallest eigenvalue: the least-sheared rotational field available.
    out.shear_functional = eval[0];

    std::vector<double> a(nc, 0.0);
    for (int i = 0; i < n; ++i) a[i + 1] = evec[static_cast<std::size_t>(i)*n];

    //-----------------------------------------------------------------------
    // Degenerate spectrum: the shape does not single out an axis, the angular
    // momentum does.
    //
    // The shear functional sees the intrinsic metric only. On a round sphere
    // all three rotations minimise it, and on a nearly round one they differ
    // by less than the data resolve: the Kerr horizon splits them by only
    // 4e-3 of the l = 2 eigenvalue at chi = 0.6 (2e-4 at chi = 0.3), and a
    // conformally flat horizon by less still. Taking "the smallest" then
    // returns a rotation about whatever axis the noise picked, and J comes
    // out as the projection of the spin on it -- anything down to zero.
    //
    // Among eigenvectors that tie within tolerance, every unit combination is
    // as good a Killing vector as any other, so the choice is free and is
    // made by the one thing that does distinguish them: J is linear in the
    // field, J(c) = sum_k c_k J_k, and is largest for c parallel to (J_k).
    // That is the rotation about the angular-momentum axis; the combinations
    // orthogonal to it carry none. The eigenvectors are B-orthonormal, i.e.
    // equal in integral (Dz).(Dz), which is what makes their J_k comparable.
    //
    // For an axisymmetric horizon this changes nothing but the conditioning:
    // the symmetry already puts all of J on the least-sheared vector, and the
    // maximum is stationary, so an error in the mixture enters J squared.
    // A spectrum split by more than the tolerance is left alone.
    //-----------------------------------------------------------------------
    {
        double const R2      = area / (4.0 * M_PI);
        double const lam_ref = 12.0 / (R2 * R2);

        int m = 1;
        while (m < std::min(3, n)
               && eval[m] - eval[0] < degeneracy_tolerance * lam_ref) ++m;

        if (m > 1 && static_cast<int>(geom.size()) == np) {
            std::array<double,3> Jk{0.0, 0.0, 0.0};
            std::vector<double> ck(nc, 0.0), zk;
            std::vector<std::array<double,2>> xik;
            std::vector<std::array<double,3>> phik;

            double norm2 = 0.0;
            for (int k = 0; k < m; ++k) {
                for (int i = 0; i < n; ++i)
                    ck[i + 1] = evec[static_cast<std::size_t>(i)*n + k];
                fields(ck, zk, xik, phik);
                Jk[k]  = spin_from_rotational_field(surface, geom, phik);
                norm2 += Jk[k] * Jk[k];
            }

            // A unit-norm rotation of a sphere carries J_k = chi / sqrt(128 pi/3)
            // of a hole of dimensionless spin chi; below round-off there is no
            // spin to align with, and the least-sheared vector stands.
            double const chi_scale = std::sqrt(128.0 * M_PI / 3.0);
            if (std::isfinite(norm2) && chi_scale * std::sqrt(norm2) > 1e-12) {
                double const inv = 1.0 / std::sqrt(norm2);
                std::fill(a.begin(), a.end(), 0.0);
                double lam = 0.0;
                for (int k = 0; k < m; ++k) {
                    double const w = Jk[k] * inv;
                    for (int i = 0; i < n; ++i)
                        a[i + 1] += w * evec[static_cast<std::size_t>(i)*n + k];
                    lam += w * w * eval[k];   // Rayleigh quotient of the mixture
                }
                out.shear_functional = lam;
                out.degenerate_modes = m;
            }
        }
    }

    //-----------------------------------------------------------------------
    // Normalise so that the orbits have affine period 2 pi.
    //
    // The period is area / (2 pi * span of z), so the span has to be exact: any
    // shortfall goes straight into J, and into the scale of zeta that the
    // multipoles are taken against. A sampling grid only locates the two
    // extrema -- it misses them by O(spacing^2), which was 8e-4 of the span at
    // l_max = 8 -- and refine_extremum() then finds each to round-off.
    //-----------------------------------------------------------------------
    {
        int const nth = 4 * b.n_theta() + 1;
        int const nph = 4 * b.n_phi();
        std::vector<double> ph(nph), ring(nph);
        for (int j = 0; j < nph; ++j) ph[j] = 2.0 * M_PI * j / nph;

        double zmin =  1e300, zmax = -1e300;
        double th_min = 0.0, ph_min = 0.0, th_max = 0.0, ph_max = 0.0;
        for (int i = 0; i < nth; ++i) {
            double const th = M_PI * (i + 0.5) / nth;
            b.evaluate_ring(a.data(), th, ph.data(), nph, ring.data());
            for (int j = 0; j < nph; ++j) {
                if (ring[j] < zmin) { zmin = ring[j]; th_min = th; ph_min = ph[j]; }
                if (ring[j] > zmax) { zmax = ring[j]; th_max = th; ph_max = ph[j]; }
            }
        }
        double const cell = M_PI / nth;
        zmin = detail::refine_extremum(b, a.data(), th_min, ph_min, -1.0, cell);
        zmax = detail::refine_extremum(b, a.data(), th_max, ph_max, +1.0, cell);

        double const span = zmax - zmin;
        if (!(span > 0.0)) return out;
        double scale = (area / (2.0 * M_PI)) / span;

        // Orientation: xi should circulate the same way as increasing phi.
        // For xi^phi = -d_theta z / sqrt(q), that means z decreasing with theta.
        {
            std::vector<double> ztmp(np);
            for (int p = 0; p < np; ++p) {
                std::size_t const row = static_cast<std::size_t>(p) * nc;
                double s = 0.0;
                for (int c = 0; c < nc; ++c) s += Ym[row + c] * a[c];
                ztmp[p] = s;
            }
            std::vector<double> dzt, dzp;
            detail::angular_derivatives(surface, ztmp, dzt, dzp);
            double acc = 0.0;
            for (int p = 0; p < np; ++p) acc += W[p] * (-dzt[p] / std::max(sq[p], 1e-300));
            if (acc < 0.0) scale = -scale;
        }

        for (int c = 0; c < nc; ++c) a[c] *= scale;
    }

    //-----------------------------------------------------------------------
    // Fields.
    //-----------------------------------------------------------------------
    fields(a, out.z, out.xi, out.phi);

    // Invariant coordinate.
    {
        double const R2 = area / (4.0 * M_PI);
        out.zeta.assign(np, 0.0);
        double mean = 0.0;
        for (int p = 0; p < np; ++p) mean += W[p] * out.z[p];
        mean /= area;
        for (int p = 0; p < np; ++p) out.zeta[p] = (out.z[p] - mean) / R2;
    }

    //-----------------------------------------------------------------------
    // Quality measure.
    //
    // The eigenvalue *is* the integrated shear per unit rotation,
    //     lambda = integral sigma_AB sigma^AB dA / integral xi.xi dA ,
    // since q_AB eps^{AC} eps^{BD} = q^{CD} makes xi.xi equal to (Dz).(Dz).
    // Rendered dimensionless with the areal radius it is directly comparable
    // between surfaces.
    //
    // Deliberately not the pointwise L_xi q_AB in coordinate components that
    // QuasiLocalMeasures reports: for a rotation about anything other than the
    // polar axis, xi^phi carries a cot(theta) and those components are singular
    // on the axis even when the vector field itself is perfectly regular.
    //-----------------------------------------------------------------------
    {
        double const R = std::sqrt(area / (4.0 * M_PI));
        double const lam = std::max(0.0, out.shear_functional);
        out.killing_defect = std::sqrt(lam) * R;
        out.eigenvalue_gap = (n > 1) ? (eval[1] - eval[0]) : 0.0;
    }

    out.found = true;
    return out;
}

/**
 * @brief Quasi-local spin using an approximate Killing vector.
 *
 * The isolated-horizon formalism proper: unlike the coordinate-generator
 * version in horizon_spin.hh, this makes no assumption that any coordinate
 * rotation is a symmetry of the surface. On a Kerr horizon the two agree,
 * because there a coordinate rotation *is* the Killing vector; on a distorted
 * horizon they part company and this one is the meaningful number -- provided
 * `killing_defect` is small.
 *
 * @param akv The Killing vector, from approximate_killing_vector(). Taken
 *            rather than solved for here because that solve is an
 *            eigenproblem of size (l_max+1)^2 - 1 -- by far the costliest step
 *            of the horizon diagnostics -- and a caller that also wants the
 *            field itself (for the multipoles, or for output) already has it.
 */
inline horizon_spin_akv_t horizon_spin_akv(
    strahlkoerper_t const& surface,
    std::vector<adm_point_t> const& geom,
    akv_result_t const& akv,
    double m_irr)
{
    horizon_spin_akv_t out;
    if (!akv.found) return out;

    out.valid          = true;
    out.J              = spin_from_rotational_field(surface, geom, akv.phi);
    out.killing_defect = akv.killing_defect;
    out.eigenvalue_gap = akv.eigenvalue_gap;

    if (m_irr > 0.0) {
        double const m2 = m_irr * m_irr + out.J * out.J / (4.0 * m_irr * m_irr);
        out.christodoulou_mass = std::sqrt(m2);
        if (m2 > 0.0) out.dimensionless = std::abs(out.J) / m2;
    }
    return out;
}

/// As above, solving for the Killing vector first.
inline horizon_spin_akv_t horizon_spin_akv(
    strahlkoerper_t const& surface,
    std::vector<adm_point_t> const& geom,
    std::vector<surface_point_geometry_t> const& sg,
    double m_irr)
{
    return horizon_spin_akv(surface, geom,
                            approximate_killing_vector(surface, geom, sg), m_irr);
}

}  // namespace grace

#endif  // GRACE_GEOMETRY_KILLING_VECTOR_HH
