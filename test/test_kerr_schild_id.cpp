/**
 * @file test_kerr_schild_id.cpp
 * @brief The Kerr-Schild black hole behind the "kerr_schild" initial data.
 *
 * kerr_schild_adm() turns the generated unit-mass, z-aligned solution into a
 * hole of any mass, spin vector and position. Nothing here trusts that
 * machinery to check itself: the rotation is compared with a relabelling of
 * the axes, the fields with the equations they must satisfy, and the hole as a
 * whole with what the apparent-horizon finder measures on it.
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
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <grace/geometry/horizon_finder.hh>
#include <grace/geometry/horizon_multipoles.hh>
#include <grace/geometry/strahlkoerper.hh>
#include <grace/physics/analytic_geometry.hh>
#include <grace/physics/id/kerr_schild.hh>
#include <grace/utils/spherical_harmonics.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace grace;

namespace {

using vec3 = std::array<double,3>;

struct adm_fields_t {
    double g[6], K[6], beta[3], alp;
};

adm_fields_t fields(kerr_schild_hole_t const& bh, vec3 const& x) {
    adm_fields_t f;
    double const xyz[3] = { x[0], x[1], x[2] };
    kerr_schild_adm(bh, xyz, f.g, f.alp, f.beta, f.K);
    return f;
}

/// The bare generated kernel: unit mass, at the origin, spin a along +z.
adm_fields_t bare_kernel(vec3 const& x, double a, double floor) {
    adm_fields_t f;
    double const xyz[3] = { x[0], x[1], x[2] };
    double guu[6];
    kerr_schild_adm_metric(xyz, a, floor,
                           &f.g[0], &f.g[1], &f.g[2], &f.g[3], &f.g[4], &f.g[5],
                           &guu[0], &guu[1], &guu[2], &guu[3], &guu[4], &guu[5],
                           &f.alp, &f.beta[0], &f.beta[1], &f.beta[2],
                           &f.K[0], &f.K[1], &f.K[2], &f.K[3], &f.K[4], &f.K[5]);
    return f;
}

/// Boyer-Lindquist radius of a point, in units of M.
double bl_radius(kerr_schild_hole_t const& bh, vec3 const& x) {
    double xh[3];
    for (int a = 0; a < 3; ++a) {
        xh[a] = 0.0;
        for (int i = 0; i < 3; ++i) xh[a] += bh.axes[a][i] * (x[i] - bh.centre[i]);
        xh[a] /= bh.mass;
    }
    double const R2 = xh[0]*xh[0] + xh[1]*xh[1] + xh[2]*xh[2];
    double const w  = R2 - bh.chi * bh.chi;
    return std::sqrt(0.5 * (w + std::sqrt(w * w + 4.0 * bh.chi * bh.chi * xh[2] * xh[2])));
}

/// A handful of points spread around a hole, at distances `radii` (in M).
std::vector<vec3> points_around(kerr_schild_hole_t const& bh,
                                std::vector<double> const& radii) {
    std::vector<vec3> out;
    // Directions with no component aligned to an axis or a symmetry plane.
    vec3 const dirs[] = { { 0.61,  0.35,  0.71}, {-0.42,  0.80,  0.43},
                          { 0.30, -0.55, -0.78}, {-0.75, -0.48,  0.45},
                          { 0.93,  0.21, -0.30}, { 0.12,  0.14,  0.98} };
    for (double R : radii)
        for (auto const& d : dirs) {
            double const n = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
            out.push_back({ bh.centre[0] + bh.mass * R * d[0] / n,
                            bh.centre[1] + bh.mass * R * d[1] / n,
                            bh.centre[2] + bh.mass * R * d[2] / n });
        }
    return out;
}

/// gamma^ij Gamma_{l jk}-style contractions need the Christoffel symbols of
/// the second kind, Gamma^i_jk, from an ADM point.
void christoffel(adm_point_t const& q, double G[3][3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) {
                double s = 0.0;
                for (int l = 0; l < 3; ++l)
                    s += 0.5 * q.ginv[adm_sym(i,l)]
                       * ( q.dg[j][adm_sym(l,k)] + q.dg[k][adm_sym(l,j)]
                         - q.dg[l][adm_sym(j,k)] );
                G[i][j][k] = s;
            }
}

struct constraints_t {
    double ham;       ///< R + K^2 - K_ij K^ij
    double mom[3];    ///< D_j K^j_i - D_i K
    double scale;     ///< size of the terms that cancel, for a relative test
};

/// Vacuum constraints at one point, from the metric, its first two
/// derivatives, and K_ij with its first derivatives.
constraints_t constraints(adm_point_t const& q) {
    double G[3][3][3];
    christoffel(q, G);

    // Gamma_{m kj} = gamma_ml Gamma^l_kj.
    auto lower = [&](int m, int k, int j) {
        double s = 0.0;
        for (int l = 0; l < 3; ++l) s += q.g[adm_sym(m,l)] * G[l][k][j];
        return s;
    };

    // R_ij = 1/2 g^kl (d_i d_l g_kj + d_k d_j g_il - d_i d_j g_kl - d_k d_l g_ij)
    //      + g^kl (Gamma^m_il Gamma_mkj - Gamma^m_ij Gamma_mkl).
    double ricci = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double Rij = 0.0;
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l) {
                    double const gkl = q.ginv[adm_sym(k,l)];
                    Rij += 0.5 * gkl * ( q.ddg[adm_sym(i,l)][adm_sym(k,j)]
                                       + q.ddg[adm_sym(k,j)][adm_sym(i,l)]
                                       - q.ddg[adm_sym(i,j)][adm_sym(k,l)]
                                       - q.ddg[adm_sym(k,l)][adm_sym(i,j)] );
                    for (int m = 0; m < 3; ++m)
                        Rij += gkl * ( G[m][i][l] * lower(m,k,j)
                                     - G[m][i][j] * lower(m,k,l) );
                }
            ricci += q.ginv[adm_sym(i,j)] * Rij;
        }

    // K^ij K_ij.
    double KK = 0.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l)
            KK += q.ginv[adm_sym(i,k)] * q.ginv[adm_sym(j,l)]
                * q.K[adm_sym(i,j)] * q.K[adm_sym(k,l)];

    constraints_t c{};
    c.ham   = ricci + q.K_trace * q.K_trace - KK;
    c.scale = std::abs(ricci) + q.K_trace * q.K_trace + KK;

    // D_j K^j_i - d_i K, with D_k K_ji = d_k K_ji - Gamma^m_kj K_mi - Gamma^m_ki K_jm.
    for (int i = 0; i < 3; ++i) {
        double div = 0.0;
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) {
                double D = q.dK[k][adm_sym(j,i)];
                for (int m = 0; m < 3; ++m)
                    D -= G[m][k][j] * q.K[adm_sym(m,i)] + G[m][k][i] * q.K[adm_sym(j,m)];
                div += q.ginv[adm_sym(j,k)] * D;
            }
        c.mom[i] = div - q.dK_trace[i];
    }
    return c;
}

/// Closed-form multipoles of a Kerr horizon; see test_horizon_multipoles.cpp,
/// where the same expressions are derived and checked on analytic surfaces.
horizon_multipoles_t kerr_horizon_moments(double M, double a) {
    double const rp = M + std::sqrt(M * M - a * a);
    double const R2 = rp * rp + a * a;
    double const R  = std::sqrt(R2);

    spherical_harmonic_basis_t const quad(48);   // only for its Gauss nodes

    horizon_multipoles_t out;
    for (int n = 0; n <= HORIZON_MULTIPOLE_MAX; ++n) {
        double sum_m = 0.0, sum_j = 0.0;
        for (int it = 0; it < quad.n_theta(); ++it) {
            double const c = quad.cos_theta(it);
            double const w = quad.weight(it, 0) * quad.n_phi() / (2.0 * M_PI);

            double const den    = std::pow(rp * rp + a * a * c * c, 3);
            double const ricci  = 2.0 * R2 * (rp * rp - 3.0 * a * a * c * c) / den;
            double const im_psi = -M * a * c * (3.0 * rp * rp - a * a * c * c) / den;

            double p0 = 1.0, p1 = c;
            for (int k = 1; k < n; ++k) {
                double const p2 = ((2 * k + 1) * c * p1 - k * p0) / (k + 1);
                p0 = p1;
                p1 = p2;
            }
            double const P = (n == 0) ? 1.0 : p1;

            sum_m += w * ricci  * P;
            sum_j += w * im_psi * P;
        }
        out.mass[n] =  M * std::pow(R, n + 2) / 4.0 * sum_m;
        out.spin[n] = -std::pow(R, n + 3) / 2.0 * sum_j;
    }
    out.valid = true;
    return out;
}

/// A hole with nothing aligned to the grid: mass, spin direction and position
/// are all generic.
kerr_schild_hole_t generic_hole(double chi = 0.6, double floor = 0.5) {
    // (0.36, 0.48, 0.8) is a unit vector.
    return make_kerr_schild_hole(1.3, {0.36 * chi, 0.48 * chi, 0.8 * chi},
                                 {0.4, -0.3, 0.2}, floor);
}

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("An aligned hole is the generated kernel", "[kerr_schild_id]") {
    // Spin along +z skips the rotation altogether, so a unit-mass hole at the
    // origin must reproduce the kernel to the last bit, and one of mass M the
    // kernel at the rescaled point with K_ij / M.
    for (double a : {0.0, 0.6, 0.95}) {
        auto const unit = make_kerr_schild_hole(1.0, {0.0, 0.0, a}, {0.0, 0.0, 0.0}, 0.3);
        REQUIRE(unit.aligned);
        REQUIRE(unit.chi == a);

        double const M = 2.5;
        auto const heavy = make_kerr_schild_hole(M, {0.0, 0.0, a}, {1.0, -2.0, 0.5}, 0.3);

        for (auto const& x : points_around(unit, {0.2, 1.1, 2.0, 7.0})) {
            auto const f   = fields(unit, x);
            auto const ref = bare_kernel(x, a, 0.3);
            for (int c = 0; c < 6; ++c) {
                REQUIRE(f.g[c] == ref.g[c]);
                REQUIRE(f.K[c] == ref.K[c]);
            }
            for (int d = 0; d < 3; ++d) REQUIRE(f.beta[d] == ref.beta[d]);
            REQUIRE(f.alp == ref.alp);

            vec3 const y = { 1.0 + M * x[0], -2.0 + M * x[1], 0.5 + M * x[2] };
            auto const h = fields(heavy, y);
            for (int c = 0; c < 6; ++c) {
                REQUIRE_THAT(h.g[c], Catch::Matchers::WithinAbs(ref.g[c], 1e-12));
                REQUIRE_THAT(h.K[c], Catch::Matchers::WithinAbs(ref.K[c] / M, 1e-12));
            }
            for (int d = 0; d < 3; ++d)
                REQUIRE_THAT(h.beta[d], Catch::Matchers::WithinAbs(ref.beta[d], 1e-12));
            REQUIRE_THAT(h.alp, Catch::Matchers::WithinAbs(ref.alp, 1e-12));
        }
    }
}

TEST_CASE("A tilted hole is the aligned one with its axes relabelled",
          "[kerr_schild_id]") {
    // Spin along x or y is the z-aligned solution with the axes permuted
    // cyclically, which needs no rotation matrix to write down. That makes it
    // an independent check on the one kerr_schild_adm() builds: its axes
    // differ from the permutation by a turn about the spin, which the
    // solution cannot see.
    //
    // With y^a = x^{p[a]} the hole's z axis is the grid's p[2] axis, and a
    // tensor component (a,b) of the aligned solution is component
    // (p[a], p[b]) on the grid.
    double const a = 0.7, floor = 0.4;
    int const sym[3][3] = { {0,1,2}, {1,3,4}, {2,4,5} };

    struct perm_t { int p[3]; vec3 spin; };
    for (auto const& c : { perm_t{ {1, 2, 0}, {a, 0.0, 0.0} },      // spin along x
                           perm_t{ {2, 0, 1}, {0.0, a, 0.0} } }) {  // spin along y
        auto const bh = make_kerr_schild_hole(1.0, c.spin, {0.0, 0.0, 0.0}, floor);
        REQUIRE_FALSE(bh.aligned);
        REQUIRE_THAT(bh.chi, Catch::Matchers::WithinAbs(a, 1e-15));

        for (auto const& x : points_around(bh, {0.2, 1.3, 2.2, 6.0})) {
            auto const f   = fields(bh, x);
            auto const ref = bare_kernel({ x[c.p[0]], x[c.p[1]], x[c.p[2]] }, a, floor);
            for (int i = 0; i < 3; ++i) {
                REQUIRE_THAT(f.beta[c.p[i]], Catch::Matchers::WithinAbs(ref.beta[i], 1e-13));
                for (int j = i; j < 3; ++j) {
                    REQUIRE_THAT(f.g[sym[c.p[i]][c.p[j]]],
                                 Catch::Matchers::WithinAbs(ref.g[sym[i][j]], 1e-13));
                    REQUIRE_THAT(f.K[sym[c.p[i]][c.p[j]]],
                                 Catch::Matchers::WithinAbs(ref.K[sym[i][j]], 1e-13));
                }
            }
            REQUIRE_THAT(f.alp, Catch::Matchers::WithinAbs(ref.alp, 1e-14));
        }
    }

    // Spin along -z is the +z solution with the spin reversed, and the kernel
    // is analytic in a, so it can simply be handed -a.
    auto const down = make_kerr_schild_hole(1.0, {0.0, 0.0, -a}, {0.0, 0.0, 0.0}, floor);
    REQUIRE_FALSE(down.aligned);
    for (auto const& x : points_around(down, {0.2, 1.3, 2.2, 6.0})) {
        auto const f   = fields(down, x);
        auto const ref = bare_kernel(x, -a, floor);
        for (int c = 0; c < 6; ++c) {
            REQUIRE_THAT(f.g[c], Catch::Matchers::WithinAbs(ref.g[c], 1e-13));
            REQUIRE_THAT(f.K[c], Catch::Matchers::WithinAbs(ref.K[c], 1e-13));
        }
        for (int d = 0; d < 3; ++d)
            REQUIRE_THAT(f.beta[d], Catch::Matchers::WithinAbs(ref.beta[d], 1e-13));
    }
}

TEST_CASE("The hole's axes are orthonormal and right-handed", "[kerr_schild_id]") {
    for (vec3 const chi : { vec3{0.0, 0.0, 0.5},  vec3{0.3, -0.2, 0.6},
                            vec3{-0.5, 0.5, 0.0}, vec3{0.0, 0.0, -0.9},
                            vec3{1e-9, 0.0, -0.9}, vec3{0.2, 0.1, -0.7} }) {
        auto const bh = make_kerr_schild_hole(1.0, chi);
        double const n = std::sqrt(chi[0]*chi[0] + chi[1]*chi[1] + chi[2]*chi[2]);
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double dot = 0.0;
                for (int i = 0; i < 3; ++i) dot += bh.axes[a][i] * bh.axes[b][i];
                REQUIRE_THAT(dot, Catch::Matchers::WithinAbs(a == b ? 1.0 : 0.0, 1e-14));
            }
            // The third axis is the spin direction.
            REQUIRE_THAT(bh.axes[2][a], Catch::Matchers::WithinAbs(chi[a] / n, 1e-14));
        }
        double const det =
              bh.axes[0][0] * (bh.axes[1][1]*bh.axes[2][2] - bh.axes[1][2]*bh.axes[2][1])
            - bh.axes[0][1] * (bh.axes[1][0]*bh.axes[2][2] - bh.axes[1][2]*bh.axes[2][0])
            + bh.axes[0][2] * (bh.axes[1][0]*bh.axes[2][1] - bh.axes[1][1]*bh.axes[2][0]);
        REQUIRE_THAT(det, Catch::Matchers::WithinAbs(1.0, 1e-14));
    }
}

TEST_CASE("Kerr-Schild data solve the vacuum constraints", "[kerr_schild_id]") {
    // What makes the fields initial data at all. The two constraints tie K_ij
    // to the metric through one and two derivatives, so they fail if either
    // tensor was rotated or scaled differently from the other, or if the
    // position was transformed differently from the components.
    //
    // The derivatives are centred differences of the analytic fields, which
    // leaves about 1e-7 of round-off in the second ones. The terms that have
    // to cancel are of order M / r^3, so of order one near the horizon: a
    // tensor off by a factor or a rotation fails by many orders of magnitude.
    for (double chi : {0.0, 0.6, 0.9}) {
        auto const bh = generic_hole(chi);
        kerr_schild_geometry_t const ks(bh);

        double worst_h = 0.0, worst_m = 0.0;
        for (auto const& x : points_around(bh, {1.2, 2.0, 3.5, 8.0})) {
            REQUIRE(bl_radius(bh, x) > bh.radius_floor);
            auto const c = constraints(ks.at(x));
            worst_h = std::max(worst_h, std::abs(c.ham) * bh.mass * bh.mass);
            for (int i = 0; i < 3; ++i)
                worst_m = std::max(worst_m, std::abs(c.mom[i]) * bh.mass * bh.mass);
        }
        INFO("chi = " << chi << ": Hamiltonian violation " << worst_h
             << " / M^2, momentum " << worst_m << " / M^2");
        REQUIRE(worst_h < 1e-6);
        REQUIRE(worst_m < 1e-6);
    }
}

TEST_CASE("The regularised interior does not solve the constraints",
          "[kerr_schild_id]") {
    // The counterpart of the test above, and the reason the radius floor has
    // to sit inside the horizon: below it the fields are finite but are not a
    // solution, and by a margin no differencing error could explain.
    auto const bh = generic_hole(0.6, 0.8);
    kerr_schild_geometry_t const ks(bh);
    for (auto const& x : points_around(bh, {0.5})) {
        REQUIRE(bl_radius(bh, x) < bh.radius_floor);
        auto const c = constraints(ks.at(x));
        REQUIRE(std::abs(c.ham) / c.scale > 1e-2);
    }
}

TEST_CASE("Lapse and shift make the Kerr-Schild slicing stationary",
          "[kerr_schild_id]") {
    // The constraints say nothing about the lapse and shift. Stationarity
    // does: Kerr-Schild time is a Killing time, so d_t gamma_ij = 0 and
    //     K_ij = (D_i beta_j + D_j beta_i) / (2 alpha).
    // This checks the shift vector against tensors that are transformed by
    // separate code, and fixes the sign of K_ij.
    for (double chi : {0.0, 0.6, 0.9}) {
        auto const bh = generic_hole(chi);
        kerr_schild_geometry_t const ks(bh);

        auto shift_down = [&](vec3 const& x) {
            auto const f = fields(bh, x);
            int const sym[3][3] = { {0,1,2}, {1,3,4}, {2,4,5} };
            vec3 b{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) b[i] += f.g[sym[i][j]] * f.beta[j];
            return b;
        };

        double worst = 0.0;
        double const h = 1e-5 * bh.mass;
        for (auto const& x : points_around(bh, {1.2, 2.0, 3.5, 8.0})) {
            auto const q = ks.at(x);
            auto const f = fields(bh, x);
            double G[3][3][3];
            christoffel(q, G);

            auto const b0 = shift_down(x);
            double db[3][3];   // db[i][j] = d_i beta_j
            for (int i = 0; i < 3; ++i) {
                auto xp = x; xp[i] += h;
                auto xm = x; xm[i] -= h;
                auto const bp = shift_down(xp);
                auto const bm = shift_down(xm);
                for (int j = 0; j < 3; ++j) db[i][j] = (bp[j] - bm[j]) / (2.0 * h);
            }
            for (int i = 0; i < 3; ++i)
                for (int j = i; j < 3; ++j) {
                    double lie = db[i][j] + db[j][i];
                    for (int m = 0; m < 3; ++m) lie -= 2.0 * G[m][i][j] * b0[m];
                    worst = std::max(worst,
                        std::abs(lie / (2.0 * f.alp) - q.K[adm_sym(i,j)]) * bh.mass);
                }
        }
        INFO("chi = " << chi << ": largest M |K_ij - Lie_beta gamma_ij / 2 alpha| = " << worst);
        REQUIRE(worst < 1e-6);
    }
}

TEST_CASE("The radius floor changes nothing outside it and keeps the ring finite",
          "[kerr_schild_id]") {
    double const chi = 0.8;
    auto const lo = generic_hole(chi, 0.2);
    auto const hi = generic_hole(chi, 0.7);

    // Outside both floors the data are the exact solution, floor or no floor.
    for (auto const& x : points_around(lo, {1.2, 1.6, 4.0})) {
        REQUIRE(bl_radius(lo, x) > 0.7);
        auto const a = fields(lo, x);
        auto const b = fields(hi, x);
        for (int c = 0; c < 6; ++c) {
            REQUIRE(a.g[c] == b.g[c]);
            REQUIRE(a.K[c] == b.K[c]);
        }
        for (int d = 0; d < 3; ++d) REQUIRE(a.beta[d] == b.beta[d]);
        REQUIRE(a.alp == b.alp);
    }

    // The ring itself, the disc inside it and the centre, where the solution
    // without a floor is singular or undefined. In the hole's frame these are
    // (a, 0, 0), (a/2, 0, 0) and the origin.
    for (double rho : {chi, 0.5 * chi, 0.0}) {
        vec3 x;
        for (int i = 0; i < 3; ++i)
            x[i] = lo.centre[i] + lo.mass * rho * lo.axes[0][i];
        auto const f = fields(lo, x);
        INFO("rho = " << rho << " M: alp = " << f.alp << ", g_xx = " << f.g[0]
             << ", K_xx = " << f.K[0]);
        for (int c = 0; c < 6; ++c) {
            REQUIRE(std::isfinite(f.g[c]));
            REQUIRE(std::isfinite(f.K[c]));
        }
        for (int d = 0; d < 3; ++d) REQUIRE(std::isfinite(f.beta[d]));
        REQUIRE(f.alp > 0.0);
        REQUIRE(f.alp < 1.0);

        // And not merely finite: below the floor the fields are smooth, so
        // the value on the disc is the mean of the values just either side of
        // it. (They vary quickly there, over a length floor^2 / a, so the two
        // sides themselves differ from it at first order.)
        adm_fields_t side[2];
        for (int k = 0; k < 2; ++k) {
            vec3 y = x;
            for (int i = 0; i < 3; ++i)
                y[i] += (k == 0 ? -1.0 : 1.0) * 1e-7 * lo.mass * lo.axes[2][i];
            side[k] = fields(lo, y);
        }
        for (int c = 0; c < 6; ++c) {
            REQUIRE_THAT(0.5 * (side[0].g[c] + side[1].g[c]),
                         Catch::Matchers::WithinAbs(f.g[c], 1e-7));
            REQUIRE_THAT(0.5 * (side[0].K[c] + side[1].K[c]),
                         Catch::Matchers::WithinAbs(f.K[c], 1e-7));
        }
    }
}

TEST_CASE("The horizon of a tilted, displaced hole is found with the right "
          "mass and spin vector", "[kerr_schild_id][horizon]") {
    // The whole hole against the whole finder. Nothing about this horizon is
    // aligned with the coordinates the surface is expanded in: the spheroid is
    // tilted, so its shape has every azimuthal mode, and the surface is
    // centred off the hole. What comes back has to be the mass and the spin
    // vector that went into the initial data.
    //
    // The errors measured here are 2e-9 in the area, 2e-11 in the spin vector,
    // 7e-9 or better in the Killing-vector spin and 2e-7 in the multipoles,
    // for either spin.
    struct case_t { double chi; int l_max; double tol; };
    for (auto const k : { case_t{0.6, 12, 1e-7}, case_t{0.9, 16, 1e-7} }) {
        auto const bh = generic_hole(k.chi);
        kerr_schild_geometry_t const ks(bh);
        double const M = bh.mass;
        auto const J = ks.angular_momentum();

        geometry_provider_t const geom =
            [&ks](std::vector<vec3> const& pts, std::vector<adm_point_t>& out) {
                out = ks.at(pts);
                return true;
            };

        // A sphere a little larger than the horizon, centred off the hole.
        strahlkoerper_t s(k.l_max,
                          { bh.centre[0] + 0.05 * M, bh.centre[1] - 0.04 * M,
                            bh.centre[2] + 0.03 * M },
                          1.15 * ks.horizon_radius());
        horizon_config_t cfg;
        cfg.tolerance      = 1e-10;
        cfg.max_iterations = 60;
        auto const r = find_horizon(s, geom, cfg);

        INFO("chi = " << k.chi << ", l_max = " << k.l_max << ": status "
             << to_string(r.status) << " after " << r.iterations
             << " iterations, residual " << r.residual);
        REQUIRE(r.found);

        // The surface lies on the tilted spheroid.
        double worst_shape = 0.0;
        auto const pts = s.collocation_points();
        for (auto const& p : pts)
            worst_shape = std::max(worst_shape,
                std::abs(bl_radius(bh, p) * M - ks.horizon_radius()));
        INFO("largest distance from r = r_+: " << worst_shape);
        REQUIRE(worst_shape < k.tol * M);

        INFO("area " << r.area << " (exact " << ks.horizon_area() << ")");
        REQUIRE_THAT(r.area, Catch::Matchers::WithinRel(ks.horizon_area(), k.tol));
        REQUIRE_THAT(r.irreducible_mass,
                     Catch::Matchers::WithinRel(ks.irreducible_mass(), k.tol));

        // Spin vector, direction included.
        INFO("J = (" << r.spin.J[0] << ", " << r.spin.J[1] << ", " << r.spin.J[2]
             << "), exact (" << J[0] << ", " << J[1] << ", " << J[2] << ")");
        for (int d = 0; d < 3; ++d)
            REQUIRE_THAT(r.spin.J[d], Catch::Matchers::WithinAbs(J[d], 1e-9 * M * M));

        // Approximate-Killing-vector spin and the mass built from it.
        INFO("AKV J = " << r.spin_akv.J << " (exact " << k.chi * M * M
             << "), Christodoulou mass " << r.spin_akv.christodoulou_mass);
        REQUIRE(r.spin_akv.valid);
        REQUIRE_THAT(std::abs(r.spin_akv.J),
                     Catch::Matchers::WithinRel(k.chi * M * M, k.tol));
        REQUIRE_THAT(r.spin_akv.christodoulou_mass,
                     Catch::Matchers::WithinRel(M, k.tol));
        REQUIRE_THAT(r.spin_akv.dimensionless,
                     Catch::Matchers::WithinAbs(k.chi, k.tol));

        // Multipoles, in units of the mass.
        auto const exact = kerr_horizon_moments(M, k.chi * M);
        REQUIRE(r.multipoles.valid);
        for (int n = 0; n <= HORIZON_MULTIPOLE_MAX; ++n) {
            double const unit_m = std::pow(M, n + 1);
            double const unit_j = std::pow(M, n + 1);
            INFO("M_" << n << " = " << r.multipoles.mass[n] << " (exact "
                 << exact.mass[n] << "), J_" << n << " = " << r.multipoles.spin[n]
                 << " (exact " << exact.spin[n] << ")");
            REQUIRE_THAT(r.multipoles.mass[n] / unit_m,
                         Catch::Matchers::WithinAbs(exact.mass[n] / unit_m, 20 * k.tol));
            REQUIRE_THAT(std::abs(r.multipoles.spin[n]) / unit_j,
                         Catch::Matchers::WithinAbs(std::abs(exact.spin[n]) / unit_j, 20 * k.tol));
        }
    }
}
