/**
 * @file test_horizon_multipoles.cpp
 * @brief Tests for the horizon mass and angular-momentum multipoles.
 *
 * The two normalisations are exact identities and are checked as such:
 * `M_0 = M` follows from Gauss-Bonnet fixing the integral of Rtilde at 8 pi,
 * and `J_1 = J` because `P'_1 = 1` reduces that integral to the spin itself.
 * Everything else is checked through symmetry, which for Kerr is exact:
 * equatorial reflection kills the odd mass moments and the even spin moments.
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

#include <grace/geometry/horizon_multipoles.hh>
#include <grace/physics/analytic_geometry.hh>

#include <cmath>
#include <vector>

using namespace grace;

namespace {

struct kerr_case_t {
    strahlkoerper_t                       surface;
    std::vector<adm_point_t>              geom;
    std::vector<surface_point_geometry_t> sg;
    akv_result_t                          akv;
    horizon_spin_akv_t                    spin;
    horizon_multipoles_t                  mp;
};

kerr_case_t build(double a, int l_max = 16) {
    kerr_schild_geometry_t ks(1.0, a);
    strahlkoerper_t s(l_max, {0.0, 0.0, 0.0}, ks.horizon_radius());

    std::vector<double> h(s.n_points());
    for (int it = 0; it < s.basis().n_theta(); ++it)
        for (int ip = 0; ip < s.basis().n_phi(); ++ip)
            h[s.basis().point_index(it, ip)] =
                ks.horizon_coordinate_radius(s.basis().theta(it), s.basis().phi(ip));
    s.coefficients() = s.project(h);

    kerr_case_t c{ s, {}, {}, {}, {}, {} };
    c.geom = ks.at(c.surface.collocation_points());
    c.sg   = surface_geometry(c.surface, c.geom);
    c.akv  = approximate_killing_vector(c.surface, c.geom, c.sg);
    double const m_irr = c.surface.irreducible_mass(c.geom);
    c.spin = horizon_spin_akv(c.surface, c.geom, c.sg, m_irr);
    c.mp   = horizon_multipoles(c.surface, c.geom, c.sg, c.akv,
                                c.spin.christodoulou_mass);
    return c;
}

/// Closed-form multipoles of a Kerr horizon.
///
/// On the horizon the invariant coordinate is zeta = cos(theta) in the
/// Boyer-Lindquist angle, and dA = R^2 dzeta dphi with R^2 = r_+^2 + a^2. With
/// Psi_2 = -M / (r_+ - i a zeta)^3 the 2-Ricci scalar is -4 Re Psi_2, and one
/// integration by parts turns the spin integrand into Im Psi_2:
///
///     M_n =  (M R^(n+2) / 4) int Rtilde   P_n(zeta) dzeta
///     J_n = -(  R^(n+3) / 2) int Im Psi_2 P_n(zeta) dzeta
///
/// Both integrands are rational in zeta with poles at +-i r_+ / a, off the
/// real axis, so Gauss-Legendre quadrature converges geometrically and 49
/// nodes are far more than needed for any spin used here.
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

            // P_n by its three-term recurrence.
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

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("M_0 is the mass and J_1 is the spin", "[horizon_multipoles]") {
    // Both are identities, not approximations: M_0 reduces to M through
    // Gauss-Bonnet, and J_1 reduces to J because P'_1 = 1.  They therefore tie
    // the multipole quadrature to the area and spin integrals computed
    // independently elsewhere.
    for (double a : {0.0, 0.4, 0.8}) {
        auto const c = build(a);
        REQUIRE(c.mp.valid);

        INFO("a=" << a << " M_0 = " << c.mp.mass[0]
             << " (M = " << c.spin.christodoulou_mass << "), J_1 = "
             << c.mp.spin[1] << " (J = " << c.spin.J << ")");
        REQUIRE_THAT(c.mp.mass[0],
                     Catch::Matchers::WithinRel(c.spin.christodoulou_mass, 1e-6));
        REQUIRE_THAT(c.mp.spin[1], Catch::Matchers::WithinAbs(c.spin.J, 1e-8));
    }
}

TEST_CASE("Kerr multipoles match the closed form", "[horizon_multipoles]") {
    // Every moment of a Kerr horizon is known in closed form, so this checks
    // the whole chain at once -- Ricci scalar, spin density, the normalisation
    // of the Killing vector and the scale of zeta -- against numbers the code
    // had no part in producing.
    //
    // The symmetry and sign tests below cannot do that. A zeta that is too
    // large by eps satisfies all of them while shifting M_n by ~eps M R^n, and
    // that is how a 4e-4 error in the Killing vector's normalisation once put
    // the wrong sign on M_6 at a = 0.6 without failing a single test.
    //
    // The tolerances follow the resolution: the faster the spin, the more
    // harmonics its horizon needs. At l_max = 16 the worst moment is off by
    // 1e-7 up to a = 0.6 and by 5e-6 at a = 0.8; a = 0.9 needs l_max = 24 to
    // get back to 1e-7.
    struct spin_case_t { double a; int l_max; double tol; };
    for (auto const k : { spin_case_t{0.3, 16, 1e-6}, spin_case_t{0.6, 16, 1e-6},
                          spin_case_t{0.8, 16, 2e-5}, spin_case_t{0.9, 24, 1e-6} }) {
        auto const c     = build(k.a, k.l_max);
        auto const exact = kerr_horizon_moments(1.0, k.a);
        REQUIRE(c.mp.valid);

        // The reference has to pass the same two identities as the code.
        REQUIRE_THAT(exact.mass[0], Catch::Matchers::WithinAbs(1.0, 1e-13));
        REQUIRE_THAT(exact.spin[1], Catch::Matchers::WithinAbs(k.a, 1e-13));

        for (int n = 0; n <= HORIZON_MULTIPOLE_MAX; ++n) {
            INFO("a=" << k.a << " l_max=" << k.l_max
                 << ": M_" << n << " = " << c.mp.mass[n] << " (exact " << exact.mass[n]
                 << "), J_" << n << " = " << c.mp.spin[n] << " (exact " << exact.spin[n] << ")");
            REQUIRE_THAT(c.mp.mass[n], Catch::Matchers::WithinAbs(exact.mass[n], k.tol));
            REQUIRE_THAT(c.mp.spin[n], Catch::Matchers::WithinAbs(exact.spin[n], k.tol));
        }
    }
}

TEST_CASE("Equatorial symmetry kills the odd mass and even spin moments",
          "[horizon_multipoles]") {
    // A Kerr horizon is symmetric under zeta -> -zeta.  P_n is odd for odd n,
    // so the odd mass moments must vanish; P'_n is odd for even n, so the even
    // spin moments must vanish.  Nothing in the implementation enforces this,
    // which makes it a genuine test of the invariant coordinate.
    for (double a : {0.4, 0.8}) {
        auto const c = build(a);
        REQUIRE(c.mp.valid);

        double const scale = c.spin.christodoulou_mass;
        for (int n = 1; n <= HORIZON_MULTIPOLE_MAX; n += 2) {
            INFO("a=" << a << " odd mass moment M_" << n << " = " << c.mp.mass[n]);
            REQUIRE_THAT(c.mp.mass[n] / scale, Catch::Matchers::WithinAbs(0.0, 1e-6));
        }
        for (int n = 0; n <= HORIZON_MULTIPOLE_MAX; n += 2) {
            INFO("a=" << a << " even spin moment J_" << n << " = " << c.mp.spin[n]);
            REQUIRE_THAT(c.mp.spin[n], Catch::Matchers::WithinAbs(0.0, 1e-6));
        }
    }
}

TEST_CASE("A Schwarzschild horizon has no higher moments",
          "[horizon_multipoles]") {
    // A round horizon is fully described by M_0: every higher moment measures
    // distortion, and there is none.
    auto const c = build(0.0);
    REQUIRE(c.mp.valid);

    REQUIRE_THAT(c.mp.mass[0], Catch::Matchers::WithinRel(1.0, 1e-6));

    // Compared as dimensionless distortions M_n / (M R^n): the R^n in the
    // normalisation amplifies a fixed relative error by R per order, so the raw
    // moments look progressively worse with n while the underlying accuracy is
    // constant.
    //
    // This is the sharpest available check on the scale of zeta. A round
    // horizon has no preferred axis, so the solver returns whichever one its
    // round-off picks -- in general not the polar axis -- and a relative error
    // eps in the scale of zeta appears as eps in every even moment, because
    // P_n(+-1) = 1. They sit near 1e-9, the level at which the three lowest
    // eigenvalues are degenerate.
    double const R = c.surface.areal_radius(c.geom);
    double const M = c.spin.christodoulou_mass;

    for (int n = 1; n <= HORIZON_MULTIPOLE_MAX; ++n) {
        double const norm = M * std::pow(R, n);
        INFO("M_" << n << " = " << c.mp.mass[n]
             << " (dimensionless " << c.mp.mass[n] / norm << "), J_" << n
             << " = " << c.mp.spin[n]);
        REQUIRE_THAT(c.mp.mass[n] / norm, Catch::Matchers::WithinAbs(0.0, 1e-7));
        REQUIRE_THAT(c.mp.spin[n] / norm, Catch::Matchers::WithinAbs(0.0, 1e-7));
    }
}

TEST_CASE("The mass quadrupole grows negative with spin",
          "[horizon_multipoles]") {
    // A spinning horizon is oblate, so its mass quadrupole is negative and its
    // magnitude increases with spin.  This is the moment that actually
    // quantifies horizon distortion, which is what the multipoles are for.
    double previous = 1.0;
    for (double a : {0.0, 0.3, 0.6, 0.8}) {
        auto const c = build(a);
        REQUIRE(c.mp.valid);

        INFO("a=" << a << " M_2 = " << c.mp.mass[2]);
        if (a > 0.0) REQUIRE(c.mp.mass[2] < 0.0);
        REQUIRE(c.mp.mass[2] < previous);
        previous = c.mp.mass[2];
    }
    REQUIRE(previous < -0.5);   // clearly distorted at a = 0.8
}

TEST_CASE("Multipoles are unavailable without a Killing vector",
          "[horizon_multipoles]") {
    // The invariant coordinate comes from the AKV, so a failed solve must
    // report no multipoles rather than silently producing moments against an
    // arbitrary coordinate -- the same guard QuasiLocalMeasures applies with
    // qlm_have_killing_vector.
    auto c = build(0.4, 8);
    akv_result_t bad;                 // found == false
    auto const mp = horizon_multipoles(c.surface, c.geom, c.sg, bad, 1.0);
    REQUIRE_FALSE(mp.valid);
}
