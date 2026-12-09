/**
 * @file test_matter_binding.cpp
 * @brief Tests of the bound / unbound classification of matter and of the
 *        horizon-interior test the mass volume integrals use.
 *
 * Both are pointwise, so they are checked here against closed forms, with no
 * grid: the specific energy of a geodesic of Schwarzschild, and the interior
 * of an ellipsoid. The integral itself is checked on a grid, with a horizon
 * the finder has located, in test_horizon_manager.cpp.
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

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <grace/physics/matter_binding.hh>
#include <grace/geometry/horizon_interior.hh>
#include <grace/physics/id/kerr_schild.hh>

#include "schwarzschild_flows.hh"

#include <array>
#include <cmath>
#include <random>
#include <vector>

using namespace grace;

namespace {

/// A radial geodesic of the unit-mass hole at the origin (schwarzschild_flows.hh).
radial_geodesic_t geodesic(std::array<double,3> const& x, double E, double sign) {
    return radial_geodesic(make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0}), x, E, sign);
}

}  // namespace

TEST_CASE("u_t is minus the specific energy of a geodesic", "[matter_binding]") {
    // The quantity both criteria rest on. On a geodesic of Schwarzschild it is
    // a constant of the motion, so it must come out the same at every point
    // and for either direction of travel -- which it only does with the shift
    // term and the Lorentz factor both in place: the lapse is 0.85 and the
    // shift 0.29 at r = 5M.
    for (double E : {0.9, 1.0, 1.2, 2.5}) {
        for (double sign : {+1.0, -1.0}) {
            for (auto const& x : { std::array<double,3>{5.0, 0.0, 0.0},
                                   std::array<double,3>{1.5, -2.5, 3.0},
                                   std::array<double,3>{-2.0, 2.0, 0.5} }) {
                auto const p = geodesic(x, E, sign);
                INFO("E = " << E << ", direction " << sign << ", at (" << x[0] << ", " << x[1] << ", " << x[2] << ")");
                REQUIRE_THAT(fluid_u_t(p.metric(), p.z), Catch::Matchers::WithinRel(-E, 1e-13));

                if (E != 1.0) {
                    auto const b = matter_binding(p.metric(), 1.0, 0.0, 0.0, p.z, 1.0);
                    REQUIRE(b.unbound_geo == (E > 1.0));
                    // cold matter: the two criteria are the same
                    REQUIRE(b.unbound_bern == b.unbound_geo);
                }
            }
        }
    }
}

TEST_CASE("Matter at rest in the grid is bound, by an amount set by the lapse",
          "[matter_binding]") {
    // z = 0: the fluid moves with the Eulerian observers and u_t = -alpha.
    // This is the atmosphere, and it is why the mass integrals need a density
    // threshold: it is bound everywhere.
    auto const p = geodesic({4.0, 1.0, -2.0}, 1.0, 1.0);
    auto const b = matter_binding(p.metric(), 1.0, 0.0, 0.0, {0.0, 0.0, 0.0}, 1.0);
    REQUIRE_THAT(b.u_t, Catch::Matchers::WithinRel(-p.alp, 1e-14));
    REQUIRE_FALSE(b.unbound_geo);
    REQUIRE_FALSE(b.unbound_bern);
}

TEST_CASE("Hot matter can be unbound by its enthalpy alone", "[matter_binding]") {
    // E = 0.95: bound on a geodesic. With h = 1.1 the Bernoulli energy is
    // 1.045, enough to escape if the matter ends cold and dilute at h = 1 --
    // but not if matter of its composition has h = 1.05 there.
    auto const p = geodesic({6.0, 0.0, 0.0}, 0.95, 1.0);
    double const rho = 2.0, eps = 0.04, press = 0.12;      // h = 1 + 0.04 + 0.06

    auto const ideal = matter_binding(p.metric(), rho, eps, press, p.z, 1.0);
    REQUIRE_THAT(ideal.h, Catch::Matchers::WithinRel(1.1, 1e-14));
    REQUIRE_FALSE(ideal.unbound_geo);
    REQUIRE(ideal.unbound_bern);

    auto const tabulated = matter_binding(p.metric(), rho, eps, press, p.z, 1.05);
    REQUIRE_FALSE(tabulated.unbound_geo);
    REQUIRE_FALSE(tabulated.unbound_bern);

    // And the Bernoulli criterion never binds what a geodesic would let go.
    auto const fast = geodesic({6.0, 0.0, 0.0}, 1.01, 1.0);
    auto const b    = matter_binding(fast.metric(), rho, eps, press, fast.z, 1.0);
    REQUIRE(b.unbound_geo);
    REQUIRE(b.unbound_bern);
}

TEST_CASE("The interior of a tabulated surface is the interior of the surface",
          "[matter_binding][horizon_interior]") {
    // An ellipsoid that is not centred on the origin, and a sphere elsewhere.
    std::array<double,3> const c1{0.5, -0.2, 0.3}, axes{1.0, 1.3, 0.8};
    std::array<double,3> const c2{-4.0, 0.0, 1.0};
    double const r2 = 0.6;

    auto ellipsoid = [axes](double theta, double phi) {
        double const n[3] = { std::sin(theta) * std::cos(phi),
                              std::sin(theta) * std::sin(phi), std::cos(theta) };
        double q = 0.0;
        for (int d = 0; d < 3; ++d) q += (n[d] / axes[d]) * (n[d] / axes[d]);
        return 1.0 / std::sqrt(q);
    };
    auto const holes = make_horizon_interiors({ star_surface_t{c1, ellipsoid},
                                                star_surface_t{c2, [r2](double, double) { return r2; }} });
    REQUIRE(holes.n == 2);
    REQUIRE_THAT(holes.r_min[0], Catch::Matchers::WithinRel(0.8, 1e-12));
    REQUIRE_THAT(holes.r_max[0], Catch::Matchers::WithinRel(1.3, 1e-12));

    std::mt19937 gen(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);

    SECTION("the table reproduces the radius") {
        // Bilinear on 65 x 128 nodes: the error is second order in a spacing
        // of 0.05, far below a grid spacing.
        double worst = 0.0;
        for (int n = 0; n < 20000; ++n) {
            double const theta = std::acos(1.0 - 2.0 * u(gen)), phi = 2.0 * M_PI * u(gen);
            worst = std::max(worst, std::fabs(holes.radius(0, theta, phi) / ellipsoid(theta, phi) - 1.0));
        }
        INFO("largest relative error of the tabulated radius: " << worst);
        REQUIRE(worst < 1e-3);
        // on a node it is exact, the poles and the periodic seam included
        REQUIRE(holes.radius(0, 0.0, 0.0)  == ellipsoid(0.0, 0.0));
        REQUIRE(holes.radius(0, M_PI, 1.0) == ellipsoid(M_PI, 0.0));
        REQUIRE_THAT(holes.radius(0, 0.5 * M_PI, 2.0 * M_PI * (1.0 - 1e-13)),
                     Catch::Matchers::WithinRel(ellipsoid(0.5 * M_PI, 0.0), 1e-10));
    }

    SECTION("points are sorted into inside and outside") {
        int n_in = 0, n_out = 0;
        for (int n = 0; n < 200000; ++n) {
            double const x[3] = { -5.0 + 7.5 * u(gen), -2.0 + 4.0 * u(gen), -1.5 + 4.0 * u(gen) };

            double q = 0.0, d2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                q  += (x[d] - c1[d]) * (x[d] - c1[d]) / (axes[d] * axes[d]);
                d2 += (x[d] - c2[d]) * (x[d] - c2[d]);
            }
            // leave out the points within the table's error of either surface
            if (std::fabs(std::sqrt(q) - 1.0) < 2e-3 || std::fabs(std::sqrt(d2) / r2 - 1.0) < 2e-3) continue;

            bool const inside = q < 1.0 || d2 < r2 * r2;
            (inside ? n_in : n_out) += 1;
            REQUIRE(holes.contains(x) == inside);
        }
        // both kinds were actually tried
        REQUIRE(n_in  > 1000);
        REQUIRE(n_out > 1000);
    }

    SECTION("the centre and the axis through it are inside") {
        double const centre[3] = { c1[0], c1[1], c1[2] };
        double const above[3]  = { c1[0], c1[1], c1[2] + 0.79 };
        double const beyond[3] = { c1[0], c1[1], c1[2] + 0.81 };
        double const below[3]  = { c1[0], c1[1], c1[2] - 0.79 };
        REQUIRE(holes.contains(centre));
        REQUIRE(holes.contains(above));
        REQUIRE(holes.contains(below));
        REQUIRE_FALSE(holes.contains(beyond));
    }
}

TEST_CASE("With no horizon nothing is inside one", "[matter_binding][horizon_interior]") {
    // What the mass integrals see when the horizon finder is off or has not
    // found anything yet.
    auto const none = make_horizon_interiors({});
    double const origin[3] = {0.0, 0.0, 0.0};
    REQUIRE(none.n == 0);
    REQUIRE_FALSE(none.contains(origin));
}

TEST_CASE("The conserved momentum is the hydrodynamic plus the magnetic momentum",
          "[matter_binding][angular_momentum]") {
    // The angular momentum integral uses the momentum density the code
    // evolves. FIL's volume integral (VolumeIntegrals_GRMHD, matter_* keywords)
    // builds the same thing from the primitives, in two parts:
    //
    //     S_i^hyd = rho h W^2 v_i ,     S_i^mag = B^2 v_i - (B.v) B_i ,
    //
    // with v the Eulerian velocity and B the Eulerian field in units where the
    // magnetic energy density is B^2 / 2. Their sum is what is integrated
    // here, and D = rho W is the rest-mass density both integrate.
    auto const p = geodesic({3.0, -1.5, 2.0}, 1.3, 1.0);
    auto const metric = p.metric();

    // Not along the geodesic alone: a velocity with a tangential part, and a
    // field that is aligned with nothing.
    double const z[3] = { p.z[0] + 0.21, p.z[1] - 0.08, p.z[2] + 0.13 };
    double const B[3] = { 0.4, -0.7, 0.25 };
    double const rho = 1.7, eps = 0.3, press = 0.45;
    double const h = 1.0 + eps + press / rho;

    double W;
    grmhd_get_W(p.g, z, &W);
    double smallb[4], smallb2;
    grmhd_get_smallbu_smallb2(p.alp, p.beta, p.g, B, z, W, &smallb, &smallb2);

    double D, tau, sstar, S[3];
    grmhd_get_conserved(p.alp, p.beta, p.g, rho, press, eps, z, 0.0, W, smallb2, smallb,
                        &D, &tau, &S, &sstar);

    auto const v_low = metric.lower({z[0] / W, z[1] / W, z[2] / W});
    auto const B_low = metric.lower({B[0], B[1], B[2]});
    double B2 = 0.0, Bv = 0.0;
    for (int i = 0; i < 3; ++i) { B2 += B[i] * B_low[i]; Bv += B[i] * v_low[i]; }

    REQUIRE_THAT(D, Catch::Matchers::WithinRel(rho * W, 1e-14));
    for (int i = 0; i < 3; ++i) {
        double const S_hyd = rho * h * W * W * v_low[i];
        double const S_mag = B2 * v_low[i] - Bv * B_low[i];
        INFO("component " << i << ": hydro " << S_hyd << ", magnetic " << S_mag);
        REQUIRE_THAT(S[i], Catch::Matchers::WithinRel(S_hyd + S_mag, 1e-13));
        // and the magnetic part is not negligible in this state
        REQUIRE(std::fabs(S_mag) > 1e-3 * std::fabs(S_hyd));
    }
}
