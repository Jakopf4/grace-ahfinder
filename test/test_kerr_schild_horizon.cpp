/**
 * @file test_kerr_schild_horizon.cpp
 * @brief "kerr_schild" initial data on the grid, seen by the horizon finder.
 *
 * The end-to-end counterpart of test_kerr_schild_id.cpp. There the hole is
 * evaluated in closed form; here it goes through everything a run does with
 * it: the initial-data kernel, the conversion to the evolved variables, ghost
 * zones, refinement boundaries and reflection, and back out through the
 * interpolation the finder samples the grid with. The hole is read from the
 * parameter file, so one executable serves every configuration, and what the
 * finder measures is compared with the mass and spin vector the parameters
 * asked for.
 *
 * Accuracy is set by the grid: see the resolution notes in
 * configs/kerr_schild_tilted.yaml and configs/kerr_schild_spin_zsym.yaml.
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
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <grace/config/config_parser.hh>
#include <grace/geometry/grid_geometry_provider.hh>
#include <grace/geometry/horizon_finder.hh>
#include <grace/geometry/strahlkoerper.hh>
#include <grace/physics/analytic_geometry.hh>
#include <grace/physics/id/kerr_schild.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace grace;

namespace {

using vec3 = std::array<double,3>;

/// The hole the parameter file asks for.
kerr_schild_hole_t hole_from_parameters() {
    REQUIRE(get_param<std::string>("grmhd", "id_type") == "kerr_schild");
    return make_kerr_schild_hole(
        get_param<double>("grmhd", "kerr_schild", "mass"),
        { get_param<double>("grmhd", "kerr_schild", "spin_x"),
          get_param<double>("grmhd", "kerr_schild", "spin_y"),
          get_param<double>("grmhd", "kerr_schild", "spin_z") },
        { get_param<double>("grmhd", "kerr_schild", "center_x"),
          get_param<double>("grmhd", "kerr_schild", "center_y"),
          get_param<double>("grmhd", "kerr_schild", "center_z") },
        get_param<double>("grmhd", "kerr_schild", "radius_floor"));
}

/// A surface on the exact horizon of the hole.
strahlkoerper_t exact_horizon(kerr_schild_geometry_t const& ks, int l_max) {
    strahlkoerper_t s(l_max, ks.centre(), ks.horizon_radius());
    std::vector<double> h(s.n_points());
    for (int it = 0; it < s.basis().n_theta(); ++it)
        for (int ip = 0; ip < s.basis().n_phi(); ++ip)
            h[s.basis().point_index(it, ip)] =
                ks.horizon_coordinate_radius(s.basis().theta(it), s.basis().phi(ip));
    s.coefficients() = s.project(h);
    return s;
}

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("Kerr-Schild initial data on the grid are the analytic solution",
          "[kerr_schild_horizon]") {
    // Sampled where the finder will look, on the horizon. The metric and K_ij
    // there are of order one, and a hole set up with the wrong spin vector,
    // mass or position would differ by that much.
    kerr_schild_geometry_t const ks(hole_from_parameters());
    double const M = ks.mass();

    auto const s     = exact_horizon(ks, 8);
    auto const pts   = s.collocation_points();
    auto const exact = ks.at(pts);

    grid_geometry_provider_t provider(true, 6);
    std::vector<adm_point_t> grid;
    REQUIRE(provider(pts, grid));

    double worst_g = 0.0, worst_K = 0.0, worst_dg = 0.0;
    for (std::size_t p = 0; p < pts.size(); ++p)
        for (int c = 0; c < ADM_NSYM; ++c) {
            worst_g = std::max(worst_g, std::abs(grid[p].g[c] - exact[p].g[c]));
            worst_K = std::max(worst_K, std::abs(grid[p].K[c] - exact[p].K[c]) * M);
            for (int k = 0; k < 3; ++k)
                worst_dg = std::max(worst_dg,
                    std::abs(grid[p].dg[k][c] - exact[p].dg[k][c]) * M);
        }
    WARN("largest error on the horizon: metric " << worst_g << ", M K_ij " << worst_K
         << ", M d_k gamma_ij " << worst_dg);
    // Measured: 4e-6, 2e-5 and 9e-5 for the tilted hole at dx = M / 5.6;
    // 2e-5, 1e-4 and 6e-4 for chi = 0.9 at dx = M / 6.8.
    REQUIRE(worst_g  < 1e-4);
    REQUIRE(worst_K  < 5e-4);
    REQUIRE(worst_dg < 3e-3);
}

TEST_CASE("The horizon of Kerr-Schild initial data has the mass and spin that "
          "were set", "[kerr_schild_horizon]") {
    auto const bh = hole_from_parameters();
    kerr_schild_geometry_t const ks(bh);
    double const M   = bh.mass;
    double const chi = bh.chi;
    auto const J     = ks.angular_momentum();

    grid_geometry_provider_t provider(true, 6);
    geometry_provider_t const geom = [&provider](auto const& pts, auto& out) {
        return provider(pts, out);
    };

    // A sphere a little larger than the horizon, centred off the hole.
    strahlkoerper_t s(8, { bh.centre[0] + 0.03 * M, bh.centre[1] - 0.02 * M, bh.centre[2] },
                      1.1 * ks.horizon_radius());

    horizon_config_t cfg;
    cfg.tolerance      = 1e-3 / M;   // grid floor; Theta carries an inverse length
    cfg.max_iterations = 40;

    auto const r = find_horizon(s, geom, cfg);

    INFO("status " << to_string(r.status) << " after " << r.iterations
         << " iterations, residual " << r.residual);
    REQUIRE(r.found);

    // The tolerances below are five to ten times what these grids give. For
    // the tilted hole (chi = 0.6, dx = M / 5.6) the errors are 9e-5 in the
    // area, 5e-7 in the spin vector, 3e-6 in the Killing-vector spin and 4e-5
    // in chi; for chi = 0.9 behind the reflecting boundary (dx = M / 6.8),
    // 1e-4, 2e-5, 2e-5 and 6e-5.

    // Mass.
    INFO("area " << r.area << " (exact " << ks.horizon_area() << "), M_irr "
         << r.irreducible_mass << " (exact " << ks.irreducible_mass() << ")");
    REQUIRE_THAT(r.area, Catch::Matchers::WithinRel(ks.horizon_area(), 1e-3));
    REQUIRE_THAT(r.irreducible_mass,
                 Catch::Matchers::WithinRel(ks.irreducible_mass(), 5e-4));

    // The surface found is the tilted spheroid r = r_+.
    double worst_shape = 0.0;
    for (auto const& x : s.collocation_points()) {
        // Boyer-Lindquist radius of x, in units of M.
        double xh[3];
        for (int a = 0; a < 3; ++a) {
            xh[a] = 0.0;
            for (int i = 0; i < 3; ++i) xh[a] += bh.axes[a][i] * (x[i] - bh.centre[i]);
            xh[a] /= M;
        }
        double const w = xh[0]*xh[0] + xh[1]*xh[1] + xh[2]*xh[2] - chi * chi;
        double const rbl =
            std::sqrt(0.5 * (w + std::sqrt(w * w + 4.0 * chi * chi * xh[2] * xh[2])));
        worst_shape = std::max(worst_shape, std::abs(rbl - ks.horizon_radius() / M));
    }
    INFO("largest distance of the surface from r = r_+: " << worst_shape << " M");
    REQUIRE(worst_shape < 1e-3);

    // Spin vector: magnitude and direction.
    INFO("J = (" << r.spin.J[0] << ", " << r.spin.J[1] << ", " << r.spin.J[2]
         << "), exact (" << J[0] << ", " << J[1] << ", " << J[2] << ")");
    for (int d = 0; d < 3; ++d)
        REQUIRE_THAT(r.spin.J[d], Catch::Matchers::WithinAbs(J[d], 2e-4 * M * M));

    // Killing-vector spin and the Christodoulou mass, which must come back as
    // the mass parameter.
    INFO("AKV: J = " << r.spin_akv.J << " (exact " << chi * M * M << "), chi = "
         << r.spin_akv.dimensionless << " (exact " << chi << "), M = "
         << r.spin_akv.christodoulou_mass << " (exact " << M << ")");
    REQUIRE(r.spin_akv.valid);
    WARN("horizon found in " << r.iterations << " iterations, residual " << r.residual
         << ". Relative errors: area " << r.area / ks.horizon_area() - 1.0
         << ", shape " << worst_shape
         << ", J vector (" << (r.spin.J[0] - J[0]) / (M * M) << ", "
         << (r.spin.J[1] - J[1]) / (M * M) << ", " << (r.spin.J[2] - J[2]) / (M * M)
         << "), Killing-vector J " << (std::abs(r.spin_akv.J) - chi * M * M) / (M * M)
         << ", chi " << r.spin_akv.dimensionless - chi
         << ", Christodoulou mass " << r.spin_akv.christodoulou_mass / M - 1.0);
    REQUIRE_THAT(std::abs(r.spin_akv.J), Catch::Matchers::WithinAbs(chi * M * M, 2e-4 * M * M));
    REQUIRE_THAT(r.spin_akv.dimensionless, Catch::Matchers::WithinAbs(chi, 5e-4));
    REQUIRE_THAT(r.spin_akv.christodoulou_mass, Catch::Matchers::WithinRel(M, 3e-4));
}
