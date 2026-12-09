/**
 * @file schwarzschild_flows.hh
 * @brief Exact flows on a Schwarzschild hole, in GRACE's variables, for tests.
 *
 * Radial geodesics of a non-spinning hole in Kerr-Schild coordinates, and the
 * stationary accretion flow built from them. Several tests check a diagnostic
 * against these -- the horizon fluxes, the sphere fluxes of bh_diagnostics, the
 * bound / unbound classification -- so the formulas live here once.
 *
 * With s^2 = 2M/r, a radial geodesic of specific energy E has
 *
 *     u^r = +- sqrt(E^2 - 1 + s^2),
 *     u^t = (E^2 (1 + s^2) + s^4) / (E - s^2 u^r),
 *
 * and u_t = -E. The second is (E + s^2 u^r) / (1 - s^2) written so that it is
 * regular on the horizon for infall; for E = 1 falling in it is the familiar
 * (1 + s + s^2) / (1 + s).
 *
 * Everything a diagnostic can get wrong is non-trivial here: the lapse is
 * 1/sqrt(1 + 2M/r), the shift is of order one, the metric is not conformally
 * flat, and the Lorentz factor differs from one.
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

#ifndef GRACE_TEST_SCHWARZSCHILD_FLOWS_HH
#define GRACE_TEST_SCHWARZSCHILD_FLOWS_HH

#include <grace/physics/horizon_flux_integrand.hh>
#include <grace/physics/id/kerr_schild.hh>
#include <grace/utils/metric_utils.hh>

#include <array>
#include <cmath>

namespace grace {

/// The geometry and the four-velocity of a radial geodesic at one point.
struct radial_geodesic_t {
    double g[6];                ///< spatial metric
    double alp;                 ///< lapse
    double beta[3];             ///< shift
    double r;                   ///< areal radius
    double ur, ut;              ///< u^r and u^t in Kerr-Schild coordinates
    std::array<double,3> z;     ///< GRACE's velocity variable, W v^i = u^i + u^t beta^i

    metric_array_t metric() const {
        return metric_array_t{ {g[0], g[1], g[2], g[3], g[4], g[5]},
                               {beta[0], beta[1], beta[2]}, alp };
    }
};

/**
 * @brief A radial geodesic of specific energy `E` of the non-spinning hole
 *        `bh`, at the point `xyz`, moving outward (`sign = +1`) or inward (-1).
 */
inline radial_geodesic_t radial_geodesic(kerr_schild_hole_t const& bh,
                                         std::array<double,3> const& xyz,
                                         double E, double sign)
{
    radial_geodesic_t f;
    double const x[3] = { xyz[0], xyz[1], xyz[2] };
    double K[6];
    kerr_schild_adm(bh, x, f.g, f.alp, f.beta, K);

    double const d[3] = { x[0] - bh.centre[0], x[1] - bh.centre[1], x[2] - bh.centre[2] };
    f.r = std::sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);

    double const s2 = 2.0 * bh.mass / f.r;
    f.ur = sign * std::sqrt(E * E - 1.0 + s2);
    f.ut = (E * E * (1.0 + s2) + s2 * s2) / (E - s2 * f.ur);
    for (int i = 0; i < 3; ++i) f.z[i] = f.ur * d[i] / f.r + f.ut * f.beta[i];
    return f;
}

/// Dust accreting onto the hole, at one point: the geodesic and the primitives.
struct dust_infall_t {
    radial_geodesic_t flow;
    mhd_primitives_t  prims;
};

/**
 * @brief Dust released from rest at infinity and falling radially into the
 *        hole, threaded by a monopole field along the flow.
 *
 * The flow is stationary, so `rho = Mdot / (4 pi r^2 |u^r|)`, and each
 * particle has E = -u_t = 1. The field is *F^{rt} = C / r^2, i.e. the Eulerian
 * `B^i = alpha C x^i / r^3`; flowing along the field lines the fluid sees no
 * electric field, so the field carries no energy flux and the two do not
 * interact. Through any closed surface around the hole
 *
 *     Mdot = mdot,  Edot = -mdot,  Edot_em = 0,
 *     Phi = 2 pi C  (half the absolute flux),  signed flux = 4 pi C.
 */
inline dust_infall_t dust_infall_at(kerr_schild_hole_t const& bh,
                                    std::array<double,3> const& xyz,
                                    double mdot, double C)
{
    dust_infall_t out;
    out.flow = radial_geodesic(bh, xyz, 1.0, -1.0);
    auto const& f = out.flow;

    out.prims     = mhd_primitives_t{};
    out.prims.rho = mdot / (4.0 * M_PI * f.r * f.r * std::fabs(f.ur));
    for (int i = 0; i < 3; ++i) {
        out.prims.z[i] = f.z[i];
        out.prims.B[i] = f.alp * C * (xyz[i] - bh.centre[i]) / (f.r * f.r * f.r);
    }
    return out;
}

}  // namespace grace

#endif  // GRACE_TEST_SCHWARZSCHILD_FLOWS_HH
