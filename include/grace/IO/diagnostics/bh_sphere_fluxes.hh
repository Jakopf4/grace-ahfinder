/**
 * @file bh_sphere_fluxes.hh
 * @brief Flux integrands of bh_diagnostics at one point of a detector sphere.
 *
 * bh_diagnostics integrates the accretion rate, the energy and angular-momentum
 * fluxes and the magnetic flux over a coordinate sphere. What it needs at each
 * point is the stress tensor contracted with the sphere's normal -- the algebra
 * of horizon_flux_integrand.hh, shared with the apparent-horizon fluxes -- and
 * the three things that are particular to a coordinate sphere: which way is
 * "out", what the rotation generator is, and the measure. They are collected
 * here, free of the detector and of the grid, so they can be checked against
 * flows whose rates are known.
 *
 * A rate per unit coordinate time through the sphere r = const is
 *
 *     integral  sqrt(-g) (J^i - J^t w^i) d_i r  dtheta dphi ,
 *
 * with `d_i r` the gradient of the sphere's radial coordinate and `w^i` the
 * coordinate velocity of the sphere, zero unless the detector follows a moving
 * hole.
 *
 *  - On a grid in Cartesian coordinates the sphere is x^2 + y^2 + z^2 = r^2
 *    about the detector's centre, so `d_i r = x_i / r` *measured from that
 *    centre*, and `sqrt(-g) = alpha sqrt(gamma) r^2 sin(theta)`.
 *  - In Cartesian Kerr-Schild coordinates the detector is a surface of
 *    constant Kerr-Schild radius, `d_i r` is the gradient of that radius, and
 *    `sqrt(-g) = (r^2 + a^2 cos^2 theta) sin(theta)` exactly.
 *
 * The `sin(theta)` belongs to the quadrature weight and is not included here.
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

#ifndef GRACE_IO_BH_SPHERE_FLUXES_HH
#define GRACE_IO_BH_SPHERE_FLUXES_HH

#include <grace_config.h>

#include <grace/physics/horizon_flux_integrand.hh>
#include <grace/utils/metric_utils.hh>

#include <algorithm>
#include <array>
#include <cmath>

namespace grace {

/// Where a detector is at one time.
struct detector_state_t {
    std::array<double,3> centre{0.0, 0.0, 0.0};
    double radius = 0.0;
    double time   = 0.0;
};

/// The two most recent *distinct* positions of a detector.
struct detector_history_t {
    detector_state_t last, before;
    bool has_last   = false;
    bool has_before = false;
};

/// Coordinate velocity of a detector: of its centre, and of its radius.
struct detector_motion_t {
    std::array<double,3> velocity{0.0, 0.0, 0.0};
    double rdot = 0.0;
};

/**
 * @brief Fold a detector's current position into its history and return its
 *        velocity.
 *
 * A detector that follows a hole does not move continuously: it is re-placed
 * whenever its target is located again and sits still in between. Its velocity
 * is therefore the difference of its last two distinct positions over the time
 * between them, held until the next move.
 *
 *  - A detector that never moves has zero velocity, so fixed detectors are
 *    unaffected.
 *  - A displacement larger than the detector itself is taken to be a re-seed
 *    rather than motion, and starts the history afresh.
 *  - A detector that has stopped -- it has sat still for more than twice the
 *    interval between its last two moves -- is at rest again.
 */
inline detector_motion_t track_detector_motion(detector_history_t& h,
                                               detector_state_t const& now)
{
    if (!h.has_last) {
        h.last     = now;
        h.has_last = true;
        return {};
    }

    bool const moved = now.centre != h.last.centre || now.radius != h.last.radius;
    if (moved && now.time > h.last.time) {
        double d2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            double const d = now.centre[i] - h.last.centre[i];
            d2 += d * d;
        }
        double const size = std::max(now.radius, h.last.radius);
        if (d2 > size * size) {
            h.last       = now;
            h.has_before = false;
            return {};
        }
        h.before     = h.last;
        h.last       = now;
        h.has_before = true;
    }

    if (!h.has_before) return {};

    double const dt = h.last.time - h.before.time;
    if (!(dt > 0.0) || now.time - h.last.time > 2.0 * dt) return {};

    detector_motion_t m;
    for (int i = 0; i < 3; ++i)
        m.velocity[i] = (h.last.centre[i] - h.before.centre[i]) / dt;
    m.rdot = (h.last.radius - h.before.radius) / dt;
    return m;
}

/**
 * @brief Flux integrands at one point of a detector sphere, measure included.
 *
 * Multiply by the quadrature weight `sin(theta) dtheta dphi` and sum. The
 * result is the pointwise integrand of horizon_flux_integrand.hh with every
 * entry multiplied by the sphere's measure; bh_diagnostics reports `mdot`,
 * `edot`, `ldot` and `phi_B`.
 *
 * @param metric physical metric, shift and lapse at the point.
 * @param prims  primitives at the point.
 * @param r      radius of the detector: the coordinate radius about its centre,
 *               or the Kerr-Schild radius when `is_cks`.
 * @param theta  polar angle of the point on the detector.
 * @param phi    azimuthal angle of the point on the detector.
 * @param x      position of the point **relative to the detector's centre**.
 *               The radial direction is taken from it, so a detector that is
 *               not centred on the origin needs the offset removed.
 * @param is_cks whether the coordinates are Cartesian Kerr-Schild.
 * @param spin   Kerr parameter `a`; used only when `is_cks`.
 * @param motion velocity of the detector. Ignored when `is_cks`, where the
 *               hole and the detector are fixed.
 */
GRACE_HOST_DEVICE inline
flux_integrand_t bh_sphere_fluxes_at(metric_array_t const& metric,
                                     mhd_primitives_t const& prims,
                                     double r, double theta, double phi,
                                     std::array<double,3> const& x,
                                     bool is_cks, double spin,
                                     detector_motion_t const& motion = {})
{
    double const sth = Kokkos::sin(theta);
    double const sph = Kokkos::sin(phi);
    double const cph = Kokkos::cos(phi);

    // d_i r, the rotation generator d x^i / d phi, the measure sqrt(-g) /
    // sin(theta), and the rate at which the sphere's own radial coordinate
    // sweeps past a fixed point, w^i d_i r.
    double dr[3], phi_gen[3], measure, w_r;
    if (is_cks) {
        double const a2   = spin * spin;
        double const rad2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
        double const r2   = r * r;
        double const den  = 2.0 * r2 - rad2 + a2;

        dr[0] = r * x[0] / den;
        dr[1] = r * x[1] / den;
        dr[2] = (r * x[2] + a2 * x[2] / r) / den;

        phi_gen[0] = (-r * sph - spin * cph) * sth;
        phi_gen[1] = ( r * cph - spin * sph) * sth;
        phi_gen[2] = 0.0;

        double const ac = spin * Kokkos::cos(theta);
        measure = r2 + ac * ac;
        w_r     = 0.0;
    } else {
        dr[0] = x[0] / r;
        dr[1] = x[1] / r;
        dr[2] = x[2] / r;

        phi_gen[0] = -r * sph * sth;
        phi_gen[1] =  r * cph * sth;
        phi_gen[2] = 0.0;

        // sqrt(-g) = alpha sqrt(gamma): the lapse makes it a rate per unit
        // coordinate time.
        measure = metric.alp() * metric.sqrtg() * r * r;
        w_r     = motion.velocity[0] * dr[0] + motion.velocity[1] * dr[1]
                + motion.velocity[2] * dr[2] + motion.rdot;
    }

    auto out = flux_integrand(metric, prims, dr, phi_gen, w_r);
    out.mdot    *= measure;
    out.edot    *= measure;
    out.ldot    *= measure;
    out.edot_em *= measure;
    out.ldot_em *= measure;
    out.phi_B   *= measure;
    out.b_n     *= measure;
    return out;
}

}  // namespace grace

#endif  // GRACE_IO_BH_SPHERE_FLUXES_HH
