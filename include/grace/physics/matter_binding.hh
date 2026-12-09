/**
 * @file matter_binding.hh
 * @brief Whether a fluid element is gravitationally bound.
 *
 * Two criteria, both in terms of the covariant time component of the fluid
 * four-velocity, which is conserved along geodesics of a stationary spacetime
 * and equals minus the specific energy at infinity:
 *
 *  - geodesic:   `u_t < -1`. The element escapes if it moves on a geodesic
 *    from here on, i.e. if pressure does no further work on it.
 *  - Bernoulli:  `h u_t < -h_inf`. The element escapes if its enthalpy is
 *    converted into kinetic energy on the way out, ending cold and dilute with
 *    the enthalpy `h_inf` of matter of its composition: 1 for an ideal gas or
 *    a piecewise polytrope, a function of the electron fraction for a
 *    tabulated equation of state (enthalpy_at_infinity.hh). That is not the
 *    smallest enthalpy in the table, which lies at nuclear density and is only
 *    the c2p's bracket: with it as the threshold, bound matter counts as
 *    unbound.
 *
 * The Bernoulli criterion unbinds at least as much as the geodesic one
 * (`h >= h_inf`). Neither means anything inside a horizon.
 *
 * The outflow fluxes through a sphere (outflow_diagnostics) and the volume
 * integrals of bound and unbound mass (bound_mass.hh) both classify matter
 * with this one function, so the two can be compared directly: unbound mass
 * that leaves through a sphere disappears from the volume inside it.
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

#ifndef GRACE_PHYSICS_MATTER_BINDING_HH
#define GRACE_PHYSICS_MATTER_BINDING_HH

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/utils/metric_utils.hh>
#include <grace/physics/grmhd_subexpressions.hh>

#include <Kokkos_Core.hpp>

#include <array>

namespace grace {

/**
 * @brief Covariant time component of the fluid four-velocity.
 *
 * From GRACE's velocity variable `z^i = W v^i`:
 * `u_t = -alpha W + beta_i z^i`, with `W = sqrt(1 + z_i z^i)`.
 */
GRACE_HOST_DEVICE inline
double fluid_u_t(metric_array_t const& metric, std::array<double,3> const& z)
{
    double W;
    grmhd_get_W(metric._g.data(), z.data(), &W);
    return metric.contract_vec_vec(metric._beta, z) - W * metric.alp();
}

/// Binding of one fluid element.
struct matter_binding_t {
    double u_t;          ///< covariant time component of the four-velocity
    double h;            ///< specific enthalpy, 1 + eps + P / rho
    bool unbound_geo;    ///< `u_t < -1`
    bool unbound_bern;   ///< `h u_t < -h_inf`
};

/**
 * @brief Classify a fluid element as bound or unbound.
 *
 * @param metric physical metric, shift and lapse.
 * @param rho    rest-mass density.
 * @param eps    specific internal energy.
 * @param press  pressure.
 * @param z      `W v^i`, GRACE's velocity variable.
 * @param h_inf  specific enthalpy this matter has once it is cold and dilute,
 *               far from the source: `grace::eos::get().enthalpy_at_infinity(Y_e)`
 *               (enthalpy_at_infinity.hh). It depends on the composition, so
 *               it is a value per fluid element. It is not the smallest
 *               enthalpy of the table, which the c2p uses as a bracket.
 */
GRACE_HOST_DEVICE inline
matter_binding_t matter_binding(metric_array_t const& metric,
                                double rho, double eps, double press,
                                std::array<double,3> const& z, double h_inf)
{
    matter_binding_t out;
    out.u_t          = fluid_u_t(metric, z);
    out.h            = 1.0 + eps + press / rho;
    out.unbound_geo  = out.u_t < -1.0;
    out.unbound_bern = out.h * out.u_t < -h_inf;
    return out;
}

}  // namespace grace

#endif  // GRACE_PHYSICS_MATTER_BINDING_HH
