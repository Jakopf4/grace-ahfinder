/**
 * @file horizon_flux_integrand.hh
 * @brief Pointwise MHD flux integrands on a closed surface inside a slice.
 *
 * The accretion rate, energy flux, angular-momentum flux and magnetic flux all
 * come from the same handful of quantities: the fluid four-velocity, the
 * magnetic four-vector b^mu, and the stress tensor built from them,
 *
 *     T^mu_nu = (rho h + b^2) u^mu u_nu + (p + b^2/2) delta^mu_nu - b^mu b_nu.
 *
 * This header contracts them with the normal of a surface and nothing else:
 * the caller supplies the unit normal, and applies the measure. For a rate per
 * unit *coordinate* time that measure is `alpha dA`, because
 *
 *     sqrt(-g) dS_i (coordinate)  =  alpha sqrt(gamma) dS_i  =  alpha s_i dA,
 *
 * with `s_i` the unit normal covector and `dA` the proper area element.
 *
 * A surface that moves through the coordinates sweeps conserved quantities up
 * as well as having them flow through it. With `w^i` its coordinate velocity,
 * the rate of change of what it encloses is the flux of
 *
 *     J^i - J^t w^i
 *
 * for each conserved current J, so only the normal component `w_n = w^i s_i`
 * enters. It is zero for a surface at rest, which is the default.
 *
 * Conventions for the fluid and the field are GRACE's own, the ones the
 * evolution uses (grmhd_subexpressions.hh): `z^i = W v^i` is the Valencia
 * velocity times the Lorentz factor, and `B^i` is the field measured by the
 * Eulerian observer, so
 *
 *     u^t = W / alpha,              u^i = z^i - (W / alpha) beta^i,
 *     b^t = B^i u_i / alpha,        b^i = (B^i + alpha b^t u^i) / W.
 *
 * Two callers: the apparent-horizon fluxes (horizon_fluxes.hh), on the horizon
 * itself, and bh_diagnostics (bh_sphere_fluxes.hh), on a coordinate sphere.
 * They differ only in the normal and the measure.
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

#ifndef GRACE_PHYSICS_HORIZON_FLUX_INTEGRAND_HH
#define GRACE_PHYSICS_HORIZON_FLUX_INTEGRAND_HH

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/utils/inline.h>
#include <grace/utils/metric_utils.hh>
#include <grace/physics/grmhd_subexpressions.hh>

#include <array>

namespace grace {

/// Primitive state at one point, in the form the flux integrands want.
struct mhd_primitives_t {
    double rho, eps, press;
    double z[3];   ///< Valencia z^i = W v^i, as stored in ZVEC*
    double B[3];   ///< cell-centred Eulerian B^i
};

/**
 * @brief The pointwise integrands, contracted with the surface normal.
 *
 * Multiply by `alpha dA` and sum. Signs: `mdot` is the rest mass *entering*
 * the surface, while `edot` and `ldot` are the energy and angular momentum
 * *leaving* it -- the convention of bh_diagnostics and of the GRMHD accretion
 * literature it follows. So a hole swallowing ordinary matter has
 * `mdot > 0`, `edot < 0`, and for prograde matter `ldot < 0`; energy
 * extracted from the hole shows up as a *positive* contribution to `edot`.
 */
struct flux_integrand_t {
    double mdot;    ///< -rho (u^n - u^t w_n)
    double edot;    ///< -(T^n_t - T^t_t w_n)
    double ldot;    ///< +(T^n_phi - T^t_phi w_n)
    double edot_em; ///< the electromagnetic part of edot
    double ldot_em; ///< the electromagnetic part of ldot
    double phi_B;   ///< (1/2)|b^n u^t - b^t u^n| = (1/2)|B^i s_i| / alpha
    double b_n;     ///< b^n itself, signed
};

/**
 * @brief Flux integrands through a surface element.
 *
 * @param metric  metric, shift and lapse at the point.
 * @param p       primitives at the point.
 * @param normal  the unit outward normal **covector** `s_i`, normalised with
 *                the spatial metric (`gamma^ij s_i s_j = 1`). It is contracted
 *                with the upper-index `u^i` and `b^i`, so it has to be the
 *                lower-index normal: `s^i` gives the wrong answer wherever
 *                the metric is not the identity.
 * @param phi_gen the generator of the rotation whose angular momentum is
 *                measured, as a vector `phi^i = d x^i / d phi`. Used only for
 *                `ldot`.
 * @param w_n     normal coordinate velocity of the surface, `w^i s_i`. Zero
 *                for a surface at rest.
 */
GRACE_HOST_DEVICE inline
flux_integrand_t flux_integrand(metric_array_t const& metric,
                                mhd_primitives_t const& p,
                                double const normal[3],
                                double const phi_gen[3],
                                double const w_n = 0.0)
{
    double const alp = metric.alp();

    // The Lorentz factor and, below, the comoving field are the evolution's
    // own routines, so the fluxes cannot drift from what is evolved.
    double W;
    grmhd_get_W(metric._g.data(), p.z, &W);
    double const u0 = W / alp;

    // u^i = W (v^i - beta^i / alpha) = z^i - u^t beta^i.
    std::array<double,4> const uU{{
        u0,
        p.z[0] - u0 * metric.beta(0),
        p.z[1] - u0 * metric.beta(1),
        p.z[2] - u0 * metric.beta(2) }};
    auto const uD = metric.lower_4vec(uU);

    // b^mu from the Eulerian field: b^t = B^i u_i / alpha, and
    // b^i = (B^i + alpha b^t u^i) / W.
    double bU[4], bsq;
    grmhd_get_smallbu_smallb2(alp, metric._beta.data(), metric._g.data(),
                              p.B, p.z, W, &bU, &bsq);
    double const b0 = bU[0], b1 = bU[1], b2 = bU[2], b3 = bU[3];

    auto const bD = metric.lower_4vec({b0, b1, b2, b3});

    // Normal components, and the same relative to the moving surface.
    double const un = normal[0] * uU[1] + normal[1] * uU[2] + normal[2] * uU[3];
    double const bn = normal[0] * b1    + normal[1] * b2    + normal[2] * b3;
    double const un_rel = un - u0 * w_n;
    double const bn_rel = bn - b0 * w_n;

    double const u_phi = phi_gen[0] * uD[1] + phi_gen[1] * uD[2] + phi_gen[2] * uD[3];
    double const b_phi = phi_gen[0] * bD[1] + phi_gen[1] * bD[2] + phi_gen[2] * bD[3];
    // delta^i_phi s_i: the isotropic pressure pushes on the surface along
    // phi wherever the normal has a component along the rotation. It
    // integrates to zero over a surface that is axisymmetric about the
    // rotation axis, and only there.
    double const s_phi = phi_gen[0] * normal[0] + phi_gen[1] * normal[1] + phi_gen[2] * normal[2];

    double const rhoh  = p.rho + p.rho * p.eps + p.press;
    double const p_em  = 0.5 * bsq;
    double const p_tot = p.press + p_em;

    flux_integrand_t out;
    out.mdot  = -p.rho * un_rel;
    // T^n_t - T^t_t w_n; the pressure enters only through delta^t_t.
    out.edot  = -((rhoh + bsq) * un_rel * uD[0] - bn_rel * bD[0] - p_tot * w_n);
    // T^n_phi - T^t_phi w_n; the pressure enters only through delta^n_phi.
    out.ldot  =  ((rhoh + bsq) * un_rel * u_phi - bn_rel * b_phi + p_tot * s_phi);
    // The stress tensor splits additively, so the EM part is the same
    // expression with the fluid's rho h and p dropped. The matter part is the
    // difference; it is not reported separately because one subtraction
    // recovers it.
    out.edot_em = -(bsq * un_rel * uD[0] - bn_rel * bD[0] - p_em * w_n);
    out.ldot_em =  (bsq * un_rel * u_phi - bn_rel * b_phi + p_em * s_phi);
    // *F^{it} s_i = b^n u^t - b^t u^n, which is B^i s_i / alpha identically.
    // The flux is a property of the surface at an instant, not a rate, so the
    // surface's velocity does not enter.
    out.phi_B =  0.5 * Kokkos::fabs(bn * u0 - b0 * un);
    out.b_n   =  bn;
    return out;
}

}  // namespace grace

#endif  // GRACE_PHYSICS_HORIZON_FLUX_INTEGRAND_HH
