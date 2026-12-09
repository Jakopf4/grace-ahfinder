/**
 * @file test_horizon_fluxes.cpp
 * @brief Flux integrals over a horizon surface, against closed forms.
 *
 * Every case here has an answer that is known independently of the
 * implementation: uniform radial infall through a sphere, the flux of a
 * monopole field through any surface enclosing it, and the two identities that
 * must hold whatever the matter does -- a static fluid accretes nothing, and
 * the signed magnetic flux through a closed surface vanishes.
 *
 * Those are flat-space cases with unit lapse and no shift, and on their own
 * they cannot tell a normal with the wrong index from the right one, nor see a
 * missing lapse or a four-velocity built without its Lorentz factor: all three
 * are the identity there. So the cases that carry the weight are the ones in
 * curved space -- dust falling into a Schwarzschild hole in Kerr-Schild
 * coordinates, whose accretion rate is the same through every closed surface
 * around the hole -- and the pointwise ones that rebuild the stress tensor
 * from scratch on an arbitrary metric.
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

#include <grace/geometry/horizon_fluxes.hh>
#include <grace/IO/diagnostics/bh_sphere_fluxes.hh>
#include <grace/utils/spherical_harmonics.hh>
#include <grace/physics/analytic_geometry.hh>
#include <grace/physics/grmhd_subexpressions.hh>
#include <grace/physics/id/kerr_schild.hh>

#include "schwarzschild_flows.hh"

#include <array>
#include <cmath>
#include <vector>

using namespace grace;

namespace {

/// Flat space at every collocation point.
std::vector<adm_point_t> flat_geometry(int npoints) {
    adm_point_t f{};
    f.g[ADM_XX] = f.g[ADM_YY] = f.g[ADM_ZZ] = 1.0;
    f.ginv[ADM_XX] = f.ginv[ADM_YY] = f.ginv[ADM_ZZ] = 1.0;
    f.sqrt_det_g = 1.0;
    return std::vector<adm_point_t>(static_cast<std::size_t>(npoints), f);
}

/// Matter built pointwise from the Cartesian position of each collocation point.
template <typename F>
std::vector<matter_point_t> matter_from(strahlkoerper_t const& s, F&& fill) {
    auto const pts = s.collocation_points();
    std::vector<matter_point_t> m(pts.size());
    for (std::size_t p = 0; p < pts.size(); ++p) {
        m[p].alp   = 1.0;
        m[p].valid = true;
        fill(pts[p], m[p]);
    }
    return m;
}

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("Uniform radial infall gives the closed-form accretion rate",
          "[horizon_fluxes]") {
    // rho = rho0, fluid falling inward at Valencia speed v through a sphere of
    // radius R in flat space:  Mdot = 4 pi R^2 rho0 W v, with z = W v.
    double const R    = 2.0;
    double const rho0 = 0.125;
    double const v    = 0.4;
    double const W    = 1.0 / std::sqrt(1.0 - v * v);

    strahlkoerper_t s(8, {0.0, 0.0, 0.0}, R);
    auto const geom = flat_geometry(s.n_points());

    auto const matter = matter_from(s, [&](std::array<double,3> const& x,
                                           matter_point_t& m) {
        double const r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        m.rho = rho0;
        for (int d = 0; d < 3; ++d) m.z[d] = -(W * v) * x[d] / r;   // inward
    });

    auto const f = horizon_fluxes(s, geom, matter, {0.0, 0.0, 0.0});
    REQUIRE(f.valid);

    double const expect = 4.0 * M_PI * R * R * rho0 * W * v;
    INFO("mdot = " << f.mdot << ", expected " << expect);
    REQUIRE_THAT(f.mdot, Catch::Matchers::WithinRel(expect, 1e-10));
    REQUIRE(f.mdot > 0.0);   // inflow is positive, by convention
}

TEST_CASE("A static fluid accretes nothing", "[horizon_fluxes]") {
    strahlkoerper_t s(6, {0.0, 0.0, 0.0}, 1.7);
    auto const geom = flat_geometry(s.n_points());

    auto const matter = matter_from(s, [](std::array<double,3> const&,
                                          matter_point_t& m) {
        m.rho = 1.0;   // dense, but going nowhere
    });

    auto const f = horizon_fluxes(s, geom, matter, {0.0, 0.0, 0.0});
    REQUIRE(f.valid);
    REQUIRE_THAT(f.mdot, Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("Magnetic flux through a closed surface obeys its identities",
          "[horizon_fluxes]") {
    strahlkoerper_t s(8, {0.0, 0.0, 0.0}, 1.5);
    auto const geom = flat_geometry(s.n_points());
    double const C = 0.7;

    SECTION("a monopole gives 4 pi C through any enclosing surface") {
        // B^i = C x^i / r^3 is divergence-free away from the origin, so the
        // signed flux is the same through every surface enclosing it. This
        // tests the normal and the proper area element together.
        auto const matter = matter_from(s, [&](std::array<double,3> const& x,
                                               matter_point_t& m) {
            double const r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
            double const r3 = r * r * r;
            for (int d = 0; d < 3; ++d) m.B[d] = C * x[d] / r3;
        });

        auto const f = horizon_fluxes(s, geom, matter, {0.0, 0.0, 0.0});
        REQUIRE(f.valid);
        REQUIRE_THAT(f.phi_B_signed,
                     Catch::Matchers::WithinRel(4.0 * M_PI * C, 1e-10));
    }

    SECTION("an odd field cancels, and the absolute flux does not") {
        // Separating the signed flux from the absolute one needs a field whose
        // normal component is odd across the equator. A hard sign flip will not
        // do: with an odd theta count the Gauss-Legendre grid puts a node
        // *exactly* on the equator, so a discontinuity there is resolved by
        // whichever side the tie-break picks and one whole ring fails to
        // cancel. Weighting by cos(theta) instead is smooth and vanishes on the
        // node itself.
        //
        //   B^i = C cos(theta) x^i / r^4   ->   B^i s_i = C cos(theta) / R^3
        //   signed:   0 exactly, by symmetry of the nodes about mu = 0
        //   absolute: (C/R^3) * R^2 * 2 pi * int |mu| dmu = 2 pi C / R
        double const R = 1.5;
        auto const matter = matter_from(s, [&](std::array<double,3> const& x,
                                               matter_point_t& m) {
            double const r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
            double const r4 = r * r * r * r;
            double const mu = x[2] / r;
            for (int d = 0; d < 3; ++d) m.B[d] = mu * C * x[d] / r4;
        });

        auto const f = horizon_fluxes(s, geom, matter, {0.0, 0.0, 0.0});
        REQUIRE(f.valid);
        REQUIRE_THAT(f.phi_B_signed, Catch::Matchers::WithinAbs(0.0, 1e-10));
        // In a fluid at rest b^i reduces to B^i and b^0 vanishes, so
        // phi_B = (1/2) integral |B.s| dA.
        //
        // Loose on purpose. |cos(theta)| has a kink at the equator, and Gauss-
        // Legendre is only algebraically accurate on a non-smooth integrand --
        // ~2% at nine nodes, falling as the node count squared. That is a
        // property of the absolute value in the Blandford-Znajek definition,
        // not of this code, and it is worth having on record: phi_B on a real
        // horizon is quadrature-limited wherever B changes sign across the
        // surface. The *signed* flux above, which is the identity that has to
        // hold, is exact to 1e-10.
        REQUIRE_THAT(f.phi_B,
                     Catch::Matchers::WithinRel(M_PI * C / R, 0.03));
    }
}

TEST_CASE("Matter parity carries B as a pseudovector", "[horizon_fluxes]") {
    // Under a reflection of axis a, a true vector flips its a-component and
    // keeps the others; a pseudovector does exactly the opposite. Getting this
    // backwards would corrupt the magnetic flux on every equatorially
    // symmetric run and leave mdot looking perfectly healthy.
    matter_point_t m{};
    m.rho = 2.0; m.eps = 0.5; m.press = 0.25; m.alp = 0.8;
    m.z[0] = 1.0; m.z[1] = 2.0; m.z[2] = 3.0;
    m.beta[0] = 4.0; m.beta[1] = 5.0; m.beta[2] = 6.0;
    m.B[0] = 7.0; m.B[1] = 8.0; m.B[2] = 9.0;

    SECTION("single z reflection") {
        auto q = m;
        detail::reflect_matter_point(q, 1u << 2);

        // Scalars untouched.
        REQUIRE(q.rho == m.rho);
        REQUIRE(q.eps == m.eps);
        REQUIRE(q.press == m.press);
        REQUIRE(q.alp == m.alp);
        // Vectors: only the z component flips.
        REQUIRE(q.z[0] ==  m.z[0]);
        REQUIRE(q.z[1] ==  m.z[1]);
        REQUIRE(q.z[2] == -m.z[2]);
        REQUIRE(q.beta[2] == -m.beta[2]);
        // Pseudovector: z survives, x and y flip.
        REQUIRE(q.B[0] == -m.B[0]);
        REQUIRE(q.B[1] == -m.B[1]);
        REQUIRE(q.B[2] ==  m.B[2]);
    }

    SECTION("two reflections restore the pseudovector to the vector rule") {
        // The extra factor a pseudovector picks up is the determinant of the
        // reflection, (-1)^(number of folded axes), so an even number of folds
        // makes B transform like z again.
        auto q = m;
        detail::reflect_matter_point(q, (1u << 0) | (1u << 2));
        for (int d = 0; d < 3; ++d) {
            INFO("component " << d);
            REQUIRE(q.B[d] == q.z[d] / m.z[d] * m.B[d]);
        }
    }

    SECTION("a zero mask is the identity") {
        auto q = m;
        detail::reflect_matter_point(q, 0u);
        for (int d = 0; d < 3; ++d) {
            REQUIRE(q.z[d] == m.z[d]);
            REQUIRE(q.B[d] == m.B[d]);
        }
    }
}

//---------------------------------------------------------------------------
// Pointwise: the integrand on an arbitrary metric
//---------------------------------------------------------------------------

namespace {

/// An arbitrary, deliberately unremarkable state: a non-diagonal metric, a
/// shift, a lapse away from one, a fluid moving fast enough that W is not 1.
struct pointwise_state_t {
    double g[6]   = {1.1, 0.05, -0.02, 1.3, 0.07, 0.9};
    double beta[3] = {0.30, -0.20, 0.25};
    double alp     = 0.7;
    double rho = 3.0, eps = 0.4, press = 0.9;
    double z[3] = {0.6, -0.9, 0.5};
    double B[3] = {0.7, 0.2, -0.5};

    metric_array_t metric() const {
        return metric_array_t{ {g[0], g[1], g[2], g[3], g[4], g[5]},
                               {beta[0], beta[1], beta[2]}, alp };
    }
    mhd_primitives_t prims() const {
        return mhd_primitives_t{ rho, eps, press, {z[0], z[1], z[2]},
                                 {B[0], B[1], B[2]} };
    }
};

using mat4 = std::array<std::array<double,4>,4>;

/// g_{mu nu} from the 3+1 pieces, written out rather than taken from
/// metric_array_t so the check does not lean on the code under test.
mat4 four_metric(pointwise_state_t const& s) {
    double const gam[3][3] = { {s.g[0], s.g[1], s.g[2]},
                               {s.g[1], s.g[3], s.g[4]},
                               {s.g[2], s.g[4], s.g[5]} };
    double bl[3] = {0, 0, 0}, b2 = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) bl[i] += gam[i][j] * s.beta[j];
        b2 += bl[i] * s.beta[i];
    }
    mat4 g{};
    g[0][0] = -s.alp * s.alp + b2;
    for (int i = 0; i < 3; ++i) {
        g[0][i+1] = g[i+1][0] = bl[i];
        for (int j = 0; j < 3; ++j) g[i+1][j+1] = gam[i][j];
    }
    return g;
}

double dot4(mat4 const& g, std::array<double,4> const& a, std::array<double,4> const& b) {
    double acc = 0;
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 4; ++n) acc += g[m][n] * a[m] * b[n];
    return acc;
}

}  // namespace

TEST_CASE("The integrand builds a unit four-velocity and GRACE's own b^mu",
          "[horizon_fluxes]") {
    // The two pieces everything else is assembled from. They are read back
    // through the integrand itself -- rho u^i from mdot with a coordinate
    // normal, b^i from b_n -- so what is tested is what the fluxes use.
    pointwise_state_t const s;
    auto const metric = s.metric();
    auto const g4     = four_metric(s);
    double const no_rotation[3] = {0.0, 0.0, 0.0};

    double W2 = 1.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) W2 += g4[i+1][j+1] * s.z[i] * s.z[j];
    double const W = std::sqrt(W2);
    REQUIRE(W > 1.5);   // otherwise a missing Lorentz factor would not show

    std::array<double,4> u{{ W / s.alp, 0.0, 0.0, 0.0 }}, b{};
    for (int i = 0; i < 3; ++i) {
        double e[3] = {0.0, 0.0, 0.0}; e[i] = 1.0;
        auto p = s.prims();
        auto const fi = flux_integrand(metric, p, e, no_rotation);
        u[i+1] = -fi.mdot / s.rho;
        b[i+1] = fi.b_n;
    }

    SECTION("u^mu is a unit timelike vector whatever the shift and W") {
        // u^i = z^i - (W/alpha) beta^i. Dropping the W -- as the coordinate
        // sphere diagnostics do -- leaves u.u = -0.018 for this state.
        REQUIRE_THAT(dot4(g4, u, u), Catch::Matchers::WithinAbs(-1.0, 1e-13));
        for (int i = 0; i < 3; ++i)
            REQUIRE_THAT(u[i+1], Catch::Matchers::WithinRel(
                s.z[i] - (W / s.alp) * s.beta[i], 1e-14));
    }

    SECTION("b^mu is the one the evolution uses") {
        double sb[4], sb2;
        grmhd_get_smallbu_smallb2(s.alp, s.beta, s.g, s.B, s.z, W, &sb, &sb2);
        for (int i = 0; i < 3; ++i) {
            INFO("component " << i);
            REQUIRE_THAT(b[i+1], Catch::Matchers::WithinRel(sb[i+1], 1e-13));
        }
        // b^t is fixed by orthogonality, b.u = 0, and with it b^2.
        b[0] = sb[0];
        REQUIRE_THAT(dot4(g4, b, u),  Catch::Matchers::WithinAbs(0.0, 1e-13));
        REQUIRE_THAT(dot4(g4, b, b),  Catch::Matchers::WithinRel(sb2, 1e-13));
    }

    SECTION("the magnetic flux integrand is the Eulerian field over the lapse") {
        // *F^{it} d_i = b^n u^t - b^t u^n = B^i d_i / alpha, for any direction
        // and any fluid velocity. A b^mu that is off by a factor of the lapse
        // gives B.d here instead.
        double const d[3] = {0.3, -0.6, 0.74};
        auto const fi = flux_integrand(metric, s.prims(), d, no_rotation);
        double const Bd = s.B[0]*d[0] + s.B[1]*d[1] + s.B[2]*d[2];
        REQUIRE_THAT(fi.phi_B, Catch::Matchers::WithinRel(0.5 * std::fabs(Bd) / s.alp, 1e-13));
    }
}

TEST_CASE("The integrand is the stress tensor contracted with the normal",
          "[horizon_fluxes]") {
    // T^mu_nu = (rho h + b^2) u^mu u_nu + (p + b^2/2) delta^mu_nu - b^mu b_nu,
    // assembled here as a full 4x4 array and contracted the long way, against
    // the closed forms in the integrand -- including the two terms that are
    // easy to lose: the pressure in T^n_phi, present whenever the normal has a
    // component along the rotation, and everything multiplying the surface's
    // own velocity.
    pointwise_state_t const s;
    auto const g4 = four_metric(s);

    double W2 = 1.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) W2 += g4[i+1][j+1] * s.z[i] * s.z[j];
    double const W = std::sqrt(W2);

    std::array<double,4> u{{ W / s.alp, 0, 0, 0 }};
    for (int i = 0; i < 3; ++i) u[i+1] = s.z[i] - (W / s.alp) * s.beta[i];
    double sb[4], sb2;
    grmhd_get_smallbu_smallb2(s.alp, s.beta, s.g, s.B, s.z, W, &sb, &sb2);
    std::array<double,4> const b{{ sb[0], sb[1], sb[2], sb[3] }};

    std::array<double,4> ud{}, bd{};
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 4; ++n) {
        ud[m] += g4[m][n] * u[n];
        bd[m] += g4[m][n] * b[n];
    }

    double const normal[3]  = {0.3, -0.6, 0.74};     // need not be unit
    double const phi_gen[3] = {-1.2, 0.8, 0.15};
    std::array<double,4> const n4{{ 0.0, normal[0], normal[1], normal[2] }};
    std::array<double,4> const xi_t{{ 1.0, 0.0, 0.0, 0.0 }};
    std::array<double,4> const xi_phi{{ 0.0, phi_gen[0], phi_gen[1], phi_gen[2] }};

    for (double w_n : {0.0, 0.35}) {
        // The surface's world-tube normal: s_i for a surface at rest, and
        // (-w_n, s_i) once it moves, so that N_mu J^mu = J^n - J^t w_n.
        std::array<double,4> N = n4; N[0] = -w_n;

        auto contract = [&](double rhoh, double p, std::array<double,4> const& xi) {
            double acc = 0;
            for (int m = 0; m < 4; ++m) for (int n = 0; n < 4; ++n) {
                double const T = (rhoh + sb2) * u[m] * ud[n]
                               + (p + 0.5 * sb2) * (m == n ? 1.0 : 0.0)
                               - b[m] * bd[n];
                acc += N[m] * T * xi[n];
            }
            return acc;
        };

        double const rhoh = s.rho + s.rho * s.eps + s.press;
        auto const fi = flux_integrand(s.metric(), s.prims(), normal, phi_gen, w_n);

        INFO("w_n = " << w_n);
        double rho_flux = 0;
        for (int m = 0; m < 4; ++m) rho_flux += N[m] * s.rho * u[m];
        REQUIRE_THAT(fi.mdot,    Catch::Matchers::WithinRel(-rho_flux, 1e-13));
        REQUIRE_THAT(fi.edot,    Catch::Matchers::WithinRel(-contract(rhoh, s.press, xi_t),   1e-13));
        REQUIRE_THAT(fi.ldot,    Catch::Matchers::WithinRel( contract(rhoh, s.press, xi_phi), 1e-13));
        REQUIRE_THAT(fi.edot_em, Catch::Matchers::WithinRel(-contract(0.0, 0.0, xi_t),        1e-13));
        REQUIRE_THAT(fi.ldot_em, Catch::Matchers::WithinRel( contract(0.0, 0.0, xi_phi),      1e-13));
    }
}

//---------------------------------------------------------------------------
// Curved space: an exact stationary flow
//---------------------------------------------------------------------------

namespace {

struct flow_on_surface_t {
    std::vector<adm_point_t>    geom;
    std::vector<matter_point_t> matter;
};

/// The dust infall of schwarzschild_flows.hh at every collocation point of a
/// surface, with the geometry there.
flow_on_surface_t dust_infall(strahlkoerper_t const& s, kerr_schild_hole_t const& bh,
                              double mdot, double C) {
    kerr_schild_geometry_t const ks(bh);
    auto const pts = s.collocation_points();
    flow_on_surface_t out;
    out.geom.resize(pts.size());
    out.matter.resize(pts.size());

    for (std::size_t p = 0; p < pts.size(); ++p) {
        out.geom[p] = ks.at(pts[p]);

        auto const d = dust_infall_at(bh, pts[p], mdot, C);
        auto& m = out.matter[p];
        m.valid = true;
        m.alp   = d.flow.alp;
        m.rho   = d.prims.rho;
        for (int i = 0; i < 3; ++i) {
            m.beta[i] = d.flow.beta[i];
            m.z[i]    = d.prims.z[i];
            m.B[i]    = d.prims.B[i];
        }
    }
    return out;
}

}  // namespace

TEST_CASE("Dust falling into a Schwarzschild hole accretes at the same rate "
          "through every surface", "[horizon_fluxes]") {
    // The flow is stationary and rest mass is conserved, so the rate is one
    // number, whatever closed surface around the hole it is measured on --
    // the horizon, a sphere outside it, a sphere that is not even centred on
    // the hole. The same goes for the energy, since d/dt is a symmetry, and
    // for the magnetic flux of the monopole.
    //
    // With the upper-index normal, no lapse, and u^i built without its Lorentz
    // factor -- the three things this file's flat-space cases cannot see --
    // the horizon case returns mdot = 0.677, edot = -0.649, phi_B = 0.943
    // in place of 1, -1 and 1.885.
    kerr_schild_hole_t const bh = make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0});
    double const mdot = 1.0;
    double const C    = 0.3;

    struct surface_case_t { char const* name; std::array<double,3> centre; double radius; double tol; };
    for (auto const& c : { surface_case_t{"the horizon, r = 2M",       {0.0, 0.0, 0.0},  2.0, 1e-12},
                           surface_case_t{"a sphere at r = 3M",        {0.0, 0.0, 0.0},  3.0, 1e-12},
                           surface_case_t{"an off-centre sphere",      {0.4, -0.3, 0.5}, 3.0, 1e-7} }) {
        strahlkoerper_t s(12, c.centre, c.radius);
        auto const flow = dust_infall(s, bh, mdot, C);
        auto const f    = horizon_fluxes(s, flow.geom, flow.matter, c.centre);
        REQUIRE(f.valid);

        INFO(c.name << ": mdot " << f.mdot << ", edot " << f.edot
             << ", edot_em " << f.edot_em << ", phi_B " << f.phi_B
             << ", phi_B_signed " << f.phi_B_signed);

        // Inflow is positive for mdot; edot counts energy leaving, so matter
        // falling in with E = 1 gives edot = -mdot.
        REQUIRE_THAT(f.mdot, Catch::Matchers::WithinRel( mdot, c.tol));
        REQUIRE_THAT(f.edot, Catch::Matchers::WithinRel(-mdot, c.tol));
        // The field is carried along and does no work.
        REQUIRE_THAT(f.edot_em, Catch::Matchers::WithinAbs(0.0, c.tol));
        // Half the absolute flux of the monopole, and its signed flux.
        REQUIRE_THAT(f.phi_B,        Catch::Matchers::WithinRel(2.0 * M_PI * C, c.tol));
        REQUIRE_THAT(f.phi_B_signed, Catch::Matchers::WithinRel(4.0 * M_PI * C, c.tol));
    }
}

//---------------------------------------------------------------------------
// A surface that moves
//---------------------------------------------------------------------------

TEST_CASE("A moving surface sweeps up what it passes through",
          "[horizon_fluxes]") {
    // Gas at rest in flat space with a density gradient, rho = rho0 (1 + k x).
    // Nothing flows, so a surface at rest reports nothing. A sphere that
    // drifts along x at speed w while growing at rate Rdot encloses
    //     M(t) = rho0 V (1 + k x_c),
    // so  dM/dt = rho0 [ k w V + (1 + k x_c) 4 pi R^2 Rdot ].
    // The gas is at rest with internal energy, so the enclosed energy is the
    // integral of rho (1 + eps) and changes at (1 + eps) times that rate --
    // the pressure drops out, which is the T^t_t term at work.
    double const R = 1.5, rho0 = 0.8, k = 0.2, eps = 0.3, press = 0.11;
    double const w = 0.25, Rdot = 0.07;
    std::array<double,3> const centre{0.4, -0.2, 0.1};

    strahlkoerper_t s(8, centre, R);
    auto const geom = flat_geometry(s.n_points());
    auto const pts  = s.collocation_points();

    auto const matter = matter_from(s, [&](std::array<double,3> const& x, matter_point_t& m) {
        m.rho   = rho0 * (1.0 + k * x[0]);
        m.eps   = eps;
        m.press = press;
    });

    std::vector<std::array<double,3>> velocity(pts.size());
    for (std::size_t p = 0; p < pts.size(); ++p)
        for (int d = 0; d < 3; ++d)
            velocity[p][d] = (d == 0 ? w : 0.0) + Rdot * (pts[p][d] - centre[d]) / R;

    double const V    = 4.0 / 3.0 * M_PI * R * R * R;
    double const dMdt = rho0 * (k * w * V + (1.0 + k * centre[0]) * 4.0 * M_PI * R * R * Rdot);

    SECTION("at rest it reports nothing") {
        auto const f = horizon_fluxes(s, geom, matter, centre);
        REQUIRE(f.valid);
        REQUIRE_THAT(f.mdot, Catch::Matchers::WithinAbs(0.0, 1e-13));
        REQUIRE_THAT(f.edot, Catch::Matchers::WithinAbs(0.0, 1e-13));
    }

    SECTION("moving, it reports the rate of change of what it encloses") {
        auto const f = horizon_fluxes(s, geom, matter, centre, &velocity);
        REQUIRE(f.valid);
        INFO("mdot " << f.mdot << ", expected " << dMdt);
        REQUIRE_THAT(f.mdot, Catch::Matchers::WithinRel(dMdt, 1e-12));
        REQUIRE_THAT(f.edot, Catch::Matchers::WithinRel(-(1.0 + eps) * dMdt, 1e-12));
    }

    SECTION("a velocity array of the wrong length is refused") {
        velocity.pop_back();
        REQUIRE_FALSE(horizon_fluxes(s, geom, matter, centre, &velocity).valid);
    }
}

TEST_CASE("The surface velocity is the difference of two finds",
          "[horizon_fluxes]") {
    // The same sphere half a time unit apart, shifted bodily and grown. With
    // the origin following the sphere the points keep their angular labels, so
    // the difference is the drift plus the growth along the radius.
    double const R = 1.2, dt = 0.5, Rdot = 0.1;
    std::array<double,3> const c0{0.0, 0.0, 0.0}, drift{0.3, -0.1, 0.2};
    std::array<double,3> c1{};
    for (int d = 0; d < 3; ++d) c1[d] = c0[d] + drift[d] * dt;

    strahlkoerper_t before(6, c0, R), after(6, c1, R + Rdot * dt);
    auto const p0 = before.collocation_points();
    auto const p1 = after.collocation_points();

    auto const v = surface_point_velocity(p0, p1, dt);
    REQUIRE(v.size() == p1.size());
    for (std::size_t p = 0; p < v.size(); ++p)
        for (int d = 0; d < 3; ++d)
            REQUIRE_THAT(v[p][d], Catch::Matchers::WithinAbs(
                drift[d] + Rdot * (p0[p][d] - c0[d]) / R, 1e-13));

    // No history to difference against: the caller falls back to a surface
    // at rest rather than dividing by zero or mixing two samplings.
    REQUIRE(surface_point_velocity(p0, p1, 0.0).empty());
    REQUIRE(surface_point_velocity(p0, p1, -dt).empty());
    REQUIRE(surface_point_velocity(strahlkoerper_t(4, c0, R).collocation_points(), p1, dt).empty());
}

//---------------------------------------------------------------------------
// Angular momentum: the pressure term
//---------------------------------------------------------------------------

TEST_CASE("Pressure carries angular momentum through a surface that is not "
          "axisymmetric about the axis", "[horizon_fluxes]") {
    // A fluid at rest has T^i_phi = p delta^i_phi, so the angular-momentum
    // flux through a closed surface is the integral of p phi^i s_i, which by
    // the divergence theorem is the volume integral of dp/dphi. On a sphere
    // centred on the axis that vanishes point by point; on one that is not, a
    // pressure field with an azimuthal gradient gives a net torque. For
    //     p = p0 (1 + a x y),   dp/dphi = p0 a (x^2 - y^2),
    // and over a sphere centred at c the integral is p0 a V (c_x^2 - c_y^2).
    double const R = 1.1, p0 = 0.6, a = 0.3;
    std::array<double,3> const centre{0.7, -0.2, 0.3};
    std::array<double,3> const axis_origin{0.0, 0.0, 0.0};

    strahlkoerper_t s(8, centre, R);
    auto const geom = flat_geometry(s.n_points());
    auto const matter = matter_from(s, [&](std::array<double,3> const& x, matter_point_t& m) {
        m.rho   = 1.0;
        m.press = p0 * (1.0 + a * x[0] * x[1]);
    });

    auto const f = horizon_fluxes(s, geom, matter, axis_origin);
    REQUIRE(f.valid);

    double const V = 4.0 / 3.0 * M_PI * R * R * R;
    double const expect = p0 * a * V * (centre[0]*centre[0] - centre[1]*centre[1]);
    INFO("ldot " << f.ldot << ", expected " << expect);
    REQUIRE_THAT(f.ldot, Catch::Matchers::WithinRel(expect, 1e-11));
    // No magnetic field, so none of it is electromagnetic.
    REQUIRE(f.ldot_em == 0.0);
    // And nothing moves, so no mass or energy crosses.
    REQUIRE_THAT(f.mdot, Catch::Matchers::WithinAbs(0.0, 1e-13));
    REQUIRE_THAT(f.edot, Catch::Matchers::WithinAbs(0.0, 1e-13));
}

//---------------------------------------------------------------------------
// The coordinate-sphere diagnostics (bh_diagnostics)
//---------------------------------------------------------------------------

namespace {

/// A product quadrature on the sphere: Gauss-Legendre in cos(theta), uniform
/// in phi. `w` is the weight sin(theta) dtheta dphi.
struct sphere_node_t { double theta, phi, w; };

std::vector<sphere_node_t> sphere_quadrature(int n_theta, int n_phi) {
    std::vector<double> mu, w_mu;
    gauss_legendre(n_theta, mu, w_mu);

    std::vector<sphere_node_t> out;
    for (int i = 0; i < n_theta; ++i)
        for (int j = 0; j < n_phi; ++j)
            out.push_back({ std::acos(mu[i]), 2.0 * M_PI * j / n_phi, w_mu[i] * 2.0 * M_PI / n_phi });
    return out;
}

}  // namespace

TEST_CASE("The sphere diagnostics recover the accretion rate of dust falling "
          "into a Schwarzschild hole", "[horizon_fluxes][bh_diagnostics]") {
    // The same exact flow as on the horizon, now through the coordinate
    // spheres bh_diagnostics integrates over. The rate is 1 through every one
    // of them: a sphere about the hole on an ordinary Cartesian grid, the same
    // sphere treated as a Kerr-Schild detector (the two coincide without
    // spin), and a sphere that is not centred on the hole at all.
    //
    // The last case is what a detector following a moving hole looks like to
    // the diagnostic, and it only comes out right if the radial direction is
    // measured from the detector's centre. The first is where the lapse
    // matters: sqrt(-g) = alpha sqrt(gamma), and the lapse is 0.77 at r = 3M.
    kerr_schild_hole_t const bh = make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0});
    double const mdot = 1.0, C = 0.3;

    struct detector_case_t { char const* name; std::array<double,3> centre; double radius; bool is_cks; double tol; };
    for (auto const& c : { detector_case_t{"Cartesian grid, centred",     {0.0, 0.0, 0.0},  3.0, false, 1e-12},
                           detector_case_t{"Kerr-Schild detector",        {0.0, 0.0, 0.0},  3.0, true,  1e-12},
                           detector_case_t{"Cartesian grid, off-centre",  {0.4, -0.3, 0.5}, 3.0, false, 1e-9} }) {
        flux_integrand_t sum{};
        for (auto const& q : sphere_quadrature(32, 64)) {
            std::array<double,3> const rel{ c.radius * std::sin(q.theta) * std::cos(q.phi),
                                            c.radius * std::sin(q.theta) * std::sin(q.phi),
                                            c.radius * std::cos(q.theta) };
            std::array<double,3> const pos{ c.centre[0] + rel[0], c.centre[1] + rel[1], c.centre[2] + rel[2] };
            auto const fl = dust_infall_at(bh, pos, mdot, C);
            auto const f  = bh_sphere_fluxes_at(fl.flow.metric(), fl.prims, c.radius, q.theta, q.phi,
                                                rel, c.is_cks, 0.0);
            sum.mdot  += q.w * f.mdot;
            sum.edot  += q.w * f.edot;
            sum.ldot  += q.w * f.ldot;
            sum.phi_B += q.w * f.phi_B;
        }

        INFO(c.name << ": Mdot " << sum.mdot << ", Edot " << sum.edot
             << ", Ldot " << sum.ldot << ", Phi " << sum.phi_B);
        REQUIRE_THAT(sum.mdot, Catch::Matchers::WithinRel( mdot, c.tol));
        REQUIRE_THAT(sum.edot, Catch::Matchers::WithinRel(-mdot, c.tol));
        REQUIRE_THAT(sum.phi_B, Catch::Matchers::WithinRel(2.0 * M_PI * C, c.tol));
        // Radial infall carries no angular momentum about the detector's axis
        // when the detector is centred on the hole.
        if (c.centre[0] == 0.0 && c.centre[1] == 0.0)
            REQUIRE_THAT(sum.ldot, Catch::Matchers::WithinAbs(0.0, 1e-12));
    }
}

TEST_CASE("A Kerr-Schild detector uses the gradient of the Kerr-Schild radius",
          "[horizon_fluxes][bh_diagnostics]") {
    // With spin the detector is a surface of constant Kerr-Schild radius r,
    //     r^4 - (R^2 - a^2) r^2 - a^2 z^2 = 0,
    // and "outward" is d_i r. Read the direction back through mdot with a
    // unit-density fluid moving slowly along each axis in flat space, and
    // compare with a centred difference of r itself.
    double const a = 0.8, r = 2.3, theta = 1.1, phi = 0.7;
    auto r_ks = [&](std::array<double,3> const& x) {
        double const R2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
        double const b  = R2 - a * a;
        return std::sqrt(0.5 * (b + std::sqrt(b * b + 4.0 * a * a * x[2] * x[2])));
    };
    std::array<double,3> const x{ (r * std::cos(phi) - a * std::sin(phi)) * std::sin(theta),
                                  (r * std::sin(phi) + a * std::cos(phi)) * std::sin(theta),
                                  r * std::cos(theta) };
    REQUIRE_THAT(r_ks(x), Catch::Matchers::WithinRel(r, 1e-13));   // the point is on the detector

    metric_array_t const flat{ {1.0, 0.0, 0.0, 1.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, 1.0 };
    double const sigma = r * r + a * a * std::cos(theta) * std::cos(theta);
    double const v = 1e-3, h = 1e-5;
    double dr[3];
    for (int i = 0; i < 3; ++i) {
        mhd_primitives_t p{};
        p.rho = 1.0; p.z[i] = v;                       // u^i = v e_i exactly: no shift, unit lapse
        // mdot = -Sigma rho u^i d_i r
        dr[i] = -bh_sphere_fluxes_at(flat, p, r, theta, phi, x, true, a).mdot / (sigma * v);

        auto xp = x, xm = x; xp[i] += h; xm[i] -= h;
        INFO("component " << i);
        REQUIRE_THAT(dr[i], Catch::Matchers::WithinAbs((r_ks(xp) - r_ks(xm)) / (2.0 * h), 1e-9));
    }
    // The rotation generator (-y, x, 0) is tangent to the detector.
    REQUIRE_THAT(-x[1] * dr[0] + x[0] * dr[1], Catch::Matchers::WithinAbs(0.0, 1e-13));
}

TEST_CASE("A sphere detector that moves sweeps up what it passes through",
          "[horizon_fluxes][bh_diagnostics]") {
    // The moving-surface case of the horizon fluxes, on a detector: gas at
    // rest with rho = rho0 (1 + k x), a sphere drifting at speed w along x
    // and growing at Rdot.  dM/dt = rho0 [ k w V + (1 + k x_c) 4 pi R^2 Rdot ].
    double const R = 1.5, rho0 = 0.8, k = 0.2, w = 0.25, Rdot = 0.07;
    std::array<double,3> const centre{0.4, -0.2, 0.1};
    metric_array_t const flat{ {1.0, 0.0, 0.0, 1.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, 1.0 };

    detector_motion_t motion;
    motion.velocity = {w, 0.0, 0.0};
    motion.rdot     = Rdot;

    double at_rest = 0.0, moving = 0.0;
    for (auto const& q : sphere_quadrature(8, 16)) {
        std::array<double,3> const rel{ R * std::sin(q.theta) * std::cos(q.phi),
                                        R * std::sin(q.theta) * std::sin(q.phi),
                                        R * std::cos(q.theta) };
        mhd_primitives_t p{};
        p.rho = rho0 * (1.0 + k * (centre[0] + rel[0]));
        at_rest += q.w * bh_sphere_fluxes_at(flat, p, R, q.theta, q.phi, rel, false, 0.0).mdot;
        moving  += q.w * bh_sphere_fluxes_at(flat, p, R, q.theta, q.phi, rel, false, 0.0, motion).mdot;
    }

    double const V = 4.0 / 3.0 * M_PI * R * R * R;
    REQUIRE_THAT(at_rest, Catch::Matchers::WithinAbs(0.0, 1e-13));
    REQUIRE_THAT(moving,  Catch::Matchers::WithinRel(
        rho0 * (k * w * V + (1.0 + k * centre[0]) * 4.0 * M_PI * R * R * Rdot), 1e-12));
}

TEST_CASE("A detector's velocity comes from its last two positions",
          "[horizon_fluxes][bh_diagnostics]") {
    auto state = [](double x, double radius, double t) {
        return detector_state_t{ {x, 0.0, 0.0}, radius, t };
    };
    auto is_at_rest = [](detector_motion_t const& m) {
        return m.velocity[0] == 0.0 && m.velocity[1] == 0.0 && m.velocity[2] == 0.0 && m.rdot == 0.0;
    };

    SECTION("a detector that never moves is at rest, however often it is asked") {
        detector_history_t h;
        for (int n = 0; n < 5; ++n)
            REQUIRE(is_at_rest(track_detector_motion(h, state(60.0, 100.0, 0.5 * n))));
    }

    SECTION("a detector re-placed every few outputs has the velocity of its target") {
        // The target drifts at 0.3 and grows at 0.02; the detector is moved
        // onto it every fourth output and sits still in between, which is what
        // following an apparent horizon looks like.
        detector_history_t h;
        detector_motion_t m{};
        double placed_x = 1.0, placed_r = 2.0;
        for (int n = 0; n <= 12; ++n) {
            double const t = 0.1 * n;
            if (n % 4 == 0) { placed_x = 1.0 + 0.3 * t; placed_r = 2.0 + 0.02 * t; }
            m = track_detector_motion(h, state(placed_x, placed_r, t));
            if (n < 4) REQUIRE(is_at_rest(m));   // one position is not a velocity
            else {
                REQUIRE_THAT(m.velocity[0], Catch::Matchers::WithinRel(0.3, 1e-12));
                REQUIRE_THAT(m.rdot,        Catch::Matchers::WithinRel(0.02, 1e-12));
            }
        }

        // The target is lost and the detector stays where it is: once it has
        // sat still for more than twice the usual interval it is at rest.
        REQUIRE_FALSE(is_at_rest(track_detector_motion(h, state(placed_x, placed_r, 1.2 + 0.8))));
        REQUIRE(is_at_rest(track_detector_motion(h, state(placed_x, placed_r, 1.2 + 0.81))));
    }

    SECTION("a jump larger than the detector is a re-seed, not motion") {
        detector_history_t h;
        track_detector_motion(h, state(0.0, 1.0, 0.0));
        track_detector_motion(h, state(0.1, 1.0, 1.0));
        REQUIRE(is_at_rest(track_detector_motion(h, state(5.0, 1.0, 2.0))));
        // and the history starts again from the new place
        auto const m = track_detector_motion(h, state(5.2, 1.0, 3.0));
        REQUIRE_THAT(m.velocity[0], Catch::Matchers::WithinRel(0.2, 1e-12));
    }
}
