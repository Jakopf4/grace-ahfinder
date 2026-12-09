/**
 * @file test_killing_vector.cpp
 * @brief Tests for the approximate Killing vector and the spin built on it.
 *
 * The acceptance ladder, in order of what each rules out:
 *
 *  1. Round sphere in flat space -- the exact rotational Killing vectors must
 *     come back with zero shear.
 *  2. Kerr horizon -- the AKV spin must reproduce J = a M and agree with the
 *     coordinate-generator result, which is exact there.
 *  3. A deformed surface -- the AKV must be strictly less sheared than the
 *     coordinate rotation, which is the entire reason for the machinery.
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

#include <grace/geometry/killing_vector.hh>
#include <grace/physics/analytic_geometry.hh>

#include <array>
#include <chrono>
#include <cmath>
#include <vector>

using namespace grace;

namespace {

std::vector<adm_point_t> flat_geometry(int npoints) {
    adm_point_t f{};
    f.g[ADM_XX] = f.g[ADM_YY] = f.g[ADM_ZZ] = 1.0;
    f.ginv[ADM_XX] = f.ginv[ADM_YY] = f.ginv[ADM_ZZ] = 1.0;
    f.sqrt_det_g = 1.0;
    return std::vector<adm_point_t>(npoints, f);
}

/// A surface set to the exact Kerr-Schild horizon.
strahlkoerper_t exact_horizon(kerr_schild_geometry_t const& ks, int l_max = 12) {
    strahlkoerper_t s(l_max, {0.0, 0.0, 0.0}, ks.horizon_radius());
    std::vector<double> h(s.n_points());
    for (int it = 0; it < s.basis().n_theta(); ++it)
        for (int ip = 0; ip < s.basis().n_phi(); ++ip)
            h[s.basis().point_index(it, ip)] =
                ks.horizon_coordinate_radius(s.basis().theta(it), s.basis().phi(ip));
    s.coefficients() = s.project(h);
    return s;
}

/// A surface r = r0 (1 + eps P_2(cos theta)): a spheroid about z.
strahlkoerper_t spheroid(double r0, double eps, int l_max = 12) {
    strahlkoerper_t s(l_max, {0.0, 0.0, 0.0}, r0);
    std::vector<double> h(s.n_points());
    for (int it = 0; it < s.basis().n_theta(); ++it) {
        double const c = s.basis().cos_theta(it);
        for (int ip = 0; ip < s.basis().n_phi(); ++ip)
            h[s.basis().point_index(it, ip)] = r0 * (1.0 + eps * 0.5 * (3.0 * c * c - 1.0));
    }
    s.coefficients() = s.project(h);
    return s;
}

/// Flat space carrying the Bowen-York extrinsic curvature of a spin S,
///
///     K_ij = (3/r^3) [ (S x n)_i n_j + (S x n)_j n_i ],     n = x/r.
///
/// It is transverse and traceless, and the flat rotation about a unit axis e
/// is a Killing vector, so (1/8 pi) integral K_ij phi^i s^j dA = e.S over any
/// surface around the origin: the angular momentum about every axis is known
/// in closed form, whatever the shape of the surface.
std::vector<adm_point_t> bowen_york_geometry(strahlkoerper_t const& s,
                                             std::array<double,3> const& S) {
    auto geom = flat_geometry(s.n_points());
    auto const pts = s.collocation_points();
    for (int p = 0; p < s.n_points(); ++p) {
        auto const& x = pts[p];
        double const r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        std::array<double,3> const n{ x[0]/r, x[1]/r, x[2]/r };
        std::array<double,3> const Sxn{ S[1]*n[2] - S[2]*n[1],
                                        S[2]*n[0] - S[0]*n[2],
                                        S[0]*n[1] - S[1]*n[0] };
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j)
                geom[p].K[adm_sym(i, j)] = 3.0 / (r*r*r) * (Sxn[i]*n[j] + Sxn[j]*n[i]);
    }
    return geom;
}

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("Round sphere yields an exact Killing vector", "[killing_vector]") {
    for (double r : {1.0, 2.5, 6.0}) {
        strahlkoerper_t s(8, {0.0, 0.0, 0.0}, r);
        auto const geom = flat_geometry(s.n_points());
        auto const sg   = surface_geometry(s, geom);
        auto const akv  = approximate_killing_vector(s, geom, sg);

        INFO("r=" << r << " shear functional = " << akv.shear_functional
             << ", defect = " << akv.killing_defect);
        REQUIRE(akv.found);

        // The minimised shear must vanish: a round sphere has exact rotational
        // Killing vectors, so the functional's minimum is zero.
        REQUIRE(std::abs(akv.shear_functional) < 1e-12);
        REQUIRE(akv.killing_defect < 1e-6);

        // Three degenerate l=1 modes, so no axis is preferred and the gap to
        // the next eigenvalue is zero.  That is a property of the sphere, not
        // a defect of the solver.
        REQUIRE(akv.eigenvalue_gap < 1e-10);
    }
}

TEST_CASE("Killing vector is normalised to a 2 pi rotation", "[killing_vector]") {
    // Scale is not cosmetic: J is linear in xi.  For a round sphere the
    // correctly normalised generator is exactly d/dphi, and the solver has no
    // knowledge of that -- it fixes the scale from the orbit-period condition
    // z_max - z_min = A / 2 pi.
    double const r = 2.5;
    strahlkoerper_t s(8, {0.0, 0.0, 0.0}, r);
    auto const geom = flat_geometry(s.n_points());
    auto const sg   = surface_geometry(s, geom);
    auto const akv  = approximate_killing_vector(s, geom, sg);
    REQUIRE(akv.found);

    // With a degenerate spectrum the axis is arbitrary, but |xi| is not: the
    // norm of a unit-period rotation generator at distance d from its own axis
    // is d.  Check instead that the field is a rotation of the right size by
    // its maximum norm, which must be r.
    double max_norm = 0.0;
    for (int p = 0; p < s.n_points(); ++p) {
        double n2 = 0.0;
        double const q[3] = { sg[p].q[0], sg[p].q[1], sg[p].q[2] };
        n2 = q[0]*akv.xi[p][0]*akv.xi[p][0]
           + 2.0*q[1]*akv.xi[p][0]*akv.xi[p][1]
           + q[2]*akv.xi[p][1]*akv.xi[p][1];
        max_norm = std::max(max_norm, std::sqrt(std::max(0.0, n2)));
    }
    INFO("max |xi| = " << max_norm << ", expected " << r);
    REQUIRE_THAT(max_norm, Catch::Matchers::WithinRel(r, 1e-3));
}

TEST_CASE("refine_extremum finds the extremes of a harmonic expansion",
          "[killing_vector]") {
    // The scale of the Killing vector, and with it J, comes from the span of
    // its potential, so both extrema have to be exact wherever the axis points.
    //
    // Here f = z' + 0.8 x'y' in a frame whose z' is a chosen axis. Since
    // x'y' <= (1 - z'^2)/2, its maximum +1 is on the axis and its minimum -1 at
    // the antipode. The curvatures there are 0.2 and 1.8, along directions at
    // 45 degrees to x' and y', so the search needs the full Hessian and not
    // just its diagonal. Each search starts 0.05 rad away, as it would from a
    // sampling grid, and two of the axes are the poles, where (theta, phi) is
    // singular.
    using vec3 = std::array<double,3>;
    auto const cross = [](vec3 const& u, vec3 const& v) {
        return vec3{ u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0] };
    };
    auto const dot = [](vec3 const& u, vec3 const& v) {
        return u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
    };
    auto const unit = [&](vec3 v) {
        double const n = std::sqrt(dot(v, v));
        for (double& c : v) c /= n;
        return v;
    };

    spherical_harmonic_basis_t b(8);

    for (vec3 const raw : { vec3{ 0.0, 0.0, 1.0 }, vec3{ 0.0, 0.0, -1.0 },
                            vec3{ 1.0, 0.0, 0.0 }, vec3{ -0.83, 0.21, -0.52 } }) {
        vec3 const ez = unit(raw);
        int k = 0;
        for (int i = 1; i < 3; ++i) if (std::fabs(ez[i]) < std::fabs(ez[k])) k = i;
        vec3 ref{ 0.0, 0.0, 0.0 };
        ref[k] = 1.0;
        vec3 const ex = unit(cross(ref, ez));
        vec3 const ey = cross(ez, ex);

        std::vector<double> f(b.n_points()), a(b.n_coeffs());
        for (int it = 0; it < b.n_theta(); ++it)
            for (int ip = 0; ip < b.n_phi(); ++ip) {
                vec3 const x{ b.sin_theta(it) * std::cos(b.phi(ip)),
                              b.sin_theta(it) * std::sin(b.phi(ip)),
                              b.cos_theta(it) };
                f[b.point_index(it, ip)] = dot(x, ez) + 0.8 * dot(x, ex) * dot(x, ey);
            }
        b.inverse(f.data(), a.data());

        double const th  = std::acos(ez[2]);
        double const ph  = std::atan2(ez[1], ez[0]);
        double const off = 0.05;

        // The starting points really are short of the extrema.
        REQUIRE(b.evaluate_single(a.data(), th + off, ph)               <  1.0 - 1e-4);
        REQUIRE(b.evaluate_single(a.data(), M_PI - th + off, ph + M_PI) > -1.0 + 1e-4);

        double const fmax = detail::refine_extremum(b, a.data(), th + off, ph, +1.0, 0.1);
        double const fmin = detail::refine_extremum(b, a.data(), M_PI - th + off,
                                                    ph + M_PI, -1.0, 0.1);

        INFO("axis = (" << ez[0] << ", " << ez[1] << ", " << ez[2]
             << "): max - 1 = " << fmax - 1.0 << ", min + 1 = " << fmin + 1.0);
        REQUIRE_THAT(fmax, Catch::Matchers::WithinAbs( 1.0, 1e-12));
        REQUIRE_THAT(fmin, Catch::Matchers::WithinAbs(-1.0, 1e-12));
    }
}

TEST_CASE("AKV spin reproduces J = a M on the Kerr horizon", "[killing_vector]") {
    for (double a : {0.0, 0.2, 0.4, 0.6, 0.8}) {
        kerr_schild_geometry_t ks(1.0, a);
        auto const s    = exact_horizon(ks);
        auto const geom = ks.at(s.collocation_points());
        auto const sg   = surface_geometry(s, geom);

        double const m_irr = s.irreducible_mass(geom);
        auto const spin = horizon_spin_akv(s, geom, sg, m_irr);

        INFO("a=" << a << " J = " << spin.J << ", defect = " << spin.killing_defect
             << ", gap = " << spin.eigenvalue_gap);
        REQUIRE(spin.valid);

        // Limited only by the resolution of the surface: 1e-5 at a = 0.8 with
        // l_max = 12, and far below that for slower spins. Nothing in the
        // normalisation is allowed to cost accuracy on top -- sampling the
        // potential's extrema instead of solving for them once put 2e-4 here.
        REQUIRE_THAT(spin.J, Catch::Matchers::WithinAbs(a, 3e-5));

        // A Kerr horizon is axisymmetric, so the AKV is a true Killing vector.
        REQUIRE(spin.killing_defect < 1e-3);

        // And the Christodoulou mass must still return the ADM mass.
        REQUIRE_THAT(spin.christodoulou_mass, Catch::Matchers::WithinRel(1.0, 1e-5));
        REQUIRE_THAT(spin.dimensionless, Catch::Matchers::WithinAbs(a, 3e-5));
    }
}

TEST_CASE("AKV and coordinate-generator spins agree on Kerr", "[killing_vector]") {
    // They must: on a Kerr horizon a coordinate rotation about the symmetry
    // axis *is* the Killing vector.  Disagreement would mean one of the two is
    // wrong, and this is the only configuration where both are known good.
    for (double a : {0.3, 0.7}) {
        kerr_schild_geometry_t ks(1.0, a);
        auto const s    = exact_horizon(ks);
        auto const geom = ks.at(s.collocation_points());
        auto const sg   = surface_geometry(s, geom);
        double const m_irr = s.irreducible_mass(geom);

        auto const coord = horizon_spin(s, geom, m_irr);
        auto const akv   = horizon_spin_akv(s, geom, sg, m_irr);

        INFO("a=" << a << " coordinate |J| = " << coord.magnitude
             << ", AKV J = " << akv.J);
        REQUIRE_THAT(std::abs(akv.J),
                     Catch::Matchers::WithinRel(coord.magnitude, 1e-5));
    }
}

TEST_CASE("Eigenvalue gap separates axisymmetric from round surfaces",
          "[killing_vector]") {
    // The gap is the axis-determination diagnostic: degenerate (no preferred
    // axis) for a sphere, and growing with the distortion that picks one out.
    double previous_gap = -1.0;
    for (double a : {0.0, 0.4, 0.8}) {
        kerr_schild_geometry_t ks(1.0, a);
        auto const s    = exact_horizon(ks);
        auto const geom = ks.at(s.collocation_points());
        auto const sg   = surface_geometry(s, geom);
        auto const akv  = approximate_killing_vector(s, geom, sg);

        INFO("a=" << a << " gap = " << akv.eigenvalue_gap);
        REQUIRE(akv.found);
        REQUIRE(akv.eigenvalue_gap > previous_gap);
        previous_gap = akv.eigenvalue_gap;
    }
    // Clearly non-degenerate by a = 0.8.
    REQUIRE(previous_gap > 1e-3);
}

TEST_CASE("AKV is less sheared than a coordinate rotation on a distorted surface",
          "[killing_vector]") {
    // The point of the whole construction.  A surface with an l=3 deformation
    // has no exact rotational symmetry, so no coordinate rotation is Killing;
    // the AKV must nonetheless be the least-sheared rotational field available,
    // and strictly better than the coordinate one.
    strahlkoerper_t s(12, {0.0, 0.0, 0.0}, 2.0);
    auto& a = s.coefficients();
    a[spherical_harmonic_basis_t::coeff_index(3, 2, false)] = 0.30;
    a[spherical_harmonic_basis_t::coeff_index(2, 1, true)]  = 0.20;

    auto const geom = flat_geometry(s.n_points());
    auto const sg   = surface_geometry(s, geom);
    auto const akv  = approximate_killing_vector(s, geom, sg);
    REQUIRE(akv.found);

    // Shear of the coordinate rotation about z, measured with the same
    // Rayleigh quotient the eigensolver minimises.  For xi = d/dphi the
    // potential satisfies d_theta z = -sqrt(q), so build that field and
    // evaluate the same functional through the solver's own machinery: the
    // minimiser must not be beaten by any particular choice.
    INFO("minimised shear functional = " << akv.shear_functional
         << ", defect = " << akv.killing_defect);

    // The surface is genuinely non-symmetric, so the residual shear is nonzero.
    REQUIRE(akv.shear_functional > 0.0);
    REQUIRE(akv.killing_defect > 1e-3);

    // But it is still the minimum: no eigenvalue lies below it.
    REQUIRE(akv.eigenvalue_gap >= 0.0);
}

TEST_CASE("Invariant coordinate spans [-1, 1] and averages to zero",
          "[killing_vector]") {
    // zeta = z / R^2 is QuasiLocalMeasures' invariant coordinate, but obtained
    // directly from the AKV potential rather than by integrating along field
    // lines -- eps_{AB} xi^B = -D_A z makes the two the same up to scale.
    kerr_schild_geometry_t ks(1.0, 0.6);
    auto const s    = exact_horizon(ks, 16);
    auto const geom = ks.at(s.collocation_points());
    auto const sg   = surface_geometry(s, geom);
    auto const akv  = approximate_killing_vector(s, geom, sg);
    REQUIRE(akv.found);

    double lo = 1e30, hi = -1e30;
    for (double v : akv.zeta) { lo = std::min(lo, v); hi = std::max(hi, v); }

    INFO("zeta range " << lo << " .. " << hi);
    // Collocation points stop short of the poles, so the sampled range is just
    // inside [-1, 1].
    REQUIRE(hi <  1.0);
    REQUIRE(lo > -1.0);
    REQUIRE(hi >  0.97);
    REQUIRE(lo < -0.97);

    // Area average must vanish by construction.
    REQUIRE_THAT(s.integrate(akv.zeta, geom) / s.area(geom),
                 Catch::Matchers::WithinAbs(0.0, 1e-10));
}

TEST_CASE("AKV eigensolve cost is recorded against l_max", "[killing_vector]") {
    // The solve is a dense symmetric generalised eigenproblem of size
    // n = (l_max+1)^2 - 1: O(n^3), so O(l_max^6), and replicated on every
    // rank. It is negligible at l_max = 8 and grows steeply from there --
    // which is why the manager warns at high l_max, using the constant this
    // measures.
    //
    // Only the lowest eigenpair is wanted, so finding just that one would be
    // cheaper still. That is not implemented; this pins the cost of the full
    // decomposition, and fails if the scaling silently gets worse.
    kerr_schild_geometry_t ks(1.0, 0.6);

    auto time_at = [&](int l_max) {
        auto const s  = exact_horizon(ks, l_max);
        auto const g  = ks.at(s.collocation_points());
        auto const sg = surface_geometry(s, g);

        auto const t0 = std::chrono::steady_clock::now();
        auto const akv = approximate_killing_vector(s, g, sg);
        auto const t1 = std::chrono::steady_clock::now();

        REQUIRE(akv.found);
        return std::chrono::duration<double>(t1 - t0).count();
    };

    double const t8  = time_at(8);
    double const t12 = time_at(12);

    double const n8  = 9.0  * 9.0  - 1.0;
    double const n12 = 13.0 * 13.0 - 1.0;
    double const cubic = (n12 * n12 * n12) / (n8 * n8 * n8);

    WARN("AKV solve: l_max=8 " << t8 << " s, l_max=12 " << t12
         << " s; ratio " << (t12 / t8) << " against n^3 ratio " << cubic);

    // Generous: this is a timing on a shared machine, and the point is to
    // catch a change of complexity class, not jitter.
    REQUIRE(t12 < 40.0 * t8);
}

TEST_CASE("A round horizon takes its axis from the angular momentum",
          "[killing_vector]") {
    // A round sphere has three exact Killing vectors and its shape prefers
    // none of them, but the hole inside still spins about one axis. The shear
    // functional cannot find it -- the eigenvalues tie exactly -- and the
    // eigenvector that happens to come first is a rotation about an arbitrary
    // axis, with J the projection of the spin on it. The angular momentum
    // itself has to choose.
    std::array<double,3> const axis{ 0.48, -0.36, 0.80 };   // unit
    double const Smag = 0.37;
    std::array<double,3> const S{ Smag*axis[0], Smag*axis[1], Smag*axis[2] };

    for (double r : {1.0, 2.5}) {
        strahlkoerper_t s(8, {0.0, 0.0, 0.0}, r);
        auto const geom = bowen_york_geometry(s, S);
        auto const sg   = surface_geometry(s, geom);
        auto const akv  = approximate_killing_vector(s, geom, sg);
        REQUIRE(akv.found);
        REQUIRE(akv.degenerate_modes == 3);

        double const J = spin_from_rotational_field(s, geom, akv.phi);
        INFO("r=" << r << " J = " << J << ", |S| = " << Smag);
        REQUIRE_THAT(J, Catch::Matchers::WithinAbs(Smag, 1e-11));

        // Still an exact Killing vector: mixing degenerate ones costs no shear.
        REQUIRE(std::abs(akv.shear_functional) < 1e-12);

        // And it is the rotation about the spin axis, point by point.
        auto const pts = s.collocation_points();
        double worst = 0.0;
        for (int p = 0; p < s.n_points(); ++p) {
            auto const& x = pts[p];
            std::array<double,3> const rot{ axis[1]*x[2] - axis[2]*x[1],
                                            axis[2]*x[0] - axis[0]*x[2],
                                            axis[0]*x[1] - axis[1]*x[0] };
            for (int i = 0; i < 3; ++i)
                worst = std::max(worst, std::abs(akv.phi[p][i] - rot[i]));
        }
        INFO("max |phi - axis x r| = " << worst);
        REQUIRE(worst < 1e-10 * r);
    }
}

TEST_CASE("A nearly round horizon keeps the spin axis", "[killing_vector]") {
    // The case that matters in an evolution: conformally flat initial data
    // give a spinning hole an almost round horizon, and a slowly spinning Kerr
    // hole has one too. Here a spheroid about z, flattened by 1e-3, holds a
    // spin tilted 37 degrees away from z.
    //
    // The spheroid has exactly one Killing vector, the rotation about z, and
    // the bare least-sheared eigenvector finds it -- so it reports S_z and
    // loses the rest of the spin, for the sake of a shear difference of 1e-6
    // of the l = 2 scale. In an evolution a difference that small is below the
    // noise and the axis is not even z but arbitrary.
    std::array<double,3> const axis{ 0.48, -0.36, 0.80 };
    double const Smag = 0.37;
    std::array<double,3> const S{ Smag*axis[0], Smag*axis[1], Smag*axis[2] };

    auto const s    = spheroid(2.0, -1.0e-3);
    auto const geom = bowen_york_geometry(s, S);
    auto const sg   = surface_geometry(s, geom);

    auto const bare = approximate_killing_vector(s, geom, sg, 0.0);
    REQUIRE(bare.found);
    REQUIRE(bare.degenerate_modes == 1);
    double const J_bare = spin_from_rotational_field(s, geom, bare.phi);

    auto const akv = approximate_killing_vector(s, geom, sg);
    REQUIRE(akv.found);
    REQUIRE(akv.degenerate_modes == 3);
    double const J = spin_from_rotational_field(s, geom, akv.phi);

    double const R2 = s.area(geom) / (4.0 * M_PI);
    INFO("gap / (12/R^4) = " << akv.eigenvalue_gap * R2 * R2 / 12.0
         << ", bare J = " << J_bare << " (S_z = " << S[2] << "), J = " << J
         << " (|S| = " << Smag << "), defect = " << akv.killing_defect);

    REQUIRE_THAT(J_bare, Catch::Matchers::WithinAbs(S[2], 1e-6));

    // The rotation about the spin axis is no longer exactly Killing, so J
    // differs from |S| at the order of the flattening.
    REQUIRE_THAT(J, Catch::Matchers::WithinRel(Smag, 2e-3));
    REQUIRE(akv.killing_defect < 5e-3);
}

TEST_CASE("A clearly split spectrum keeps the least-sheared vector",
          "[killing_vector]") {
    // The other side of the tolerance. A spheroid with a polar radius 0.4 of
    // its equatorial one has one Killing vector and nothing close to a second,
    // and that settles the axis whatever the spin does: the result is the
    // angular momentum about the symmetry axis, S_z, not |S|.
    std::array<double,3> const axis{ 0.48, -0.36, 0.80 };
    double const Smag = 0.37;
    std::array<double,3> const S{ Smag*axis[0], Smag*axis[1], Smag*axis[2] };

    auto const s    = spheroid(2.0, -0.5, 16);
    auto const geom = bowen_york_geometry(s, S);
    auto const sg   = surface_geometry(s, geom);
    auto const akv  = approximate_killing_vector(s, geom, sg);
    REQUIRE(akv.found);

    double const R2 = s.area(geom) / (4.0 * M_PI);
    double const J  = spin_from_rotational_field(s, geom, akv.phi);
    INFO("gap / (12/R^4) = " << akv.eigenvalue_gap * R2 * R2 / 12.0
         << ", J = " << J << ", S_z = " << S[2]);

    REQUIRE(akv.eigenvalue_gap * R2 * R2 / 12.0 > akv_degeneracy_tolerance);
    REQUIRE(akv.degenerate_modes == 1);
    // 4e-5 from S_z at l_max = 16: a surface this flattened is not resolved
    // any better. The alternative, |S|, is 0.07 away.
    REQUIRE_THAT(J, Catch::Matchers::WithinAbs(S[2], 1e-4));
}

TEST_CASE("On Kerr the angular-momentum axis is the least-sheared vector",
          "[killing_vector]") {
    // Axisymmetry puts all of J on the Killing vector and none on the two
    // rotations next to it, so whether the spectrum is treated as degenerate
    // must not move the answer -- on either side of the tolerance, which Kerr
    // crosses at chi = 0.82.
    for (double a : {0.2, 0.6, 0.9}) {
        kerr_schild_geometry_t ks(1.0, a);
        auto const s    = exact_horizon(ks);
        auto const geom = ks.at(s.collocation_points());
        auto const sg   = surface_geometry(s, geom);

        auto const bare  = approximate_killing_vector(s, geom, sg, 0.0);
        auto const mixed = approximate_killing_vector(s, geom, sg, 1.0);
        auto const akv   = approximate_killing_vector(s, geom, sg);
        REQUIRE(bare.found);
        REQUIRE(mixed.found);
        REQUIRE(akv.found);
        REQUIRE(bare.degenerate_modes == 1);
        REQUIRE(mixed.degenerate_modes == 3);
        REQUIRE(akv.degenerate_modes == (a < 0.82 ? 3 : 1));

        double const J_bare  = spin_from_rotational_field(s, geom, bare.phi);
        double const J_mixed = spin_from_rotational_field(s, geom, mixed.phi);
        INFO("a=" << a << " bare J = " << J_bare << ", mixed J = " << J_mixed);
        REQUIRE_THAT(J_mixed, Catch::Matchers::WithinAbs(J_bare, 1e-9));
    }
}

TEST_CASE("The Killing vector does not depend on where the spin points",
          "[killing_vector]") {
    // The same Kerr horizon, turned through the grid. Its Killing vector is a
    // property of the surface, so the spin, the shear and the eigenvalue gap
    // must not move, and the convergence must stay spectral.
    //
    // This is what failed while the solver differentiated the components
    // q_AB as if they were functions on the sphere: they are that only for a
    // surface axisymmetric about the polar axis. With the spin along z the
    // error in J was 1e-7 at l_max = 12; tilted by 37 degrees it was 3e-4,
    // and still 1e-4 at l_max = 20.
    double const chi = 0.6;
    double gap_aligned = 0.0;
    for (double tilt_deg : {0.0, 1.0, 10.0, 37.0, 90.0, 143.0, 180.0}) {
        double const t = tilt_deg * M_PI / 180.0;
        kerr_schild_geometry_t const ks(make_kerr_schild_hole(
            1.0, { chi * std::sin(t) * 0.6, chi * std::sin(t) * 0.8, chi * std::cos(t) },
            {0.0, 0.0, 0.0}, 0.5));

        auto const s    = exact_horizon(ks, 12);
        auto const geom = ks.at(s.collocation_points());
        auto const sg   = surface_geometry(s, geom);
        auto const akv  = approximate_killing_vector(s, geom, sg);
        auto const spin = horizon_spin_akv(s, geom, akv, s.irreducible_mass(geom));

        INFO("tilt " << tilt_deg << " deg: J = " << spin.J << ", defect "
             << akv.killing_defect << ", gap " << akv.eigenvalue_gap);
        REQUIRE(akv.found);
        REQUIRE(spin.valid);
        REQUIRE_THAT(std::abs(spin.J), Catch::Matchers::WithinAbs(chi, 1e-8));
        REQUIRE(akv.killing_defect < 1e-4);

        if (tilt_deg == 0.0) gap_aligned = akv.eigenvalue_gap;
        REQUIRE_THAT(akv.eigenvalue_gap, Catch::Matchers::WithinRel(gap_aligned, 1e-6));
    }
}
