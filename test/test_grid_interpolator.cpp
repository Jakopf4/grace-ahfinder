/**
 * @file test_grid_interpolator.cpp
 * @brief Unit tests for grace::grid_interpolator_t<poly_kind, Degree>.
 *
 *        The valid-ghost-zone test poisons the cells outside
 *        the [ngz - _valid_gz, nx + ngz + _valid_gz - 1] budget with NaN
 *        and fills the rest with a known polynomial. A correctly-biased
 *        stencil only ever reads the polynomial-filled region, so the
 *        output is finite AND equal to the analytic value. A bug that
 *        ignores _valid_gz, or caps |bias| too aggressively (as the old
 *        Lagrange code did), turns the output into NaN at the boundary
 *        cells.
 *
 *        Polynomial-exactness targets:
 *          - Lagrange order O reproduces a per-axis-degree-O polynomial
 *            exactly anywhere in the grid, regardless of bias.
 *          - Hermite cubic reproduces a per-axis-degree-2 polynomial
 *            exactly: central-FD is 2nd-order, hence exact for quadratics
 *            and their derivatives, so the tensor-product cubic Hermite
 *            constructed from FD'd knot data IS the input quadratic.
 *
 * @date 2026-04-28
 */

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <grace_config.h>

#include <Kokkos_Core.hpp>

#include <grace/amr/grace_amr.hh>
#include <grace/amr/amr_functions.hh>
#include <grace/config/config_parser.hh>
#include <grace/coordinates/coordinate_systems.hh>
#include <grace/data_structures/variables.hh>
#include <grace/data_structures/memory_defaults.hh>
#include <grace/parallel/mpi_wrappers.hh>

#include <grace/utils/grid_interpolator.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>


namespace {

//---------------------------------------------------------------------
// Polynomial test functions.
//---------------------------------------------------------------------

/// Per-axis-degree-4 polynomial -- exactly reproducible by any
/// tensor-product Lagrange of order >= 4.
double poly_deg4(double x, double y, double z) {
    return 1.7
         + 0.31 * x   - 0.22 * y   + 0.13 * z
         + 0.05 * x*x - 0.04 * y*y + 0.03 * z*z
         + 0.011 * x*y - 0.013 * y*z + 0.017 * x*z
         + 0.0021 * x*x*x - 0.0019 * y*y*y + 0.0011 * z*z*z
         + 7e-5 * x*x*x*x + 6e-5 * y*y*y*y + 5e-5 * z*z*z*z
         + 9e-4 * x*x*y - 7e-4 * y*y*z + 8e-4 * z*z*x;
}

/// Per-axis-degree-2 polynomial -- exactly reproducible by Hermite cubic
/// because central-FD of a quadratic is exact.
double poly_deg2(double x, double y, double z) {
    return 2.1
         - 0.41 * x   + 0.33 * y   - 0.27 * z
         + 0.052 * x*x - 0.044 * y*y + 0.031 * z*z
         + 0.013 * x*y - 0.017 * y*z + 0.019 * x*z;
}

/// Analytic gradient of poly_deg2.
std::array<double,3> grad_poly_deg2(double x, double y, double z) {
    return {
        -0.41 + 2.0 * 0.052 * x + 0.013 * y + 0.019 * z,
         0.33 - 2.0 * 0.044 * y + 0.013 * x - 0.017 * z,
        -0.27 + 2.0 * 0.031 * z - 0.017 * y + 0.019 * x
    };
}

//---------------------------------------------------------------------
// Fill the state View with `f(x,y,z)` inside the valid ghost-zone
// budget and stomp NaN everywhere outside it. Each axis is treated
// independently: a cell counts as valid iff all three of its global
// indices fall in [ngz - valid_gz, n_axis + ngz + valid_gz - 1].
//---------------------------------------------------------------------
template <typename Func>
void fill_state_with_polynomial_and_nan_fence(
    int var_slot, int valid_gz, Func const& f
) {
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    auto& state = variable_list::get().getstate();
    auto state_h = Kokkos::create_mirror_view(state);

    long const lo_valid_x = static_cast<long>(ngz) - valid_gz;
    long const hi_valid_x = static_cast<long>(nx + ngz) + valid_gz;
    long const lo_valid_y = static_cast<long>(ngz) - valid_gz;
    long const hi_valid_y = static_cast<long>(ny + ngz) + valid_gz;
    long const lo_valid_z = static_cast<long>(ngz) - valid_gz;
    long const hi_valid_z = static_cast<long>(nz + ngz) + valid_gz;

    double const nan = std::nan("");
    auto& coord_system = coordinate_system::get();

    for (size_t q = 0; q < static_cast<size_t>(nq); ++q) {
        for (size_t i = 0; i < nx + 2*ngz; ++i)
        for (size_t j = 0; j < ny + 2*ngz; ++j)
        for (size_t k = 0; k < nz + 2*ngz; ++k) {
            bool const valid =
                static_cast<long>(i) >= lo_valid_x && static_cast<long>(i) < hi_valid_x &&
                static_cast<long>(j) >= lo_valid_y && static_cast<long>(j) < hi_valid_y &&
                static_cast<long>(k) >= lo_valid_z && static_cast<long>(k) < hi_valid_z;
            if (valid) {
                auto pc = coord_system.get_physical_coordinates(
                    {i, j, k}, q, {0.5, 0.5, 0.5}, /*use_ghostzones=*/true
                );
                state_h(i, j, k, var_slot, q) = f(pc[0], pc[1], pc[2]);
            } else {
                state_h(i, j, k, var_slot, q) = nan;
            }
        }
    }
    Kokkos::deep_copy(state, state_h);
}

//---------------------------------------------------------------------
// Build a list of query points spanning one row along the x axis of a
// single quadrant -- cells {0, ..., nx-1}, drives the bias path at both
// edges when valid_gz < stencil_half.
//
// Queries are intentionally placed AWAY from the cell centre (and away
// from cell-corner / cell-face values that coincide with stencil knots)
// so the interpolator's basis-function evaluation is non-trivial:
//
//   - Lagrange: at a knot, all but one barycentric weight collapse to
//     zero, so the test would only verify "data at the knot equals the
//     polynomial at the knot" -- vacuously true by construction.
//   - Hermite cubic: a query at u=0 or u=1 picks only one tensor-product
//     knot value (psi_a(0)=1, phi_a(0)=0 etc.); the cubic basis is never
//     exercised.
//
// The offset (sx, sy, sz) is a fraction of dx in [-0.5, +0.5]. The same
// offset is applied at every cell. A second test pass with a sign-flipped
// offset covers the other Hermite-half dispatch.
//---------------------------------------------------------------------
struct query_set_t {
    std::vector<grace::point_host_t> points;
    std::vector<size_t> ipoints;
    std::vector<grace::intersected_cell_descriptor_t> icells;
};

query_set_t build_x_row_queries(size_t test_q,
                                std::array<double,3> const& cell_offset) {
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    auto& coord_system = coordinate_system::get();

    query_set_t qs;
    size_t const j0 = ny / 2;
    size_t const k0 = nz / 2;

    // Shift queries off cell-centre by `cell_offset` *fraction* of physical dx.
    // coord_system.get_spacing returns logical (1/nx within a tree); multiply
    // by tree extent to get physical dx. We assume isotropic-tree brick (the
    // Cartesian default), which is what the tests run on.
    double const dx_logical = coord_system.get_spacing(test_q);
    int64_t const itree     = grace::amr::get_quadrant_owner(test_q);
    auto    const tree_ext  = grace::amr::get_tree_spacing(itree);
    std::array<double,3> dx_phys{{
        dx_logical * tree_ext[0],
        dx_logical * tree_ext[1],
        dx_logical * tree_ext[2]
    }};

    for (size_t i = 0; i < nx; ++i) {
        // Cell centre, then shift by the requested fraction-of-dx offset.
        auto pc = coord_system.get_physical_coordinates(
            {i, j0, k0}, test_q, {0.5, 0.5, 0.5}, /*use_ghostzones=*/false
        );
        pc[0] += cell_offset[0] * dx_phys[0];
        pc[1] += cell_offset[1] * dx_phys[1];
        pc[2] += cell_offset[2] * dx_phys[2];

        size_t const pidx = qs.points.size();
        qs.points.push_back({pidx, {pc[0], pc[1], pc[2]}});
        qs.ipoints.push_back(pidx);
        // Cell descriptor is unchanged: shifting by < dx/2 keeps the
        // query in the same cell that the search would have placed it.
        qs.icells.push_back({i, j0, k0, test_q});
    }
    return qs;
}

// Off-centre offsets used by the tests below. Picked irrationally so the
// queries don't accidentally land on any special point (cell centre,
// face, or corner) of the stencil. The two variants flip the sign on
// each axis so Hermite's left-half / right-half dispatch is both
// exercised.
constexpr std::array<double,3> offset_pos = { 0.27, -0.19,  0.31};
constexpr std::array<double,3> offset_neg = {-0.27,  0.19, -0.31};

}  // namespace


//=====================================================================
// Lagrange order 4 -- NaN-fenced ghost budget.
//=====================================================================

TEST_CASE("grid_interpolator_t<lagrange,4>: NaN-fenced ghost budget, "
          "polynomial exactness", "[grid_interpolator][lagrange]")
{
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);

    // Lagrange<4> stencil is 5-wide. With basic_config (nx=16, ngz=2),
    // valid_gz can range over [0, ngz]:
    //   valid_gz=0  -> cell.i=0 needs bias=+2, cell.i=1 needs bias=+1.
    //                  Old code's |bias|<=1 cap would have failed here.
    //   valid_gz=1  -> cell.i=0 needs bias=+1.
    //   valid_gz=ngz=2 -> bias=0 for every cell.
    std::vector<int> valid_gz_values;
    for (int v = 1; v <= static_cast<int>(ngz); ++v) valid_gz_values.push_back(v);

    for (auto const& offset : {offset_pos, offset_neg}) {
        INFO("Lagrange<4> with cell offset ("
             << offset[0] << ", " << offset[1] << ", " << offset[2] << ")");

        auto queries = build_x_row_queries(/*test_q=*/0, offset);
        REQUIRE(queries.points.size() == static_cast<size_t>(nx));

        for (int valid_gz : valid_gz_values) {
            INFO("Lagrange<4> NaN-fenced with _valid_gz = " << valid_gz);

            fill_state_with_polynomial_and_nan_fence(0, valid_gz, poly_deg4);

            grid_interpolator_t<poly_kind::lagrange, 4> interp(valid_gz);
            interp.compute_weights(queries.points, queries.ipoints, queries.icells);

            Kokkos::View<double**, default_space> out("out_lagr", 0, 0);
            auto& state = variable_list::get().getstate();
            interp.interpolate(state, std::vector<int>{0}, out);

            auto out_h = Kokkos::create_mirror_view(out);
            Kokkos::deep_copy(out_h, out);

            for (size_t i = 0; i < queries.ipoints.size(); ++i) {
                auto const& pc = queries.points[queries.ipoints[i]].second;
                double const expected = poly_deg4(pc[0], pc[1], pc[2]);
                INFO("cell.i = " << queries.icells[i].i
                     << " coords = (" << pc[0] << ", " << pc[1] << ", " << pc[2] << ")"
                     << " valid_gz = " << valid_gz);
                // No NaN leakage from the stomped ghosts.
                REQUIRE(std::isfinite(out_h(i, 0)));
                // Polynomial-exact result.
                REQUIRE_THAT(out_h(i, 0),
                             Catch::Matchers::WithinAbs(expected, 1e-9));
            }
        }
    }
}


//=====================================================================
// Hermite cubic -- NaN-fenced ghost budget, value + analytic gradient.
//=====================================================================

TEST_CASE("grid_interpolator_t<hermite,3>: NaN-fenced ghost budget, "
          "value and analytic gradient",
          "[grid_interpolator][hermite]")
{
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);

    // Hermite<3> stencil is 4-wide with the half-aware shift. Stencil
    // half is effectively 2 on each side at half=1 (or the mirror at
    // half=0), so the bias path activates similarly to Lagrange<4>.
    // Two passes (offset_pos / offset_neg) make sure both half-dispatch
    // branches are exercised: a positive x-offset puts the query in the
    // right half (half=1, u in [0.5, 1.0)), a negative x-offset puts it
    // in the left half (half=0, u in (0.0, 0.5]).
    std::vector<int> valid_gz_values;
    for (int v = 1; v <= static_cast<int>(ngz); ++v) valid_gz_values.push_back(v);

    for (auto const& offset : {offset_pos, offset_neg}) {
        INFO("Hermite<3> with cell offset ("
             << offset[0] << ", " << offset[1] << ", " << offset[2] << ")");

        auto queries = build_x_row_queries(/*test_q=*/0, offset);
        REQUIRE(queries.points.size() == static_cast<size_t>(nx));

        for (int valid_gz : valid_gz_values) {
            INFO("Hermite<3> NaN-fenced with _valid_gz = " << valid_gz);

            fill_state_with_polynomial_and_nan_fence(0, valid_gz, poly_deg2);

            grid_interpolator_t<poly_kind::hermite, 3> interp(valid_gz);
            interp.compute_weights(queries.points, queries.ipoints, queries.icells);

            Kokkos::View<double**,  default_space> out     ("out_hrm",      0, 0);
            Kokkos::View<double***, default_space> out_grad("out_hrm_grad", 0, 0, 0);
            auto& state = variable_list::get().getstate();
            interp.interpolate_with_grad(state, std::vector<int>{0}, out, out_grad, true);

            auto out_h    = Kokkos::create_mirror_view(out);
            auto out_g_h  = Kokkos::create_mirror_view(out_grad);
            Kokkos::deep_copy(out_h,   out);
            Kokkos::deep_copy(out_g_h, out_grad);

            for (size_t i = 0; i < queries.ipoints.size(); ++i) {
                auto const& pc = queries.points[queries.ipoints[i]].second;
                double const expected = poly_deg2(pc[0], pc[1], pc[2]);
                auto const expected_grad = grad_poly_deg2(pc[0], pc[1], pc[2]);

                INFO("cell.i = " << queries.icells[i].i
                     << " coords = (" << pc[0] << ", " << pc[1] << ", " << pc[2] << ")"
                     << " valid_gz = " << valid_gz);

                REQUIRE(std::isfinite(out_h(i, 0)));
                REQUIRE_THAT(out_h(i, 0),
                             Catch::Matchers::WithinAbs(expected, 1e-9));

                for (int d = 0; d < 3; ++d) {
                    INFO("axis = " << d);
                    REQUIRE(std::isfinite(out_g_h(i, 0, d)));
                    REQUIRE_THAT(out_g_h(i, 0, d),
                                 Catch::Matchers::WithinAbs(expected_grad[d], 1e-9));
                }
            }
        }
    }
}


//---------------------------------------------------------------------------
// Lagrange Hessian
//---------------------------------------------------------------------------

TEST_CASE("grid_interpolator_t<lagrange,4>: exact value, gradient and Hessian "
          "for a cubic", "[grid_interpolator][lagrange]")
{
    // A degree-4 Lagrange basis reproduces any polynomial of degree <= 4
    // exactly, and so do its first and second derivatives.  The cubic below has
    // every mixed term present, so all six Hessian components are exercised
    // rather than only the diagonal.
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);

    auto f = [](double x, double y, double z) {
        return 1.0 + 2.0*x - 0.5*y + 0.25*z
             + 0.30*x*x - 0.20*y*y + 0.15*z*z
             + 0.40*x*y + 0.10*x*z - 0.35*y*z
             + 0.05*x*x*y - 0.06*y*y*z + 0.07*x*z*z;
    };
    auto grad = [](double x, double y, double z) {
        return std::array<double,3>{
            2.0 + 0.60*x + 0.40*y + 0.10*z + 0.10*x*y + 0.07*z*z,
           -0.5 - 0.40*y + 0.40*x - 0.35*z + 0.05*x*x - 0.12*y*z,
            0.25 + 0.30*z + 0.10*x - 0.35*y - 0.06*y*y + 0.14*x*z };
    };
    // Packed (xx, xy, xz, yy, yz, zz).
    auto hess = [](double x, double y, double z) {
        return std::array<double,6>{
            0.60 + 0.10*y,
            0.40 + 0.10*x,
            0.10 + 0.14*z,
           -0.40 - 0.12*z,
           -0.35 - 0.12*y,
            0.30 + 0.14*x };
    };

    auto queries = build_x_row_queries(/*test_q=*/0, offset_pos);
    REQUIRE(queries.points.size() == static_cast<size_t>(nx));

    int const valid_gz = static_cast<int>(ngz);
    fill_state_with_polynomial_and_nan_fence(0, valid_gz, f);

    grid_interpolator_t<poly_kind::lagrange, 4> interp(valid_gz);
    interp.compute_weights(queries.points, queries.ipoints, queries.icells);

    Kokkos::View<double**,  default_space> out("h_val",  0, 0);
    Kokkos::View<double***, default_space> grd("h_grad", 0, 0, 0);
    Kokkos::View<double***, default_space> hsn("h_hess", 0, 0, 0);

    auto& state = variable_list::get().getstate();
    interp.interpolate_with_hessian(state, std::vector<int>{0}, out, grd, hsn);

    auto out_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    auto grd_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), grd);
    auto hsn_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hsn);

    for (size_t i = 0; i < queries.ipoints.size(); ++i) {
        auto const& pc = queries.points[queries.ipoints[i]].second;
        double const x = pc[0], y = pc[1], z = pc[2];
        INFO("point " << i << " at (" << x << ", " << y << ", " << z << ")");

        REQUIRE_THAT(out_h(i,0), Catch::Matchers::WithinAbs(f(x,y,z), 1e-9));

        auto const g = grad(x,y,z);
        for (int d = 0; d < 3; ++d) {
            INFO("gradient component " << d);
            REQUIRE_THAT(grd_h(i,0,d), Catch::Matchers::WithinAbs(g[d], 1e-8));
        }

        auto const hx = hess(x,y,z);
        for (int d = 0; d < 6; ++d) {
            INFO("Hessian component " << d);
            REQUIRE_THAT(hsn_h(i,0,d), Catch::Matchers::WithinAbs(hx[d], 1e-7));
        }
    }
}


//---------------------------------------------------------------------------
// Smooth Lagrange
//---------------------------------------------------------------------------

namespace {

/// Value, gradient (x, y, z) and packed Hessian (xx, xy, xz, yy, yz, zz).
using jet_t = std::array<double,10>;

/// The derivative order of each jet_t entry.
constexpr std::array<int,10> jet_order = {0, 1, 1, 1, 2, 2, 2, 2, 2, 2};

/// p(x/L) q(y/L) r(z/L) with 1-D polynomials of degree `degree`, and its exact
/// derivatives. Every monomial x^a y^b z^c with a, b, c <= degree is present,
/// so a tensor-product stencil is exercised at its full order in the value and
/// in all six Hessian components. L keeps the arguments, and so the values,
/// of order one whatever the domain size.
struct product_polynomial_t {
    int    degree;
    double L;

    jet_t operator()(double x, double y, double z) const {
        static constexpr double cx[7] = {1.0,  0.7, -0.5,  0.3,  0.9, -0.4,  0.6};
        static constexpr double cy[7] = {0.8, -0.6,  0.4,  0.7, -0.3,  0.5, -0.2};
        static constexpr double cz[7] = {1.2,  0.5,  0.3, -0.8,  0.2,  0.6,  0.4};
        auto const p = horner(cx, x / L);
        auto const q = horner(cy, y / L);
        auto const r = horner(cz, z / L);
        double const i1 = 1.0 / L, i2 = i1 * i1;
        return { p[0]*q[0]*r[0],
                 p[1]*q[0]*r[0]*i1, p[0]*q[1]*r[0]*i1, p[0]*q[0]*r[1]*i1,
                 p[2]*q[0]*r[0]*i2, p[1]*q[1]*r[0]*i2, p[1]*q[0]*r[1]*i2,
                 p[0]*q[2]*r[0]*i2, p[0]*q[1]*r[1]*i2, p[0]*q[0]*r[2]*i2 };
    }

private:
    /// A 1-D polynomial and its first two derivatives.
    std::array<double,3> horner(double const* c, double s) const {
        double v = 0.0, d1 = 0.0, d2 = 0.0;
        for (int n = degree; n >= 0; --n) {
            d2 = d2 * s + 2.0 * d1;
            d1 = d1 * s + v;
            v  = v  * s + c[n];
        }
        return {v, d1, d2};
    }
};

/// Run the Hessian kernel of `interp` on variable slot 0 at `queries`.
template <typename Interp>
std::vector<jet_t> sample_jets(Interp& interp, query_set_t const& queries) {
    using namespace grace;
    interp.compute_weights(queries.points, queries.ipoints, queries.icells);

    Kokkos::View<double**,  default_space> val("jet_val",  0, 0);
    Kokkos::View<double***, default_space> grd("jet_grad", 0, 0, 0);
    Kokkos::View<double***, default_space> hsn("jet_hess", 0, 0, 0);
    interp.interpolate_with_hessian(variable_list::get().getstate(),
                                    std::vector<int>{0}, val, grd, hsn);

    auto val_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), val);
    auto grd_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), grd);
    auto hsn_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hsn);

    std::vector<jet_t> jets(queries.ipoints.size());
    for (size_t i = 0; i < jets.size(); ++i) {
        jets[i][0] = val_h(i,0);
        for (int d = 0; d < 3; ++d) jets[i][1 + d] = grd_h(i,0,d);
        for (int d = 0; d < 6; ++d) jets[i][4 + d] = hsn_h(i,0,d);
    }
    return jets;
}

}  // namespace

TEMPLATE_TEST_CASE_SIG("grid_interpolator_t<lagrange_smooth>: exact value, "
                       "gradient and Hessian within any ghost budget",
                       "[grid_interpolator][lagrange_smooth]",
                       ((int Order), Order), 4, 6)
{
    // Blending two stencils that are each exact for a polynomial of degree
    // <= Order leaves it exact, derivatives included: the blend's own
    // derivatives multiply the difference of the two, which is zero. So the
    // interpolant must reproduce such a polynomial to round-off -- both where
    // the blend is used and where, short of ghost cells, it falls back to a
    // single inward-shifted stencil. The NaN fence turns any read beyond the
    // budget into a failure.
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);

    product_polynomial_t const f{Order, get_param<double>("amr", "xmax")};

    for (int valid_gz = 1; valid_gz <= static_cast<int>(ngz); ++valid_gz) {
        fill_state_with_polynomial_and_nan_fence(
            0, valid_gz, [&f](double x, double y, double z) { return f(x,y,z)[0]; });

        grid_interpolator_t<poly_kind::lagrange_smooth, Order> interp(valid_gz);

        // Both signs: they select the two halves of a cell, which blend with
        // different neighbours.
        for (auto const& offset : {offset_pos, offset_neg}) {
            auto const queries = build_x_row_queries(/*test_q=*/0, offset);
            auto const got     = sample_jets(interp, queries);

            for (size_t i = 0; i < got.size(); ++i) {
                auto const& x = queries.points[queries.ipoints[i]].second;
                auto const want = f(x[0], x[1], x[2]);
                INFO("order " << Order << ", valid_gz " << valid_gz << ", cell "
                     << i << ", offset " << offset[0]);
                for (int c = 0; c < 10; ++c) {
                    INFO("jet entry " << c << " (derivative order "
                         << jet_order[c] << ")");
                    double const tol = jet_order[c] == 0 ? 1e-10
                                     : jet_order[c] == 1 ? 1e-9 : 1e-8;
                    REQUIRE_THAT(got[i][c], Catch::Matchers::WithinAbs(want[c], tol));
                }
            }
        }
    }
}

namespace {

/// A function that is not a polynomial, with about ten cells of quadrant 0 per
/// wavelength: coarse enough that the interpolation error, and with it the
/// jump of plain Lagrange at a cell face, is far above round-off.
struct wave_t {
    double k;   ///< wavenumber, 0.6 / dx

    wave_t() {
        auto& coords = grace::coordinate_system::get();
        double const dx =
              coords.get_physical_coordinates({1, 0, 0}, 0, {0.5,0.5,0.5}, false)[0]
            - coords.get_physical_coordinates({0, 0, 0}, 0, {0.5,0.5,0.5}, false)[0];
        k = 0.6 / dx;
    }
    double operator()(double x, double y, double z) const {
        return std::sin(k*x + 0.3) * std::cos(k*y - 0.2) * std::sin(k*z + 0.5);
    }
    /// A jet entry in units of the function's own scale, k^(derivative order).
    double scaled(double v, int entry) const {
        return v / std::pow(k, jet_order[entry]);
    }
};

}  // namespace

TEMPLATE_TEST_CASE_SIG("grid_interpolator_t<lagrange_smooth>: value, gradient "
                       "and Hessian are continuous, where plain Lagrange jumps",
                       "[grid_interpolator][lagrange_smooth]",
                       ((int Order), Order), 4, 6)
{
    // The point of the smooth variant. Within a block the interpolant changes
    // form in two places: at a cell face, where a query passes from one cell's
    // window to the next, and at a cell centre, where the pair of stencils
    // being blended changes. Sample either side of both. Plain Lagrange
    // switches stencil at the faces and differs across them by its
    // interpolation error; the smooth interpolant must not.
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);
    REQUIRE(nx > 1);

    wave_t const f;

    // Offsets are in units of dx, so two samples either side of a point are
    // 2 * delta * dx apart and f itself changes by ~ 2 * delta * k dx.
    double const delta = 1e-8;
    auto row = [&](double x_offset) {
        return build_x_row_queries(/*test_q=*/0,
                                   {x_offset, offset_pos[1], offset_pos[2]});
    };
    auto const below_face   = row( 0.5 - delta);   // top of cell i
    auto const above_face   = row(-0.5 + delta);   // bottom of cell i
    auto const below_centre = row(-delta);
    auto const above_centre = row( delta);

    // Largest difference between a[i] and b[i + shift] over the row and the
    // ten outputs.
    auto max_jump = [&](std::vector<jet_t> const& a, std::vector<jet_t> const& b,
                        size_t shift) {
        double worst = 0.0;
        for (size_t i = 0; i + shift < a.size(); ++i)
            for (int c = 0; c < 10; ++c)
                worst = std::max(worst,
                                 std::abs(f.scaled(a[i][c] - b[i + shift][c], c)));
        return worst;
    };

    for (int valid_gz = 1; valid_gz <= static_cast<int>(ngz); ++valid_gz) {
        fill_state_with_polynomial_and_nan_fence(0, valid_gz, f);

        grid_interpolator_t<poly_kind::lagrange_smooth, Order> smooth(valid_gz);
        grid_interpolator_t<poly_kind::lagrange,        Order> plain(valid_gz);

        // The top of cell i meets the bottom of cell i + 1.
        double const face_smooth = max_jump(sample_jets(smooth, below_face),
                                            sample_jets(smooth, above_face), 1);
        double const face_plain  = max_jump(sample_jets(plain,  below_face),
                                            sample_jets(plain,  above_face), 1);
        double const centre_smooth = max_jump(sample_jets(smooth, below_centre),
                                              sample_jets(smooth, above_centre), 0);

        INFO("order " << Order << ", valid_gz " << valid_gz << ": jump at faces "
             << face_smooth << " smooth, " << face_plain << " plain; at centres "
             << centre_smooth << " smooth");
        REQUIRE(face_smooth   < 1e-6);
        REQUIRE(centre_smooth < 1e-6);
        // The control: at this resolution switching stencils does show.
        REQUIRE(face_plain > 100.0 * face_smooth);
    }
}

TEMPLATE_TEST_CASE_SIG("grid_interpolator_t<lagrange_smooth>: gradient and "
                       "Hessian are the derivatives of the interpolant",
                       "[grid_interpolator][lagrange_smooth]",
                       ((int Order), Order), 4, 6)
{
    // A solver differentiates through the samples, so the gradient returned
    // must be the gradient of the value field returned, and the Hessian that
    // of the gradient -- inside the blend too, where both pick up terms from
    // the derivatives of the blending function. Exactness on polynomials
    // cannot see those terms (they multiply the difference of two stencils
    // that agree), so compare against central differences of the interpolant
    // itself, on a function that is not a polynomial.
    using namespace grace;
    DECLARE_GRID_EXTENTS;
    REQUIRE(nq > 0);

    wave_t const f;

    // Step in units of dx. Truncation ~ (eps k dx)^2 / 6 ~ 6e-10 relative,
    // round-off ~ 1e-16 / (eps k dx) ~ 2e-12.
    double const eps = 1e-4;

    // Packed Hessian index of (d, e).
    constexpr int hess_index[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};

    int const valid_gz = static_cast<int>(ngz);
    fill_state_with_polynomial_and_nan_fence(0, valid_gz, f);
    grid_interpolator_t<poly_kind::lagrange_smooth, Order> interp(valid_gz);

    for (auto const& offset : {offset_pos, offset_neg}) {
        auto const queries = build_x_row_queries(/*test_q=*/0, offset);
        auto const here    = sample_jets(interp, queries);
        double const dx = queries.points[1].second[0] - queries.points[0].second[0];

        for (int d = 0; d < 3; ++d) {
            auto plus = offset, minus = offset;
            plus[d]  += eps;
            minus[d] -= eps;
            auto const up = sample_jets(interp, build_x_row_queries(0, plus));
            auto const dn = sample_jets(interp, build_x_row_queries(0, minus));

            for (size_t i = 0; i < here.size(); ++i) {
                INFO("order " << Order << ", cell " << i << ", offset "
                     << offset[0] << ", differentiating along axis " << d);
                auto diff = [&](int entry) {
                    return (up[i][entry] - dn[i][entry]) / (2.0 * eps * dx);
                };
                // d/dx_d of the value is the gradient ...
                REQUIRE_THAT(f.scaled(here[i][1 + d], 1 + d),
                    Catch::Matchers::WithinAbs(f.scaled(diff(0), 1 + d), 1e-7));
                // ... and d/dx_d of the gradient is the Hessian.
                for (int e = 0; e < 3; ++e) {
                    int const h = hess_index[d][e];
                    REQUIRE_THAT(f.scaled(here[i][h], h),
                        Catch::Matchers::WithinAbs(f.scaled(diff(1 + e), h), 1e-7));
                }
            }
        }
    }
}
