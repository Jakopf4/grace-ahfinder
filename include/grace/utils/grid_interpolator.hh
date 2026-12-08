/**
 * @file grid_interpolator.hh
 * @author Carlo Musolino (carlo.musolino@aei.mpg.de)
 * @brief Unified grid-to-point interpolation for GRACE.
 *
 *        Provides a single class template
 *
 *            grid_interpolator_t<poly_kind Kind, int Degree>
 *
 *        with three specializations:
 *
 *          - poly_kind::lagrange   classical barycentric Lagrange of given
 *                                  order; values only.
 *          - poly_kind::lagrange_smooth
 *                                  the same polynomials, blended across each
 *                                  cell so that value, gradient and Hessian
 *                                  are continuous across cell faces. For
 *                                  anything that is *solved* on sampled data
 *                                  (the horizon finder); see the
 *                                  specialization for why.
 *          - poly_kind::hermite    tensor-product Hermite (currently cubic,
 *                                  Degree==3), with both value and analytic
 *                                  gradient. Knot derivatives are NOT input
 *                                  data: they are computed in-kernel by
 *                                  central FD on the same f stencil that
 *                                  Lagrange uses, so the data API is
 *                                  identical across kinds.
 *
 *        Each diagnostic picks its kind by template parameter at the call
 *        site. The shared search infrastructure (point_host_t,
 *        intersected_cell_descriptor_t, grace_search_points, ...) lives
 *        here and is reused by both specializations.
 *
 *        Backward compatibility: include/grace/utils/lagrange_interpolation.hh
 *        is a thin shim around this header that exposes
 *
 *            template<int Order>
 *            using lagrange_interpolator_t =
 *                grid_interpolator_t<poly_kind::lagrange, Order>;
 *
 *        so existing call sites keep working unchanged.
 *
 * @date 2026-04-27
 *
 * @copyright This file is part of GRACE.
 * GRACE is an evolution framework that uses Finite Difference / Volume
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

#ifndef GRACE_UTILS_GRID_INTERPOLATOR_HH
#define GRACE_UTILS_GRID_INTERPOLATOR_HH

#include <grace_config.h>
#include <grace/utils/device.h>
#include <grace/utils/inline.h>
#include <grace/utils/math.hh>
#include <grace/errors/assert.hh>
#include <grace/IO/surface_IO_utils.hh>
#include <grace/coordinates/coordinate_systems.hh>
#include <grace/amr/amr_functions.hh>

#include <Kokkos_Core.hpp>

#include <vector>
#include <array>
#include <utility>

namespace grace {

//=========================================================================
// Shared search / cell descriptor infrastructure (used by both kinds).
//=========================================================================

/**
 * @brief Point descriptor used to drive the p4est local search.
 */
using point_host_t = std::pair<size_t, std::array<double,3>>;

/**
 * @brief Local cell descriptor for the cell containing a point.
 *        (i,j,k) are zero-offset cell indices within quadrant q.
 */
struct intersected_cell_descriptor_t {
    size_t i, j, k;
    size_t q;
};

/**
 * @brief Set of cells plus identifiers tying them to the points they contain.
 */
struct intersected_cell_set_t {
    std::vector<intersected_cell_descriptor_t>* cells;
    std::vector<size_t>* point_idx;
};

/**
 * @brief p4est_search_local callback: finds which local quadrant contains a
 *        given point, then computes the (i,j,k) of the cell within that
 *        quadrant. The forest's user_pointer must be set to an
 *        intersected_cell_set_t* before invocation.
 */
static int
grace_search_points(
    p4est_t* forest,
    p4est_topidx_t which_tree,
    p4est_quadrant_t* quadrant,
    p4est_locidx_t local_num,
    void* point
)
{
    DECLARE_GRID_EXTENTS;
    auto point_desc = static_cast<point_host_t*>(point);
    auto p_idx = point_desc->first;
    auto pcoords = point_desc->second;
    auto cube = amr::detail::make_cube(amr::quadrant_t{quadrant}, which_tree);
    bool contained = (
        pcoords[0] < cube.v[1][0] && pcoords[0] >= cube.v[0][0] &&
        pcoords[1] < cube.v[2][1] && pcoords[1] >= cube.v[0][1] &&
        pcoords[2] < cube.v[4][2] && pcoords[2] >= cube.v[0][2]
    );
    if (!contained) return 0;

    if (local_num >= 0) {
        auto quadid = local_num;
        double xoff = pcoords[0] - cube.v[0][0];
        double yoff = pcoords[1] - cube.v[0][1];
        double zoff = pcoords[2] - cube.v[0][2];
        double idx  = static_cast<double>(nx) / (cube.v[1][0] - cube.v[0][0]);
        size_t i = std::min(nx-1, std::max(0UL, size_t(xoff * idx)));
        size_t j = std::min(ny-1, std::max(0UL, size_t(yoff * idx)));
        size_t k = std::min(nz-1, std::max(0UL, size_t(zoff * idx)));
        intersected_cell_descriptor_t desc;
        desc.i = i; desc.j = j; desc.k = k; desc.q = quadid;
        auto intersected_cells = static_cast<intersected_cell_set_t*>(forest->user_pointer);
        intersected_cells->cells->push_back(desc);
        intersected_cells->point_idx->push_back(p_idx);
    }
    return 1;
}

//=========================================================================
// Polynomial kind tag.
//=========================================================================

enum class poly_kind { lagrange, lagrange_smooth, hermite };

//=========================================================================
// Primary template (no general definition).
//=========================================================================

template <poly_kind Kind, int Degree>
struct grid_interpolator_t;

//=========================================================================
// Lagrange specialization.
//
// This is the existing grace::lagrange_interpolator_t<Order> logic, hoisted
// behind the unified template. Order == polynomial degree, stencil width
// Order+1, halo width (Order+1)/2.
//=========================================================================

/**
 * @brief Per-query barycentric weights for Lagrange interpolation of given
 *        order (Order+1 weights per axis).
 */
template <size_t order>
struct interp_weights_t {
    double w [order+1][3];   ///< basis value
    double w1[order+1][3];   ///< d/dx of the basis, physical units
    double w2[order+1][3];   ///< d2/dx2 of the basis, physical units
};

template <int Order>
struct grid_interpolator_t<poly_kind::lagrange, Order> {

    static constexpr poly_kind kind              = poly_kind::lagrange;
    static constexpr int       polynomial_degree = Order;
    static constexpr int       stencil_width     = Order + 1;
    /// Half-width of the stencil: H knots to the left of the query cell,
    /// (Order+1) - H to the right, where H = (Order+1)/2 (integer floor).
    static constexpr int       stencil_half      = (Order + 1) / 2;

    grid_interpolator_t(int valid_gz)
        : _valid_gz(valid_gz)
    {}

    /// Value-only interpolation at the previously-registered query points.
    void interpolate(
        grace::var_array_t data,
        std::vector<int> const& var_idx_h,
        Kokkos::View<double**, grace::default_space>& out
    ) const
    {
        DECLARE_GRID_EXTENTS;
        using namespace grace;
        using namespace Kokkos;

        auto nvars = var_idx_h.size();

        readonly_view_t<int> var_idx;
        deep_copy_vec_to_const_view(var_idx, var_idx_h);

        Kokkos::realloc(out, npoints, nvars);

        auto icells     = intersected_cells;
        auto iweights   = interp_weights;
        auto istencils  = interp_stencils;

        MDRangePolicy<Rank<2>> policy({0,0}, {npoints, static_cast<long>(nvars)});
        parallel_for(
            GRACE_EXECUTION_TAG("IO", "interp_to_sphere"),
            policy,
            KOKKOS_LAMBDA (int const& ip, int const& iv) {
                auto const& cell = icells(ip);
                auto q  = cell.q;
                auto w  = iweights(ip);
                auto u  = subview(data, ALL(), ALL(), ALL(), var_idx(iv), q);
                int bx = istencils(ip,0);
                int by = istencils(ip,1);
                int bz = istencils(ip,2);

                constexpr int H = stencil_half;
                double val{0};
                for (int i = 0; i < Order+1; ++i) {
                    for (int j = 0; j < Order+1; ++j) {
                        for (int k = 0; k < Order+1; ++k) {
                            int io = i - H + bx;
                            int jo = j - H + by;
                            int ko = k - H + bz;
                            int ic = static_cast<int>(ngz + cell.i) + io;
                            int jc = static_cast<int>(ngz + cell.j) + jo;
                            int kc = static_cast<int>(ngz + cell.k) + ko;
                            val += w.w[i][0] * w.w[j][1] * w.w[k][2] * u(ic,jc,kc);
                        }
                    }
                }
                out(ip,iv) = val;
            }
        );
    }

    /**
     * @brief Interpolate values, Cartesian gradients and Hessians.
     *
     * @param out       (npoints, nvars)
     * @param out_grad  (npoints, nvars, 3)      -- d/dx, d/dy, d/dz
     * @param out_hess  (npoints, nvars, 6)      -- packed symmetric
     *                  (xx, xy, xz, yy, yz, zz), matching adm_sym ordering.
     *
     * The Hessian is what the intrinsic curvature of a surface needs: the
     * 2-metric's second angular derivatives pull in d_k d_l gamma_ij, which no
     * amount of angular resolution can supply.
     *
     * Second derivatives converge one order slower than the gradient, so at
     * Order = 4 expect O(h^3) here against O(h^4) on values.
     */
    void interpolate_with_hessian(
        grace::var_array_t data,
        std::vector<int> const& var_idx_h,
        Kokkos::View<double**,  grace::default_space>& out,
        Kokkos::View<double***, grace::default_space>& out_grad,
        Kokkos::View<double***, grace::default_space>& out_hess
    ) const
    {
        DECLARE_GRID_EXTENTS;
        using namespace grace;
        using namespace Kokkos;

        auto nvars = var_idx_h.size();

        readonly_view_t<int> var_idx;
        deep_copy_vec_to_const_view(var_idx, var_idx_h);

        Kokkos::realloc(out,      npoints, nvars);
        Kokkos::realloc(out_grad, npoints, nvars, 3);
        Kokkos::realloc(out_hess, npoints, nvars, 6);

        auto icells     = intersected_cells;
        auto iweights   = interp_weights;
        auto istencils  = interp_stencils;

        MDRangePolicy<Rank<2>> policy({0,0}, {npoints, static_cast<long>(nvars)});
        parallel_for(
            GRACE_EXECUTION_TAG("IO", "interp_lagrange_hessian"),
            policy,
            KOKKOS_LAMBDA (int const& ip, int const& iv) {
                auto const& cell = icells(ip);
                auto q  = cell.q;
                auto w  = iweights(ip);
                auto u  = subview(data, ALL(), ALL(), ALL(), var_idx(iv), q);
                int bx = istencils(ip,0);
                int by = istencils(ip,1);
                int bz = istencils(ip,2);

                constexpr int H = stencil_half;

                double val = 0.0;
                double g[3]  = {0.0, 0.0, 0.0};
                double hh[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

                for (int i = 0; i < Order+1; ++i) {
                    int const ic = static_cast<int>(ngz + cell.i) + i - H + bx;
                    for (int j = 0; j < Order+1; ++j) {
                        int const jc = static_cast<int>(ngz + cell.j) + j - H + by;
                        for (int k = 0; k < Order+1; ++k) {
                            int const kc = static_cast<int>(ngz + cell.k) + k - H + bz;
                            double const f = u(ic,jc,kc);

                            double const a0 = w.w [i][0], b0 = w.w [j][1], c0 = w.w [k][2];
                            double const a1 = w.w1[i][0], b1 = w.w1[j][1], c1 = w.w1[k][2];
                            double const a2 = w.w2[i][0], b2 = w.w2[j][1], c2 = w.w2[k][2];

                            val  += a0 * b0 * c0 * f;

                            g[0] += a1 * b0 * c0 * f;
                            g[1] += a0 * b1 * c0 * f;
                            g[2] += a0 * b0 * c1 * f;

                            hh[0] += a2 * b0 * c0 * f;   // xx
                            hh[1] += a1 * b1 * c0 * f;   // xy
                            hh[2] += a1 * b0 * c1 * f;   // xz
                            hh[3] += a0 * b2 * c0 * f;   // yy
                            hh[4] += a0 * b1 * c1 * f;   // yz
                            hh[5] += a0 * b0 * c2 * f;   // zz
                        }
                    }
                }

                out(ip,iv) = val;
                for (int d = 0; d < 3; ++d) out_grad(ip,iv,d) = g[d];
                for (int d = 0; d < 6; ++d) out_hess(ip,iv,d) = hh[d];
            }
        );
    }

    void compute_weights(
        std::vector<point_host_t> const& points,
        std::vector<size_t> const& ipoints,
        std::vector<intersected_cell_descriptor_t> const& icells
    ) {
        DECLARE_GRID_EXTENTS;
        auto& coord_system = grace::coordinate_system::get();

        npoints = ipoints.size();
        weights.resize(npoints);
        stencils.resize(npoints);

        auto wj = get_barycentric_weights();
        for (int i = 0; i < npoints; ++i) {
            auto pidx = ipoints[i];
            auto const& point_coords = points[pidx].second;
            auto const ijkq = icells[i];
            double const dx = coord_system.get_spacing(ijkq.q);

            // Compute the legal stencil-bias range from the global stencil
            // index constraint
            //
            //     ngz + cell_d + (p - H) + bias_d  in
            //         [ngz - _valid_gz,  nx + ngz + _valid_gz - 1]
            //
            // for p in {0..Order}. This rearranges to
            //
            //     bias_d in [b_min, b_max]
            //     b_min = H - cell_d - _valid_gz
            //     b_max = nx + _valid_gz - 1 - cell_d - (Order - H)
            //
            // Pick the smallest |bias| that lies in [b_min, b_max]:
            // 0 if it's already inside, else clamp to whichever bound is
            // violated.
            constexpr int H = stencil_half;
            std::array<int,3> bias{{0,0,0}};
            {
                std::array<long,3> ijk_l{{
                    static_cast<long>(ijkq.i),
                    static_cast<long>(ijkq.j),
                    static_cast<long>(ijkq.k)
                }};
                std::array<long,3> nxyz{{
                    static_cast<long>(nx),
                    static_cast<long>(ny),
                    static_cast<long>(nz)
                }};
                for (int idir = 0; idir < 3; ++idir) {
                    long const b_min = static_cast<long>(H) - ijk_l[idir]
                                       - static_cast<long>(_valid_gz);
                    long const b_max = nxyz[idir] + static_cast<long>(_valid_gz)
                                       - 1L - ijk_l[idir]
                                       - static_cast<long>(Order - H);
                    ASSERT(b_min <= b_max,
                        "grid_interpolator_t<lagrange," << Order << ">: grid is too small "
                        "for the stencil along axis " << idir
                        << " (cell=" << ijk_l[idir] << ", nx=" << nxyz[idir]
                        << ", _valid_gz=" << _valid_gz
                        << ", b_min=" << b_min << ", b_max=" << b_max << ").");
                    long b = 0;
                    if (b_min > 0)      b = b_min;
                    else if (b_max < 0) b = b_max;
                    bias[idir] = static_cast<int>(b);
                }
            }
            stencils[i] = bias;

            interp_weights_t<Order> iweights;
            for (int idir = 0; idir < 3; ++idir) {
                double norm{0};
                for (int ic = 0; ic < Order+1; ++ic) {
                    int off = ic - H + bias[idir];
                    std::array<size_t,3> ijk{{
                        ijkq.i + off * (idir==0),
                        ijkq.j + off * (idir==1),
                        ijkq.k + off * (idir==2)
                    }};
                    auto pcoords = coord_system.get_physical_coordinates(
                        ijk, ijkq.q, {0.5,0.5,0.5}, false
                    );
                    double wL = dx * wj[ic] /
                        (point_coords[idir] - pcoords[idir]
                         + 1e-15 * std::copysign(1.0, point_coords[idir] - pcoords[idir]));
                    norm += wL;
                    iweights.w[ic][idir] = wL;
                }
                for (int ic = 0; ic < Order+1; ++ic) {
                    iweights.w[ic][idir] /= norm;
                }

                // Basis derivatives.
                //
                // Differentiating the barycentric form above is ill-conditioned
                // as the query approaches a node, so the derivatives are built
                // from the product form in the local uniform coordinate
                // s = (x - x_node0)/dx, where the nodes sit at integers
                // 0..Order:
                //
                //     L_i(s)   = prod_{j!=i} (s-j)            / D_i
                //     L_i'(s)  = sum_k prod_{j!=i,k} (s-j)    / D_i
                //     L_i''(s) = sum_k sum_{m!=k} prod_{j!=i,k,m} (s-j) / D_i
                //
                // with D_i = prod_{j!=i} (i-j). No division by (s-j) appears,
                // so this stays accurate right at the nodes. At Order = 4 it is
                // a few hundred flops per point per axis, on the host, once.
                {
                    // Position of the query in units of dx, measured from the
                    // first stencil node.
                    int const off0 = 0 - H + bias[idir];
                    int const off1 = 1 - H + bias[idir];
                    std::array<size_t,3> ijk0{{
                        ijkq.i + off0 * (idir==0),
                        ijkq.j + off0 * (idir==1),
                        ijkq.k + off0 * (idir==2)
                    }};
                    std::array<size_t,3> ijk1{{
                        ijkq.i + off1 * (idir==0),
                        ijkq.j + off1 * (idir==1),
                        ijkq.k + off1 * (idir==2)
                    }};
                    auto p0 = coord_system.get_physical_coordinates(
                        ijk0, ijkq.q, {0.5,0.5,0.5}, false);
                    auto p1 = coord_system.get_physical_coordinates(
                        ijk1, ijkq.q, {0.5,0.5,0.5}, false);

                    // PHYSICAL node spacing, taken from the node positions
                    // themselves.  coord_system.get_spacing() is *logical*
                    // (1/nx within a tree); it cancels out of the barycentric
                    // value weights above but emphatically does not cancel when
                    // converting d/ds into d/dx.
                    double const dx_phys = p1[idir] - p0[idir];
                    double const sq = (point_coords[idir] - p0[idir]) / dx_phys;

                    double const inv_dx  = 1.0 / dx_phys;
                    double const inv_dx2 = inv_dx * inv_dx;

                    for (int ic = 0; ic < Order+1; ++ic) {
                        double denom = 1.0;
                        for (int j = 0; j < Order+1; ++j)
                            if (j != ic) denom *= static_cast<double>(ic - j);

                        double d1 = 0.0, d2 = 0.0;
                        for (int k = 0; k < Order+1; ++k) {
                            if (k == ic) continue;
                            double prod1 = 1.0;
                            for (int j = 0; j < Order+1; ++j)
                                if (j != ic && j != k) prod1 *= (sq - j);
                            d1 += prod1;

                            for (int m = 0; m < Order+1; ++m) {
                                if (m == ic || m == k) continue;
                                double prod2 = 1.0;
                                for (int j = 0; j < Order+1; ++j)
                                    if (j != ic && j != k && j != m) prod2 *= (sq - j);
                                d2 += prod2;
                            }
                        }
                        iweights.w1[ic][idir] = d1 * inv_dx  / denom;
                        iweights.w2[ic][idir] = d2 * inv_dx2 / denom;
                    }
                }
            }
            weights[i] = iweights;
        }

        deep_copy_vec_to_const_view(intersected_cells, icells);
        deep_copy_vec_to_const_2D_view(interp_stencils, stencils);
        deep_copy_vec_to_const_view(interp_weights, weights);
    }

    std::array<double, Order+1> get_barycentric_weights() const {
        std::vector<double> nodes(Order+1);
        for (int inode = 0; inode < Order+1; ++inode) nodes[inode] = inode;
        std::array<double, Order+1> w;
        for (int i = 0; i < Order+1; ++i) {
            double ww = 1;
            for (int j = 0; j < Order+1; ++j) {
                if (i == j) continue;
                ww *= nodes[i] - nodes[j];
            }
            w[i] = 1.0 / ww;
        }
        return w;
    }

    int _valid_gz;

    // host storage
    std::vector<std::array<int,3>>          stencils;
    std::vector<interp_weights_t<Order>>    weights;

    // device storage
    int npoints;
    readonly_view_t<intersected_cell_descriptor_t> intersected_cells;
    readonly_view_t<interp_weights_t<Order>>       interp_weights;
    readonly_twod_view_t<int,3>                    interp_stencils;
};

//=========================================================================
// Smooth Lagrange specialization.
//
// Plain Lagrange picks its stencil by the cell that contains the query, so
// the interpolant jumps at every cell face: the two stencils either side of a
// face are different polynomials, and they disagree there by the
// interpolation error. At block faces, where a short ghost budget forces both
// sides onto one-sided stencils, the jump is larger still. The gradient and
// Hessian jump too.
//
// That is harmless for output but not for a solve. The horizon finder drives
// Theta -- which depends on d_k gamma_ij -- to zero by Newton, and a residual
// that jumps can step over zero instead of passing through it. When the
// root lands on a face, Newton bounces across it in a two-cycle and never
// converges (seen on Kerr-Schild: max|P Theta| stuck at ~6e-5 on the
// equatorially symmetric grid, ~3e-4 on the full grid with a wider ghost
// budget). The +/- delta radial finite difference that builds the Jacobian
// straddles the same jump and is corrupted with it.
//
// The fix here keeps the polynomials and removes the switching. Between two
// adjacent cell centres x_L and x_{L+1}, at t = (x - x_L)/h in [0,1], blend the
// two order-`Order` stencils centred on L and on L+1:
//
//     f(x) = (1 - s(t)) P_L(x) + s(t) P_{L+1}(x),
//     s(t) = 6 t^5 - 15 t^4 + 10 t^3.
//
// s, s' and s'' match their limits at both ends, and the stencil centred on a
// node is the one used on both sides of it, so f, f' and f'' are continuous
// everywhere. Accuracy order is unchanged: P_{L+1} - P_L = O(h^{Order+1}), so
// the terms s' (P_{L+1} - P_L) and s'' (P_{L+1} - P_L) contribute O(h^Order)
// to the gradient and O(h^{Order-1}) to the Hessian, the orders they already
// have. On reflection-filled ghosts the blend is also exactly mirror-symmetric
// about the symmetry plane (s(1-t) = 1 - s(t)), so even fields have zero
// normal derivative on it.
//
// The blended weights are again a tensor product of 1-D weights, now over
// Order + 2 nodes, so this reuses the Lagrange kernels of order Order + 1 and
// only computes different weights.
//
// The blend needs Order/2 + 1 valid ghost cells (`smooth_ghost_width`). Where
// the budget is shorter, the query falls back to the plain stencil, biased
// inward as usual, and is continuous everywhere except within those cells of
// a block face. Faces between refinement levels stay discontinuous regardless:
// the two sides read different data there, not just different stencils.
//=========================================================================

template <int Order>
struct grid_interpolator_t<poly_kind::lagrange_smooth, Order>
    : grid_interpolator_t<poly_kind::lagrange, Order + 1>
{
    static_assert(Order % 2 == 0,
        "lagrange_smooth blends odd-width stencils centred on cell centres; "
        "Order must be even.");

    using base_t = grid_interpolator_t<poly_kind::lagrange, Order + 1>;

    static constexpr poly_kind kind              = poly_kind::lagrange_smooth;
    static constexpr int       polynomial_degree = Order;
    static constexpr int       stencil_width     = Order + 2;
    /// Ghost cells needed for the blend to be available everywhere in a block.
    static constexpr int       smooth_ghost_width = Order / 2 + 1;

    explicit grid_interpolator_t(int valid_gz) : base_t(valid_gz) {}

    void compute_weights(
        std::vector<point_host_t> const& points,
        std::vector<size_t> const& ipoints,
        std::vector<intersected_cell_descriptor_t> const& icells
    ) {
        DECLARE_GRID_EXTENTS;
        auto& coord_system = grace::coordinate_system::get();

        // The base kernels index node ic of the window at cell offset
        // ic - H + bias from the containing cell.
        constexpr int H = base_t::stencil_half;
        constexpr int W = Order + 2;
        constexpr int R = Order / 2;      // half-width of one stencil

        int const npts = static_cast<int>(ipoints.size());
        this->npoints = npts;
        this->weights.resize(npts);
        this->stencils.resize(npts);

        long const nxyz[3] = { static_cast<long>(nx),
                               static_cast<long>(ny),
                               static_cast<long>(nz) };
        long const gz = static_cast<long>(this->_valid_gz);

        for (int i = 0; i < npts; ++i) {
            auto const& x    = points[ipoints[i]].second;
            auto const  cell = icells[i];
            long const  c3[3] = { static_cast<long>(cell.i),
                                  static_cast<long>(cell.j),
                                  static_cast<long>(cell.k) };

            // Centre of the containing cell and of its upper neighbour: both
            // have non-negative indices, and the other nodes sit at uniform
            // spacing from them.
            auto const xc = coord_system.get_physical_coordinates(
                {cell.i, cell.j, cell.k}, cell.q, {0.5,0.5,0.5}, false);
            auto const xn = coord_system.get_physical_coordinates(
                {cell.i + 1, cell.j + 1, cell.k + 1}, cell.q, {0.5,0.5,0.5}, false);

            interp_weights_t<Order + 1> iw{};
            std::array<int,3> bias{{0,0,0}};

            for (int d = 0; d < 3; ++d) {
                long const c = c3[d];
                long const n = nxyz[d];
                double const h = xn[d] - xc[d];
                double const u = (x[d] - xc[d]) / h;     // in [-1/2, 1/2)

                // Window start, as a cell offset from c.
                long const L     = (u >= 0.0) ? 0 : -1;  // lower bracketing node
                long const start = L - R;
                bool const fits  = (c + start >= -gz) && (c + start + W - 1 <= n - 1 + gz);

                double A[W] = {}, A1[W] = {}, A2[W] = {};

                if (fits) {
                    double const t = u - static_cast<double>(L);   // in [0,1)
                    double B[W] = {}, B1[W] = {}, B2[W] = {};
                    // P_L on window nodes 0..Order, P_{L+1} on 1..Order+1.
                    lagrange_basis_1d(t + R,       A, A1, A2);
                    lagrange_basis_1d(t + R - 1.0, B + 1, B1 + 1, B2 + 1);

                    double const s   = t*t*t * (t * (6.0*t - 15.0) + 10.0);
                    double const s1  = 30.0 * t*t * (t - 1.0)*(t - 1.0);
                    double const s2  = 60.0 * t * (t - 1.0) * (2.0*t - 1.0);
                    for (int k = 0; k < W; ++k) {
                        double const dP  = B [k] - A [k];
                        double const dP1 = B1[k] - A1[k];
                        A2[k] = A2[k] + s * (B2[k] - A2[k]) + 2.0 * s1 * dP1 + s2 * dP;
                        A1[k] = A1[k] + s * dP1 + s1 * dP;
                        A [k] = A [k] + s * dP;
                    }
                    bias[d] = static_cast<int>(start + H);
                } else {
                    // Fallback: the single stencil centred on c, shifted
                    // inward to fit the budget, inside a window that fits too.
                    long lo = -R;
                    if (c + lo < -gz)                 lo = -gz - c;
                    if (c + lo + Order > n - 1 + gz)  lo = n - 1 + gz - Order - c;
                    long wstart = (c + lo + W - 1 <= n - 1 + gz) ? lo : lo - 1;
                    ASSERT(c + wstart >= -gz,
                        "grid_interpolator_t<lagrange_smooth," << Order << ">: "
                        "grid is too small for the stencil along axis " << d
                        << " (cell=" << c << ", n=" << n
                        << ", _valid_gz=" << gz << ").");
                    int const off = static_cast<int>(lo - wstart);   // 0 or 1
                    lagrange_basis_1d(u - static_cast<double>(lo),
                                      A + off, A1 + off, A2 + off);
                    bias[d] = static_cast<int>(wstart + H);
                }

                for (int k = 0; k < W; ++k) {
                    iw.w [k][d] = A [k];
                    iw.w1[k][d] = A1[k] / h;
                    iw.w2[k][d] = A2[k] / (h * h);
                }
            }

            this->weights[i]  = iw;
            this->stencils[i] = bias;
        }

        deep_copy_vec_to_const_view(this->intersected_cells, icells);
        deep_copy_vec_to_const_2D_view(this->interp_stencils, this->stencils);
        deep_copy_vec_to_const_view(this->interp_weights, this->weights);
    }

private:
    /// Order-`Order` Lagrange basis on the nodes 0..Order, at position `s` in
    /// node units: value, d/ds and d2/ds2 into w[0..Order]. Product form, so
    /// it stays accurate at and between the nodes alike.
    static void lagrange_basis_1d(double s, double* w, double* w1, double* w2) {
        for (int a = 0; a <= Order; ++a) {
            double denom = 1.0, v = 1.0, d1 = 0.0, d2 = 0.0;
            for (int j = 0; j <= Order; ++j) {
                if (j == a) continue;
                denom *= static_cast<double>(a - j);
                v     *= (s - j);
            }
            for (int k = 0; k <= Order; ++k) {
                if (k == a) continue;
                double p1 = 1.0;
                for (int j = 0; j <= Order; ++j)
                    if (j != a && j != k) p1 *= (s - j);
                d1 += p1;
                for (int m = 0; m <= Order; ++m) {
                    if (m == a || m == k) continue;
                    double p2 = 1.0;
                    for (int j = 0; j <= Order; ++j)
                        if (j != a && j != k && j != m) p2 *= (s - j);
                    d2 += p2;
                }
            }
            w [a] = v  / denom;
            w1[a] = d1 / denom;
            w2[a] = d2 / denom;
        }
    }
};

//=========================================================================
// Hermite specialization (currently cubic only, Degree == 3).
//
// Tensor-product cubic Hermite over the cell formed by the two cell-centred
// knots that bracket the query point along each axis. At each of the 8
// corner knots we need
//
//   { f, fx, fy, fz, fxy, fxz, fyz, fxyz }
//
// (8 values per knot, so 64 doubles per query per variable). These knot
// derivatives are NOT input data: they are computed in-kernel by central
// FD on a 4-wide stencil along each axis (the 2 corner knots ± 1-cell halo
// for the FD). The data API is therefore identical to Lagrange order-3.
//
// Stencil width along each axis is 4. The Hermite cell sits between the
// two innermost stencil knots (relative indices 1 and 2 along each axis).
//
// "Half" flag per axis: the Hermite cell hosting the query depends on
// whether the query lies in the left half (h=0) or right half (h=1) of
// its containing grid cell:
//
//     stencil_index_along_axis(p) = ijk + p - 2 + h    (p in {0,1,2,3})
//
//   - h = 0:  Hermite cell = [center(ijk-1), center(ijk)]
//   - h = 1:  Hermite cell = [center(ijk),   center(ijk+1)]
//
// `bias` shifts the whole stencil by ±1 cell when the unshifted stencil
// would run outside the valid ghost-zone budget [ngz-_valid_gz,
// nx+ngz+_valid_gz-1]. Same idea as Lagrange.
//
// The host side is simpler than Lagrange: no barycentric weights to
// precompute. We only store, per query: the cell descriptor, the half
// flags, the bias, the normalised query coordinates u in [0,1]^3, and dx.
//=========================================================================

namespace detail {

/**
 * @brief 1D cubic Hermite basis on [0,1].
 *
 *   psi_0(s) = 2 s^3 - 3 s^2 + 1     value at s=0,  zero at s=1
 *   psi_1(s) = -2 s^3 + 3 s^2        zero at s=0,   value at s=1
 *   phi_0(s) = s^3 - 2 s^2 + s       deriv (in s) at s=0
 *   phi_1(s) = s^3 - s^2             deriv (in s) at s=1
 *
 * The polynomial in normalized coord s reproduces
 *   p(0)=fa, p'(0)=dx*fa', p(1)=fb, p'(1)=dx*fb'
 * so that derivatives input to the basis are knot-physical-x derivatives
 * scaled by dx. We absorb dx scalings into the knot data tuple below.
 *
 * Returned arrays are indexed by the corner index (0=left, 1=right):
 *   psi[a]      : value-of-basis-a at s
 *   phi[a]      : deriv-of-basis-a (in s) at s, divided by dx -- i.e.
 *                 the basis paired with knot data already multiplied by dx.
 *                 We keep the raw phi here and apply dx scaling when
 *                 we form the knot data tuple, see below.
 *   dpsi_ds[a]  : d/ds of psi_a at s
 *   dphi_ds[a]  : d/ds of phi_a at s
 */
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE
void cubic_hermite_basis_1d(
    double s,
    double psi[2], double phi[2],
    double dpsi_ds[2], double dphi_ds[2]
) {
    double s2 = s * s;
    double s3 = s2 * s;
    psi[0]     =  2.0*s3 - 3.0*s2 + 1.0;
    psi[1]     = -2.0*s3 + 3.0*s2;
    phi[0]     =  s3 - 2.0*s2 + s;
    phi[1]     =  s3 - s2;
    dpsi_ds[0] =  6.0*s2 - 6.0*s;
    dpsi_ds[1] = -6.0*s2 + 6.0*s;
    dphi_ds[0] =  3.0*s2 - 4.0*s + 1.0;
    dphi_ds[1] =  3.0*s2 - 2.0*s;
}

}  // namespace detail

template <int Degree>
struct grid_interpolator_t<poly_kind::hermite, Degree> {

    static_assert(Degree == 3,
                  "grid_interpolator_t<poly_kind::hermite,...> currently "
                  "supports only Degree==3 (cubic). Quintic is a future "
                  "extension; the data API would still take raw f.");

    static constexpr poly_kind kind          = poly_kind::hermite;
    static constexpr int       polynomial_degree = Degree;
    static constexpr int       n_knots_per_axis  = 2;        // cubic
    // 4-wide stencil per axis: 2 Hermite-cell knots + 1-cell FD halo each side.
    static constexpr int       stencil_width = n_knots_per_axis + 2;

    /// Per-query host descriptor.
    struct query_state_t {
        // Cell and stencil-bias bookkeeping (same idea as Lagrange).
        std::array<int,3> bias;
        // Half flags: which half of the containing cell holds the query
        // along each axis (0 = left half, 1 = right half).
        std::array<int,3> half;
        // Normalised query coord within the Hermite cell, in [0,1]^3.
        std::array<double,3> u;
        // Per-axis PHYSICAL cell width (not the logical 1/nx). Differs
        // per axis on brick connectivities with non-cubic tree extents.
        std::array<double,3> dx;
    };

    grid_interpolator_t(int valid_gz)
        : _valid_gz(valid_gz)
    {}

    void compute_weights(
        std::vector<point_host_t> const& points,
        std::vector<size_t> const& ipoints,
        std::vector<intersected_cell_descriptor_t> const& icells
    ) {
        DECLARE_GRID_EXTENTS;
        auto& coord_system = grace::coordinate_system::get();

        npoints = ipoints.size();
        states.resize(npoints);

        for (int i = 0; i < npoints; ++i) {
            auto pidx = ipoints[i];
            auto const& point_coords = points[pidx].second;
            auto const ijkq = icells[i];

            // Per-axis PHYSICAL cell width. coord_system.get_spacing returns
            // the LOGICAL spacing (1/nx within a tree's [0,1] frame); on
            // brick connectivities with non-cubic domains the physical dx
            // is dx_logical * tree_extent_d. Lagrange's barycentric weights
            // are dx-scale invariant (the factor cancels in the
            // normalisation), but Hermite uses dx directly in s_local and
            // the gradient transform, so we must use the PHYSICAL dx here.
            double const dx_logical = coord_system.get_spacing(ijkq.q);
            int64_t const itree     = grace::amr::get_quadrant_owner(ijkq.q);
            auto    const tree_ext  = grace::amr::get_tree_spacing(itree);
            std::array<double,3> dx_phys{{
                dx_logical * tree_ext[0],
                dx_logical * tree_ext[1],
                dx_logical * tree_ext[2]
            }};

            // Cell-centre physical coords for cell ijkq.
            std::array<size_t,3> ijk{{ijkq.i, ijkq.j, ijkq.k}};
            auto cell_centre = coord_system.get_physical_coordinates(
                ijk, ijkq.q, {0.5,0.5,0.5}, false
            );

            query_state_t qs;
            qs.dx[0] = dx_phys[0];
            qs.dx[1] = dx_phys[1];
            qs.dx[2] = dx_phys[2];

            // For each axis pick the half (which neighbouring cell-centre
            // pair would bracket the query in the unbiased stencil).
            // s_local in [-0.5, 0.5] is the query offset from the cell
            // centre, in units of (per-axis) physical dx.
            std::array<double,3> s_local_arr;
            for (int idir = 0; idir < 3; ++idir) {
                double const s_local = (point_coords[idir] - cell_centre[idir])
                                       / dx_phys[idir];
                s_local_arr[idir] = s_local;
                qs.half[idir] = (s_local >= 0.0) ? 1 : 0;
            }

            // Bias: keep the 4-wide stencil within the valid ghost-zone
            // budget. Per-axis global stencil index for p in {0,1,2,3} is
            //
            //     ic = ngz + cell_d + (p - 2 + half_d) + bias_d
            //
            // Valid-ghost constraint  ic in [ngz-_valid_gz, nx+ngz+_valid_gz-1]
            // gives, after rearrangement,
            //
            //     bias_d in [b_min, b_max]
            //     b_min  = 2 - half_d - cell_d - _valid_gz
            //     b_max  = nx + _valid_gz - 2 - cell_d - half_d
            //
            // Pick the smallest |bias| in that range. NB: when bias != 0
            // the Hermite cell (between stencil indices p=1 and p=2)
            // shifts away from the cell-pair that originally bracketed
            // the query; the per-query u below is corrected for this
            // shift and falls outside [0,1] -- the kernel evaluates the
            // tensor-product cubic at that extrapolated coordinate.
            // Polynomial-exactness for inputs of per-axis-degree <= 2 is
            // preserved because central FD is exact for quadratics and
            // the resulting cubic Hermite IS the input polynomial
            // identically; for higher-degree inputs the bias path adds
            // an extrapolation error on top of the usual FD error.
            std::array<long,3> nxyz{{
                static_cast<long>(nx),
                static_cast<long>(ny),
                static_cast<long>(nz)
            }};
            for (int idir = 0; idir < 3; ++idir) {
                long const cell_l = static_cast<long>(ijk[idir]);
                long const half_l = static_cast<long>(qs.half[idir]);
                long const b_min = 2L - half_l - cell_l - static_cast<long>(_valid_gz);
                long const b_max = nxyz[idir] + static_cast<long>(_valid_gz)
                                   - 2L - cell_l - half_l;
                ASSERT(b_min <= b_max,
                    "grid_interpolator_t<hermite,3>: grid is too small for the "
                    "4-wide stencil along axis " << idir
                    << " (cell=" << cell_l << ", nx=" << nxyz[idir]
                    << ", _valid_gz=" << _valid_gz
                    << ", b_min=" << b_min << ", b_max=" << b_max << ").");
                long b = 0;
                if (b_min > 0)      b = b_min;
                else if (b_max < 0) b = b_max;
                qs.bias[idir] = static_cast<int>(b);
            }

            // Bias-aware u: the Hermite cell's left endpoint sits at the
            // cell-centre at (cell.i + half + bias - 1), so the query in
            // normalized cell-local coords is
            //
            //     u = (qx - (cx + (half + bias - 1) * dx)) / dx
            //       = s_local + 1 - half - bias
            //
            // which reduces to the unbiased formulas (s_local for half=1,
            // s_local + 1 for half=0) when bias=0 and otherwise lies in
            // [-1.5, +1.5] (i.e. extrapolation up to one cell to either
            // side of the chosen Hermite cell).
            for (int idir = 0; idir < 3; ++idir) {
                qs.u[idir] = s_local_arr[idir] + 1.0
                             - static_cast<double>(qs.half[idir])
                             - static_cast<double>(qs.bias[idir]);
            }

            states[i] = qs;
        }

        deep_copy_vec_to_const_view(intersected_cells, icells);
        deep_copy_vec_to_const_view(query_states, states);
    }

    /// Value-only interpolation. Falls through to evaluate_with_grad and
    /// drops the gradient -- the gradient is essentially free given the
    /// knot derivatives we already FD'd.
    void interpolate(
        grace::var_array_t data,
        std::vector<int> const& var_idx_h,
        Kokkos::View<double**, grace::default_space>& out
    ) const
    {
        Kokkos::View<double***, grace::default_space> dummy_grad("hermite_grad_dummy", 0,0,0);
        interpolate_with_grad(data, var_idx_h, out, dummy_grad, /*want_grad=*/false);
    }

    /**
     * @brief Interpolate values and Cartesian gradients at the query points.
     *
     * @param data      The (i,j,k,ivar,q) variable array.
     * @param var_idx_h Indices of the variables to interpolate.
     * @param out       Output values, shape (npoints, nvars).
     * @param out_grad  Output gradients, shape (npoints, nvars, 3) with last
     *                  index (0,1,2) -> (d/dx, d/dy, d/dz). Only filled when
     *                  want_grad == true.
     */
    void interpolate_with_grad(
        grace::var_array_t data,
        std::vector<int> const& var_idx_h,
        Kokkos::View<double**,  grace::default_space>& out,
        Kokkos::View<double***, grace::default_space>& out_grad,
        bool want_grad = true
    ) const
    {
        DECLARE_GRID_EXTENTS;
        using namespace grace;
        using namespace Kokkos;

        auto nvars = var_idx_h.size();

        readonly_view_t<int> var_idx;
        deep_copy_vec_to_const_view(var_idx, var_idx_h);

        Kokkos::realloc(out, npoints, nvars);
        if (want_grad) {
            Kokkos::realloc(out_grad, npoints, nvars, 3);
        }

        auto icells = intersected_cells;
        auto qs_d   = query_states;
        bool const grad_flag = want_grad;

        MDRangePolicy<Rank<2>> policy({0,0}, {npoints, static_cast<long>(nvars)});
        parallel_for(
            GRACE_EXECUTION_TAG("IO", "interp_hermite_to_sphere"),
            policy,
            KOKKOS_LAMBDA (int const& ip, int const& iv) {
                auto const& cell = icells(ip);
                auto const& qs   = qs_d(ip);
                auto q_id        = cell.q;
                auto u_view      = subview(data, ALL(), ALL(), ALL(), var_idx(iv), q_id);

                // Load the 4x4x4 stencil of f values into a local buffer.
                // Index mapping along axis d for stencil index p in {0,1,2,3}:
                //     ic_d(p) = ngz + cell.[ijk]_d + (p - 2 + qs.half[d] + qs.bias[d])
                int const off_x = static_cast<int>(ngz) + static_cast<int>(cell.i)
                                   - 2 + qs.half[0] + qs.bias[0];
                int const off_y = static_cast<int>(ngz) + static_cast<int>(cell.j)
                                   - 2 + qs.half[1] + qs.bias[1];
                int const off_z = static_cast<int>(ngz) + static_cast<int>(cell.k)
                                   - 2 + qs.half[2] + qs.bias[2];

                double F[4][4][4];
                for (int kp = 0; kp < 4; ++kp)
                for (int jp = 0; jp < 4; ++jp)
                for (int ip_ = 0; ip_ < 4; ++ip_) {
                    F[ip_][jp][kp] = u_view(off_x + ip_, off_y + jp, off_z + kp);
                }

                // Build the 8 corner knot tuples by central FD on F.
                // Corner (a,b,c) in {0,1}^3 maps to stencil index (1+a, 1+b, 1+c).
                //
                // Knot data, with axis dx already absorbed (so the entries
                // are derivatives in normalized cell coord s_d = (x-x_a)/dx):
                //     K[a][b][c][o]
                //   o = 0          : f
                //   o = 1 (bit 0=x): dx * fx
                //   o = 2 (bit 1=y): dx * fy
                //   o = 3          : dx^2 * fxy
                //   o = 4 (bit 2=z): dx * fz
                //   o = 5          : dx^2 * fxz
                //   o = 6          : dx^2 * fyz
                //   o = 7          : dx^3 * fxyz
                //
                // Central-FD formulae (knot at stencil index (P,Q,R)):
                //   fx   = (F[P+1] - F[P-1]) / (2 dx)
                //   fxy  = (F[P+1,Q+1] - F[P-1,Q+1] - F[P+1,Q-1] + F[P-1,Q-1]) / (4 dx dy)
                //   fxyz = sum_corners +/- F / (8 dx dy dz)
                // Multiplying by the appropriate dx-power gives the
                // s-derivative entries directly:
                //   K[1] = dx * fx     = (F[P+1] - F[P-1]) / 2
                //   K[3] = dx^2 * fxy  = (F[++] - F[-+] - F[+-] + F[--]) / 4
                //   K[7] = dx^3 *fxyz  = sum / 8
                // i.e. the dx factors cancel.
                double K[2][2][2][8];
                for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                for (int c = 0; c < 2; ++c) {
                    int const P = 1 + a;
                    int const Q = 1 + b;
                    int const R = 1 + c;

                    K[a][b][c][0] = F[P  ][Q  ][R  ];
                    K[a][b][c][1] = 0.5  * (F[P+1][Q  ][R  ] - F[P-1][Q  ][R  ]);
                    K[a][b][c][2] = 0.5  * (F[P  ][Q+1][R  ] - F[P  ][Q-1][R  ]);
                    K[a][b][c][4] = 0.5  * (F[P  ][Q  ][R+1] - F[P  ][Q  ][R-1]);
                    K[a][b][c][3] = 0.25 * (
                          F[P+1][Q+1][R  ] - F[P-1][Q+1][R  ]
                        - F[P+1][Q-1][R  ] + F[P-1][Q-1][R  ]);
                    K[a][b][c][5] = 0.25 * (
                          F[P+1][Q  ][R+1] - F[P-1][Q  ][R+1]
                        - F[P+1][Q  ][R-1] + F[P-1][Q  ][R-1]);
                    K[a][b][c][6] = 0.25 * (
                          F[P  ][Q+1][R+1] - F[P  ][Q-1][R+1]
                        - F[P  ][Q+1][R-1] + F[P  ][Q-1][R-1]);
                    K[a][b][c][7] = 0.125 * (
                          F[P+1][Q+1][R+1] - F[P-1][Q+1][R+1]
                        - F[P+1][Q-1][R+1] + F[P-1][Q-1][R+1]
                        - F[P+1][Q+1][R-1] + F[P-1][Q+1][R-1]
                        + F[P+1][Q-1][R-1] - F[P-1][Q-1][R-1]);
                }

                // 1D cubic Hermite basis evaluated at the query coords.
                double psi_x[2], phi_x[2], dpsi_x[2], dphi_x[2];
                double psi_y[2], phi_y[2], dpsi_y[2], dphi_y[2];
                double psi_z[2], phi_z[2], dpsi_z[2], dphi_z[2];
                detail::cubic_hermite_basis_1d(qs.u[0], psi_x, phi_x, dpsi_x, dphi_x);
                detail::cubic_hermite_basis_1d(qs.u[1], psi_y, phi_y, dpsi_y, dphi_y);
                detail::cubic_hermite_basis_1d(qs.u[2], psi_z, phi_z, dpsi_z, dphi_z);

                // Tensor-product evaluation. For each corner (a,b,c) and
                // each derivative-order tuple (o_x,o_y,o_z), the basis is a
                // product of one of {psi_a, phi_a} per axis. The bit
                // encoding is: o & 1 -> x deriv, (o>>1) & 1 -> y deriv,
                // (o>>2) & 1 -> z deriv.  Loop is 8*8 = 64 iterations,
                // fully unrollable.
                double f_eval = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                for (int c = 0; c < 2; ++c) {
                    for (int o = 0; o < 8; ++o) {
                        int const bit_x = (o     ) & 1;
                        int const bit_y = (o >> 1) & 1;
                        int const bit_z = (o >> 2) & 1;
                        double const Bx_val =  bit_x ? phi_x[a] : psi_x[a];
                        double const By_val =  bit_y ? phi_y[b] : psi_y[b];
                        double const Bz_val =  bit_z ? phi_z[c] : psi_z[c];
                        double const Bx_dgs =  bit_x ? dphi_x[a] : dpsi_x[a];
                        double const By_dgs =  bit_y ? dphi_y[b] : dpsi_y[b];
                        double const Bz_dgs =  bit_z ? dphi_z[c] : dpsi_z[c];

                        double const k = K[a][b][c][o];
                        f_eval += k * (Bx_val * By_val * Bz_val);
                        if (grad_flag) {
                            gx += k * (Bx_dgs * By_val * Bz_val);
                            gy += k * (Bx_val * By_dgs * Bz_val);
                            gz += k * (Bx_val * By_val * Bz_dgs);
                        }
                    }
                }

                out(ip, iv) = f_eval;
                if (grad_flag) {
                    // d/dx_d = (1/dx_d) d/ds_d for each axis (per-axis dx).
                    out_grad(ip, iv, 0) = gx / qs.dx[0];
                    out_grad(ip, iv, 1) = gy / qs.dx[1];
                    out_grad(ip, iv, 2) = gz / qs.dx[2];
                }
            }
        );
    }

    int _valid_gz;

    // host storage
    std::vector<query_state_t> states;

    // device storage
    int npoints;
    readonly_view_t<intersected_cell_descriptor_t> intersected_cells;
    readonly_view_t<query_state_t>                 query_states;
};

}  // namespace grace

#endif  // GRACE_UTILS_GRID_INTERPOLATOR_HH
