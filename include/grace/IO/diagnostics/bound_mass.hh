/**
 * @file bound_mass.hh
 * @brief Volume integrals of the matter: its rest mass, its linear and its
 *        angular momentum, in total, above a density threshold, and split
 *        into bound and unbound.
 *
 * After a neutron star has been disrupted by a black hole, or two neutron
 * stars have merged, the matter left outside the hole is of two kinds: what
 * stays bound -- the disk and the fallback tail -- and what escapes, the
 * ejecta. This integrates the conserved rest-mass density `D = sqrt(gamma) W
 * rho` over each, with the classification of matter_binding.hh:
 *
 *     geodesic    unbound if  u_t   < -1
 *     Bernoulli   unbound if  h u_t < -h_inf(Y_e)
 *
 * Three things are left out of both:
 *
 *  - matter inside an apparent horizon that is currently found. It has been
 *    accreted, and `u_t` says nothing about it. It is reported separately;
 *  - matter at or below the density threshold, which is how the atmosphere is
 *    kept out. An atmosphere at rest counts as bound, and over a large grid it
 *    would otherwise add up to a mass that is not there;
 *  - nothing else: bound + unbound + inside a horizon is the mass above the
 *    threshold, which is what grmhd_diagnostics reports as `disk_mass`.
 *
 * The mass above the threshold and the total come out of the same sweep over
 * the grid, so grmhd_diagnostics gets all of its mass integrals from here.
 *
 * The momentum of each of those classes of matter comes out of it too:
 *
 *     P_i = integral  S_i  d^3x ,
 *     J_i = integral  eps_ijk x^j S_k  d^3x ,
 *
 * with `S_k = sqrt(gamma) alpha T^t_k` the conserved momentum density the code
 * evolves -- the magnetic field's share included -- and `x^j` the position
 * relative to the coordinate origin. `J_z` is the integral of `S_phi`. It is
 * the angular momentum about the origin, so for a star in orbit it is the
 * star's orbital angular momentum, not its spin.
 *
 * A disk orbits its black hole, not the origin, and the hole of a binary is
 * not at the origin and does not stay where it is. The angular momentum of
 * the disk is the one about the hole,
 *
 *     J_i(c) = integral  eps_ijk (x - c)^j S_k  d^3x  =  J_i - eps_ijk c^j P_k ,
 *
 * which angular_momentum_about() gives for any centre `c` from the two
 * integrals above.
 *
 * Without the horizon finder nothing is known to be inside a hole and nothing
 * is left out on that account.
 *
 * All of it can also be integrated inside a sphere about the coordinate
 * origin only, which tells the disk around a remnant from the matter that is
 * already far out.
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

#ifndef GRACE_IO_BOUND_MASS_HH
#define GRACE_IO_BOUND_MASS_HH

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/utils/inline.h>

#include <grace/data_structures/variables.hh>
#include <grace/data_structures/variable_indices.hh>
#include <grace/utils/metric_utils.hh>
#include <grace/utils/reductions.hh>
#include <grace/coordinates/coordinate_systems.hh>
#include <grace/config/config_parser.hh>
#include <grace/parallel/mpi_wrappers.hh>

#include <grace/physics/grmhd_helpers.hh>
#include <grace/physics/matter_binding.hh>
#include <grace/physics/eos/enthalpy_at_infinity.hh>
#include <grace/geometry/horizon_interior.hh>
#include <grace/geometry/horizon_manager.hh>

#include <Kokkos_Core.hpp>

#include <array>
#include <limits>
#include <vector>

namespace grace {

/// The rest-mass integrals. The first five split the mass above the density
/// threshold by where it is and whether it is bound; `bound_* + unbound_*` is
/// the same for both criteria.
struct rest_mass_t {
    double bound_geo       = 0.0;   ///< outside the horizons, u_t >= -1
    double unbound_geo     = 0.0;   ///< outside the horizons, u_t <  -1
    double bound_bern      = 0.0;   ///< outside the horizons, h u_t >= -h_inf
    double unbound_bern    = 0.0;   ///< outside the horizons, h u_t <  -h_inf
    double in_horizon      = 0.0;   ///< inside a horizon that is currently found
    double above_threshold = 0.0;   ///< everything with rho > threshold
    double total           = 0.0;   ///< everything
};

/// A vector for each of the classes of matter of rest_mass_t: its linear or
/// its angular momentum.
struct matter_vector_t {
    std::array<double,3> bound_geo{}, unbound_geo{}, bound_bern{}, unbound_bern{},
                         in_horizon{}, above_threshold{}, total{};
};

/// Everything integrate_matter() returns.
struct matter_integrals_t {
    rest_mass_t     mass;
    matter_vector_t P;   ///< linear momentum
    matter_vector_t J;   ///< angular momentum about the coordinate origin
};

/**
 * @brief The angular momentum about `centre` of every class of matter, from
 *        its angular momentum about the origin and its linear momentum:
 *        `J - centre x P`.
 */
inline matter_vector_t angular_momentum_about(std::array<double,3> const& centre,
                                              matter_vector_t const& J,
                                              matter_vector_t const& P)
{
    auto const& c = centre;
    matter_vector_t out;
    for (auto cls : { &matter_vector_t::bound_geo,  &matter_vector_t::unbound_geo,
                      &matter_vector_t::bound_bern, &matter_vector_t::unbound_bern,
                      &matter_vector_t::in_horizon, &matter_vector_t::above_threshold,
                      &matter_vector_t::total }) {
        auto const& j = J.*cls;
        auto const& p = P.*cls;
        out.*cls = { j[0] - (c[1] * p[2] - c[2] * p[1]),
                     j[1] - (c[2] * p[0] - c[0] * p[2]),
                     j[2] - (c[0] * p[1] - c[1] * p[0]) };
    }
    return out;
}

/**
 * @brief Factor that takes component `a` of an angular momentum, integrated
 *        over the active part of a reflection-symmetric grid, to the whole
 *        domain.
 *
 * Angular momentum is a pseudovector: a component survives a mirror plane
 * normal to its own axis, where the two halves contribute equally, and
 * vanishes by symmetry with a mirror plane normal to either of the other two.
 * So with the usual equatorial symmetry J_z doubles and J_x, J_y are zero.
 */
inline double angular_momentum_symmetry_multiplier(int a, bool const mirror[3])
{
    if (mirror[(a + 1) % 3] || mirror[(a + 2) % 3]) return 0.0;
    return mirror[a] ? 2.0 : 1.0;
}

/**
 * @brief The same for component `a` of a linear momentum, which is a vector:
 *        it vanishes with a mirror plane normal to its own axis, and every
 *        mirror plane otherwise doubles it. `n_copies` is the number of copies
 *        of the active part that make up the domain,
 *        scalar_symmetry_multiplier().
 */
inline double linear_momentum_symmetry_multiplier(int a, bool const mirror[3], int n_copies)
{
    return mirror[a] ? 0.0 : static_cast<double>(n_copies);
}

/// The apparent horizons that are found right now. Empty when the horizon
/// finder is off.
inline std::vector<horizon_entry_t const*> found_horizons()
{
    std::vector<horizon_entry_t const*> found;
    auto& mgr = grace::horizon_manager::get();
    if (mgr.is_active()) {
        for (int i = 0; i < mgr.n_horizons(); ++i) {
            auto const& e = mgr.get(i);
            if (e.enabled && e.last.found) found.push_back(&e);
        }
    }
    return found;
}

/// The interiors of the apparent horizons that are found right now.
inline horizon_interiors_t interiors_of_found_horizons()
{
    std::vector<star_surface_t> surfaces;
    for (auto const* e : found_horizons()) {
        auto const* surface = &e->surface;
        surfaces.push_back({ surface->centre(),
                             [surface](double theta, double phi) {
                                 return surface->radius_at(theta, phi);
                             } });
    }
    return make_horizon_interiors(surfaces);
}

/**
 * @brief Integrate the rest mass, the linear and the angular momentum of the
 *        matter over the grid: total, above the threshold, and the bound and
 *        unbound parts of the latter.
 *
 * Collective: every rank must call it, and every rank gets the totals.
 *
 * @param rho_threshold only matter with `rho > rho_threshold` is counted,
 *                      except in `total`.
 * @param h_inf         specific enthalpy of cold, dilute matter as a function
 *                      of its electron fraction, for the Bernoulli criterion:
 *                      `on_device(grace::eos::get().enthalpy_at_infinity())`.
 * @param holes         regions to leave out as accreted.
 * @param radius        only cells whose centre is within this distance of the
 *                      coordinate origin are counted, in every sum, `total`
 *                      included. Infinite, the default, for the whole grid.
 *                      The sphere is its own mirror image, so the factors for
 *                      the reflection symmetries are the same.
 */
inline matter_integrals_t integrate_matter(double rho_threshold,
                                            enthalpy_at_infinity_device_t const& h_inf,
                                            horizon_interiors_t const& holes,
                                            double radius = std::numeric_limits<double>::infinity())
{
    DECLARE_GRID_EXTENTS ;

    using namespace grace ;
    using namespace Kokkos ;

    auto& state = grace::variable_list::get().getstate() ;
    auto& aux   = grace::variable_list::get().getaux() ;
    auto& dx    = grace::variable_list::get().getspacings() ;
    auto dc     = coordinate_system::get().get_device_coord_system() ;

    enum : int { BOUND_GEO = 0, UNBOUND_GEO, BOUND_BERN, UNBOUND_BERN, IN_HORIZON,
                 ABOVE_THRESHOLD, TOTAL, N_SUMS } ;
    // The reducible array comes in fixed sizes (reductions.hh); eight is the
    // smallest that holds the seven classes.
    static constexpr int N_REDUCED = 8 ;
    static_assert(N_SUMS <= N_REDUCED, "the reduction array is too small") ;
    using sums_t = array_sum_t<double,N_REDUCED> ;
    // One array per quantity, indexed by the class of matter.
    static constexpr int N_QUANTITIES = 7 ;
    sums_t mass, px, py, pz, jx, jy, jz ;
    // Infinite for the whole grid: no cell is then further out than this.
    double const radius2 = radius * radius ;

    // The tile is set by hand because of the size of what is reduced. On a GPU
    // the reduction runs in blocks of one tile and keeps one copy of the
    // reduced value per thread of the block, plus two, in the block's shared
    // memory, which is 64 kB on AMD and 48 kB on NVIDIA devices. The seven
    // arrays are 448 bytes together. Kokkos' default tile for a rank-4 range
    // on HIP is 16x4x4x1 = 256 cells, which asks for 116 kB and aborts the run
    // with "HIPParallelLaunch FAILED: shared memory request is too large".
    // 64 cells ask for 30 kB.
    static constexpr int TILE[4] = {4, 4, 4, 1} ;
    static_assert( (TILE[0]*TILE[1]*TILE[2]*TILE[3] + 2) * N_QUANTITIES * sizeof(sums_t) <= 48 * 1024,
                   "the reduced value does not fit a GPU block's shared memory "
                   "with this tile; make the tile smaller" ) ;
    MDRangePolicy<Rank<4>> policy(
        {ngz,ngz,ngz,0},
        {nx+ngz,ny+ngz,nz+ngz,nq},
        {TILE[0],TILE[1],TILE[2],TILE[3]}
    ) ;
    parallel_reduce(
        GRACE_EXECUTION_TAG("DIAG", "compute_matter_integrals"),
        policy,
        KOKKOS_LAMBDA(int const i, int const j, int const k, int q,
                      sums_t& m_loc,
                      sums_t& px_loc, sums_t& py_loc, sums_t& pz_loc,
                      sums_t& jx_loc, sums_t& jy_loc, sums_t& jz_loc) {
            double xyz[3] ;
            dc.get_physical_coordinates(i,j,k,q,xyz) ;
            if ( xyz[0]*xyz[0] + xyz[1]*xyz[1] + xyz[2]*xyz[2] > radius2 ) return ;

            double const dV = dx(0,q) * dx(1,q) * dx(2,q) ;
            // DENS and S_i are densitised: sqrt(gamma) W rho, sqrt(gamma) alpha T^t_i.
            double const dm = state(i,j,k,DENS_,q) * dV ;
            double const sx = state(i,j,k,SX_,q) * dV ;
            double const sy = state(i,j,k,SY_,q) * dV ;
            double const sz = state(i,j,k,SZ_,q) * dV ;

            double const dj[3] = { xyz[1] * sz - xyz[2] * sy,
                                   xyz[2] * sx - xyz[0] * sz,
                                   xyz[0] * sy - xyz[1] * sx } ;
            auto add = [&] (int c) {
                m_loc.data[c]  += dm ;
                px_loc.data[c] += sx ;
                py_loc.data[c] += sy ;
                pz_loc.data[c] += sz ;
                jx_loc.data[c] += dj[0] ;
                jy_loc.data[c] += dj[1] ;
                jz_loc.data[c] += dj[2] ;
            } ;

            add(TOTAL) ;

            grmhd_prims_array_t prims ;
            FILL_PRIMS_ARRAY_ZVEC(prims, aux, q, i, j, k) ;
            if ( !(prims[RHOL] > rho_threshold) ) return ;
            add(ABOVE_THRESHOLD) ;

            if ( holes.contains(xyz) ) {
                add(IN_HORIZON) ;
                return ;
            }

            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric,state,q,VEC(i,j,k)) ;
            auto const b = matter_binding(
                metric, prims[RHOL], prims[EPSL], prims[PRESSL],
                {prims[ZXL], prims[ZYL], prims[ZZL]}, h_inf(prims[YEL]) ) ;

            add(b.unbound_geo  ? UNBOUND_GEO  : BOUND_GEO ) ;
            add(b.unbound_bern ? UNBOUND_BERN : BOUND_BERN) ;
        }, Kokkos::Sum<sums_t>(mass),
           Kokkos::Sum<sums_t>(px), Kokkos::Sum<sums_t>(py), Kokkos::Sum<sums_t>(pz),
           Kokkos::Sum<sums_t>(jx), Kokkos::Sum<sums_t>(jy), Kokkos::Sum<sums_t>(jz)
    ) ;

    // mass, P_x, P_y, P_z, J_x, J_y, J_z of every class, summed over the ranks.
    sums_t const* const quantity[N_QUANTITIES] = { &mass, &px, &py, &pz, &jx, &jy, &jz } ;
    double local[N_QUANTITIES][N_SUMS], summed[N_QUANTITIES][N_SUMS] ;
    for (int n = 0; n < N_QUANTITIES; ++n)
        for (int c = 0; c < N_SUMS; ++c) local[n][c] = quantity[n]->data[c] ;
    parallel::mpi_allreduce(&local[0][0], &summed[0][0], N_QUANTITIES * N_SUMS, sc_MPI_SUM) ;

    // The grid only covers the active part of the domain when reflection
    // symmetries are on; report the whole of it. The mass doubles with every
    // mirror plane; the momentum is a vector and the angular momentum a
    // pseudovector, and their components double or vanish.
    bool const mirror[3] = { get_param<bool>("amr","reflection_symmetries","x"),
                             get_param<bool>("amr","reflection_symmetries","y"),
                             get_param<bool>("amr","reflection_symmetries","z") } ;
    int const sym_mult = scalar_symmetry_multiplier() ;
    double p_mult[3], j_mult[3] ;
    for (int a = 0; a < 3; ++a) {
        p_mult[a] = linear_momentum_symmetry_multiplier(a, mirror, sym_mult) ;
        j_mult[a] = angular_momentum_symmetry_multiplier(a, mirror) ;
    }

    matter_integrals_t out ;
    auto fill = [&] (int c, double rest_mass_t::* m, std::array<double,3> matter_vector_t::* v) {
        out.mass.*m = sym_mult * summed[0][c] ;
        for (int a = 0; a < 3; ++a) {
            (out.P.*v)[a] = p_mult[a] * summed[1+a][c] ;
            (out.J.*v)[a] = j_mult[a] * summed[4+a][c] ;
        }
    } ;
    fill(BOUND_GEO,       &rest_mass_t::bound_geo,       &matter_vector_t::bound_geo) ;
    fill(UNBOUND_GEO,     &rest_mass_t::unbound_geo,     &matter_vector_t::unbound_geo) ;
    fill(BOUND_BERN,      &rest_mass_t::bound_bern,      &matter_vector_t::bound_bern) ;
    fill(UNBOUND_BERN,    &rest_mass_t::unbound_bern,    &matter_vector_t::unbound_bern) ;
    fill(IN_HORIZON,      &rest_mass_t::in_horizon,      &matter_vector_t::in_horizon) ;
    fill(ABOVE_THRESHOLD, &rest_mass_t::above_threshold, &matter_vector_t::above_threshold) ;
    fill(TOTAL,           &rest_mass_t::total,           &matter_vector_t::total) ;
    return out ;
}

}  // namespace grace

#endif  // GRACE_IO_BOUND_MASS_HH
