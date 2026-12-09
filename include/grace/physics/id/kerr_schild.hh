/**
 * @file kerr_schild.hh
 * @brief A Kerr black hole in Cartesian Kerr-Schild coordinates, with any
 *        mass, spin vector and position.
 *
 * @copyright This file is part of the General Relativistic Astrophysics
 * Code for Exascale.
 * GRACE is an evolution framework that uses Finite Volume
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
 *
 */

#ifndef GRACE_PHYSICS_ID_KERR_SCHILD_HH
#define GRACE_PHYSICS_ID_KERR_SCHILD_HH

#include <grace_config.h>

#include <Kokkos_Core.hpp>

#include "kerr_schild_subexpressions.hh"

#include <array>
#include <cmath>

namespace grace {

/**
 * @brief One Kerr black hole in Cartesian Kerr-Schild coordinates.
 *
 * The generated kernel in kerr_schild_subexpressions.hh describes a hole of
 * unit mass at the origin with its spin along +z. Everything else follows from
 * that solution by three exact operations, which is all this type holds:
 *
 *  - a translation to `centre`;
 *  - a rotation taking +z to the spin direction. `axes` holds the hole's own
 *    Cartesian axes as rows, written in grid components, so the third row is
 *    the unit spin vector and x_hole = axes . (x_grid - centre);
 *  - a rescaling of lengths by `mass`. The metric, lapse and shift are
 *    dimensionless and are evaluated at the rescaled point; K_ij carries one
 *    inverse length.
 *
 * Plain data, so that it can be captured by value in a device kernel. Build it
 * with make_kerr_schild_hole(), which keeps `axes` orthonormal.
 */
struct kerr_schild_hole_t {
    double mass = 1.0 ;                 //!< Mass M.
    double chi  = 0.0 ;                 //!< Spin magnitude a/M = |J|/M^2, in [0,1).
    double centre[3] = {0.0, 0.0, 0.0} ;
    double axes[3][3] = { {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0} } ;
    /// Floor on the Boyer-Lindquist radius, in units of M; see
    /// kerr_schild_adm().
    double radius_floor = 1e-8 ;
    /// The spin is along +z, so `axes` is the identity and the rotation is
    /// skipped. Not just an optimisation: it keeps the aligned case identical
    /// to the bare kernel to the last bit.
    bool   aligned = true ;
} ;

/**
 * @brief Build a hole from its mass, dimensionless spin vector and position.
 *
 * @param mass         Mass M.
 * @param chi          Dimensionless spin vector J / M^2; its length must be
 *                     below one.
 * @param centre       Position of the hole.
 * @param radius_floor Floor on the Boyer-Lindquist radius, in units of M.
 *
 * The Kerr solution is axisymmetric, so only the direction of the spin matters
 * and the two axes orthogonal to it may be chosen freely. They are taken from
 * the rotation about z x n that carries z onto the spin direction n, which is
 * the identity for n = z. That rotation degenerates as n approaches -z, so in
 * the lower half space it is built for the mirror direction instead and then
 * given a half turn about x, which is accurate for every n.
 */
inline kerr_schild_hole_t
make_kerr_schild_hole( double mass
                     , std::array<double,3> const& chi
                     , std::array<double,3> const& centre = {0.0, 0.0, 0.0}
                     , double radius_floor = 1e-8 )
{
    kerr_schild_hole_t bh ;
    bh.mass         = mass ;
    bh.chi          = std::sqrt(chi[0]*chi[0] + chi[1]*chi[1] + chi[2]*chi[2]) ;
    bh.radius_floor = radius_floor ;
    for( int d=0; d<3; ++d ) bh.centre[d] = centre[d] ;

    if( bh.chi == 0.0 || (chi[0] == 0.0 && chi[1] == 0.0 && chi[2] > 0.0) ) {
        return bh ;   // identity axes
    }
    bh.aligned = false ;

    // n in the upper half space, or its image under the half turn about x.
    bool   const flip = chi[2] < 0.0 ;
    double const n[3] = { chi[0]/bh.chi
                        , (flip ? -chi[1] : chi[1])/bh.chi
                        , (flip ? -chi[2] : chi[2])/bh.chi } ;
    // Rodrigues rotation Q with Q z = n, about v = z x n = (-ny, nx, 0):
    //   Q = 1 + [v]_x + [v]_x^2 / (1 + nz).
    // The hole's axes are the columns of Q, hence the rows of `axes`.
    double const f = 1.0 / (1.0 + n[2]) ;
    bh.axes[0][0] = 1.0 - f*n[0]*n[0] ; bh.axes[0][1] =     - f*n[0]*n[1] ; bh.axes[0][2] = -n[0] ;
    bh.axes[1][0] =     - f*n[0]*n[1] ; bh.axes[1][1] = 1.0 - f*n[1]*n[1] ; bh.axes[1][2] = -n[1] ;
    bh.axes[2][0] = n[0] ;              bh.axes[2][1] = n[1] ;              bh.axes[2][2] =  n[2] ;
    if( flip ) {
        for( int a=0; a<3; ++a ) { bh.axes[a][1] = -bh.axes[a][1] ; bh.axes[a][2] = -bh.axes[a][2] ; }
    }
    return bh ;
}

/**
 * @brief ADM variables of a Kerr-Schild hole at one point.
 *
 * @param bh   The hole.
 * @param xyz  Point, in grid coordinates.
 * @param g    gamma_ij, packed (xx, xy, xz, yy, yz, zz).
 * @param alp  Lapse.
 * @param beta Shift beta^i.
 * @param K    K_ij, packed like g.
 *
 * Kerr-Schild coordinates are regular on the horizon but the solution is not
 * regular inside it: the curvature diverges on the ring r = 0, theta = pi/2,
 * and the disc the ring bounds is a branch cut. `radius_floor` keeps both off
 * the grid by evaluating the solution with max(r, floor M) in place of the
 * Boyer-Lindquist radius r. Outside the spheroid r = floor M the result is the
 * exact Kerr solution. Inside it the fields are finite and smooth but no
 * longer solve the constraints, and they join the exact solution with a kink.
 * That is harmless provided the spheroid lies inside the horizon, r_+ = M +
 * sqrt(M^2 - a^2), which nothing from the inside can leave.
 */
KOKKOS_INLINE_FUNCTION void
kerr_schild_adm( kerr_schild_hole_t const& bh
               , const double xyz[3]
               , double g[6]
               , double& alp
               , double beta[3]
               , double K[6] )
{
    double const inv_m = 1.0 / bh.mass ;
    double const d[3] = { xyz[0] - bh.centre[0]
                        , xyz[1] - bh.centre[1]
                        , xyz[2] - bh.centre[2] } ;

    // Point in the hole's frame, in units of its mass.
    double xh[3] ;
    if( bh.aligned ) {
        xh[0] = d[0]*inv_m ; xh[1] = d[1]*inv_m ; xh[2] = d[2]*inv_m ;
    } else {
        for( int a=0; a<3; ++a )
            xh[a] = ( bh.axes[a][0]*d[0] + bh.axes[a][1]*d[1] + bh.axes[a][2]*d[2] ) * inv_m ;
    }

    double gh[6], Kh[6], bh_up[3], guu[6] ;
    kerr_schild_adm_metric(
        xh, bh.chi, bh.radius_floor,
        &gh[0], &gh[1], &gh[2], &gh[3], &gh[4], &gh[5],
        &guu[0], &guu[1], &guu[2], &guu[3], &guu[4], &guu[5],
        &alp, &bh_up[0], &bh_up[1], &bh_up[2],
        &Kh[0], &Kh[1], &Kh[2], &Kh[3], &Kh[4], &Kh[5]
    ) ;
    for( int c=0; c<6; ++c ) Kh[c] *= inv_m ;

    if( bh.aligned ) {
        for( int c=0; c<6; ++c ) { g[c] = gh[c] ; K[c] = Kh[c] ; }
        for( int a=0; a<3; ++a ) beta[a] = bh_up[a] ;
        return ;
    }

    // Back to grid components. With x_hole^a = A_ai x_grid^i and A orthogonal,
    //   T_ij = A_ai A_bj T'_ab   and   V^i = A_ai V'^a.
    int const sym[3][3] = { {0,1,2}, {1,3,4}, {2,4,5} } ;
    for( int i=0; i<3; ++i ) {
        beta[i] = bh.axes[0][i]*bh_up[0] + bh.axes[1][i]*bh_up[1] + bh.axes[2][i]*bh_up[2] ;
        for( int j=i; j<3; ++j ) {
            double gs = 0.0, Ks = 0.0 ;
            for( int a=0; a<3; ++a ) for( int b=0; b<3; ++b ) {
                double const w = bh.axes[a][i] * bh.axes[b][j] ;
                gs += w * gh[sym[a][b]] ;
                Ks += w * Kh[sym[a][b]] ;
            }
            g[sym[i][j]] = gs ;
            K[sym[i][j]] = Ks ;
        }
    }
}

} /* namespace grace */

#endif /* GRACE_PHYSICS_ID_KERR_SCHILD_HH */
