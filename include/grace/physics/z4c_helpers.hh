/**
 * @file z4c_helpers.hh
 * @author Carlo Musolino (carlo.musolino@aei.mpg.de)
 * @brief Inline helpers shared by the Z4c RHS kernels: finite-difference stencils, conformal-factor primitives, and tensor-trace utilities.
 * @date 2026-12-21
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

#ifndef GRACE_PHYSICS_Z4C_HELPERS_HH 
#define GRACE_PHYSICS_Z4C_HELPERS_HH

#include <grace_config.h> 

#include <grace/data_structures/variable_indices.hh>
#include <grace/system/print.hh>
#include <grace/coordinates/coordinates.hh>

#include <array>

namespace grace {

static void GRACE_HOST_DEVICE
adm_to_z4c(
    grmhd_id_t const& id, 
    grace::var_array_t state,
    VEC(int i, int j, int k), int q
)
{
    std::array<double,6> const __g {
        id.gxx,id.gxy,id.gxz,id.gyy,id.gyz,id.gzz
    } ;
    std::array<double,3> const __beta {
        id.betax,id.betay,id.betaz 
    } ; 
    double const __alp {id.alp} ; 
    metric_array_t adm_metric {
        __g,__beta,__alp
    } ; 

    std::array<double,6> const __Kij {
        id.kxx,id.kxy,id.kxz,id.kyy,id.kyz,id.kzz
    } ; 

    double const sqrtgamma = adm_metric.sqrtg(); 
    double const one_over_cbrtgamma = 1./Kokkos::cbrt(math::int_pow<2>(sqrtgamma)) ;

    double const chi  = 1./cbrt(sqrtgamma) ;

    #pragma unroll 6 
    for( int icomp=0; icomp<6; ++icomp ) {
        state(VEC(i,j,k),GTXX_+icomp,q) = SQR(chi) * __g[icomp] ; 
    }
    
    // Compute trace of extrinsic curvature 
    double const K =  adm_metric.trace_sym2tens_lower(__Kij) ;  //FIXME LINEAR GW 

    #pragma unroll 6
    for( int icomp=0; icomp<6; ++icomp ) {
        state(VEC(i,j,k),ATXX_+icomp,q) = SQR(chi) * (__Kij[icomp] - 1./3. * __g[icomp] * K) ; 
    }

    state(VEC(i,j,k),CHI_  ,q) = chi ; 
    state(VEC(i,j,k),KHAT_ ,q) = K   ; 
    state(VEC(i,j,k),ALP_  ,q) = id.alp ; 
    state(VEC(i,j,k),BETAX_,q) = id.betax ; 
    state(VEC(i,j,k),BETAY_,q) = id.betay ; 
    state(VEC(i,j,k),BETAZ_,q) = id.betaz ; 
    // Theta is initially zero 
    state(VEC(i,j,k),THETA_,q) = 0.0 ; 
    // dbeta_dt also zero 
    state(VEC(i,j,k),BDRIVERX_,q) = 0.0 ; 
    state(VEC(i,j,k),BDRIVERY_,q) = 0.0 ; 
    state(VEC(i,j,k),BDRIVERZ_,q) = 0.0 ; 
}

/**
 * @brief Weights of the first derivative at one node of a stencil.
 *
 * The stencil is the N+1 equally spaced nodes 0..N at unit spacing, and the
 * derivative is that of the polynomial through them, evaluated at node `at`.
 * With `at` in the middle these are the usual centred weights; anywhere else
 * they are the one-sided stencil of the same order.
 */
template< int N >
GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE void
fd_first_derivative_weights(int at, double w[N+1])
{
    for( int m=0; m<=N; ++m ) {
        if( m == at ) {
            double acc = 0.0 ;
            for( int l=0; l<=N; ++l ) if( l != at ) acc += 1.0 / double(at - l) ;
            w[m] = acc ;
        } else {
            double num = 1.0, den = 1.0 ;
            for( int l=0; l<=N; ++l ) {
                if( l != m && l != at ) num *= double(at - l) ;
                if( l != m )            den *= double(m - l) ;
            }
            w[m] = num / den ;
        }
    }
}

/**
 * @brief Conformal connection functions of the initial data,
 *        Gammatilde^i = - d_j gammatilde^{ij}.
 *
 * Finite differences of the inverse conformal metric, at the order the
 * evolution differentiates with, so that the evolved Gammatilde^i starts out
 * equal to the one the right-hand side derives from the metric.
 *
 * Initial data fill every cell of a block, ghost zones included, and the first
 * right-hand side is evaluated on them as they are, before any boundary
 * exchange. Gammatilde^i therefore has to be right in the ghost zones too,
 * where a centred stencil runs off the end of the block; there the stencil is
 * shifted to stay inside, at the same order. The metric in those cells is the
 * initial data themselves, so the shifted stencil is as good as the centred
 * one.
 *
 * @param idx          Inverse grid spacings of the block.
 * @param nx_,ny_,nz_  Extent of the block's storage, ghost zones included.
 */
template< int der_order >
static void GRACE_HOST_DEVICE
compute_gamma_tilde(
    grace::var_array_t state,
    VEC(int i, int j, int k), int q, std::array<double,GRACE_NSPACEDIM> const& idx
    , VEC(int nx_, int ny_, int nz_)
)
{
    using namespace grace ; 
    int const cell[3]   = { VEC(i,j,k) } ;
    int const extent[3] = { VEC(nx_,ny_,nz_) } ;

    double Gammat[3] = {0.0, 0.0, 0.0} ;
    for( int d=0; d<3; ++d ) {
        // First node of the stencil along d, kept inside the block.
        int first = cell[d] - der_order/2 ;
        if( first < 0 ) first = 0 ;
        if( first > extent[d] - 1 - der_order ) first = extent[d] - 1 - der_order ;

        double w[der_order+1] ;
        fd_first_derivative_weights<der_order>(cell[d] - first, w) ;

        for( int m=0; m<=der_order; ++m ) {
            int p[3] = { cell[0], cell[1], cell[2] } ;
            p[d] = first + m ;
            double const gxx = state(VEC(p[0],p[1],p[2]),GTXX_+0,q) ;
            double const gxy = state(VEC(p[0],p[1],p[2]),GTXX_+1,q) ;
            double const gxz = state(VEC(p[0],p[1],p[2]),GTXX_+2,q) ;
            double const gyy = state(VEC(p[0],p[1],p[2]),GTXX_+3,q) ;
            double const gyz = state(VEC(p[0],p[1],p[2]),GTXX_+4,q) ;
            double const gzz = state(VEC(p[0],p[1],p[2]),GTXX_+5,q) ;

            // gammatilde^{id} for i = x, y, z: column d of the inverse.
            double const cof[3][3] = {
                { gyy*gzz - gyz*gyz, gxz*gyz - gxy*gzz, gxy*gyz - gxz*gyy },
                { gxz*gyz - gxy*gzz, gxx*gzz - gxz*gxz, gxy*gxz - gxx*gyz },
                { gxy*gyz - gxz*gyy, gxy*gxz - gxx*gyz, gxx*gyy - gxy*gxy }
            } ;
            double const det = gxx*cof[0][0] + gxy*cof[0][1] + gxz*cof[0][2] ;
            double const f = w[m] * idx[d] / det ;
            for( int a=0; a<3; ++a ) Gammat[a] -= f * cof[a][d] ;
        }
    }
    state(VEC(i,j,k),GAMMATX_+0, q) = Gammat[0] ;
    state(VEC(i,j,k),GAMMATX_+1, q) = Gammat[1] ;
    state(VEC(i,j,k),GAMMATX_+2, q) = Gammat[2] ;
}

}

#endif /* GRACE_PHYSICS_BSSN_HELPERS_HH */