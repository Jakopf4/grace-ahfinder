/**
 * @file black_hole_diagnostics.cpp
 * @author Carlo Musolino (carlo.musolino@aei.mpg.de)
 * @brief 
 * @date 2025-11-17
 * 
 * @copyright This file is part of of the General Relativistic Astrophysics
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

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/utils/inline.h>

#include <grace/utils/metric_utils.hh>
#include <grace/utils/reductions.hh>   // scalar_symmetry_multiplier()

#include <grace/IO/spherical_surfaces.hh>

#include <grace/IO/diagnostics/black_hole_diagnostics.hh>
#include <grace/IO/diagnostics/bh_sphere_fluxes.hh>
#include <grace/system/grace_runtime.hh>

#include <array>
#include <vector>
#include <string> 
#include <unordered_map>

namespace grace {

std::vector<std::string> bh_diagnostics::flux_names = {"Mdot", "Edot", "Ldot", "Phi"} ; 

std::array<double,bh_diagnostics::n_fluxes> 
bh_diagnostics::compute_local_fluxes(
    Kokkos::View<double**> ivals_d, 
    Kokkos::View<double**> ivals_aux_d, 
    spherical_surface_iface const& detector 
) 
{
    GRACE_VERBOSE("Computing BH diagnostics on sphere {}", detector.name ) ; 

    auto npoints = detector.intersecting_points_h.size() ;
    GRACE_VERBOSE("We have {} points", npoints) ; 

    // initialize local flux array
    std::array<double,n_fluxes> flux_loc = {0.,0.,0.,0.} ; 

    // fetch coord system 
    auto const& coord_system = grace::coordinate_system::get() ;
    bool const is_cks = coord_system.get_is_cks() ;
    double const bh_spin = is_cks ? coord_system.get_bh_spin() : 0.0 ;

    // A detector that follows a hole moves through the grid, and then the
    // rates need its velocity: it sweeps matter up as well as having it flow
    // through. The velocity comes from the detector's last two positions, kept
    // here from one output to the next. This runs before the early return
    // below so that every rank keeps the same history, whether or not it owns
    // points of the sphere on this output. Not checkpointed: after a restart a
    // moving detector is taken to be at rest until it has moved once.
    static std::unordered_map<std::string, detector_history_t> history ;
    detector_motion_t motion{} ;
    if (!is_cks) {
        motion = track_detector_motion(
            history[detector.name],
            detector_state_t{ detector.center, detector.radius,
                              grace::runtime::get().time() }) ;
    }

    // if no local points return 
    if (npoints == 0 ) return flux_loc ; 


    // copy to host 
    auto ivals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ivals_d);
    auto ivals_aux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ivals_aux_d);


    // local reduction 
    for(int i=0; i<npoints; ++i) {

        auto ip = detector.intersecting_points_h[i] ; 
        #if GRACE_METRIC_EVOL != GRACE_METRIC_EVOL_Z4
        double gxx{ivals(i,loc_var_idx_t::GXXL)}
                , gxy{ivals(i,loc_var_idx_t::GXYL)}
                , gxz{ivals(i,loc_var_idx_t::GXZL)}
                , gyy{ivals(i,loc_var_idx_t::GYYL)}
                , gyz{ivals(i,loc_var_idx_t::GYZL)}
                , gzz{ivals(i,loc_var_idx_t::GZZL)}
                , betax{ivals(i,loc_var_idx_t::BETAXL)}
                , betay{ivals(i,loc_var_idx_t::BETAYL)}
                , betaz{ivals(i,loc_var_idx_t::BETAZL)}
                , alp{ivals(i,loc_var_idx_t::ALPL)}
                , rho{ivals_aux(i,loc_aux_idx_t::RHOL)}
                , eps{ivals_aux(i,loc_aux_idx_t::EPSL)}
                , press{ivals_aux(i,loc_aux_idx_t::PRESSL)}
                , vx{ivals_aux(i,loc_aux_idx_t::VELXL)}
                , vy{ivals_aux(i,loc_aux_idx_t::VELYL)}
                , vz{ivals_aux(i,loc_aux_idx_t::VELZL)}
                , bx{ivals_aux(i,loc_aux_idx_t::BXL)}
                , by{ivals_aux(i,loc_aux_idx_t::BYL)}
                , bz{ivals_aux(i,loc_aux_idx_t::BZL)} ;
        #else 
        double gxx{ivals(i,loc_var_idx_t::GTXXL)}
                , gxy{ivals(i,loc_var_idx_t::GTXYL)}
                , gxz{ivals(i,loc_var_idx_t::GTXZL)}
                , gyy{ivals(i,loc_var_idx_t::GTYYL)}
                , gyz{ivals(i,loc_var_idx_t::GTYZL)}
                , gzz{ivals(i,loc_var_idx_t::GTZZL)}
                , chi{ivals(i,loc_var_idx_t::CHIL)}
                , betax{ivals(i,loc_var_idx_t::BETAXL)}
                , betay{ivals(i,loc_var_idx_t::BETAYL)}
                , betaz{ivals(i,loc_var_idx_t::BETAZL)}
                , alp{ivals(i,loc_var_idx_t::ALPL)}
                , rho{ivals_aux(i,loc_aux_idx_t::RHOL)}
                , eps{ivals_aux(i,loc_aux_idx_t::EPSL)}
                , press{ivals_aux(i,loc_aux_idx_t::PRESSL)}
                , vx{ivals_aux(i,loc_aux_idx_t::VELXL)}
                , vy{ivals_aux(i,loc_aux_idx_t::VELYL)}
                , vz{ivals_aux(i,loc_aux_idx_t::VELZL)}
                , bx{ivals_aux(i,loc_aux_idx_t::BXL)}
                , by{ivals_aux(i,loc_aux_idx_t::BYL)}
                , bz{ivals_aux(i,loc_aux_idx_t::BZL)} ;
        #endif 
        auto report_nan = [&](char const* name, double v) {
                if (std::isnan(v)) {
                    GRACE_VERBOSE("NaN detected in {} at i={}", name, i);
                }
            };
        {
            

            report_nan("gxx", gxx);
            report_nan("gxy", gxy);
            report_nan("gxz", gxz);
            report_nan("gyy", gyy);
            report_nan("gyz", gyz);
            report_nan("gzz", gzz);
            report_nan("betax", betax);
            report_nan("betay", betay);
            report_nan("betaz", betaz);
            report_nan("alp", alp);
            report_nan("rho", rho);
            report_nan("eps", eps);
            report_nan("press", press);
            report_nan("vx", vx);
            report_nan("vy", vy);
            report_nan("vz", vz);
            report_nan("bx", bx);
            report_nan("by", by);
            report_nan("bz", bz);
        }
        #if GRACE_METRIC_EVOL != GRACE_METRIC_EVOL_Z4
        metric_array_t metric{
            {gxx,gxy,gxz,gyy,gyz,gzz}, {betax,betay,betaz}, alp
        } ;
        #else 
        metric_array_t metric{
            {gxx,gxy,gxz,gyy,gyz,gzz}, chi, {betax,betay,betaz}, alp
        } ;
        #endif 
        auto r = detector.radius ; 
        auto theta = detector.angles_h[ip][0] ; 
        auto phi   = detector.angles_h[ip][1] ; 
        auto x = detector.points_h[ip].second[0] ; 
        auto y = detector.points_h[ip].second[1] ; 
        auto z = detector.points_h[ip].second[2] ; 

        // The radial direction, the rotation generator, the measure and the
        // MHD algebra all live in bh_sphere_fluxes.hh, shared with the
        // apparent-horizon fluxes. The position is taken relative to the
        // detector's own centre: a detector that follows a hole is not centred
        // on the origin.
        std::array<double,3> const x_rel{ x - detector.center[0],
                                          y - detector.center[1],
                                          z - detector.center[2] } ;
        auto const fi = bh_sphere_fluxes_at(
            metric, mhd_primitives_t{rho, eps, press, {vx,vy,vz}, {bx,by,bz}},
            r, theta, phi, x_rel, is_cks, bh_spin, motion) ;

        double const domega = detector.weights_h[ip] ;
        report_nan("domega",domega) ;
        // accretion rate
        flux_loc[0] += domega * fi.mdot ;
        // energy flux
        flux_loc[1] += domega * fi.edot ;
        // angular momentum flux
        flux_loc[2] += domega * fi.ldot ;
        // magnetic flux
        flux_loc[3] += domega * fi.phi_B ;

    }

    // The sphere quadrature only spans the active subdomain when reflection
    // symmetries are on (e.g. an octant covers 1/8 of the sphere), so scale the
    // surface integrals up to the full sphere. Mdot/Edot/Phi are parity-even.
    // NB: Ldot (L_z) is parity-ODD under an x- or y-reflection -- there the
    // full-sphere value is zero and this factor over-counts a partial sum, so
    // only trust Ldot for z-only (or no) reflection symmetry.
    int const sym_mult = scalar_symmetry_multiplier() ;
    for ( auto& f : flux_loc ) f *= sym_mult ;

    return flux_loc; 
}


}