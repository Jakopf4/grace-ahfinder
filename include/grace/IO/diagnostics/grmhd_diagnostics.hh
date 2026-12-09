/**
 * @file outflow_diagnostics.hh
 * @author Carlo Musolino (carlo.musolino@aei.mpg.de)
 * @brief A collection of semi-random diagnostics 
 * @date 2026-01-15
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

#ifndef GRACE_IO_GRMHD_DIAGNOSTICS_HH
#define GRACE_IO_GRMHD_DIAGNOSTICS_HH

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/utils/inline.h>

#include <grace/data_structures/variables.hh>
#include <grace/data_structures/variable_indices.hh>

#include <grace/utils/metric_utils.hh>

#include <grace/utils/device_vector.hh>

#include <grace/system/grace_runtime.hh>
#include <grace/coordinates/coordinate_systems.hh>

#include <grace/config/config_parser.hh>
#include <grace/utils/reductions.hh>

#include <grace/physics/grmhd_helpers.hh>
#include <grace/evolution/boundary_outflow.hh>
#include <grace/physics/eos/eos_storage.hh>
#include <grace/IO/diagnostics/bound_mass.hh>

#include <Kokkos_Core.hpp>

#include <array>
#include <memory>

namespace grace {

struct grmhd_diagnostics {
    grmhd_diagnostics() {
        out_every = get_param<int>("mhd_diagnostics", "compute_other_diagnostics_every") ;
        disk_rho_thresh = get_param<double>("mhd_diagnostics", "disk_mass_rho_threshold") ;
        auto& grace_runtime = grace::runtime::get() ;
        std::filesystem::path bdir = grace_runtime.scalar_io_basepath() ;
        std::string pfname = "grmhd_diagnostics.dat";
        fpath = bdir / pfname ;
        // The bound / unbound split goes to a file of its own, so that a run
        // restarted across this change keeps appending rows of the old shape
        // to the old file.
        fpath_bound = bdir / "grmhd_bound_mass.dat" ;
        fpath_angmom = bdir / "grmhd_angular_momentum.dat" ;
    }
    //**************************************************************************************************
    void compute_and_write() {
        auto& grace_runtime = grace::runtime::get() ; 
        size_t const iter = grace_runtime.iteration() ; 
        if ( (out_every > 0) && (iter%out_every == 0) ) {
            compute() ; 
            output() ; 
        }
    }
    //**************************************************************************************************
    void initialize_files() {
        static constexpr const size_t width = 20 ; 
        int proc = parallel::mpi_comm_rank() ; 
        if ( !std::filesystem::exists(fpath) and (proc == 0) and (out_every>0)) {
            std::ofstream outfile(fpath.string());
            outfile << std::scientific << std::setprecision(16) ;
            outfile << std::left << std::setw(width) << "Iteration"
                    << std::left << std::setw(width) << "Time"
                    << std::left << std::setw(width) << "disk_mass"
                    << std::left << std::setw(width) << "total_mass"
                    << std::left << std::setw(width) << "dM_outflux" << '\n' ;
        }
        
        if ( !std::filesystem::exists(fpath_bound) and (proc == 0) and (out_every>0)) {
            std::ofstream outfile(fpath_bound.string());
            outfile << std::scientific << std::setprecision(16) ;
            outfile << std::left << std::setw(width) << "Iteration"
                    << std::left << std::setw(width) << "Time"
                    << std::left << std::setw(width) << "bound_geo"
                    << std::left << std::setw(width) << "unbound_geo"
                    << std::left << std::setw(width) << "bound_bern"
                    << std::left << std::setw(width) << "unbound_bern"
                    << std::left << std::setw(width) << "in_horizon" << '\n' ;
        }
        if ( !std::filesystem::exists(fpath_angmom) and (proc == 0) and (out_every>0)) {
            std::ofstream outfile(fpath_angmom.string());
            outfile << std::left << std::setw(width) << "Iteration"
                    << std::left << std::setw(width) << "Time" ;
            for ( char const* cls : {"bound_geo", "unbound_geo", "bound_bern",
                                     "unbound_bern", "in_horizon", "total"} )
                for ( char const* comp : {"Jx_", "Jy_", "Jz_"} )
                    outfile << std::left << std::setw(width) << (std::string(comp) + cls) ;
            outfile << '\n' ;
        }

        parallel::mpi_barrier() ; 
    }
    //**************************************************************************************************
    void compute()
    {
        // One sweep over the grid for every matter integral (bound_mass.hh):
        //   total_mass : all of the conserved density D
        //   disk_mass  : D in cells with rho > threshold
        //   bound_mass : the latter split into bound and unbound matter outside
        //                the apparent horizons, and what is inside them, so
        //                bound + unbound + in_horizon = disk_mass.
        //   angmom     : the angular momentum about the origin of each of those.
        auto const matter = integrate_matter(
            disk_rho_thresh, on_device(grace::eos::get().enthalpy_at_infinity()),
            interiors_of_found_horizons() ) ;
        bound_mass = matter.mass ;
        angmom     = matter.J ;
        disk_mass  = bound_mass.above_threshold ;
        total_mass = bound_mass.total ;

        // dM_outflux: mass that has left the grid through the outer
        // (non-periodic) boundary since the previous diagnostic output.
        // Read from the boundary_outflow_t singleton, which accumulates the
        // DENS face flux at the boundary descriptor list after each RK
        // substep's reflux pass.  `flush_to_host()` MPI-reduces and resets
        // the device scalar, so each diagnostic line reports the outflux
        // for the elapsed interval.
        dM_outflux = boundary_outflow_t::get().flush_to_host() ;
    }
    //**************************************************************************************************
    private: 
    //**************************************************************************************************
    void output() {
        int proc = parallel::mpi_comm_rank() ;
        if ( proc == 0 ) {
            auto& grace_runtime = grace::runtime::get() ;
            size_t const iter = grace_runtime.iteration() ;
            double const time = grace_runtime.time()      ;
            std::ofstream outfile(fpath.string(), std::ios::app) ;
            outfile << std::scientific << std::setprecision(16) ;
            outfile << std::left << iter        << '\t'
                    << std::left << time        << '\t'
                    << std::left << disk_mass   << '\t'
                    << std::left << total_mass  << '\t'
                    << std::left << dM_outflux  << '\n' ;

            std::ofstream boundfile(fpath_bound.string(), std::ios::app) ;
            boundfile << std::scientific << std::setprecision(16) ;
            boundfile << std::left << iter                    << '\t'
                      << std::left << time                    << '\t'
                      << std::left << bound_mass.bound_geo    << '\t'
                      << std::left << bound_mass.unbound_geo  << '\t'
                      << std::left << bound_mass.bound_bern   << '\t'
                      << std::left << bound_mass.unbound_bern << '\t'
                      << std::left << bound_mass.in_horizon   << '\n' ;

            std::ofstream angmomfile(fpath_angmom.string(), std::ios::app) ;
            angmomfile << std::scientific << std::setprecision(16) ;
            angmomfile << std::left << iter << '\t' << std::left << time ;
            for ( auto const* J : { &angmom.bound_geo, &angmom.unbound_geo, &angmom.bound_bern,
                                    &angmom.unbound_bern, &angmom.in_horizon, &angmom.total } )
                for ( double const comp : *J ) angmomfile << '\t' << std::left << comp ;
            angmomfile << '\n' ;
        }
        parallel::mpi_barrier() ;
    }
    //**************************************************************************************************
    double disk_rho_thresh  ; //!< Only integrate for rho > thresh
    double disk_mass        ; //!< ∫_{ρ > thresh} D dV
    double total_mass {0.0} ; //!< ∫ D dV  over all cells (no threshold)
    double dM_outflux {0.0} ; //!< Mass crossing outer boundary since last output
                              //!< (populated by the evolution-loop outflow kernel
                              //!<  once wired; see boundary_outflow_accumulator)
    rest_mass_t bound_mass {} ;  //!< All the mass integrals, with the bound / unbound
                                 //!< split of the mass above the threshold (bound_mass.hh)
    int out_every               ; //!< Output frequency
    std::filesystem::path fpath ; //!< Output file path
    std::filesystem::path fpath_bound ; //!< Output file of the bound / unbound split
    matter_angular_momentum_t angmom {} ; //!< Angular momentum of the same classes of matter
    std::filesystem::path fpath_angmom ; //!< Output file of the angular momentum
    //**************************************************************************************************
} ;


}
#endif 