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
#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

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
        fpath_linmom = bdir / "grmhd_linear_momentum.dat" ;
        basedir = bdir ;
        for ( double const radius : get_param<std::vector<double>>("mhd_diagnostics", "integration_radii") ) {
            std::ostringstream label ;
            label << radius ;
            for ( auto const& sphere : inside )
                if ( sphere.label == label.str() )
                    ERROR("mhd_diagnostics: integration_radii lists " << label.str() << " twice") ;
            inside.push_back({ radius, label.str(), {} }) ;
        }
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
            write_mass_header(outfile, false) ;
        }
        if ( !std::filesystem::exists(fpath_angmom) and (proc == 0) and (out_every>0)) {
            std::ofstream outfile(fpath_angmom.string());
            write_vector_header(outfile, "J") ;
        }
        if ( !std::filesystem::exists(fpath_linmom) and (proc == 0) and (out_every>0)) {
            std::ofstream outfile(fpath_linmom.string());
            write_vector_header(outfile, "P") ;
        }
        // The files of the angular momentum about a horizon are started when
        // the horizon is first found, and those of the integrals inside a
        // radius at their first row.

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
        //   linmom     : the linear momentum of each of those,
        //   angmom     : and their angular momentum about the origin.
        auto const h_inf  = on_device(grace::eos::get().enthalpy_at_infinity()) ;
        auto const holes  = interiors_of_found_horizons() ;
        auto const matter = integrate_matter(disk_rho_thresh, h_inf, holes) ;
        // The same again inside each of the radii that are asked for, one
        // sweep each.
        for ( auto& sphere : inside )
            sphere.matter = integrate_matter(disk_rho_thresh, h_inf, holes, sphere.radius) ;
        bound_mass = matter.mass ;
        linmom     = matter.P ;
        angmom     = matter.J ;

        // A disk orbits its hole, which in a binary is neither at the origin
        // nor at rest, so the angular momentum of the matter is also given
        // about each horizon that is found. The centre is the centroid, the
        // point the flux of angular momentum through the horizon is taken about.
        angmom_about.clear() ;
        for ( auto const* horizon : found_horizons() ) {
            auto const& centre = horizon->last.centroid ;
            angmom_about.push_back({ horizon->name, centre,
                                     angular_momentum_about(centre, matter.J, matter.P) }) ;
        }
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
    // The file of the bound / unbound split: its header, ...
    // `with_totals` adds the mass above the threshold and all of it, which for
    // the whole grid are in grmhd_diagnostics.dat.
    static void write_mass_header(std::ofstream& outfile, bool with_totals) {
        static constexpr const size_t width = 20 ;
        for ( char const* column : {"Iteration", "Time", "bound_geo", "unbound_geo",
                                    "bound_bern", "unbound_bern", "in_horizon"} )
            outfile << std::left << std::setw(width) << column ;
        if ( with_totals )
            for ( char const* column : {"disk_mass", "total_mass"} )
                outfile << std::left << std::setw(width) << column ;
        outfile << '\n' ;
    }
    // ... and one of its rows.
    static void write_mass_row(std::ofstream& outfile, size_t iter, double time,
                               rest_mass_t const& m, bool with_totals) {
        outfile << std::scientific << std::setprecision(16) ;
        outfile << std::left << iter << '\t' << std::left << time ;
        for ( double const value : { m.bound_geo, m.unbound_geo, m.bound_bern,
                                     m.unbound_bern, m.in_horizon } )
            outfile << '\t' << std::left << value ;
        if ( with_totals )
            outfile << '\t' << std::left << m.above_threshold
                    << '\t' << std::left << m.total ;
        outfile << '\n' ;
    }
    // A file with a vector for each class of matter: its header, where
    // `symbol` is J or P and `leading` are the columns that come first, ...
    static void write_vector_header(std::ofstream& outfile, char const* symbol,
                                    std::initializer_list<char const*> leading = {}) {
        static constexpr const size_t width = 20 ;
        outfile << std::left << std::setw(width) << "Iteration"
                << std::left << std::setw(width) << "Time" ;
        for ( char const* column : leading )
            outfile << std::left << std::setw(width) << column ;
        for ( char const* cls : {"bound_geo", "unbound_geo", "bound_bern",
                                 "unbound_bern", "in_horizon", "total"} )
            for ( char const* comp : {"x_", "y_", "z_"} )
                outfile << std::left << std::setw(width) << (std::string(symbol) + comp + cls) ;
        outfile << '\n' ;
    }
    // ... and one of its rows.
    static void write_vector_row(std::ofstream& outfile, size_t iter, double time,
                                 matter_vector_t const& v,
                                 std::initializer_list<double> leading = {}) {
        outfile << std::scientific << std::setprecision(16) ;
        outfile << std::left << iter << '\t' << std::left << time ;
        for ( double const value : leading ) outfile << '\t' << std::left << value ;
        for ( auto const* u : { &v.bound_geo, &v.unbound_geo, &v.bound_bern,
                                &v.unbound_bern, &v.in_horizon, &v.total } )
            for ( double const comp : *u ) outfile << '\t' << std::left << comp ;
        outfile << '\n' ;
    }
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
            write_mass_row(boundfile, iter, time, bound_mass, false) ;

            std::ofstream angmomfile(fpath_angmom.string(), std::ios::app) ;
            write_vector_row(angmomfile, iter, time, angmom) ;

            std::ofstream linmomfile(fpath_linmom.string(), std::ios::app) ;
            write_vector_row(linmomfile, iter, time, linmom) ;

            for ( auto const& about : angmom_about ) {
                auto const path = basedir / ("grmhd_angular_momentum_" + about.horizon + ".dat") ;
                bool const is_new = !std::filesystem::exists(path) ;
                std::ofstream file(path.string(), std::ios::app) ;
                if ( is_new )
                    write_vector_header(file, "J", {"centre_x", "centre_y", "centre_z"}) ;
                write_vector_row(file, iter, time, about.J,
                                 {about.centre[0], about.centre[1], about.centre[2]}) ;
            }

            // The three files of the whole grid again for the matter inside
            // each radius, with the two totals in the first of them.
            for ( auto const& sphere : inside ) {
                auto open = [&] (char const* quantity, bool& is_new) {
                    auto const path = basedir / ("grmhd_" + std::string(quantity) + "_inside_"
                                                 + sphere.label + ".dat") ;
                    is_new = !std::filesystem::exists(path) ;
                    return std::ofstream(path.string(), std::ios::app) ;
                } ;
                bool is_new ;
                auto massfile = open("bound_mass", is_new) ;
                if ( is_new ) write_mass_header(massfile, true) ;
                write_mass_row(massfile, iter, time, sphere.matter.mass, true) ;

                auto jfile = open("angular_momentum", is_new) ;
                if ( is_new ) write_vector_header(jfile, "J") ;
                write_vector_row(jfile, iter, time, sphere.matter.J) ;

                auto pfile = open("linear_momentum", is_new) ;
                if ( is_new ) write_vector_header(pfile, "P") ;
                write_vector_row(pfile, iter, time, sphere.matter.P) ;
            }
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
    matter_vector_t angmom {} ; //!< Angular momentum of the same classes of matter, about the origin
    std::filesystem::path fpath_angmom ; //!< Output file of the angular momentum
    matter_vector_t linmom {} ; //!< Linear momentum of the same classes of matter
    std::filesystem::path fpath_linmom ; //!< Output file of the linear momentum
    //! The angular momentum about an apparent horizon that is found.
    struct about_horizon_t {
        std::string          horizon ; //!< its name
        std::array<double,3> centre ;  //!< its centroid
        matter_vector_t      J ;
    } ;
    std::vector<about_horizon_t> angmom_about {} ; //!< One for each horizon that is found
    //! The integrals over the matter within `radius` of the coordinate origin.
    struct inside_radius_t {
        double             radius ;
        std::string        label ;  //!< the radius as it appears in the file names
        matter_integrals_t matter ;
    } ;
    std::vector<inside_radius_t> inside {} ; //!< One for each of mhd_diagnostics.integration_radii
    std::filesystem::path basedir ; //!< Where grmhd_angular_momentum_<horizon>.dat go
    //**************************************************************************************************
} ;


}
#endif 