/**
 * @file enthalpy_at_infinity.hh
 * @author Keneth Miler
 * @brief Bernoulli h_inf(Y_p): the specific enthalpy matter of proton fraction Y_p has once it
 *        is cold and dilute, built once from the EOS table nodes for the outflow diagnostic and
 *        the bound/unbound volume integrals.
 * @date 2026-11-09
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

#ifndef GRACE_PHYSICS_EOS_ENTHALPY_AT_INFINITY_HH
#define GRACE_PHYSICS_EOS_ENTHALPY_AT_INFINITY_HH

#include <grace_config.h>

#include <grace/physics/eos/tabulated_eos.hh>
#include <grace/physics/eos/tabulated_cold_eos.hh>
#include <grace/utils/device.h>
#include <grace/data_structures/memory_defaults.hh>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace grace {

namespace detail {
//! Linear in Y_p between n uniformly spaced nodes h[0..n), constant beyond the ends of the
//! axis; h_const when there are no nodes.
KOKKOS_INLINE_FUNCTION double
hinf_linear(double const* h, int const n, double const yp0, double const inv_dyp,
            double const h_const, double const yp)
{
    if ( n == 0 ) return h_const ;
    if ( n == 1 ) return h[0] ;
    double const x = Kokkos::fmax(0.0, Kokkos::fmin((yp - yp0) * inv_dyp, static_cast<double>(n - 1))) ;
    int const k = static_cast<int>(x) < n - 2 ? static_cast<int>(x) : n - 2 ;
    double const w = x - k ;
    return h[k] + w * (h[k+1] - h[k]) ;
}
} /* namespace detail */

/**
 * @brief h_inf of the Bernoulli test -h u_t > h_inf as a function of Y_p (host only).
 *
 * One value per Y_p node of the baryon table: the minimum over density of the total
 * h = 1 + eps + P/rho on the table's coldest isotherm.  Radiation raises h at low density and
 * electron pressure at high density, so the minimum is cold, dilute matter of that Y_p.
 * Muons decay far out, so the caller passes Y_p = Y_e + Y_mu and no muon terms enter.
 */
struct enthalpy_at_infinity_t {
    std::vector<double> h ;   //!< one value per Y_p node; empty for an EOS without a composition axis
    double yp0     = 0.0 ;    //!< first Y_p node
    double inv_dyp = 0.0 ;    //!< 1 / spacing of the (uniform) Y_p axis
    double h_const = 1.0 ;    //!< returned when h is empty
    int    n_edge  = 0 ;      //!< Y_p nodes whose minimum sits on the first or last density node
    double axis_dev = 0.0 ;   //!< largest distance of a Y_p node from uniform spacing, in steps

    //! Linear in Y_p between the nodes, constant beyond the ends of the axis.
    double operator()(double const yp) const {
        return detail::hinf_linear(h.data(), static_cast<int>(h.size()), yp0, inv_dyp, h_const, yp) ;
    }
} ;

/**
 * @brief The same h_inf(Y_p) for use inside a kernel: the node values on the device.
 *
 * Default constructed it is the constant 1 of an EOS without a composition axis whose cold,
 * dilute matter has no internal energy (ideal gas, piecewise polytrope).
 */
struct enthalpy_at_infinity_device_t {
    Kokkos::View<const double*, grace::default_space> h ;  //!< one value per Y_p node, or empty
    double yp0     = 0.0 ;
    double inv_dyp = 0.0 ;
    double h_const = 1.0 ;

    KOKKOS_INLINE_FUNCTION double operator()(double const yp) const {
        return detail::hinf_linear(h.data(), static_cast<int>(h.extent(0)), yp0, inv_dyp, h_const, yp) ;
    }
} ;

//! Copy h_inf(Y_p) to the device (a few tens of numbers).
inline enthalpy_at_infinity_device_t on_device(enthalpy_at_infinity_t const& hinf)
{
    enthalpy_at_infinity_device_t out ;
    out.yp0     = hinf.yp0 ;
    out.inv_dyp = hinf.inv_dyp ;
    out.h_const = hinf.h_const ;
    if ( !hinf.h.empty() ) {
        Kokkos::View<double*, grace::default_space> h("h_inf_of_yp", hinf.h.size()) ;
        auto h_h = Kokkos::create_mirror_view(h) ;
        for ( size_t k = 0 ; k < hinf.h.size() ; ++k ) h_h(k) = hinf.h[k] ;
        Kokkos::deep_copy(h, h_h) ;
        out.h = h ;
    }
    return out ;
}

namespace detail {
//! Minimum over density (first index) of the node enthalpies hs(i,k), for every Y_p node k.
inline enthalpy_at_infinity_t
hinf_minimum_over_density(Kokkos::View<double**> const& hs_d, readonly_view_t<double> const& yp_d)
{
    auto const hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hs_d) ;
    auto const yp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), yp_d) ;
    int const nrho = static_cast<int>(hs.extent(0)) ;
    int const nyp  = static_cast<int>(hs.extent(1)) ;
    enthalpy_at_infinity_t out ;
    out.h.assign(nyp, 0.0) ;
    for ( int k = 0 ; k < nyp ; ++k ) {
        int imin = 0 ;
        for ( int i = 1 ; i < nrho ; ++i ) if ( hs(i,k) < hs(imin,k) ) imin = i ;
        out.h[k] = hs(imin,k) ;
        if ( imin == 0 || imin == nrho - 1 ) ++out.n_edge ;
    }
    double const dyp = nyp > 1 ? (yp(nyp-1) - yp(0)) / (nyp - 1) : 1.0 ;
    out.yp0     = yp(0) ;
    out.inv_dyp = 1.0 / dyp ;
    for ( int k = 0 ; k < nyp ; ++k )
        out.axis_dev = std::max(out.axis_dev, std::abs(yp(k) - (yp(0) + k * dyp)) / dyp) ;
    return out ;
}
} /* namespace detail */

/**
 * @brief h_inf(Y_p) of a 3D table that carries electrons and photons itself (eos_type tabulated).
 * TABPRESS holds ln P and TABEPS ln(eps + energy_shift) there.
 */
inline enthalpy_at_infinity_t enthalpy_at_infinity_from(tabulated_eos_t const& eos)
{
    using T = tabulated_eos_t ;
    auto const bt = eos.tables ;
    double const shift = eos.energy_shift ;
    int const nrho = static_cast<int>(bt._logrho.extent(0)) ;
    int const nyp  = static_cast<int>(bt._ye.extent(0)) ;
    Kokkos::View<double**> hs("hinf_isotherm", nrho, nyp) ;
    Kokkos::parallel_for("hinf_isotherm_tabulated",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0,0}, {nrho,nyp}),
        KOKKOS_LAMBDA (int const i, int const k) {
            double const rho   = Kokkos::exp(bt._logrho(i)) ;
            double const eps   = Kokkos::exp(bt._tables(i,0,k,T::TABEPS)) - shift ;
            double const press = Kokkos::exp(bt._tables(i,0,k,T::TABPRESS)) ;
            hs(i,k) = 1.0 + eps + press / rho ;
        }) ;
    return detail::hinf_minimum_over_density(hs, bt._ye) ;
}

/**
 * @brief h_inf of a hybrid EOS with a tabulated cold backbone: the minimum of h = 1 + eps + P/rho
 * over the cold table's rows.  The backbone is in beta equilibrium, so h_inf is one number.
 */
inline enthalpy_at_infinity_t enthalpy_at_infinity_from(tabulated_cold_eos_t const& cold)
{
    using T = tabulated_eos_t ;
    auto const tab = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cold.table()._tables) ;
    auto const lr  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cold.table()._logrho) ;
    int const n = static_cast<int>(lr.extent(0)) ;
    enthalpy_at_infinity_t out ;
    int imin = 0 ;
    for ( int i = 0 ; i < n ; ++i ) {
        double const h = 1.0 + std::exp(tab(i,T::CTABEPS)) - cold.energy_shift
                       + std::exp(tab(i,T::CTABPRESS)) / std::exp(lr(i)) ;
        if ( i == 0 || h < out.h_const ) { out.h_const = h ; imin = i ; }
    }
    if ( n > 0 && (imin == 0 || imin == n - 1) ) out.n_edge = 1 ;
    return out ;
}

} /* namespace grace */

#endif /* GRACE_PHYSICS_EOS_ENTHALPY_AT_INFINITY_HH */
