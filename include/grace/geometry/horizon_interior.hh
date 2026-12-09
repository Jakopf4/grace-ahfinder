/**
 * @file horizon_interior.hh
 * @brief Test, usable inside a kernel, of whether a point is inside a horizon.
 *
 * A horizon is the star-shaped surface r = h(theta, phi) about a centre. The
 * spectral expansion that defines h lives on the host; a volume integral that
 * wants to leave out what is inside the hole needs the answer in every cell,
 * on the device. So h is tabulated once on a regular grid in (theta, phi) and
 * interpolated bilinearly from there.
 *
 * The table is fine enough -- 65 x 128 nodes -- that the interpolation error is
 * far below a grid spacing for any horizon the finder can represent: for a
 * distortion of relative size eps in the l = 2 mode it is about 1e-3 eps of the
 * radius. Cells well inside or well outside are decided from the smallest and
 * largest radius alone and never touch the table.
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

#ifndef GRACE_GEOMETRY_HORIZON_INTERIOR_HH
#define GRACE_GEOMETRY_HORIZON_INTERIOR_HH

#include <grace_config.h>

#include <grace/utils/device.h>
#include <grace/data_structures/memory_defaults.hh>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace grace {

/// A star-shaped surface, as the host knows it.
struct star_surface_t {
    std::array<double,3> centre;
    /// Radius about `centre` in the direction (theta, phi), with theta the
    /// polar angle from +z and phi the azimuth from +x.
    std::function<double(double,double)> radius;
};

/// The interiors of a set of star-shaped surfaces, in a form a kernel can use.
struct horizon_interiors_t {
    static constexpr int max_surfaces = 8;
    static constexpr int n_theta      = 65;    ///< nodes in theta, poles included
    static constexpr int n_phi        = 128;   ///< nodes in phi, periodic

    int    n = 0;
    double centre[max_surfaces][3] = {};
    double r_min[max_surfaces]     = {};
    double r_max[max_surfaces]     = {};
    /// h(surface, i_theta, i_phi) at theta = pi i / (n_theta - 1),
    /// phi = 2 pi j / n_phi.
    Kokkos::View<double***, grace::default_space> h;

    /// Radius of surface `s` in the direction (theta, phi), theta in [0, pi],
    /// phi in [0, 2 pi).
    GRACE_HOST_DEVICE
    double radius(int s, double theta, double phi) const
    {
        double const ft = theta / M_PI * (n_theta - 1);
        int it = static_cast<int>(ft);
        if (it < 0)           it = 0;
        if (it > n_theta - 2) it = n_theta - 2;
        double const wt = ft - it;

        double const fp = phi / (2.0 * M_PI) * n_phi;
        int ip = static_cast<int>(fp);
        double const wp = fp - ip;
        ip = ((ip % n_phi) + n_phi) % n_phi;
        int const jp = (ip + 1) % n_phi;

        return (1.0 - wt) * ((1.0 - wp) * h(s, it,     ip) + wp * h(s, it,     jp))
             +        wt  * ((1.0 - wp) * h(s, it + 1, ip) + wp * h(s, it + 1, jp));
    }

    /// Whether the point `x` is inside any of the surfaces.
    GRACE_HOST_DEVICE
    bool contains(double const x[3]) const
    {
        for (int s = 0; s < n; ++s) {
            double const dx = x[0] - centre[s][0];
            double const dy = x[1] - centre[s][1];
            double const dz = x[2] - centre[s][2];
            double const r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= r_max[s] * r_max[s]) continue;
            if (r2 <  r_min[s] * r_min[s]) return true;

            double const r = Kokkos::sqrt(r2);
            double c = dz / r;
            if (c >  1.0) c =  1.0;
            if (c < -1.0) c = -1.0;
            double phi = Kokkos::atan2(dy, dx);
            if (phi < 0.0) phi += 2.0 * M_PI;
            if (r < radius(s, Kokkos::acos(c), phi)) return true;
        }
        return false;
    }
};

/**
 * @brief Tabulate a set of star-shaped surfaces for use inside a kernel.
 *
 * Surfaces beyond `horizon_interiors_t::max_surfaces` are dropped; the caller
 * is told how many were kept through the returned `n`.
 */
inline horizon_interiors_t
make_horizon_interiors(std::vector<star_surface_t> const& surfaces)
{
    horizon_interiors_t out;
    out.n = static_cast<int>(std::min<std::size_t>(surfaces.size(),
                                                   horizon_interiors_t::max_surfaces));
    if (out.n == 0) return out;

    int const nt = horizon_interiors_t::n_theta;
    int const np = horizon_interiors_t::n_phi;

    Kokkos::View<double***, grace::default_space> table("horizon_interior_table", out.n, nt, np);
    auto table_h = Kokkos::create_mirror_view(table);

    for (int s = 0; s < out.n; ++s) {
        for (int d = 0; d < 3; ++d) out.centre[s][d] = surfaces[s].centre[d];

        double lo = 0.0, hi = 0.0;
        for (int it = 0; it < nt; ++it) {
            double const theta = M_PI * it / (nt - 1);
            for (int ip = 0; ip < np; ++ip) {
                double const phi = 2.0 * M_PI * ip / np;
                double const r   = surfaces[s].radius(theta, phi);
                table_h(s, it, ip) = r;
                if (it == 0 && ip == 0) { lo = r; hi = r; }
                lo = std::min(lo, r);
                hi = std::max(hi, r);
            }
        }
        out.r_min[s] = lo;
        out.r_max[s] = hi;
    }

    Kokkos::deep_copy(table, table_h);
    out.h = table;
    return out;
}

}  // namespace grace

#endif  // GRACE_GEOMETRY_HORIZON_INTERIOR_HH
