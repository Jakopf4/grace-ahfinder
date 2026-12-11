/**
 * @file test_horizon_manager.cpp
 * @brief Tests for the apparent-horizon manager.
 *
 * Exercises the manager against the parfile in configs/horizon_manager.yaml,
 * which configures two independent horizons -- one real, one deliberately
 * placed where none exists -- and a detector surface that tracks the first.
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
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <grace/IO/spherical_surfaces.hh>
#include <grace/geometry/horizon_manager.hh>
#include <grace/physics/grmhd_helpers.hh>
#include <grace/parallel/mpi_wrappers.hh>
#include <grace/physics/analytic_geometry.hh>
#include <grace/IO/diagnostics/bound_mass.hh>
#include <grace/IO/diagnostics/black_hole_diagnostics.hh>
#include <grace/IO/diagnostics/outflow_diagnostics.hh>
#include <grace/physics/eos/eos_storage.hh>
#include <grace/physics/id/kerr_schild.hh>

#include "schwarzschild_flows.hh"
#include <grace/amr/grace_amr.hh>
#include <grace/data_structures/grace_data_structures.hh>
#include <grace/coordinates/coordinate_systems.hh>
#include <grace/system/grace_runtime.hh>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <system_error>
#include <limits>
#include <fstream>
#include <string>
#include <vector>

using namespace grace;

namespace {

std::vector<std::string> read_lines(std::filesystem::path const& p) {
    std::ifstream f(p);
    std::vector<std::string> out;
    for (std::string l; std::getline(f, l); ) out.push_back(l);
    return out;
}

/// The evolved and auxiliary arrays, on the host, for a test that writes matter
/// onto the grid. `upload()` sends the host copies to the device; whatever was
/// there before is put back when this goes out of scope, because the other
/// cases share the grid.
struct grid_fields_t {
    using host_view_t = Kokkos::View<double*****, Kokkos::HostSpace>;

    grid_fields_t()
        : state(Kokkos::create_mirror_view(grace::variable_list::get().getstate()))
        , aux(Kokkos::create_mirror_view(grace::variable_list::get().getaux()))
    {
        Kokkos::deep_copy(state, grace::variable_list::get().getstate());
        Kokkos::deep_copy(aux, grace::variable_list::get().getaux());
        _state_saved = host_view_t("state_saved", state.extent(0), state.extent(1),
                                   state.extent(2), state.extent(3), state.extent(4));
        _aux_saved   = host_view_t("aux_saved", aux.extent(0), aux.extent(1),
                                   aux.extent(2), aux.extent(3), aux.extent(4));
        Kokkos::deep_copy(_state_saved, state);
        Kokkos::deep_copy(_aux_saved, aux);
    }
    ~grid_fields_t() {
        Kokkos::deep_copy(state, _state_saved);
        Kokkos::deep_copy(aux, _aux_saved);
        upload();
    }
    void upload() {
        Kokkos::deep_copy(grace::variable_list::get().getstate(), state);
        Kokkos::deep_copy(grace::variable_list::get().getaux(), aux);
    }

    decltype(Kokkos::create_mirror_view(grace::variable_list::get().getstate())) state;
    decltype(Kokkos::create_mirror_view(grace::variable_list::get().getaux()))   aux;

private:
    host_view_t _state_saved, _aux_saved;
};

}  // namespace

//---------------------------------------------------------------------------

TEST_CASE("Manager builds the configured horizons", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();

    REQUIRE(mgr.is_active());
    REQUIRE(mgr.n_horizons() == 3);

    int const i_ah  = mgr.index_of("AH");
    int const i_far = mgr.index_of("AH_far");
    REQUIRE(i_ah  >= 0);
    REQUIRE(i_far >= 0);
    REQUIRE(i_ah != i_far);
    REQUIRE(mgr.index_of("does_not_exist") == -1);

    // Per-horizon settings come through, including the cadence override and the
    // -1 "inherit the module default" case.
    REQUIRE(mgr.get(i_ah).surface.l_max()  == 6);
    REQUIRE(mgr.get(i_far).surface.l_max() == 4);
    REQUIRE(mgr.get(i_ah).find_every  == 2);   // inherited
    REQUIRE(mgr.get(i_far).find_every == 3);   // overridden
    REQUIRE(mgr.get(i_ah).track_centre);
    REQUIRE_FALSE(mgr.get(i_far).track_centre);
}

TEST_CASE("Manager finds the real horizon and reports the spurious one",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    kerr_schild_geometry_t ks(1.0, 0.0);

    int const i_ah  = mgr.index_of("AH");
    int const i_far = mgr.index_of("AH_far");

    auto const found = mgr.find_now(i_ah);
    INFO("AH: " << to_string(found.status) << " residual " << found.residual
         << " mean radius " << found.mean_radius);
    REQUIRE(found.found);
    REQUIRE_THAT(found.mean_radius, Catch::Matchers::WithinRel(ks.horizon_radius(), 5e-2));

    // The second horizon sits in near-flat space where no trapped surface
    // exists.  It must fail, and must not disturb the first.
    auto const missing = mgr.find_now(i_far);
    INFO("AH_far: " << to_string(missing.status));
    REQUIRE_FALSE(missing.found);

    REQUIRE(mgr.get(i_ah).ever_found);
    REQUIRE_FALSE(mgr.get(i_far).ever_found);
    REQUIRE_THAT(mgr.get(i_ah).last.mean_radius,
                 Catch::Matchers::WithinRel(ks.horizon_radius(), 5e-2));
}

TEST_CASE("A failed search is re-seeded rather than left mid-divergence",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_far = mgr.index_of("AH_far");

    mgr.find_now(i_far);
    auto const& e = mgr.get(i_far);

    REQUIRE_FALSE(e.ever_found);
    // Back at the configured guess, so the next attempt starts from a sane
    // surface instead of inheriting a diverging one.
    auto const shape = e.surface.evaluate();
    for (double h : shape.h)
        REQUIRE_THAT(h, Catch::Matchers::WithinRel(e.initial_radius, 1e-10));
    for (int d = 0; d < 3; ++d)
        REQUIRE(e.surface.centre()[d] == e.initial_centre[d]);
}

TEST_CASE("Warm start converges faster than a cold one", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");

    // Force a cold start.
    mgr.get(i_ah).ever_found = false;
    auto const cold = mgr.find_now(i_ah);
    REQUIRE(cold.found);

    auto const warm = mgr.find_now(i_ah);
    REQUIRE(warm.found);

    INFO("cold " << cold.iterations << " iterations, warm " << warm.iterations);
    REQUIRE(warm.iterations < cold.iterations);
}

TEST_CASE("Tracking moves the origin onto the horizon", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");

    mgr.get(i_ah).surface.set_centre({0.25, -0.15, 0.1});
    mgr.get(i_ah).ever_found = false;

    auto const r = mgr.find_now(i_ah);
    REQUIRE(r.found);

    // track_center is on for this horizon, so the origin should have been moved
    // to the centroid, which is the hole at the origin.
    for (int d = 0; d < 3; ++d) {
        INFO("component " << d);
        REQUIRE_THAT(mgr.get(i_ah).surface.centre()[d],
                     Catch::Matchers::WithinAbs(0.0, 5e-2));
    }
}

TEST_CASE("Tracking the centroid preserves the converged shape",
          "[horizon_manager]") {
    // The point of recentre(): after a tracked find, the surface must still be
    // a solution, so the next search is a genuine warm start.  Moving the origin
    // with set_centre() instead translates the surface and throws that away.
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");

    // Start from a deliberately off-centre origin so the centroid really moves.
    mgr.get(i_ah).surface.set_centre({0.3, -0.2, 0.15});
    mgr.get(i_ah).ever_found = false;

    auto const first = mgr.find_now(i_ah);
    REQUIRE(first.found);

    // The origin has been moved to the centroid; the next search should need
    // barely any iterations.
    auto const second = mgr.find_now(i_ah);
    REQUIRE(second.found);

    INFO("cold " << first.iterations << " iterations, tracked warm start "
         << second.iterations);
    REQUIRE(second.iterations <= 2);
}

TEST_CASE("Output files are written and parse back", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    mgr.find_and_write();

    if (parallel::mpi_comm_rank() != 0) return;

    auto const dir = std::filesystem::path(grace::runtime::get().scalar_io_basepath());
    auto const series = dir / "horizon_AH.dat";
    REQUIRE(std::filesystem::exists(series));

    auto const lines = read_lines(series);
    REQUIRE(lines.size() >= 2);
    REQUIRE(lines[0].rfind("#", 0) == 0);
    REQUIRE(lines[0].find("area")  != std::string::npos);
    REQUIRE(lines[0].find("m_irr") != std::string::npos);

    // Last data row must parse into the declared column count.
    std::istringstream is(lines.back());
    double v;
    int n = 0;
    while (is >> v) ++n;
    REQUIRE(n == 2 + 48);   // iteration, time, then the 48 series columns
}

// The shape directory used to be created by the writer, on the first write the
// cadence allowed. A restart skips the pre-loop find at src/grace.cpp:107, so
// with a cadence coarser than the remaining run there was no write, hence no
// directory, hence a run that looked like it had shape output and silently had
// none -- and no record of the state it restarted from.
TEST_CASE("Shape directory exists and the first find always writes",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");
    REQUIRE(i_ah >= 0);

    auto const dir = std::filesystem::path(grace::runtime::get().scalar_io_basepath())
                   / "horizons";

    // (A) Created at construction, so it is there on every path -- including a
    // restart, where nothing may ever reach the writer.
    if (parallel::mpi_comm_rank() == 0)
        REQUIRE(std::filesystem::is_directory(dir));

    auto& rt = grace::runtime::get();
    auto const saved = rt.iteration();

    auto shape_file = [&](std::size_t it) {
        return dir / ("horizon_AH.it" + std::to_string(it) + ".h5");
    };

    // Remove any file left by an earlier run of this binary: the assertions
    // below are about existence, and a stale artefact would satisfy them
    // whether or not the code under test does anything.
    if (parallel::mpi_comm_rank() == 0) {
        std::error_code ec;
        std::filesystem::remove(shape_file(1234), ec);
        std::filesystem::remove(shape_file(1236), ec);
        REQUIRE_FALSE(std::filesystem::exists(shape_file(1234)));
    }

    // (B) An iteration the cadence cannot select: shape_output_every is 1000,
    // and 1234 % 1000 != 0. Clearing the latch is what a fresh process looks
    // like -- on a restart the first find lands at whatever iteration the
    // checkpoint left off at, which is exactly this situation.
    mgr.get(i_ah).shape_written_this_run = false;
    rt.set_iteration(1234);
    mgr.find_and_write();

    if (parallel::mpi_comm_rank() == 0) {
        INFO("first find of the process must write regardless of cadence");
        REQUIRE(std::filesystem::exists(shape_file(1234)));
    }

    // ... and the cadence applies from then on: the latch is set, 1236 is not a
    // multiple, so nothing new appears.
    rt.set_iteration(1236);
    mgr.find_and_write();

    if (parallel::mpi_comm_rank() == 0) {
        INFO("cadence must still gate every later find");
        REQUIRE_FALSE(std::filesystem::exists(shape_file(1236)));
    }

    rt.set_iteration(saved);
}

TEST_CASE("Serialization round-trips through the manager", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");

    mgr.find_now(i_ah);
    auto const before = mgr.get(i_ah).surface.coefficients();
    auto const buf    = mgr.get(i_ah).surface.serialize();

    // Perturb, then restore.
    mgr.get(i_ah).surface.set_sphere(9.0);
    REQUIRE(mgr.get(i_ah).surface.deserialize(buf));

    auto const after = mgr.get(i_ah).surface.coefficients();
    REQUIRE(after.size() == before.size());
    for (std::size_t c = 0; c < before.size(); ++c) {
        INFO("coefficient " << c);
        REQUIRE(after[c] == before[c]);
    }

    // A buffer from a different l_max must be refused, not misread: the two
    // configured horizons differ in l_max, so this is a real scenario.
    int const i_far = mgr.index_of("AH_far");
    REQUIRE_FALSE(mgr.get(i_far).surface.deserialize(buf));
}

TEST_CASE("A detector tracking a horizon follows it", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");

    auto const r = mgr.find_now(i_ah);
    REQUIRE(r.found);

    auto& spheres = spherical_surface_manager::get();
    auto const idx = spheres.get_index("tracker");
    REQUIRE(idx >= 0);

    spheres.update(false);

    auto const& det = spheres.get(static_cast<size_t>(idx));
    // radius = tracking_radius_factor * horizon mean radius
    REQUIRE_THAT(det.radius,
                 Catch::Matchers::WithinRel(1.5 * r.mean_radius, 1e-10));
    for (int d = 0; d < 3; ++d) {
        INFO("component " << d);
        REQUIRE_THAT(det.center[d],
                     Catch::Matchers::WithinAbs(r.centroid[d], 1e-10));
    }
}

//---------------------------------------------------------------------------
// Scheduling, life cycle and determinism.
//---------------------------------------------------------------------------

TEST_CASE("Each horizon is searched on its own cadence", "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    auto const& ah  = mgr.get(mgr.index_of("AH"));       // find_every 2
    auto const& far = mgr.get(mgr.index_of("AH_far"));   // find_every 3

    REQUIRE(ah.find_every  == 2);
    REQUIRE(far.find_every == 3);

    for (std::size_t it = 0; it <= 12; ++it) {
        INFO("iteration " << it);
        REQUIRE(mgr.due(ah,  it) == (it % 2 == 0));
        REQUIRE(mgr.due(far, it) == (it % 3 == 0));
    }

    // The cadence must depend on nothing but the iteration counter: the search
    // it gates is collective, so a rank-local answer here would deadlock.
    for (std::size_t it = 0; it <= 6; ++it) {
        int const votes = mgr.due(ah, it) ? 1 : 0;
        int total = 0;
        parallel::mpi_allreduce(&votes, &total, 1, MPI_SUM);
        INFO("iteration " << it);
        REQUIRE(total == votes * parallel::mpi_comm_size());
    }
}

TEST_CASE("A horizon that has ceased to exist is eventually abandoned",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);

    // Find it once, so it counts as having existed. Only a horizon that has
    // *been* found may be given up on; one that has never been found may simply
    // not have formed yet.
    REQUIRE(mgr.find_now(i).found);
    REQUIRE(e.has_existed);

    // Now make every subsequent search fail, the way a horizon that has fallen
    // inside a common one does.
    auto const saved_budget    = e.solver.max_iterations;
    auto const saved_tolerance = e.solver.tolerance;
    auto const saved_failures  = e.stop_after_failures;
    auto const saved_retry     = e.retry_every;
    e.solver.max_iterations = 0;        // no budget to converge in
    e.solver.tolerance      = 1e-15;    // and nothing this grid can reach
    e.stop_after_failures   = 3;
    e.consecutive_failures  = 0;

    for (int k = 1; k <= 3; ++k) {
        REQUIRE_FALSE(mgr.find_now(i).found);
        INFO("failure " << k);
        REQUIRE(e.consecutive_failures == k);
        REQUIRE(e.state == (k < 3 ? horizon_state_t::searching
                                  : horizon_state_t::abandoned));
    }

    // Abandoned is a slow cadence, not a stop. The horizon leaves the normal
    // search rhythm but stays reachable, so a few bad steps through a merger or
    // a regrid cannot lose it for the rest of the run.
    e.retry_every = 4;
    REQUIRE_FALSE(mgr.due(e, 2));    // on the find_every-2 rhythm, but abandoned
    REQUIRE_FALSE(mgr.due(e, 6));
    REQUIRE(mgr.due(e, 4));          // on the retry rhythm
    REQUIRE(mgr.due(e, 8));

    // A failed retry must not keep inflating the failure count -- it is already
    // saturated, and the horizon simply waits for the next one.
    int const failures_before = e.consecutive_failures;
    REQUIRE_FALSE(mgr.find_now(i).found);
    REQUIRE(e.consecutive_failures == failures_before);
    REQUIRE(e.state == horizon_state_t::abandoned);

    // retry_every = 0 is the old behaviour: gone for good.
    e.retry_every = 0;
    for (std::size_t it = 0; it <= 8; ++it) REQUIRE_FALSE(mgr.due(e, it));
    e.retry_every = 4;

    // And a retry that succeeds brings it all the way back.
    e.solver.max_iterations = saved_budget;
    e.solver.tolerance      = saved_tolerance;
    REQUIRE(mgr.find_now(i).found);
    REQUIRE(e.state == horizon_state_t::found);
    REQUIRE(e.consecutive_failures == 0);
    REQUIRE(mgr.due(e, 2));          // back on the normal cadence

    e.solver.max_iterations = saved_budget;
    e.solver.tolerance      = saved_tolerance;
    e.stop_after_failures   = saved_failures;
    e.retry_every           = saved_retry;
    e.state                 = horizon_state_t::searching;
    e.consecutive_failures  = 0;
    e.reseed();
}

TEST_CASE("A common horizon triggers from its parents' last good result",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const ic = mgr.index_of("AH_common");
    REQUIRE(ic >= 0);

    auto& c = mgr.get(ic);
    REQUIRE(c.role == horizon_role_t::common);
    REQUIRE(c.parents.size() == 2);
    REQUIRE(c.state == horizon_state_t::dormant);

    auto& p1 = mgr.get(c.parents[0]);
    auto& p2 = mgr.get(c.parents[1]);

    auto place = [](horizon_entry_t& e, double x, double r) {
        e.last_good = horizon_result_t{};
        e.last_good.found            = true;
        e.last_good.centroid         = { x, 0.0, 0.0 };
        e.last_good.max_radius       = r;
        e.last_good.mean_radius      = r;
        e.last_good.irreducible_mass = r / 2.0;
        e.has_last_good       = true;
        e.last_good_iteration = grace::runtime::get().iteration();
        e.has_existed         = true;
        // The current attempt has failed -- which is the state the individual
        // horizons of a binary are actually in when the common one forms.
        e.last = horizon_result_t{};
    };

    SECTION("well separated parents leave it dormant") {
        place(p1, -6.0, 1.0);
        place(p2,  6.0, 1.0);
        REQUIRE_FALSE(mgr.maybe_trigger_common(ic));
        REQUIRE(c.state == horizon_state_t::dormant);
    }

    SECTION("close parents fire it, and seed a surface enclosing both") {
        place(p1, -1.0, 1.0);
        place(p2,  1.0, 1.0);

        REQUIRE(mgr.maybe_trigger_common(ic));
        REQUIRE(c.state == horizon_state_t::searching);

        // Seeded from the parents even though neither parent's *current*
        // attempt succeeded: `last` is overwritten by failures, `last_good` is
        // not. Requiring the former would lose the common horizon exactly when
        // it forms, since that is when the individual searches start failing.
        auto const shape = c.surface.evaluate();
        double h_min = shape.h[0];
        for (double v : shape.h) h_min = std::min(h_min, v);

        // The guess must lie strictly outside both parents: the expansion is
        // positive there and the Newton solve descends inwards.
        for (auto const* p : { &p1, &p2 }) {
            auto const& pc = p->last_good.centroid;
            auto const& cc = c.surface.centre();
            double d = 0.0;
            for (int k = 0; k < 3; ++k) d += (pc[k]-cc[k]) * (pc[k]-cc[k]);
            INFO("parent " << p->name);
            REQUIRE(std::sqrt(d) + p->last_good.max_radius < h_min);
        }

        c.state = horizon_state_t::dormant;   // leave the fixture as found
    }

    SECTION("a stale parent result cannot fire it") {
        place(p1, -1.0, 1.0);
        place(p2,  1.0, 1.0);
        // parent_staleness_limit is 4 in the test config.
        p1.last_good_iteration = 0;
        p2.last_good_iteration = 0;
        auto& rt = grace::runtime::get();
        auto const saved = rt.iteration();
        rt.set_iteration(saved + 100);

        REQUIRE_FALSE(mgr.maybe_trigger_common(ic));
        REQUIRE(c.state == horizon_state_t::dormant);

        rt.set_iteration(saved);
    }

    p1.has_last_good = false;
    p2.has_last_good = false;
}

TEST_CASE("activation_lapse holds a horizon dormant until the lapse collapses",
          "[horizon_manager]") {
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    REQUIRE(i >= 0);
    auto& e = mgr.get(i);
    REQUIRE(e.role == horizon_role_t::individual);

    auto const saved_state = e.state;
    auto const saved_gate  = e.activation_lapse;

    SECTION("the gate opens below the threshold and stays open") {
        e.activation_lapse = 0.3;
        e.state = horizon_state_t::dormant;

        REQUIRE_FALSE(mgr.maybe_activate_on_lapse(i, 0.5));
        REQUIRE(e.state == horizon_state_t::dormant);
        // Equal is not below: the lapse has to actually cross it.
        REQUIRE_FALSE(mgr.maybe_activate_on_lapse(i, 0.3));
        REQUIRE(e.state == horizon_state_t::dormant);

        REQUIRE(mgr.maybe_activate_on_lapse(i, 0.2));
        REQUIRE(e.state == horizon_state_t::searching);

        // Latched: a lapse that recovers does not put it back to sleep, and a
        // second call is not a second firing.
        REQUIRE_FALSE(mgr.maybe_activate_on_lapse(i, 0.9));
        REQUIRE(e.state == horizon_state_t::searching);
    }

    SECTION("a NaN lapse never opens it") {
        e.activation_lapse = 0.3;
        e.state = horizon_state_t::dormant;
        REQUIRE_FALSE(mgr.maybe_activate_on_lapse(
            i, std::numeric_limits<double>::quiet_NaN()));
        REQUIRE(e.state == horizon_state_t::dormant);
    }

    SECTION("a common horizon is not woken by the lapse") {
        int const ic = mgr.index_of("AH_common");
        REQUIRE(ic >= 0);
        REQUIRE(mgr.get(ic).state == horizon_state_t::dormant);
        REQUIRE_FALSE(mgr.maybe_activate_on_lapse(ic, 0.0));
        REQUIRE(mgr.get(ic).state == horizon_state_t::dormant);
    }

    SECTION("find_and_write reads the grid lapse and searches only once open") {
        auto& rt = grace::runtime::get();
        auto const saved_iter = rt.iteration();
        rt.set_iteration(1000);   // a multiple of every find_every in the config

        // Below any lapse on a Kerr-Schild grid: must stay dormant, unsearched.
        e.activation_lapse = 1e-12;
        e.state = horizon_state_t::dormant;
        e.last  = horizon_result_t{};
        e.last.iterations = -7;   // sentinel: a search would overwrite it
        mgr.find_and_write();
        REQUIRE(e.state == horizon_state_t::dormant);
        REQUIRE(e.last.iterations == -7);

        // Above every lapse: opens on the next scheduled find and searches.
        e.activation_lapse = 2.0;
        mgr.find_and_write();
        REQUIRE(e.state != horizon_state_t::dormant);
        REQUIRE(e.last.iterations != -7);
        REQUIRE(e.last.found);

        rt.set_iteration(saved_iter);
    }

    e.activation_lapse = saved_gate;
    e.state            = saved_state;
}

TEST_CASE("Parent lists are validated, not trusted", "[horizon_manager]") {
    std::vector<std::string> const names{ "A", "B", "C" };
    std::vector<horizon_role_t> const roles{ horizon_role_t::individual,
                                             horizon_role_t::individual,
                                             horizon_role_t::common };
    std::vector<int> out;

    REQUIRE(grace::detail::resolve_parents("X", {"A","B"}, names, roles, out).empty());
    REQUIRE(out == std::vector<int>{0, 1});

    // Wrong count.
    REQUIRE_FALSE(grace::detail::resolve_parents("X", {"A"}, names, roles, out).empty());
    REQUIRE_FALSE(grace::detail::resolve_parents("X", {"A","B","A"}, names, roles, out)
                      .empty());
    // Unknown name.
    REQUIRE_FALSE(grace::detail::resolve_parents("X", {"A","Z"}, names, roles, out).empty());
    // A common horizon may not itself be a parent: chains are not supported.
    REQUIRE_FALSE(grace::detail::resolve_parents("X", {"A","C"}, names, roles, out).empty());
    // Duplicated parent: surfaces_overlap() would compare a surface with
    // itself, where the strict inequality is decided by round-off.
    REQUIRE_FALSE(grace::detail::resolve_parents("X", {"A","A"}, names, roles, out).empty());
}

TEST_CASE("A find is bit-identical on every rank", "[horizon_manager][mpi]") {
    // The geometry samples are assembled by an MPI_SUM over a one-hot ownership
    // pattern, so every rank sums exactly the same terms in the same order and
    // the result is bitwise reproducible. That argument is subtle enough to be
    // worth pinning: without it, ranks could diverge silently and only show up
    // as a checkpoint that does not reproduce.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");

    auto const r = mgr.find_now(i);
    REQUIRE(r.found);

    double vals[6] = { r.area, r.irreducible_mass, r.areal_radius,
                       r.centroid[0], r.centroid[1], r.centroid[2] };
    double root[6];
    for (int k = 0; k < 6; ++k) root[k] = vals[k];
    parallel::mpi_bcast(root, 6, 0);

    for (int k = 0; k < 6; ++k) {
        INFO("quantity " << k << ": rank value " << vals[k]
             << ", rank 0 value " << root[k]);
        REQUIRE(vals[k] == root[k]);   // bitwise, deliberately
    }
}

TEST_CASE("Horizon fluxes are sampled and vanish on static vacuum data",
          "[horizon_manager]") {
    // The end-to-end check on the matter path: two extra collective samples
    // (the auxiliary array for the primitives, the evolved array for the lapse
    // and shift), the reflection folding, and the surface integrals. This ID
    // has an atmosphere at rest and no magnetic field, so every flux has a
    // known answer -- zero -- and a sign error, a missing factor or a botched
    // sample all show up as something that is not zero.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");

    auto const r = mgr.find_now(i);
    REQUIRE(r.found);

    // valid distinguishes "computed and zero" from "never computed", which is
    // the distinction the whole flux block turns on.
    REQUIRE(r.fluxes.valid);

    INFO("mdot " << r.fluxes.mdot << ", edot " << r.fluxes.edot
         << ", ldot " << r.fluxes.ldot << ", phi_B " << r.fluxes.phi_B
         << ", phi_B_signed " << r.fluxes.phi_B_signed);

    REQUIRE_THAT(r.fluxes.mdot, Catch::Matchers::WithinAbs(0.0, 1e-8));
    REQUIRE_THAT(r.fluxes.ldot, Catch::Matchers::WithinAbs(0.0, 1e-8));
    // No B field at all, so both magnetic quantities are identically zero --
    // including the divergence monitor, which must not pick up noise from the
    // interpolation onto the surface.
    REQUIRE_THAT(r.fluxes.phi_B,        Catch::Matchers::WithinAbs(0.0, 1e-12));
    REQUIRE_THAT(r.fluxes.phi_B_signed, Catch::Matchers::WithinAbs(0.0, 1e-12));
    // The EM part of a flux with no magnetic field is identically zero, which
    // also means the matter part carries the whole (zero) total.
    REQUIRE(r.fluxes.edot_em == 0.0);
    REQUIRE(r.fluxes.ldot_em == 0.0);

    // Constraint monitor: on by default, and non-negative by construction --
    // these are L2 norms, so a negative value would mean the quadrature or the
    // area normalisation is wrong.
    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    REQUIRE(r.fluxes.have_constraints);
    REQUIRE(r.fluxes.ham_norm >= 0.0);
    REQUIRE(r.fluxes.mom_norm >= 0.0);
    INFO("ham_norm " << r.fluxes.ham_norm << ", mom_norm " << r.fluxes.mom_norm);
    REQUIRE(std::isfinite(r.fluxes.ham_norm));
    REQUIRE(std::isfinite(r.fluxes.mom_norm));
    // Strictly positive, which is what separates "sampled a real field" from
    // "read a zeroed buffer" -- the realistic failure mode if the variable were
    // never wired up or were filled only on diagnostic-output steps.
    //
    // The magnitude is deliberately not pinned. On this coarse test grid the
    // measured norm is ~0.3 at the horizon of unevolved Kerr-Schild data, which
    // is plausible for a second-derivative quantity at dx = 0.125 with the r = 0
    // singularity inside the domain and no excision -- but "plausible" is not a
    // number a test should assert, and a convergence study is what would
    // establish one.
    REQUIRE(r.fluxes.ham_norm > 0.0);
    #endif

    // And the fluxes must not have disturbed the horizon itself.
    REQUIRE(r.irreducible_mass > 0.0);
}

//---------------------------------------------------------------------------
// Matter excision driven by the located horizons.
//---------------------------------------------------------------------------

TEST_CASE("The excision predicate is a plain sphere test", "[horizon_manager]") {
    excision_params_t ex{};
    ex.n_ex_spheres = 0;

    double const origin[3] = {0.0, 0.0, 0.0};
    // With nothing published, nothing is inside -- which is what makes the
    // horizon criterion safe to enable before any horizon has been found.
    REQUIRE_FALSE(ex.inside_horizon(origin));

    ex.n_ex_spheres = 2;
    ex.ex_sphere[0][0] = 3.0; ex.ex_sphere[0][1] = 0.0;
    ex.ex_sphere[0][2] = 0.0; ex.ex_sphere[0][3] = 1.0;
    ex.ex_sphere[1][0] = -3.0; ex.ex_sphere[1][1] = 0.0;
    ex.ex_sphere[1][2] = 0.0; ex.ex_sphere[1][3] = 0.5;

    double const in1[3]  = { 3.5,  0.0, 0.0};
    double const in2[3]  = {-3.2,  0.0, 0.0};
    double const out[3]  = { 0.0,  0.0, 0.0};
    double const edge[3] = { 4.0,  0.0, 0.0};   // exactly on the surface
    double const just[3] = {-3.6,  0.0, 0.0};   // just outside the smaller one

    REQUIRE(ex.inside_horizon(in1));
    REQUIRE(ex.inside_horizon(in2));
    REQUIRE_FALSE(ex.inside_horizon(out));
    REQUIRE(ex.inside_horizon(edge));         // closed ball
    REQUIRE_FALSE(ex.inside_horizon(just));
}

TEST_CASE("Excision spheres reach the physics only under the horizon criterion",
          "[horizon_manager]") {
    // The store is deliberately neutral ground: the horizon manager pushes and
    // the physics pulls, with neither side depending on the other. What decides
    // whether the spheres are honoured is the grmhd criterion, not their
    // presence -- so a run configured for lapse excision must ignore them even
    // if a horizon manager is publishing.
    set_excision_spheres({ {1.0, 2.0, 3.0, 0.5} });

    auto const ex = get_excision_params();
    bool const horizon_mode =
        get_param<std::string>("grmhd", "excision", "excision_criterion") == "horizon";

    REQUIRE(ex.excise_by_horizon == horizon_mode);
    REQUIRE(ex.n_ex_spheres == (horizon_mode ? 1 : 0));
    if (horizon_mode) {
        REQUIRE(ex.ex_sphere[0][0] == 1.0);
        REQUIRE(ex.ex_sphere[0][3] == 0.5);
    }

    // Overflow is clamped, not overrun: excising a subset is recoverable,
    // walking off the end of the array is not.
    std::vector<std::array<double,4>> many;
    for (int i = 0; i < GRACE_MAX_EXCISION_SPHERES + 4; ++i)
        many.push_back({ double(i), 0.0, 0.0, 1.0 });
    set_excision_spheres(many);
    REQUIRE(get_excision_params().n_ex_spheres
            <= GRACE_MAX_EXCISION_SPHERES);

    clear_excision_spheres();
    REQUIRE(get_excision_params().n_ex_spheres == 0);
}

TEST_CASE("A published excision sphere lies strictly inside its horizon",
          "[horizon_manager]") {
    // The property the whole scheme rests on: nothing excised may lie outside
    // the horizon, or the excision would influence the exterior.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");

    auto const r = mgr.find_now(i);
    REQUIRE(r.found);

    mgr.publish_excision_region();
    auto const ex = get_excision_params();

    if (!ex.excise_by_horizon) {
        // Not configured for horizon excision in this parfile; the publish is
        // then a no-op by design and there is nothing to check.
        REQUIRE(ex.n_ex_spheres == 0);
        return;
    }

    REQUIRE(ex.n_ex_spheres >= 1);

    auto const& e   = mgr.get(i);
    auto const pts  = e.surface.collocation_points();

    // Find the sphere belonging to this horizon by its centre.
    int found = -1;
    for (int s = 0; s < ex.n_ex_spheres; ++s) {
        double d2 = 0.0;
        for (int d = 0; d < 3; ++d) {
            double const dx = ex.ex_sphere[s][d] - r.centroid[d];
            d2 += dx * dx;
        }
        if (std::sqrt(d2) < 1e-12) { found = s; break; }
    }
    REQUIRE(found >= 0);

    double const r_ex = ex.ex_sphere[found][3];
    REQUIRE(r_ex > 0.0);

    // Every point of the surface must be strictly outside the excised ball.
    double worst = std::numeric_limits<double>::infinity();
    for (auto const& x : pts) {
        double d2 = 0.0;
        for (int d = 0; d < 3; ++d) {
            double const dx = x[d] - r.centroid[d];
            d2 += dx * dx;
        }
        worst = std::min(worst, std::sqrt(d2));
    }
    INFO("excision radius " << r_ex << ", closest surface point " << worst);
    REQUIRE(r_ex < worst);

    // And the centroid itself -- the deepest point -- must be excised.
    double const c[3] = { r.centroid[0], r.centroid[1], r.centroid[2] };
    REQUIRE(ex.inside_horizon(c));
}

TEST_CASE("The excision margin shrinks with how far the horizon moved",
          "[horizon_manager]") {
    // The excised region is refreshed only on a find, so between finds it is a
    // stale snapshot. The margin that makes that safe is measured, not assumed:
    // a horizon seen to move must give back exactly that much of its radius.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);

    REQUIRE(mgr.find_now(i).found);
    if (!get_excision_params().excise_by_horizon) return;

    auto const saved_prev     = e.prev_centroid;
    auto const saved_has_prev = e.has_prev_centroid;

    auto radius_with_motion = [&](double step) {
        e.prev_centroid     = e.last.centroid;
        e.prev_centroid[0] -= step;         // "moved by `step` since last find"
        e.has_prev_centroid = (step > 0.0);
        mgr.publish_excision_region();
        auto const ex = get_excision_params();
        return ex.n_ex_spheres >= 1 ? ex.ex_sphere[0][3] : -1.0;
    };

    double const at_rest = radius_with_motion(0.0);
    REQUIRE(at_rest > 0.0);

    double const moving = radius_with_motion(0.1 * at_rest);
    INFO("at rest " << at_rest << ", moving " << moving);
    REQUIRE(moving > 0.0);
    REQUIRE(moving < at_rest);          // gave back the distance travelled

    // A horizon that outran its own margin gets no excision rather than a
    // degenerate or negative sphere -- the one outcome that would be worse
    // than not excising at all.
    REQUIRE(radius_with_motion(10.0 * at_rest) < 0.0);

    e.prev_centroid     = saved_prev;
    e.has_prev_centroid = saved_has_prev;
    mgr.publish_excision_region();
}

TEST_CASE("Origin prediction follows motion but refuses a jump",
          "[horizon_manager]") {
    // Prediction is worth having only when the surface would otherwise start
    // too far from the hole, and it must not chase a discontinuity: a large
    // displacement is a regrid or a bad find, not motion, and following it
    // throws the surface off the horizon entirely.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);

    REQUIRE(mgr.find_now(i).found);
    auto const centre_before = e.surface.centre();
    auto const r_in          = e.last_good.min_radius;
    REQUIRE(r_in > 0.0);

    auto const saved_prev     = e.prev_centroid;
    auto const saved_has_prev = e.has_prev_centroid;

    // A jump, an order of magnitude past the guard: the origin must not move.
    e.prev_centroid     = e.last_good.centroid;
    e.prev_centroid[0] -= 5.0 * r_in;
    e.has_prev_centroid = true;
    mgr.find_now(i);
    for (int d = 0; d < 3; ++d) {
        INFO("component " << d);
        // With prediction off (the default) nothing moves either way, so this
        // holds regardless of the parfile -- what it pins is that a jump is
        // never followed.
        REQUIRE_THAT(e.surface.centre()[d],
                     Catch::Matchers::WithinAbs(centre_before[d], 0.5 * r_in));
    }

    e.prev_centroid     = saved_prev;
    e.has_prev_centroid = saved_has_prev;
    mgr.find_now(i);
}

TEST_CASE("Only a displacement well inside the horizon counts as motion",
          "[horizon_manager]") {
    using grace::detail::is_plausible_motion;
    double const r_in = 2.0;
    REQUIRE(is_plausible_motion({0.3, -0.2, 0.1}, r_in));
    REQUIRE(is_plausible_motion({0.0, 0.0, 0.49 * r_in}, r_in));
    // Half the inscribed radius is where motion ends and a jump begins.
    REQUIRE_FALSE(is_plausible_motion({0.0, 0.51 * r_in, 0.0}, r_in));
    REQUIRE_FALSE(is_plausible_motion({5.0 * r_in, 0.0, 0.0}, r_in));
    // Nothing to follow, and nothing that can be followed.
    REQUIRE_FALSE(is_plausible_motion({0.0, 0.0, 0.0}, r_in));
    REQUIRE_FALSE(is_plausible_motion(
        {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}, r_in));
    REQUIRE_FALSE(is_plausible_motion({0.1, 0.0, 0.0}, 0.0));
}

TEST_CASE("A surface tied to a tracker is carried along with the hole",
          "[horizon_manager]") {
    // Between two finds the hole moves and the stored surface does not, so the
    // search starts off by that distance. A horizon tied to a co_tracker entry
    // has its surface moved first, by as far as that entry has travelled.
    //
    // The hole on this grid stands still, so the motion is staged the other
    // way round: the surface as found is put back by `step`, as if it had been
    // found one interval ago, and so is the position the tracker is remembered
    // at. Carried forward by the tracker's displacement, the surface lands on
    // the horizon again.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);
    REQUIRE(e.co_tracker == "hole");

    REQUIRE(mgr.find_now(i).found);
    REQUIRE(e.has_tracker_at_last_good);
    strahlkoerper_t const found = e.surface;
    auto const tracker_now      = e.tracker_at_last_good;
    double const r_in           = e.last_good.min_radius;

    // 0.27, about a seventh of the horizon radius: well inside the guard, far
    // enough that the search has real work to do from the unmoved surface.
    std::array<double,3> const step{ 0.2, -0.15, 0.1 };
    REQUIRE(grace::detail::is_plausible_motion(step, r_in));

    struct outcome_t { bool predicted; std::array<double,3> shift; horizon_result_t r; };
    auto search_after_the_hole_moved = [&](std::array<double,3> const& moved,
                                           bool tied) {
        e.surface = found;
        auto c = found.centre();
        for (int d = 0; d < 3; ++d) c[d] -= step[d];
        e.surface.set_centre(c);
        e.ever_found        = true;
        e.has_prev_centroid = false;        // leave the centroid history out of it
        e.has_tracker_at_last_good = tied;
        for (int d = 0; d < 3; ++d)
            e.tracker_at_last_good[d] = tracker_now[d] - moved[d];

        outcome_t o{};
        o.predicted = mgr.predicted_displacement(e, o.shift);
        o.r         = mgr.find_now(i);
        return o;
    };

    // Not tied: the search starts where the hole was.
    auto const unmoved = search_after_the_hole_moved(step, false);
    REQUIRE_FALSE(unmoved.predicted);
    REQUIRE(unmoved.r.found);
    REQUIRE(unmoved.r.iterations >= 1);

    // Tied: the surface is moved by what the tracker reports, and the search
    // starts on the horizon it was found on.
    auto const carried = search_after_the_hole_moved(step, true);
    REQUIRE(carried.predicted);
    for (int d = 0; d < 3; ++d)
        REQUIRE_THAT(carried.shift[d], Catch::Matchers::WithinAbs(step[d], 1e-14));
    REQUIRE(carried.r.found);
    INFO("iterations: " << unmoved.r.iterations << " from the unmoved surface, "
         << carried.r.iterations << " from the carried one");
    REQUIRE(carried.r.iterations < unmoved.r.iterations);
    for (int d = 0; d < 3; ++d)
        REQUIRE_THAT(carried.r.centroid[d],
                     Catch::Matchers::WithinAbs(unmoved.r.centroid[d], 0.05));

    // A tracker that reports a jump is not followed: the search starts from
    // the surface where it was, exactly as if the horizon were not tied.
    auto const jumped = search_after_the_hole_moved({5.0 * r_in, 0.0, 0.0}, true);
    REQUIRE_FALSE(jumped.predicted);
    REQUIRE(jumped.r.found);
    REQUIRE(jumped.r.iterations == unmoved.r.iterations);

    // The reference is taken again at every successful find.
    REQUIRE(e.has_tracker_at_last_good);
    for (int d = 0; d < 3; ++d)
        REQUIRE(e.tracker_at_last_good[d] == tracker_now[d]);

    e.surface = found;
}

TEST_CASE("last_good round-trips through its serialization",
          "[horizon_manager]") {
    // What the common-horizon trigger and the excision margin read back after a
    // restart. Checked here rather than only through HDF5 so a missing field is
    // caught without standing up a checkpoint.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);

    REQUIRE(mgr.find_now(i).found);
    e.prev_centroid     = { 1.5, -2.5, 3.5 };
    e.has_prev_centroid = true;
    e.tracker_at_last_good     = { 0.25, -0.75, 1.25 };
    e.has_tracker_at_last_good = true;

    auto const buf    = mgr.serialize_last_good(i);
    auto const good   = e.last_good;
    auto const iter   = e.last_good_iteration;

    // Scribble, then restore.
    e.has_last_good     = false;
    e.has_prev_centroid = false;
    e.last_good         = horizon_result_t{};
    e.prev_centroid     = {};
    e.has_tracker_at_last_good = false;
    e.tracker_at_last_good     = {};

    mgr.deserialize_last_good(i, buf);

    REQUIRE(e.has_last_good);
    REQUIRE(e.last_good_iteration == iter);
    REQUIRE(e.has_prev_centroid);
    REQUIRE(e.prev_centroid[0] == 1.5);
    REQUIRE(e.prev_centroid[2] == 3.5);
    REQUIRE(e.has_tracker_at_last_good);
    REQUIRE(e.tracker_at_last_good[0] == 0.25);
    REQUIRE(e.tracker_at_last_good[1] == -0.75);
    REQUIRE(e.tracker_at_last_good[2] == 1.25);
    for (int d = 0; d < 3; ++d) REQUIRE(e.last_good.centroid[d] == good.centroid[d]);
    REQUIRE(e.last_good.min_radius       == good.min_radius);
    REQUIRE(e.last_good.max_radius       == good.max_radius);
    REQUIRE(e.last_good.irreducible_mass == good.irreducible_mass);

    // A record written before a field existed must load with it defaulted, not
    // abort: that is the whole reason the read is length-tolerant.
    std::vector<double> const truncated(buf.begin(), buf.begin() + 9);
    mgr.deserialize_last_good(i, truncated);
    REQUIRE(e.has_last_good);
    REQUIRE_FALSE(e.has_prev_centroid);
    REQUIRE_FALSE(e.has_tracker_at_last_good);

    // Leave the horizon as a find leaves it, for the cases that follow.
    REQUIRE(mgr.find_now(i).found);
}

TEST_CASE("A restart puts back what the last find left for the steps after it",
          "[horizon_manager]") {
    // Between two finds the matter diagnostics, a tracking detector and the
    // excision read `last` and the published spheres. A checkpoint carries
    // neither, so after a restart they are rebuilt from what it does carry.
    auto& mgr = horizon_manager::get();
    int const i = mgr.index_of("AH");
    auto& e = mgr.get(i);

    REQUIRE(mgr.find_now(i).found);
    mgr.publish_excision_region();
    auto const centroid = e.last.centroid;
    auto const mean_r   = e.last.mean_radius;
    auto const before   = get_excision_params();

    // The state right after the horizons were read back.
    auto wipe = [&]() {
        auto const lg = mgr.serialize_last_good(i);
        e.last = horizon_result_t{};
        clear_excision_spheres();
        mgr.deserialize_last_good(i, lg);
    };

    wipe();
    REQUIRE_FALSE(e.last.found);
    mgr.resume_after_restore();

    REQUIRE(e.last.found);
    for (int d = 0; d < 3; ++d) REQUIRE(e.last.centroid[d] == centroid[d]);
    REQUIRE(e.last.mean_radius == mean_r);

    // The same spheres the find published, bit for bit: they are computed from
    // the surface, the centroid and the previous centroid, all restored.
    auto const after = get_excision_params();
    REQUIRE(after.n_ex_spheres == before.n_ex_spheres);
    for (int s = 0; s < before.n_ex_spheres; ++s)
        for (int d = 0; d < 4; ++d) {
            INFO("sphere " << s << ", entry " << d);
            REQUIRE(after.ex_sphere[s][d] == before.ex_sphere[s][d]);
        }

    // A horizon whose last search failed was not there at the checkpoint, and
    // must not come back as found because an older find once succeeded.
    wipe();
    e.ever_found = false;
    mgr.resume_after_restore();
    REQUIRE_FALSE(e.last.found);
    REQUIRE(get_excision_params().n_ex_spheres < std::max(before.n_ex_spheres, 1));
    e.ever_found = true;

    // The flux history is refused unless it fits this horizon's points.
    REQUIRE(mgr.find_now(i).found);
    REQUIRE(e.has_flux_prev);
    auto const history = mgr.serialize_flux_history(i);
    REQUIRE(history.size() == 2 + 3 * e.flux_prev_points.size());
    mgr.deserialize_flux_history(i, std::vector<double>(history.begin(), history.end() - 3));
    REQUIRE_FALSE(e.has_flux_prev);
    mgr.deserialize_flux_history(i, history);
    REQUIRE(e.has_flux_prev);

    // Leave the horizon as a find leaves it, for the cases that follow.
    REQUIRE(mgr.find_now(i).found);
    mgr.publish_excision_region();
}

TEST_CASE("The horizon is found with every per-point field retained",
          "[horizon_manager]") {
    // The shape output is only as good as what the solve keeps. These are all
    // computed during the find and were previously discarded.
    auto& mgr = horizon_manager::get();
    auto const r = mgr.find_now(mgr.index_of("AH"));
    REQUIRE(r.found);

    auto const np = static_cast<std::size_t>(mgr.get(mgr.index_of("AH")).surface.n_points());
    REQUIRE(r.fields.h.size()         == np);
    REQUIRE(r.fields.expansion.size() == np);

    // The curvature set comes from the Hessian path, exactly like the
    // quasi-local measures; if those ran, so did these.
    if (r.spin_akv.J != 0.0 || !r.fields.ricci_scalar.empty()) {
        REQUIRE(r.fields.ricci_scalar.size()    == np);
        REQUIRE(r.fields.gauss_curvature.size() == np);
        REQUIRE(r.fields.shear2.size()          == np);
        REQUIRE(r.fields.sqrt_q.size()          == np);
        REQUIRE(r.fields.zeta.size()            == np);
    }

    // The residual reported is the maximum of the field retained.
    double worst = 0.0;
    for (double v : r.fields.expansion) worst = std::max(worst, std::abs(v));
    REQUIRE_THAT(worst, Catch::Matchers::WithinRel(r.residual, 1e-12));
}

//---------------------------------------------------------------------------
// Volume integrals of bound and unbound mass, outside the located horizon.
//---------------------------------------------------------------------------

TEST_CASE("Bound and unbound mass are integrated outside the horizon",
          "[horizon_manager][bound_mass]") {
    // The whole path on a real grid, refinement and all, with a horizon the
    // finder has located: the density threshold, the horizon interior, the two
    // criteria, the sum over ranks.
    //
    // The matter is laid out so that every cell has a known fate:
    //
    //   x > 4            below the density threshold: counted nowhere
    //   z > 0, r > 2.5   on outgoing geodesics of energy 1.2: unbound either way
    //   everything else  at rest in the grid, so u_t = -alpha: bound on a
    //                    geodesic; and of that,
    //     y > 0          hot, h = 3: unbound by Bernoulli (h alpha > 1 here)
    //     y < 0          cold: bound either way
    //
    // The conserved density is set to the same value everywhere, so each mass
    // is that value times a volume of cells, which is summed independently
    // below from the same layout and from the surface's own spectral radius
    // rather than the table the kernel interpolates.
    //
    // The conserved momentum density is set to a rotation about the z axis on
    // top of a uniform drift, so the linear and the angular momentum of each
    // class have all three components and are summed the same way. So is the
    // angular momentum about a point that is not the origin, which the code
    // gets from the other two.
    //
    // The Bernoulli threshold is the enthalpy of cold, dilute matter of the
    // cell's electron fraction. First it is 1 everywhere, as for an ideal gas;
    // then it is taken from a table in Y_e, with the electron fraction set to
    //
    //   x < 0   Y_e = 0.2, between two nodes of the table: h_inf = 2
    //   x > 0   Y_e = 0.4, on a node:                      h_inf = 4
    //
    // so that only the hot matter in x < 0 (h = 3 at rest, 3.6 in the outflow)
    // remains unbound; the cold outflow, which a geodesic lets go, does not.
    //
    // Last, the same integrals inside spheres about the origin: one that cuts
    // through the refined box, the start of the outflow and the coarser cells
    // around the box, one through the coarse grid and the tenuous part, and
    // one that holds the whole grid. No cell centre lies on any of them, so
    // which cells are inside does not hang on the last bit.
    auto& mgr = horizon_manager::get();
    int const i_ah = mgr.index_of("AH");
    REQUIRE(mgr.find_now(i_ah).found);
    auto const& surface = mgr.get(i_ah).surface;

    double const D0 = 2.0, rho_threshold = 1e-12, E = 1.2;

    grid_fields_t fields;
    auto& dx  = grace::variable_list::get().getspacings();
    auto h_dx = Kokkos::create_mirror_view(dx);
    Kokkos::deep_copy(h_dx, dx);

    long nx, ny, nz;
    std::tie(nx, ny, nz) = grace::amr::get_quadrant_extents();
    std::size_t const nq = grace::amr::get_local_num_quadrants();
    int const ngz = grace::amr::get_n_ghosts();

    auto& coord_system = grace::coordinate_system::get();
    kerr_schild_hole_t const bh = make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0});

    enum { BOUND_GEO = 0, UNBOUND_GEO, BOUND_BERN, UNBOUND_BERN, IN_HORIZON, ABOVE_THRESHOLD, TOTAL, N_SUMS };
    // mass, J, P and J about `centre` of each class; and the sums of |dJ| and
    // |dP| as scales.
    enum { N_EXPECTED = 10 };
    double expected_loc[N_SUMS][N_EXPECTED] = {};
    double scale_loc[2] = {0.0, 0.0};
    double const drift[3] = {0.3, -0.2, 0.5}, omega = 0.7;
    std::array<double,3> const centre{1.5, -0.7, 0.4};
    // Bernoulli-bound and -unbound mass with the threshold that depends on Y_e.
    double expected_ye_loc[2] = {0.0, 0.0};
    // Every sum again for the cells inside each radius.
    enum { N_RADII = 3 };
    double const radii[N_RADII] = {3.0, 5.5, 20.0};
    static double expected_in_loc[N_RADII][N_SUMS][N_EXPECTED];
    for (auto& sphere : expected_in_loc) for (auto& cls : sphere) for (double& v : cls) v = 0.0;

    for (std::size_t q = 0; q < nq; ++q)
    for (std::size_t k = ngz; k < static_cast<std::size_t>(nz + ngz); ++k)
    for (std::size_t j = ngz; j < static_cast<std::size_t>(ny + ngz); ++j)
    for (std::size_t i = ngz; i < static_cast<std::size_t>(nx + ngz); ++i) {
        auto const xyz = coord_system.get_physical_coordinates({i, j, k}, q, true);
        double const x[3] = { xyz[0], xyz[1], xyz[2] };
        double const r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);

        bool const tenuous = x[0] > 4.0;
        bool const hot     = x[1] > 0.0;
        bool const outflow = x[2] > 0.0 && r > 2.5;

        std::array<double,3> z{0.0, 0.0, 0.0};
        if (outflow) z = radial_geodesic(bh, {x[0], x[1], x[2]}, E, +1.0).z;

        fields.aux(i, j, k, RHO_,   q) = tenuous ? 1e-15 : 1e-3;
        fields.aux(i, j, k, EPS_,   q) = hot ? 2.0 : 0.0;
        fields.aux(i, j, k, PRESS_, q) = 0.0;
        fields.aux(i, j, k, YE_,    q) = x[0] < 0.0 ? 0.2 : 0.4;
        fields.aux(i, j, k, ZVECX_, q) = z[0];
        fields.aux(i, j, k, ZVECY_, q) = z[1];
        fields.aux(i, j, k, ZVECZ_, q) = z[2];
        fields.state(i, j, k, DENS_, q) = D0;

        double const S[3] = { drift[0] - omega * x[1], drift[1] + omega * x[0], drift[2] };
        fields.state(i, j, k, SX_, q) = S[0];
        fields.state(i, j, k, SY_, q) = S[1];
        fields.state(i, j, k, SZ_, q) = S[2];

        double const dV = h_dx(0, q) * h_dx(1, q) * h_dx(2, q);
        double const y[3] = { x[0] - centre[0], x[1] - centre[1], x[2] - centre[2] };
        double const d[N_EXPECTED] = { D0 * dV,
                                       (x[1] * S[2] - x[2] * S[1]) * dV,
                                       (x[2] * S[0] - x[0] * S[2]) * dV,
                                       (x[0] * S[1] - x[1] * S[0]) * dV,
                                       S[0] * dV, S[1] * dV, S[2] * dV,
                                       (y[1] * S[2] - y[2] * S[1]) * dV,
                                       (y[2] * S[0] - y[0] * S[2]) * dV,
                                       (y[0] * S[1] - y[1] * S[0]) * dV };
        double const r2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
        auto add = [&](int c) {
            for (int n = 0; n < N_EXPECTED; ++n) expected_loc[c][n] += d[n];
            for (int s = 0; s < N_RADII; ++s)
                if (!(r2 > radii[s] * radii[s]))
                    for (int n = 0; n < N_EXPECTED; ++n) expected_in_loc[s][c][n] += d[n];
        };
        scale_loc[0] += std::fabs(d[1]) + std::fabs(d[2]) + std::fabs(d[3]);
        scale_loc[1] += std::fabs(d[4]) + std::fabs(d[5]) + std::fabs(d[6]);

        add(TOTAL);
        if (tenuous) continue;
        add(ABOVE_THRESHOLD);

        if (point_is_inside(surface, {x[0], x[1], x[2]})) {
            add(IN_HORIZON);
            continue;
        }
        add(outflow        ? UNBOUND_GEO  : BOUND_GEO );
        add(outflow || hot ? UNBOUND_BERN : BOUND_BERN);
        expected_ye_loc[(hot && x[0] < 0.0) ? 1 : 0] += d[0];
    }
    fields.upload();

    double expected_all[N_SUMS][N_EXPECTED], scale[2];
    parallel::mpi_allreduce(&expected_loc[0][0], &expected_all[0][0],
                            static_cast<int>(N_SUMS) * static_cast<int>(N_EXPECTED), sc_MPI_SUM);
    parallel::mpi_allreduce(scale_loc, scale, 2, sc_MPI_SUM);
    double const j_scale = scale[0], p_scale = scale[1];
    double expected[N_SUMS];
    for (int c = 0; c < N_SUMS; ++c) expected[c] = expected_all[c][0];

    double expected_ye[2];
    parallel::mpi_allreduce(expected_ye_loc, expected_ye, 2, sc_MPI_SUM);

    // h_inf = 1 whatever the composition, which is also what the equation of
    // state of this test has.
    enthalpy_at_infinity_device_t const h_one{};
    REQUIRE(grace::eos::get().enthalpy_at_infinity(0.2) == 1.0);
    REQUIRE(on_device(grace::eos::get().enthalpy_at_infinity())(0.4) == 1.0);

    auto const all     = integrate_matter(rho_threshold, h_one, interiors_of_found_horizons());
    auto const no_hole = integrate_matter(rho_threshold, h_one, make_horizon_interiors({})).mass;
    auto const& m      = all.mass;

    // h_inf on the nodes Y_e = 0.1, 0.4, 0.7.
    enthalpy_at_infinity_t table;
    table.h       = {1.0, 4.0, 7.0};
    table.yp0     = 0.1;
    table.inv_dyp = 1.0 / 0.3;
    auto const with_ye = integrate_matter(rho_threshold, on_device(table),
                                          interiors_of_found_horizons()).mass;

    INFO("bound_geo "    << m.bound_geo    << " (expected " << expected[BOUND_GEO]    << ")");
    INFO("unbound_geo "  << m.unbound_geo  << " (expected " << expected[UNBOUND_GEO]  << ")");
    INFO("bound_bern "   << m.bound_bern   << " (expected " << expected[BOUND_BERN]   << ")");
    INFO("unbound_bern " << m.unbound_bern << " (expected " << expected[UNBOUND_BERN] << ")");
    INFO("in_horizon "   << m.in_horizon   << " (expected " << expected[IN_HORIZON]   << ")");

    // Every class is populated, so none of the comparisons is 0 == 0.
    for (double v : { expected[BOUND_GEO], expected[UNBOUND_GEO], expected[BOUND_BERN],
                      expected[UNBOUND_BERN], expected[IN_HORIZON] })
        REQUIRE(v > 0.0);

    // The table the kernel interpolates and the spectral radius used above can
    // disagree about a cell whose centre is within ~1e-5 of the surface, so
    // the horizon-dependent sums are compared to a part in a thousand; a
    // misplaced or missing interior would be off by far more.
    REQUIRE_THAT(m.in_horizon,   Catch::Matchers::WithinRel(expected[IN_HORIZON],   1e-3));
    REQUIRE_THAT(m.bound_geo,    Catch::Matchers::WithinRel(expected[BOUND_GEO],    1e-3));
    REQUIRE_THAT(m.bound_bern,   Catch::Matchers::WithinRel(expected[BOUND_BERN],   1e-3));
    REQUIRE_THAT(m.unbound_bern, Catch::Matchers::WithinRel(expected[UNBOUND_BERN], 1e-3));
    // The outflow starts at r = 2.5, clear of the horizon: exact.
    REQUIRE_THAT(m.unbound_geo,  Catch::Matchers::WithinRel(expected[UNBOUND_GEO],  1e-12));

    // The two totals that come out of the same sweep: the mass above the
    // threshold, and all of it -- the tenuous quarter of the grid included.
    REQUIRE_THAT(m.above_threshold, Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD], 1e-12));
    REQUIRE_THAT(m.total, Catch::Matchers::WithinRel(expected[TOTAL], 1e-12));
    REQUIRE_THAT(expected[TOTAL], Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD] * 4.0 / 3.0, 1e-12));

    // Nothing above the threshold is lost or counted twice, by either criterion.
    REQUIRE_THAT(m.bound_geo  + m.unbound_geo  + m.in_horizon,
                 Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD], 1e-12));
    REQUIRE_THAT(m.bound_bern + m.unbound_bern + m.in_horizon,
                 Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD], 1e-12));

    // The interior is the horizon's: a sphere of radius 2M, as well as this
    // grid resolves it.
    REQUIRE_THAT(m.in_horizon, Catch::Matchers::WithinRel(D0 * 4.0 / 3.0 * M_PI * 8.0, 0.15));

    // The angular momentum about the origin, the linear momentum and the
    // angular momentum about `centre` of each class, all three components.
    // The classes whose boundary is the horizon may differ by a cell there,
    // as above; the others are exact.
    double const lever = 1.0 + std::sqrt(centre[0]*centre[0] + centre[1]*centre[1] + centre[2]*centre[2]);
    auto vectors_are = [&](matter_integrals_t const& found, double const (*expect)[N_EXPECTED]) {
        auto const about = angular_momentum_about(centre, found.J, found.P);
        struct vector_t { char const* name; matter_vector_t const* v; int first; double exact, at_horizon; };
        for (auto const& q : { vector_t{"J",            &found.J, 1, 1e-11 * j_scale,                     0.05},
                               vector_t{"P",            &found.P, 4, 1e-11 * p_scale,                     0.05},
                               vector_t{"J about centre", &about, 7, 1e-11 * (j_scale + lever * p_scale), 0.05 * lever} }) {
            struct class_t { char const* name; std::array<double,3> matter_vector_t::* member; int c; bool at_horizon; };
            for (auto const& cls : { class_t{"bound_geo",       &matter_vector_t::bound_geo,       BOUND_GEO,       true},
                                     class_t{"unbound_geo",     &matter_vector_t::unbound_geo,     UNBOUND_GEO,     false},
                                     class_t{"bound_bern",      &matter_vector_t::bound_bern,      BOUND_BERN,      true},
                                     class_t{"unbound_bern",    &matter_vector_t::unbound_bern,    UNBOUND_BERN,    true},
                                     class_t{"in_horizon",      &matter_vector_t::in_horizon,      IN_HORIZON,      true},
                                     class_t{"above_threshold", &matter_vector_t::above_threshold, ABOVE_THRESHOLD, false},
                                     class_t{"total",           &matter_vector_t::total,           TOTAL,           false} }) {
                for (int a = 0; a < 3; ++a) {
                    double const value = (q.v->*cls.member)[a];
                    INFO(q.name << " of " << cls.name << ", component " << a << ": " << value
                         << " (expected " << expect[cls.c][q.first + a] << ")");
                    REQUIRE_THAT(value, Catch::Matchers::WithinAbs(
                        expect[cls.c][q.first + a], cls.at_horizon ? q.at_horizon : q.exact));
                }
            }
        }
    };
    vectors_are(all, expected_all);
    auto const about = angular_momentum_about(centre, all.J, all.P);
    // A change of centre that did nothing would not have passed: the two
    // angular momenta of the matter as a whole are far apart.
    for (int a = 0; a < 3; ++a)
        REQUIRE(std::fabs(about.total[a] - all.J.total[a]) > 1.0);
    // The momentum along z is all drift: the drift times the volume.
    REQUIRE_THAT(all.P.total[2], Catch::Matchers::WithinRel(drift[2] * expected[TOTAL] / D0, 1e-12));
    // The rotation shows up about z, and only there for the matter as a whole:
    // J_z = omega * integral of (x^2 + y^2), which nothing cancels. The drift
    // contributes through the part of the grid that is cut off at x = 4.
    REQUIRE(all.J.total[2] > 0.1 * j_scale);
    REQUIRE(std::fabs(all.J.in_horizon[2]) > 1.0);

    // The threshold that depends on the composition: the geodesic split and
    // the totals do not notice it, the Bernoulli split does.
    INFO("with h_inf(Y_e): bound_bern " << with_ye.bound_bern << " (expected " << expected_ye[0]
         << "), unbound_bern " << with_ye.unbound_bern << " (expected " << expected_ye[1] << ")");
    REQUIRE(with_ye.bound_geo   == m.bound_geo);
    REQUIRE(with_ye.unbound_geo == m.unbound_geo);
    REQUIRE(with_ye.in_horizon  == m.in_horizon);
    REQUIRE(expected_ye[1] > 0.0);
    REQUIRE(expected_ye[1] < 0.6 * expected[UNBOUND_BERN]);
    REQUIRE_THAT(with_ye.unbound_bern, Catch::Matchers::WithinRel(expected_ye[1], 1e-3));
    REQUIRE_THAT(with_ye.bound_bern,   Catch::Matchers::WithinRel(expected_ye[0], 1e-3));
    REQUIRE_THAT(with_ye.bound_bern + with_ye.unbound_bern + with_ye.in_horizon,
                 Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD], 1e-12));
    // Matter a geodesic lets go but the Bernoulli test now keeps: the cold outflow.
    REQUIRE(with_ye.unbound_bern < m.unbound_geo);

    // With no horizon to leave out, what was inside it is classified like the
    // rest -- here as bound, being at rest -- and nothing is reported inside.
    REQUIRE(no_hole.in_horizon == 0.0);
    REQUIRE_THAT(no_hole.bound_geo + no_hole.unbound_geo,
                 Catch::Matchers::WithinRel(expected[ABOVE_THRESHOLD], 1e-12));
    REQUIRE_THAT(no_hole.unbound_geo, Catch::Matchers::WithinRel(expected[UNBOUND_GEO], 1e-12));

    // Inside a radius: every mass and every vector of every class against the
    // sums over the cells whose centre is inside. The horizon is within all
    // three spheres, so the classes that end at it carry the same few cells
    // of doubt as on the whole grid, now as an absolute amount.
    static double expected_in[N_RADII][N_SUMS][N_EXPECTED];
    parallel::mpi_allreduce(&expected_in_loc[0][0][0], &expected_in[0][0][0],
                            static_cast<int>(N_RADII) * static_cast<int>(N_SUMS)
                            * static_cast<int>(N_EXPECTED), sc_MPI_SUM);
    double const at_horizon = 1e-3 * expected[IN_HORIZON];
    double mass_inside[N_RADII];
    for (int s = 0; s < N_RADII; ++s) {
        auto const in = integrate_matter(rho_threshold, h_one, interiors_of_found_horizons(), radii[s]);
        auto const& e = expected_in[s];
        INFO("inside radius " << radii[s] << ": total " << in.mass.total << " (expected " << e[TOTAL][0]
             << "), bound_geo " << in.mass.bound_geo << " (expected " << e[BOUND_GEO][0] << ")");
        REQUIRE_THAT(in.mass.total,           Catch::Matchers::WithinRel(e[TOTAL][0],           1e-12));
        REQUIRE_THAT(in.mass.above_threshold, Catch::Matchers::WithinRel(e[ABOVE_THRESHOLD][0], 1e-12));
        REQUIRE_THAT(in.mass.unbound_geo,     Catch::Matchers::WithinRel(e[UNBOUND_GEO][0],     1e-12));
        REQUIRE_THAT(in.mass.in_horizon,   Catch::Matchers::WithinAbs(e[IN_HORIZON][0],   at_horizon));
        REQUIRE_THAT(in.mass.bound_geo,    Catch::Matchers::WithinAbs(e[BOUND_GEO][0],    at_horizon));
        REQUIRE_THAT(in.mass.bound_bern,   Catch::Matchers::WithinAbs(e[BOUND_BERN][0],   at_horizon));
        REQUIRE_THAT(in.mass.unbound_bern, Catch::Matchers::WithinAbs(e[UNBOUND_BERN][0], at_horizon));
        REQUIRE_THAT(in.mass.bound_geo + in.mass.unbound_geo + in.mass.in_horizon,
                     Catch::Matchers::WithinRel(in.mass.above_threshold, 1e-12));
        vectors_are(in, e);
        mass_inside[s] = in.mass.total;

        if (s + 1 == N_RADII) {
            // The grid ends at 8 along each axis, its corners at 13.9: this
            // sphere leaves nothing out, and gives the integrals of the whole
            // grid.
            REQUIRE_THAT(in.mass.total,        Catch::Matchers::WithinRel(m.total,        1e-12));
            REQUIRE_THAT(in.mass.bound_bern,   Catch::Matchers::WithinRel(m.bound_bern,   1e-12));
            REQUIRE_THAT(in.mass.unbound_bern, Catch::Matchers::WithinRel(m.unbound_bern, 1e-12));
            for (int a = 0; a < 3; ++a) {
                REQUIRE_THAT(in.J.total[a], Catch::Matchers::WithinAbs(all.J.total[a], 1e-11 * j_scale));
                REQUIRE_THAT(in.P.total[a], Catch::Matchers::WithinAbs(all.P.total[a], 1e-11 * p_scale));
            }
        }
    }
    // The density is uniform, so the mass inside a sphere is the density times
    // its volume, as well as cells make a sphere: the first one lies within
    // the grid, and passes through cells of three sizes.
    REQUIRE_THAT(mass_inside[0], Catch::Matchers::WithinRel(D0 * 4.0 / 3.0 * M_PI * 27.0, 0.05));
    // Each sphere holds the one before, and none but the last holds everything.
    REQUIRE(mass_inside[0] < mass_inside[1]);
    REQUIRE(mass_inside[1] < mass_inside[2]);
    // The second reaches the tenuous part of the grid, x > 4, which the first
    // does not: only there do the mass above the threshold and all of it differ.
    REQUIRE(expected_in[0][TOTAL][0] == expected_in[0][ABOVE_THRESHOLD][0]);
    REQUIRE(expected_in[1][TOTAL][0] > 1.01 * expected_in[1][ABOVE_THRESHOLD][0]);
    // A sphere that holds no cell centre holds nothing.
    auto const none = integrate_matter(rho_threshold, h_one, interiors_of_found_horizons(), 0.01);
    REQUIRE(none.mass.total == 0.0);
    REQUIRE(none.mass.in_horizon == 0.0);
    for (int a = 0; a < 3; ++a) REQUIRE(none.J.total[a] == 0.0);
}

//---------------------------------------------------------------------------
// The coordinate-sphere diagnostics (bh_diagnostics), end to end.
//---------------------------------------------------------------------------

TEST_CASE("bh_diagnostics recovers the rates of dust falling into the hole",
          "[horizon_manager][bh_diagnostics]") {
    // The pointwise algebra is checked against this same exact flow in
    // test_horizon_fluxes.cpp. This is the rest of the path: the fields are
    // put on the grid, interpolated onto a real detector, and handed to
    // bh_diagnostics the way the output routine does it.
    //
    // Dust falling radially from rest at infinity into the Schwarzschild hole
    // of this grid, in the grid's Kerr-Schild coordinates, with a monopole
    // field: through any sphere about the hole
    //     Mdot = 1,  Edot = -1,  Ldot = 0,  Phi = 2 pi C.
    // The detector sits at 1.5 horizon radii, where the lapse is 0.77, the
    // Lorentz factor 1.06 and the shift 0.4: a four-velocity built without the
    // Lorentz factor is off by 4% there, and a comoving field mis-scaled by the
    // lapse changes Phi by a quarter.
    auto& mgr = horizon_manager::get();
    REQUIRE(mgr.find_now(mgr.index_of("AH")).found);

    auto& spheres = spherical_surface_manager::get();
    auto const idx = spheres.get_index("tracker");
    REQUIRE(idx >= 0);
    spheres.update(false);
    auto const& det = spheres.get(static_cast<size_t>(idx));

    double const mdot = 1.0, C = 0.3;

    grid_fields_t fields;

    long nx, ny, nz;
    std::tie(nx, ny, nz) = grace::amr::get_quadrant_extents();
    std::size_t const nq = grace::amr::get_local_num_quadrants();
    int const ngz = grace::amr::get_n_ghosts();

    auto& coord_system = grace::coordinate_system::get();
    kerr_schild_hole_t const bh = make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0});

    // Ghost zones included: the interpolation stencil reaches into them.
    for (std::size_t q = 0; q < nq; ++q)
    for (std::size_t k = 0; k < static_cast<std::size_t>(nz + 2 * ngz); ++k)
    for (std::size_t j = 0; j < static_cast<std::size_t>(ny + 2 * ngz); ++j)
    for (std::size_t i = 0; i < static_cast<std::size_t>(nx + 2 * ngz); ++i) {
        auto const xyz = coord_system.get_physical_coordinates({i, j, k}, q, true);
        auto const prims = dust_infall_at(bh, {xyz[0], xyz[1], xyz[2]}, mdot, C).prims;

        fields.aux(i, j, k, RHO_,   q) = prims.rho;
        fields.aux(i, j, k, EPS_,   q) = prims.eps;
        fields.aux(i, j, k, PRESS_, q) = prims.press;
        fields.aux(i, j, k, ZVECX_, q) = prims.z[0];
        fields.aux(i, j, k, ZVECY_, q) = prims.z[1];
        fields.aux(i, j, k, ZVECZ_, q) = prims.z[2];
        fields.aux(i, j, k, BX_,    q) = prims.B[0];
        fields.aux(i, j, k, BY_,    q) = prims.B[1];
        fields.aux(i, j, k, BZ_,    q) = prims.B[2];
    }
    fields.upload();

    // The index lists are the diagnostic's own.
    struct probe_t : bh_diagnostics {
        using bh_diagnostics::var_interp_idx;
        using bh_diagnostics::aux_interp_idx;
    } diag;

    Kokkos::View<double**, grace::default_space> ivals("interp_vars", 0, 0);
    Kokkos::View<double**, grace::default_space> ivals_aux("interp_aux", 0, 0);
    interpolate_on_sphere(det, diag.var_interp_idx, diag.aux_interp_idx, ivals, ivals_aux);
    auto const local = diag.compute_local_fluxes(ivals, ivals_aux, det);

    std::array<double, bh_diagnostics::n_fluxes> flux{};
    parallel::mpi_allreduce(local.data(), flux.data(),
                            static_cast<int>(bh_diagnostics::n_fluxes), sc_MPI_SUM);

    INFO("detector radius " << det.radius << ": Mdot " << flux[bh_diagnostics::MDOT]
         << ", Edot " << flux[bh_diagnostics::EDOT] << ", Ldot " << flux[bh_diagnostics::LDOT]
         << ", Phi " << flux[bh_diagnostics::PHI] << " (exact " << 2.0 * M_PI * C << ")");

    // What is left is the interpolation of fields that vary as r^-3/2 and r^-2
    // from a grid of spacing 0.125 to 0.5 onto a sphere of radius 3: about
    // 1e-5 here. The upstream algebra gave 0.963, -0.943 and 0.77 x 2 pi C.
    REQUIRE_THAT(flux[bh_diagnostics::MDOT], Catch::Matchers::WithinRel( mdot, 1e-3));
    REQUIRE_THAT(flux[bh_diagnostics::EDOT], Catch::Matchers::WithinRel(-mdot, 1e-3));
    REQUIRE_THAT(flux[bh_diagnostics::PHI],  Catch::Matchers::WithinRel(2.0 * M_PI * C, 1e-3));
    REQUIRE_THAT(flux[bh_diagnostics::LDOT], Catch::Matchers::WithinAbs(0.0, 1e-8));
}

TEST_CASE("outflows splits the mass flux through a sphere into bound and unbound",
          "[horizon_manager][outflows]") {
    // The outflow diagnostic end to end, as bh_diagnostics above: fields on
    // the grid, interpolated onto a detector, handed to the diagnostic.
    //
    // Dust on outgoing radial geodesics of energy E in the Schwarzschild hole
    // of this grid carries the same rest mass through every sphere, Mdot. What
    // of it is unbound depends on E and on how hot it is:
    //
    //   E = 1.2, cold           unbound either way
    //   E = 0.9, cold           bound either way (it turns around at r = 10.5)
    //   E = 0.9, h = 1.5        bound on a geodesic, unbound by Bernoulli
    //
    // The Bernoulli threshold is the equation of state's h_inf at the
    // electron fraction interpolated to the detector, which is 1 for the
    // equation of state of this test at any composition.
    auto& mgr = horizon_manager::get();
    REQUIRE(mgr.find_now(mgr.index_of("AH")).found);

    auto& spheres = spherical_surface_manager::get();
    auto const idx = spheres.get_index("tracker");
    REQUIRE(idx >= 0);
    spheres.update(false);
    auto const& det = spheres.get(static_cast<size_t>(idx));

    REQUIRE(grace::eos::get().enthalpy_at_infinity(0.3) == 1.0);

    long nx, ny, nz;
    std::tie(nx, ny, nz) = grace::amr::get_quadrant_extents();
    std::size_t const nq = grace::amr::get_local_num_quadrants();
    int const ngz = grace::amr::get_n_ghosts();

    auto& coord_system = grace::coordinate_system::get();
    kerr_schild_hole_t const bh = make_kerr_schild_hole(1.0, {0.0, 0.0, 0.0});
    double const mdot = 1.0;

    struct probe_t : outflows {
        using outflows::var_interp_idx;
        using outflows::aux_interp_idx;
    } diag;
    // The electron fraction is among what the diagnostic asks for.
    REQUIRE(diag.aux_interp_idx.size() == static_cast<size_t>(outflows::NUM_AUX));
    REQUIRE(diag.aux_interp_idx[outflows::YEL] == YE_);

    auto const fluxes_of = [&](double E, double eps) {
        grid_fields_t fields;
        // Ghost zones included: the interpolation stencil reaches into them.
        for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t k = 0; k < static_cast<std::size_t>(nz + 2 * ngz); ++k)
        for (std::size_t j = 0; j < static_cast<std::size_t>(ny + 2 * ngz); ++j)
        for (std::size_t i = 0; i < static_cast<std::size_t>(nx + 2 * ngz); ++i) {
            auto const xyz = coord_system.get_physical_coordinates({i, j, k}, q, true);
            double const r = std::sqrt(xyz[0]*xyz[0] + xyz[1]*xyz[1] + xyz[2]*xyz[2]);
            fields.aux(i, j, k, EPS_,   q) = eps;
            fields.aux(i, j, k, PRESS_, q) = 0.0;
            fields.aux(i, j, k, YE_,    q) = 0.3;
            // An outgoing geodesic does not exist at the horizon, and one
            // with E < 1 not beyond its turning point: the flow is set up in
            // the shell around the detector, far more than a stencil wide.
            if (r < 2.2 || r > 9.0) {
                fields.aux(i, j, k, RHO_,   q) = 1e-20;
                fields.aux(i, j, k, ZVECX_, q) = 0.0;
                fields.aux(i, j, k, ZVECY_, q) = 0.0;
                fields.aux(i, j, k, ZVECZ_, q) = 0.0;
                continue;
            }
            auto const p = radial_geodesic(bh, {xyz[0], xyz[1], xyz[2]}, E, +1.0);

            // rho u^r r^2 = Mdot / 4 pi, and sqrt(-g) = 1 in these coordinates.
            fields.aux(i, j, k, RHO_,   q) = mdot / (4.0 * M_PI * p.r * p.r * p.ur);
            fields.aux(i, j, k, ZVECX_, q) = p.z[0];
            fields.aux(i, j, k, ZVECY_, q) = p.z[1];
            fields.aux(i, j, k, ZVECZ_, q) = p.z[2];
        }
        fields.upload();

        Kokkos::View<double**, grace::default_space> ivals("interp_vars", 0, 0);
        Kokkos::View<double**, grace::default_space> ivals_aux("interp_aux", 0, 0);
        interpolate_on_sphere(det, diag.var_interp_idx, diag.aux_interp_idx, ivals, ivals_aux);
        auto const local = diag.compute_local_fluxes(ivals, ivals_aux, det);

        std::array<double, outflows::n_fluxes> flux{};
        parallel::mpi_allreduce(local.data(), flux.data(),
                                static_cast<int>(outflows::n_fluxes), sc_MPI_SUM);
        return flux;
    };

    struct case_t { double E, eps; bool geo, bern; };
    for (auto const& c : { case_t{1.2, 0.0, true,  true },
                           case_t{0.9, 0.0, false, false},
                           case_t{0.9, 0.5, false, true } }) {
        auto const flux = fluxes_of(c.E, c.eps);
        INFO("E " << c.E << ", eps " << c.eps << ": geo " << flux[outflows::GEO_UNBOUND]
             << ", bern " << flux[outflows::BERN_UNBOUND] << ", total " << flux[outflows::TOT]);

        REQUIRE_THAT(flux[outflows::TOT], Catch::Matchers::WithinRel(mdot, 1e-3));
        if (c.geo)  REQUIRE_THAT(flux[outflows::GEO_UNBOUND],  Catch::Matchers::WithinRel(mdot, 1e-3));
        else        REQUIRE(flux[outflows::GEO_UNBOUND] == 0.0);
        if (c.bern) REQUIRE_THAT(flux[outflows::BERN_UNBOUND], Catch::Matchers::WithinRel(mdot, 1e-3));
        else        REQUIRE(flux[outflows::BERN_UNBOUND] == 0.0);
    }
}

TEST_CASE("Angular momentum is a pseudovector under the grid's mirror planes",
          "[bound_mass]") {
    // What takes an integral over the active part of the grid to the whole
    // domain. A run with the usual equatorial symmetry keeps J_z, doubled, and
    // has no J_x or J_y.
    bool const none[3]       = {false, false, false};
    bool const equatorial[3] = {false, false, true};
    bool const x_mirror[3]   = {true,  false, false};
    bool const octant[3]     = {true,  true,  true};

    for (int a = 0; a < 3; ++a) REQUIRE(angular_momentum_symmetry_multiplier(a, none) == 1.0);

    REQUIRE(angular_momentum_symmetry_multiplier(0, equatorial) == 0.0);
    REQUIRE(angular_momentum_symmetry_multiplier(1, equatorial) == 0.0);
    REQUIRE(angular_momentum_symmetry_multiplier(2, equatorial) == 2.0);

    REQUIRE(angular_momentum_symmetry_multiplier(0, x_mirror) == 2.0);
    REQUIRE(angular_momentum_symmetry_multiplier(1, x_mirror) == 0.0);
    REQUIRE(angular_momentum_symmetry_multiplier(2, x_mirror) == 0.0);

    // Three mirror planes leave no angular momentum at all.
    for (int a = 0; a < 3; ++a) REQUIRE(angular_momentum_symmetry_multiplier(a, octant) == 0.0);
}
