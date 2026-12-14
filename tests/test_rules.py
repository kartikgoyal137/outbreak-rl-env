import dataclasses

import pytest

from outbreak.model import OwnedTrait
from outbreak.rules import (
    apply_deaths,
    award_points,
    derive_stats,
    infect,
    maybe_mutate,
    seed_between,
    spread_within,
)


def test_trait_ramps_in(two_regions):
    w = two_regions
    w.pathogen.owned.append(OwnedTrait("contagion_1", day=0))
    w.day = 0
    derive_stats(w)
    assert w.pathogen.infectivity == 1.0
    w.day = 5
    derive_stats(w)
    assert w.pathogen.infectivity == pytest.approx(1.25)
    w.day = 30
    derive_stats(w)
    assert w.pathogen.infectivity == pytest.approx(1.5)


def test_reshuffle_is_immediate(two_regions):
    w = two_regions
    w.pathogen.owned.append(OwnedTrait("reshuffle_1", day=0))
    derive_stats(w)
    assert w.pathogen.requirement_mod == 0.25


def test_spread_is_logistic_and_conserves(two_regions):
    w = two_regions
    infect(w.regions[0], 1000)
    derive_stats(w)
    n = spread_within(w)
    assert 70 <= n <= 90
    for r in w.regions:
        r.check()
    assert w.regions[1].infected == 0


def test_spread_clamps_to_healthy(two_regions):
    w = two_regions
    r = w.regions[0]
    r.healthy, r.infected = 3, 999_997
    derive_stats(w)
    w.pathogen.infectivity = 1e9
    spread_within(w)
    r.check()
    assert r.healthy == 0


def test_empty_region_is_safe(two_regions):
    w = two_regions
    r = w.regions[0]
    r.healthy, r.infected, r.dead = 0, 0, 1_000_000
    derive_stats(w)
    assert spread_within(w) == 0 and apply_deaths(w) == 0
    seed_between(w)
    r.check()


def test_seeding_accumulates_deterministically(two_regions):
    w = two_regions
    infect(w.regions[0], 250_000)
    derive_stats(w)
    for _ in range(7):
        assert seed_between(w) == []
    assert seed_between(w) == [1] and w.regions[1].infected == 10


def test_closed_border_blocks_and_does_not_accumulate(two_regions):
    w = two_regions
    infect(w.regions[0], 100_000)
    w.regions[1].land_open = False
    derive_stats(w)
    for _ in range(50):
        seed_between(w)
    assert w.regions[1].infected == 0 and all(rt.exposure == 0.0 for rt in w.routes)


def test_seed_clamps_to_healthy(two_regions):
    w = two_regions
    b = w.regions[1]
    b.healthy, b.dead = 4, 999_996
    assert infect(b, 10) == 4
    b.check()


def test_no_deaths_without_lethality(two_regions):
    w = two_regions
    infect(w.regions[0], 1000)
    derive_stats(w)
    assert apply_deaths(w) == 0


def test_deaths_scale_with_lethality_and_relief(two_regions):
    w = two_regions
    infect(w.regions[0], 100_000)
    derive_stats(w)
    w.pathogen.lethality = 2.0
    assert 1900 <= apply_deaths(w) <= 2100
    w.regions[0].lethality_relief = 2.0
    assert apply_deaths(w) == 0
    w.regions[0].check()


def test_points_income(two_regions):
    w = two_regions
    w.pathogen.points = 0
    w.pathogen.severity = 5.0
    award_points(w, new_infected=200_000, new_dead=0, new_regions=1)
    assert w.pathogen.points == pytest.approx(20 * 0.1 * 1.5 + 1.5)


def test_mutation_always_draws_and_never_raises_prices(two_regions):
    w = two_regions
    w.params = dataclasses.replace(w.params, mutation_prob=1.0)
    assert maybe_mutate(w) == "severity_1"
    assert w.pathogen.owned[-1].mutated and w.pathogen.owned_count["harm"] == 0


def test_mutation_consumes_one_draw_even_when_it_does_not_fire(two_regions):
    w = two_regions
    w.params = dataclasses.replace(w.params, mutation_prob=0.0)
    before = w.rng.getstate()
    assert maybe_mutate(w) is None
    assert w.rng.getstate() != before


def test_hardening_ramps_in(two_regions):
    w = two_regions
    w.pathogen.owned.append(OwnedTrait("hardening_1", day=0))
    w.day = 0
    derive_stats(w)
    assert w.pathogen.drag == 0.0
    w.day = 5
    derive_stats(w)
    assert w.pathogen.drag == pytest.approx(0.075)


def test_tenfold_growth_pays_gain_decade(two_regions):
    w = two_regions
    infect(w.regions[0], 100)
    w.pathogen.points = 0
    award_points(w, 0, 0, 0)
    assert w.pathogen.points == pytest.approx(4.0)
    assert w.pathogen.income_mark == pytest.approx(2.0)


def test_growth_is_paid_once(two_regions):
    w = two_regions
    infect(w.regions[0], 100)
    w.pathogen.points = 0
    award_points(w, 0, 0, 0)
    award_points(w, 0, 0, 0)
    assert w.pathogen.points == pytest.approx(4.0)


def test_severity_multiplies_growth_income(two_regions):
    w = two_regions
    infect(w.regions[0], 100)
    w.pathogen.points = 0
    w.pathogen.severity = 5.0
    award_points(w, 0, 0, 0)
    assert w.pathogen.points == pytest.approx(6.0)


def test_deaths_do_not_lower_the_mark(two_regions):
    w = two_regions
    infect(w.regions[0], 1000)
    award_points(w, 0, 0, 0)
    r = w.regions[0]
    r.infected -= 900
    r.dead += 900
    before = w.pathogen.points
    award_points(w, 0, 0, 0)
    assert w.pathogen.points == before


def test_the_ten_starting_cases_are_not_paid(two_regions):
    w = two_regions
    infect(w.regions[0], 10)
    w.pathogen.points = 0
    award_points(w, 0, 0, 0)
    assert w.pathogen.points == 0


def test_channel_traits_leak_through_a_closed_border(two_regions):
    w = two_regions
    infect(w.regions[0], 250_000)
    w.regions[1].land_open = False
    derive_stats(w)
    for _ in range(200):
        seed_between(w)
    assert w.regions[1].infected == 0 and w.pathogen.leak["land"] == 0.0
    w.pathogen.owned.append(OwnedTrait("land_1", day=-100))
    derive_stats(w)
    assert w.pathogen.leak["land"] == pytest.approx(0.15)
    w.pathogen.owned.append(OwnedTrait("land_2", day=-100))
    derive_stats(w)
    assert w.pathogen.leak["land"] == pytest.approx(0.5)
    for _ in range(40):
        seed_between(w)
    assert w.regions[1].infected > 0


def test_leak_is_slower_than_an_open_border(two_regions):
    w = two_regions
    infect(w.regions[0], 250_000)
    w.pathogen.owned += [OwnedTrait("land_1", day=-100), OwnedTrait("land_2", day=-100)]
    derive_stats(w)
    seed_between(w)
    open_gain = w.routes[0].exposure
    w.routes[0].exposure = 0.0
    w.regions[1].land_open = False
    seed_between(w)
    assert w.routes[0].exposure == pytest.approx(open_gain * 0.5)
