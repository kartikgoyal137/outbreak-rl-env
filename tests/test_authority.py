import pytest

from conftest import set_infected
from outbreak.authority import (
    compute_visibility,
    observed_share,
    run_research,
    run_rules,
    update_surveillance_and_detection,
)
from outbreak.model import OwnedTrait
from conftest import PINNED as DEFAULT_PARAMS


def test_surveillance_rises(two_regions):
    w = two_regions
    w.day = 100
    update_surveillance_and_detection(w)
    level = w.authority.params
    assert w.authority.surveillance == pytest.approx(
        level.surveillance_start + level.surveillance_growth * 100
    )


def test_silent_pathogen_is_still_detected_when_widespread(two_regions):
    w = two_regions
    set_infected(w.regions[0], 1.0)
    set_infected(w.regions[1], 1.0)
    w.day = 0
    assert compute_visibility(w) == pytest.approx(0.05)
    assert update_surveillance_and_detection(w) is True
    assert w.authority.detected and w.authority.detected_day == 0


def test_small_silent_outbreak_is_hidden_early_and_found_later(two_regions):
    w = two_regions
    set_infected(w.regions[0], 0.5)
    w.day = 0
    assert update_surveillance_and_detection(w) is False
    w.day = 500
    assert update_surveillance_and_detection(w) is True


def test_detection_is_reported_once(two_regions):
    w = two_regions
    set_infected(w.regions[0], 1.0)
    set_infected(w.regions[1], 1.0)
    assert update_surveillance_and_detection(w) is True
    assert update_surveillance_and_detection(w) is False
    assert w.authority.detected


def test_severity_and_deaths_raise_visibility(two_regions):
    w = two_regions
    set_infected(w.regions[0], 0.1)
    base = compute_visibility(w)
    w.pathogen.severity = 4.0
    assert compute_visibility(w) > base * 10


def test_observed_share_scales_with_surveillance(two_regions):
    w = two_regions
    set_infected(w.regions[0], 0.5)
    w.authority.surveillance = 0.4
    assert observed_share(w, w.regions[0]) == pytest.approx(0.2)


def test_nothing_happens_before_detection(two_regions):
    w = two_regions
    set_infected(w.regions[0], 1.0)
    run_rules(w)
    run_research(w)
    assert w.authority.pending == [] and w.authority.research_spent == 0


def test_rule_waits_out_reaction_delay(two_regions):
    w = two_regions
    w.authority.detected = True
    w.authority.surveillance = 1.0
    set_infected(w.regions[0], 0.5)
    w.day = 10
    run_rules(w)
    assert "close_land" not in w.regions[1].actions_taken
    assert w.regions[1].land_open is True
    w.day = 10 + 14
    run_rules(w)
    assert w.regions[1].land_open is False


def test_counter_needs_the_arming_trait(two_regions):
    w = two_regions
    w.authority.detected = True
    w.authority.surveillance = 1.0
    set_infected(w.regions[0], 0.5)
    w.day = 0
    run_rules(w)
    w.day = 14
    run_rules(w)
    assert not any(a.startswith("counter:") for a in w.regions[0].actions_taken)
    w.pathogen.owned.append(OwnedTrait("land_1", day=0))
    run_rules(w)
    w.day = 28
    run_rules(w)
    assert "counter:c_land_1" in w.regions[0].actions_taken
    assert "counter:c_land_2" not in w.regions[0].actions_taken
    assert w.regions[0].suppression >= 0.08 * 0.5


def test_each_rule_fires_once(two_regions):
    w = two_regions
    w.authority.detected = True
    w.authority.surveillance = 1.0
    set_infected(w.regions[0], 0.5)
    for d in range(0, 60):
        w.day = d
        run_rules(w)
    assert w.regions[0].suppression <= DEFAULT_PARAMS.max_suppression
    fired = [
        e for e in w.events
        if e["type"] == "action" and e["detail"] == "health" and e["region"] == 0
    ]
    assert len(fired) == 1


def test_collapse_stops_research_and_actions(two_regions):
    w = two_regions
    w.authority.detected = True
    a = w.regions[0]
    a.labs_active = 3
    a.healthy, a.infected, a.dead = 100_000, 200_000, 700_000
    run_rules(w)
    assert a.standing is False and a.labs_active == 0 and a.suppression == 0
    spent = w.authority.research_spent
    run_research(w)
    assert w.authority.research_spent == spent
    for d in range(1, 40):
        w.day = d
        run_rules(w)
    assert a.labs_active == 0 and a.actions_taken == {"collapse"}


def test_research_scales_with_labs_drag_and_survivors(two_regions):
    w = two_regions
    w.authority.detected = True
    w.regions[0].labs_active = 2
    run_research(w)
    assert w.authority.research_spent == pytest.approx(0.7 * 2)
    w.pathogen.drag = 0.5
    w.authority.research_spent = 0
    run_research(w)
    assert w.authority.research_spent == pytest.approx(0.7)
    w.pathogen.drag = 0.0
    w.authority.research_spent = 0
    r = w.regions[0]
    r.healthy, r.dead = 500_000, 500_000
    run_research(w)
    assert w.authority.research_spent == pytest.approx(0.7)


def test_reshuffle_lowers_progress(two_regions):
    w = two_regions
    w.authority.detected = True
    w.authority.research_spent = 6000
    run_research(w)
    before = w.authority.progress()
    w.pathogen.requirement_mod = 0.25
    run_research(w)
    assert before == pytest.approx(0.5) and w.authority.progress() == pytest.approx(0.4)


def _set_dead(region, share):
    region.dead = int(region.population * share)
    region.infected = 0
    region.healthy = region.population - region.dead


def test_dead_share_closure_uses_the_full_threshold(two_regions):
    w = two_regions
    w.authority.detected = True
    _set_dead(w.regions[0], 0.5)
    for d in (0, 14, 28):
        w.day = d
        run_rules(w)
    assert w.regions[1].land_open is True
    _set_dead(w.regions[1], 0.45)
    for d in (30, 44):
        w.day = d
        run_rules(w)
    assert w.regions[1].land_open is False


def test_funding_follows_visibility_or_dead_share_not_their_sum(two_regions):
    w = two_regions
    w.authority.detected = True
    for r in w.regions:
        r.labs_max = 6
        _set_dead(r, 0.06)
    for d in range(0, 120):
        w.day = d
        run_rules(w)
    assert [r.labs_active for r in w.regions] == [4, 4]
