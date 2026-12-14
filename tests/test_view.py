import json

import pytest

from outbreak.game import Game
from outbreak.params import make_level
from outbreak.view import seat_view

HIDDEN_KEYS = {
    "params", "pending", "labs_active", "labs_max", "exposure", "research_spent",
    "research_requirement", "suppression", "lethality_relief", "closure_air",
    "closure_sea", "closure_land", "reaction_delay", "counter_strength",
    "surveillance_growth", "surveillance_start", "research_speed", "cost_inflation",
    "rng", "seed", "level", "requirement_mod", "drag",
}


def all_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(key)
            keys |= all_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            keys |= all_keys(value)
    return keys


def test_view_is_json_serialisable_and_complete():
    g = Game.new(2, 4, 0)
    g.step([])
    v = seat_view(g.world, "pathogen")
    json.dumps(v)
    assert set(v) == {
        "turn", "day", "status", "turns_left", "pathogen", "shop", "opponent",
        "world", "regions", "routes", "events",
    }
    assert len(v["regions"]) == len(g.world.regions)
    assert len(v["shop"]) == 26 - len(v["pathogen"]["owned"])
    assert v["turn"] == 1 and v["day"] == 12 and v["turns_left"] == 29


def test_no_hidden_field_leaks():
    g = Game.new(2, 9, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "severity_2", "lethality_1", "air_1"])
    checked = 0
    for _ in range(12):
        if g.done:
            break
        g.step([])
        assert all_keys(seat_view(g.world, "pathogen")) & HIDDEN_KEYS == set()
        checked += 1
    assert checked > 0


def test_view_does_not_alias_the_world():
    g = Game.new(2, 4, 0)
    v = seat_view(g.world, "pathogen")
    v["regions"][0]["infected"] = -1
    v["pathogen"]["fit"]["cold"] = 99
    v["events"].append({"x": 1})
    assert g.world.regions[0].infected >= 0 and g.world.pathogen.fit["cold"] == 0.5
    assert {"x": 1} not in g.world.events


def test_shop_prices_match_the_game():
    g = Game.new(2, 4, 0)
    v = seat_view(g.world, "pathogen")
    assert {(s["trait"], s["price"], s["purchasable"]) for s in v["shop"]} == set(g.shop())


def test_opponent_block_before_and_after_detection():
    g = Game.new(2, 4, 0)
    v = seat_view(g.world, "pathogen")
    assert v["opponent"] == {
        "surveillance": make_level(4).surveillance_start,
        "detected": False,
        "cure_progress": 0.0,
    }
    g.world.authority.detected = True
    g.world.authority.research_spent = g.world.authority.research_requirement / 2
    assert seat_view(g.world, "pathogen")["opponent"]["cure_progress"] == pytest.approx(0.5)


def test_events_are_only_from_the_last_turn():
    g = Game.new(2, 9, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "severity_2", "severity_3"])
    g.step([])
    v = seat_view(g.world, "pathogen")
    assert all(12 <= e["day"] < 24 for e in v["events"])


def test_research_funding_steps_are_not_visible():
    g = Game.new(2, 9, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "severity_2", "severity_3", "lethality_1"])
    funded = False
    while not g.done:
        g.step([])
        funded = funded or any(r.labs_active > 0 for r in g.world.regions)
        v = seat_view(g.world, "pathogen")
        assert not any(a.startswith("fund:") for r in v["regions"] for a in r["actions"])
        assert not any(str(e["detail"]).startswith("fund:") for e in v["events"])
    assert funded


def test_other_seats():
    g = Game.new(2, 4, 0)
    with pytest.raises(NotImplementedError):
        seat_view(g.world, "cure")
    with pytest.raises(ValueError):
        seat_view(g.world, "spectator")


def test_world_level_funding_event_is_visible_without_regions():
    g = Game.new(2, 9, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "severity_2", "severity_3", "lethality_1"])
    seen = []
    while not g.done:
        g.step([])
        seen += [e for e in seat_view(g.world, "pathogen")["events"] if e["type"] == "funding"]
    steps = [e["detail"] for e in seen]
    assert steps and steps == sorted(set(steps)) and steps[0] == 1
    assert all(e["region"] is None for e in seen)
