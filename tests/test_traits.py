from outbreak.model import Pathogen
from outbreak.params import DEFAULT_PARAMS, make_level
from outbreak.traits import COUNTERS, TRAITS, price


def test_table_shape():
    assert len(TRAITS) == 26
    assert {t.tree for t in TRAITS.values()} == {"spread", "harm", "resilience"}
    for t in TRAITS.values():
        assert all(r in TRAITS for r in t.requires)
        assert t.arms_counter is None or t.arms_counter in COUNTERS
    assert len(COUNTERS) == 6


def test_prerequisite_chain():
    assert TRAITS["air_2"].requires == ("air_1",)
    assert TRAITS["lethality_1"].requires == ("severity_1",)


def test_price_escalates_per_tree():
    p = Pathogen(points=0)
    lvl = make_level(0)
    assert price(TRAITS["air_1"], p, DEFAULT_PARAMS, lvl, 0.0) == 7
    p.owned_count["spread"] = 3
    assert price(TRAITS["air_1"], p, DEFAULT_PARAMS, lvl, 0.0) == 10
    assert price(TRAITS["severity_1"], p, DEFAULT_PARAMS, lvl, 0.0) == 3


def test_price_inflates_with_spread_on_upper_levels():
    p = Pathogen(points=0)
    assert price(TRAITS["air_1"], p, DEFAULT_PARAMS, make_level(9), 0.5) == 11
    assert price(TRAITS["air_1"], p, DEFAULT_PARAMS, make_level(0), 0.5) == 7


def test_no_real_world_terms():
    banned = ("virus", "bacteri", "cough", "fever", "blood", "organ")
    for t in TRAITS.values():
        assert not any(b in t.label.lower() or b in t.id for b in banned)
