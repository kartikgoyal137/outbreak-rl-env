import pytest

from outbreak.model import Climate, Pathogen, Region, Setting, Wealth
from outbreak.params import make_level


def test_level_endpoints():
    lo, hi = make_level(0), make_level(9)
    assert (lo.surveillance_start, hi.surveillance_start) == (0.12, 0.27)
    assert (lo.reaction_delay, hi.reaction_delay) == (14, 5)
    assert make_level(2).cost_inflation == 0.0 and make_level(3).cost_inflation == 0.03
    assert make_level(9).cost_inflation == 0.25


def test_level_out_of_range():
    with pytest.raises(ValueError):
        make_level(10)


def test_levels_get_harder_monotonically():
    ls = [make_level(i) for i in range(10)]
    assert all(a.research_speed < b.research_speed for a, b in zip(ls, ls[1:]))
    assert all(a.closure_air > b.closure_air for a, b in zip(ls, ls[1:]))
    assert all(a.surveillance_start < b.surveillance_start for a, b in zip(ls, ls[1:]))
    assert all(a.cost_inflation <= b.cost_inflation for a, b in zip(ls, ls[1:]))


def test_region_check_and_shares():
    r = Region(
        id=0, name="A", x=0, y=0, population=100, healthy=70, infected=20, dead=10,
        density=1.0, wealth=Wealth.POOR, setting=Setting.URBAN, climate=Climate.TEMPERATE,
        importance=1.0, has_airport=False, has_port=False,
    )
    r.check()
    assert r.alive() == 90 and r.infected_share() == 0.2 and r.dead_share() == 0.1
    r.healthy = 71
    with pytest.raises(AssertionError):
        r.check()


def test_pathogen_base_fit():
    p = Pathogen(points=6.0)
    assert p.fit == {
        "temperate": 1.0, "cold": 0.5, "hot": 0.5, "poor": 1.0,
        "wealthy": 0.6, "urban": 1.0, "rural": 0.8,
    }
    assert p.rate == {"land": 1.0, "air": 1.0, "sea": 1.0}
