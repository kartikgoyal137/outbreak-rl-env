import pytest

from outbreak.mapgen import generate_world
from outbreak.model import Channel
from outbreak.params import make_level


def _reachable_from(world, start):
    out = {}
    for rt in world.routes:
        out.setdefault(rt.src, set()).add(rt.dst)
    seen = {start}
    frontier = [start]
    while frontier:
        node = frontier.pop()
        for nxt in out.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def test_same_seed_same_map():
    a, b = generate_world(7, 0), generate_world(7, 0)
    assert [(r.population, r.wealth, r.climate) for r in a.regions] == [
        (r.population, r.wealth, r.climate) for r in b.regions
    ]
    assert [(r.kind, r.src, r.dst, r.traffic) for r in a.routes] == [
        (r.kind, r.src, r.dst, r.traffic) for r in b.routes
    ]


def test_different_seed_different_map():
    assert [r.population for r in generate_world(1, 0).regions] != [
        r.population for r in generate_world(2, 0).regions
    ]


@pytest.mark.parametrize("seed", range(20))
def test_map_invariants(seed):
    w = generate_world(seed, 0)
    assert 30 <= len(w.regions) <= 40
    assert [r.id for r in w.regions] == list(range(len(w.regions)))
    for r in w.regions:
        r.check()
        assert r.infected == 0 and r.dead == 0
    keys = [(rt.kind, rt.src, rt.dst) for rt in w.routes]
    assert len(keys) == len(set(keys))
    for rt in w.routes:
        assert rt.src != rt.dst and rt.exposure == 0.0
        if rt.kind is Channel.AIR:
            assert w.regions[rt.src].has_airport and w.regions[rt.dst].has_airport
        if rt.kind is Channel.SEA:
            assert w.regions[rt.src].has_port and w.regions[rt.dst].has_port
    for start in range(len(w.regions)):
        assert _reachable_from(w, start) == set(range(len(w.regions)))


@pytest.mark.parametrize("seed", range(20))
def test_has_isolated_regions(seed):
    w = generate_world(seed, 0)
    land = {rt.src for rt in w.routes if rt.kind is Channel.LAND}
    isolated = [r for r in w.regions if r.id not in land]
    assert len(isolated) >= 3
    assert all(r.has_port for r in isolated)


def test_initial_pathogen_and_authority():
    w = generate_world(3, 4)
    assert w.pathogen.points == 6.0 and w.pathogen.start_region is None
    assert w.authority.params == make_level(4) and w.authority.research_requirement == w.params.base_requirement
