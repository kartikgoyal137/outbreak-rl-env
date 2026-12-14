import pytest

from conftest import world_fingerprint
from outbreak.game import Game, advance_day
from outbreak.model import Status


def test_new_seeds_start_region():
    g = Game.new(1, 0, start_region=0)
    assert g.world.regions[0].infected == g.world.params.seed_size
    assert g.world.pathogen.start_region == 0
    assert g.world.regions[0].ever_infected


def test_bad_start_region():
    with pytest.raises(ValueError):
        Game.new(1, 0, start_region=999)
    with pytest.raises(ValueError):
        Game.new(1, 0, start_region=-1)


def test_preview_has_no_infection():
    w = Game.preview(1, 0)
    assert all(r.infected == 0 for r in w.regions) and w.pathogen.start_region is None


def test_a_turn_advances_twelve_days():
    g = Game.new(1, 0, 0)
    r = g.step([])
    assert g.world.day == 12 and g.world.turn == 1 and r.status is Status.RUNNING


def test_mixed_purchase_list():
    g = Game.new(1, 0, 0)
    g.world.pathogen.points = 8.0
    r = g.step(["severity_1", "severity_1", "nope", "air_2", "air_1", "sea_1"])
    assert r.applied == ["severity_1"]
    assert r.rejected == [
        ("severity_1", "already_owned"),
        ("nope", "unknown_trait"),
        ("air_2", "missing_prerequisite"),
        ("air_1", "unaffordable"),
        ("sea_1", "unaffordable"),
    ]
    assert g.world.day == 12


def test_non_string_purchase_is_rejected_not_raised():
    g = Game.new(1, 0, 0)
    r = g.step([None, 7, ["air_1"]])
    assert r.applied == [] and [reason for _, reason in r.rejected] == ["unknown_trait"] * 3
    assert g.world.day == 12


def test_second_purchase_in_a_tree_costs_more():
    g = Game.new(1, 0, 0)
    g.world.pathogen.points = 13.0
    assert g.buy("land_1") is None and g.buy("sea_1") is None
    assert g.world.pathogen.points == 13.0 - 5 - 7
    assert g.end_turn().applied == ["land_1", "sea_1"]
    assert g.world.pathogen.owned_count["spread"] == 2


def test_shop_lists_unowned_traits_with_prices():
    g = Game.new(1, 0, 0)
    shop = {trait: (cost, ok) for trait, cost, ok in g.shop()}
    assert len(shop) == 26
    assert shop["severity_1"] == (3, True)
    assert shop["air_1"] == (7, False)
    assert shop["severity_2"] == (6, False)


def test_same_inputs_same_game():
    def run():
        g = Game.new(5, 3, 2)
        out = []
        for t in range(10):
            g.step(["severity_1"] if t == 2 else [])
            out.append(world_fingerprint(g.world))
        return out

    assert run() == run()


def test_restore_replays_identically():
    g = Game.new(5, 3, 2)
    for _ in range(4):
        g.step([])
    snap = g.snapshot()

    def five_turns():
        out = []
        for turn in range(5):
            g.step(["severity_1", "land_1"] if turn == 1 else [])
            out.append(world_fingerprint(g.world))
        return out

    a = five_turns()
    g.restore(snap)
    b = five_turns()
    assert a == b


def test_snapshot_is_isolated():
    g = Game.new(5, 3, 2)
    snap = g.snapshot()
    before = world_fingerprint(snap)
    g.step([])
    assert world_fingerprint(snap) == before
    g.restore(snap)
    g.step([])
    assert world_fingerprint(snap) == before


def test_game_always_ends_within_turn_limit():
    g = Game.new(1, 0, 0)
    while not g.done:
        g.step([])
    assert g.world.status is not Status.RUNNING and g.world.turn <= 30


def test_timeout_status_at_turn_limit():
    g = Game.new(1, 0, 0)
    g.world.turn = 29
    assert g.step([]).status is Status.LOST_TIMEOUT


def test_step_after_end_raises():
    g = Game.new(1, 0, 0)
    g.world.status = Status.LOST_CURE
    with pytest.raises(RuntimeError):
        g.step([])


def test_burnout_and_win_checks():
    g = Game.new(1, 0, 0)
    for r in g.world.regions:
        r.healthy, r.infected, r.dead = 0, 0, r.population
    advance_day(g.world)
    assert g.world.status is Status.WON
    g = Game.new(1, 0, 0)
    g.world.regions[0].infected = 0
    g.world.regions[0].healthy += 10
    advance_day(g.world)
    assert g.world.status is Status.LOST_BURNOUT


def test_cure_loss():
    g = Game.new(1, 0, 0)
    g.world.authority.detected = True
    g.world.authority.research_spent = 13_000
    advance_day(g.world)
    assert g.world.status is Status.LOST_CURE


def test_turn_result_carries_this_turns_events_only():
    g = Game.new(1, 0, 0)
    g.world.pathogen.points = 500
    first = g.step(["severity_1", "severity_2", "severity_3", "lethality_1"])
    second = g.step([])
    assert all(e["day"] < 12 for e in first.events)
    assert all(12 <= e["day"] < 24 for e in second.events)


@pytest.mark.parametrize("seed", range(10))
def test_population_conserved_through_a_full_game(seed):
    g = Game.new(seed, 5, 0)
    g.world.pathogen.points = 500
    g.step(["severity_1", "lethality_1", "air_1", "sea_1", "land_1"])
    while not g.done:
        g.step([])
    for r in g.world.regions:
        r.check()


def test_turn_result_events_hide_research_funding():
    g = Game.new(2, 9, 0)
    g.world.pathogen.points = 500
    results = [g.step(["severity_1", "severity_2", "severity_3", "lethality_1"])]
    while not g.done:
        results.append(g.step([]))
    assert any(str(e["detail"]).startswith("fund:") for e in g.world.events)
    assert not any(str(e["detail"]).startswith("fund:") for r in results for e in r.events)


def test_bare_string_is_one_purchase():
    g = Game.new(1, 0, 0)
    r = g.step("severity_1")
    assert r.applied == ["severity_1"] and r.rejected == []


class _IndexLike:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def test_integer_like_start_region_and_level_are_accepted():
    g = Game.new(1, _IndexLike(2), _IndexLike(3))
    assert g.world.pathogen.start_region == 3 and g.world.level == 2
    with pytest.raises(ValueError):
        Game.new(1, 0, True)
