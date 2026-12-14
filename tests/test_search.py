import dataclasses

from conftest import world_fingerprint
from outbreak.bots import BOTS, play_game, run_game
from outbreak.game import Game
from outbreak.model import Status
from outbreak.params import DEFAULT_PARAMS
from outbreak.search import Plan, SearchBot, plan_purchase, score_world

EASY = dataclasses.replace(
    DEFAULT_PARAMS, base_spread=0.5, base_death=0.05, base_requirement=1e12, gain_decade=12.0, max_turns=20
)


def test_search_never_touches_the_real_game():
    g = Game.new(3, 2, 0)
    g.step([])
    before = world_fingerprint(g.world)
    events = len(g.world.events)
    SearchBot().next_purchase(g)
    assert world_fingerprint(g.world) == before and len(g.world.events) == events


def test_search_is_deterministic():
    g1, g2 = Game.new(3, 2, 0), Game.new(3, 2, 0)
    assert SearchBot().next_purchase(g1) == SearchBot().next_purchase(g2)
    assert SearchBot().choose_start(Game.preview(3, 2)) == SearchBot().choose_start(Game.preview(3, 2))


def test_search_only_sends_valid_purchases():
    rejected = []
    run_game(SearchBot(), 3, 2, EASY, on_turn=lambda g, r: rejected.extend(r.rejected))
    assert rejected == []


def test_search_wins_an_easy_game_that_passing_loses():
    assert play_game(BOTS["pass"](0), 1, 0, EASY) is not Status.WON
    assert play_game(SearchBot(), 1, 0, EASY) is Status.WON


def test_search_is_registered():
    assert BOTS["search"](0).name == "search"


def test_score_orders_outcomes():
    won = Game.new(1, 0, 0)
    for r in won.world.regions:
        r.healthy, r.infected, r.dead = 0, 0, r.population
    won.world.status = Status.WON
    fresh = Game.new(1, 0, 0)
    cured = Game.new(1, 0, 0)
    cured.world.authority.detected = True
    cured.world.authority.research_spent = cured.world.authority.research_requirement
    assert score_world(won.world) > score_world(fresh.world) > score_world(cured.world)


def test_plan_holds_harm_until_the_strike_share():
    g = Game.new(1, 0, 0)
    g.world.pathogen.points = 500.0
    plan = Plan(strike_share=1.0, early_severity=0)
    bought = []
    while True:
        choice = plan_purchase(g.world, plan)
        if choice is None:
            break
        assert g.buy(choice) is None
        bought.append(choice)
    assert bought and not any(t.startswith(("severity", "lethality")) for t in bought)
