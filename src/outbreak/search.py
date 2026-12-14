import copy
import dataclasses
from dataclasses import dataclass

from outbreak.game import Game
from outbreak.model import Status, World
from outbreak.shop import shop
from outbreak.traits import TRAITS

MAX_BUYS_PER_TURN = 26
START_CANDIDATES = 6

SPREAD_ORDERS: dict[str, tuple[str, ...]] = {
    "cheap": (),
    "air": ("air",),
    "sea": ("sea",),
    "land": ("land",),
    "fit": ("cold", "heat", "wealth", "rural"),
    "contagion": ("contagion",),
}


@dataclass(frozen=True)
class Plan:
    strike_share: float = 0.6
    spread_order: str = "cheap"
    harden_early: bool = False
    reshuffle_at: float = 0.5
    early_severity: int = 0


PLAN_CHOICES: dict[str, tuple] = {
    "strike_share": (0.2, 0.4, 0.6, 0.8, 1.0),
    "spread_order": tuple(SPREAD_ORDERS),
    "harden_early": (False, True),
    "reshuffle_at": (0.5, 0.8, 2.0),
    "early_severity": (0, 1, 2, 3),
}


def score_world(world: World) -> float:
    if world.status is Status.WON:
        return 3.0 + max(0, world.params.max_turns - world.turn) / world.params.max_turns
    progress = world.authority.progress() if world.authority.detected else 0.0
    return world.dead_share() + 0.25 * world.infected_share() - 0.5 * min(1.0, progress)


def _cheapest(options: list[tuple[str, int]]) -> str | None:
    if not options:
        return None
    return min(options, key=lambda pair: (pair[1], pair[0]))[0]


def plan_purchase(world: World, plan: Plan) -> str | None:
    pathogen = world.pathogen
    available = [(trait, cost) for trait, cost, ok in shop(world) if ok]
    if not available:
        return None

    def pick(prefixes: tuple[str, ...]) -> str | None:
        return _cheapest([(t, c) for t, c in available if t.startswith(prefixes)])

    authority = world.authority
    if authority.detected and authority.progress() >= plan.reshuffle_at:
        choice = pick(("reshuffle",))
        if choice is not None:
            return choice
    if plan.harden_early:
        choice = pick(("hardening",))
        if choice is not None:
            return choice

    reached = sum(1 for r in world.regions if r.ever_infected) / len(world.regions)
    if reached < plan.strike_share:
        owned_severity = sum(1 for o in pathogen.owned if o.trait_id.startswith("severity"))
        if owned_severity < plan.early_severity:
            choice = pick(("severity",))
            if choice is not None:
                return choice
        preferred = SPREAD_ORDERS[plan.spread_order]
        if preferred:
            choice = pick(preferred)
            if choice is not None:
                return choice
        return _cheapest([(t, c) for t, c in available if TRAITS[t].tree == "spread"])

    choice = pick(("lethality",))
    if choice is not None:
        return choice
    if not pathogen.owns("severity_1"):
        return pick(("severity_1",))
    if all(pathogen.owns(f"lethality_{tier}") for tier in (1, 2, 3)):
        return _cheapest([(t, c) for t, c in available if TRAITS[t].tree != "resilience"])
    return None


def _play_out(world: World, plan: Plan) -> float:
    game = Game(world)
    while not game.done:
        for _ in range(MAX_BUYS_PER_TURN):
            choice = plan_purchase(game.world, plan)
            if choice is None or game.buy(choice) is not None:
                break
        game.end_turn()
    return score_world(game.world)


def _variations(plan: Plan) -> list[Plan]:
    out = [plan]
    for name, values in PLAN_CHOICES.items():
        for value in values:
            if value != getattr(plan, name):
                out.append(dataclasses.replace(plan, **{name: value}))
    return out


class SearchBot:
    name = "search"

    def __init__(self, replan_every: int = 2) -> None:
        self.plan = Plan()
        self.replan_every = max(1, replan_every)
        self._planned_turn: int | None = None

    def choose_start(self, world: World) -> int:
        ranked = sorted(world.regions, key=lambda r: (-r.population, r.id))[:START_CANDIDATES]
        best_id = ranked[0].id
        best_score = float("-inf")
        for region in sorted(ranked, key=lambda r: r.id):
            game = Game.new(world.seed, world.level, region.id, world.params)
            score = max(
                _play_out(copy.deepcopy(game.world), dataclasses.replace(self.plan, strike_share=share))
                for share in (0.4, 0.8)
            )
            if score > best_score:
                best_id, best_score = region.id, score
        return best_id

    def _improve(self, world: World) -> Plan:
        best = self.plan
        best_score = float("-inf")
        for candidate in _variations(self.plan):
            score = _play_out(copy.deepcopy(world), candidate)
            if score > best_score:
                best, best_score = candidate, score
        return best

    def next_purchase(self, game: Game) -> str | None:
        world = game.world
        due = self._planned_turn is None or world.turn - self._planned_turn >= self.replan_every
        if due:
            self.plan = self._improve(world)
            self._planned_turn = world.turn
        return plan_purchase(world, self.plan)
