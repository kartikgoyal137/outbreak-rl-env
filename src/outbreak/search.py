import copy
import dataclasses
from dataclasses import dataclass

from outbreak.game import Game
from outbreak.model import Channel, Status, World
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
    "reach": (),
}


@dataclass(frozen=True)
class Plan:
    strike_share: float = 0.6
    spread_order: str = "cheap"
    harden_early: bool = False
    reshuffle_at: float = 0.5
    early_severity: int = 0
    healthy_cap: float = 1.0


PLAN_CHOICES: dict[str, tuple] = {
    "strike_share": (0.2, 0.4, 0.6, 0.8, 1.0),
    "spread_order": tuple(SPREAD_ORDERS),
    "harden_early": (False, True),
    "reshuffle_at": (0.5, 0.8, 2.0),
    "early_severity": (0, 1, 2, 3),
    "healthy_cap": (1.0, 0.5, 0.2, 0.05),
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


def _channels_into_unreached(world: World) -> tuple[str, ...]:
    kinds: list[str] = []
    for route in world.routes:
        if world.regions[route.dst].ever_infected or not world.regions[route.src].ever_infected:
            continue
        if route.kind.value not in kinds:
            kinds.append(route.kind.value)
    return tuple(sorted(kinds))


FIT_TAGS = {"cold": "cold", "heat": "hot", "wealth": "wealthy", "rural": "rural"}
MIN_TAG_SHARE = 0.2


def _worthwhile(world: World, trait: str) -> bool:
    tag = FIT_TAGS.get(trait.split("_")[0])
    if tag is None:
        return True
    healthy = sum(r.healthy for r in world.regions)
    if healthy <= 0:
        return False
    tagged = sum(
        r.healthy
        for r in world.regions
        if tag in (r.climate.value, r.wealth.value, r.setting.value)
    )
    return tagged / healthy >= MIN_TAG_SHARE


def plan_purchase(world: World, plan: Plan) -> str | None:
    pathogen = world.pathogen
    available = [
        (trait, cost) for trait, cost, ok in shop(world) if ok and _worthwhile(world, trait)
    ]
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
    healthy_share = sum(r.healthy for r in world.regions) / world.world_population()
    if reached < plan.strike_share or healthy_share > plan.healthy_cap:
        owned_severity = sum(1 for o in pathogen.owned if o.trait_id.startswith("severity"))
        if owned_severity < plan.early_severity:
            choice = pick(("severity",))
            if choice is not None:
                return choice
        preferred = SPREAD_ORDERS[plan.spread_order]
        if plan.spread_order == "reach":
            preferred = _channels_into_unreached(world)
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

    def __init__(self, replan_every: int = 2, lookaheads_per_turn: int = 2) -> None:
        self.plan = Plan()
        self.replan_every = max(1, replan_every)
        self.lookaheads_per_turn = lookaheads_per_turn
        self._planned_turn: int | None = None
        self._lookahead_turn: int | None = None
        self._lookaheads_used = 0

    def choose_start(self, world: World) -> int:
        by_size = sorted(world.regions, key=lambda r: (-r.population, r.id))
        land = {rt.src for rt in world.routes if rt.kind is Channel.LAND}
        gateways = {
            rt.src for rt in world.routes if rt.kind is Channel.SEA and rt.dst not in land
        } - {r.id for r in world.regions if r.id not in land}
        ranked = by_size[:START_CANDIDATES] + [r for r in by_size if r.id in gateways][:START_CANDIDATES]
        ranked = list({r.id: r for r in ranked}.values())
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

    def _candidates(self) -> list[Plan]:
        if self._planned_turn is not None:
            return _variations(self.plan)
        grid = [
            dataclasses.replace(self.plan, strike_share=share, spread_order=order)
            for share in PLAN_CHOICES["strike_share"]
            for order in PLAN_CHOICES["spread_order"]
        ]
        return list(dict.fromkeys([self.plan] + grid + _variations(self.plan)))

    def _improve(self, world: World) -> Plan:
        best = self.plan
        best_score = float("-inf")
        for candidate in self._candidates():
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
        follow = plan_purchase(world, self.plan)
        if self._lookahead_turn != world.turn:
            self._lookahead_turn = world.turn
            self._lookaheads_used = 0
        if self._lookaheads_used >= self.lookaheads_per_turn:
            return follow
        self._lookaheads_used += 1
        return self._lookahead(world, follow)

    def _lookahead(self, world: World, follow: str | None) -> str | None:
        best = follow
        best_score = _play_out(copy.deepcopy(world), self.plan)
        for trait, _, ok in shop(world):
            if not ok or trait == follow:
                continue
            trial = Game(copy.deepcopy(world))
            if trial.buy(trait) is not None:
                continue
            score = _play_out(trial.world, self.plan)
            if score > best_score + 1e-9:
                best, best_score = trait, score
        return best
