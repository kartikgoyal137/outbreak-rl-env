import copy
import operator
from dataclasses import dataclass

from outbreak.authority import run_research, run_rules, update_surveillance_and_detection
from outbreak.mapgen import generate_world
from outbreak.model import OwnedTrait, Status, World
from outbreak.params import DEFAULT_PARAMS, Params
from outbreak.rules import (
    apply_deaths,
    award_points,
    derive_stats,
    infect,
    maybe_mutate,
    seed_between,
    spread_within,
)
from outbreak.shop import current_price, rejection_reason, shop
from outbreak.traits import TRAITS
from outbreak.view import visible_events


@dataclass
class TurnResult:
    turn: int
    applied: list[str]
    rejected: list[tuple[str, str]]
    events: list[dict]
    status: Status


def _end_status(world: World) -> Status:
    infected = sum(r.infected for r in world.regions)
    healthy = sum(r.healthy for r in world.regions)
    if infected == 0 and healthy == 0:
        return Status.WON
    if world.authority.detected and world.authority.progress() >= 1.0:
        return Status.LOST_CURE
    if infected == 0:
        return Status.LOST_BURNOUT
    return Status.RUNNING


def _cases(world: World) -> int:
    return sum(r.infected + r.dead for r in world.regions)


def advance_day(world: World) -> None:
    derive_stats(world)
    before = _cases(world)
    spread_within(world)
    new_regions = seed_between(world)
    new_infected = _cases(world) - before
    new_dead = apply_deaths(world)
    award_points(world, new_infected, new_dead, len(new_regions))
    maybe_mutate(world)
    update_surveillance_and_detection(world)
    run_rules(world)
    run_research(world)
    world.status = _end_status(world)
    world.day += 1


class Game:
    def __init__(self, world: World) -> None:
        self.world = world
        self._applied: list[str] = []
        self._rejected: list[tuple[str, str]] = []

    @staticmethod
    def preview(seed: int, level: int, params: Params = DEFAULT_PARAMS) -> World:
        return generate_world(seed, level, params)

    @classmethod
    def new(
        cls, seed: int, level: int, start_region: int, params: Params = DEFAULT_PARAMS
    ) -> "Game":
        world = generate_world(seed, level, params)
        problem = ValueError(
            f"start_region must be a region id from 0 to {len(world.regions) - 1}, got {start_region!r}"
        )
        try:
            if isinstance(start_region, bool):
                raise TypeError
            start_region = operator.index(start_region)
        except TypeError:
            raise problem from None
        if not 0 <= start_region < len(world.regions):
            raise problem
        infect(world.regions[start_region], params.seed_size)
        world.pathogen.start_region = start_region
        return cls(world)

    @property
    def done(self) -> bool:
        return self.world.status is not Status.RUNNING

    def _require_running(self) -> None:
        if self.done:
            raise RuntimeError(
                f"game is over ({self.world.status.value}); no further turns can be played"
            )

    def shop(self) -> list[tuple[str, int, bool]]:
        return shop(self.world)

    def buy(self, trait_id: object) -> str | None:
        self._require_running()
        world = self.world
        reason = rejection_reason(world, trait_id)
        if reason is not None:
            self._rejected.append((trait_id if isinstance(trait_id, str) else repr(trait_id), reason))
            return reason
        world.pathogen.points -= current_price(world, trait_id)
        world.pathogen.owned.append(OwnedTrait(trait_id, world.day))
        world.pathogen.owned_count[TRAITS[trait_id].tree] += 1
        self._applied.append(trait_id)
        return None

    def end_turn(self) -> TurnResult:
        self._require_running()
        world = self.world
        world.events_seen = len(world.events)
        for _ in range(world.params.turn_days):
            advance_day(world)
            if world.status is not Status.RUNNING:
                break
        world.turn += 1
        if world.status is Status.RUNNING and world.turn >= world.params.max_turns:
            world.status = Status.LOST_TIMEOUT
        result = TurnResult(
            turn=world.turn,
            applied=self._applied,
            rejected=self._rejected,
            events=visible_events(world),
            status=world.status,
        )
        self._applied = []
        self._rejected = []
        return result

    def step(self, purchases: list[str]) -> TurnResult:
        self._require_running()
        if isinstance(purchases, str):
            purchases = [purchases]
        for item in purchases or []:
            self.buy(item)
        return self.end_turn()

    def snapshot(self) -> World:
        return copy.deepcopy(self.world)

    def restore(self, snap: World) -> None:
        self.world = copy.deepcopy(snap)
        self._applied = []
        self._rejected = []
