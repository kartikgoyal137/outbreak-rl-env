import copy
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
from outbreak.traits import TRAITS, price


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


def advance_day(world: World) -> None:
    derive_stats(world)
    new_infected = spread_within(world)
    new_regions = seed_between(world)
    new_dead = apply_deaths(world)
    award_points(world, new_infected, new_dead, len(new_regions))
    maybe_mutate(world)
    update_surveillance_and_detection(world)
    run_rules(world)
    run_research(world)
    world.status = _end_status(world)
    world.day += 1


def current_price(world: World, trait_id: str) -> int:
    return price(
        TRAITS[trait_id],
        world.pathogen,
        world.params,
        world.authority.params,
        world.infected_share(),
    )


def rejection_reason(world: World, trait_id: object) -> str | None:
    if not isinstance(trait_id, str) or trait_id not in TRAITS:
        return "unknown_trait"
    pathogen = world.pathogen
    if pathogen.owns(trait_id):
        return "already_owned"
    if not all(pathogen.owns(req) for req in TRAITS[trait_id].requires):
        return "missing_prerequisite"
    if pathogen.points < current_price(world, trait_id):
        return "unaffordable"
    return None


class Game:
    def __init__(self, world: World) -> None:
        self.world = world

    @staticmethod
    def preview(seed: int, level: int, params: Params = DEFAULT_PARAMS) -> World:
        return generate_world(seed, level, params)

    @classmethod
    def new(
        cls, seed: int, level: int, start_region: int, params: Params = DEFAULT_PARAMS
    ) -> "Game":
        world = generate_world(seed, level, params)
        valid = isinstance(start_region, int) and not isinstance(start_region, bool)
        if not valid or not 0 <= start_region < len(world.regions):
            raise ValueError(
                f"start_region must be a region id from 0 to {len(world.regions) - 1}, got {start_region!r}"
            )
        infect(world.regions[start_region], params.seed_size)
        world.pathogen.start_region = start_region
        return cls(world)

    @property
    def done(self) -> bool:
        return self.world.status is not Status.RUNNING

    def shop(self) -> list[tuple[str, int, bool]]:
        world = self.world
        out = []
        for trait_id in TRAITS:
            if world.pathogen.owns(trait_id):
                continue
            out.append((trait_id, current_price(world, trait_id), rejection_reason(world, trait_id) is None))
        return out

    def step(self, purchases: list[str]) -> TurnResult:
        world = self.world
        if self.done:
            raise RuntimeError(f"game is over ({world.status.value}); no further turns can be played")
        world.events_seen = len(world.events)
        applied: list[str] = []
        rejected: list[tuple[str, str]] = []
        for item in purchases or []:
            reason = rejection_reason(world, item)
            if reason is not None:
                rejected.append((item if isinstance(item, str) else repr(item), reason))
                continue
            trait = TRAITS[item]
            world.pathogen.points -= current_price(world, item)
            world.pathogen.owned.append(OwnedTrait(item, world.day))
            world.pathogen.owned_count[trait.tree] += 1
            applied.append(item)
        for _ in range(world.params.turn_days):
            advance_day(world)
            if world.status is not Status.RUNNING:
                break
        world.turn += 1
        if world.status is Status.RUNNING and world.turn >= world.params.max_turns:
            world.status = Status.LOST_TIMEOUT
        return TurnResult(
            turn=world.turn,
            applied=applied,
            rejected=rejected,
            events=copy.deepcopy(world.events[world.events_seen :]),
            status=world.status,
        )

    def snapshot(self) -> World:
        return copy.deepcopy(self.world)

    def restore(self, snap: World) -> None:
        self.world = copy.deepcopy(snap)
