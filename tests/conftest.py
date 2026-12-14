import random

import pytest

from outbreak.model import (
    Authority,
    Channel,
    Climate,
    Pathogen,
    Region,
    Route,
    Setting,
    Wealth,
    World,
)
from outbreak.params import Params, make_level

PINNED = Params(
    turn_days=12, max_turns=30, ramp_days=10, start_points=6.0, base_infectivity=1.0,
    base_spread=0.08, seed_size=10, base_death=0.01, gain_decade=4.0, gain_infect=20.0,
    gain_death=40.0, gain_region=1.5, severity_bonus=0.1, mutation_prob=0.002, vis_base=0.05,
    vis_severity=0.15, vis_death=3.0, detect_base=0.05, lab_rate=1.0, base_requirement=12000.0,
    collapse_share=0.6, escalation=1, max_suppression=0.8, max_drag=0.6, health_threshold=0.10,
    funding_steps=(0.0, 0.02, 0.05, 0.10, 0.20, 0.35),
)


def _region(index: int, name: str) -> Region:
    return Region(
        id=index, name=name, x=float(index), y=0.0, population=1_000_000,
        healthy=1_000_000, infected=0, dead=0, density=1.0, wealth=Wealth.POOR,
        setting=Setting.URBAN, climate=Climate.TEMPERATE, importance=1.0,
        has_airport=False, has_port=False,
    )


@pytest.fixture
def two_regions() -> World:
    return World(
        seed=0,
        level=0,
        params=PINNED,
        regions=[_region(0, "A"), _region(1, "B")],
        routes=[
            Route(Channel.LAND, 0, 1, 0.5),
            Route(Channel.LAND, 1, 0, 0.5),
        ],
        pathogen=Pathogen(points=PINNED.start_points),
        authority=Authority(params=make_level(0), research_requirement=PINNED.base_requirement),
        rng=random.Random(0),
    )


def set_infected(region: Region, share: float) -> None:
    region.infected = int(region.population * share)
    region.dead = 0
    region.healthy = region.population - region.infected
    region.ever_infected = region.infected > 0


def world_fingerprint(world: World) -> tuple:
    return (
        tuple(
            (
                r.healthy, r.infected, r.dead, r.air_open, r.sea_open, r.land_open, r.labs_active,
                r.suppression, r.lethality_relief, r.standing, tuple(sorted(r.actions_taken)),
            )
            for r in world.regions
        ),
        tuple(world.authority.pending),
        tuple(sorted(world.pathogen.owned_count.items())),
        tuple(rt.exposure for rt in world.routes),
        world.pathogen.points,
        tuple(o.trait_id for o in world.pathogen.owned),
        world.day,
        world.authority.research_spent,
        world.authority.detected,
        world.status,
        world.rng.getstate(),
    )
