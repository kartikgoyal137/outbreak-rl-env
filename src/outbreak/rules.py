import math
import random

from outbreak.model import OwnedTrait, Region, World, base_fit, base_leak, base_rate
from outbreak.traits import TRAITS


def stochastic_round(x: float, rng: random.Random) -> int:
    if x <= 0:
        rng.random()
        return 0
    whole = math.floor(x)
    return int(whole) + (1 if rng.random() < x - whole else 0)


def infect(region: Region, n: int) -> int:
    moved = max(0, min(n, region.healthy))
    region.healthy -= moved
    region.infected += moved
    if moved > 0:
        region.ever_infected = True
    return moved


def derive_stats(world: World) -> None:
    params = world.params
    pathogen = world.pathogen
    infectivity = params.base_infectivity
    severity = 0.0
    lethality = 0.0
    rate = base_rate()
    fit = base_fit()
    leak = base_leak()
    requirement_mod = 0.0
    drag = 0.0
    for owned in pathogen.owned:
        trait = TRAITS[owned.trait_id]
        age = world.day - owned.day
        scale = 1.0 if params.ramp_days <= 0 else max(0.0, min(1.0, age / params.ramp_days))
        infectivity += trait.d_infectivity * scale
        severity += trait.d_severity * scale
        lethality += trait.d_lethality * scale
        for channel, delta in trait.d_rate:
            rate[channel] += delta * scale
        for tag, delta in trait.d_fit:
            fit[tag] += delta * scale
        for channel, delta in trait.d_leak:
            leak[channel] += delta * scale
        requirement_mod += trait.d_requirement
        drag += trait.d_drag * scale
    pathogen.infectivity = infectivity
    pathogen.severity = severity
    pathogen.lethality = lethality
    pathogen.rate = rate
    pathogen.fit = fit
    pathogen.leak = leak
    pathogen.requirement_mod = requirement_mod
    pathogen.drag = min(params.max_drag, drag)


def spread_within(world: World) -> int:
    params = world.params
    pathogen = world.pathogen
    total = 0
    for region in world.regions:
        if region.infected == 0 or region.healthy == 0:
            continue
        fit = (
            pathogen.fit[region.climate.value]
            * pathogen.fit[region.setting.value]
            * pathogen.fit[region.wealth.value]
        )
        beta = params.base_spread * pathogen.infectivity * region.density * fit * (1.0 - region.suppression)
        expected = beta * region.infected * region.healthy / region.alive()
        total += infect(region, stochastic_round(expected, world.rng))
    return total


def seed_between(world: World) -> list[int]:
    params = world.params
    pathogen = world.pathogen
    newly: list[int] = []
    for route in world.routes:
        src = world.regions[route.src]
        dst = world.regions[route.dst]
        if src.infected == 0:
            continue
        flow = 1.0
        if not src.is_open(route.kind) or not dst.is_open(route.kind):
            flow = pathogen.leak[route.kind.value]
            if flow <= 0.0:
                continue
        route.exposure += (
            flow * route.traffic * pathogen.rate[route.kind.value] * src.infected / src.population
        )
        while route.exposure >= 1.0:
            route.exposure -= 1.0
            first = not dst.ever_infected
            moved = infect(dst, params.seed_size)
            if first and moved > 0:
                newly.append(dst.id)
                world.log("region_infected", dst.id, route.kind.value)
    return newly


def apply_deaths(world: World) -> int:
    params = world.params
    pathogen = world.pathogen
    total = 0
    for region in world.regions:
        if region.infected == 0:
            continue
        effective = max(0.0, pathogen.lethality - region.lethality_relief)
        if effective <= 0:
            continue
        expected = params.base_death * effective * region.infected
        died = min(region.infected, stochastic_round(expected, world.rng))
        region.infected -= died
        region.dead += died
        total += died
    return total


def award_points(world: World, new_infected: int, new_dead: int, new_regions: int) -> None:
    params = world.params
    pathogen = world.pathogen
    population = world.world_population()
    if population <= 0:
        return
    bonus = 1.0 + params.severity_bonus * pathogen.severity
    cases = sum(r.infected + r.dead for r in world.regions)
    reached = math.log10(max(cases, 1))
    if reached > pathogen.income_mark:
        pathogen.points += params.gain_decade * (reached - pathogen.income_mark) * bonus
        pathogen.income_mark = reached
    pathogen.points += (
        params.gain_infect * (new_infected / population) * bonus
        + params.gain_death * (new_dead / population)
        + params.gain_region * new_regions
    )


def maybe_mutate(world: World) -> str | None:
    pathogen = world.pathogen
    if world.rng.random() >= world.params.mutation_prob:
        return None
    eligible = [
        trait.id
        for trait in TRAITS.values()
        if trait.tree == "harm"
        and not pathogen.owns(trait.id)
        and all(pathogen.owns(req) for req in trait.requires)
    ]
    if not eligible:
        return None
    chosen = world.rng.choice(eligible)
    pathogen.owned.append(OwnedTrait(chosen, world.day, mutated=True))
    world.log("mutation", None, chosen)
    return chosen
