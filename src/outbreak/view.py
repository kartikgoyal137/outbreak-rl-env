import copy

from outbreak.model import Region, World
from outbreak.shop import shop
from outbreak.traits import TRAITS

HIDDEN_RULE_PREFIXES = ("fund:",)


def _visible_rule(rule: object) -> bool:
    return not (isinstance(rule, str) and rule.startswith(HIDDEN_RULE_PREFIXES))


def _visible_event(event: dict) -> bool:
    return event.get("type") != "action" or _visible_rule(event.get("detail"))


def visible_events(world: World) -> list[dict]:
    return [copy.deepcopy(e) for e in world.events[world.events_seen :] if _visible_event(e)]


def _region_view(region: Region) -> dict:
    return {
        "id": region.id,
        "name": region.name,
        "population": region.population,
        "healthy": region.healthy,
        "infected": region.infected,
        "dead": region.dead,
        "density": region.density,
        "wealth": region.wealth.value,
        "setting": region.setting.value,
        "climate": region.climate.value,
        "importance": region.importance,
        "has_airport": region.has_airport,
        "has_port": region.has_port,
        "air_open": region.air_open,
        "sea_open": region.sea_open,
        "land_open": region.land_open,
        "standing": region.standing,
        "actions": sorted(a for a in region.actions_taken if _visible_rule(a)),
    }


def _pathogen_view(world: World) -> dict:
    pathogen = world.pathogen
    authority = world.authority
    return {
        "turn": world.turn,
        "day": world.day,
        "status": world.status.value,
        "turns_left": max(0, world.params.max_turns - world.turn),
        "pathogen": {
            "points": pathogen.points,
            "start_region": pathogen.start_region,
            "infectivity": pathogen.infectivity,
            "severity": pathogen.severity,
            "lethality": pathogen.lethality,
            "rate": dict(pathogen.rate),
            "fit": dict(pathogen.fit),
            "leak": dict(pathogen.leak),
            "visibility": pathogen.visibility,
            "owned": [
                {"trait": o.trait_id, "day": o.day, "mutated": o.mutated} for o in pathogen.owned
            ],
        },
        "shop": [
            {
                "trait": trait_id,
                "label": TRAITS[trait_id].label,
                "tree": TRAITS[trait_id].tree,
                "price": cost,
                "requires": list(TRAITS[trait_id].requires),
                "purchasable": purchasable,
            }
            for trait_id, cost, purchasable in shop(world)
        ],
        "opponent": {
            "surveillance": authority.surveillance,
            "detected": authority.detected,
            "cure_progress": authority.progress() if authority.detected else 0.0,
        },
        "world": {
            "population": world.world_population(),
            "healthy": sum(r.healthy for r in world.regions),
            "infected": sum(r.infected for r in world.regions),
            "dead": sum(r.dead for r in world.regions),
            "regions_infected": sum(1 for r in world.regions if r.ever_infected),
        },
        "regions": [_region_view(r) for r in world.regions],
        "routes": [
            {"kind": rt.kind.value, "src": rt.src, "dst": rt.dst, "traffic": rt.traffic}
            for rt in world.routes
        ],
        "events": visible_events(world),
    }


def seat_view(world: World, seat: str) -> dict:
    if seat == "pathogen":
        return _pathogen_view(world)
    if seat == "cure":
        raise NotImplementedError("the cure seat is not implemented yet")
    raise ValueError(f"unknown seat {seat!r}; expected 'pathogen' or 'cure'")
