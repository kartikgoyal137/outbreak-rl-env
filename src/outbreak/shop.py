from outbreak.model import World
from outbreak.traits import TRAITS, price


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


def shop(world: World) -> list[tuple[str, int, bool]]:
    out = []
    for trait_id in TRAITS:
        if world.pathogen.owns(trait_id):
            continue
        out.append((trait_id, current_price(world, trait_id), rejection_reason(world, trait_id) is None))
    return out
