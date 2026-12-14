from outbreak.model import Channel, Region, Wealth, World
from outbreak.traits import ARMED_BY, COUNTERS

CLOSURES = (
    ("close_air", Channel.AIR),
    ("close_sea", Channel.SEA),
    ("close_land", Channel.LAND),
)
HEALTH_SUPPRESSION = {Wealth.POOR: 0.10, Wealth.WEALTHY: 0.20}
HEALTH_RELIEF = {Wealth.POOR: 0.3, Wealth.WEALTHY: 0.6}


def compute_visibility(world: World) -> float:
    params = world.params
    population = world.world_population()
    if population <= 0:
        return 0.0
    per_infected = params.vis_base + params.vis_severity * world.pathogen.severity
    total = 0.0
    for region in world.regions:
        weight = region.importance * region.population / population
        total += weight * (
            region.infected_share() * per_infected + params.vis_death * region.dead_share()
        )
    return total


def observed_share(world: World, region: Region) -> float:
    return region.infected_share() * world.authority.surveillance


def update_surveillance_and_detection(world: World) -> bool:
    authority = world.authority
    level = authority.params
    authority.surveillance = min(
        1.0, level.surveillance_start + level.surveillance_growth * world.day
    )
    visibility = compute_visibility(world)
    world.pathogen.visibility = visibility
    if authority.detected:
        return False
    if visibility >= world.params.detect_base * (1.0 - authority.surveillance):
        authority.detected = True
        authority.detected_day = world.day
        world.log("detected", None, None)
        return True
    return False


def _neighbours(world: World) -> dict[Channel, dict[int, set[int]]]:
    out: dict[Channel, dict[int, set[int]]] = {c: {} for c in Channel}
    for route in world.routes:
        out[route.kind].setdefault(route.src, set()).add(route.dst)
        out[route.kind].setdefault(route.dst, set()).add(route.src)
    return out


def _closure_threshold(world: World, channel: Channel) -> float:
    level = world.authority.params
    if channel is Channel.AIR:
        return level.closure_air
    if channel is Channel.SEA:
        return level.closure_sea
    return level.closure_land


def _has_facility(region: Region, channel: Channel) -> bool:
    if channel is Channel.AIR:
        return region.has_airport
    if channel is Channel.SEA:
        return region.has_port
    return True


def _collapse(world: World, region: Region) -> None:
    region.standing = False
    region.labs_active = 0
    region.suppression = 0.0
    region.lethality_relief = 0.0
    region.actions_taken.add("collapse")
    world.authority.pending = [p for p in world.authority.pending if p[2] != region.id]
    world.log("collapse", region.id, None)


def _triggered(world: World, region: Region, neighbours, alarm: float, dead_share: float) -> list[str]:
    params = world.params
    out: list[str] = []
    for rule, channel in CLOSURES:
        if not _has_facility(region, channel):
            continue
        threshold = _closure_threshold(world, channel)
        linked = neighbours[channel].get(region.id, ())
        nearby = max((observed_share(world, world.regions[j]) for j in linked), default=0.0)
        if nearby >= threshold or dead_share >= threshold:
            out.append(rule)
    own = observed_share(world, region)
    for counter in COUNTERS.values():
        if world.pathogen.owns(ARMED_BY[counter.id]) and own >= counter.threshold:
            out.append(f"counter:{counter.id}")
    if own >= params.health_threshold:
        out.append("health")
    for k, step in enumerate(params.funding_steps, start=1):
        if alarm < step:
            break
        if k > 1 and f"fund:{k - 1}" not in region.actions_taken:
            break
        out.append(f"fund:{k}")
    return out


def _apply(world: World, region: Region, rule: str) -> None:
    params = world.params
    level = world.authority.params
    if rule == "close_air":
        region.air_open = False
    elif rule == "close_sea":
        region.sea_open = False
    elif rule == "close_land":
        region.land_open = False
    elif rule.startswith("counter:"):
        counter = COUNTERS[rule.split(":", 1)[1]]
        region.suppression = min(
            params.max_suppression, region.suppression + counter.suppression * level.counter_strength
        )
    elif rule == "health":
        region.suppression = min(
            params.max_suppression, region.suppression + HEALTH_SUPPRESSION[region.wealth]
        )
        region.lethality_relief += HEALTH_RELIEF[region.wealth]
    elif rule.startswith("fund:"):
        region.labs_active = min(region.labs_max, region.labs_active + 1)
        step = int(rule.split(":", 1)[1])
        if step > world.authority.funding_announced:
            world.authority.funding_announced = step
            world.log("funding", None, step)
    region.actions_taken.add(rule)
    world.log("action", region.id, rule)


def run_rules(world: World) -> None:
    params = world.params
    authority = world.authority
    for region in world.regions:
        if region.standing and region.dead_share() >= params.collapse_share:
            _collapse(world, region)
    if not authority.detected:
        return
    neighbours = _neighbours(world)
    dead_share = world.dead_share()
    alarm = max(compute_visibility(world), dead_share)
    queued = {(rule, region_id) for _, rule, region_id in authority.pending}
    for region in world.regions:
        if not region.standing:
            continue
        for rule in _triggered(world, region, neighbours, alarm, dead_share):
            if rule in region.actions_taken or (rule, region.id) in queued:
                continue
            authority.pending.append((world.day + authority.params.reaction_delay, rule, region.id))
            queued.add((rule, region.id))
    still_waiting: list[tuple[int, str, int]] = []
    for effective_day, rule, region_id in authority.pending:
        region = world.regions[region_id]
        if not region.standing:
            continue
        if effective_day <= world.day:
            _apply(world, region, rule)
        else:
            still_waiting.append((effective_day, rule, region_id))
    authority.pending = still_waiting


def run_research(world: World) -> None:
    params = world.params
    authority = world.authority
    authority.research_requirement = params.base_requirement * (1.0 + world.pathogen.requirement_mod)
    if not authority.detected:
        return
    capacity = 0.0
    for region in world.regions:
        if not region.standing or region.population <= 0:
            continue
        capacity += region.labs_active * params.lab_rate * region.alive() / region.population
    authority.research_spent += authority.params.research_speed * (1.0 - world.pathogen.drag) * capacity
