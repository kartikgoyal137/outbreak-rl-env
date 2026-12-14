import math
import random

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
from outbreak.params import DEFAULT_PARAMS, Params, make_level

MIN_SPACING = 0.08
ISOLATED_TRAFFIC = (0.02, 0.05)
LAND_TRAFFIC = 0.5
AIR_TRAFFIC = (0.1, 0.3)
SEA_TRAFFIC = (0.05, 0.2)


def _place_points(rng: random.Random, n: int) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    spacing = MIN_SPACING
    attempts = 0
    while len(points) < n:
        candidate = (rng.random(), rng.random())
        attempts += 1
        if all(math.dist(candidate, p) >= spacing for p in points):
            points.append(candidate)
            attempts = 0
        elif attempts > 2000:
            spacing *= 0.9
            attempts = 0
    return points


def _make_region(rng: random.Random, index: int, point: tuple[float, float]) -> Region:
    population = int(10 ** rng.uniform(6.0, 8.5))
    density = rng.uniform(0.5, 1.5)
    wealthy = rng.random() < 0.35
    urban = rng.random() < 0.5
    roll = rng.random()
    climate = Climate.COLD if roll < 0.25 else Climate.TEMPERATE if roll < 0.75 else Climate.HOT
    importance = rng.uniform(0.9, 1.5) if wealthy else rng.uniform(0.5, 1.1)
    labs_max = rng.randint(4, 6) if wealthy else rng.randint(1, 3)
    return Region(
        id=index,
        name=f"R{index:02d}",
        x=point[0],
        y=point[1],
        population=population,
        healthy=population,
        infected=0,
        dead=0,
        density=density,
        wealth=Wealth.WEALTHY if wealthy else Wealth.POOR,
        setting=Setting.URBAN if urban else Setting.RURAL,
        climate=climate,
        importance=importance,
        has_airport=False,
        has_port=False,
        labs_max=labs_max,
    )


class _RouteBuilder:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.routes: list[Route] = []
        self.keys: set[tuple[Channel, int, int]] = set()

    def add_pair(self, kind: Channel, a: int, b: int, lo: float, hi: float) -> None:
        for src, dst in ((a, b), (b, a)):
            if src == dst or (kind, src, dst) in self.keys:
                continue
            self.keys.add((kind, src, dst))
            self.routes.append(Route(kind=kind, src=src, dst=dst, traffic=self.rng.uniform(lo, hi)))


def _components(n: int, routes: list[Route]) -> list[set[int]]:
    neighbours: dict[int, set[int]] = {i: set() for i in range(n)}
    for rt in routes:
        neighbours[rt.src].add(rt.dst)
        neighbours[rt.dst].add(rt.src)
    seen: set[int] = set()
    out: list[set[int]] = []
    for start in range(n):
        if start in seen:
            continue
        comp = {start}
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for nxt in sorted(neighbours[node]):
                if nxt not in comp:
                    comp.add(nxt)
                    frontier.append(nxt)
        seen |= comp
        out.append(comp)
    return out


def _distance(regions: list[Region], a: int, b: int) -> float:
    return math.dist((regions[a].x, regions[a].y), (regions[b].x, regions[b].y))


def generate_world(seed: int, level: int, params: Params = DEFAULT_PARAMS) -> World:
    level_params = make_level(level)
    level = level_params.index
    rng = random.Random(seed)
    n = rng.randint(30, 40)
    points = _place_points(rng, n)
    regions = [_make_region(rng, i, points[i]) for i in range(n)]

    isolated_count = max(3, round(0.12 * n))
    isolated = sorted(rng.sample(range(n), isolated_count))
    isolated_set = set(isolated)
    mainland = [i for i in range(n) if i not in isolated_set]

    builder = _RouteBuilder(rng)

    for i in mainland:
        nearest = sorted((j for j in mainland if j != i), key=lambda j: (_distance(regions, i, j), j))[:3]
        for j in nearest:
            builder.add_pair(Channel.LAND, i, j, LAND_TRAFFIC, LAND_TRAFFIC)

    ranked = sorted(mainland, key=lambda i: (-regions[i].population * regions[i].importance, i))
    airports = sorted(ranked[: max(2, math.ceil(0.35 * len(mainland)))])
    for i in airports:
        regions[i].has_airport = True
    for i in airports:
        others = [j for j in airports if j != i]
        count = min(rng.randint(3, 5), len(others))
        for j in rng.sample(others, count):
            builder.add_pair(Channel.AIR, i, j, *AIR_TRAFFIC)

    ports = [i for i in mainland if rng.random() < 0.55]
    for i in ranked:
        if len(ports) >= 2:
            break
        if i not in ports:
            ports.append(i)
    ports.sort()
    for i in ports:
        regions[i].has_port = True
    for i in ports:
        others = [j for j in ports if j != i]
        count = min(rng.randint(2, 4), len(others))
        for j in rng.sample(others, count):
            builder.add_pair(Channel.SEA, i, j, *SEA_TRAFFIC)

    for i in isolated:
        regions[i].has_port = True
        count = min(rng.randint(1, 2), len(ports))
        for j in rng.sample(ports, count):
            builder.add_pair(Channel.SEA, i, j, *ISOLATED_TRAFFIC)

    components = _components(n, builder.routes)
    components.sort(key=lambda c: (-len(c), min(c)))
    main = set(components[0])
    for comp in components[1:]:
        candidates = sorted(i for i in comp if i not in isolated_set) or sorted(comp)
        targets = sorted(i for i in main if i not in isolated_set) or sorted(main)
        a, b = min(
            ((i, j) for i in candidates for j in targets),
            key=lambda pair: (_distance(regions, pair[0], pair[1]), pair),
        )
        regions[a].has_port = True
        regions[b].has_port = True
        builder.add_pair(Channel.SEA, a, b, *SEA_TRAFFIC)
        main |= comp

    return World(
        seed=seed,
        level=level,
        params=params,
        regions=regions,
        routes=builder.routes,
        pathogen=Pathogen(points=params.start_points),
        authority=Authority(
            params=level_params,
            surveillance=level_params.surveillance_start,
            research_requirement=params.base_requirement,
        ),
        rng=rng,
    )
