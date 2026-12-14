import random
from dataclasses import dataclass, field
from enum import Enum

from outbreak.params import Level, Params


class Wealth(str, Enum):
    POOR = "poor"
    WEALTHY = "wealthy"


class Setting(str, Enum):
    URBAN = "urban"
    RURAL = "rural"


class Climate(str, Enum):
    COLD = "cold"
    TEMPERATE = "temperate"
    HOT = "hot"


class Channel(str, Enum):
    LAND = "land"
    AIR = "air"
    SEA = "sea"


class Status(str, Enum):
    RUNNING = "running"
    WON = "won"
    LOST_CURE = "lost_cure"
    LOST_BURNOUT = "lost_burnout"
    LOST_TIMEOUT = "lost_timeout"


@dataclass
class Region:
    id: int
    name: str
    x: float
    y: float
    population: int
    healthy: int
    infected: int
    dead: int
    density: float
    wealth: Wealth
    setting: Setting
    climate: Climate
    importance: float
    has_airport: bool
    has_port: bool
    air_open: bool = True
    sea_open: bool = True
    land_open: bool = True
    labs_max: int = 1
    labs_active: int = 0
    suppression: float = 0.0
    lethality_relief: float = 0.0
    standing: bool = True
    actions_taken: set[str] = field(default_factory=set)
    ever_infected: bool = False

    def alive(self) -> int:
        return self.healthy + self.infected

    def infected_share(self) -> float:
        return self.infected / self.population if self.population else 0.0

    def dead_share(self) -> float:
        return self.dead / self.population if self.population else 0.0

    def is_open(self, channel: Channel) -> bool:
        if channel is Channel.AIR:
            return self.air_open
        if channel is Channel.SEA:
            return self.sea_open
        return self.land_open

    def check(self) -> None:
        assert self.healthy >= 0 and self.infected >= 0 and self.dead >= 0, self
        assert self.healthy + self.infected + self.dead == self.population, self


@dataclass
class Route:
    kind: Channel
    src: int
    dst: int
    traffic: float
    exposure: float = 0.0


@dataclass
class OwnedTrait:
    trait_id: str
    day: int
    mutated: bool = False


def base_rate() -> dict[str, float]:
    return {"land": 1.0, "air": 1.0, "sea": 1.0}


def base_leak() -> dict[str, float]:
    return {"land": 0.0, "air": 0.0, "sea": 0.0}


def base_fit() -> dict[str, float]:
    return {
        "temperate": 1.0,
        "cold": 0.5,
        "hot": 0.5,
        "poor": 1.0,
        "wealthy": 0.6,
        "urban": 1.0,
        "rural": 0.8,
    }


def base_owned_count() -> dict[str, int]:
    return {"spread": 0, "harm": 0, "resilience": 0}


@dataclass
class Pathogen:
    points: float
    start_region: int | None = None
    owned: list[OwnedTrait] = field(default_factory=list)
    owned_count: dict[str, int] = field(default_factory=base_owned_count)
    infectivity: float = 1.0
    severity: float = 0.0
    lethality: float = 0.0
    rate: dict[str, float] = field(default_factory=base_rate)
    fit: dict[str, float] = field(default_factory=base_fit)
    leak: dict[str, float] = field(default_factory=base_leak)
    requirement_mod: float = 0.0
    drag: float = 0.0
    visibility: float = 0.0
    income_mark: float = 1.0
    _owned_ids: set[str] = field(default_factory=set, repr=False, compare=False)

    def owns(self, trait_id: str) -> bool:
        if len(self._owned_ids) != len(self.owned):
            self._owned_ids = {o.trait_id for o in self.owned}
        return trait_id in self._owned_ids


@dataclass
class Authority:
    params: Level
    surveillance: float = 0.0
    detected: bool = False
    detected_day: int | None = None
    research_spent: float = 0.0
    research_requirement: float = 0.0
    pending: list[tuple[int, str, int]] = field(default_factory=list)
    funding_announced: int = 0

    def progress(self) -> float:
        if self.research_requirement <= 0:
            return 0.0
        return self.research_spent / self.research_requirement


@dataclass
class World:
    seed: int
    level: int
    params: Params
    regions: list[Region]
    routes: list[Route]
    pathogen: Pathogen
    authority: Authority
    rng: random.Random
    day: int = 0
    turn: int = 0
    status: Status = Status.RUNNING
    events: list[dict] = field(default_factory=list)
    events_seen: int = 0
    _population: int = field(default=0, repr=False, compare=False)
    _neighbours: dict | None = field(default=None, repr=False, compare=False)

    def world_population(self) -> int:
        if self._population <= 0:
            self._population = sum(r.population for r in self.regions)
        return self._population

    def neighbours(self) -> dict:
        if self._neighbours is None:
            out: dict = {c: {} for c in Channel}
            for route in self.routes:
                out[route.kind].setdefault(route.src, set()).add(route.dst)
                out[route.kind].setdefault(route.dst, set()).add(route.src)
            self._neighbours = {
                kind: {node: tuple(sorted(linked)) for node, linked in table.items()}
                for kind, table in out.items()
            }
        return self._neighbours

    def infected_share(self) -> float:
        total = self.world_population()
        return sum(r.infected for r in self.regions) / total if total else 0.0

    def dead_share(self) -> float:
        total = self.world_population()
        return sum(r.dead for r in self.regions) / total if total else 0.0

    def log(self, kind: str, region: int | None = None, detail: object = None) -> None:
        self.events.append({"day": self.day, "type": kind, "region": region, "detail": detail})
