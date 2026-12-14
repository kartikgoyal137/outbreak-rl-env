import math
from dataclasses import dataclass

from outbreak.model import Pathogen
from outbreak.params import Level, Params


@dataclass(frozen=True)
class Trait:
    id: str
    label: str
    tree: str
    base_cost: int
    requires: tuple[str, ...] = ()
    d_infectivity: float = 0.0
    d_severity: float = 0.0
    d_lethality: float = 0.0
    d_rate: tuple[tuple[str, float], ...] = ()
    d_fit: tuple[tuple[str, float], ...] = ()
    d_leak: tuple[tuple[str, float], ...] = ()
    d_requirement: float = 0.0
    d_drag: float = 0.0
    arms_counter: str | None = None


@dataclass(frozen=True)
class Counter:
    id: str
    threshold: float
    suppression: float


_ROMAN = {1: "I", 2: "II", 3: "III"}
CLOSED_BORDER_LEAK = {1: 0.15, 2: 0.35}


def _channel(name: str, word: str, costs: tuple[int, int]) -> list[Trait]:
    out = []
    for tier, (cost, delta) in enumerate(zip(costs, (1.0, 2.0)), start=1):
        out.append(
            Trait(
                id=f"{name}_{tier}",
                label=f"{word} spread {_ROMAN[tier]}",
                tree="spread",
                base_cost=cost,
                requires=(f"{name}_{tier - 1}",) if tier > 1 else (),
                d_rate=((name, delta),),
                d_leak=((name, CLOSED_BORDER_LEAK[tier]),),
                arms_counter=f"c_{name}_{tier}",
            )
        )
    return out


def _fit(name: str, word: str, tag: str, costs: tuple[int, ...], delta: float) -> list[Trait]:
    out = []
    for tier, cost in enumerate(costs, start=1):
        out.append(
            Trait(
                id=f"{name}_{tier}",
                label=f"{word} {_ROMAN[tier]}",
                tree="spread",
                base_cost=cost,
                requires=(f"{name}_{tier - 1}",) if tier > 1 else (),
                d_fit=((tag, delta),),
            )
        )
    return out


def _build_traits() -> dict[str, Trait]:
    traits: list[Trait] = []
    traits += _channel("land", "Land", (5, 9))
    traits += _channel("air", "Air", (7, 12))
    traits += _channel("sea", "Sea", (6, 11))
    traits += [
        Trait("contagion_1", "Contagion I", "spread", 8, d_infectivity=0.5),
        Trait("contagion_2", "Contagion II", "spread", 14, ("contagion_1",), d_infectivity=0.75),
    ]
    traits += _fit("cold", "Cold tolerance", "cold", (5, 8), 0.25)
    traits += _fit("heat", "Heat tolerance", "hot", (5, 8), 0.25)
    traits += _fit("wealth", "Wealth adaptation", "wealthy", (6, 10), 0.2)
    traits += _fit("rural", "Rural adaptation", "rural", (5,), 0.2)
    for tier, (cost, sev) in enumerate(((3, 2.0), (6, 3.0), (10, 4.0)), start=1):
        traits.append(
            Trait(
                id=f"severity_{tier}",
                label=f"Severity {_ROMAN[tier]}",
                tree="harm",
                base_cost=cost,
                requires=(f"severity_{tier - 1}",) if tier > 1 else (),
                d_infectivity=0.3,
                d_severity=sev,
            )
        )
    for tier, (cost, leth) in enumerate(((8, 1.0), (13, 2.0), (20, 3.0)), start=1):
        traits.append(
            Trait(
                id=f"lethality_{tier}",
                label=f"Lethality {_ROMAN[tier]}",
                tree="harm",
                base_cost=cost,
                requires=(f"lethality_{tier - 1}",) if tier > 1 else ("severity_1",),
                d_severity=2.0,
                d_lethality=leth,
            )
        )
    traits += [
        Trait("hardening_1", "Research hardening I", "resilience", 9, d_drag=0.15),
        Trait("hardening_2", "Research hardening II", "resilience", 15, ("hardening_1",), d_drag=0.25),
    ]
    for tier, cost in enumerate((10, 15, 22), start=1):
        traits.append(
            Trait(
                id=f"reshuffle_{tier}",
                label=f"Reshuffle {_ROMAN[tier]}",
                tree="resilience",
                base_cost=cost,
                requires=(f"reshuffle_{tier - 1}",) if tier > 1 else (),
                d_requirement=0.25,
            )
        )
    return {t.id: t for t in traits}


def _build_counters() -> dict[str, Counter]:
    out = {}
    for name in ("land", "air", "sea"):
        out[f"c_{name}_1"] = Counter(f"c_{name}_1", 0.05, 0.08)
        out[f"c_{name}_2"] = Counter(f"c_{name}_2", 0.15, 0.12)
    return out


TRAITS: dict[str, Trait] = _build_traits()
COUNTERS: dict[str, Counter] = _build_counters()
ARMED_BY: dict[str, str] = {t.arms_counter: t.id for t in TRAITS.values() if t.arms_counter}


def price(
    trait: Trait,
    pathogen: Pathogen,
    params: Params,
    level: Level,
    world_infected_share: float,
) -> int:
    base = trait.base_cost + params.escalation * pathogen.owned_count[trait.tree]
    scaled = base * (1.0 + level.cost_inflation * world_infected_share)
    return math.ceil(round(scaled, 9))
