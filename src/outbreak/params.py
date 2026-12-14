import operator
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    index: int
    surveillance_start: float
    surveillance_growth: float
    research_speed: float
    closure_air: float
    closure_sea: float
    closure_land: float
    counter_strength: float
    reaction_delay: int
    cost_inflation: float


_UPPER_INFLATION = {6: 0.25, 7: 0.5, 8: 0.75, 9: 1.0}


def _lerp(lo: float, hi: float, t: float) -> float:
    return lo * (1.0 - t) + hi * t


def make_level(index: int) -> Level:
    try:
        if isinstance(index, bool):
            raise TypeError
        index = operator.index(index)
    except TypeError:
        raise ValueError(f"level must be an integer from 0 to 9, got {index!r}") from None
    if not 0 <= index <= 9:
        raise ValueError(f"level must be an integer from 0 to 9, got {index!r}")
    t = index / 9
    return Level(
        index=index,
        surveillance_start=_lerp(0.05, 0.30, t),
        surveillance_growth=_lerp(0.0015, 0.004, t),
        research_speed=_lerp(0.7, 1.8, t),
        closure_air=_lerp(0.20, 0.03, t),
        closure_sea=_lerp(0.30, 0.05, t),
        closure_land=_lerp(0.40, 0.08, t),
        counter_strength=_lerp(0.5, 1.5, t),
        reaction_delay=round(_lerp(14, 2, t)),
        cost_inflation=_UPPER_INFLATION.get(index, 0.0),
    )


@dataclass(frozen=True)
class Params:
    turn_days: int = 12
    max_turns: int = 30
    ramp_days: int = 10
    start_points: float = 6.0
    base_infectivity: float = 1.0
    base_spread: float = 0.08
    seed_size: int = 10
    base_death: float = 0.01
    gain_decade: float = 4.0
    gain_infect: float = 20.0
    gain_death: float = 40.0
    gain_region: float = 1.5
    severity_bonus: float = 0.1
    mutation_prob: float = 0.002
    vis_base: float = 0.05
    vis_severity: float = 0.15
    vis_death: float = 3.0
    detect_base: float = 0.05
    lab_rate: float = 1.0
    base_requirement: float = 12000.0
    collapse_share: float = 0.6
    escalation: int = 1
    max_suppression: float = 0.8
    max_drag: float = 0.6
    health_threshold: float = 0.10
    funding_steps: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35)


DEFAULT_PARAMS = Params()
