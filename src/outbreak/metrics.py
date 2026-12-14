import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from outbreak.bots import BOTS, Bot, run_game
from outbreak.game import Game, TurnResult
from outbreak.params import DEFAULT_PARAMS, Params


@dataclass(frozen=True)
class GameStats:
    seed: int
    level: int
    status: str
    turns: int
    detected_turn: int | None
    all_infected_turn: int | None
    final_infected_share: float
    final_dead_share: float
    cure_progress: float
    bought: tuple[str, ...]


def play_with_stats(bot: Bot, seed: int, level: int, params: Params = DEFAULT_PARAMS) -> GameStats:
    marks: dict[str, int] = {}

    def on_turn(game: Game, result: TurnResult) -> None:
        world = game.world
        if "all" not in marks and all(r.ever_infected for r in world.regions):
            marks["all"] = result.turn

    game = run_game(bot, seed, level, params, on_turn=on_turn)
    world = game.world
    detected_day = world.authority.detected_day
    return GameStats(
        seed=seed,
        level=level,
        status=world.status.value,
        turns=world.turn,
        detected_turn=None if detected_day is None else detected_day // params.turn_days + 1,
        all_infected_turn=marks.get("all"),
        final_infected_share=world.infected_share(),
        final_dead_share=world.dead_share(),
        cure_progress=world.authority.progress() if world.authority.detected else 0.0,
        bought=tuple(o.trait_id for o in world.pathogen.owned if not o.mutated),
    )


def _job(job: tuple[str, int, int, Params]) -> GameStats:
    bot_name, seed, level, params = job
    return play_with_stats(BOTS[bot_name](seed), seed, level, params)


def sweep(
    bot_name: str,
    levels: list[int],
    seeds: list[int],
    params: Params = DEFAULT_PARAMS,
    workers: int = 1,
) -> list[GameStats]:
    if bot_name not in BOTS:
        raise ValueError(f"unknown bot {bot_name!r}; choose from {sorted(BOTS)}")
    jobs = [(bot_name, seed, level, params) for level in levels for seed in seeds]
    if workers <= 1:
        return [_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_job, jobs, chunksize=1))


def _median(values: list[int], games: int) -> float | None:
    if len(values) * 2 <= games:
        return None
    return statistics.median(values)


def summarise(stats: list[GameStats]) -> list[dict]:
    rows = []
    for level in sorted({s.level for s in stats}):
        group = [s for s in stats if s.level == level]
        games = len(group)
        wins = sum(s.status == "won" for s in group)
        rows.append(
            {
                "level": level,
                "games": games,
                "wins": wins,
                "win_rate": wins / games,
                "timeouts": sum(s.status == "lost_timeout" for s in group),
                "cures": sum(s.status == "lost_cure" for s in group),
                "burnouts": sum(s.status == "lost_burnout" for s in group),
                "median_detected_turn": _median(
                    [s.detected_turn for s in group if s.detected_turn is not None], games
                ),
                "median_all_infected_turn": _median(
                    [s.all_infected_turn for s in group if s.all_infected_turn is not None], games
                ),
                "median_turns": statistics.median(s.turns for s in group),
                "mean_bought": sum(len(s.bought) for s in group) / games,
            }
        )
    return rows


COLUMNS = (
    "level", "games", "wins", "timeouts", "cures", "burnouts",
    "median_detected_turn", "median_all_infected_turn", "median_turns", "mean_bought",
)


def format_table(rows: list[dict]) -> str:
    def cell(value: object) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.1f}"
        return str(value)

    lines = [" ".join(COLUMNS)]
    lines += [" ".join(cell(row[name]) for name in COLUMNS) for row in rows]
    return "\n".join(lines)
