import random
from pathlib import Path
from typing import Callable, Protocol

from outbreak.game import Game, TurnResult
from outbreak.gamelog import make_header, record_turn, write_log
from outbreak.model import Status, World
from outbreak.params import DEFAULT_PARAMS, Params
from outbreak.view import seat_view

RESHUFFLE_AT = 0.6


class Bot(Protocol):
    name: str

    def choose_start(self, world: World) -> int: ...

    def next_purchase(self, game: Game) -> str | None: ...


def purchasable(view: dict, allowed: Callable[[dict], bool] = lambda item: True) -> list[dict]:
    return [item for item in view["shop"] if item["purchasable"] and allowed(item)]


def cheapest(items: list[dict]) -> str | None:
    if not items:
        return None
    return min(items, key=lambda item: (item["price"], item["trait"]))["trait"]


class PassBot:
    name = "pass"

    def choose_start(self, world: World) -> int:
        return 0

    def next_purchase(self, game: Game) -> str | None:
        return None


class RandomBot:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose_start(self, world: World) -> int:
        return self.rng.randrange(len(world.regions))

    def next_purchase(self, game: Game) -> str | None:
        if self.rng.random() >= 0.5:
            return None
        options = purchasable(seat_view(game.world, "pathogen"))
        if not options:
            return None
        return self.rng.choice(options)["trait"]


class ScriptBot:
    name = "script"

    def choose_start(self, world: World) -> int:
        regions = seat_view(world, "pathogen")["regions"]
        connected = [r for r in regions if r["wealth"] == "poor" and (r["has_airport"] or r["has_port"])]
        pool = connected or regions
        return max(pool, key=lambda r: (r["population"], -r["id"]))["id"]

    def next_purchase(self, game: Game) -> str | None:
        view = seat_view(game.world, "pathogen")
        if view["opponent"]["cure_progress"] >= RESHUFFLE_AT:
            choice = cheapest(purchasable(view, lambda item: item["trait"].startswith("reshuffle")))
            if choice is not None:
                return choice
        everywhere = view["world"]["regions_infected"] >= len(view["regions"])
        tree = "harm" if everywhere else "spread"
        return cheapest(purchasable(view, lambda item: item["tree"] == tree))


def _search_bot(seed: int) -> Bot:
    from outbreak.search import SearchBot

    return SearchBot()


BOTS: dict[str, Callable[[int], Bot]] = {
    "pass": lambda seed: PassBot(),
    "random": lambda seed: RandomBot(seed),
    "script": lambda seed: ScriptBot(),
    "search": _search_bot,
}

MAX_BUYS_PER_TURN = 26


def run_game(
    bot: Bot,
    seed: int,
    level: int,
    params: Params = DEFAULT_PARAMS,
    on_turn: Callable[[Game, TurnResult], None] | None = None,
    on_start: Callable[[Game], None] | None = None,
) -> Game:
    start = bot.choose_start(Game.preview(seed, level, params))
    game = Game.new(seed, level, start, params)
    if on_start is not None:
        on_start(game)
    while not game.done:
        for _ in range(MAX_BUYS_PER_TURN):
            choice = bot.next_purchase(game)
            if choice is None or game.buy(choice) is not None:
                break
        result = game.end_turn()
        if on_turn is not None:
            on_turn(game, result)
    return game


def play_game(
    bot: Bot,
    seed: int,
    level: int,
    params: Params = DEFAULT_PARAMS,
    log_path: str | Path | None = None,
) -> Status:
    if log_path is None:
        return run_game(bot, seed, level, params).world.status
    header: dict = {}
    turns: list[dict] = []
    game = run_game(
        bot,
        seed,
        level,
        params,
        on_turn=lambda g, result: turns.append(record_turn(g, result)),
        on_start=lambda g: header.update(make_header(g, bot.name)),
    )
    write_log(log_path, header, turns)
    return game.world.status
