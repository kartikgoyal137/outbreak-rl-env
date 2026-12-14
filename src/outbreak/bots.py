import random
from pathlib import Path
from typing import Callable, Protocol

from outbreak.game import Game
from outbreak.gamelog import make_header, record_turn, write_log
from outbreak.model import Status, World
from outbreak.params import DEFAULT_PARAMS, Params
from outbreak.view import seat_view

RESHUFFLE_AT = 0.6


class Bot(Protocol):
    name: str

    def choose_start(self, world: World) -> int: ...

    def act(self, game: Game) -> list[str]: ...


class _Wallet:
    def __init__(self, view: dict) -> None:
        self.points = view["pathogen"]["points"]
        self.owned = {o["trait"] for o in view["pathogen"]["owned"]}
        self.items = {s["trait"]: s for s in view["shop"]}
        self.picked: list[str] = []
        self.extra: dict[str, int] = {}

    def price(self, trait: str) -> int:
        item = self.items[trait]
        return item["price"] + self.extra.get(item["tree"], 0)

    def options(self, allowed: Callable[[dict], bool]) -> list[str]:
        out = []
        for trait, item in self.items.items():
            if trait in self.owned or not allowed(item):
                continue
            if not all(req in self.owned for req in item["requires"]):
                continue
            if self.price(trait) <= self.points:
                out.append(trait)
        return out

    def buy(self, trait: str) -> None:
        self.points -= self.price(trait)
        tree = self.items[trait]["tree"]
        self.extra[tree] = self.extra.get(tree, 0) + 1
        self.owned.add(trait)
        self.picked.append(trait)


class RandomBot:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose_start(self, world: World) -> int:
        return self.rng.randrange(len(world.regions))

    def act(self, game: Game) -> list[str]:
        wallet = _Wallet(seat_view(game.world, "pathogen"))
        while self.rng.random() < 0.5:
            options = wallet.options(lambda item: True)
            if not options:
                break
            wallet.buy(self.rng.choice(options))
        return wallet.picked


class ScriptBot:
    name = "script"

    def choose_start(self, world: World) -> int:
        regions = seat_view(world, "pathogen")["regions"]
        connected = [r for r in regions if r["wealth"] == "poor" and (r["has_airport"] or r["has_port"])]
        pool = connected or regions
        return max(pool, key=lambda r: (r["population"], -r["id"]))["id"]

    def act(self, game: Game) -> list[str]:
        view = seat_view(game.world, "pathogen")
        wallet = _Wallet(view)
        if view["opponent"]["cure_progress"] >= RESHUFFLE_AT:
            options = wallet.options(lambda item: item["trait"].startswith("reshuffle"))
            if options:
                wallet.buy(min(options, key=lambda t: (wallet.price(t), t)))
        everywhere = view["world"]["regions_infected"] >= len(view["regions"])
        if everywhere:
            allowed = lambda item: item["tree"] == "harm"
        else:
            allowed = lambda item: item["tree"] == "spread"
        while True:
            options = wallet.options(allowed)
            if not options:
                break
            wallet.buy(min(options, key=lambda t: (wallet.price(t), t)))
        return wallet.picked


BOTS: dict[str, Callable[[int], Bot]] = {
    "random": lambda seed: RandomBot(seed),
    "script": lambda seed: ScriptBot(),
}


def play_game(
    bot: Bot,
    seed: int,
    level: int,
    params: Params = DEFAULT_PARAMS,
    log_path: str | Path | None = None,
) -> Status:
    start = bot.choose_start(Game.preview(seed, level, params))
    game = Game.new(seed, level, start, params)
    header = make_header(game, bot.name) if log_path is not None else None
    turns: list[dict] = []
    while not game.done:
        result = game.step(bot.act(game))
        if log_path is not None:
            turns.append(record_turn(game, result))
    if log_path is not None:
        write_log(log_path, header, turns)
    return game.world.status
