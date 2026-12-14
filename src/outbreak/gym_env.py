import math

import gymnasium
import numpy as np
from gymnasium import spaces

from outbreak.game import Game
from outbreak.model import Status
from outbreak.params import DEFAULT_PARAMS, Params, make_level
from outbreak.seeds import load_seeds
from outbreak.traits import TRAITS
from outbreak.view import seat_view

MAX_REGIONS = 40
TRAIT_ORDER = list(TRAITS)
N_TRAITS = len(TRAIT_ORDER)
START_ACTIONS = range(0, MAX_REGIONS)
TRAIT_ACTIONS = range(MAX_REGIONS, MAX_REGIONS + N_TRAITS)
END_TURN = MAX_REGIONS + N_TRAITS
N_ACTIONS = END_TURN + 1
MAX_ILLEGAL_IN_A_ROW = 10

REGION_FEATURES = 17
GLOBAL_FEATURES = 25
TRAIT_FEATURES = 3
OBS_SIZE = MAX_REGIONS * REGION_FEATURES + GLOBAL_FEATURES + N_TRAITS * TRAIT_FEATURES
OBS_HIGH = 10.0

CHANNELS = ("land", "air", "sea")
FIT_TAGS = ("temperate", "cold", "hot", "poor", "wealthy", "urban", "rural")


def encode(view: dict, max_turns: int) -> np.ndarray:
    out = np.zeros(OBS_SIZE, dtype=np.float32)
    for region in view["regions"][:MAX_REGIONS]:
        base = region["id"] * REGION_FEATURES
        population = max(1, region["population"])
        out[base : base + REGION_FEATURES] = (
            1.0,
            math.log10(population) / 9.0,
            region["infected"] / population,
            region["dead"] / population,
            region["density"],
            region["importance"],
            region["wealth"] == "wealthy",
            region["setting"] == "urban",
            region["climate"] == "cold",
            region["climate"] == "hot",
            region["has_airport"],
            region["has_port"],
            region["air_open"],
            region["sea_open"],
            region["land_open"],
            region["standing"],
            region["infected"] + region["dead"] > 0,
        )
    pathogen = view["pathogen"]
    opponent = view["opponent"]
    world = view["world"]
    population = max(1, world["population"])
    offset = MAX_REGIONS * REGION_FEATURES
    values = [
        view["turn"] / max_turns,
        pathogen["points"] / 50.0,
        pathogen["infectivity"] / 5.0,
        pathogen["severity"] / 15.0,
        pathogen["lethality"] / 6.0,
        pathogen["visibility"],
        opponent["surveillance"],
        float(opponent["detected"]),
        opponent["cure_progress"],
        world["infected"] / population,
        world["dead"] / population,
        float(pathogen["start_region"] is None),
    ]
    values += [pathogen["rate"][c] / 5.0 for c in CHANNELS]
    values += [pathogen["leak"][c] for c in CHANNELS]
    values += [pathogen["fit"][t] for t in FIT_TAGS]
    out[offset : offset + GLOBAL_FEATURES] = values
    offset += GLOBAL_FEATURES
    owned = {o["trait"] for o in pathogen["owned"]}
    shop = {item["trait"]: item for item in view["shop"]}
    for index, trait in enumerate(TRAIT_ORDER):
        base = offset + index * TRAIT_FEATURES
        item = shop.get(trait)
        out[base] = trait in owned
        out[base + 1] = item["price"] / 50.0 if item else 0.0
        out[base + 2] = bool(item and item["purchasable"])
    return np.clip(out, 0.0, OBS_HIGH)


class OutbreakEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        level: int = 0,
        seeds: list[int] | None = None,
        params: Params = DEFAULT_PARAMS,
    ) -> None:
        super().__init__()
        self.level = make_level(level).index
        self.seeds = list(load_seeds()["train"] if seeds is None else seeds)
        if not self.seeds:
            raise ValueError("the seed list is empty; pass at least one map seed")
        self.params = params
        self.observation_space = spaces.Box(0.0, OBS_HIGH, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.game: Game | None = None
        self._preview = None
        self._map_seed = self.seeds[0]
        self._episode_level = self.level
        self._illegal = 0
        self._over = True

    def set_level(self, level: int) -> None:
        self.level = make_level(level).index

    def _world(self):
        return self.game.world if self.game is not None else self._preview

    def _observe(self) -> np.ndarray:
        return encode(seat_view(self._world(), "pathogen"), self.params.max_turns)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self._episode_level = make_level(options.get("level", self.level)).index
        if "map_seed" in options:
            self._map_seed = int(options["map_seed"])
        else:
            self._map_seed = int(self.seeds[int(self.np_random.integers(len(self.seeds)))])
        self._preview = Game.preview(self._map_seed, self._episode_level, self.params)
        self.game = None
        self._illegal = 0
        self._over = False
        return self._observe(), {"level": self._episode_level, "map_seed": self._map_seed}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        if self._over or self._preview is None:
            mask[END_TURN] = True
            return mask
        if self.game is None:
            mask[: len(self._preview.regions)] = True
            return mask
        for trait, _, ok in self.game.shop():
            if ok:
                mask[MAX_REGIONS + TRAIT_ORDER.index(trait)] = True
        mask[END_TURN] = True
        return mask

    def _finish(self, info: dict):
        world = self.game.world
        self._over = True
        won = world.status is Status.WON
        turns_left = max(0, self.params.max_turns - world.turn)
        reward = 0.9 + 0.1 * turns_left / self.params.max_turns if won else 0.0
        info.update(status=world.status.value, level=self._episode_level, map_seed=self._map_seed)
        return self._observe(), float(reward), True, False, info

    def step(self, action):
        if self._over:
            raise RuntimeError("the episode is over; call reset() before stepping again")
        action = int(action)
        info: dict = {"illegal": False}
        if self.game is not None and self.game.done:
            return self._finish(info)
        legal = 0 <= action < N_ACTIONS and bool(self.action_masks()[action])
        if not legal:
            info["illegal"] = True
            self._illegal += 1
            if self._illegal < MAX_ILLEGAL_IN_A_ROW:
                return self._observe(), 0.0, False, False, info
            action = 0 if self.game is None else END_TURN
        self._illegal = 0
        if self.game is None:
            self.game = Game.new(self._map_seed, self._episode_level, action, self.params)
            return self._observe(), 0.0, False, False, info
        if action == END_TURN:
            self.game.end_turn()
            if self.game.done:
                return self._finish(info)
            return self._observe(), 0.0, False, False, info
        self.game.buy(TRAIT_ORDER[action - MAX_REGIONS])
        return self._observe(), 0.0, False, False, info
