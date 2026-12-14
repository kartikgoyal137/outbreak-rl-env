import dataclasses
import json
from enum import Enum
from pathlib import Path

import outbreak
from outbreak.game import Game, TurnResult
from outbreak.model import World
from outbreak.view import seat_view

LOG_VERSION = 1
STATIC_REGION_FIELDS = (
    "id", "name", "x", "y", "population", "density", "wealth", "setting", "climate",
    "importance", "has_airport", "has_port", "labs_max",
)


def _plain(obj: object) -> object:
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _plain(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
            if f.name != "rng" and not f.name.startswith("_")
        }
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return [_plain(v) for v in sorted(obj)]
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def world_to_dict(world: World) -> dict:
    out = _plain(world)
    out.pop("params", None)
    out["authority"].pop("params", None)
    return out


def make_header(game: Game, player: str) -> dict:
    world = game.world
    return {
        "log_version": LOG_VERSION,
        "env_version": outbreak.__version__,
        "seed": world.seed,
        "level": world.level,
        "player": player,
        "start_region": world.pathogen.start_region,
        "params": _plain(world.params),
        "level_params": _plain(world.authority.params),
        "map": {
            "regions": [
                {name: _plain(getattr(region, name)) for name in STATIC_REGION_FIELDS}
                for region in world.regions
            ],
            "routes": [
                {"kind": rt.kind.value, "src": rt.src, "dst": rt.dst, "traffic": rt.traffic}
                for rt in world.routes
            ],
        },
    }


def record_turn(game: Game, result: TurnResult, extras: dict | None = None) -> dict:
    record = {
        "turn": result.turn,
        "day": game.world.day,
        "purchases": {
            "applied": list(result.applied),
            "rejected": [list(pair) for pair in result.rejected],
        },
        "events": _plain(game.world.events[game.world.events_seen :]),
        "status": result.status.value,
        "true_state": world_to_dict(game.world),
        "view": seat_view(game.world, "pathogen"),
        "summary": None,
        "tool_calls": [],
        "reasoning": None,
    }
    for key in ("summary", "tool_calls", "reasoning"):
        if extras and key in extras:
            record[key] = extras[key]
    return record


def write_log(path: str | Path, header: dict, turns: list[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"header": header, "turns": turns}))


def read_log(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    version = data.get("header", {}).get("log_version") if isinstance(data, dict) else None
    if version != LOG_VERSION:
        raise ValueError(f"unsupported game log version {version!r}; this build reads version {LOG_VERSION}")
    return data
