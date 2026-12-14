import json
from pathlib import Path

from outbreak.metrics import sweep

SEED_FILE = Path(__file__).parent / "data" / "seeds.json"


def find_winnable_seeds(candidates: list[int], level: int = 0, workers: int = 1) -> list[int]:
    stats = sweep("search", [level], list(candidates), workers=workers)
    return [s.seed for s in stats if s.status == "won"]


def write_seed_file(winnable: list[int], eval_count: int, path: Path | None = None) -> dict[str, list[int]]:
    ordered = sorted(set(winnable))
    if len(ordered) <= eval_count:
        raise ValueError(
            f"need more than {eval_count} winnable seeds to split train and eval, got {len(ordered)}"
        )
    data = {"train": ordered[:-eval_count], "eval": ordered[-eval_count:]}
    target = SEED_FILE if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data))
    return data


def load_seeds() -> dict[str, list[int]]:
    if not SEED_FILE.exists():
        raise FileNotFoundError(
            f"no seed list at {SEED_FILE}; generate it with: python -m outbreak seeds"
        )
    data = json.loads(SEED_FILE.read_text())
    return {"train": list(data["train"]), "eval": list(data["eval"])}
