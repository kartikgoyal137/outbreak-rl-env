import argparse
import sys

from sb3_contrib import MaskablePPO

from outbreak.gym_env import OutbreakEnv
from outbreak.seeds import load_seeds


def play(model: MaskablePPO, level: int, map_seed: int) -> bool:
    env = OutbreakEnv(level=level, seeds=[map_seed])
    obs, _ = env.reset(seed=0, options={"map_seed": map_seed, "level": level})
    while True:
        action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
        obs, _, terminated, _, info = env.step(int(action))
        if terminated:
            return info["status"] == "won"


def _levels(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--levels", type=_levels, default=list(range(10)))
    parser.add_argument("--split", choices=("eval", "train"), default="eval")
    args = parser.parse_args(argv)
    model = MaskablePPO.load(args.model, device="cpu")
    seeds = load_seeds()[args.split]
    for level in args.levels:
        wins = sum(play(model, level, seed) for seed in seeds)
        print(f"{level} {wins}/{len(seeds)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
