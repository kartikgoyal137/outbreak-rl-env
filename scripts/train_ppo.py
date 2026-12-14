import argparse
import csv
import sys
from collections import deque
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from outbreak.gym_env import OutbreakEnv

WINDOW = 200
ADVANCE_AT = 0.6
TOP_LEVEL = 9


class Curriculum(BaseCallback):
    def __init__(self, start_level: int, progress_path: Path, log_every: int = 20_000) -> None:
        super().__init__()
        self.level = start_level
        self.results: deque[int] = deque(maxlen=WINDOW)
        self.progress_path = progress_path
        self.log_every = log_every
        self._next_log = 0
        self.episodes = 0

    def _rate(self) -> float:
        return sum(self.results) / len(self.results) if self.results else 0.0

    def _write(self) -> None:
        with self.progress_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(
                [self.num_timesteps, self.level, f"{self._rate():.3f}", self.episodes]
            )

    def _on_training_start(self) -> None:
        with self.progress_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(["steps", "level", "rolling_win_rate", "episodes"])
        self._write()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "status" in info:
                self.episodes += 1
                if info.get("level") == self.level:
                    self.results.append(int(info["status"] == "won"))
        full = len(self.results) == WINDOW
        if full and self._rate() > ADVANCE_AT and self.level < TOP_LEVEL:
            self._write()
            self.level += 1
            self.results.clear()
            self.training_env.env_method("set_level", self.level)
            self._write()
        if self.num_timesteps >= self._next_log:
            self._next_log = self.num_timesteps + self.log_every
            self._write()
        return True

    def _on_training_end(self) -> None:
        self._write()


def _make_env(level: int, rank: int):
    def build():
        env = OutbreakEnv(level=level)
        env.reset(seed=rank)
        return env

    return build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--start-level", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, args.threads))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builders = [_make_env(args.start_level, rank) for rank in range(args.envs)]
    vec_env = SubprocVecEnv(builders) if args.envs > 1 else DummyVecEnv(builders)
    n_steps = 512 if args.steps >= 100_000 else 128
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        n_steps=n_steps,
        batch_size=min(1024, n_steps * args.envs),
        gamma=0.995,
        ent_coef=0.01,
        learning_rate=3e-4,
        policy_kwargs={"net_arch": [256, 256]},
        seed=args.seed,
        device=args.device,
        verbose=0,
    )
    curriculum = Curriculum(args.start_level, out / "progress.csv")
    model.learn(total_timesteps=args.steps, callback=curriculum)
    model.save(out / "model")
    vec_env.close()
    print(f"finished at level {curriculum.level}, rolling win rate {curriculum._rate():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
