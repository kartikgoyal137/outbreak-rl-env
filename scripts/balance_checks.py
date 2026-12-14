import argparse
import pickle
import sys
from collections import Counter

from outbreak.metrics import sweep

LEVELS = list(range(10))


def wins(group):
    return sum(s.status == "won" for s in group)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--save")
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--load")
    args = parser.parse_args(argv)
    if args.load:
        with open(args.load, "rb") as handle:
            data = pickle.load(handle)
    else:
        data = {
            bot: sweep(
                bot, LEVELS, list(range(args.first_seed, args.first_seed + args.seeds)), workers=args.workers
            )
            for bot in ("pass", "random", "script", "search")
        }
        if args.save:
            with open(args.save, "wb") as handle:
                pickle.dump(data, handle)
    by = {bot: {lv: [s for s in stats if s.level == lv] for lv in LEVELS} for bot, stats in data.items()}
    for bot in by:
        print(bot, "wins    ", [wins(by[bot][lv]) for lv in LEVELS])
    print("search timeouts", [sum(s.status == "lost_timeout" for s in by["search"][lv]) for lv in LEVELS])
    print("search burnouts", [sum(s.status == "lost_burnout" for s in by["search"][lv]) for lv in LEVELS])
    print("search cures   ", [sum(s.status == "lost_cure" for s in by["search"][lv]) for lv in LEVELS])
    early = [
        s for s in by["script"][0]
        if s.detected_turn is not None
        and (s.all_infected_turn is None or s.detected_turn < s.all_infected_turn)
    ]
    print("level 0 script games detected before full spread:", len(early), "of", len(by["script"][0]))
    pooled = [s.bought for lv in (0, 5, 9) for s in by["search"][lv] if s.status == "won"]
    pooled_counts = Counter(t for build in pooled for t in set(build))
    print(
        "in every win at levels 0, 5 and 9 together:",
        sorted(t for t, n in pooled_counts.items() if n == len(pooled)),
    )
    for lv in (0, 5, 9):
        builds = [s.bought for s in by["search"][lv] if s.status == "won"]
        counts = Counter(t for build in builds for t in set(build))
        always = sorted(t for t, n in counts.items() if n == len(builds))
        print(f"level {lv}: {len(builds)} wins, {len(set(builds))} distinct builds, in every win: {always}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
