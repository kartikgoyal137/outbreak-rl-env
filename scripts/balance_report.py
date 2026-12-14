import argparse
import sys
import time

from outbreak.metrics import format_table, summarise, sweep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bots", default="pass,random,script,search")
    parser.add_argument("--levels", default="0,5,9")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    levels = [int(x) for x in args.levels.split(",")]
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    for bot in args.bots.split(","):
        started = time.time()
        rows = summarise(sweep(bot, levels, seeds, workers=args.workers))
        print(f"== {bot} ({time.time() - started:.0f}s)")
        print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
