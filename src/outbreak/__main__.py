import argparse
import sys

from outbreak.bots import BOTS, play_game
from outbreak.metrics import format_table, summarise, sweep
from outbreak.model import Status
from outbreak.seeds import find_winnable_seeds, write_seed_file


def _levels(text: str) -> list[int]:
    try:
        if "-" in text:
            lo, hi = (int(part) for part in text.split("-", 1))
        else:
            lo = hi = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"levels must look like 3 or 0-9, got {text!r}")
    if not 0 <= lo <= hi <= 9:
        raise argparse.ArgumentTypeError(f"levels must be within 0-9, got {text!r}")
    return list(range(lo, hi + 1))


def _span(text: str) -> list[int]:
    try:
        lo, hi = (int(part) for part in text.split("-", 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a range like 0-399, got {text!r}")
    if lo > hi:
        raise argparse.ArgumentTypeError(f"range start must not exceed its end, got {text!r}")
    return list(range(lo, hi + 1))


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a number of at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="outbreak")
    commands = parser.add_subparsers(dest="command", required=True)

    play = commands.add_parser("play", help="play one game with a scripted bot")
    play.add_argument("--bot", choices=sorted(BOTS), required=True)
    play.add_argument("--seed", type=int, required=True)
    play.add_argument("--level", type=int, choices=range(10), required=True, metavar="0-9")
    play.add_argument("--out", help="write the game log to this path")

    sweep = commands.add_parser("sweep", help="win counts per level over many seeds")
    sweep.add_argument("--bot", choices=sorted(BOTS), required=True)
    sweep.add_argument("--levels", type=_levels, default=list(range(10)), metavar="0-9")
    sweep.add_argument("--seeds", type=_positive, default=20)

    stats = commands.add_parser("stats", help="per-level statistics over many seeds")
    stats.add_argument("--bot", choices=sorted(BOTS), required=True)
    stats.add_argument("--levels", type=_levels, default=list(range(10)), metavar="0-9")
    stats.add_argument("--seeds", type=_positive, default=20)
    stats.add_argument("--first-seed", type=int, default=0)
    stats.add_argument("--workers", type=_positive, default=1)

    seeds = commands.add_parser("seeds", help="find winnable map seeds and write the seed lists")
    seeds.add_argument("--candidates", type=_span, default=list(range(400)), metavar="0-399")
    seeds.add_argument("--eval", type=_positive, default=50)
    seeds.add_argument("--workers", type=_positive, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "play":
        try:
            status = play_game(BOTS[args.bot](args.seed), args.seed, args.level, log_path=args.out)
        except OSError as error:
            print(f"could not write the game log to {args.out}: {error}", file=sys.stderr)
            return 1
        print(status.value)
        return 0
    if args.command == "seeds":
        winnable = find_winnable_seeds(args.candidates, workers=args.workers)
        try:
            data = write_seed_file(winnable, args.eval)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 1
        print(f"{len(winnable)} of {len(args.candidates)} winnable; train {len(data['train'])}, eval {len(data['eval'])}")
        return 0
    if args.command == "stats":
        seeds = list(range(args.first_seed, args.first_seed + args.seeds))
        print(format_table(summarise(sweep(args.bot, args.levels, seeds, workers=args.workers))))
        return 0
    for level in args.levels:
        wins = sum(
            play_game(BOTS[args.bot](seed), seed, level) is Status.WON for seed in range(args.seeds)
        )
        print(f"{level} {wins}/{args.seeds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
