import argparse
import sys

from outbreak.bots import BOTS, play_game
from outbreak.model import Status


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
    for level in args.levels:
        wins = sum(
            play_game(BOTS[args.bot](seed), seed, level) is Status.WON for seed in range(args.seeds)
        )
        print(f"{level} {wins}/{args.seeds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
