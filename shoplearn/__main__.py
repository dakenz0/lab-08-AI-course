"""Command line for training, scoring and comparing shop policies."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .checkpoint import load_checkpoint, save_checkpoint
from .reporting import compare, evaluate
from .training import Settings, Training


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"error: {message}\n")


def integer_at_least(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("expected an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return value
    return parse


def build_parser():
    parser = Parser(prog="python -m shoplearn", description="Learn an order policy for a shop.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="learn for more days and save a checkpoint")
    train.add_argument("--seed", type=integer_at_least(0), required=True, help="run seed")
    train.add_argument("--out", type=Path, required=True, help="checkpoint to write")
    train.add_argument("--resume", type=Path, help="checkpoint to continue")
    train.add_argument("--alpha", type=float, help="first step size (default 0.5)")
    train.add_argument("--half-life", type=float, help="visits until the step halves (default 50)")
    train.add_argument("--epsilon", type=float, help="chance of a random legal order (default 0.2)")

    score = commands.add_parser("evaluate", help="score a saved policy")
    score.add_argument("file", type=Path, help="checkpoint to read")

    comparison = commands.add_parser("compare", help="run the three routes on the same shop")
    comparison.add_argument("--n-seeds", type=integer_at_least(2), required=True,
                            help="number of seeds, starting at zero")
    for command in (train, comparison):
        command.add_argument("--fee", type=integer_at_least(0), required=True, help="delivery fee")
        command.add_argument("--days", type=integer_at_least(1), required=True,
                             help="number of new Q-learning days")
    return parser


def train_session(args) -> dict:
    given = {"fee": args.fee, "seed": args.seed}
    for name in ("alpha", "half_life", "epsilon"):
        value = getattr(args, name)
        if value is not None:
            given[name] = value
    if args.resume is None:
        run = Training.start(Settings(**given))
    else:
        run = load_checkpoint(args.resume)
        requested = replace(run.settings, **given)
        for name in given:
            if getattr(requested, name) != getattr(run.settings, name):
                flag = name.replace("_", "-")
                raise ValueError(f"--{flag} does not match the checkpoint")
    run.advance(args.days)
    save_checkpoint(args.out, run)
    return {"days_trained": run.days_trained, "fee": run.settings.fee, "seed": run.settings.seed}


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            result = train_session(args)
        elif args.command == "evaluate":
            result = evaluate(load_checkpoint(args.file))
        else:
            result = compare(args.fee, args.days, args.n_seeds)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
