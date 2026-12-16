"""Repeat the hyperparameter search on the expanded customer cohort."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from retail_churn.training.hyperparameter_search import (
    DEFAULT_LOCKED_OUTPUT,
    DEFAULT_SEARCH_OUTPUT,
    DEFAULT_SEARCH_TABLE,
    run_search,
)
from retail_churn.training.primary_protocol import DEFAULT_PROTOCOL, load_primary_protocol
from retail_churn.training.primary_selection import DEFAULT_SELECTION

ACTIONS = ("plan", "screen", "lock", "scores", "changed", "fit", "freeze", "test", "report")


def main() -> None:
    """Run one stage of the search and report its outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--locked-selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_SEARCH_OUTPUT)
    parser.add_argument(
        "--locked-output",
        type=Path,
        default=DEFAULT_LOCKED_OUTPUT,
        help="Output of the six-model expanded-cohort run with the locked configurations.",
    )
    parser.add_argument("--table", type=Path, default=DEFAULT_SEARCH_TABLE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    primary = load_primary_protocol(args.protocol)
    locked = yaml.safe_load(args.locked_selection.read_text(encoding="utf-8"))
    if locked["primary_protocol"] != primary.fingerprint:
        raise ValueError("The locked selection belongs to a different primary protocol.")
    result = run_search(
        args.action,
        primary,
        locked,
        output_root=args.output_root,
        locked_output=args.locked_output,
        table=args.table,
        device=args.device,
    )
    if args.action == "plan":
        for job in result:
            print(job.relative_path.as_posix())
        print(f"{len(result)} screening fits")
    elif args.action == "screen" or args.action == "fit":
        print(f"Completed {result} new fits.")
    elif args.action == "lock":
        for model, winner in result["models"].items():
            print(f"{model}: candidate {winner['candidate']:02}")
    elif args.action == "changed":
        print("\n".join(result))
    elif args.action == "report":
        print(result.to_string(index=False))
        print(f"Table: {args.table}")
    else:
        print(result)


if __name__ == "__main__":
    main()
