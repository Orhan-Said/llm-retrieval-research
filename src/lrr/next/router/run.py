"""Run one stage of the router follow-up.

    python -m lrr.next.router.run --stage llm-free
    python -m lrr.next.router.run --stage compose

`llm-free` needs no model call: classifier training, routing of every vault and
MuSiQue question, gold queries, re-run text methods and the ceiling. `compose` reads
the main paid run's rows and composes the routed system from them; before that run
it says so and exits with status 0. A trial points LRR_NEXT_RESULTS at a scratch
folder and cuts the work with --limit, --sizes and --train-seeds.
"""

from __future__ import annotations

import argparse
import sys

from lrr.next.router.ceiling import SIZES
from lrr.next.router.classifier import TRAIN_SEEDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=("llm-free", "compose"))
    parser.add_argument("--limit", type=int, default=0,
                        help="re-run the text methods on the first n answerable questions")
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    parser.add_argument("--train-seeds", type=int, default=len(TRAIN_SEEDS),
                        help="train on the first k other seeds (at least 2, for the folds)")
    args = parser.parse_args(argv)
    if args.stage == "compose":
        from lrr.next.router.stage_compose import run_compose

        return run_compose()
    if not 2 <= args.train_seeds <= len(TRAIN_SEEDS):
        parser.error(f"--train-seeds must be 2 to {len(TRAIN_SEEDS)}")
    from lrr.next.router.stage_free import run_llm_free

    run_llm_free(args.train_seeds, tuple(args.sizes), args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
