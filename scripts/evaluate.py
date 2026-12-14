#!/usr/bin/env python
"""Evaluate all trained runs on the full condition grid and write tables/figures (resumable)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluate import run_all_evaluations  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="restrict to these run names")
    ap.add_argument("--budget", type=float, help="seconds per invocation; re-run to continue")
    args = ap.parse_args()
    done = run_all_evaluations(args.only, args.budget)
    print("Evaluation complete: see results/metrics/" if done else "Evaluation paused: re-run to continue.")


if __name__ == "__main__":
    main()
