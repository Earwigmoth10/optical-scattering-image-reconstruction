#!/usr/bin/env python
"""Train (or resume) one model.  Example: python scripts/train.py --config configs/unet.yaml"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train import run_training  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, help="override training.epochs")
    ap.add_argument("--n-train", type=int, help="use only the first N training samples")
    ap.add_argument("--run-name", help="override run.name")
    ap.add_argument("--max-seconds", type=float, help="pause cleanly after this wall-clock budget; re-run to resume")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides, e.g. training.lr=0.001")
    args = ap.parse_args()
    overrides = list(args.set)
    if args.epochs is not None:
        overrides.append(f"training.epochs={args.epochs}")
    if args.n_train is not None:
        overrides.append(f"run.n_train={args.n_train}")
    if args.run_name:
        overrides.append(f"run.name={args.run_name}")
    summary = run_training(load_config(args.config, overrides), max_seconds=args.max_seconds)
    print({k: v for k, v in summary.items() if k != "environment"})
    if summary["status"] == "paused":
        print("Run paused (time budget reached). Re-run the same command to resume.")


if __name__ == "__main__":
    main()
