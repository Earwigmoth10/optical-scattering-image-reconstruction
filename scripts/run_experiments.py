#!/usr/bin/env python
"""Run the full experimental programme (training stage, then evaluation stage).

Training is resumable and time-sliced: ``--budget`` bounds the wall-clock time of one invocation;
re-run the same command until it reports that all runs are complete.

  python scripts/run_experiments.py --stage train --budget 270
  python scripts/run_experiments.py --stage evaluate
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.registry import RUNS  # noqa: E402
from src.training.train import run_training  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.file_utils import load_json, resolve_path  # noqa: E402


def run_cfg(name: str, epochs: int | None):
    spec = RUNS[name]
    ov = list(spec["overrides"]) + [f"run.name={name}"]
    if "n_train" in spec:
        ov.append(f"run.n_train={spec['n_train']}")
    if epochs:
        ov.append(f"training.epochs={epochs}")
    return load_config(spec["config"], ov)


def is_complete(name: str) -> bool:
    p = resolve_path(f"results/training/{name}/summary.json")
    return p.exists() and load_json(p).get("status") == "completed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    ap.add_argument("--budget", type=float, default=270.0, help="seconds of training per invocation")
    ap.add_argument("--only", nargs="*", help="restrict to these run names")
    ap.add_argument("--epochs", type=int, help="override epochs for every run (smoke tests)")
    args = ap.parse_args()
    names = args.only or list(RUNS)
    if args.stage in ("train", "all"):
        t0 = time.time()
        for name in names:
            if is_complete(name):
                continue
            left = args.budget - (time.time() - t0)
            if left <= 5:
                break
            summary = run_training(run_cfg(name, args.epochs), max_seconds=left)
            print(f"{name}: {summary['status']} ({summary['epochs_done']} epochs)")
            if summary["status"] != "completed":
                break
        todo = [n for n in names if not is_complete(n)]
        if todo:
            print(f"\nTRAINING INCOMPLETE; {len(todo)} run(s) left: {todo}\nRe-run this command to continue.")
            return
        print("\nAll requested training runs are complete.")
    if args.stage in ("evaluate", "all"):
        from src.evaluation.evaluate import run_all_evaluations
        run_all_evaluations(names=args.only)


if __name__ == "__main__":
    main()
