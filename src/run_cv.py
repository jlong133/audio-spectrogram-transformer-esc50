"""Run all 5 folds of leave-one-fold-out CV and aggregate results."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from train import run_fold

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    print(f"=== Running 5-fold CV: folds={args.folds}, epochs={args.epochs}, "
          f"bs={args.batch_size}, lr={args.lr} ===")
    t0 = time.time()
    accs = []
    per_fold = []
    for f in args.folds:
        print(f"\n========== FOLD {f} ==========")
        out = run_fold(f, args.epochs, args.batch_size, args.lr, args.workers, args.seed)
        accs.append(out["best_val_acc"])
        per_fold.append(out)

    accs = np.array(accs)
    summary = {
        "folds": args.folds,
        "per_fold_acc": accs.tolist(),
        "mean_acc": float(accs.mean()),
        "std_acc": float(accs.std()),
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
        },
        "wall_time_sec": time.time() - t0,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== CV summary ===")
    for fold, acc in zip(args.folds, accs):
        print(f"  fold {fold}: {acc:.4f}")
    print(f"  mean: {accs.mean():.4f} ± {accs.std():.4f}")
    print(f"  wall time: {summary['wall_time_sec']/60:.1f} min")


if __name__ == "__main__":
    main()
