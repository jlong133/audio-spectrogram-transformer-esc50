"""Print top confusion pairs and worst classes for the report's discussion."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dataset import class_names
from figures import load_all_preds

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    preds, targets = load_all_preds()
    classes = class_names()
    n = len(classes)

    # Top confusion pairs (true_class -> predicted_class) excluding the diagonal.
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], classes[i], classes[j]))
    pairs.sort(reverse=True)

    lines = ["Top 15 confusion pairs (true -> predicted, count out of 40 instances per class):"]
    for k, (cnt, t, p) in enumerate(pairs[:15], 1):
        lines.append(f"  {k:>2}. {t:>20s} -> {p:<20s}  ({cnt})")
    lines.append("")

    # Worst 10 classes by accuracy
    accs = np.zeros(n)
    for c in range(n):
        m = targets == c
        if m.any():
            accs[c] = (preds[m] == c).mean()
    order = np.argsort(accs)
    lines.append("Worst 10 classes (per-class accuracy):")
    for c in order[:10]:
        lines.append(f"  {classes[c]:>20s}  {accs[c]:.3f}  ({(targets==c).sum()} samples)")
    lines.append("")

    lines.append(f"Best class accuracy: {accs.max():.3f}")
    lines.append(f"Worst class accuracy: {accs.min():.3f}")
    lines.append(f"Overall accuracy: {(preds==targets).mean():.4f}")

    text = "\n".join(lines)
    print(text)
    (RESULTS / "error_analysis.txt").write_text(text)


if __name__ == "__main__":
    main()
