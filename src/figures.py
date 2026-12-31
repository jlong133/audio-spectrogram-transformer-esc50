"""Generate report figures from CV results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import class_names

PROJ = Path(__file__).resolve().parents[1]
RESULTS = PROJ / "results"
FIGS = PROJ / "figures"
CACHE = PROJ / "data" / "esc50_ast_features.pt"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load_all_preds():
    """Aggregate per-fold predictions back into a single (preds, targets) array."""
    all_p, all_t = [], []
    for f in (1, 2, 3, 4, 5):
        d = np.load(RESULTS / f"fold{f}_preds.npz")
        all_p.append(d["preds"])
        all_t.append(d["targets"])
    return np.concatenate(all_p), np.concatenate(all_t)


def fig_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for f in (1, 2, 3, 4, 5):
        with open(RESULTS / f"fold{f}.json") as fp:
            h = json.load(fp)["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], marker="o", ms=3, label=f"fold {f} train")
        axes[0].plot(ep, h["val_loss"], marker="x", ms=3, ls="--", label=f"fold {f} val")
        axes[1].plot(ep, h["val_acc"], marker="o", ms=3, label=f"fold {f}")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / validation loss")
    axes[0].legend(fontsize=6, ncol=2, loc="upper right")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Validation accuracy per fold")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    out = FIGS / "training_curves.png"
    plt.savefig(out)
    plt.close()
    print(f"  wrote {out}")


def fig_confusion_matrix():
    preds, targets = load_all_preds()
    classes = class_names()
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=90, fontsize=5)
    ax.set_yticklabels(classes, fontsize=5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ESC-50 confusion matrix (5-fold aggregated, row-normalized)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    plt.tight_layout()
    out = FIGS / "confusion_matrix.png"
    plt.savefig(out)
    plt.close()
    print(f"  wrote {out}")


def fig_per_class_accuracy():
    preds, targets = load_all_preds()
    classes = class_names()
    n = len(classes)
    accs = np.zeros(n)
    for c in range(n):
        mask = targets == c
        if mask.any():
            accs[c] = (preds[mask] == c).mean()
    order = np.argsort(accs)
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.barh(np.arange(n), accs[order], color="steelblue")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([classes[i] for i in order], fontsize=6)
    ax.set_xlabel("Per-class accuracy")
    ax.set_xlim(0.7, 1.0)
    ax.set_title("ESC-50 per-class accuracy (5-fold aggregated)")
    ax.axvline(accs.mean(), color="red", ls="--", lw=1, label=f"mean = {accs.mean():.3f}")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out = FIGS / "per_class_accuracy.png"
    plt.savefig(out)
    plt.close()
    print(f"  wrote {out}")


def fig_spectrogram_examples():
    """Show a 2x3 grid of mel spectrograms from 6 different classes."""
    cache = torch.load(CACHE, weights_only=False)
    feats = cache["features"]
    targets = cache["targets"]
    classes = class_names()

    # Pick one example from a few diverse classes
    chosen_classes = ["dog", "rain", "chainsaw", "crying_baby", "clock_tick", "siren"]
    chosen_targets = [classes.index(c) for c in chosen_classes]

    # ESC-50 clips are 5 s; the AST extractor pads to a 10 s (1024-frame) window.
    # Crop to the active 500 frames so the figure shows actual content.
    active_frames = 500
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 4.5))
    for ax, t, name in zip(axes.flat, chosen_targets, chosen_classes):
        idx = (targets == t).nonzero(as_tuple=True)[0][0].item()
        spec = feats[idx].numpy().T[:, :active_frames]  # (n_mels, n_frames)
        ax.imshow(spec, aspect="auto", origin="lower", cmap="magma",
                  extent=[0, 5, 0, 128])
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel("Mel bin", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle("AST input mel spectrograms (5 s clips, 128 mel bins)", y=1.02)
    plt.tight_layout()
    out = FIGS / "spectrogram_examples.png"
    plt.savefig(out)
    plt.close()
    print(f"  wrote {out}")


def write_summary_table():
    with open(RESULTS / "cv_summary.json") as f:
        summary = json.load(f)
    lines = [
        "ESC-50 5-fold cross-validation results",
        "=" * 50,
        f"  Pretrained backbone: MIT/ast-finetuned-audioset-10-10-0.4593",
        f"  Epochs: {summary['config']['epochs']}",
        f"  Batch size: {summary['config']['batch_size']}",
        f"  LR: {summary['config']['lr']}",
        f"  Wall time: {summary['wall_time_sec']/60:.1f} min",
        "",
        "  Per-fold accuracy:",
    ]
    for f, a in zip(summary["folds"], summary["per_fold_acc"]):
        lines.append(f"    fold {f}: {a:.4f}")
    lines.append("")
    lines.append(f"  Mean: {summary['mean_acc']:.4f} ± {summary['std_acc']:.4f}")
    txt = "\n".join(lines)
    out = RESULTS / "cv_summary.txt"
    out.write_text(txt)
    print(txt)
    print(f"\n  wrote {out}")


def main():
    FIGS.mkdir(exist_ok=True)
    print("Generating figures...")
    fig_training_curves()
    fig_confusion_matrix()
    fig_per_class_accuracy()
    fig_spectrogram_examples()
    print()
    write_summary_table()


if __name__ == "__main__":
    main()
