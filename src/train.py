"""Fine-tune AST on ESC-50 for a single fold (leave-one-fold-out)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import ASTForAudioClassification

from dataset import ESC50Cached, class_names, collate

PROJ_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = PROJ_ROOT / "checkpoints"
RESULTS_DIR = PROJ_ROOT / "results"

PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"


def make_model(num_labels: int) -> ASTForAudioClassification:
    model = ASTForAudioClassification.from_pretrained(
        PRETRAINED,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    return model


def run_fold(test_fold: int, epochs: int, batch_size: int, lr: float, num_workers: int,
             seed: int = 42, log_every: int = 20) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fold {test_fold}] device={device}")

    train_folds = [f for f in (1, 2, 3, 4, 5) if f != test_fold]
    train_ds = ESC50Cached(folds=train_folds)
    test_ds = ESC50Cached(folds=[test_fold])
    print(f"[fold {test_fold}] train={len(train_ds)} test={len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate, pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate, pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    classes = class_names()
    model = make_model(num_labels=len(classes)).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=lr, total_steps=total_steps, pct_start=0.1,
    )
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    best_preds = None
    best_targets = None

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        t0 = time.time()
        for step, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(input_values=x).logits
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            bs = y.size(0)
            running += loss.item() * bs
            n += bs
            if (step + 1) % log_every == 0:
                print(f"[fold {test_fold}] ep {ep} step {step+1}/{len(train_loader)} "
                      f"loss={running/n:.4f}")
        train_loss = running / max(n, 1)

        # eval
        model.eval()
        v_running = 0.0
        v_n = 0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(input_values=x).logits
                    loss = loss_fn(logits, y)
                v_running += loss.item() * y.size(0)
                v_n += y.size(0)
                all_preds.append(logits.argmax(-1).cpu().numpy())
                all_targets.append(y.cpu().numpy())
        val_loss = v_running / max(v_n, 1)
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)
        val_acc = float((preds == targets).mean())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[fold {test_fold}] ep {ep} done in {time.time()-t0:.1f}s "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_preds = preds
            best_targets = targets

    # Save artefacts
    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {
        "fold": test_fold,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "best_val_acc": best_acc,
        "history": history,
    }
    np.savez(RESULTS_DIR / f"fold{test_fold}_preds.npz",
             preds=best_preds, targets=best_targets)
    with open(RESULTS_DIR / f"fold{test_fold}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[fold {test_fold}] best_val_acc={best_acc:.4f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_fold(args.fold, args.epochs, args.batch_size, args.lr, args.workers, args.seed)
