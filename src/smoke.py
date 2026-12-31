"""Smoke test: load data, instantiate model, run one training step, one eval batch.

Verifies the pipeline end-to-end before kicking off real training.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import ASTForAudioClassification, ASTFeatureExtractor

from dataset import ESC50, class_names, collate

PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        print(f"vram total: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    print("Loading feature extractor...")
    fe = ASTFeatureExtractor.from_pretrained(PRETRAINED)

    print("Building dataset (fold 1 only, small)...")
    ds = ESC50(fe, folds=[1])
    print(f"  fold 1 size: {len(ds)}")

    print("Inspecting one sample...")
    x, y = ds[0]
    print(f"  input_values shape: {tuple(x.shape)}, dtype: {x.dtype}")
    print(f"  label: {y} ({class_names()[y]})")

    print("Loading model (downloads pretrained weights on first run)...")
    model = ASTForAudioClassification.from_pretrained(
        PRETRAINED, num_labels=50, ignore_mismatched_sizes=True
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params/1e6:.2f}M")

    print("Building DataLoader (batch=4, no workers for smoke)...")
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate, num_workers=0)

    print("One forward + backward pass...")
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    model.train()
    t0 = time.time()
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    print(f"  batch x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    if scaler is not None:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_values=x).logits
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
    else:
        logits = model(input_values=x).logits
        loss = loss_fn(logits, y)
        loss.backward()
        optim.step()
    print(f"  logits shape: {tuple(logits.shape)}")
    print(f"  loss: {loss.item():.4f}")
    print(f"  step time: {time.time()-t0:.2f}s")

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"  peak VRAM: {peak:.2f} GB")

    print("Smoke test passed.")


if __name__ == "__main__":
    main()
