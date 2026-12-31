"""Precompute AST input features for all ESC-50 clips to a single .pt cache.

After running once, training reads features straight from RAM/disk instead of
recomputing the mel spectrogram every epoch.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import ASTFeatureExtractor

from dataset import AUDIO_DIR, AST_SAMPLE_RATE, _load_wav_16k, load_meta

PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"
CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "esc50_ast_features.pt"


def main():
    fe = ASTFeatureExtractor.from_pretrained(PRETRAINED)
    meta = load_meta()
    n = len(meta)
    print(f"Precomputing AST features for {n} clips -> {CACHE_PATH}")

    feats = torch.empty(n, 1024, 128, dtype=torch.float32)
    targets = torch.empty(n, dtype=torch.long)
    folds = torch.empty(n, dtype=torch.long)
    filenames = []

    t0 = time.time()
    for i, row in meta.iterrows():
        wav = _load_wav_16k(AUDIO_DIR / row["filename"])
        out = fe(wav, sampling_rate=AST_SAMPLE_RATE, return_tensors="pt")
        feats[i] = out["input_values"].squeeze(0)
        targets[i] = int(row["target"])
        folds[i] = int(row["fold"])
        filenames.append(row["filename"])
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n - i - 1)
            print(f"  {i+1}/{n} ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    print(f"Saving cache ({feats.element_size() * feats.nelement() / 1e9:.2f} GB tensor)...")
    torch.save(
        {"features": feats, "targets": targets, "folds": folds, "filenames": filenames},
        CACHE_PATH,
    )
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
