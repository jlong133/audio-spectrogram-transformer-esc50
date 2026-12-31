"""ESC-50 dataset wrapper for AST fine-tuning."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "ESC-50-master"
AUDIO_DIR = DATA_ROOT / "audio"
META_CSV = DATA_ROOT / "meta" / "esc50.csv"

AST_SAMPLE_RATE = 16000


def load_meta() -> pd.DataFrame:
    return pd.read_csv(META_CSV)


def class_names() -> list[str]:
    df = load_meta().drop_duplicates("target").sort_values("target")
    return df["category"].tolist()


def _load_wav_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != AST_SAMPLE_RATE:
        # ESC-50 ships at 44.1 kHz; resample with torchaudio (sinc, high quality).
        import torchaudio.functional as AF
        wav_t = torch.from_numpy(wav).unsqueeze(0)
        wav_t = AF.resample(wav_t, sr, AST_SAMPLE_RATE)
        wav = wav_t.squeeze(0).numpy()
    return wav


class ESC50(Dataset):
    """Returns (input_values, label) for AST fine-tuning.

    feature_extractor: a transformers.ASTFeatureExtractor instance.
    folds: iterable of folds (1..5) to include.
    """

    def __init__(self, feature_extractor, folds: list[int]):
        meta = load_meta()
        self.df = meta[meta["fold"].isin(folds)].reset_index(drop=True)
        self.fe = feature_extractor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav = _load_wav_16k(AUDIO_DIR / row["filename"])
        feats = self.fe(wav, sampling_rate=AST_SAMPLE_RATE, return_tensors="pt")
        # ASTFeatureExtractor returns shape (1, n_frames, n_mels); squeeze the batch dim.
        input_values = feats["input_values"].squeeze(0)
        return input_values, int(row["target"])


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


CACHE_PATH = DATA_ROOT.parent / "esc50_ast_features.pt"


class ESC50Cached(Dataset):
    """Reads precomputed AST features from a single torch tensor on disk.

    Build the cache once via `precompute_features.py`, then training is GPU-bound.
    """

    _shared = None  # process-local cache to avoid reloading per worker

    def __init__(self, folds: list[int]):
        cache = self._load_cache()
        mask = torch.zeros(len(cache["folds"]), dtype=torch.bool)
        for f in folds:
            mask |= cache["folds"] == f
        self.idx = mask.nonzero(as_tuple=True)[0]
        self.features = cache["features"]
        self.targets = cache["targets"]

    @classmethod
    def _load_cache(cls):
        if cls._shared is None:
            if not CACHE_PATH.exists():
                raise FileNotFoundError(
                    f"Feature cache not found at {CACHE_PATH}. "
                    f"Run src/precompute_features.py first."
                )
            cls._shared = torch.load(CACHE_PATH, weights_only=False)
        return cls._shared

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        return self.features[j], int(self.targets[j])
