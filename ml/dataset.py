"""Dataset loading, deduplication, Z-score standardization, and tf.data helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import tensorflow as tf

FEATURE_NAMES = ("d_mm", "h_mm", "r_mm", "theta_deg")
NUM_FEATURES = 4
NUM_Q = 61
NUM_BRANCHES = 2
EXPECTED_COLS = NUM_FEATURES + NUM_Q * NUM_BRANCHES


def read_csv_snapshot(csv_path: str | Path) -> np.ndarray:
    """Read complete lines from a band_training.csv file safely.

    Reads up to the final newline byte so concurrent appends from COMSOL
    workers cannot cause partial-line parsing errors.
    """
    path = Path(csv_path)
    if not path.is_file():
        return np.empty((0, EXPECTED_COLS), dtype=np.float64)

    raw = path.read_bytes()
    last_nl = raw.rfind(b"\n")
    if last_nl == -1:
        return np.empty((0, EXPECTED_COLS), dtype=np.float64)

    lines = raw[:last_nl].decode("utf-8", errors="replace").splitlines()
    if len(lines) <= 1:
        return np.empty((0, EXPECTED_COLS), dtype=np.float64)

    rows: list[list[float]] = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != EXPECTED_COLS:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        arr_row = np.asarray(vals, dtype=np.float64)
        if np.all(np.isfinite(arr_row)):
            rows.append(vals)

    if not rows:
        return np.empty((0, EXPECTED_COLS), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def load_all_csvs(csv_paths: Iterable[str | Path]) -> tuple[np.ndarray, np.ndarray]:
    """Load, concatenate, and deduplicate samples by geometry parameters.

    Returns:
        X: float32 array of shape (N, 4) -> [d_mm, h_mm, r_mm, theta_deg]
        Y: float32 array of shape (N, 61, 2) -> [f_low_kHz, f_high_kHz]
    """
    chunks = [read_csv_snapshot(p) for p in csv_paths]
    chunks = [c for c in chunks if len(c) > 0]
    if not chunks:
        raise FileNotFoundError("未找到任何有效的 band_training.csv 数据。")

    data = np.vstack(chunks)
    # Deduplicate by rounded geometry parameters to avoid duplicate samples.
    geom_keys = np.round(data[:, :NUM_FEATURES], decimals=12)
    _, unique_idx = np.unique(geom_keys, axis=0, return_index=True)
    unique_idx.sort()
    data = data[unique_idx]

    x = data[:, :NUM_FEATURES].astype(np.float32)
    freq_flat = data[:, NUM_FEATURES:].astype(np.float32)
    y = freq_flat.reshape(-1, NUM_Q, NUM_BRANCHES)
    return x, y


class Standardizer:
    """Z-score standardizer for 4D geometric inputs."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.where(np.asarray(std, dtype=np.float32) < 1e-8, 1.0, std).astype(np.float32)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        """Compute mean and std exclusively on the training split."""
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply Z-score normalization."""
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        """Restore original feature scale."""
        return (x_norm * self.std + self.mean).astype(np.float32)

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Save scaler parameters and optional split metadata to JSON."""
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        if metadata:
            payload.update(metadata)
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Standardizer":
        """Load scaler parameters from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mean=np.asarray(payload["mean"]), std=np.asarray(payload["std"]))


def make_tf_dataset(
    x_norm: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a batched tf.data.Dataset from normalized inputs and targets."""
    ds = tf.data.Dataset.from_tensor_slices((x_norm.astype(np.float32), y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(x_norm), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
