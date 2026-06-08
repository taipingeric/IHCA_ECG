from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ChannelStandardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, signals: np.ndarray) -> "ChannelStandardizer":
        mean = signals.mean(axis=(0, 2), keepdims=True)
        std = signals.std(axis=(0, 2), keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, signals: np.ndarray) -> np.ndarray:
        return ((signals - self.mean) / self.std).astype(np.float32)


class ECGArrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        standardizer: ChannelStandardizer | None = None,
    ) -> None:
        signals = ensure_channel_first(signals)
        labels = labels.astype(np.float32)
        if standardizer is not None:
            signals = standardizer.transform(signals)
        self.signals = torch.from_numpy(signals.astype(np.float32))
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[index], self.labels[index]


class IHCADataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, df, folder_path: str | Path, sig_len: int = 1250, aug: bool = False) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.folder_path = Path(folder_path)
        self.sig_len = sig_len
        self.aug = aug

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        df_row = self.df.iloc[idx, :]
        filename = df_row.filename
        cls = np.expand_dims(np.array(df_row["class"]), axis=-1)
        with open(os.path.join(self.folder_path, filename), "rb") as f:
            data_sig = pickle.load(f)

        signals = np.zeros((12, self.sig_len), dtype=np.float32)
        for i in range(12):
            ch = np.array(data_sig[i], dtype=np.float32)
            ch = norm(ch)
            length = min(len(ch), self.sig_len)
            signals[i, :length] = ch[:length]

        if self.aug:
            signals = random_aug(signals)
        signals = np.ascontiguousarray(signals)
        signals_tensor = torch.from_numpy(signals).type(torch.FloatTensor)
        cls_tensor = torch.from_numpy(cls.astype(np.float32)).type(torch.FloatTensor)
        return signals_tensor, cls_tensor


def norm(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if std < 1e-6:
        std = 1.0
    return (x - x.mean()) / std


def flip(x: np.ndarray) -> np.ndarray:
    return -x


def scale(x: np.ndarray) -> np.ndarray:
    noise = np.random.normal(1, 0.1)
    return x * noise


def cutout(x: np.ndarray, size: float = 0.2) -> np.ndarray:
    output = x.copy()
    sig_len = x.shape[-1]
    drop_window = int(sig_len * size)
    if drop_window <= 0 or drop_window >= sig_len:
        return output
    drop_idx = np.random.randint(0, sig_len - drop_window)
    output[:, drop_idx : drop_idx + drop_window] = np.random.normal(1, 0.1)
    return output


def reverse(x: np.ndarray) -> np.ndarray:
    return np.flip(x, axis=-1)


def sin_noise(x: np.ndarray, max_wave_count: int = 0, flip_noise: bool = True) -> np.ndarray:
    sig_len = x.shape[-1]
    wave_count = max(1, max_wave_count)
    start_angle = np.random.uniform(-np.pi, np.pi)
    noise = np.sin(np.linspace(start_angle, start_angle + np.pi / 2, sig_len) * wave_count)
    noise *= np.random.normal(2, 1)
    if flip_noise and np.random.choice([True, False]):
        noise *= -1
    return x + noise[np.newaxis, :]


def random_aug(x: np.ndarray) -> np.ndarray:
    all_aug = [flip, scale, reverse, cutout]
    for aug_fn in all_aug:
        if np.random.choice([True, False]):
            x = aug_fn(x)
    return x


def random_aug_all(x: np.ndarray) -> np.ndarray:
    for i in range(x.shape[0]):
        x[i] = random_aug(x[i : i + 1])[0]
    return x


def ensure_channel_first(signals: np.ndarray) -> np.ndarray:
    if signals.ndim != 3:
        raise ValueError(f"Expected ECG array with 3 dimensions, got shape {signals.shape}")
    if signals.shape[1] == 12:
        return signals.astype(np.float32)
    if signals.shape[2] == 12:
        return np.transpose(signals, (0, 2, 1)).astype(np.float32)
    raise ValueError(
        "Expected 12-lead ECG shape (n, 12, length) or (n, length, 12); "
        f"got {signals.shape}"
    )


def load_npz_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(path))
    if "signals" not in data or "labels" not in data:
        keys = ", ".join(data.files)
        raise KeyError(f"NPZ must contain 'signals' and 'labels'. Found: {keys}")
    signals = ensure_channel_first(data["signals"])
    labels = data["labels"].astype(np.float32).reshape(-1)
    if signals.shape[0] != labels.shape[0]:
        raise ValueError(f"signals and labels have different sample counts: {signals.shape[0]} vs {labels.shape[0]}")
    return signals, labels
