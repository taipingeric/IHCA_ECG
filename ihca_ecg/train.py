from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .data import ChannelStandardizer, ECGArrayDataset, IHCADataset, load_npz_dataset
    from .model import ECGResNetSENet, ECGResNetSENetConfig
except ImportError:
    from data import ChannelStandardizer, ECGArrayDataset, IHCADataset, load_npz_dataset
    from model import ECGResNetSENet, ECGResNetSENetConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the manuscript-style 1D ECG ResNet-SENet CNN.")
    parser.add_argument(
        "--data-config",
        type=Path,
        help="Directory containing train.csv, val.csv, optional test.csv, and optional config.json.",
    )
    parser.add_argument("--csv", type=Path, help="CSV with filename and class columns.")
    parser.add_argument("--folder-path", type=Path, help="Folder containing pickled 12-lead ECG files.")
    parser.add_argument("--data", type=Path, help="Optional NPZ with signals and labels arrays.")
    parser.add_argument("--output-dir", default=Path("runs/ecg_cnn"), type=Path)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-3, type=float, help="Adam L2 weight penalty.")
    parser.add_argument("--dropout", default=0.5, type=float)
    parser.add_argument("--val-size", default=0.2, type=float)
    parser.add_argument("--test-size", default=0.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-pos-weight", action="store_true", help="Disable BCE positive-class weighting.")
    parser.add_argument("--sig-len", default=1250, type=int)
    parser.add_argument("--aug", action="store_true", help="Apply random augmentation to the training split.")
    args = parser.parse_args()
    if args.data_config is None and args.csv is None and args.data is None:
        default_data_config = Path(__file__).resolve().parents[1] / "data_config"
        if default_data_config.exists():
            args.data_config = default_data_config
    return args


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_splits(labels: np.ndarray, val_size: float, test_size: float, seed: int) -> dict[str, np.ndarray]:
    all_indices = np.arange(labels.shape[0])
    train_indices, test_indices = all_indices, np.array([], dtype=np.int64)
    if test_size > 0:
        train_indices, test_indices = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=seed,
            stratify=labels,
        )
    train_indices, val_indices = train_test_split(
        train_indices,
        test_size=val_size,
        random_state=seed,
        stratify=labels[train_indices],
    )
    return {"train": train_indices, "val": val_indices, "test": test_indices}


def build_loaders(
    signals: np.ndarray,
    labels: np.ndarray,
    splits: dict[str, np.ndarray],
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, DataLoader], ChannelStandardizer]:
    standardizer = ChannelStandardizer.fit(signals[splits["train"]])
    loaders: dict[str, DataLoader] = {}
    for split_name, indices in splits.items():
        if indices.size == 0:
            continue
        dataset = ECGArrayDataset(signals[indices], labels[indices], standardizer=standardizer)
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split_name == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders, standardizer


def load_csv_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"pat_id", "filename", "class"}
    missing = required.difference(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise KeyError(f"CSV is missing required column(s): {missing_cols}")
    df = df.copy()
    df["class"] = df["class"].astype(np.float32)
    return df


def build_pickle_loaders(
    df: pd.DataFrame,
    folder_path: Path,
    splits: dict[str, np.ndarray],
    sig_len: int,
    aug: bool,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader]:
    loaders: dict[str, DataLoader] = {}
    for split_name, indices in splits.items():
        if indices.size == 0:
            continue
        dataset = IHCADataset(
            df.iloc[indices].reset_index(drop=True),
            folder_path=folder_path,
            sig_len=sig_len,
            aug=aug and split_name == "train",
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split_name == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def load_data_config(config_dir: Path) -> dict[str, Any]:
    config: dict[str, Any] = {}
    config_path = config_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    train_csv = config_dir / "train.csv"
    val_csv = config_dir / "val.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Missing train CSV: {train_csv}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Missing validation CSV: {val_csv}")
    config["train_csv"] = train_csv
    config["val_csv"] = val_csv
    test_csv = config_dir / "test.csv"
    if test_csv.exists():
        config["test_csv"] = test_csv
    return config


def build_pickle_loaders_from_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    folder_path: Path,
    sig_len: int,
    aug: bool,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader]:
    frames = {"train": train_df, "val": val_df}
    if test_df is not None:
        frames["test"] = test_df

    loaders: dict[str, DataLoader] = {}
    for split_name, df in frames.items():
        dataset = IHCADataset(
            df.reset_index(drop=True),
            folder_path=folder_path,
            sig_len=sig_len,
            aug=aug and split_name == "train",
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split_name == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "recall": recall_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(labels, preds, zero_division=0),
    }
    try:
        metrics["auc"] = roc_auc_score(labels, probs)
    except ValueError:
        metrics["auc"] = float("nan")
    return {key: float(value) for key, value in metrics.items()}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    threshold: float = 0.5,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, disable=len(loader) < 3):
            x = x.to(device)
            y = y.to(device).view(-1)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            all_labels.append(y.detach().cpu().numpy())
            all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())

    labels = np.concatenate(all_labels).astype(np.int64)
    probs = np.concatenate(all_probs)
    return float(np.mean(losses)), compute_metrics(labels, probs, threshold=threshold)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.data_config is not None:
        data_config = load_data_config(args.data_config)
        train_df = load_csv_dataset(data_config["train_csv"])
        val_df = load_csv_dataset(data_config["val_csv"])
        test_df = load_csv_dataset(data_config["test_csv"]) if "test_csv" in data_config else None

        folder_path = args.folder_path
        if folder_path is None and "folder_path" in data_config:
            folder_path = Path(data_config["folder_path"])
        if folder_path is None:
            raise ValueError("Set folder_path in data_config/config.json or pass --folder-path")
        if not folder_path.is_absolute():
            folder_path = args.data_config / folder_path

        sig_len = int(data_config.get("sig_len", args.sig_len))
        labels = train_df["class"].to_numpy(dtype=np.float32)
        splits = {"train": np.arange(len(train_df)), "val": np.arange(len(val_df))}
        if test_df is not None:
            splits["test"] = np.arange(len(test_df))
        loaders = build_pickle_loaders_from_frames(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            folder_path=folder_path,
            sig_len=sig_len,
            aug=args.aug,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        standardizer = None
        in_channels = 12
    elif args.csv is not None:
        if args.folder_path is None:
            raise ValueError("--folder-path is required when using --csv")
        df = load_csv_dataset(args.csv)
        labels = df["class"].to_numpy(dtype=np.float32)
        splits = make_splits(labels, args.val_size, args.test_size, args.seed)
        loaders = build_pickle_loaders(
            df,
            folder_path=args.folder_path,
            splits=splits,
            sig_len=args.sig_len,
            aug=args.aug,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        standardizer = None
        in_channels = 12
    elif args.data is not None:
        signals, labels = load_npz_dataset(args.data)
        splits = make_splits(labels, args.val_size, args.test_size, args.seed)
        loaders, standardizer = build_loaders(signals, labels, splits, args.batch_size, args.num_workers)
        in_channels = signals.shape[1]
    else:
        raise ValueError("Provide --data-config, --csv with --folder-path, or --data")

    device = choose_device(args.device)
    config = ECGResNetSENetConfig(in_channels=in_channels, dropout=args.dropout)
    model = ECGResNetSENet(config).to(device)

    pos_weight = None
    if not args.no_pos_weight:
        positives = float(labels[splits["train"]].sum())
        negatives = float(splits["train"].shape[0] - positives)
        if positives > 0:
            pos_weight = torch.tensor([negatives / positives], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_auc = -float("inf")
    best_path = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model, loaders["train"], criterion, device, optimizer=optimizer, threshold=args.threshold
        )
        val_loss, val_metrics = run_epoch(model, loaders["val"], criterion, device, threshold=args.threshold)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_auc={val_metrics['auc']:.4f} val_recall={val_metrics['recall']:.4f} "
            f"val_specificity={val_metrics['specificity']:.4f}"
        )

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": config.__dict__,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }
            if standardizer is not None:
                checkpoint["standardizer_mean"] = standardizer.mean
                checkpoint["standardizer_std"] = standardizer.std
            torch.save(checkpoint, best_path)

    save_json(args.output_dir / "history.json", {"history": history})

    if "test" in loaders:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_loss, test_metrics = run_epoch(model, loaders["test"], criterion, device, threshold=args.threshold)
        save_json(args.output_dir / "test_metrics.json", {"test_loss": test_loss, "test": test_metrics})
        print(f"test_loss={test_loss:.4f} test_auc={test_metrics['auc']:.4f}")

    print(f"saved best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
