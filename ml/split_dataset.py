"""Split band_training.csv into 8:1:1 train/val/test sets without data leakage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import Standardizer, load_all_csvs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 8:1:1 划分能带数据集并保存标准化参数。")
    parser.add_argument(
        "--csv",
        nargs="+",
        default=[str(PROJECT_ROOT / "band_data" / "band_training.csv")],
        help="输入 CSV 文件路径列表，默认读取 D:\\Ai+\\band_data\\band_training.csv。",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ML_DIR / "splits"),
        help="划分结果输出目录，默认为 D:\\Ai+\\ml\\splits。",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机打乱种子。")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="训练集比例。")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio 必须小于 1.0。")

    x, y = load_all_csvs(args.csv)
    n_total = len(x)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)

    n_train = int(round(n_total * args.train_ratio))
    n_val = int(round(n_total * args.val_ratio))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    scaler = Standardizer.fit(x_train)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez(out_dir / "train.npz", X=x_train, X_norm=scaler.transform(x_train), Y=y_train)
    np.savez(out_dir / "val.npz", X=x_val, X_norm=scaler.transform(x_val), Y=y_val)
    np.savez(out_dir / "test.npz", X=x_test, X_norm=scaler.transform(x_test), Y=y_test)

    scaler.save(
        out_dir / "scaler.json",
        metadata={
            "seed": args.seed,
            "sources": [str(Path(p).resolve()) for p in args.csv],
            "counts": {
                "total": int(n_total),
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
        },
    )

    print(
        f"数据集划分完成 (8:1:1): 总计 {n_total} 组 -> "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
