"""Train BandResMLP on the 8:1:1 train/val splits."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import make_tf_dataset  # noqa: E402
from loss import BandPhysicsLoss  # noqa: E402
from model import build_band_resmlp  # noqa: E402

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 ResMLP 声子晶体板能带预测模型。")
    parser.add_argument("--splits-dir", default=str(ML_DIR / "splits"), help="划分数据集目录。")
    parser.add_argument("--out-dir", default=str(ML_DIR / "checkpoints"), help="模型权重与日志输出目录。")
    parser.add_argument("--epochs", type=int, default=300, help="最大训练轮数。")
    parser.add_argument("--batch-size", type=int, default=64, help="批大小。")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率。")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减。")
    parser.add_argument("--grad-weight", type=float, default=0.5, help="q 轴梯度损失权重。")
    parser.add_argument("--hidden-dim", type=int, default=256, help="ResMLP 隐藏层维度。")
    parser.add_argument("--num-blocks", type=int, default=5, help="ResMLP 残差块数量。")
    parser.add_argument("--dropout", type=float, default=0.05, help="残差块 Dropout 比例。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子。")
    return parser.parse_args()


def plot_loss_curve(history: dict, save_path: Path) -> None:
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=1.6)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=1.6)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Physics Loss")
    axes[0].set_title("训练与验证损失曲线")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["root_mean_squared_error"], label="Train RMSE (kHz)", linewidth=1.6)
    axes[1].plot(epochs, history["val_root_mean_squared_error"], label="Val RMSE (kHz)", linewidth=1.6)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (kHz)")
    axes[1].set_title("训练与验证全谱 RMSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    splits_dir = Path(args.splits_dir)
    train_npz = np.load(splits_dir / "train.npz")
    val_npz = np.load(splits_dir / "val.npz")

    train_ds = make_tf_dataset(train_npz["X_norm"], train_npz["Y"], batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_ds = make_tf_dataset(val_npz["X_norm"], val_npz["Y"], batch_size=args.batch_size, shuffle=False)

    model = build_band_resmlp(
        in_dim=train_npz["X_norm"].shape[1],
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        num_q=train_npz["Y"].shape[1],
        dropout=args.dropout,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay, clipnorm=1.0),
        loss=BandPhysicsLoss(grad_weight=args.grad_weight),
        metrics=[
            tf.keras.metrics.RootMeanSquaredError(name="root_mean_squared_error"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=15,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=35,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)

    history_dict = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    (out_dir / "history.json").write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    plot_loss_curve(history_dict, out_dir / "loss_curve.png")

    best_val_rmse = min(history_dict["val_root_mean_squared_error"])
    print(f"训练完成，最优验证集 RMSE: {best_val_rmse:.4f} kHz")
    print(f"最优模型已保存至: {ckpt_path}")


if __name__ == "__main__":
    main()
