"""Evaluate the trained BandResMLP on the held-out test set and bandgap metrics."""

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

import loss  # noqa: F401, E402  (register BandPhysicsLoss)
import model as band_model  # noqa: F401, E402  (register NonCrossingBandHead)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在独立测试集上评估能带预测精度与带隙指标。")
    parser.add_argument("--splits-dir", default=str(ML_DIR / "splits"), help="划分数据集目录。")
    parser.add_argument("--model-path", default=str(ML_DIR / "checkpoints" / "best_model.keras"), help="训练好的模型路径。")
    parser.add_argument("--out-dir", default=str(ML_DIR / "eval_results"), help="评估结果输出目录。")
    parser.add_argument("--num-plots", type=int, default=6, help="对比绘图抽样样本数。")
    parser.add_argument("--seed", type=int, default=42, help="绘图抽样随机种子。")
    return parser.parse_args()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE_kHz": mae, "RMSE_kHz": rmse, "R2": r2}


def compute_bandgap(bands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute first complete bandgap width and center frequency from (N, 61, 2)."""
    f_low_max = np.max(bands[:, :, 0], axis=1)
    f_high_min = np.min(bands[:, :, 1], axis=1)
    width = f_high_min - f_low_max
    center = 0.5 * (f_high_min + f_low_max)
    return width, center


def evaluate_bandgap(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    w_true, c_true = compute_bandgap(y_true)
    w_pred, c_pred = compute_bandgap(y_pred)

    has_gap_true = w_true > 0.0
    has_gap_pred = w_pred > 0.0

    tp = int(np.sum(has_gap_true & has_gap_pred))
    fp = int(np.sum(~has_gap_true & has_gap_pred))
    fn = int(np.sum(has_gap_true & ~has_gap_pred))
    acc = float(np.mean(has_gap_true == has_gap_pred))
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    metrics = {
        "true_bandgap_ratio": float(np.mean(has_gap_true)),
        "bandgap_existence_acc": acc,
        "bandgap_existence_f1": float(f1),
        "num_true_bandgap_samples": int(np.sum(has_gap_true)),
    }
    if np.any(has_gap_true):
        metrics["width_MAE_kHz"] = float(np.mean(np.abs(w_pred[has_gap_true] - w_true[has_gap_true])))
        metrics["width_RMSE_kHz"] = float(np.sqrt(np.mean((w_pred[has_gap_true] - w_true[has_gap_true]) ** 2)))
        metrics["center_MAE_kHz"] = float(np.mean(np.abs(c_pred[has_gap_true] - c_true[has_gap_true])))
        metrics["center_RMSE_kHz"] = float(np.sqrt(np.mean((c_pred[has_gap_true] - c_true[has_gap_true]) ** 2)))

    arrays = {"w_true": w_true, "w_pred": w_pred, "c_true": c_true, "c_pred": c_pred, "has_gap_true": has_gap_true}
    return metrics, arrays


def plot_band_comparisons(
    x_raw: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    num_plots: int,
    seed: int,
) -> None:
    n_test = len(x_raw)
    k = min(num_plots, n_test)
    rng = np.random.default_rng(seed)
    indices = rng.choice(n_test, size=k, replace=False)

    q = np.linspace(0.0, 3.0, y_true.shape[1])
    cols = min(3, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 4.0 * rows), squeeze=False)

    for ax_idx, sample_idx in enumerate(indices):
        ax = axes[ax_idx // cols, ax_idx % cols]
        yt = y_true[sample_idx]
        yp = y_pred[sample_idx]

        ax.plot(q, yt[:, 0], "b-", linewidth=1.8, label="真实低频")
        ax.plot(q, yt[:, 1], "r-", linewidth=1.8, label="真实高频")
        ax.plot(q, yp[:, 0], "b--", linewidth=1.5, label="预测低频")
        ax.plot(q, yp[:, 1], "r--", linewidth=1.5, label="预测高频")

        gap_low = np.max(yt[:, 0])
        gap_high = np.min(yt[:, 1])
        if gap_high > gap_low:
            ax.axhspan(gap_low, gap_high, color="gold", alpha=0.22, label=f"真实带隙 ({gap_high - gap_low:.1f} kHz)")

        d_mm, h_mm, r_mm, theta_deg = x_raw[sample_idx]
        ax.set_title(f"样本 #{sample_idx} | d={d_mm:.2f}, h={h_mm:.2f}, r={r_mm:.2f}, θ={theta_deg:.1f}°", fontsize=9.5)
        ax.set_xlim(0, 3)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"])
        ax.set_ylabel("频率 (kHz)")
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(fontsize=7.5, loc="best")

    for empty_idx in range(k, rows * cols):
        axes[empty_idx // cols, empty_idx % cols].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bandgap_scatter(arrays: dict[str, np.ndarray], out_path: Path) -> None:
    mask = arrays["has_gap_true"]
    if not np.any(mask):
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    pairs = [
        ("第一完全带隙宽度 (kHz)", arrays["w_true"][mask], arrays["w_pred"][mask]),
        ("第一完全带隙中心频率 (kHz)", arrays["c_true"][mask], arrays["c_pred"][mask]),
    ]
    for ax, (title, vt, vp) in zip(axes, pairs):
        ax.scatter(vt, vp, s=16, alpha=0.65, edgecolors="none")
        lo = min(float(vt.min()), float(vp.min()))
        hi = max(float(vt.max()), float(vp.max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="y = x")
        ax.set_xlabel("COMSOL 真实值 (kHz)")
        ax.set_ylabel("ResMLP 预测值 (kHz)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    splits_dir = Path(args.splits_dir)
    test_npz = np.load(splits_dir / "test.npz")
    x_raw = test_npz["X"]
    x_norm = test_npz["X_norm"]
    y_true = test_npz["Y"]

    model = tf.keras.models.load_model(args.model_path)
    y_pred = model.predict(x_norm, batch_size=128, verbose=0)

    overall_m = regression_metrics(y_true, y_pred)
    low_m = regression_metrics(y_true[:, :, 0], y_pred[:, :, 0])
    high_m = regression_metrics(y_true[:, :, 1], y_pred[:, :, 1])
    gap_m, gap_arrays = evaluate_bandgap(y_true, y_pred)

    summary = {
        "test_samples": int(len(x_raw)),
        "overall": overall_m,
        "low_branch": low_m,
        "high_branch": high_m,
        "bandgap": gap_m,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_band_comparisons(x_raw, y_true, y_pred, out_dir / "test_band_comparison.png", args.num_plots, args.seed)
    plot_bandgap_scatter(gap_arrays, out_dir / "bandgap_scatter.png")

    print(f"=== 测试集评估报告 (N={len(x_raw)}) ===")
    print(f"整体:   MAE={overall_m['MAE_kHz']:.4f} kHz | RMSE={overall_m['RMSE_kHz']:.4f} kHz | R2={overall_m['R2']:.5f}")
    print(f"低频支: MAE={low_m['MAE_kHz']:.4f} kHz | RMSE={low_m['RMSE_kHz']:.4f} kHz | R2={low_m['R2']:.5f}")
    print(f"高频支: MAE={high_m['MAE_kHz']:.4f} kHz | RMSE={high_m['RMSE_kHz']:.4f} kHz | R2={high_m['R2']:.5f}")
    print("--- 第一完全带隙专项指标 ---")
    print(f"存在带隙分类准确率: {gap_m['bandgap_existence_acc']*100:.2f}% | F1={gap_m['bandgap_existence_f1']:.4f}")
    if "width_MAE_kHz" in gap_m:
        print(f"带隙宽度:     MAE={gap_m['width_MAE_kHz']:.4f} kHz | RMSE={gap_m['width_RMSE_kHz']:.4f} kHz")
        print(f"带隙中心频率: MAE={gap_m['center_MAE_kHz']:.4f} kHz | RMSE={gap_m['center_RMSE_kHz']:.4f} kHz")
    print(f"评估图表与指标已保存至: {out_dir}")


if __name__ == "__main__":
    main()
