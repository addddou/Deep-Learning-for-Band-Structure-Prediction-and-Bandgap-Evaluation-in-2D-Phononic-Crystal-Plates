"""输入几何参数，实时预测能带并弹出能带图。"""

# ==================== 在这里修改你的几何参数 ====================
d_mm = 2.12       # 范围建议: [1.0, 3.0] mm
h_mm = 3.53      # 范围建议: [3.0, 5.5] mm
r_mm = 2.04      # 范围建议: [2.0, 4.5] mm
theta_deg = 28.4 # 范围建议: [0.0, 30.0] deg
# ============================================================

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from dataset import Standardizer  # noqa: E402
import loss  # noqa: F401, E402  (register BandPhysicsLoss)
import model as band_model  # noqa: F401, E402  (register NonCrossingBandHead)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCALER_PATH = ML_DIR / "splits" / "scaler.json"
MODEL_PATH = ML_DIR / "checkpoints" / "best_model.keras"


def check_bounds(d: float, h: float, r: float, theta: float) -> None:
    bounds = [("d_mm", d, 1.0, 3.0), ("h_mm", h, 3.0, 5.5), ("r_mm", r, 2.0, 4.5), ("theta_deg", theta, 0.0, 30.0)]
    for name, val, lo, hi in bounds:
        if not (lo <= val <= hi):
            print(f"[提示] {name}={val} 超出训练区间 [{lo}, {hi}]，外推结果仅供参考。")


def main() -> None:
    check_bounds(d_mm, h_mm, r_mm, theta_deg)

    scaler = Standardizer.load(SCALER_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    x_raw = np.array([[d_mm, h_mm, r_mm, theta_deg]], dtype=np.float32)
    x_norm = scaler.transform(x_raw)

    # 预热一次后计时推理，反映真实实时预测速度
    _ = model(x_norm, training=False)
    t0 = time.perf_counter()
    pred = model(x_norm, training=False).numpy()[0]  # (61, 2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    f_low = pred[:, 0]
    f_high = pred[:, 1]
    gap_low = float(np.max(f_low))
    gap_high = float(np.min(f_high))
    gap_width = gap_high - gap_low
    gap_center = 0.5 * (gap_high + gap_low)

    print(f"=== 实时能带预测 (耗时 {elapsed_ms:.2f} ms) ===")
    print(f"几何参数: d={d_mm:.4g} mm, h={h_mm:.4g} mm, r={r_mm:.4g} mm, theta={theta_deg:.4g} deg")
    print(f"低频支范围: [{f_low.min():.3f}, {gap_low:.3f}] kHz")
    print(f"高频支范围: [{gap_high:.3f}, {f_high.max():.3f}] kHz")
    if gap_width > 0:
        print(f"存在第一完全带隙: [{gap_low:.3f}, {gap_high:.3f}] kHz | 带宽 = {gap_width:.3f} kHz | 中心频率 = {gap_center:.3f} kHz")
    else:
        print(f"无完全带隙 (高低频最小间距 = {gap_width:.3f} kHz)")

    q = np.linspace(0.0, 3.0, len(f_low))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(q, f_low, "b-", linewidth=2.2, label="低频支 (Low Branch)")
    ax.plot(q, f_high, "r-", linewidth=2.2, label="高频支 (High Branch)")

    if gap_width > 0:
        ax.axhspan(gap_low, gap_high, color="gold", alpha=0.28,
                   label=f"第一完全带隙: {gap_width:.2f} kHz ({gap_low:.1f}~{gap_high:.1f})")

    ax.set_xlim(0, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"], fontsize=11)
    ax.set_ylabel("频率 (kHz)", fontsize=11)
    ax.set_xlabel("波矢路径", fontsize=11)
    ax.set_title(
        f"实时能带预测 ({elapsed_ms:.2f} ms)\n"
        f"d={d_mm:.3g} mm, h={h_mm:.3g} mm, r={r_mm:.3g} mm, θ={theta_deg:.3g}°",
        fontsize=12,
    )
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
