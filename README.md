# Deep Learning for Band Structure Prediction and Bandgap Evaluation in 2D Phononic Crystal Plates

基于**物理引导残差网络（BandResMLP）**的二维声子晶体板能带结构预测与第一完全带隙评估项目。结合 **COMSOL Multiphysics + MATLAB LiveLink** 自动化参数化仿真采样与 **TensorFlow/Keras** 深度学习代理模型，实现毫秒级能带色散曲线预测与带隙特性分析。

---

## 核心特性

- **自动化数据生成**：基于 COMSOL 2D 板模型 (`ai.mph`) 与 MATLAB 脚本 (`generate_band_data.m`)，采用拉丁超立方抽样（LHS）在 4D 几何参数空间自动求解特征频率，并依据面外位移占比（阈值 `0.1`）筛选目标模态。
- **物理引导网络结构 (`BandResMLP`)**：
  - 5 层 Pre-Norm 残差 MLP 块（`hidden_dim=256`，SiLU 激活，`dropout=0.05`）。
  - **非交叉输出头 (`NonCrossingBandHead`)**：将网络原始输出参数化为 $(f_{\text{low}}, f_{\text{low}} + \text{softplus}(\Delta f))$，从结构上严格保证任意波矢点满足 $f_{\text{low}} \le f_{\text{high}}$。
- **物理引导损失函数 (`BandPhysicsLoss`)**：融合频率均方误差（MSE）与波矢轴一阶差分（群速度相关）梯度 MSE（`grad_weight=0.5`），提升色散曲线光滑度与带隙极值点精度。
- **端到端工作流**：涵盖数据划分（无泄露 8:1:1 划分与 Z-score 标准化）、模型训练、测试集与带隙专项评估、以及单样本毫秒级实时预测可视化。

---

## 输入参数与输出定义

| 维度 | 变量名 | 物理意义 | 采样范围 |
| :--- | :--- | :--- | :--- |
| 输入 1 | `d_mm` | 几何参数 $d$ | $[1.0, 3.0]\text{ mm}$ |
| 输入 2 | `h_mm` | 板厚 $h$（对应 `plate/to1`） | $[3.0, 5.5]\text{ mm}$ |
| 输入 3 | `r_mm` | 几何参数 $r$ | $[2.0, 4.5]\text{ mm}$ |
| 输入 4 | `theta_deg` | 旋转角 $\theta$ | $[0.0, 30.0]^\circ$ |
| **输出** | `f_low`, `f_high` | 沿 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$（$q \in [0, 3]$，步长 $0.05$，共 61 点）的低频支与高频支频率 | 单位：$\text{kHz}$，形状 `(61, 2)` |

---

## 模型架构与实验结果

### 网络架构
![Network Architecture](nn_architecture.png)

### 测试集性能（409 组独立测试样本）
数据集共 **4,097** 组有效样本，按 **8:1:1** 划分为训练集（3,278）、验证集（410）与测试集（409）。

| 评估指标 | 数值 |
| :--- | :--- |
| **全谱 MAE / RMSE** | `0.0731 kHz` / `0.1085 kHz` |
| **全谱 $R^2$** | `0.999995` |
| **低频支 MAE / RMSE / $R^2$** | `0.0557 kHz` / `0.0899 kHz` / `0.999992` |
| **高频支 MAE / RMSE / $R^2$** | `0.0906 kHz` / `0.1244 kHz` / `0.999986` |
| **带隙存在性准确率 / F1** | `99.76%` / `0.9974`（测试集含带隙样本 194 组） |
| **带隙宽度 MAE / RMSE** | `0.2884 kHz` / `0.3686 kHz` |
| **带隙中心频率 MAE / RMSE** | `0.1078 kHz` / `0.1507 kHz` |

### 训练曲线与预测对比

| 训练与验证损失曲线 | 测试集能带预测对比 | 带隙宽度与中心频率散点图 |
| :---: | :---: | :---: |
| ![Loss Curve](ml/checkpoints/loss_curve.png) | ![Band Comparison](ml/eval_results/test_band_comparison.png) | ![Bandgap Scatter](ml/eval_results/bandgap_scatter.png) |

---

## 项目结构

```text
├── ai.mph                              # COMSOL 2D 声子晶体板有限元模型
├── generate_band_data.m                # COMSOL with MATLAB 批量能带数据生成脚本
├── plot_band_training.m                # MATLAB 训练数据能带可视化脚本
├── band_data/
│   └── band_training.csv               # 导出的能带训练数据集 (4097 组样本)
├── ml/
│   ├── dataset.py                      # CSV 读取、去重、Z-score 标准化与 tf.data 构建
│   ├── model.py                        # BandResMLP 与 NonCrossingBandHead 定义
│   ├── loss.py                         # BandPhysicsLoss 物理引导损失函数
│   ├── split_dataset.py                # 8:1:1 数据集划分脚本
│   ├── train.py                        # 模型训练脚本
│   ├── evaluate.py                     # 测试集回归精度与带隙指标评估脚本
│   ├── predict_band.py                 # 单组几何参数实时能带预测与绘图
│   ├── splits/                         # 划分后的 train/val/test.npz 与 scaler.json
│   ├── checkpoints/                    # 预训练权重 best_model.keras、训练配置与损失曲线
│   └── eval_results/                   # 评估指标 metrics.json 与对比图
├── nn_architecture.png                 # 网络架构图
├── project_map.png                     # 项目结构与依赖关系图
├── 502026340029_金东方_性能分析与研究报告.pdf
├── 502026340029_金东方_性能分析与研究报告.pptx
├── 502026340029_金东方_性能分析与研究报告2.pptx
└── 基于深度学习的二维声子晶体板能带预测与带隙评估研究.docx
```

---

## 快速开始

### 1. 环境依赖
Python 3.10+ 环境，安装主要依赖：
```bash
pip install tensorflow numpy matplotlib
```

### 2. 实时能带预测（直接使用预训练模型）
编辑 [ml/predict_band.py](ml/predict_band.py) 顶部的几何参数（`d_mm`, `h_mm`, `r_mm`, `theta_deg`）后运行：
```bash
python ml/predict_band.py
```
程序将输出推理耗时、第一完全带隙范围/带宽/中心频率，并绘制 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 能带图。

### 3. 从头划分数据、训练与评估
```bash
# 1. 按 8:1:1 划分数据集并保存标准化参数
python ml/split_dataset.py

# 2. 训练 BandResMLP 模型（默认 300 epochs, AdamW, grad_weight=0.5）
python ml/train.py

# 3. 在测试集上评估能带精度与带隙指标
python ml/evaluate.py
```

### 4. COMSOL 数据生成与 MATLAB 绘图（可选）
在 **COMSOL with MATLAB** 环境中运行：
```matlab
% 批量生成或续跑能带数据
generate_band_data

% 绘制指定样本能带图（例如第 5 组）
plot_band_training([], 5)
```
