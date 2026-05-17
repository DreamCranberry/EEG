# CLAUDE.md

本文件提供此仓库的代码结构和开发指引。

## 项目概述

基于 EEGNet 的 BCI Competition IV 2a 数据集运动想象分类（4类：左手、右手、脚、舌头）。包含标准 EEGNet 训练/评估和一个实验性的 UserFi 模型用于特征解耦（手势识别 + 用户身份识别，特征分离）。

## 数据集

BCI Competition IV 2a — 22 个 EEG 通道，9 名受试者（A01–A09）。GDF 文件：`*T.gdf`（训练集，事件码 769→1, 770→2, 771→3, 772→4）和 `*E.gdf`（评估集，标签在对应的 `.mat` 文件中，变量名为 `classlabel`）。预处理流程：7–47 Hz 带通滤波 → 2–6s 分段（epoching）→ 逐 trial 逐通道 z-score 标准化，EOG 通道标记为坏道。

## 常用命令

```bash
# 训练 EEGNet 模型（5折交叉验证）—— 使用 *T.gdf 文件
python train_main.py

# 测试/评估已训练的模型 —— 使用 *E.gdf 文件
python test_main.py

# 训练 UserFi 模型（特征解耦）
python train_userfi.py

# 运行模块自测试（需要真实数据文件）
python -m utils.data_utils
python -m utils.model_utils
python -m utils.train_utils
```

## 代码架构

### 文件布局

```
Data/
  BCICIV_2a_gdf/           # *.gdf 文件（A01T.gdf, A01E.gdf, ...）
  BCIICIV_2a_true_labels/  # 评估集 *.mat 标签文件
Models/                    # EEGNet 检查点：best_model_fold{N}.pth
  userfi/                  # UserFi 检查点
Outputs/
  train/                   # 训练摘要文本文件
  test/                    # 测试摘要（txt, CSV），按时间戳子目录存放
Figure/
  train/                   # 准确率曲线、混淆矩阵
  test/                    # 测试结果图
utils/
  data_utils.py   # 基于 MNE 的 GDF 加载、EEGDataset、z-score 标准化
  model_utils.py  # EEGNet：时间卷积 → 深度空间卷积 → 可分离卷积
  train_utils.py  # train_model（分层5折交叉验证）、绘图、摘要保存
  test_utils.py   # test_model、指标计算、CSV 导出、评估报告
  userfi_model.py # UserFi：EEGNet 骨干 + Primary/Auxiliary 头 + FeatureIntegration
  file_utils.py   # （未使用，占位文件）
  exp_utils.py    # （未使用，占位文件）
train_main.py               # EEGNet 训练入口
test_main.py                # EEGNet 评估入口
train_userfi.py             # UserFi 训练入口
```

### 处理流程

1. **数据加载**（`data_utils.py`）：MNE 读取 GDF → 7–47 Hz 带通滤波 → [2s, 6s] 分段 → 逐 trial 逐通道 z-score 标准化。
2. **数据集**（`EEGDataset`）：将 numpy 数组封装为 PyTorch `Dataset`，标签转为 0-based（`labels - 1`）。
3. **模型**（`model_utils.EEGNet`）：`unsqueeze(1)` 增加通道维度 → 时间卷积（F1=8, kernel=64）→ 深度空间卷积（D=2 → F1*D=16 通道）→ 可分离卷积（F2=16）→ 自适应展平 → Linear 分类器。展平尺寸通过对 dummy 输入做前向传播计算得到。
4. **训练**（`train_utils.train_model`）：对整个训练数据集（而非逐受试者）进行 `StratifiedKFold`（5折）。每折创建全新的 EEGNet。`ReduceLROnPlateau`（patience=15, factor=0.5），早停（patience=30）。每折最优模型保存到 `EEG/Models/best_model_fold{N}.pth`。
5. **测试**（`test_utils.test_model`）：从 `EEG/Models/` 加载已保存的 `.pth` 文件，在测试集上评估。`model_selection` 参数：`None`=全部模型，`str`=单个文件，`list`=多个文件，`'interactive'`=命令行交互选择。结果保存到 `Outputs/test/` 下按时间戳命名的子目录。
6. **UserFi**（`userfi_model.py`）：共享的 `EEGNetFeatureExtractor` 骨干 → `PrimaryModel`（手势，4分类）+ `AuxiliaryModel`（用户 ID，N 分类）→ `FeatureIntegration`（拼接 + 注意力）→ 集成的动作分类器。

### 模型参数

| 参数 | 默认值 | 说明 |
|-------|---------|------|
| F1 | 8 | 时间卷积滤波器数量 |
| D | 2 | 深度乘数 |
| F2 | 16 | 可分离卷积滤波器数（= F1 * D） |
| kernel_length | 64 | 时间卷积核大小 |
| drop_rate | 0.3 | Dropout 比率 |

### UserFi 损失函数

```python
loss_total = (alpha * loss_p + beta * loss_u + gamma * loss_sim) / (alpha + beta + gamma)
# alpha=1.0（手势 CE）, beta=0.5（用户 CE）, gamma=0.5（相似性惩罚）
```

相似性惩罚使用主特征和辅助特征之间的对称 KL 散度：`loss_sim = 1 / exp(0.5 * (DKL(p||q) + DKL(q||p)))`。最小化该损失项会推离两个特征空间，实现特征解耦。

### 已知问题与注意事项

- **`train_userfi.py` 数据加载有 bug**：`load_data_for_userfi()` 将文件路径列表作为第一个位置参数传给 `build_dataset_from_files()`（该函数期望 `data_dir`），运行时会失败。此外数据路径 `EEG\Data\raw` 与实际数据集位置不符。
- **UserFi `n_users` 默认值不一致**：`userfi_model.py` 硬编码了 `n_users=109` 作为默认值，但 `train_userfi.py` 中 `N_USERS = len(SUBJECTS)` = 9。模型默认值是误导性的。
- **导入风格不一致**：EEGNet 入口使用 `sys.path.insert(0, os.path.join(...))`，而 UserFi 使用 `sys.path.append('utils')`。
- **数据路径差异**：EEGNet 入口使用绝对路径（`r'd:\research\EEG\Data\...'`），UserFi 使用相对路径（`r'EEG\Data\raw'`）。所有路径假设 Windows 文件系统。
- **`evaluate()` 重复**：`train_utils.py` 和 `test_utils.py` 都定义了 `evaluate()` 函数。训练版本使用 sklearn 的 `accuracy_score`，测试版本使用 `np.mean(preds == labels)`。行为相同但实现不同。
- **`plot_confusion_matrix()`** 在 `train_utils.py`（保存到 `Figure/train/`）和 `test_utils.py`（保存到 `Figure/test/`）中各有一份完全相同的实现。
- **所有输出使用时间戳**命名，格式为 `%Y%m%d%H%M`。
- **数据标准化**是逐 trial 逐通道的 z-score（非全局标准化）。
