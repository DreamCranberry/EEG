"""
EEG项目工具模块

包含以下子模块:
- data_utils: 数据处理工具，包含EEGDataset类和preprocess_data函数
- model_utils: 模型定义，包含EEGNet神经网络模型
- train_utils: 训练工具，包含训练、评估和可视化函数

快速验证:
    python -m utils.data_utils
    python -m utils.model_utils
    python -m utils.train_utils
"""

from .data_utils import EEGDataset, preprocess_data
from .model_utils import EEGNet
from .train_utils import train_one_epoch, evaluate, train_model, plot_results

__all__ = [
    'EEGDataset',
    'preprocess_data',
    'EEGNet',
    'train_one_epoch',
    'evaluate',
    'train_model',
    'plot_results'
]
