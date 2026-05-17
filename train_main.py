# -*- coding: utf-8 -*-
import sys
import os

# 添加utils目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

import numpy as np
import torch

# 导入utils模块中的工具
from data_utils import build_dataset_from_files
from train_utils import train_model, plot_results, plot_confusion_matrix, save_training_summary

# ==================== 配置参数 ====================

# 数据路径配置
DATA_DIR = r'd:\research\EEG\Data\BCICIV_2a_gdf'      # GDF数据文件目录

# 训练集受试者选择（以 'T' 结尾）
# 可以修改，如 ['A01T', 'A02T'] 或 ['A01T', 'A02T', 'A03T', 'A04T', 'A05T', 'A06T', 'A07T', 'A08T', 'A09T']
SUBJECTS = ['A01T','A02T','A03T','A04T','A05T','A06T','A07T','A08T','A09T']

# 数据加载参数
USE_TRUE_LABELS = False  # 训练集通常使用GDF文件中的标签，不需要真实标签

# 模型参数
N_CHANNELS = 22      # EEG通道数
N_SAMPLES = 1001     # 时间采样点数
N_CLASSES = 4        # 类别数（左手、右手、脚、舌头）
TARGET_NAMES = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']

# 训练参数
N_FOLDS = 5          # 交叉验证折数
N_EPOCHS = 100       # 训练轮数
BATCH_SIZE = 32      # 批次大小
LEARNING_RATE = 0.001  # 学习率

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 主程序 ====================

def main():
    print("="*70)
    print("EEGNet Motor Imagery Classification - Model Training")
    print("="*70)
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Subjects: {SUBJECTS}")
    print(f"Training config: {N_FOLDS}-Fold CV | Epochs: {N_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print("="*70)
    
    # Step 1: 加载训练数据集
    print("\n[Step 1] Loading training dataset...")
    print("-"*70)
    
    try:
        data, labels, subject_info = build_dataset_from_files(
            data_dir=DATA_DIR,
            label_dir=None,  # 训练集不需要额外标签
            subjects=SUBJECTS,
            use_true_labels=USE_TRUE_LABELS
        )
        print(f"\nData loaded successfully!")
        print(f"Data shape: {data.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Subject info: {subject_info}")
    except Exception as e:
        print(f"Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: 训练模型
    print("\n[Step 2] Training model with cross-validation...")
    print("-"*70)
    
    try:
        fold_results, all_preds, all_labels = train_model(
            data=data,
            labels=labels,
            n_folds=N_FOLDS,
            n_epochs=N_EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LEARNING_RATE,
            device=device
        )
        print(f"\nModel training completed!")
    except Exception as e:
        print(f"Model training failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: 绘制训练结果
    print("\n[Step 3] Plotting training results...")
    print("-"*70)
    
    try:
        plot_results(fold_results)
    except Exception as e:
        print(f"Plotting results failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 4: 绘制混淆矩阵
    print("\n[Step 4] Generating confusion matrix...")
    print("-"*70)
    
    try:
        plot_confusion_matrix(all_labels, all_preds, class_names=TARGET_NAMES)
    except Exception as e:
        print(f"Confusion matrix generation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 5: 保存训练摘要
    print("\n[Step 5] Saving training summary...")
    print("-"*70)
    
    try:
        config = {
            'DATA_DIR': DATA_DIR,
            'device': str(device),
            'N_FOLDS': N_FOLDS,
            'N_EPOCHS': N_EPOCHS,
            'BATCH_SIZE': BATCH_SIZE,
            'LEARNING_RATE': LEARNING_RATE,
            'N_CLASSES': N_CLASSES,
            'TARGET_NAMES': TARGET_NAMES
        }
        save_training_summary(
            fold_results=fold_results,
            all_labels=all_labels,
            all_preds=all_preds,
            data=data,
            labels=labels,
            subject_info=subject_info,
            config=config
        )
    except Exception as e:
        print(f"Saving training summary failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("Training workflow completed!")
    print("Models saved to: EEG/Models/")
    print("Figures saved to: EEG/Figure/train/")
    print("Summary saved to: EEG/Outputs/train/")
    print("="*70)


if __name__ == "__main__":
    main()
