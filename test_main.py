# -*- coding: utf-8 -*-
import sys
import os

# 添加utils目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

import numpy as np
import torch

# 导入utils模块中的工具
from data_utils import build_dataset_from_files
from test_utils import (test_model, save_test_summary, plot_test_results, plot_confusion_matrix,
                        calculate_detailed_metrics, save_results_for_comparison, print_evaluation_report)

# ==================== 配置参数 ====================

# 数据路径配置
DATA_DIR = r'd:\research\EEG\Data\BCICIV_2a_gdf'      # GDF数据文件目录
LABEL_DIR = r'd:\research\EEG\Data\BCIICIV_2a_true_labels'  # 标签文件目录（评估集需要）

# 评估集受试者选择（以 'E' 结尾）
# 只加载评估集（E结尾），不加载训练集（T结尾）
SUBJECTS = ['A01E']  # 可以修改，如 ['A01E', 'A02E'] 或 ['A01E', 'A02E', 'A03E', 'A04E', 'A05E', 'A06E', 'A07E', 'A08E', 'A09E']
#加载模型选择
MODEL_SELECTION = None # 修改这里来选择特定模型，例如: 'best_model.pth' 或 ['model1.pth', 'model2.pth']

# 数据加载参数
USE_TRUE_LABELS = True  # 评估集必须使用真实标签

# 模型参数
N_CHANNELS = 22      # EEG通道数
N_SAMPLES = 1001     # 时间采样点数
N_CLASSES = 4        # 类别数（左手、右手、脚、舌头）
TARGET_NAMES = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']

# 测试参数
BATCH_SIZE = 32      # 批次大小
MODEL_DIR = r'EEG/Models'  # 模型保存目录

# 实验标识（用于区分不同实验配置）
EXPERIMENT_NAME = "baseline"  # 修改此名称以区分不同实验

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 主程序 ====================

def main():
    print("="*70)
    print("EEGNet Motor Imagery Classification - Model Testing")
    print("="*70)
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Label directory: {LABEL_DIR}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Subjects: {SUBJECTS}")
    print(f"Experiment name: {EXPERIMENT_NAME}")
    print("="*70)
    
    # Step 1: 加载测试数据集（评估集）
    print("\n[Step 1] Loading test dataset...")
    print("-"*70)
    
    try:
        # 构建测试数据集，仿照train_model的数据加载方式
        test_subjects = SUBJECTS
        print(f"Loading evaluation subjects: {test_subjects}")
        
        data, labels, subject_info = build_dataset_from_files(
            data_dir=DATA_DIR,
            label_dir=LABEL_DIR,  # 评估集需要标签
            subjects=test_subjects,
            use_true_labels=True  # 必须使用真实标签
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
    
    # Step 2: 使用test_model函数评估模型
    print("\n[Step 2] Evaluating models on test set...")
    print("-"*70)
    
    try:
        # 调用test_model函数进行模型评估
        # model_selection 参数可选:
        #   - None: 测试所有模型（默认）
        #   - str: 指定单个模型文件名（如 'my_model.pth'）
        #   - list: 指定多个模型文件名（如 ['model1.pth', 'model2.pth']）
        #   - 'interactive': 交互式选择模型
        fold_results, all_preds, all_labels, test_summary = test_model(
            data=data,
            labels=labels,
            model_dir=MODEL_DIR,
            batch_size=BATCH_SIZE,
            device=device,
            model_selection=MODEL_SELECTION  # 修改这里来选择特定模型，例如: 'best_model.pth' 或 ['model1.pth', 'model2.pth']
        )
        print(f"\nModel evaluation completed!")
        
        # 保存测试摘要到txt，获取文件夹路径
        summary_file, folder_path = save_test_summary(test_summary)
    except Exception as e:
        print(f"Model evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Step 3: 生成详细评估报告
    print("\n[Step 3] Generating evaluation report...")
    print("-"*70)
    print_evaluation_report(fold_results, all_labels, all_preds, subject_info)

    # Step 4: 保存结果供后续对比
    print("\n[Step 4] Saving results for comparison...")
    print("-"*70)

    try:
        # 准备配置字典
        config = {
            'SUBJECTS': SUBJECTS,
            'BATCH_SIZE': BATCH_SIZE,
            'MODEL_DIR': MODEL_DIR,
            'DATA_DIR': DATA_DIR,
            'N_CLASSES': N_CLASSES,
            'TARGET_NAMES': TARGET_NAMES
        }
        # 使用与 save_test_summary 相同的文件夹
        csv_file = save_results_for_comparison(
            fold_results=fold_results,
            all_labels=all_labels,
            all_preds=all_preds,
            subject_info=subject_info,
            test_summary=test_summary,
            experiment_name=EXPERIMENT_NAME,
            folder_path=folder_path,
            config=config
        )
        if csv_file:
            print(f"\nResults saved successfully: {csv_file}")
    except Exception as e:
        print(f"Saving results failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 5: 绘制结果图表
    print("\n[Step 5] Plotting results...")
    print("-"*70)

    try:
        # 绘制测试结果图表，传入受试者信息
        plot_test_results(fold_results, subjects=SUBJECTS)
    except Exception as e:
        print(f"Plotting results failed: {e}")
    
    # Step 6: 绘制混淆矩阵
    print("\n[Step 6] Generating confusion matrix...")
    print("-"*70)
    
    try:
        plot_confusion_matrix(all_labels, all_preds)
    except Exception as e:
        print(f"Confusion matrix generation failed: {e}")

    print("\n" + "="*70)
    print("Testing workflow completed!")
    print("="*70)


if __name__ == "__main__":
    main()
