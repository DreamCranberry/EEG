# -*- coding: utf-8 -*-
"""
UserFi 模型训练脚本
用于运动想象分类和受试者身份识别的联合训练
使用与 train_main.py 相同的数据加载和结果保存方式
"""
import sys
import os

# 添加utils目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 导入工具模块
from data_utils import build_dataset_from_files, EEGDataset
from userfi_model import UserFiModel, UserFiLoss

# ==================== 配置参数 ====================

# 数据路径配置
DATA_DIR = r'd:\research\EEG\Data\BCICIV_2a_gdf'
LABEL_DIR = r'd:\research\EEG\Data\BCIICIV_2a_true_labels'

# 训练集受试者选择
SUBJECTS = ['A01T', 'A02T', 'A03T', 'A04T', 'A05T', 'A06T', 'A07T', 'A08T', 'A09T']

# 数据加载参数
USE_TRUE_LABELS = False

# 模型参数
N_CHANNELS = 22
N_SAMPLES = 1001
N_CLASSES = 4
N_USERS = len(SUBJECTS)
TARGET_NAMES = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']

# 训练参数
N_FOLDS = 5
N_EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# 损失权重
ALPHA = 1.0
BETA = 0.3
GAMMA = 0.1

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 保存路径
SAVE_DIR = r'EEG\Models\userfi'
os.makedirs(SAVE_DIR, exist_ok=True)


# ==================== UserFi 数据集 ====================

class UserFiDataset(torch.utils.data.Dataset):
    """
    UserFi 数据集，同时返回运动想象标签和用户ID
    """
    def __init__(self, data, gesture_labels, user_ids):
        self.data = torch.FloatTensor(data)
        self.gesture_labels = torch.LongTensor(gesture_labels - 1)  # 转为0-based
        self.user_ids = torch.LongTensor(user_ids)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (self.data[idx],
                self.gesture_labels[idx],
                self.user_ids[idx])


# ==================== 训练函数 ====================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    loss_p_sum = 0
    loss_u_sum = 0
    loss_sim_sum = 0

    correct_gesture = 0
    correct_user = 0
    total = 0

    for batch_idx, (data, gesture_labels, user_ids) in enumerate(loader):
        data = data.to(device)
        gesture_labels = gesture_labels.to(device)
        user_ids = user_ids.to(device)

        optimizer.zero_grad()

        # 前向传播
        pred_gesture, pred_user, pred_integrated, f_primary, f_auxiliary = \
            model(data, return_features=True)

        # 计算损失
        loss, loss_dict = criterion(pred_gesture, pred_user,
                                     gesture_labels, user_ids,
                                     f_primary, f_auxiliary)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        loss_p_sum += loss_dict['loss_primary']
        loss_u_sum += loss_dict['loss_auxiliary']
        loss_sim_sum += loss_dict['loss_similarity']

        # 计算准确率
        _, predicted_gesture = pred_gesture.max(1)
        _, predicted_user = pred_user.max(1)

        correct_gesture += predicted_gesture.eq(gesture_labels).sum().item()
        correct_user += predicted_user.eq(user_ids).sum().item()
        total += gesture_labels.size(0)

    n_batches = len(loader)
    return {
        'loss': total_loss / n_batches,
        'loss_primary': loss_p_sum / n_batches,
        'loss_auxiliary': loss_u_sum / n_batches,
        'loss_similarity': loss_sim_sum / n_batches,
        'acc_gesture': correct_gesture / total,
        'acc_user': correct_user / total
    }


def evaluate(model, loader, criterion, device):
    """验证并返回详细预测结果"""
    model.eval()
    total_loss = 0

    all_preds_gesture = []
    all_preds_user = []
    all_preds_integrated = []
    all_labels_gesture = []
    all_labels_user = []

    with torch.no_grad():
        for data, gesture_labels, user_ids in loader:
            data = data.to(device)
            gesture_labels = gesture_labels.to(device)
            user_ids = user_ids.to(device)

            # 前向传播
            pred_gesture, pred_user, pred_integrated, f_primary, f_auxiliary = \
                model(data, return_features=True)

            # 计算损失
            loss, _ = criterion(pred_gesture, pred_user,
                               gesture_labels, user_ids,
                               f_primary, f_auxiliary)
            total_loss += loss.item()

            # 收集预测结果
            _, predicted_gesture = pred_gesture.max(1)
            _, predicted_user = pred_user.max(1)
            _, predicted_integrated = pred_integrated.max(1)

            all_preds_gesture.extend(predicted_gesture.cpu().numpy())
            all_preds_user.extend(predicted_user.cpu().numpy())
            all_preds_integrated.extend(predicted_integrated.cpu().numpy())
            all_labels_gesture.extend(gesture_labels.cpu().numpy())
            all_labels_user.extend(user_ids.cpu().numpy())

    n_batches = len(loader)

    # 计算各模型准确率
    acc_gesture = accuracy_score(all_labels_gesture, all_preds_gesture)
    acc_user = accuracy_score(all_labels_user, all_preds_user)
    acc_integrated = accuracy_score(all_labels_gesture, all_preds_integrated)

    return {
        'loss': total_loss / n_batches,
        'acc_gesture': acc_gesture,
        'acc_user': acc_user,
        'acc_integrated': acc_integrated,
        'preds_gesture': np.array(all_preds_gesture),
        'preds_user': np.array(all_preds_user),
        'preds_integrated': np.array(all_preds_integrated),
        'labels_gesture': np.array(all_labels_gesture),
        'labels_user': np.array(all_labels_user)
    }


# ==================== 交叉验证训练 ====================

def train_model_cv(data, labels, subject_ids, n_folds=5, n_epochs=100,
                   batch_size=32, lr=0.001, device=None):
    """
    使用交叉验证训练 UserFi 模型
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建数据集
    dataset = UserFiDataset(data, labels, subject_ids)

    # 使用手势标签进行分层K折划分
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_results = []

    # 存储所有折的预测结果（用于绘制总体混淆矩阵）
    all_preds_gesture = []
    all_preds_integrated = []
    all_labels = []

    print(f"\n{'='*70}")
    print(f"UserFi Cross-Validation: {n_folds}-Fold | Epochs: {n_epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"Data shape: {data.shape} | Gesture Classes: {np.unique(labels)} | Users: {np.unique(subject_ids)}")
    print(f"Loss weights: alpha={ALPHA}, beta={BETA}, gamma={GAMMA}")
    print(f"{'='*70}\n")

    for fold, (train_idx, val_idx) in enumerate(skf.split(data, labels)):
        print(f"--- Fold {fold + 1}/{n_folds} ---")
        print(f"  Train: {len(train_idx)} samples | Val: {len(val_idx)} samples")

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        # 创建模型
        model = UserFiModel(
            n_channels=N_CHANNELS,
            n_samples=N_SAMPLES,
            n_classes=N_CLASSES,
            n_users=N_USERS,
            primary_hidden=64,
            auxiliary_hidden=64
        ).to(device)

        # 创建损失函数和优化器
        criterion = UserFiLoss(alpha=ALPHA, beta=BETA, gamma=GAMMA)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=15
        )

        best_val_acc = 0.0
        best_model_state = None
        patience_counter = 0
        max_patience = 30

        history = {
            'train_loss': [], 'train_acc_gesture': [], 'train_acc_user': [],
            'val_loss': [], 'val_acc_gesture': [], 'val_acc_user': [], 'val_acc_integrated': []
        }

        for epoch in range(n_epochs):
            # 训练
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)

            # 验证
            val_metrics = evaluate(model, val_loader, criterion, device)

            scheduler.step(val_metrics['loss'])

            # 记录历史
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc_gesture'].append(train_metrics['acc_gesture'])
            history['train_acc_user'].append(train_metrics['acc_user'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc_gesture'].append(val_metrics['acc_gesture'])
            history['val_acc_user'].append(val_metrics['acc_user'])
            history['val_acc_integrated'].append(val_metrics['acc_integrated'])

            # 早停检查
            if val_metrics['acc_integrated'] > best_val_acc:
                best_val_acc = val_metrics['acc_integrated']
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= max_patience:
                print(f"  >>> Fold {fold+1} Early Stopping at Epoch {epoch+1}")
                break

            if (epoch + 1) % 25 == 0 or epoch == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Epoch [{epoch+1:3d}/{n_epochs}] "
                      f"Train Loss: {train_metrics['loss']:.4f} "
                      f"Gesture Acc: {train_metrics['acc_gesture']:.4f} "
                      f"User Acc: {train_metrics['acc_user']:.4f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} "
                      f"Gesture Acc: {val_metrics['acc_gesture']:.4f} "
                      f"Integrated Acc: {val_metrics['acc_integrated']:.4f} | LR: {current_lr:.6f}")

        # 加载最佳模型
        model.load_state_dict(best_model_state)

        # 保存模型
        fold_model_path = os.path.join(SAVE_DIR, f'best_model_fold{fold+1}.pth')
        torch.save({
            'fold': fold + 1,
            'model_state_dict': best_model_state,
            'best_acc': best_val_acc,
            'history': history
        }, fold_model_path)

        # 最终验证
        final_metrics = evaluate(model, val_loader, criterion, device)

        print(f"  >>> Fold {fold+1} Best Integrated Acc: {best_val_acc:.4f}")
        print(f"      Final - Gesture: {final_metrics['acc_gesture']:.4f}, "
              f"User: {final_metrics['acc_user']:.4f}, "
              f"Integrated: {final_metrics['acc_integrated']:.4f}\n")

        fold_results.append({
            'fold': fold + 1,
            'best_acc': best_val_acc,
            'final_acc_integrated': final_metrics['acc_integrated'],
            'final_acc_gesture': final_metrics['acc_gesture'],
            'final_acc_user': final_metrics['acc_user'],
            'history': history
        })

        # 收集预测结果
        all_preds_gesture.extend(final_metrics['preds_gesture'])
        all_preds_integrated.extend(final_metrics['preds_integrated'])
        all_labels.extend(final_metrics['labels_gesture'])

        del model
        torch.cuda.empty_cache()

    return fold_results, np.array(all_preds_gesture), np.array(all_preds_integrated), np.array(all_labels)


# ==================== 可视化函数 ====================

def plot_results(fold_results, save_dir=r'EEG\Figure\train'):
    """绘制训练结果曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 图1: 手势识别准确率
    ax = axes[0, 0]
    for i, res in enumerate(fold_results):
        h = res['history']
        ax.plot(h['train_acc_gesture'], linestyle='-', alpha=0.4, color='tab:blue', linewidth=0.8)
        ax.plot(h['val_acc_gesture'], linestyle='-', alpha=0.7, color='tab:orange', linewidth=1.2)
    ax.set_title('Gesture Recognition Accuracy per Fold', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(['Train Acc (each fold)', 'Val Acc (each fold)'], loc='lower right')
    ax.grid(True, alpha=0.3)

    # 图2: 用户识别准确率
    ax = axes[0, 1]
    for i, res in enumerate(fold_results):
        h = res['history']
        ax.plot(h['train_acc_user'], linestyle='-', alpha=0.4, color='tab:green', linewidth=0.8)
        ax.plot(h['val_acc_user'], linestyle='-', alpha=0.7, color='tab:red', linewidth=1.2)
    ax.set_title('User Recognition Accuracy per Fold', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(['Train Acc (each fold)', 'Val Acc (each fold)'], loc='lower right')
    ax.grid(True, alpha=0.3)

    # 图3: 集成模型准确率
    ax = axes[1, 0]
    for i, res in enumerate(fold_results):
        h = res['history']
        ax.plot(h['val_acc_integrated'], linestyle='-', alpha=0.7, linewidth=1.5)
    ax.set_title('Integrated Model Validation Accuracy per Fold', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend([f'Fold {i+1}' for i in range(len(fold_results))], loc='lower right')
    ax.grid(True, alpha=0.3)

    # 图4: 各折最佳准确率对比
    ax = axes[1, 1]
    accs_gesture = [r['final_acc_gesture'] for r in fold_results]
    accs_user = [r['final_acc_user'] for r in fold_results]
    accs_integrated = [r['best_acc'] for r in fold_results]

    x = np.arange(len(fold_results))
    width = 0.25

    bars1 = ax.bar(x - width, accs_gesture, width, label='Gesture', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x, accs_user, width, label='User', color='coral', alpha=0.8)
    bars3 = ax.bar(x + width, accs_integrated, width, label='Integrated', color='seagreen', alpha=0.8)

    ax.set_title('Best Validation Accuracy per Fold\n(Gesture vs User vs Integrated)', fontsize=13)
    ax.set_xlabel('Fold')
    ax.set_ylabel('Accuracy')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i+1}' for i in range(len(fold_results))])
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    # 保存
    timestamp = datetime.now().strftime('%Y%m%d%H%M')
    os.makedirs(save_dir, exist_ok=True)
    filename = f'{save_dir}\\{timestamp}_UserFi_results.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Results figure saved to: {filename}")

    # 打印摘要
    print(f"\n{'='*60}")
    print(f"Cross-Validation Results Summary:")
    print(f"{'='*60}")
    for r in fold_results:
        print(f"  Fold {r['fold']}:")
        print(f"    Gesture Acc:    {r['final_acc_gesture']:.4f}")
        print(f"    User Acc:       {r['final_acc_user']:.4f}")
        print(f"    Integrated Acc: {r['best_acc']:.4f}")
    print(f"  {'-'*50}")
    print(f"  Mean Gesture Acc:    {np.mean(accs_gesture):.4f} +/- {np.std(accs_gesture):.4f}")
    print(f"  Mean User Acc:       {np.mean(accs_user):.4f} +/- {np.std(accs_user):.4f}")
    print(f"  Mean Integrated Acc: {np.mean(accs_integrated):.4f} +/- {np.std(accs_integrated):.4f}")


def plot_confusion_matrices(all_labels, all_preds_gesture, all_preds_integrated,
                           class_names=None, save_dir=r'EEG\Figure\train'):
    """绘制主模型和集成模型的混淆矩阵"""
    if class_names is None:
        class_names = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 主模型混淆矩阵
    cm_gesture = confusion_matrix(all_labels, all_preds_gesture)
    sns.heatmap(cm_gesture, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title('Confusion Matrix - Primary Model (Gesture)', fontsize=14)
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')

    # 集成模型混淆矩阵
    cm_integrated = confusion_matrix(all_labels, all_preds_integrated)
    sns.heatmap(cm_integrated, annot=True, fmt='d', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title('Confusion Matrix - Integrated Model', fontsize=14)
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')

    plt.tight_layout()

    # 保存
    timestamp = datetime.now().strftime('%Y%m%d%H%M')
    os.makedirs(save_dir, exist_ok=True)
    filename = f'{save_dir}\\{timestamp}_UserFi_confusion_matrix.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Confusion matrices saved: {filename}")


def save_training_summary(fold_results, all_labels, all_preds_gesture, all_preds_integrated,
                          data, labels, subject_info, config, save_dir=r'EEG\Outputs\train'):
    """保存训练摘要"""
    timestamp = datetime.now().strftime('%Y%m%d%H%M')
    os.makedirs(save_dir, exist_ok=True)
    summary_filename = f'{save_dir}\\{timestamp}_UserFi_training_summary.txt'

    # 计算总体准确率
    overall_acc_gesture = accuracy_score(all_labels, all_preds_gesture)
    overall_acc_integrated = accuracy_score(all_labels, all_preds_integrated)

    with open(summary_filename, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("UserFi Model Training Summary\n")
        f.write("="*70 + "\n\n")
        f.write(f"Training time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Data directory: {config.get('DATA_DIR', 'N/A')}\n")
        f.write(f"Using device: {config.get('device', 'N/A')}\n\n")

        f.write("[Data Information]\n")
        f.write(f"  Data shape: {data.shape}\n")
        f.write(f"  Total samples: {len(labels)}\n")
        f.write(f"  Number of classes: {config.get('N_CLASSES', 4)}\n")
        f.write(f"  Number of users: {config.get('N_USERS', 9)}\n")
        f.write(f"  Subjects: {list(subject_info.keys())}\n\n")

        f.write("[Training Parameters]\n")
        f.write(f"  Cross-validation folds: {config.get('N_FOLDS', 5)}\n")
        f.write(f"  Training epochs: {config.get('N_EPOCHS', 100)}\n")
        f.write(f"  Batch size: {config.get('BATCH_SIZE', 32)}\n")
        f.write(f"  Learning rate: {config.get('LEARNING_RATE', 0.001)}\n")
        f.write(f"  Loss weights: alpha={config.get('ALPHA', 1.0)}, "
                f"beta={config.get('BETA', 0.5)}, gamma={config.get('GAMMA', 0.5)}\n\n")

        f.write("[Fold Results]\n")
        for r in fold_results:
            f.write(f"  Fold {r['fold']}:\n")
            f.write(f"    Gesture Acc:    {r['final_acc_gesture']:.4f}\n")
            f.write(f"    User Acc:       {r['final_acc_user']:.4f}\n")
            f.write(f"    Integrated Acc: {r['best_acc']:.4f}\n")
        f.write("\n")

        f.write("[Overall Performance]\n")
        accs_gesture = [r['final_acc_gesture'] for r in fold_results]
        accs_user = [r['final_acc_user'] for r in fold_results]
        accs_integrated = [r['best_acc'] for r in fold_results]

        f.write(f"  Mean Gesture Acc:    {np.mean(accs_gesture):.4f} +/- {np.std(accs_gesture):.4f}\n")
        f.write(f"  Mean User Acc:       {np.mean(accs_user):.4f} +/- {np.std(accs_user):.4f}\n")
        f.write(f"  Mean Integrated Acc: {np.mean(accs_integrated):.4f} +/- {np.std(accs_integrated):.4f}\n")
        f.write(f"  Overall Gesture Acc:    {overall_acc_gesture:.4f}\n")
        f.write(f"  Overall Integrated Acc: {overall_acc_integrated:.4f}\n\n")

        f.write("[Classification Report - Primary Model]\n")
        target_names = config.get('TARGET_NAMES', ['Left Hand', 'Right Hand', 'Foot', 'Tongue'])
        f.write(classification_report(all_labels, all_preds_gesture,
                                     target_names=target_names, digits=4))

        f.write("\n[Classification Report - Integrated Model]\n")
        f.write(classification_report(all_labels, all_preds_integrated,
                                     target_names=target_names, digits=4))

    print(f"Training summary saved: {summary_filename}")


# ==================== 主程序 ====================

def main():
    print("="*70)
    print("UserFi Model Training - Cross Validation")
    print("="*70)
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Subjects: {SUBJECTS}")
    print(f"Training config: {N_FOLDS}-Fold CV | Epochs: {N_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print(f"Loss weights: alpha={ALPHA}, beta={BETA}, gamma={GAMMA}")
    print("="*70)

    # Step 1: 加载训练数据集
    print("\n[Step 1] Loading training dataset...")
    print("-"*70)

    try:
        data, labels, subject_info = build_dataset_from_files(
            data_dir=DATA_DIR,
            label_dir=None,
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

    # 创建用户ID标签（基于受试者）
    print("\n[Step 1.5] Creating user ID labels...")
    subject_ids = np.zeros(len(labels), dtype=np.int64)
    idx = 0
    for subject_name, count in subject_info.items():
        # 提取受试者编号 (A01T -> 0, A02T -> 1, ...)
        subject_num = int(subject_name[1:3]) - 1
        subject_ids[idx:idx+count] = subject_num
        idx += count
    print(f"User IDs created: {np.unique(subject_ids)}")

    # Step 2: 训练模型
    print("\n[Step 2] Training UserFi model with cross-validation...")
    print("-"*70)

    try:
        fold_results, all_preds_gesture, all_preds_integrated, all_labels = train_model_cv(
            data=data,
            labels=labels,
            subject_ids=subject_ids,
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
    print("\n[Step 4] Generating confusion matrices...")
    print("-"*70)

    try:
        plot_confusion_matrices(all_labels, all_preds_gesture, all_preds_integrated,
                               class_names=TARGET_NAMES)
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
            'N_USERS': N_USERS,
            'TARGET_NAMES': TARGET_NAMES,
            'ALPHA': ALPHA,
            'BETA': BETA,
            'GAMMA': GAMMA
        }
        save_training_summary(
            fold_results=fold_results,
            all_labels=all_labels,
            all_preds_gesture=all_preds_gesture,
            all_preds_integrated=all_preds_integrated,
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
    print("Models saved to: EEG/Models/userfi/")
    print("Figures saved to: EEG/Figure/train/")
    print("Summary saved to: EEG/Outputs/train/")
    print("="*70)


if __name__ == "__main__":
    main()
