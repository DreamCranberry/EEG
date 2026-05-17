import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import os

from data_utils import EEGDataset
from model_utils import EEGNet
from datetime import datetime

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_preds), np.array(all_labels)


def train_model(data, labels, n_folds=5, n_epochs=150, batch_size=32, lr=0.001, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset = EEGDataset(data, labels)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_results = []
    all_fold_preds = []
    all_fold_labels = []

    print(f"\n{'='*60}")
    print(f"EEGNet Cross-Validation: {n_folds}-Fold | Epochs: {n_epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"Data shape: {data.shape} | Classes: {np.unique(labels)}")
    print(f"{'='*60}\n")

    for fold, (train_idx, val_idx) in enumerate(skf.split(data, labels)):
        print(f"--- Fold {fold + 1}/{n_folds} ---")
        print(f"  Train: {len(train_idx)} samples | Val: {len(val_idx)} samples")

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        model = EEGNet(
            n_channels=data.shape[1],
            n_samples=data.shape[2],
            n_classes=len(np.unique(labels))
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                          factor=0.5, patience=15)

        best_val_acc = 0.0
        best_model_state = None
        patience_counter = 0
        max_patience = 30 #early stopping patience
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

        for epoch in range(n_epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_loss)

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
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
                      f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.6f}")

        model.load_state_dict(best_model_state)
        
        # Create directory if not exists
        os.makedirs('EEG/Models', exist_ok=True)
        torch.save(best_model_state, f"EEG/Models/best_model_fold{fold+1}.pth")
        val_loss, val_acc, preds, label_arr = evaluate(model, val_loader, criterion, device)

        print(f"  >>> Fold {fold+1} Best Val Acc: {best_val_acc:.4f}\n")

        fold_results.append({
            'fold': fold + 1,
            'best_acc': best_val_acc,
            'final_acc': val_acc,
            'history': history
        })
        all_fold_preds.extend(preds.tolist())
        all_fold_labels.extend(label_arr.tolist())

        del model
        torch.cuda.empty_cache()

    return fold_results, np.array(all_fold_preds), np.array(all_fold_labels)


def plot_results(fold_results, save_dir=r'EEG\Figure\train'):
    
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for i, res in enumerate(fold_results):
        h = res['history']
        ax.plot(h['train_acc'], linestyle='-', alpha=0.4, color='tab:blue', linewidth=0.8)
        ax.plot(h['val_acc'], linestyle='-', alpha=0.7, color='tab:orange', linewidth=1.2)
    ax.set_title('Training & Validation Accuracy per Fold', fontsize=13)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(['Train Acc (each fold)', 'Val Acc (each fold)'], loc='lower right')
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    accs = [r['best_acc'] for r in fold_results]
    bars = ax.bar(range(1, len(accs)+1), accs, color='steelblue', edgecolor='navy', alpha=0.8)
    mean_acc = np.mean(accs)
    ax.axhline(y=mean_acc, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_acc:.4f}')
    ax.set_title(f'Best Validation Accuracy per Fold\nMean: {mean_acc:.4f} +/- {np.std(accs):.4f}', fontsize=13)
    ax.set_xlabel('Fold')
    ax.set_ylabel('Accuracy')
    ax.set_xticks(range(1, len(accs)+1))
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{acc:.3f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    
    # 生成带时间戳的文件名：年月日时分，如 202605021003_cnn_results.png
    timestamp = datetime.now().strftime('%Y%m%d%H%M')
    filename = f'{save_dir}\\{timestamp}_EGGNet_results.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {filename}")
    # plt.show()  # 注释掉，避免阻塞程序

    print(f"\n{'='*50}")
    print(f"Cross-Validation Results Summary:")
    print(f"{'='*50}")
    for r in fold_results:
        print(f"  Fold {r['fold']}: Best Acc = {r['best_acc']:.4f}")
    print(f"  {'-'*40}")
    print(f"  Mean Accuracy : {np.mean(accs):.4f}")
    print(f"  Std           : {np.std(accs):.4f}")
    print(f"  Min           : {np.min(accs):.4f}")
    print(f"  Max           : {np.max(accs):.4f}")


def plot_confusion_matrix(all_labels, all_preds, class_names=None, save_dir=r'EEG\Figure\train'):
    """
    绘制并保存混淆矩阵
    
    Args:
        all_labels: 真实标签数组
        all_preds: 预测标签数组
        class_names: 类别名称列表，默认为 ['Left Hand', 'Right Hand', 'Foot', 'Tongue']
        save_dir: 保存目录
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    from datetime import datetime
    
    if class_names is None:
        class_names = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']
    
    try:
        cm = confusion_matrix(all_labels, all_preds)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax)
        ax.set_title('Confusion Matrix (All Folds Combined)', fontsize=14)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        plt.tight_layout()
        
        # 保存混淆矩阵
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
        os.makedirs(save_dir, exist_ok=True)
        cm_filename = f'{save_dir}\\{timestamp}_confusion_matrix.png'
        plt.savefig(cm_filename, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved: {cm_filename}")
        # plt.show()  # 注释掉，避免阻塞程序
        return cm_filename
    except Exception as e:
        print(f"Confusion matrix generation failed: {e}")
        return None


def save_training_summary(fold_results, all_labels, all_preds, data, labels, 
                          subject_info, config, save_dir=r'EEG\Outputs\train'):
    """
    保存训练摘要到文本文件
    
    Args:
        fold_results: 各折训练结果列表
        all_labels: 真实标签数组
        all_preds: 预测标签数组
        data: 数据数组
        labels: 标签数组
        subject_info: 受试者信息字典
        config: 配置参数字典，包含 DATA_DIR, device, N_FOLDS, N_EPOCHS, BATCH_SIZE, LEARNING_RATE, N_CLASSES 等
        save_dir: 保存目录
    """
    from sklearn.metrics import accuracy_score, classification_report
    from datetime import datetime
    
    try:
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
        summary_filename = f'{save_dir}\\{timestamp}_training_summary.txt'
        
        # 计算总体准确率
        overall_acc = accuracy_score(all_labels, all_preds)
        
        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("EEGNet Training Summary\n")
            f.write("="*70 + "\n\n")
            f.write(f"Training time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Data directory: {config.get('DATA_DIR', 'N/A')}\n")
            f.write(f"Using device: {config.get('device', 'N/A')}\n\n")
            
            f.write("[Data Information]\n")
            f.write(f"  Data shape: {data.shape}\n")
            f.write(f"  Total samples: {len(labels)}\n")
            f.write(f"  Number of classes: {config.get('N_CLASSES', 4)}\n")
            f.write(f"  Subjects: {list(subject_info.keys())}\n\n")
            
            f.write("[Training Parameters]\n")
            f.write(f"  Cross-validation folds: {config.get('N_FOLDS', 5)}\n")
            f.write(f"  Training epochs: {config.get('N_EPOCHS', 150)}\n")
            f.write(f"  Batch size: {config.get('BATCH_SIZE', 32)}\n")
            f.write(f"  Learning rate: {config.get('LEARNING_RATE', 0.001)}\n\n")
            
            f.write("[Fold Results]\n")
            for r in fold_results:
                f.write(f"  Fold {r['fold']}: Best Accuracy = {r['best_acc']:.4f}\n")
            f.write("\n")
            
            f.write("[Overall Performance]\n")
            accs = [r['best_acc'] for r in fold_results]
            f.write(f"  Mean Accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}\n")
            f.write(f"  Max Accuracy: {np.max(accs):.4f}\n")
            f.write(f"  Min Accuracy: {np.min(accs):.4f}\n")
            f.write(f"  Overall Accuracy: {overall_acc:.4f}\n\n")
            
            f.write("[Classification Report]\n")
            target_names = config.get('TARGET_NAMES', ['Left Hand', 'Right Hand', 'Foot', 'Tongue'])
            f.write(classification_report(
                all_labels, all_preds,
                target_names=target_names,
                digits=4
            ))
        
        print(f"Training summary saved: {summary_filename}")
        return summary_filename
    except Exception as e:
        print(f"Saving summary failed: {e}")
        return None


if __name__ == "__main__":
    """
    Test function for train_utils module
    """
    print("="*60)
    print("Testing train_utils module")
    print("="*60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Create test data
    n_samples = 50
    n_channels = 22
    n_timepoints = 1001
    n_classes = 4
    
    test_data = np.random.randn(n_samples, n_channels, n_timepoints).astype(np.float32)
    test_labels = np.random.randint(1, n_classes + 1, n_samples)
    
    device = torch.device('cpu')
    
    # Test 1: train_one_epoch
    print("\n[TEST 1] train_one_epoch function")
    dataset = EEGDataset(test_data, test_labels)
    loader = DataLoader(dataset, batch_size=10, shuffle=True)
    
    model = EEGNet(n_channels=n_channels, n_samples=n_timepoints, n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    loss, acc = train_one_epoch(model, loader, criterion, optimizer, device)
    print(f"  Epoch loss: {loss:.4f}")
    print(f"  Epoch accuracy: {acc:.4f}")
    
    # Test 2: evaluate
    print("\n[TEST 2] evaluate function")
    eval_loss, eval_acc, preds, labels = evaluate(model, loader, criterion, device)
    print(f"  Evaluation loss: {eval_loss:.4f}")
    print(f"  Evaluation accuracy: {eval_acc:.4f}")
    print(f"  Predictions shape: {preds.shape}")
    print(f"  Labels shape: {labels.shape}")
    
    # Test 3: Quick training test (2 folds, 2 epochs)
    print("\n[TEST 3] train_model function (quick test)")
    print("  Running 2-fold cross-validation with 2 epochs...")
    fold_results, all_preds, all_labels = train_model(
        test_data, test_labels,
        n_folds=2,
        n_epochs=2,
        batch_size=16,
        lr=0.001,
        device=device
    )
    
    print(f"  Fold results: {len(fold_results)} fold(s)")
    print(f"  Predictions shape: {all_preds.shape}")
    print(f"  Labels shape: {all_labels.shape}")
    
    # Test 4: plot_results (with mock data)
    print("\n[TEST 4] plot_results function")
    mock_fold_results = [
        {
            'fold': 1,
            'best_acc': 0.75,
            'final_acc': 0.73,
            'history': {
                'train_loss': [1.0, 0.8, 0.6],
                'train_acc': [0.4, 0.6, 0.75],
                'val_loss': [1.1, 0.9, 0.7],
                'val_acc': [0.35, 0.55, 0.70]
            }
        }
    ]
    
    # Save plot without displaying (for testing)
    import matplotlib
    matplotlib.use('Agg')
    plot_results(mock_fold_results)
    print("  Plot saved successfully")
    
    print("\n" + "="*60)
    print("train_utils module test completed successfully!")
    print("="*60)
