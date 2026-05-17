import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os

from data_utils import EEGDataset
from model_utils import EEGNet
import matplotlib.pyplot as plt

def test_model(data, labels, model_dir='EEG/Models', batch_size=32, device=None, model_selection=None):
    """
    使用保存的模型在测试集上进行评估

    Args:
        data: numpy array, shape (n_samples, n_channels, n_timepoints)
        labels: numpy array, shape (n_samples,)
        model_dir: 模型保存目录
        batch_size: 批次大小
        device: 计算设备
        model_selection: 模型选择方式
            - None: 测试所有模型（默认）
            - str: 指定单个模型文件名（如 'my_model.pth'）
            - list: 指定多个模型文件名（如 ['model1.pth', 'model2.pth']）
            - 'interactive': 交互式选择模型

    Returns:
        fold_results: 各模型评估结果列表
        all_preds: 所有预测结果
        all_labels: 所有真实标签
        test_summary: 测试结果摘要字典
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建测试数据集和DataLoader
    dataset = EEGDataset(data, labels)
    test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 查找所有保存的模型文件
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    all_model_files = sorted([f for f in os.listdir(model_dir) if f.endswith('.pth')])

    if not all_model_files:
        raise ValueError(f"No model files found in {model_dir}")

    # 根据 model_selection 筛选模型
    selected_model_files = []
    if model_selection is None:
        # 测试所有模型
        selected_model_files = all_model_files
    elif model_selection == 'interactive':
        # 交互式选择
        print(f"\n{'='*60}")
        print(f"Available Models in {model_dir}:")
        print(f"{'='*60}")
        for i, f in enumerate(all_model_files, 1):
            print(f"  [{i}] {f}")
        print(f"  [0] Test all models")
        print(f"{'='*60}")

        while True:
            try:
                user_input = input("\nSelect model(s) to test:\n  - Enter single number (e.g., 1)\n  - Enter multiple numbers separated by comma (e.g., 1,3,5)\n  - Enter 0 to test all\nYour choice: ").strip()

                if user_input == '0':
                    selected_model_files = all_model_files
                    break
                elif ',' in user_input:
                    indices = [int(x.strip()) for x in user_input.split(',')]
                    selected_model_files = [all_model_files[i-1] for i in indices if 1 <= i <= len(all_model_files)]
                    if selected_model_files:
                        break
                    else:
                        print("Invalid selection. Please try again.")
                else:
                    idx = int(user_input)
                    if 1 <= idx <= len(all_model_files):
                        selected_model_files = [all_model_files[idx-1]]
                        break
                    else:
                        print(f"Invalid selection. Please enter a number between 1 and {len(all_model_files)}")
            except (ValueError, IndexError) as e:
                print(f"Invalid input: {e}. Please try again.")
    elif isinstance(model_selection, str):
        # 单个模型文件名
        if model_selection in all_model_files:
            selected_model_files = [model_selection]
        elif os.path.exists(os.path.join(model_dir, model_selection)):
            selected_model_files = [model_selection]
        else:
            raise ValueError(f"Model file not found: {model_selection}")
    elif isinstance(model_selection, (list, tuple)):
        # 多个模型文件名
        selected_model_files = []
        for model_file in model_selection:
            if isinstance(model_file, str):
                if model_file in all_model_files:
                    selected_model_files.append(model_file)
                elif os.path.exists(os.path.join(model_dir, model_file)):
                    selected_model_files.append(model_file)
                else:
                    print(f"Warning: Model file not found: {model_file}, skipping...")
            else:
                print(f"Warning: Invalid model file type: {type(model_file)}, skipping...")
        if not selected_model_files:
            raise ValueError("No valid model files found for the specified selection")
    else:
        raise ValueError(f"Invalid model_selection type: {type(model_selection)}")

    print(f"\n{'='*70}")
    print(f"EEGNet Model Testing")
    print(f"{'='*70}")
    print(f"Selected Models: {len(selected_model_files)}/{len(all_model_files)}")
    print(f"Test Samples: {len(labels)}")
    print(f"Data shape: {data.shape}")
    print(f"Classes: {np.unique(labels)}")
    print(f"Device: {device}")
    print(f"{'='*70}\n")

    fold_results = []
    all_fold_preds = []
    all_fold_labels = []
    model_details = []

    criterion = nn.CrossEntropyLoss()

    for i, model_file in enumerate(selected_model_files):
        fold_num = int(model_file.replace('best_model_fold', '').replace('.pth', ''))
        model_path = os.path.join(model_dir, model_file)

        print(f"[{i+1}/{len(selected_model_files)}] Testing Model: {model_file}")
        print("-" * 50)

        # 初始化模型
        model = EEGNet(
            n_channels=data.shape[1],
            n_samples=data.shape[2],
            n_classes=len(np.unique(labels))
        ).to(device)

        # 加载模型权重（带错误处理）
        load_status = {"success": False, "error": None}
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint)
            load_status["success"] = True
            print(f"  Status: Loaded successfully")
            print(f"  Path: {model_path}")
        except FileNotFoundError as e:
            load_status["error"] = f"File not found: {e}"
            print(f"  Status: FAILED - {load_status['error']}")
            continue
        except RuntimeError as e:
            load_status["error"] = f"Model architecture mismatch: {e}"
            print(f"  Status: FAILED - {load_status['error']}")
            continue
        except Exception as e:
            load_status["error"] = f"Unexpected error: {e}"
            print(f"  Status: FAILED - {load_status['error']}")
            continue

        # 评估模型
        try:
            test_loss, test_acc, preds, true_labels = evaluate(model, test_loader, criterion, device)

            # 计算每个类别的准确率
            unique_labels = np.unique(labels)
            class_accuracies = {}
            for cls in unique_labels:
                cls_mask = true_labels == cls
                if cls_mask.sum() > 0:
                    cls_acc = (preds[cls_mask] == true_labels[cls_mask]).mean()
                    class_accuracies[int(cls)] = float(cls_acc)

            print(f"  Test Loss:     {test_loss:.4f}")
            print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
            print(f"  Per-class Accuracy: {class_accuracies}")
            print(f"  >>> Result: SUCCESS\n")

            fold_results.append({
                'fold': fold_num,
                'best_acc': test_acc,
                'final_acc': test_acc,
                'test_loss': test_loss,
                'history': {'test_loss': [test_loss], 'test_acc': [test_acc]}
            })
            all_fold_preds.extend(preds.tolist())
            all_fold_labels.extend(true_labels.tolist())

            model_details.append({
                'model_file': model_file,
                'fold_num': fold_num,
                'test_loss': test_loss,
                'test_accuracy': test_acc,
                'class_accuracies': class_accuracies,
                'n_samples': len(preds),
                'status': 'success'
            })

        except Exception as e:
            print(f"  Evaluation FAILED: {e}\n")
            model_details.append({
                'model_file': model_file,
                'fold_num': fold_num,
                'status': 'failed',
                'error': str(e)
            })

        del model
        torch.cuda.empty_cache()

    # 生成测试摘要
    test_summary = generate_test_summary(fold_results, all_fold_preds, all_fold_labels,
                                         model_details, data, labels)

    # 打印最终摘要
    print_test_summary(test_summary)

    return fold_results, np.array(all_fold_preds), np.array(all_fold_labels), test_summary


def evaluate(model, loader, criterion, device):
    """
    评估模型性能

    Args:
        model: 神经网络模型
        loader: 数据加载器
        criterion: 损失函数
        device: 计算设备

    Returns:
        avg_loss: 平均损失
        accuracy: 准确率
        all_preds: 所有预测结果
        all_labels: 所有真实标签
    """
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
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def generate_test_summary(fold_results, all_preds, all_labels, model_details, data, labels):
    """
    生成标准化的测试结果摘要

    Args:
        fold_results: 各模型评估结果列表
        all_preds: 所有预测结果
        all_labels: 所有真实标签
        model_details: 模型详细信息列表
        data: 测试数据
        labels: 真实标签

    Returns:
        summary: 测试结果摘要字典
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from datetime import datetime

    # 计算总体指标
    if len(all_preds) > 0:
        overall_acc = accuracy_score(all_labels, all_preds)
        overall_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        overall_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        overall_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    else:
        overall_acc = overall_precision = overall_recall = overall_f1 = 0.0

    # 计算每个模型的统计信息
    accuracies = [r['test_accuracy'] for r in model_details if r.get('status') == 'success']

    summary = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_info': {
            'n_samples': len(labels),
            'n_features': data.shape[1:],
            'n_classes': len(np.unique(labels)),
            'class_distribution': {int(cls): int((labels == cls).sum()) for cls in np.unique(labels)}
        },
        'model_summary': {
            'total_models': len(model_details),
            'successful_models': len([m for m in model_details if m.get('status') == 'success']),
            'failed_models': len([m for m in model_details if m.get('status') == 'failed'])
        },
        'overall_metrics': {
            'accuracy': float(overall_acc),
            'precision': float(overall_precision),
            'recall': float(overall_recall),
            'f1_score': float(overall_f1)
        },
        'model_statistics': {
            'mean_accuracy': float(np.mean(accuracies)) if accuracies else 0.0,
            'std_accuracy': float(np.std(accuracies)) if accuracies else 0.0,
            'min_accuracy': float(np.min(accuracies)) if accuracies else 0.0,
            'max_accuracy': float(np.max(accuracies)) if accuracies else 0.0
        },
        'model_details': model_details
    }

    return summary


def print_test_summary(summary):
    """
    打印格式化的测试结果摘要

    Args:
        summary: 测试结果摘要字典
    """
    print(f"\n{'='*70}")
    print(f"TEST RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"Timestamp: {summary['timestamp']}")
    print(f"\nTest Dataset:")
    print(f"  Total Samples: {summary['test_info']['n_samples']}")
    print(f"  Features Shape: {summary['test_info']['n_features']}")
    print(f"  Number of Classes: {summary['test_info']['n_classes']}")
    print(f"  Class Distribution: {summary['test_info']['class_distribution']}")

    print(f"\nModel Summary:")
    print(f"  Total Models Tested: {summary['model_summary']['total_models']}")
    print(f"  Successful: {summary['model_summary']['successful_models']}")
    print(f"  Failed: {summary['model_summary']['failed_models']}")

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {summary['overall_metrics']['accuracy']:.4f} ({summary['overall_metrics']['accuracy']*100:.2f}%)")
    print(f"  Precision: {summary['overall_metrics']['precision']:.4f}")
    print(f"  Recall:    {summary['overall_metrics']['recall']:.4f}")
    print(f"  F1-Score:  {summary['overall_metrics']['f1_score']:.4f}")

    if summary['model_summary']['successful_models'] > 1:
        print(f"\nModel Performance Statistics:")
        print(f"  Mean Accuracy: {summary['model_statistics']['mean_accuracy']:.4f}")
        print(f"  Std Deviation: {summary['model_statistics']['std_accuracy']:.4f}")
        print(f"  Min Accuracy:  {summary['model_statistics']['min_accuracy']:.4f}")
        print(f"  Max Accuracy:  {summary['model_statistics']['max_accuracy']:.4f}")

    print(f"\nDetailed Results:")
    for detail in summary['model_details']:
        if detail['status'] == 'success':
            print(f"  [{detail['model_file']}] Acc: {detail['test_accuracy']:.4f} | Loss: {detail['test_loss']:.4f}")
        else:
            print(f"  [{detail['model_file']}] FAILED: {detail.get('error', 'Unknown error')}")

    print(f"{'='*70}\n")


def save_test_summary(summary, save_dir=r'EEG\Outputs\test'):
    """
    保存测试结果摘要到文本文件

    会自动创建以时间戳命名的文件夹，所有相关文件都应保存到该文件夹中

    Args:
        summary: 测试结果摘要字典，包含测试信息、模型摘要、总体指标、模型统计和模型详情
        save_dir: 保存目录

    Returns:
        summary_filename: 保存的摘要文件路径
        folder_path: 创建的时间戳文件夹路径
    """
    from datetime import datetime
    from pathlib import Path

    try:
        # 生成时间戳
        timestamp = datetime.now().strftime('%Y%m%d%H%M')

        # 创建时间戳命名的文件夹
        folder_path = Path(save_dir) / timestamp
        folder_path.mkdir(parents=True, exist_ok=True)

        summary_filename = folder_path / 'test_summary.txt'

        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("EEGNet Test Summary\n")
            f.write("="*70 + "\n\n")
            f.write(f"Test time: {summary.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}\n\n")

            # 测试数据信息
            test_info = summary.get('test_info', {})
            f.write("[Test Data Information]\n")
            f.write(f"  Total samples: {test_info.get('n_samples', 'N/A')}\n")
            f.write(f"  Features shape: {test_info.get('n_features', 'N/A')}\n")
            f.write(f"  Number of classes: {test_info.get('n_classes', 'N/A')}\n")
            f.write(f"  Class distribution: {test_info.get('class_distribution', {})}\n\n")

            # 模型摘要
            model_summary = summary.get('model_summary', {})
            f.write("[Model Summary]\n")
            f.write(f"  Total models tested: {model_summary.get('total_models', 0)}\n")
            f.write(f"  Successful: {model_summary.get('successful_models', 0)}\n")
            f.write(f"  Failed: {model_summary.get('failed_models', 0)}\n\n")

            # 总体指标
            overall_metrics = summary.get('overall_metrics', {})
            f.write("[Overall Metrics]\n")
            f.write(f"  Accuracy:  {overall_metrics.get('accuracy', 0):.4f} ({overall_metrics.get('accuracy', 0)*100:.2f}%)\n")
            f.write(f"  Precision: {overall_metrics.get('precision', 0):.4f}\n")
            f.write(f"  Recall:    {overall_metrics.get('recall', 0):.4f}\n")
            f.write(f"  F1-Score:  {overall_metrics.get('f1_score', 0):.4f}\n\n")

            # 模型统计（多个模型时显示）
            if model_summary.get('successful_models', 0) > 1:
                model_statistics = summary.get('model_statistics', {})
                f.write("[Model Performance Statistics]\n")
                f.write(f"  Mean Accuracy: {model_statistics.get('mean_accuracy', 0):.4f}\n")
                f.write(f"  Std Deviation: {model_statistics.get('std_accuracy', 0):.4f}\n")
                f.write(f"  Min Accuracy:  {model_statistics.get('min_accuracy', 0):.4f}\n")
                f.write(f"  Max Accuracy:  {model_statistics.get('max_accuracy', 0):.4f}\n\n")

            # 各模型详细结果
            f.write("[Detailed Model Results]\n")
            for detail in summary.get('model_details', []):
                if detail.get('status') == 'success':
                    f.write(f"\n  Model: {detail.get('model_file', 'Unknown')}\n")
                    f.write(f"    Test Loss:     {detail.get('test_loss', 0):.4f}\n")
                    f.write(f"    Test Accuracy: {detail.get('test_accuracy', 0):.4f} ({detail.get('test_accuracy', 0)*100:.2f}%)\n")
                    f.write(f"    Per-class Accuracy: {detail.get('class_accuracies', {})}\n")
                    f.write(f"    Samples tested: {detail.get('n_samples', 0)}\n")
                else:
                    f.write(f"\n  Model: {detail.get('model_file', 'Unknown')} - FAILED\n")
                    f.write(f"    Error: {detail.get('error', 'Unknown error')}\n")

        print(f"Test summary saved: {summary_filename}")
        return str(summary_filename), str(folder_path)
    except Exception as e:
        print(f"Failed to save test summary: {e}")
        return None, None


def plot_test_results(fold_results, subjects=None, save_dir=r'EEG\Figure\test'):
    """
    绘制测试结果图表

    Args:
        fold_results: 各模型测试结果列表
        subjects: 受试者列表，如 ['A01E', 'A02E']
        save_dir: 保存目录
    """
    import matplotlib.pyplot as plt
    from datetime import datetime
    import os

    try:
        # 构建受试者信息字符串
        if subjects is None:
            subjects_str = "ALL"
        elif isinstance(subjects, (list, tuple)):
            subjects_str = "_".join(subjects)
        else:
            subjects_str = str(subjects)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 在图上方添加总标题，显示受试者信息
        fig.suptitle(f'Test Results - Subjects: {subjects_str}', fontsize=16, fontweight='bold')

        # 左图：测试准确率对比
        ax = axes[0]
        accs = [r['best_acc'] for r in fold_results]
        model_names = [f"Model {r['fold']}" for r in fold_results]
        bars = ax.bar(range(1, len(accs)+1), accs, color='steelblue', edgecolor='navy', alpha=0.8)
        mean_acc = np.mean(accs)
        ax.axhline(y=mean_acc, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_acc:.4f}')
        ax.set_title(f'Test Accuracy per Model\nMean: {mean_acc:.4f} +/- {np.std(accs):.4f}', fontsize=13)
        ax.set_xlabel('Model')
        ax.set_ylabel('Test Accuracy')
        ax.set_xticks(range(1, len(accs)+1))
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{acc:.3f}',
                    ha='center', va='bottom', fontsize=9)

        # 右图：测试损失对比
        ax = axes[1]
        losses = [r.get('test_loss', 0) for r in fold_results]
        bars = ax.bar(range(1, len(losses)+1), losses, color='coral', edgecolor='darkred', alpha=0.8)
        mean_loss = np.mean(losses)
        ax.axhline(y=mean_loss, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_loss:.4f}')
        ax.set_title(f'Test Loss per Model\nMean: {mean_loss:.4f} +/- {np.std(losses):.4f}', fontsize=13)
        ax.set_xlabel('Model')
        ax.set_ylabel('Test Loss')
        ax.set_xticks(range(1, len(losses)+1))
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, axis='y', alpha=0.3)
        for bar, loss in zip(bars, losses):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{loss:.3f}',
                    ha='center', va='bottom', fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.95])  # 为总标题留出空间

        # 创建保存目录（如果不存在）
        os.makedirs(save_dir, exist_ok=True)

        # 生成带时间戳和受试者信息的文件名
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
        # 清理受试者字符串，移除非法字符
        subjects_clean = subjects_str.replace('/', '_').replace('\\', '_')
        filename = f'{save_dir}\\{timestamp}_{subjects_clean}_test_results.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Test results figure saved to: {filename}")

        # 打印摘要
        print(f"\n{'='*50}")
        print(f"Test Results Summary:")
        print(f"Subjects: {subjects_str}")
        print(f"{'='*50}")
        for r in fold_results:
            print(f"  Model {r['fold']}: Test Acc = {r['best_acc']:.4f}, Test Loss = {r.get('test_loss', 0):.4f}")
        print(f"  {'-'*40}")
        print(f"  Mean Accuracy : {np.mean(accs):.4f}")
        print(f"  Std           : {np.std(accs):.4f}")
        print(f"  Min           : {np.min(accs):.4f}")
        print(f"  Max           : {np.max(accs):.4f}")

        return filename
    except Exception as e:
        print(f"Plotting test results failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    
    
def plot_confusion_matrix(all_labels, all_preds, class_names=None, save_dir=r'EEG\Figure\test'):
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


def calculate_detailed_metrics(all_labels, all_preds, target_names=None):
    """
    计算详细的评估指标
    
    Args:
        all_labels: 真实标签数组
        all_preds: 预测标签数组
        target_names: 类别名称列表
    
    Returns:
        metrics_dict: 包含各项指标的字典
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    if target_names is None:
        target_names = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']
    
    # 计算各项指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # 每个类别的指标
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
    
    metrics_dict = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'precision_per_class': {name: float(val) for name, val in zip(target_names, precision_per_class)},
        'recall_per_class': {name: float(val) for name, val in zip(target_names, recall_per_class)},
        'f1_per_class': {name: float(val) for name, val in zip(target_names, f1_per_class)}
    }
    
    return metrics_dict


def save_results_for_comparison(fold_results, all_labels, all_preds, subject_info,
                                 test_summary, experiment_name=None, folder_path=None,
                                 config=None):
    """
    保存测试结果供后续实验对比使用（保存到指定文件夹）

    应该与 save_test_summary 配合使用

    Args:
        fold_results: 各模型评估结果
        all_labels: 真实标签
        all_preds: 预测结果
        subject_info: 受试者信息
        test_summary: 测试摘要
        experiment_name: 实验名称（用于区分不同实验）
        folder_path: 文件夹路径（由 save_test_summary 返回）
        config: 配置参数字典

    Returns:
        str: 保存的 CSV 文件路径
    """
    from pathlib import Path
    from datetime import datetime

    if experiment_name is None:
        experiment_name = "experiment"

    # 确定保存路径
    if folder_path is not None:
        save_path = Path(folder_path)
    else:
        save_path = Path(r'EEG\Outputs\test')
        save_path.mkdir(parents=True, exist_ok=True)

    # 从 config 获取配置信息
    if config is None:
        config = {}

    # 计算指标
    metrics = calculate_detailed_metrics(all_labels, all_preds, config.get('TARGET_NAMES'))

    # 保存为 CSV
    csv_filename = save_path / f'{experiment_name}_results.csv'
    try:
        import csv
        with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # 写入实验信息
            writer.writerow(['Experiment', experiment_name])
            writer.writerow([])
            # 写入总体指标
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Accuracy', f"{metrics['accuracy']:.4f}"])
            writer.writerow(['Precision', f"{metrics['precision']:.4f}"])
            writer.writerow(['Recall', f"{metrics['recall']:.4f}"])
            writer.writerow(['F1-Score', f"{metrics['f1_score']:.4f}"])
            writer.writerow([])
            # 写入每个类别的指标
            writer.writerow(['Class', 'Precision', 'Recall', 'F1-Score'])
            for class_name in config.get('TARGET_NAMES', ['Left Hand', 'Right Hand', 'Foot', 'Tongue']):
                writer.writerow([
                    class_name,
                    f"{metrics['precision_per_class'].get(class_name, 0):.4f}",
                    f"{metrics['recall_per_class'].get(class_name, 0):.4f}",
                    f"{metrics['f1_per_class'].get(class_name, 0):.4f}"
                ])
            writer.writerow([])
            # 写入每个模型的结果
            writer.writerow(['Fold', 'Test Accuracy', 'Test Loss'])
            for r in fold_results:
                writer.writerow([
                    r['fold'],
                    f"{r['best_acc']:.4f}",
                    f"{r.get('test_loss', 0):.4f}"
                ])
            writer.writerow([])
            # 写入统计信息
            writer.writerow(['Statistics', ''])
            accs = [r['best_acc'] for r in fold_results]
            writer.writerow(['Mean Accuracy', f"{np.mean(accs):.4f}"])
            writer.writerow(['Std Accuracy', f"{np.std(accs):.4f}"])
            writer.writerow(['Min Accuracy', f"{np.min(accs):.4f}"])
            writer.writerow(['Max Accuracy', f"{np.max(accs):.4f}"])
        print(f"Results saved to CSV: {csv_filename}")
        return str(csv_filename)
    except Exception as e:
        print(f"Failed to save CSV: {e}")
        return None


def print_evaluation_report(fold_results, all_labels, all_preds, subject_info, target_names=None):
    """
    打印详细的评估报告
    
    Args:
        fold_results: 各模型评估结果
        all_labels: 真实标签
        all_preds: 预测标签
        subject_info: 受试者信息
        target_names: 类别名称列表
    """
    from sklearn.metrics import classification_report
    
    if target_names is None:
        target_names = ['Left Hand', 'Right Hand', 'Foot', 'Tongue']
    
    print("\n" + "="*70)
    print("DETAILED EVALUATION REPORT")
    print("="*70)
    
    # 1. 模型性能汇总
    print("\n[1] Model Performance Summary")
    print("-"*70)
    accs = [r['best_acc'] for r in fold_results]
    print(f"  Number of models tested: {len(fold_results)}")
    print(f"  Mean Accuracy: {np.mean(accs):.4f} (+/- {np.std(accs):.4f})")
    print(f"  Max Accuracy: {np.max(accs):.4f}")
    print(f"  Min Accuracy: {np.min(accs):.4f}")
    
    for r in fold_results:
        print(f"  Model Fold {r['fold']}: Accuracy = {r['best_acc']:.4f}")
    
    # 2. 总体性能指标
    print("\n[2] Overall Performance Metrics")
    print("-"*70)
    metrics = calculate_detailed_metrics(all_labels, all_preds, target_names)
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    # 3. 每个类别的性能
    print("\n[3] Per-Class Performance")
    print("-"*70)
    for class_name in target_names:
        print(f"  {class_name:12s}: Precision={metrics['precision_per_class'][class_name]:.4f}, "
              f"Recall={metrics['recall_per_class'][class_name]:.4f}, "
              f"F1={metrics['f1_per_class'][class_name]:.4f}")
    
    # 4. 分类报告
    print("\n[4] Classification Report")
    print("-"*70)
    print(classification_report(
        all_labels, all_preds,
        target_names=target_names,
        digits=4
    ))
    
    # 5. 数据集信息
    print("\n[5] Dataset Information")
    print("-"*70)
    print(f"  Total test samples: {len(all_labels)}")
    print(f"  Number of subjects: {len(subject_info)}")
    print(f"  Subject distribution: {subject_info}")
    print(f"  Label distribution: {dict(zip(*np.unique(all_labels, return_counts=True)))}")

    print("\n" + "="*70)