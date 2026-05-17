import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import mne
import scipy.io as sio
from pathlib import Path
import glob
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)


class EEGDataset(Dataset):
    """EEG数据集类，用于PyTorch数据加载"""
    def __init__(self, data, labels):
        """
        Args:
            data: numpy array, shape (n_samples, n_channels, n_timepoints)
            labels: numpy array, shape (n_samples,)
        """
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels - 1)  # 转换为0-based索引

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def normalize_data(data):
    """
    对EEG数据进行标准化处理
    对每个通道进行z-score标准化，使数据均值为0，标准差为1
    
    Args:
        data: numpy array, shape (n_samples, n_channels, n_timepoints)
    
    Returns:
        data_normalized: 标准化后的数据
    """
    n_samples, n_channels, n_timepoints = data.shape
    data_normalized = np.zeros_like(data)
    
    # 对每个样本和每个通道进行标准化
    for i in range(n_samples):
        for ch in range(n_channels):
            channel_data = data[i, ch, :]
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            if std > 0:
                data_normalized[i, ch, :] = (channel_data - mean) / std
            else:
                data_normalized[i, ch, :] = channel_data - mean
    
    return data_normalized


def preprocess_data(filename, tmin=2., tmax=6., filter_low=7., filter_high=47., 
                   is_evaluation=False, normalize=True):
    """
    预处理单个GDF文件
    
    Args:
        filename: GDF文件路径
        tmin, tmax: 事件时间窗口（秒）
        filter_low, filter_high: 滤波器频段
        is_evaluation: 是否为评估集（E文件），评估集使用不同的事件标记
        normalize: 是否进行数据标准化（z-score），默认为True
    
    Returns:
        data: numpy array, shape (n_epochs, n_channels, n_timepoints)
        labels: numpy array, shape (n_epochs,) 或 None（评估集无标签时）
    """
    raw = mne.io.read_raw_gdf(filename, preload=True, verbose=False)
    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    
    # 滤波
    raw.filter(filter_low, filter_high, fir_design='firwin', verbose=False)
    
    # 标记坏通道（EOG通道）
    raw.info['bads'] += ['EOG-left', 'EOG-central', 'EOG-right']
    
    # 选择EEG通道
    picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False, 
                          stim=False, exclude='bads')
    
    # 设置参考
    raw.set_eeg_reference('average', projection=True, verbose=False)
    
    # 事件ID映射（BCICIV 2a数据集）
    if is_evaluation:
        # 评估集：783是未知类别标记
        event_id = {'783': 7}  # 使用临时ID
    else:
        # 训练集：769=左手, 770=右手, 771=脚, 772=舌头
        event_id = {'769': 7, '770': 8, '771': 9, '772': 10}
    
    # 创建epochs
    epochs = mne.Epochs(raw, events, event_id, tmin, tmax, proj=True, 
                       picks=picks, baseline=None, preload=True, verbose=False)
    
    # 提取数据
    data = epochs.get_data()
    
    # 数据标准化（z-score）
    if normalize:
        data = normalize_data(data)
        print(f"  Data normalized: mean={np.mean(data):.4f}, std={np.std(data):.4f}")
    
    if is_evaluation:
        # 评估集返回None作为标签，需要从MAT文件加载
        labels = None
    else:
        # 训练集：从事件ID转换为1-4
        labels = epochs.events[:, -1] - 7 + 1
    
    return data, labels


def load_labels_from_mat(mat_file):
    """
    从MAT文件加载真实标签（用于评估集）
    
    Args:
        mat_file: MAT文件路径
    
    Returns:
        labels: numpy array, shape (n_samples,)
    """
    mat_data = sio.loadmat(mat_file)
    # BCICIV 2a数据集的标签存储在'classlabel'变量中
    if 'classlabel' in mat_data:
        labels = mat_data['classlabel'].flatten()
    else:
        # 尝试查找其他可能的标签变量名
        for key in mat_data.keys():
            if not key.startswith('__') and 'label' in key.lower():
                labels = mat_data[key].flatten()
                break
        else:
            raise ValueError(f"Cannot find labels in {mat_file}")
    
    return labels


def build_dataset_from_files(data_dir, label_dir=None, subjects=None, 
                             file_pattern='*.gdf', use_true_labels=False):
    """
    从文件构建完整数据集
    
    Args:
        data_dir: GDF数据文件目录
        label_dir: 标签文件目录（可选，用于评估集）
        subjects: 指定受试者列表（如['A01', 'A02']），None表示所有
        file_pattern: 文件匹配模式
        use_true_labels: 是否使用MAT文件中的真实标签
    
    Returns:
        all_data: numpy array, shape (total_samples, n_channels, n_timepoints)
        all_labels: numpy array, shape (total_samples,)
        subject_info: dict，记录每个受试者的样本数
    """
    data_dir = Path(data_dir)
    if label_dir:
        label_dir = Path(label_dir)
    
    # 获取所有GDF文件
    gdf_files = sorted(glob.glob(str(data_dir / file_pattern)))
    
    if subjects:
        # 过滤指定受试者
        gdf_files = [f for f in gdf_files if any(s in Path(f).name for s in subjects)]
    
    if not gdf_files:
        raise ValueError(f"No GDF files found in {data_dir}")
    
    print(f"Found {len(gdf_files)} GDF files")
    
    all_data = []
    all_labels = []
    subject_info = {}
    
    for gdf_file in gdf_files:
        subject_name = Path(gdf_file).stem  # 如 'A01T' 或 'A01E'
        is_eval = subject_name.endswith('E')  # 评估集以'E'结尾
        print(f"\nProcessing {subject_name}...")
        
        try:
            # 加载并预处理数据
            data, labels = preprocess_data(gdf_file, is_evaluation=is_eval)
            
            # 评估集必须从MAT文件加载标签
            if is_eval and label_dir:
                mat_file = label_dir / f"{subject_name}.mat"
                if mat_file.exists():
                    labels = load_labels_from_mat(str(mat_file))
                    print(f"  Loaded true labels from {mat_file.name}")
                    
                    # 同步标签数量与数据（有些epoch可能因数据边界被MNE丢弃）
                    if len(labels) != len(data):
                        print(f"  Warning: Label count ({len(labels)}) != Data count ({len(data)})")
                        if len(labels) > len(data):
                            # 丢弃多余的标签（通常是最后一个，因数据边界不足）
                            labels = labels[:len(data)]
                            print(f"  Adjusted labels to match data: {len(labels)}")
                        else:
                            print(f"  Error: More data than labels, skipping...")
                            continue
                else:
                    print(f"  Warning: MAT file not found for evaluation set, skipping...")
                    continue
            # 训练集可选使用真实标签（通常不需要）
            elif use_true_labels and label_dir:
                mat_file = label_dir / f"{subject_name}.mat"
                if mat_file.exists():
                    true_labels = load_labels_from_mat(str(mat_file))
                    if len(true_labels) == len(labels):
                        labels = true_labels
                        print(f"  Using true labels from {mat_file.name}")
                    else:
                        print(f"  Warning: Label count mismatch, using GDF labels")
                else:
                    print(f"  Warning: MAT file not found, using GDF labels")
            
            print(f"  Data shape: {data.shape}, Labels shape: {labels.shape}")
            print(f"  Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
            
            all_data.append(data)
            all_labels.append(labels)
            subject_info[subject_name] = len(labels)
            
        except Exception as e:
            print(f"  Error processing {subject_name}: {str(e)}")
            continue
    
    if not all_data:
        raise RuntimeError("No data was successfully loaded")
    
    # 合并所有数据
    all_data = np.concatenate(all_data, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    print(f"\n{'='*60}")
    print(f"Dataset Summary:")
    print(f"  Total samples: {len(all_labels)}")
    print(f"  Data shape: {all_data.shape}")
    print(f"  Number of subjects: {len(subject_info)}")
    print(f"  Label distribution: {dict(zip(*np.unique(all_labels, return_counts=True)))}")
    print(f"{'='*60}")
    
    return all_data, all_labels, subject_info


def create_dataloaders(data, labels, batch_size=32, train_ratio=0.8, 
                       num_workers=0, seed=42):
    """
    创建训练集和验证集的DataLoader
    
    Args:
        data: numpy array, shape (n_samples, n_channels, n_timepoints)
        labels: numpy array, shape (n_samples,)
        batch_size: 批次大小
        train_ratio: 训练集比例
        num_workers: 数据加载线程数
        seed: 随机种子
    
    Returns:
        train_loader, val_loader: DataLoader对象
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    n_samples = len(labels)
    n_train = int(n_samples * train_ratio)
    
    # 随机打乱
    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    # 创建数据集
    train_dataset = EEGDataset(data[train_indices], labels[train_indices])
    val_dataset = EEGDataset(data[val_indices], labels[val_indices])
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers)
    
    print(f"\nDataLoader created:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Batch size: {batch_size}")
    
    return train_loader, val_loader


if __name__ == "__main__":
    """
    使用真实BCICIV 2a数据集进行测试
    """
    print("="*60)
    print("Testing data_utils module with BCICIV 2a dataset")
    print("="*60)
    
    # 数据路径
    DATA_DIR = r'd:\research\EEG\Data\BCICIV_2a_gdf'
    LABEL_DIR = r'd:\research\EEG\Data\BCIICIV_2a_true_labels'
    
    # Test 1: 加载单个受试者的训练数据
    print("\n[TEST 1] Load single subject training data (A01T)")
    print("-"*60)
    try:
        data, labels, subject_info = build_dataset_from_files(
            DATA_DIR, 
            subjects=['A01T'],
            use_true_labels=False
        )
        print(f"  Success! Loaded {len(labels)} samples")
        print(f"  Data shape: {data.shape}")
        print(f"  Labels range: {labels.min()} to {labels.max()}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Test 2: 加载单个受试者的评估数据（使用真实标签）
    print("\n[TEST 2] Load single subject evaluation data with true labels (A01E)")
    print("-"*60)
    try:
        data, labels, subject_info = build_dataset_from_files(
            DATA_DIR, 
            label_dir=LABEL_DIR,
            subjects=['A01E'],
            use_true_labels=True
        )
        print(f"  Success! Loaded {len(labels)} samples")
        print(f"  Data shape: {data.shape}")
        print(f"  Labels range: {labels.min()} to {labels.max()}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Test 3: 加载多个受试者的数据
    print("\n[TEST 3] Load multiple subjects (A01T, A02T, A03T)")
    print("-"*60)
    try:
        data, labels, subject_info = build_dataset_from_files(
            DATA_DIR, 
            subjects=['A01T', 'A02T', 'A03T'],
            use_true_labels=False
        )
        print(f"  Subject info: {subject_info}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Test 4: 创建EEGDataset和DataLoader
    print("\n[TEST 4] Create EEGDataset and DataLoader")
    print("-"*60)
    try:
        # 先加载数据
        data, labels, _ = build_dataset_from_files(
            DATA_DIR, 
            subjects=['A01T'],
            use_true_labels=False
        )
        
        # 创建数据集
        dataset = EEGDataset(data, labels)
        print(f"  EEGDataset created: {len(dataset)} samples")
        print(f"  Data tensor shape: {dataset.data.shape}")
        print(f"  Labels tensor shape: {dataset.labels.shape}")
        
        # 创建DataLoader
        train_loader, val_loader = create_dataloaders(
            data, labels, batch_size=16, train_ratio=0.8
        )
        
        # 测试DataLoader
        print("\n  Testing DataLoader:")
        for batch_idx, (batch_data, batch_labels) in enumerate(train_loader):
            print(f"    Batch {batch_idx}: data {batch_data.shape}, labels {batch_labels.shape}")
            if batch_idx >= 2:
                break
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 5: 数据访问测试
    print("\n[TEST 5] Data access test")
    print("-"*60)
    try:
        sample_data, sample_label = dataset[0]
        print(f"  Sample 0 - data shape: {sample_data.shape}, label: {sample_label.item()}")
        print(f"  Data dtype: {sample_data.dtype}, Label dtype: {sample_label.dtype}")
        print(f"  Data range: [{sample_data.min():.3f}, {sample_data.max():.3f}]")
    except Exception as e:
        print(f"  Error: {e}")
    
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)
