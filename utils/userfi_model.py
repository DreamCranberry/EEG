# -*- coding: utf-8 -*-
"""
UserFi 模型实现
基于 EEGNet 的特征解耦和特征集成模型
用于运动想象分类和受试者身份识别
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNetFeatureExtractor(nn.Module):
    """
    EEGNet 特征提取器（共享骨干网络）
    """
    def __init__(self, n_channels=22, n_samples=1001, F1=8, D=2, F2=16, kernel_length=64, drop_rate=0.3):
        super(EEGNetFeatureExtractor, self).__init__()
        self.F1 = F1
        self.D = D
        self.F2 = F2

        # Block 1: 时间卷积
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
        )

        # Block 2: 深度卷积 + 空间滤波
        self.block2 = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop_rate),
        )

        # Block 3: 可分离卷积
        self.block3 = nn.Sequential(
            nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(drop_rate),
        )

        # 计算特征维度
        tmp = torch.zeros(1, 1, n_channels, n_samples)
        with torch.no_grad():
            tmp_out = self.block3(self.block2(self.block1(tmp)))
        self.feature_dim = tmp_out.numel()

    def forward(self, x):
        """
        Args:
            x: (batch, channels, time) -> e.g., (8, 22, 1001)
        Returns:
            features: (batch, feature_dim) -> e.g., (8, 496)
        """
        x = x.unsqueeze(1)  # (batch, 1, channels, time) -> (8, 1, 22, 1001)
        x = self.block1(x)  # (batch, F1, channels, time) -> (8, 8, 22, 1001)
        x = self.block2(x)  # (batch, F1*D, 1, time/4) -> (8, 16, 1, 250)
        x = self.block3(x)  # (batch, F2, 1, time/32) -> (8, 16, 1, 31)
        x = x.flatten(1)  # (batch, feature_dim=F2*time/32) -> (8, 496)
        return x


class PrimaryModel(nn.Module):
    """
    主模型：手势识别（运动想象分类）
    """
    def __init__(self, feature_dim, n_classes=4, hidden_dim=64):
        super(PrimaryModel, self).__init__()
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        """
        Args:
            x: (batch, feature_dim) -> e.g., (8, 496)
        Returns:
            logits: (batch, n_classes) -> e.g., (8, 4)
            f_primary: (batch, hidden_dim) 中间特征 -> e.g., (8, 64)
        """
        f_primary = self.fc1(x)  # (batch, hidden_dim) -> (8, 64)
        f_primary = self.bn(f_primary)  # (batch, hidden_dim) -> (8, 64)
        f_primary = self.activation(f_primary)  # (batch, hidden_dim) -> (8, 64)
        f_primary = self.dropout(f_primary)  # (batch, hidden_dim) -> (8, 64)
        logits = self.fc2(f_primary)  # (batch, n_classes) -> (8, 4)
        return logits, f_primary


class AuxiliaryModel(nn.Module):
    """
    辅助模型：用户识别（受试者身份识别）
    """
    def __init__(self, feature_dim, n_users, hidden_dim=32):
        super(AuxiliaryModel, self).__init__()
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, n_users)

    def forward(self, x):
        """
        Args:
            x: (batch, feature_dim) -> e.g., (8, 496)
        Returns:
            logits: (batch, n_users) -> e.g., (8, 109)
            f_auxiliary: (batch, hidden_dim) 中间特征 -> e.g., (8, 64)
        """
        f_auxiliary = self.fc1(x)  # (batch, hidden_dim) -> (8, 64)
        f_auxiliary = self.bn(f_auxiliary)  # (batch, hidden_dim) -> (8, 64)
        f_auxiliary = self.activation(f_auxiliary)  # (batch, hidden_dim) -> (8, 64)
        f_auxiliary = self.dropout(f_auxiliary)  # (batch, hidden_dim) -> (8, 64)
        logits = self.fc2(f_auxiliary)  # (batch, n_users) -> (8, 109)
        return logits, f_auxiliary


class FeatureIntegration(nn.Module):
    """
    特征集成模块：将主特征和辅助特征融合
    """
    def __init__(self, primary_dim, auxiliary_dim, n_classes=4):
        super(FeatureIntegration, self).__init__()
        combined_dim = primary_dim + auxiliary_dim

        # 简单的注意力机制
        self.attention = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.Tanh(),
            nn.Linear(combined_dim // 2, combined_dim),
            nn.Sigmoid()
        )

        # 最终分类器
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.BatchNorm1d(combined_dim // 2),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(combined_dim // 2, n_classes)
        )

    def forward(self, f_primary, f_auxiliary):
        """
        Args:
            f_primary: (batch, primary_dim) -> e.g., (8, 64)
            f_auxiliary: (batch, auxiliary_dim) -> e.g., (8, 64)
        Returns:
            logits: (batch, n_classes) -> e.g., (8, 4)
        """
        # 拼接特征
        combined = torch.cat([f_primary, f_auxiliary], dim=1)  # (batch, primary_dim+auxiliary_dim) -> (8, 128)

        # 注意力加权
        attn_weights = self.attention(combined)  # (batch, combined_dim) -> (8, 128)
        weighted = combined * attn_weights  # (batch, combined_dim) -> (8, 128)

        # 最终分类
        logits = self.classifier(weighted)  # (batch, n_classes) -> (8, 4)
        return logits


class UserFiModel(nn.Module):
    """
    UserFi 完整模型
    包含特征提取器、主模型头、辅助模型头和特征集成模块
    """
    def __init__(self, n_channels=22, n_samples=1001, n_classes=4, n_users=109,
                 F1=8, D=2, F2=16, kernel_length=64, drop_rate=0.3,
                 primary_hidden=64, auxiliary_hidden=64):
        super(UserFiModel, self).__init__()

        # 共享特征提取器
        self.feature_extractor = EEGNetFeatureExtractor(
            n_channels=n_channels,
            n_samples=n_samples,
            F1=F1, D=D, F2=F2,
            kernel_length=kernel_length,
            drop_rate=drop_rate
        )

        feature_dim = self.feature_extractor.feature_dim

        # 主模型（运动想象分类）
        self.primary_model = PrimaryModel(
            feature_dim=feature_dim,
            n_classes=n_classes,
            hidden_dim=primary_hidden
        )

        # 辅助模型（用户识别）
        self.auxiliary_model = AuxiliaryModel(
            feature_dim=feature_dim,
            n_users=n_users,
            hidden_dim=auxiliary_hidden
        )

        # 特征集成模块
        self.feature_integration = FeatureIntegration(
            primary_dim=primary_hidden,
            auxiliary_dim=auxiliary_hidden,
            n_classes=n_classes
        )

    def forward(self, x, return_features=False):
        """
        Args:
            x: (batch, channels, time) -> e.g., (8, 22, 1001)
            return_features: 是否返回中间特征
        Returns:
            如果 return_features=False:
                pred_gesture: (batch, n_classes) 手势预测 -> e.g., (8, 4)
                pred_user: (batch, n_users) 用户预测 -> e.g., (8, 109)
                pred_integrated: (batch, n_classes) 集成预测 -> e.g., (8, 4)
            如果 return_features=True:
                额外返回 f_primary, f_auxiliary
        """
        # 特征提取
        features = self.feature_extractor(x)  # (batch, feature_dim) -> (8, 496)

        # 主模型（手势识别）
        pred_gesture, f_primary = self.primary_model(features)  # pred_gesture: (8, 4), f_primary: (8, 64)

        # 辅助模型（用户识别）
        pred_user, f_auxiliary = self.auxiliary_model(features)  # pred_user: (8, 109), f_auxiliary: (8, 64)

        # 特征集成
        pred_integrated = self.feature_integration(f_primary, f_auxiliary)  # (batch, n_classes) -> (8, 4)

        if return_features:
            return pred_gesture, pred_user, pred_integrated, f_primary, f_auxiliary
        else:
            return pred_gesture, pred_user, pred_integrated


class UserFiLoss(nn.Module):
    """
    UserFi 总损失函数
    loss_total = (alpha*loss_p + beta*loss_u + gamma*loss_sim) / (alpha+beta+gamma)
    """
    def __init__(self, alpha=1.0, beta=0.5, gamma=0.5):
        super(UserFiLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss()

    def kl_divergence(self, p, q):
        """计算 KL 散度 DKL(p||q)"""
        return torch.sum(p * torch.log(p / (q + 1e-8) + 1e-8), dim=-1)

    def symmetric_kl(self, f1, f2):
        """
        计算对称 KL 散度
        Args:
            f1: (batch, dim) 特征向量 -> e.g., (8, 64)
            f2: (batch, dim) 特征向量 -> e.g., (8, 64)
        Returns:
            skl: (batch,) 对称 KL 散度 -> e.g., (8,)
        """
        # 使用 softmax 归一化成概率分布
        p = F.softmax(f1, dim=-1)  # (batch, 64) -> (8, 64)
        q = F.softmax(f2, dim=-1)  # (batch, 64) -> (8, 64)

        # 对称 KL 散度
        dkl_pq = self.kl_divergence(p, q)  # (batch,) -> (8,)
        dkl_qp = self.kl_divergence(q, p)  # (batch,) -> (8,)

        return dkl_pq + dkl_qp  # (batch,) -> (8,)

    def similarity_loss(self, f_primary, f_auxiliary):
        """
        相似性惩罚损失
        loss_sim = 1 / exp(0.5 * (DKL_pq + DKL_qp))
        目标：最小化 loss_sim，即最大化 KL 散度，推动特征分离
        Args:
            f_primary: (batch, primary_hidden) -> e.g., (8, 64)
            f_auxiliary: (batch, auxiliary_hidden) -> e.g., (8, 64)
        Returns:
            loss_sim: 标量
        """
        skl = self.symmetric_kl(f_primary, f_auxiliary)  # (batch,) -> (8,)
        loss_sim = 1.0 / torch.exp(0.5 * skl)  # (batch,) -> (8,)
        return loss_sim.mean()  # 标量

    def forward(self, pred_gesture, pred_user, label_gesture, label_user,
                f_primary, f_auxiliary):
        """
        Args:
            pred_gesture: (batch, n_classes) 手势预测 -> e.g., (8, 4)
            pred_user: (batch, n_users) 用户预测 -> e.g., (8, 109)
            label_gesture: (batch,) 手势标签 -> e.g., (8,)
            label_user: (batch,) 用户标签 -> e.g., (8,)
            f_primary: (batch, primary_hidden) 主特征 -> e.g., (8, 64)
            f_auxiliary: (batch, auxiliary_hidden) 辅助特征 -> e.g., (8, 64)
        Returns:
            loss_total: 总损失 (标量)
            loss_dict: 各损失分量的字典
        """
        # 主模型分类损失
        loss_p = self.ce_loss(pred_gesture, label_gesture)  # 标量

        # 辅助模型分类损失
        loss_u = self.ce_loss(pred_user, label_user)  # 标量

        # 相似性惩罚损失
        loss_sim = self.similarity_loss(f_primary, f_auxiliary)  # 标量

        # 总损失
        total_weight = self.alpha + self.beta + self.gamma
        loss_total = (self.alpha * loss_p + self.beta * loss_u + self.gamma * loss_sim) / total_weight  # 标量

        loss_dict = {
            'loss_total': loss_total.item(),
            'loss_primary': loss_p.item(),
            'loss_auxiliary': loss_u.item(),
            'loss_similarity': loss_sim.item()
        }

        return loss_total, loss_dict


if __name__ == "__main__":
    # 测试模型
    batch_size = 8
    n_channels = 22
    n_samples = 1001
    n_classes = 4
    n_users = 109

    # 创建模型
    model = UserFiModel(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        n_users=n_users
    )

    # 创建损失函数
    criterion = UserFiLoss(alpha=1.0, beta=0.5, gamma=0.5)

    # 模拟输入
    x = torch.randn(batch_size, n_channels, n_samples)
    label_gesture = torch.randint(0, n_classes, (batch_size,))
    label_user = torch.randint(0, n_users, (batch_size,))

    # 前向传播
    pred_gesture, pred_user, pred_integrated, f_primary, f_auxiliary = model(x, return_features=True)

    # 计算损失
    loss, loss_dict = criterion(pred_gesture, pred_user, label_gesture, label_user,
                                 f_primary, f_auxiliary)

    print("模型输出形状:")
    print(f"  pred_gesture: {pred_gesture.shape}")
    print(f"  pred_user: {pred_user.shape}")
    print(f"  pred_integrated: {pred_integrated.shape}")
    print(f"  f_primary: {f_primary.shape}")
    print(f"  f_auxiliary: {f_auxiliary.shape}")

    print("\n损失值:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.4f}")

    print(f"\n总损失: {loss.item():.4f}")
    print("\n模型测试通过!")
