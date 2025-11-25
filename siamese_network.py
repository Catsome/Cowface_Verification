import torch
import torch.nn as nn
from torchvision import models
from logger_config import logger

class SiameseNetwork(nn.Module):
    def __init__(self, backbone_name='efficientnet_b0', embedding_dim=512, freeze_stages=2):
        super(SiameseNetwork, self).__init__()
        self.freeze_stages = freeze_stages

        # 使用预训练的EfficientNet作为骨干网络
        if backbone_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            in_features = 1280
        elif backbone_name == 'efficientnet_b1':
            self.backbone = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
            in_features = 1280
        else:
            raise ValueError(f"不支持的骨干网络: {backbone_name}")

        # 冻结指定阶段
        self._freeze_stages()

        # 移除分类头
        self.backbone.classifier = nn.Identity()

        # 嵌入层
        self.embedding = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True)
        )

        # 距离度量层
        self.distance = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def _freeze_stages(self):
        """冻结指定阶段的前面几层"""
        if self.freeze_stages <= 0:
            return

        # 冻结stem和前面指定数量的阶段
        for i in range(self.freeze_stages + 1):  # +1 因为包含stem
            if i < len(self.backbone.features):
                for param in self.backbone.features[i].parameters():
                    param.requires_grad = False

                # 设置这些层为eval模式（影响BatchNorm和Dropout）
                self.backbone.features[i].eval()

        logger.info(f"Freezing the first {self.freeze_stages} stages")

    def train(self, mode=True):
        """重写train方法，确保冻结的层保持eval模式"""
        super().train(mode)

        # 如果冻结了某些阶段，保持这些阶段为eval模式
        if self.freeze_stages > 0:
            for i in range(self.freeze_stages + 1):
                if i < len(self.backbone.features):
                    self.backbone.features[i].eval()

    def forward_one(self, x):
        x = self.backbone(x)
        x = self.embedding(x)
        return x

    def forward(self, x1, x2):
        embed1 = self.forward_one(x1)
        embed2 = self.forward_one(x2)

        # 计算特征差异
        diff = torch.abs(embed1 - embed2)
        similarity = self.distance(diff)
        return similarity.squeeze()

