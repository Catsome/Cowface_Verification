import os
import torch
import numpy as np
from torch.utils.data import random_split, DataLoader

from cowface_dataset import CowFaceDataset
from cowface_verification import CowFaceVerification


# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
# 训练参数
freeze_stages = 2
# 训练路径
data_dir = 'kaggle/input/cowface-verification/archive' # 数据路径
output_dir = 'kaggle/working/cowface-verification'

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)


def main():

    # 初始化验证系统
    verifier = CowFaceVerification(data_dir, output_dir, freeze_stages=freeze_stages)

    # 训练模型
    verifier.train(num_epochs=50, batch_size=16, val_split=0.2)

    # 生成预测
    # verifier.predict(batch_size=16)

    # 手动进行特征可视化（如果需要）
    full_dataset = CowFaceDataset(data_dir, transform=verifier.test_transform, mode='train')
    val_size = int(len(full_dataset) * 0.2)
    train_size = len(full_dataset) - val_size
    _, val_dataset = random_split(full_dataset, [train_size, val_size])

    visualize_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

    # t-SNE可视化
    features_tsne, labels_tsne = verifier.visualize_features(visualize_loader, method='tsne')

    # PCA可视化
    features_pca, labels_pca = verifier.visualize_features(visualize_loader, method='pca')

    # 聚类分析
    cluster_labels, silhouette_score, ari_score = verifier.analyze_feature_clusters(features_tsne, labels_tsne)

if __name__ == '__main__':
    main()
