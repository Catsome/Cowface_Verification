import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import os
import shutil
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np
from tqdm import tqdm
from logger_config import logger
from cowface_dataset import CowFaceDataset
from siamese_network import SiameseNetwork
from metrics_tracker import MetricsTracker


class CowFaceVerification:
    def __init__(self, data_dir, output_dir, freeze_stages=2):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')

        # 训练历史记录
        self.history = {
            'train_loss': [], 'train_accuracy': [], 'train_precision': [],
            'train_recall': [], 'train_f1': [], 'train_auc': [],
            'val_loss': [], 'val_accuracy': [], 'val_precision': [],
            'val_recall': [], 'val_f1': [], 'val_auc': [],
            'learning_rates': []
        }

        # 数据变换
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 初始化模型
        self.model = SiameseNetwork(
            backbone_name='efficientnet_b0',
            embedding_dim=512,
            freeze_stages=freeze_stages
        )
        self.model.to(self.device)

        # 只对需要梯度的参数进行优化
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-4)
        self.criterion = nn.BCELoss()
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=3, factor=0.5)

        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        self.epoch = 0

        # 打印模型信息
        self._print_model_structure()


    def visualize_features(self, dataloader, num_samples=1000, method='tsne'):
        """
        可视化模型学习到的特征表示

        参数:
            dataloader: 数据加载器
            num_samples: 可视化的样本数量
            method: 降维方法 ('tsne' 或 'pca')
        """
        logger.info("开始特征可视化...")

        self.model.eval()
        features = []
        labels = []
        cow_ids = []

        # 收集特征和标签
        with torch.no_grad():
            for batch_idx, (img1, img2, batch_labels) in enumerate(tqdm(dataloader, desc='提取特征')):
                if batch_idx * dataloader.batch_size >= num_samples:
                    break

                img1, img2 = img1.to(self.device), img2.to(self.device)

                # 提取特征
                feature1 = self.model.forward_one(img1).cpu().numpy()
                feature2 = self.model.forward_one(img2).cpu().numpy()

                features.extend(feature1)
                features.extend(feature2)
                labels.extend(batch_labels.cpu().numpy())
                labels.extend(batch_labels.cpu().numpy())

                # 为可视化添加一些标识信息
                cow_ids.extend([f"pair_{batch_idx}_img1"] * len(feature1))
                cow_ids.extend([f"pair_{batch_idx}_img2"] * len(feature2))

        features = np.array(features)
        labels = np.array(labels)

        logger.info(f"提取了 {len(features)} 个特征向量，维度: {features.shape[1]}")

        # 降维
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
            reduced_features = reducer.fit_transform(features)
            method_name = 't-SNE'
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            reduced_features = reducer.fit_transform(features)
            method_name = 'PCA'
            logger.info(f"PCA解释方差比: {sum(reducer.explained_variance_ratio_):.3f}")
        else:
            raise ValueError("方法必须是 'tsne' 或 'pca'")

        # 创建可视化
        self._create_feature_plots(reduced_features, labels, cow_ids, method_name)

        return reduced_features, labels

    def _create_feature_plots(self, features, labels, cow_ids, method_name):
        """创建特征可视化图表"""
        # 创建2x2的子图布局
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'features_space vasualization ({method_name})', fontsize=16, fontweight='bold')

        # 1. 按标签着色（相同/不同奶牛）
        scatter1 = axes[0, 0].scatter(features[:, 0], features[:, 1],
                                      c=labels, cmap='viridis', alpha=0.7, s=20)
        axes[0, 0].set_title('colored by label\n(0=diff cow, 1=same cow)')
        axes[0, 0].set_xlabel(f'{method_name} Component 1')
        axes[0, 0].set_ylabel(f'{method_name} Component 2')
        plt.colorbar(scatter1, ax=axes[0, 0])

        # 2. 按样本对着色（显示配对关系）
        unique_pairs = list(set([cid.split('_')[1] for cid in cow_ids]))
        pair_colors = {pid: i for i, pid in enumerate(unique_pairs)}

        colors = [pair_colors[cid.split('_')[1]] for cid in cow_ids]
        scatter2 = axes[0, 1].scatter(features[:, 0], features[:, 1],
                                      c=colors, cmap='tab20', alpha=0.7, s=20)
        axes[0, 1].set_title('colored by sample')
        axes[0, 1].set_xlabel(f'{method_name} Component 1')
        axes[0, 1].set_ylabel(f'{method_name} Component 2')

        # 3. 正负样本分离可视化
        positive_mask = labels == 1
        negative_mask = labels == 0

        axes[1, 0].scatter(features[positive_mask, 0], features[positive_mask, 1],
                           c='green', alpha=0.6, s=30, label='same cow (positive)')
        axes[1, 0].scatter(features[negative_mask, 0], features[negative_mask, 1],
                           c='red', alpha=0.6, s=30, label='diff cow (negative)')
        axes[1, 0].set_title('Samples Distribution')
        axes[1, 0].set_xlabel(f'{method_name} Component 1')
        axes[1, 0].set_ylabel(f'{method_name} Component 2')
        axes[1, 0].legend()

        # 4. 密度热力图
        from scipy.stats import gaussian_kde
        if len(features) > 50:  # 只有足够多的点才绘制密度图
            xy = features.T
            kde = gaussian_kde(xy)
            xmin, xmax = features[:, 0].min(), features[:, 0].max()
            ymin, ymax = features[:, 1].min(), features[:, 1].max()
            xx, yy = np.mgrid[xmin:xmax:100j, ymin:ymax:100j]
            positions = np.vstack([xx.ravel(), yy.ravel()])
            f = np.reshape(kde(positions).T, xx.shape)

            contour = axes[1, 1].contourf(xx, yy, f, levels=15, cmap='Blues')
            axes[1, 1].set_title('features intensity distribution')
        else:
            axes[1, 1].text(0.5, 0.5, '样本数量不足\n无法生成密度图',
                            ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('features intensity distribution')

        axes[1, 1].set_xlabel(f'{method_name} Component 1')
        axes[1, 1].set_ylabel(f'{method_name} Component 2')

        plt.tight_layout()

        # 保存图像
        plot_path = os.path.join(self.output_dir, 'plots', f'feature_visualization_{method_name.lower()}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"特征可视化图已保存至: {plot_path}")

    def analyze_feature_clusters(self, features, labels, n_clusters=10):
        """
        分析特征聚类情况

        参数:
            features: 降维后的特征
            labels: 真实标签
            n_clusters: 聚类数量
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score, adjusted_rand_score

        logger.info("开始聚类分析...")

        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(features)

        # 计算聚类指标
        silhouette_avg = silhouette_score(features, cluster_labels)
        ari = adjusted_rand_score(labels, cluster_labels)

        logger.info(f"聚类分析结果:")
        logger.info(f"  - 轮廓系数: {silhouette_avg:.4f}")
        logger.info(f"  - 调整兰德指数: {ari:.4f}")

        # 可视化聚类结果
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(features[:, 0], features[:, 1],
                              c=cluster_labels, cmap='tab10', alpha=0.7, s=30)
        plt.colorbar(scatter, label='Cluster label')
        plt.title(f'Cluster result (K={n_clusters})\nSilhouette coefficient: {silhouette_avg:.4f}')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')

        cluster_path = os.path.join(self.output_dir, 'plots', 'feature_clusters.png')
        plt.savefig(cluster_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"聚类分析图已保存至: {cluster_path}")

        return cluster_labels, silhouette_avg, ari


    def _print_model_structure(self):
        """打印模型结构"""
        total_params = 0
        trainable_params = 0

        for name, param in self.model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        logger.info(f"Parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        logger.info(
            f"Frozen parameters: {total_params - trainable_params:,} ({100 * (total_params - trainable_params) / total_params:.2f}%)")

    def load_checkpoint(self, checkpoint_path):
        """加载检查点恢复训练"""
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.epoch = checkpoint['epoch']
            self.best_val_loss = checkpoint['best_val_loss']
            self.best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0)
            self.history = checkpoint.get('history', self.history)
            logger.info(f"Recovering from checkpoint: {checkpoint_path}, 轮次: {self.epoch}")
            return True
        return False

    def save_checkpoint(self, filename, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_accuracy': self.best_val_accuracy,
            'history': self.history
        }

        checkpoint_path = os.path.join(self.output_dir, 'checkpoints', filename)
        torch.save(checkpoint, checkpoint_path)

        if is_best:
            best_path = os.path.join(self.output_dir, 'checkpoints', 'best_model.pth')
            shutil.copyfile(checkpoint_path, best_path)
            logger.info(f"Best model saved: {best_path}")

    def train_epoch(self, train_loader, metrics_tracker):
        """训练一个epoch"""
        self.model.train()
        metrics_tracker.reset()

        pbar = tqdm(train_loader, desc=f'训练轮次 {self.epoch}')
        for batch_idx, (img1, img2, labels) in enumerate(pbar):
            img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(img1, img2)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            # 更新指标
            metrics_tracker.update(loss.item(), outputs, labels)

            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * metrics_tracker.compute().get("accuracy", 0):.2f}%'
            })

        # 计算epoch指标
        epoch_metrics = metrics_tracker.compute()
        return epoch_metrics

    def validate(self, val_loader, metrics_tracker):
        """验证"""
        self.model.eval()
        metrics_tracker.reset()

        with torch.no_grad():
            for img1, img2, labels in tqdm(val_loader, desc='验证'):
                img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)

                outputs = self.model(img1, img2)
                loss = self.criterion(outputs, labels)

                # 更新指标
                metrics_tracker.update(loss.item(), outputs, labels)

        # 计算验证指标
        val_metrics = metrics_tracker.compute()
        return val_metrics

    def _log_epoch_metrics(self, train_metrics, val_metrics, current_lr):
        """记录epoch指标"""
        logger.info(f"轮次 {self.epoch} 结果:")
        logger.info(f"  训练 - 损失: {train_metrics['loss']:.4f}, "
                    f"准确率: {train_metrics['accuracy']:.4f}, "
                    f"F1: {train_metrics['f1']:.4f}, "
                    f"AUC: {train_metrics['auc']:.4f}")
        logger.info(f"  验证 - 损失: {val_metrics['loss']:.4f}, "
                    f"准确率: {val_metrics['accuracy']:.4f}, "
                    f"F1: {val_metrics['f1']:.4f}, "
                    f"AUC: {val_metrics['auc']:.4f}")
        logger.info(f"  学习率: {current_lr:.6f}")

    def _save_epoch_metrics(self, train_metrics, val_metrics, current_lr):
        """保存epoch指标到历史记录"""
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['train_accuracy'].append(train_metrics['accuracy'])
        self.history['train_precision'].append(train_metrics['precision'])
        self.history['train_recall'].append(train_metrics['recall'])
        self.history['train_f1'].append(train_metrics['f1'])
        self.history['train_auc'].append(train_metrics['auc'])

        self.history['val_loss'].append(val_metrics['loss'])
        self.history['val_accuracy'].append(val_metrics['accuracy'])
        self.history['val_precision'].append(val_metrics['precision'])
        self.history['val_recall'].append(val_metrics['recall'])
        self.history['val_f1'].append(val_metrics['f1'])
        self.history['val_auc'].append(val_metrics['auc'])

        self.history['learning_rates'].append(current_lr)

    def _save_metrics_to_csv(self):
        """保存所有指标到CSV文件"""
        df = pd.DataFrame({
            'epoch': list(range(1, len(self.history['train_loss']) + 1)),
            'train_loss': self.history['train_loss'],
            'train_accuracy': self.history['train_accuracy'],
            'train_precision': self.history['train_precision'],
            'train_recall': self.history['train_recall'],
            'train_f1': self.history['train_f1'],
            'train_auc': self.history['train_auc'],
            'val_loss': self.history['val_loss'],
            'val_accuracy': self.history['val_accuracy'],
            'val_precision': self.history['val_precision'],
            'val_recall': self.history['val_recall'],
            'val_f1': self.history['val_f1'],
            'val_auc': self.history['val_auc'],
            'learning_rate': self.history['learning_rates']
        })

        csv_path = os.path.join(self.output_dir, 'training_metrics.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"训练指标已保存至: {csv_path}")

    def plot_training_history(self):
        """绘制训练历史图表"""
        epochs = range(1, len(self.history['train_loss']) + 1)

        # 创建2x2的子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')

        # 1. 损失曲线
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='train_loss', linewidth=2)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='valid_loss', linewidth=2)
        axes[0, 0].set_title('Loss Curve')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 准确率曲线
        axes[0, 1].plot(epochs, self.history['train_accuracy'], 'b-', label='train_loss', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_accuracy'], 'r-', label='valid_loss', linewidth=2)
        axes[0, 1].set_title('Accuracy Curve')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. F1分数和AUC曲线
        axes[1, 0].plot(epochs, self.history['train_f1'], 'b-', label='train_F1', linewidth=2)
        axes[1, 0].plot(epochs, self.history['val_f1'], 'r-', label='valid_F1', linewidth=2)
        axes[1, 0].plot(epochs, self.history['train_auc'], 'g-', label='train_AUC', linewidth=2)
        axes[1, 0].plot(epochs, self.history['val_auc'], 'orange', label='valid_AUC', linewidth=2)
        axes[1, 0].set_title('F1_score and AUC_curce')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 学习率曲线
        axes[1, 1].plot(epochs, self.history['learning_rates'], 'purple', linewidth=2)
        axes[1, 1].set_title('Learning Rate Curve')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'plots', 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Training history figs saved to: {plot_path}")

    def plot_confusion_matrix(self, val_loader):
        """绘制混淆矩阵"""
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for img1, img2, labels in val_loader:
                img1, img2, labels = img1.to(self.device), img2.to(self.device), labels.to(self.device)
                outputs = self.model(img1, img2)
                predictions = (outputs > 0.5).cpu().numpy()

                all_predictions.extend(predictions)
                all_targets.extend(labels.cpu().numpy())

        cm = confusion_matrix(all_targets, all_predictions)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['diff cows', 'diff cows'],
                    yticklabels=['same cows', 'same cows'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predict labels')
        plt.ylabel('Real labels')

        cm_path = os.path.join(self.output_dir, 'plots', 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Confusion Matrix Saved to: {cm_path}")
        return cm

    def train(self, num_epochs=50, batch_size=32, val_split=0.2):
        """训练模型"""
        logger.info("Start training...")

        # 加载数据集
        full_dataset = CowFaceDataset(self.data_dir, transform=self.train_transform, mode='train')

        # 分割训练集和验证集
        val_size = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

        logger.info(f"Train_set size: {len(train_dataset)}, Val_set size: {len(val_dataset)}")

        # 初始化指标跟踪器
        train_metrics_tracker = MetricsTracker()
        val_metrics_tracker = MetricsTracker()

        # 尝试加载最新检查点
        latest_checkpoint = os.path.join(self.output_dir, 'checkpoints', 'latest_checkpoint.pth')
        if self.load_checkpoint(latest_checkpoint):
            start_epoch = self.epoch + 1
        else:
            start_epoch = 1

        for epoch in range(start_epoch, num_epochs + 1):
            self.epoch = epoch
            logger.info(f'epoch [{epoch}/{num_epochs}]')

            # 训练
            train_metrics = self.train_epoch(train_loader, train_metrics_tracker)

            # 验证
            val_metrics = self.validate(val_loader, val_metrics_tracker)

            # 学习率调度
            self.scheduler.step(val_metrics['loss'])
            current_lr = self.optimizer.param_groups[0]['lr']

            # 记录和保存指标
            self._log_epoch_metrics(train_metrics, val_metrics, current_lr)
            self._save_epoch_metrics(train_metrics, val_metrics, current_lr)

            # 保存检查点
            self.save_checkpoint('latest_checkpoint.pth')

            self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')

            # 保存最佳模型（基于验证准确率）
            if val_metrics['accuracy'] > self.best_val_accuracy:
                self.best_val_accuracy = val_metrics['accuracy']
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth', is_best=True)
                logger.info(f'New best! Valid Accuracy: {val_metrics["accuracy"]:.4f}')

            # 每5个epoch保存一次图表
            if epoch % 5 == 0:
                self.plot_training_history()
                self.plot_confusion_matrix(val_loader)

            # 早停检查
            if current_lr < 1e-7:
                logger.info("Learning rate is too low, stop training.")
                break

        # 训练完成后保存最终图表和指标
        self._save_metrics_to_csv()
        self.plot_training_history()
        self.plot_confusion_matrix(val_loader)

        logger.info("Training finished.!")
        logger.info(f"Best valid accuracy: {self.best_val_accuracy:.4f}")
        logger.info(f"Best valid loss: {self.best_val_loss:.4f}")

    def predict(self, batch_size=32):
        """生成预测结果"""
        logger.info("Start predicting...")

        # 加载最佳模型
        best_model_path = os.path.join(self.output_dir, 'checkpoints', 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Load best model: {best_model_path}")
        else:
            logger.warning("Best model not found, using current model for predicting!")

        self.model.eval()

        # 加载测试数据
        test_dataset = CowFaceDataset(self.data_dir, transform=self.test_transform, mode='test')
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

        results = []

        with torch.no_grad():
            for img1, img2, pair_ids in tqdm(test_loader, desc='预测'):
                img1, img2 = img1.to(self.device), img2.to(self.device)

                outputs = self.model(img1, img2)
                predictions = (outputs > 0.5).cpu().numpy().astype(int)

                for pair_id, pred in zip(pair_ids, predictions):
                    results.append({'ID_ID': pair_id, 'TARGET': pred})

        # 保存结果
        df = pd.DataFrame(results)
        submission_path = os.path.join(self.output_dir, 'submission.csv')
        df.to_csv(submission_path, index=False)
        logger.info(f"Prediction saved to: {submission_path}")

        # 输出预测统计
        target_counts = df['TARGET'].value_counts()
        logger.info(f"预测统计: 相同(1) - {target_counts.get(1, 0)}, 不同(0) - {target_counts.get(0, 0)}")
