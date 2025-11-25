import numpy as np
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix)


class MetricsTracker:
    """跟踪和计算评估指标"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.losses = []
        self.predictions = []
        self.targets = []
        self.probabilities = []

    def update(self, loss, outputs, targets):
        self.losses.append(loss)
        self.predictions.extend((outputs > 0.5).cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
        self.probabilities.extend(outputs.detach().cpu().numpy())

    def compute(self):
        """计算所有评估指标"""
        if len(self.targets) == 0:
            return {}

        targets = np.array(self.targets)
        predictions = np.array(self.predictions)
        probabilities = np.array(self.probabilities)

        metrics = {
            'loss': np.mean(self.losses),
            'accuracy': accuracy_score(targets, predictions),
            'precision': precision_score(targets, predictions, zero_division=0),
            'recall': recall_score(targets, predictions, zero_division=0),
            'f1': f1_score(targets, predictions, zero_division=0),
        }

        # 计算AUC（需要概率而不是二元预测）
        try:
            metrics['auc'] = roc_auc_score(targets, probabilities)
        except:
            metrics['auc'] = 0.0

        return metrics

    def get_confusion_matrix(self):
        """获取混淆矩阵"""
        return confusion_matrix(self.targets, self.predictions)

