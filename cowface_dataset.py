import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from logger_config import logger

class CowFaceDataset(Dataset):
    def __init__(self, data_dir, transform=None, mode='train'):
        self.data_dir = data_dir
        self.transform = transform
        self.mode = mode
        self.samples = []

        if mode == 'train':
            train_dir = os.path.join(data_dir, 'train', 'train')
            self._load_training_samples(train_dir)
        else:
            test_dir = os.path.join(data_dir, 'test', 'test-new')
            self._load_test_pairs(os.path.join(data_dir, 'test-1118.csv'), test_dir)

    def _load_training_samples(self, train_dir):
        """加载训练样本：奶牛ID到图像路径的映射"""
        self.id_to_images = {}
        self.all_images = []
        self.id_list = []

        for cow_id in os.listdir(train_dir):
            cow_dir = os.path.join(train_dir, cow_id)
            if os.path.isdir(cow_dir):
                images = [os.path.join(cow_dir, img) for img in os.listdir(cow_dir)
                          if img.lower().endswith(('.jpg', '.png', '.jpeg'))]
                if images:
                    self.id_to_images[cow_id] = images
                    self.all_images.extend(images)
                    self.id_list.append(cow_id)

        logger.info(f"Loaded {len(self.id_list)} cows, {len(self.all_images)} in total")

    def _load_test_pairs(self, csv_path, test_dir):
        """加载测试对"""
        self.test_pairs = []
        df = pd.read_csv(csv_path)

        for _, row in df.iterrows():
            pair_id = row['ID_ID']
            img1_id, img2_id = pair_id.split('_')
            img1_path = os.path.join(test_dir, f"{img1_id}.jpg")
            img2_path = os.path.join(test_dir, f"{img2_id}.jpg")

            if os.path.exists(img1_path) and os.path.exists(img2_path):
                self.test_pairs.append((img1_path, img2_path, pair_id))
            else:
                logger.warning(f"Images for test not found: {img1_path} 或 {img2_path}")

        logger.info(f"加载了 {len(self.test_pairs)} 个测试对")

    def __len__(self):
        if self.mode == 'train':
            return 10000  # 生成足够多的训练对
        else:
            return len(self.test_pairs)

    def _get_training_pair(self, idx):
        """生成训练对：50%概率选择正样本对，50%概率选择负样本对"""
        if np.random.random() < 0.5:  # 正样本对
            cow_id = np.random.choice(self.id_list)
            images = self.id_to_images[cow_id]
            if len(images) >= 2:
                img1, img2 = np.random.choice(images, 2, replace=False)
            else:
                img1 = images[0]
                img2 = images[0]  # 如果只有一张图像，使用数据增强
            label = 1
        else:  # 负样本对
            cow_id1, cow_id2 = np.random.choice(self.id_list, 2, replace=False)
            img1 = np.random.choice(self.id_to_images[cow_id1])
            img2 = np.random.choice(self.id_to_images[cow_id2])
            label = 0

        return img1, img2, label

    def __getitem__(self, idx):
        if self.mode == 'train':
            img1_path, img2_path, label = self._get_training_pair(idx)
        else:
            img1_path, img2_path, pair_id = self.test_pairs[idx]
            label = -1  # 测试时没有标签

        # 加载图像
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        if self.mode == 'train':
            return img1, img2, torch.tensor(label, dtype=torch.float32)
        else:
            return img1, img2, pair_id

