import os
import time
import copy
#import numpy as np # linear algebra
#import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from tqdm import tqdm
import matplotlib.pyplot as plt

def main():
    # 设置设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据路径 - 请根据你的实际路径修改
    data_dir = "../kaggle/input/cowface-verification/archive"  # 根目录
    train_dir = os.path.join(data_dir, "train/train")  # 训练集路径
    val_dir = os.path.join(data_dir, "train/valid")  # 验证集路径

    # 检查路径是否存在
    assert os.path.exists(train_dir), f"训练集路径不存在: {train_dir}"
    assert os.path.exists(val_dir), f"验证集路径不存在: {val_dir}"

    # 数据预处理和增强
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),  # 随机裁剪并缩放到224x224
            transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 颜色抖动
            transforms.RandomRotation(10),  # 随机旋转
            transforms.ToTensor(),  # 转换为Tensor
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet标准化
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),  # 调整大小
            transforms.CenterCrop(224),  # 中心裁剪
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 创建数据集
    image_datasets = {
        'train': datasets.ImageFolder(train_dir, data_transforms['train']),
        'val': datasets.ImageFolder(val_dir, data_transforms['val'])
    }

    # 创建数据加载器
    batch_size = 32
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, shuffle=True, num_workers=4),
        'val': DataLoader(image_datasets['val'], batch_size=batch_size, shuffle=False, num_workers=4)
    }

    # 获取数据集大小和类别数
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = 5000

    print(f"训练集大小: {dataset_sizes['train']}")
    print(f"验证集大小: {dataset_sizes['val']}")
    print(f"类别数量: {num_classes}")


    # print(f"类别名称: {class_names}")

    # 加载预训练模型并修改最后一层
    def create_model(num_classes):
        """创建并配置ResNet-50模型"""
        # 加载预训练模型
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # 冻结所有卷积层（可选，可以加快训练并防止过拟合）
        # for param in model.parameters():
        #     param.requires_grad = False

        # 获取全连接层的输入特征数
        num_ftrs = model.fc.in_features

        # 替换全连接层，以适应我们的类别数
        model.fc = nn.Linear(num_ftrs, num_classes)

        return model


    # 创建模型
    model = create_model(num_classes)
    model = model.to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()

    # 使用差分学习率：特征提取层用小学习率，全连接层用大学习率
    optimizer = optim.SGD([
        {'params': model.conv1.parameters(), 'lr': 1e-4},
        {'params': model.bn1.parameters(), 'lr': 1e-4},
        {'params': model.layer1.parameters(), 'lr': 1e-4},
        {'params': model.layer2.parameters(), 'lr': 1e-3},
        {'params': model.layer3.parameters(), 'lr': 1e-3},
        {'params': model.layer4.parameters(), 'lr': 1e-3},
        {'params': model.fc.parameters(), 'lr': 1e-2}
    ], momentum=0.9, weight_decay=1e-4)

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)


    # 训练函数
    def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
        """训练模型"""
        since = time.time()

        # 保存最佳模型权重
        best_model_wts = copy.deepcopy(model.state_dict())
        best_acc = 0.0

        # 记录训练历史
        train_loss_history = []
        train_acc_history = []
        val_loss_history = []
        val_acc_history = []

        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch}/{num_epochs - 1}')
            print('-' * 10)

            # 每个epoch都有训练和验证阶段
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()  # 训练模式
                else:
                    model.eval()  # 评估模式

                running_loss = 0.0
                running_corrects = 0

                # 使用tqdm显示进度条
                dataloader = dataloaders[phase]
                pbar = tqdm(dataloader, desc=f'{phase} Epoch {epoch}')

                # 迭代数据
                for inputs, labels in pbar:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    # 清零梯度
                    optimizer.zero_grad()

                    # 前向传播
                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        # 只在训练阶段反向传播和优化
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    # 统计
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                    # 更新进度条
                    pbar.set_postfix({
                        'Loss': f'{loss.item():.4f}',
                        'Acc': f'{torch.sum(preds == labels.data).double() / inputs.size(0):.4f}'
                    })

                if phase == 'train':
                    scheduler.step()

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                # 记录历史
                if phase == 'train':
                    train_loss_history.append(epoch_loss)
                    train_acc_history.append(epoch_acc.cpu().numpy())
                else:
                    val_loss_history.append(epoch_loss)
                    val_acc_history.append(epoch_acc.cpu().numpy())

                # 深拷贝最佳模型
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

            print()

        time_elapsed = time.time() - since
        print(f'训练完成于 {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
        print(f'最佳验证准确率: {best_acc:.4f}')

        # 加载最佳模型权重
        model.load_state_dict(best_model_wts)

        return model, {
            'train_loss': train_loss_history,
            'train_acc': train_acc_history,
            'val_loss': val_loss_history,
            'val_acc': val_acc_history
        }


    # 可视化训练历史
    def plot_training_history(history):
        """绘制训练历史曲线"""
        plt.figure(figsize=(12, 4))

        # 损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='训练损失')
        plt.plot(history['val_loss'], label='验证损失')
        plt.title('模型损失')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        # 准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(history['train_acc'], label='训练准确率')
        plt.plot(history['val_acc'], label='验证准确率')
        plt.title('模型准确率')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()


    # 开始训练
    num_epochs = 30  # 可以根据需要调整
    print("开始训练...")
    model, history = train_model(model, criterion, optimizer, scheduler, num_epochs=num_epochs)

    # 绘制训练历史
    plot_training_history(history)

    # 保存模型
    torch.save(model.state_dict(), 'cow_face_resnet50.pth')
    print("模型已保存为 'cow_face_resnet50.pth'")


    # 测试模型在验证集上的最终性能
    def evaluate_model(model, dataloader):
        """评估模型性能"""
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc='评估'):
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f'最终验证准确率: {accuracy:.2f}%')
        return accuracy


    # 最终评估
    final_accuracy = evaluate_model(model, dataloaders['val'])

if __name__ == "__main__":
    main()
