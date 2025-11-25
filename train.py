import time

from torch.utils.tensorboard import SummaryWriter
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

# --- 全局常量和设备设置 ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
NUM_CLASSES = 2  # Cat 和 Dog，共 2 个类别
# *** 请注意这里的路径！这是您的根目录 ***
DATA_ROOT = './data/'

# ImageNet 归一化参数
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --- 1. 数据准备 (ImageFolder) ---
def setup_data():
    """使用 ImageFolder 加载您的自定义图片"""

    # 训练集变换
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    # 验证集变换
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    # *** 关键：ImageFolder 加载您的数据 ***
    train_dataset = datasets.ImageFolder(
        root=DATA_ROOT + 'train',
        transform=train_transforms
    )
    test_dataset = datasets.ImageFolder(
        root=DATA_ROOT + 'test',
        transform=val_transforms
    )

    # 验证类别数是否正确 (如果您的文件夹是 cats/dogs，类别数应该是 2)
    print(f"Detected {len(train_dataset.classes)} classes: {train_dataset.classes}")

    # 封装为 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=8,  # 保持 num_workers=0
    )
    val_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,  # 保持 num_workers=0
    )

    return train_loader, val_loader


# --- 2. 模型加载与修改 (ResNet50) ---
def setup_model():
    """加载预训练 ResNet50, 修改 fc 层, 并冻结其他层"""
    # 加载预训练 ResNet50
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)

    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    # 修改 fc 层 (只有这一层会被训练)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

    # 将模型移动到设备
    model.to(DEVICE)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    return model, criterion, optimizer


# --- 3. 训练与评估循环 ---
def train_and_validate(model, criterion, optimizer, train_loader, val_loader):
    """执行训练和验证循环"""
    print(f"Starting training on {DEVICE} for {NUM_EPOCHS} epochs...")

    # *** TensorBoard 初始化 ***
    # 日志将保存在 runs/resnet50_cifar 文件夹中
    writer = SummaryWriter('runs/resnet50_catdog_transfer')

    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        # --- 训练循环 ---
        for i, (inputs, labels) in enumerate(train_loader):
            # 梯度归零、正向传播、反向传播、更新权重代码
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            # *** TensorBoard: 记录每个批次的训练损失 ***
            if i % 100 == 99:  # 每 100 个批次记录一次
                global_step = epoch * len(train_loader) + i
                writer.add_scalar('Train/Loss_Batch', loss.item(), global_step)


        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct_train / total_train

        # --- 验证循环 ---
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_loss /= len(val_loader)
        val_accuracy = 100 * correct_val / total_val

        # *** TensorBoard: 记录每个 Epoch 的指标 ***
        writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
        writer.add_scalar('Epoch/Train_Accuracy', train_accuracy, epoch)
        writer.add_scalar('Epoch/Validation_Loss', val_loss, epoch)
        writer.add_scalar('Epoch/Validation_Accuracy', val_accuracy, epoch)


        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_accuracy:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_accuracy:.2f}% | Time: {time.time() - start_time:.2f}s")


    # *** 训练结束时关闭 writer ***
    writer.close()

    # *** 关键：保存模型权重 ***
    MODEL_SAVE_PATH = 'checkpoints/resnet50_catdog_weights.pth'

    # 确保保存路径存在
    import os
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    # 保存模型的 state_dict
    torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print(f"\n✅ 模型权重已保存到: {MODEL_SAVE_PATH}")


# --- 主程序入口 ---
if __name__ == '__main__':
    # 确保您的 NUM_CLASSES 在 setup_model 中能被正确识别
    # 因为 ImageFolder 会自动检测类别数
    train_loader, val_loader = setup_data()
    model, criterion, optimizer = setup_model()
    train_and_validate(model, criterion, optimizer, train_loader, val_loader)

    print("\nTraining complete! Your first custom model is ready.")