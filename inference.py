import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import time

# --- 1. 常量和设备设置 ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 2
CLASS_NAMES = ['cats', 'dogs']  # 必须与 ImageFolder 确定的类别顺序一致
MODEL_PATH = 'checkpoints/resnet50_catdog_weights.pth'

# ImageNet 归一化参数
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --- 2. 推理阶段的预处理 ---
def get_inference_transforms():
    """定义推理时使用的确定性变换"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


# --- 3. 模型结构加载与权重加载 ---
def load_model(path=MODEL_PATH):
    """加载模型结构，并载入保存的权重"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model weights not found at: {path}")

    # 1. 加载模型结构 (必须与训练时保持一致)
    # 我们只需要结构，所以不需要预训练权重
    model = models.resnet50(weights=None)

    # 2. 修改 fc 层 (输出类别必须与训练时保持一致)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

    # 3. 加载状态字典
    # 使用 map_location='cpu' 确保即使在 GPU 训练，CPU 也可以加载
    state_dict = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    # 4. 切换到评估模式 (非常重要!)
    model.eval()
    model.to(DEVICE)

    print(f"✅ Model loaded successfully from {path} and ready for inference on {DEVICE}.")
    return model


# --- 4. 推理函数 ---
def predict_image(model, image_path):
    """加载、预处理图片并进行预测"""

    # 1. 计时开始
    start_time = time.time()

    # 2. 加载图片
    img = Image.open(image_path).convert('RGB')

    # 3. 预处理
    transform = get_inference_transforms()
    # unsqueeze(0) 将 (C, H, W) 变为 (1, C, H, W)，以适应模型的批量输入要求
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    # 4. 推理 (禁用梯度)
    with torch.no_grad():
        output = model(input_tensor)

    # 5. 结果解析
    # Softmax 转换为概率 (可选，但有助于理解)
    probabilities = torch.nn.functional.softmax(output, dim=1)

    # 获取最高概率的索引
    _, predicted_index = torch.max(probabilities, 1)

    # 6. 映射到类别名称
    predicted_class = CLASS_NAMES[predicted_index.item()]
    confidence = probabilities[0][predicted_index.item()].item()

    end_time = time.time()

    print("-" * 40)
    print(f"🔍 Input Image: {os.path.basename(image_path)}")
    print(f"⭐ Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Latency (end-to-end): {(end_time - start_time) * 1000:.2f} ms")
    print("-" * 40)

    return predicted_class, confidence


# --- 主程序入口 ---
if __name__ == '__main__':

    # *** TODO: 请替换为您要测试的图片路径 ***
    IMAGE_PATH_TO_TEST_DIR = './images'
    # 检查目录是否存在
    if not os.path.exists(IMAGE_PATH_TO_TEST_DIR):
        print(f"⚠️ ERROR: Please place images at '{IMAGE_PATH_TO_TEST_DIR}' and try again.")
    else:
        # 1. 加载模型
        model = load_model()

        # 2. 进行预测
        for image_name in os.listdir(IMAGE_PATH_TO_TEST_DIR):
            image_path = os.path.join(IMAGE_PATH_TO_TEST_DIR, image_name)
            predict_image(model, image_path)
