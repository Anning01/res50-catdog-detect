# ResNet50 猫狗分类项目

基于预训练ResNet50模型的猫狗图像分类深度学习项目。采用迁移学习方法，使用PyTorch框架实现，集成TensorBoard可视化训练过程。

## 项目概述

本项目展示了迁移学习的完整流程：
- 加载预训练的ResNet50模型（在ImageNet上训练）
- 冻结卷积层参数
- 仅微调最后的全连接层进行二分类
- 在猫狗分类任务上达到高准确率

## 数据集

**数据来源：** [Dog-Cat Full Dataset](https://github.com/laxmimerit/dog-cat-full-dataset)

数据集目录结构：
```
data/
├── train/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

## 项目结构

```
res50-catdog-detect/
├── train.py              # 训练脚本（含TensorBoard日志）
├── inference.py          # 推理脚本
├── pyproject.toml        # 项目依赖配置
├── data/                 # 数据集目录
├── checkpoints/          # 保存的模型权重
│   └── resnet50_catdog_weights.pth
├── images/               # 测试图片
├── docs/                 # 文档和结果图片
│   ├── tensor_board_scalars.png
│   └── train_print.png
└── runs/                 # TensorBoard日志
```

## 环境要求

- Python >= 3.12
- PyTorch >= 2.9.1
- torchvision >= 0.24.1
- tensorboard >= 2.20.0

## 安装依赖

```bash
# 使用 uv 安装（推荐）
uv sync

# 或使用 pip
pip install torch torchvision tensorboard
```

## 训练模型

### 训练配置

训练脚本使用以下超参数：

| 参数 | 值 |
|------|-----|
| 模型 | ResNet50（ImageNet预训练） |
| 批次大小 | 64 |
| 学习率 | 0.001 |
| 优化器 | AdamW |
| 训练轮数 | 10 |
| 设备 | CUDA（如可用）/ CPU |

### 开始训练

```bash
python train.py
```

### 训练结果

模型训练10个epoch的结果如下：

![训练过程](docs/train_print.png)

**TensorBoard可视化：**

![TensorBoard指标](docs/tensor_board_scalars.png)

查看TensorBoard实时训练曲线：
```bash
tensorboard --logdir=runs/resnet50_catdog_transfer
```

**最终性能：**
- 训练准确率：~99%+
- 验证准确率：~99%+
- 由于采用迁移学习，模型快速收敛

## 模型推理

### 运行推理

将测试图片放入 `images/` 目录，然后运行：

```bash
python inference.py
```

### 推理结果

测试图片的预测示例：

```
✅ Model loaded successfully from checkpoints/resnet50_catdog_weights.pth and ready for inference on cpu.
----------------------------------------
🔍 Input Image: dog3.png
⭐ Prediction: cats
Confidence: 0.5607
Latency (end-to-end): 50.34 ms
----------------------------------------
----------------------------------------
🔍 Input Image: dog2.png
⭐ Prediction: dogs
Confidence: 1.0000
Latency (end-to-end): 27.80 ms
----------------------------------------
----------------------------------------
🔍 Input Image: dog1.png
⭐ Prediction: dogs
Confidence: 0.9995
Latency (end-to-end): 23.05 ms
----------------------------------------
----------------------------------------
🔍 Input Image: cat1.png
⭐ Prediction: cats
Confidence: 1.0000
Latency (end-to-end): 15.72 ms
----------------------------------------
----------------------------------------
🔍 Input Image: cat2.png
⭐ Prediction: cats
Confidence: 0.9999
Latency (end-to-end): 21.98 ms
----------------------------------------
----------------------------------------
🔍 Input Image: cat3.png
⭐ Prediction: cats
Confidence: 0.9999
Latency (end-to-end): 19.87 ms
----------------------------------------
```

**性能指标：**
- 平均推理延迟：~26 ms（CPU）
- 大多数预测置信度 >99%
- 一个误分类样本（dog3.png），置信度较低（56%）

## 模型架构

- **基础模型：** ResNet50预训练模型（IMAGENET1K_V2）
- **冻结层：** 所有卷积层（特征提取器）
- **可训练层：** 最后的全连接层（fc）
- **输出：** 2个类别（cats, dogs）

## 数据预处理

**训练数据增强：**
- 随机裁剪缩放（224×224）
- 随机水平翻转
- ImageNet标准化

**验证/推理：**
- 调整大小至256×256
- 中心裁剪至224×224
- ImageNet标准化

## 核心特性

- 迁移学习实现高效训练
- TensorBoard实时监控训练过程
- 低延迟快速推理
- 模块化代码结构便于定制
- 保存训练权重可直接部署

## 使用示例

### 自定义图片预测

```python
from inference import load_model, predict_image

# 加载训练好的模型
model = load_model()

# 对单张图片进行预测
predicted_class, confidence = predict_image(model, 'path/to/your/image.jpg')
print(f"预测结果：{predicted_class}（置信度：{confidence:.2%}）")
```

### 修改训练参数

编辑 `train.py` 中的常量：

```python
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
```

## 未来改进方向

- [ ] 增加更多数据增强技术（旋转、颜色抖动等）
- [ ] 尝试解冻更多层进行微调
- [ ] 添加混淆矩阵可视化
- [ ] 实现模型量化以加速推理
- [ ] 构建REST API接口用于模型服务
- [ ] 探索其他架构（EfficientNet、Vision Transformer等）

## 开源协议

MIT

## 致谢

- 数据集：[laxmimerit/dog-cat-full-dataset](https://github.com/laxmimerit/dog-cat-full-dataset)
- 预训练模型：PyTorch torchvision ResNet50
- 深度学习框架：PyTorch