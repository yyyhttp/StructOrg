# StructOrg

基于 [MMDetection](https://github.com/open-mmlab/mmdetection) 3.3.0 的**类器官显微图像目标检测框架**，面向显微成像场景下类器官结构的自动定位与识别，提供从数据准备、模型训练、评估到推理的完整流程。

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-orange)](https://pytorch.org/)
[![MMCV](https://img.shields.io/badge/MMCV-2.x-green)](https://github.com/open-mmlab/mmcv)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](LICENSE)

## 简介

StructOrg 在 OpenMMLab MMDetection 工具箱基础上构建，采用配置化、模块化的设计，可便捷切换不同检测算法与骨干网络，适用于类器官等显微图像中目标结构的检测任务。项目继承 MMDetection 的全部能力，包括数十种主流检测模型、丰富的数据增强策略以及标准化的训练评估流程。

> 当前仓库基于 MMDetection 3.3.0 搭建，自定义数据集与模型配置可在后续开发中按下文流程接入。

## 主要特性

- **模型丰富**：内置 Faster R-CNN、Cascade R-CNN、RetinaNet、FCOS、DINO、RTMDet 等数十种检测算法，可通过配置文件直接切换。
- **配置驱动**：模型、数据、训练策略均以 Python 配置文件定义，无需修改核心代码即可完成实验调整。
- **数据增强**：支持 Mosaic、MixUp、多尺度训练、Albumentations 等多种增强策略，适配显微图像特点。
- **标准流程**：训练、测试、推理、模型转换均有现成脚本，支持 CPU / 单卡 / 多卡运行。

## 安装

### 环境要求

- Python 3.8+
- PyTorch 1.8+（建议根据本机 CUDA 版本安装，参见 [PyTorch 官网](https://pytorch.org/get-started/locally/)）
- MMEngine 0.7.1 ~ 1.0.0
- MMCV 2.0.0rc4 ~ 2.2.0

### 安装步骤

```bash
# 1. 创建并激活虚拟环境
conda create -n structorg python=3.9 -y
conda activate structorg

# 2. 安装 PyTorch（以 CUDA 11.8 为例，CPU 环境请改用 CPU 版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. 安装 MMEngine 与 MMCV
pip install mmengine
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

# 4. 安装本项目（可编辑模式）
pip install -v -e .
```

> MMCV 的预编译包链接需与本机 CUDA、PyTorch 版本对应，其他版本请查阅 [MMCV 安装文档](https://mmcv.readthedocs.io/zh-cn/latest/get_started/installation.html)。

## 数据准备

项目采用 **COCO 格式**标注。`data/` 目录已在 `.gitignore` 中忽略，数据不会被提交到仓库。推荐目录结构如下：

```text
data/
├── train/
│   ├── xxx.jpg
│   └── ...
├── val/
│   ├── xxx.jpg
│   └── ...
└── annotations/
    ├── instances_train.json
    └── instances_val.json
```

可使用 LabelMe、X-AnyLabeling 等工具完成标注，再通过转换脚本生成 COCO 格式的 JSON 文件。接入自定义数据集时，在配置文件中通过 `metainfo=dict(classes=...)` 指定类别，或参考 MMDetection [自定义数据集文档](https://mmdetection.readthedocs.io/zh-cn/latest/user_guides/dataset_prepare.html)注册新的数据集类。

## 训练

训练前先复制并修改配置文件，将数据路径、类别数（`num_classes`）等调整为实际值。

```bash
# 单卡 / CPU 训练
python tools/train.py configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py

# 多卡训练（以 4 卡为例，Windows / Linux 均可使用 torchrun）
torchrun --nproc_per_node=4 tools/train.py configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py
```

常用参数：

- `--work-dir`：指定日志与权重的输出目录，默认位于 `work_dirs/` 下。
- `--cfg-options`：在命令行临时覆盖配置项，例如 `--cfg-options train_dataloader.batch_size=2`。
- `--resume`：从最近一次检查点自动恢复训练。

## 测试与评估

```bash
# 评估 bbox 检测精度（AP 等指标）
python tools/test.py configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
    work_dirs/faster-rcnn_r50_fpn_1x_coco/epoch_12.pth \
    --eval bbox
```

## 推理演示

```bash
# 单张图像推理并可视化结果
python demo/image_demo.py demo/demo.jpg \
    configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
    --weights work_dirs/faster-rcnn_r50_fpn_1x_coco/epoch_12.pth
```

## 目录结构

```text
StructOrg/
├── configs/        # 各算法的配置文件
├── data/           # 数据集（已忽略，不入库）
├── demo/           # 推理演示脚本与示例资源
├── docker/         # Docker 部署文件
├── docs/           # 文档资源
├── mmdet/          # 检测框架核心代码（模型、数据、评估等）
├── projects/       # 前沿算法与自定义项目
├── requirements/   # 依赖清单
├── tests/          # 单元测试
├── tools/          # 训练、测试、模型转换等工具脚本
└── setup.py        # 项目安装脚本
```

## 致谢

本项目基于 [OpenMMLab MMDetection](https://github.com/open-mmlab/mmdetection) 构建，感谢 OpenMMLab 团队的开源贡献。

## 许可证

本项目沿用 [Apache License 2.0](LICENSE)。
