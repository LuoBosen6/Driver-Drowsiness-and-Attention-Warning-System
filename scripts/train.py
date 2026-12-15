#!/usr/bin/env python3
"""
训练脚本（精简重写版）

用于训练 YOLO11m Model A（疲劳检测）和 Model B（行为检测），
并导出 ONNX 模型供推理使用。

预训练权重：yolo11m.pt（ultralytics 自动下载）——与线上部署模型同族；
线上为 FP16 导出（models/Model_A|Model_B/*_fp16.onnx，各 ~20.1M 参数），
如需同款 FP16，导出后跑 scripts/convert_fp16.py。

用法:
    python scripts/train.py --model a --data data.yaml
    python scripts/train.py --model b --data data.yaml
"""

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def train_model_a(data_yaml: str, epochs: int = 50, img_size: int = 960) -> str:
    """训练 Model A：疲劳检测（face/eye_closed/mouth_open/eye_open/person）。

    Args:
        data_yaml: 数据集配置 YAML 路径。
        epochs: 训练轮数。
        img_size: 输入图像尺寸。

    Returns:
        导出的 ONNX 模型路径。
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics>=8.2.0")
        sys.exit(1)

    model = YOLO("yolo11m.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=8,
        device="cuda" if _cuda_available() else "cpu",
        verbose=True,
    )
    onnx_path = model.export(format="onnx", opset=12, simplify=True)
    print(f"Model A ONNX 导出: {onnx_path}")
    return onnx_path


def train_model_b(data_yaml: str, epochs: int = 50, img_size: int = 640) -> str:
    """训练 Model B：行为检测（phone/cigarette）。

    Args:
        data_yaml: 数据集配置 YAML 路径。
        epochs: 训练轮数。
        img_size: 输入图像尺寸。

    Returns:
        导出的 ONNX 模型路径。
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("请安装 ultralytics: pip install ultralytics>=8.2.0")
        sys.exit(1)

    model = YOLO("yolo11m.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=8,
        device="cuda" if _cuda_available() else "cpu",
        verbose=True,
    )
    onnx_path = model.export(format="onnx", opset=12, simplify=True)
    print(f"Model B ONNX 导出: {onnx_path}")
    return onnx_path


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def main():
    parser = argparse.ArgumentParser(description="YOLO11m 训练脚本（Model A/B + ONNX 导出）")
    parser.add_argument(
        "--model", choices=["a", "b"], required=True,
        help="训练哪个模型: a=疲劳检测, b=行为检测"
    )
    parser.add_argument(
        "--data", required=True, help="数据集 YAML 配置路径"
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="训练轮数"
    )
    parser.add_argument(
        "--img-size", type=int, default=None,
        help="输入图像尺寸（默认: a=960, b=640）"
    )
    args = parser.parse_args()

    if args.model == "a":
        img_size = args.img_size or 960
        train_model_a(args.data, epochs=args.epochs, img_size=img_size)
    else:
        img_size = args.img_size or 640
        train_model_b(args.data, epochs=args.epochs, img_size=img_size)


if __name__ == "__main__":
    main()
