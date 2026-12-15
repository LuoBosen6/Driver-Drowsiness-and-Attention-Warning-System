"""用 Model A（疲劳检测）离线批量标注指定文件夹图片。

用途：模型预标注 → 人工复核修正。输出：
  <target>/labels/<同名>.txt   YOLO 格式（cls cx cy w h，归一化），无检出则为空文件
  <target>/sheet/<同名>.<ext>  画框可视化图

与线上推理保持一致：letterbox 960、conf 0.30、类别内 NMS + IoMin
（复用 src.detector 的方法本身）；但跳过 multi_person_filter —— 数据集
标注需要保留全部实例（参考原 eyes_closed 标注一图双眼两框的先例）。

用法（fatigue 环境）:
  python scripts/annotate_with_model_a.py [目标目录，默认 outputs/annotate_testA] [--limit N]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import DualModelDetector  # noqa: E402

# 类别配色（BGR）
COLORS = {
    "face": (80, 220, 60),        # 绿
    "eye_closed": (60, 60, 230),  # 红
    "mouth_open": (40, 160, 250), # 橙
    "eye_open": (250, 200, 60),   # 青蓝
    "person": (60, 220, 220),     # 黄
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_detector() -> DualModelDetector:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    det = DualModelDetector(config)
    # 只需要 Model A：把 B 指向不存在的路径，load_models 会跳过它
    det.model_a_path = ROOT / det.model_a_path if not det.model_a_path.is_absolute() else det.model_a_path
    det.model_b_path = Path("__skip_model_b__")
    ok = det.load_models()
    if not ok:
        raise SystemExit("Model A 加载失败")
    return det


def draw(img: np.ndarray, result) -> np.ndarray:
    vis = img.copy()
    line_w = max(1, round(0.002 * max(vis.shape[:2])))
    font_scale = max(0.4, 0.0008 * max(vis.shape[:2]))
    for cls_id, conf, box in zip(result.class_ids, result.scores, result.boxes):
        name = result.class_names[int(cls_id)]
        x1, y1, x2, y2 = (int(v) for v in box)
        color = COLORS.get(name, (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, line_w)
        label = f"{name} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, line_w))
        ty = y1 - base - 2 if y1 - base - 2 > th else y1 + th + base + 2
        cv2.rectangle(vis, (x1, ty - th - base), (x1 + tw + 2, ty + base), color, -1)
        cv2.putText(vis, label, (x1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (30, 30, 30), max(1, line_w), cv2.LINE_AA)
    return vis


def main() -> None:
    args = [a for a in sys.argv[1:]]
    limit = None
    if "--limit" in args:
        i = args.index("--limit")
        limit = int(args[i + 1])
        del args[i:i + 2]
    target = Path(args[0]) if args else ROOT / "outputs" / "annotate_testA"

    labels_dir = target / "labels"
    sheet_dir = target / "sheet"
    labels_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir.mkdir(parents=True, exist_ok=True)

    det = load_detector()
    classes = det.model_a_classes

    images = sorted(p for p in target.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if limit:
        images = images[:limit]
    print(f"目标: {target}  图片数: {len(images)}")
    print(f"输入尺寸: {det._input_size_a}  conf={det.conf_a}  iou={det.iou_a}")

    per_class = {c: 0 for c in classes}
    zero_det, failed = [], []
    t0 = time.perf_counter()
    for n, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        if img is None:
            failed.append(p.name)
            continue
        input_tensor = det._preprocess(img, "a")
        raw = det._safe_infer(det._session_a, {det._input_name("a"): input_tensor})
        result = det._parse_yolov8_output(
            raw, classes, det.conf_a, det.iou_a, img.shape)

        lines = []
        h, w = img.shape[:2]
        for cls_id, conf, box in zip(result.class_ids, result.scores, result.boxes):
            x1, y1, x2, y2 = (float(v) for v in box)
            cx, cy = (x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            per_class[classes[int(cls_id)]] += 1
        (labels_dir / (p.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not lines:
            zero_det.append(p.name)

        cv2.imwrite(str(sheet_dir / p.name), draw(img, result),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        if n % 200 == 0 or n == len(images):
            dt = time.perf_counter() - t0
            print(f"[{n}/{len(images)}] {dt:.1f}s  平均 {dt / n * 1000:.0f} ms/张")

    total = sum(per_class.values())
    print("\n==== 完成 ====")
    print(f"图片: {len(images)}  标注框总数: {total}")
    for c, k in per_class.items():
        print(f"  {c}: {k}")
    print(f"无检出(空标签): {len(zero_det)}  读取失败: {len(failed)}")
    if zero_det:
        print("  无检出样例:", zero_det[:10])
    if failed:
        print("  失败:", failed[:10])
    print(f"标签目录: {labels_dir}")
    print(f"可视化目录: {sheet_dir}")


if __name__ == "__main__":
    main()
