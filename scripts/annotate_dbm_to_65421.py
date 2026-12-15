"""把 model_b_train 中全部 dbm_* 图片复制到 65421 并用 Model A 预标注。

输出：65421/images/（图片副本） + 65421/labels/（Model A YOLO 标注）。
不修改 model_b_train 原数据；无 sheet 可视化（如需另跑 annotate_with_model_a.py）。
推理与线上同参：letterbox 960、conf 0.30、iou 0.45，跳过多人过滤保留全部实例。
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import DualModelDetector  # noqa: E402
from scripts.annotate_with_model_a import COLORS, draw  # noqa: E402

# 路径可通过环境变量覆盖，默认按项目根目录相对定位
SRC = Path(os.environ.get("FATIGUE_MODEL_B_TRAIN", ROOT / "dataset" / "model_b_train"))
DST = Path(os.environ.get("FATIGUE_ANNOTATED_OUT", ROOT / "outputs" / "65421"))


def load_detector() -> DualModelDetector:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    det = DualModelDetector(config)
    det.model_a_path = ROOT / det.model_a_path if not det.model_a_path.is_absolute() else det.model_a_path
    det.model_b_path = Path("__skip_model_b__")
    if not det.load_models():
        raise SystemExit("Model A 加载失败")
    return det


def main() -> None:
    img_dst = DST / "images"
    lbl_dst = DST / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    det = load_detector()
    classes = det.model_a_classes

    files = []
    for split in ("train", "val", "test"):
        files += sorted(p for p in (SRC / "images" / split).iterdir()
                        if p.name.startswith("dbm") and p.is_file())
    print(f"dbm 图片总数: {len(files)}")

    per_class = {c: 0 for c in classes}
    zero_det = 0
    skipped = 0
    t0 = time.perf_counter()
    for n, p in enumerate(files, 1):
        out_img = img_dst / p.name
        out_lbl = lbl_dst / (p.stem + ".txt")
        if out_img.exists() and out_lbl.exists():
            skipped += 1
            continue  # 断点续跑：已处理过就跳过
        img = cv2.imread(str(p))
        if img is None:
            print(f"[读取失败] {p}")
            continue
        input_tensor = det._preprocess(img, "a")
        raw = det._safe_infer(det._session_a, {det._input_name("a"): input_tensor})
        result = det._parse_yolov8_output(raw, classes, det.conf_a, det.iou_a, img.shape)

        lines = []
        h, w = img.shape[:2]
        for cls_id, conf, box in zip(result.class_ids, result.scores, result.boxes):
            x1, y1, x2, y2 = (float(v) for v in box)
            lines.append(f"{int(cls_id)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            per_class[classes[int(cls_id)]] += 1
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        shutil.copy2(p, out_img)
        if not lines:
            zero_det += 1

        if n % 500 == 0 or n == len(files):
            dt = time.perf_counter() - t0
            done = n - skipped
            rate = dt / done * 1000 if done else 0
            print(f"[{n}/{len(files)}] {dt:.0f}s  平均 {rate:.0f} ms/张  零检出 {zero_det}")

    print("\n==== 完成 ====")
    print(f"处理 {len(files) - skipped} 张，跳过(已存在) {skipped} 张，零检出 {zero_det} 张")
    for c, k in per_class.items():
        print(f"  {c}: {k}")
    print(f"输出: {DST}")


if __name__ == "__main__":
    main()
