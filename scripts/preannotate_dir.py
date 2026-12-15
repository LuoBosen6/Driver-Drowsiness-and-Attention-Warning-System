"""用 Model A 给指定文件夹的图片做预标注（原地写入 labels/）。

用法: python scripts/preannotate_dir.py <图片目录> <标注输出目录>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import DualModelDetector  # noqa: E402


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
    img_dir = Path(sys.argv[1])
    lbl_dir = Path(sys.argv[2])
    lbl_dir.mkdir(parents=True, exist_ok=True)

    det = load_detector()
    classes = det.model_a_classes
    images = sorted(p for p in img_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"图片数: {len(images)}")

    per_class = {c: 0 for c in classes}
    zero = 0
    t0 = time.perf_counter()
    for n, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        if img is None:
            print(f"[读取失败] {p.name}")
            continue
        tensor = det._preprocess(img, "a")
        raw = det._safe_infer(det._session_a, {det._input_name("a"): tensor})
        result = det._parse_yolov8_output(raw, classes, det.conf_a, det.iou_a, img.shape)
        h, w = img.shape[:2]
        lines = [f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                 f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for c, _, (x1, y1, x2, y2) in
                 zip(result.class_ids, result.scores, map(tuple, result.boxes))]
        for line in lines:
            per_class[classes[int(line.split()[0])]] += 1
        (lbl_dir / (p.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not lines:
            zero += 1
        if n % 25 == 0 or n == len(images):
            print(f"[{n}/{len(images)}] {(time.perf_counter() - t0):.1f}s  零检出 {zero}")

    print("==== 完成 ====")
    for c, k in per_class.items():
        print(f"  {c}: {k}")
    print(f"零检出: {zero}")


if __name__ == "__main__":
    main()
