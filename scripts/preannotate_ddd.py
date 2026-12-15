"""DDD 预标注管线：Model A 自动打框 → YOLO labels + 复核图 + CSV + 入选清单。

背景（2026-10-26 拍板）：DDD 裁剪人脸图无框，用现役 Model A 预标注、人工复核后
作为 Model A 重训的阶段一语义数据。图级标签（Drowsy/NonDrowsy）一律不信任。

流程：
  1) 粗筛：对 Drowsy 用 --every 3~5 抽样跑一遍，按 shortlist_eye.txt 挑子集
  2) 终标：对挑出的子集整目录重跑（不带 --every），labels/ 进标注工具人工复核
  3) 复核完先抽检 50~100 张，再按两阶段（或 ≤20% 混入）进训练

用法:
  python scripts/preannotate_ddd.py <图片目录> <输出目录> [--conf 0.30] [--iou 0.30] [--every 1] [--no-review]

输出（<输出目录>/ 下）:
  labels/*.txt            YOLO 格式 class cx cy w h（归一化），类别序同 config
  review/*.jpg            画框复核图（--no-review 关闭）
  summary.csv             每图逐类计数 + 关键类最高置信度
  shortlist_eye.txt       含 eye_closed 候选的图片，按置信度降序（粗筛用）
  shortlist_mouth.txt     含 mouth_open 候选的图片
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import DualModelDetector  # noqa: E402

# 复核图画框配色 BGR
COLORS = {
    "face": (80, 220, 80),
    "eye_closed": (60, 60, 230),
    "eye_open": (230, 160, 40),
    "mouth_open": (40, 120, 250),
    "person": (160, 160, 160),
}

# 预标注要准不要全：裁剪脸物理上限就是 1 脸 + 每类 2 眼 + 1 嘴，超出全是低阈值
# 噪声；person 不标（裁剪图无人，v1 的 5 个 person 全是误检），直接丢弃
CAPS = {"face": 1, "eye_closed": 2, "eye_open": 2, "mouth_open": 1, "person": 0}


def load_detector(conf: float) -> DualModelDetector:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    det = DualModelDetector(config)
    det.model_a_path = ROOT / det.model_a_path if not det.model_a_path.is_absolute() else det.model_a_path
    det.model_b_path = Path("__skip_model_b__")
    if not det.load_models():
        raise SystemExit("Model A 加载失败")
    det.conf_a = conf  # 预标注求召回，门槛低于生产的 0.30，误框交人工删
    return det


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("img_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.30,
                    help="预标注 NMS 收紧到 0.30（生产 0.45），合并错位重复框")
    ap.add_argument("--every", type=int, default=1, help="抽样密度，粗筛建议 3~5")
    ap.add_argument("--no-review", action="store_true", help="跳过复核图渲染")
    args = ap.parse_args()

    lbl_dir = args.out_dir / "labels"
    rev_dir = args.out_dir / "review"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_review:
        rev_dir.mkdir(parents=True, exist_ok=True)

    det = load_detector(args.conf)
    classes = det.model_a_classes
    key_cls = {c: i for i, c in enumerate(classes)}

    images = sorted(p for p in args.img_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    images = images[::max(args.every, 1)]
    print(f"图片数: {len(images)}  conf={args.conf}")

    per_class = {c: 0 for c in classes}
    zero = 0
    rows = []
    eye_hits, mouth_hits = [], []
    t0 = time.perf_counter()

    for n, p in enumerate(images, 1):
        img = cv2.imread(str(p))
        if img is None:
            print(f"[读取失败] {p.name}")
            continue
        tensor = det._preprocess(img, "a")
        raw = det._safe_infer(det._session_a, {det._input_name("a"): tensor})
        result = det._parse_yolov8_output(raw, classes, det.conf_a, args.iou, img.shape)
        h, w = img.shape[:2]

        cand = sorted(
            ((classes[int(c)], float(s), (x1, y1, x2, y2))
             for c, s, (x1, y1, x2, y2) in
             zip(result.class_ids, result.scores, map(tuple, result.boxes))),
            key=lambda d: d[1], reverse=True)
        kept, seen = [], {}
        for name, s, box in cand:
            if seen.get(name, 0) >= CAPS.get(name, 0):
                continue
            seen[name] = seen.get(name, 0) + 1
            kept.append((name, s, box))

        counts = {c: 0 for c in classes}
        best = {c: 0.0 for c in classes}
        lines = []
        for name, s, (x1, y1, x2, y2) in kept:
            counts[name] += 1
            best[name] = max(best[name], s)
            per_class[name] += 1
            lines.append(f"{key_cls[name]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (lbl_dir / (p.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        rows.append([p.name] + [counts[c] for c in classes]
                    + [f"{best['eye_closed']:.3f}", f"{best['mouth_open']:.3f}"])
        if best["eye_closed"] > 0:
            eye_hits.append((best["eye_closed"], p.name))
        if best["mouth_open"] > 0:
            mouth_hits.append((best["mouth_open"], p.name))

        if not args.no_review:
            for name, s, (x1, y1, x2, y2) in kept:
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(img, p1, p2, COLORS.get(name, (255, 255, 255)), 2)
                cv2.putText(img, f"{name} {s:.2f}", (p1[0], max(p1[1] - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            COLORS.get(name, (255, 255, 255)), 1)
            cv2.imwrite(str(rev_dir / p.name), img)

        if not lines:
            zero += 1
        if n % 50 == 0 or n == len(images):
            print(f"[{n}/{len(images)}] {time.perf_counter() - t0:.1f}s  零检出 {zero}")

    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["file"] + classes + ["max_conf_eye_closed", "max_conf_mouth_open"])
        wr.writerows(rows)
    for fname, hits in (("shortlist_eye.txt", eye_hits), ("shortlist_mouth.txt", mouth_hits)):
        hits.sort(reverse=True)
        (args.out_dir / fname).write_text(
            "\n".join(name for _, name in hits) + ("\n" if hits else ""), encoding="utf-8")

    print("==== 完成 ====")
    for c, k in per_class.items():
        print(f"  {c}: {k}")
    print(f"零检出: {zero}  eye 候选图: {len(eye_hits)}  mouth 候选图: {len(mouth_hits)}")


if __name__ == "__main__":
    main()
