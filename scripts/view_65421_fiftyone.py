"""用 FiftyOne 查看 65421（Model A 预标注的 dbm 数据）。

首次运行把 YOLO 标注导入持久化数据集 dbm_model_a_65421（约 1-2 分钟），
之后启动 FiftyOne App：http://localhost:5151
用法（fatigue 环境）: python scripts/view_65421_fiftyone.py [--rebuild]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import fiftyone as fo

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FATIGUE_ANNOTATED_OUT", ROOT / "outputs" / "65421"))
NAME = "dbm_model_a_65421"
CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
PORT = 5151


def build_dataset() -> fo.Dataset:
    img_dir = DATA / "images"
    lbl_dir = DATA / "labels"
    images = sorted(img_dir.iterdir())
    dataset = fo.Dataset(NAME)
    dataset.persistent = True

    batch, total_boxes = [], 0
    for i, p in enumerate(images, 1):
        sample = fo.Sample(filepath=str(p), split="dbm")
        detections = []
        lbl = lbl_dir / (p.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, w, h = (float(v) for v in parts)
                # YOLO 中心点坐标 -> FiftyOne 左上角坐标
                detections.append(fo.Detection(
                    label=CLASSES[int(c)],
                    bounding_box=[cx - w / 2, cy - h / 2, w, h],
                ))
        total_boxes += len(detections)
        sample["ground_truth"] = fo.Detections(detections=detections)
        batch.append(sample)
        if len(batch) >= 1000:
            dataset.add_samples(batch)
            batch = []
            print(f"  已导入 {i}/{len(images)}")
    if batch:
        dataset.add_samples(batch)
    print(f"导入完成: {len(images)} 张图, {total_boxes} 个框")
    return dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="删除旧数据集重建")
    args = ap.parse_args()

    n_images = len(list((DATA / "images").iterdir()))
    existing = [d for d in fo.list_datasets() if d == NAME]
    if existing:
        ds = fo.load_dataset(NAME)
        if args.rebuild or ds.count() != n_images:
            ds.delete()
            print(f"重建数据集 {NAME}（图片 {n_images} 张）")
            ds = build_dataset()
        else:
            print(f"复用已导入数据集 {NAME}（{ds.count()} 张）")
    else:
        print(f"首次导入: {n_images} 张图")
        ds = build_dataset()

    print(f"启动 FiftyOne App: http://localhost:{PORT}")
    session = fo.launch_app(ds, address="127.0.0.1", port=PORT)
    session.wait()


if __name__ == "__main__":
    main()
