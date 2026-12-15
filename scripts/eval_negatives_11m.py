# -*- coding: utf-8 -*-
"""负样本误检评估：用 Model_A (yolo11m) 扫指定文件夹，统计误检率。"""
import json
import os
import sys
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 路径可通过环境变量覆盖；默认使用仓库内相对位置
MODEL = Path(os.environ.get("FATIGUE_MODEL_A_PT", PROJECT_ROOT / "models" / "Model_A" / "ma_yolo11m.pt"))
NEG_DIR = Path(os.environ.get("FATIGUE_NEG_DIR", PROJECT_ROOT / "dataset" / "negatives"))
CONF = 0.30  # 与 config.yaml 生产阈值一致
IOU = 0.45

def run(model_path: str, tag: str):
    model = YOLO(model_path)
    results = model.predict(
        source=NEG_DIR, conf=CONF, iou=IOU, stream=True,
        verbose=False, device=0, imgsz=640,
    )
    n_imgs = 0
    fp_imgs = 0
    total_boxes = 0
    per_class = {}
    confs = []
    worst = (0.0, None, None)  # conf, class, file
    for r in results:
        n_imgs += 1
        boxes = r.boxes
        names = model.names
        if len(boxes) == 0:
            continue
        fp_imgs += 1
        for b in boxes:
            cls_name = names[int(b.cls)]
            c = float(b.conf)
            total_boxes += 1
            per_class[cls_name] = per_class.get(cls_name, 0) + 1
            confs.append(c)
            if c > worst[0]:
                worst = (c, cls_name, Path(r.path).name)
    print(f"\n===== [{tag}] 负样本误检结果 =====")
    print(f"模型: {model_path}")
    print(f"阈值: conf>={CONF}, iou={IOU}, imgsz=640")
    print(f"图片总数: {n_imgs}")
    print(f"出现误检的图片数: {fp_imgs} ({fp_imgs / max(n_imgs, 1) * 100:.1f}%)")
    print(f"误检框总数: {total_boxes}")
    print(f"类别分布: {json.dumps(per_class, ensure_ascii=False)}")
    if confs:
        confs.sort()
        print(
            f"置信度: max={max(confs):.3f}, mean={sum(confs)/len(confs):.3f}, "
            f"median={confs[len(confs)//2]:.3f}"
        )
        print(f"最高置信度误检: {worst[2]} -> {worst[1]} @ {worst[0]:.3f}")
    return total_boxes, fp_imgs, n_imgs

if __name__ == "__main__":
    run(str(MODEL), MODEL.name)
