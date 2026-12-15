"""模型 A 重训 v3：A 性能版 / B 曲线版 双对照（2026-10-30，用户拍板 Fatigue 弃用、数据定稿）。

数据：fv_ 两批（20 全新人）+ 原图 + 弱类/负样本副本，排除 op⑤ 多数类翻转
      → train 13086 图 / 52519 框（清单 outputs/retrain_prep_v3/train_include.txt）
两版均 **COCO 冷启动**（数据量已够冷启；冷启动才有完整学习爬升曲线，用户明确要求）。

| 版本 | epochs | mosaic | mixup | weight_decay | 其余 |
|---|---|---|---|---|---|
| A 性能版 | 60 | 1.0 | 0 | 0.0005 | patience15/ls0.05/close_mosaic10 |
| B 曲线版 | 40 | 0.7 | 0.15 | 0.0015 | 同上；接受峰值小降换全程干净曲线 |

红线不变：flipud=0 / degrees=0 / fliplr=0.5 / scale=0.3 / imgsz=960 / cos_lr / seed=0 /
deterministic / batch=16。训练只用 val（914 冻结）选优；test 仅 --final-test。

用法（服务器，fatigue/venv 均可，需 ultralytics）：
    python3 train_model_a_v3.py --version a   # A 性能版
    python3 train_model_a_v3.py --version b   # B 曲线版
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", choices=["a", "b"], required=True)
    ap.add_argument("--data", default="/workspace/model_A/data.yaml")
    ap.add_argument("--pretrain", default="/workspace/pretrain/yolo11m.pt", help="COCO 官方权重（冷启动）")
    ap.add_argument("--project", default="/workspace/runs/model_a")
    ap.add_argument("--final-test", action="store_true")
    return ap.parse_args()


def check_dataset(data_yaml: str, expect_train: int = 13086) -> None:
    import yaml
    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(d["path"])
    lines = [l.strip() for l in (root / d["train"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    missing = [l for l in lines if not (root / l).exists()]
    print(f"[自检] train 清单 {len(lines)} 行（预期 {expect_train}）；缺失 {len(missing)}")
    if len(lines) != expect_train or missing:
        raise SystemExit(f"[自检失败] 数据不完整，禁止开训。示例缺失: {missing[:5]}")


def report(tag: str, model_path: str, data: str) -> None:
    m = YOLO(model_path)
    r = m.val(data=data, split="val", imgsz=960, verbose=False)
    print(f"RESULT {tag} all mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f}")
    for i, n in r.names.items():
        print(f"RESULT {tag} {n} mAP50={r.box.ap50[i]:.4f} mAP50-95={r.box.ap[i]:.4f}")


def main() -> None:
    args = parse_args()
    check_dataset(args.data)

    common = dict(
        data=args.data,
        cos_lr=True,
        lr0=0.01,
        lrf=0.01,
        label_smoothing=0.05,
        close_mosaic=10,
        imgsz=960,
        batch=16,
        workers=0,          # featurize pod 上 workers>0 在 ep1→val 边界挂死（20:14 起 3.5h 零写入），单线程加载保命
        cache=True,
        device=0,
        amp=True,
        seed=0,
        deterministic=True,
        exist_ok=True,
        flipud=0,
        degrees=0,
        fliplr=0.5,
        scale=0.3,
        translate=0.1,
        plots=True,
        project=args.project,
    )
    if args.version == "a":
        cfg = dict(common, epochs=60, patience=15, mosaic=1.0, mixup=0.0,
                   weight_decay=0.0005, name="y11m_s960_v3a")
    else:
        cfg = dict(common, epochs=40, patience=15, mosaic=0.7, mixup=0.15,
                   weight_decay=0.0015, name="y11m_s960_v3b")

    model = YOLO(args.pretrain)
    model.train(**cfg)

    best = str(Path(args.project) / cfg["name"] / "weights" / "best.pt")
    report(cfg["name"], best, args.data)

    if args.final_test:
        m = YOLO(best)
        r = m.val(data=args.data, split="test", imgsz=960, verbose=False)
        print(f"RESULT {cfg['name']} TEST all mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f}")


if __name__ == "__main__":
    main()
