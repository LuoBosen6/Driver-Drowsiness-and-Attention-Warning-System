"""模型 A 重训脚本 v2（在云服务器上运行；2026-10-29 配方，用户拍板）。

相对 2026-10-07 首训（args.yaml）的 5 处改动 + 1 处初始化变更：
  1. epochs  100 → 60        （首训 best 在 ep25，后 39 轮过拟合白烧）
  2. patience 40 → 15        （同上；注意 outputs/retrain_pat15 教训：那次从 last.pt
     热启动+旧数据，val 基本持平且 eye_closed 0.367→0.330——本次从 best.pt 启动
     且数据已重平衡，不可照搬其配置）
  3. label_smoothing 0 → 0.05（对症 val/cls_loss 于 ep26 后 +42% 的过拟合信号）
  4. close_mosaic 15 → 10    （台账 §三-4 建议）
  5. lr0 0.01 → 0.005        （配合 best.pt 热启动）
  初始化：官方 COCO yolo11m.pt → 本次部署 best.pt（同架构迁移；台账 §三-5）

红线（不得改动）：flipud=0 / degrees=0 / fliplr=0.5 / scale=0.3 / imgsz=960 /
mosaic=1.0 / cos_lr / seed=0 / deterministic=True / batch=16

评估纪律：训练与选优只用 val（914 冻结版）；test 仅 --final-test 时碰一次。

用法（服务器）：
    python3 train_model_a_retrain.py --data /workspace/model_A/data.yaml \
        --init /workspace/pretrain/best.pt --name y11m_s960_v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/workspace/model_A/data.yaml")
    ap.add_argument("--init", default="/workspace/pretrain/best.pt",
                    help="热启动权重（本次部署的 best.pt，不是 last.pt）")
    ap.add_argument("--project", default="/workspace/runs/model_a")
    ap.add_argument("--name", default="y11m_s960_v2")
    ap.add_argument("--final-test", action="store_true",
                    help="定版时才加：训练后顺带在 test 上跑一次最终验收")
    return ap.parse_args()


def check_dataset(data_yaml: str) -> None:
    """开训前自检：清单行数与 class 数（防数据集装错——上次 zip 就是截断的）。"""
    import yaml  # ultralytics 依赖里自带

    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(d["path"])
    inc = root / d["train"]
    lines = [l.strip() for l in inc.read_text(encoding="utf-8").splitlines() if l.strip()]
    missing = [l for l in lines if not (root / l.replace("images/train/", "images/train/")).exists()
               and not Path(l).exists()]
    print(f"[自检] train 清单 {len(lines)} 行（预期 8557）；缺失 {len(missing)}")
    if len(lines) != 8557 or missing:
        raise SystemExit(f"[自检失败] 数据不完整，禁止开训。示例缺失: {missing[:5]}")
    print(f"[自检] val={d['val']} test={d['test']} nc={d['nc']} names={d['names']}")


def main() -> None:
    args = parse_args()
    check_dataset(args.data)

    model = YOLO(args.init)
    model.train(
        data=args.data,
        epochs=60,
        patience=15,
        cos_lr=True,
        lr0=0.005,
        lrf=0.01,
        label_smoothing=0.05,
        close_mosaic=10,
        imgsz=960,
        batch=16,
        workers=8,
        cache=True,          # 32G 内存充裕；若 OOM 改 False
        device=0,
        amp=True,
        seed=0,
        deterministic=True,
        # ---- 增广红线 ----
        flipud=0,
        degrees=0,
        fliplr=0.5,
        scale=0.3,
        translate=0.1,
        mosaic=1.0,
        # ---- 工程项 ----
        plots=True,
        project=args.project,
        name=args.name,
    )

    # val 收尾（产出 RESULT 行，口径与本地 local_val.log 一致，便于对比）
    m = YOLO(str(Path(args.project) / args.name / "weights" / "best.pt"))
    r = m.val(data=args.data, split="val", imgsz=960, verbose=False)
    names = r.names
    print(f"RESULT {args.name} all mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f}")
    for i, n in names.items():
        print(f"RESULT {args.name} {n} mAP50={r.box.ap50[i]:.4f} mAP50-95={r.box.ap[i]:.4f}")

    if args.final_test:
        r = m.val(data=args.data, split="test", imgsz=960, verbose=False)
        print(f"RESULT {args.name} TEST all mAP50={r.box.map50:.4f} mAP50-95={r.box.map:.4f}")


if __name__ == "__main__":
    main()
