"""模型 A 重训数据准备：生成「排除操作⑤多数类翻转副本」的训练清单与前后对比统计。

依据《训练注意事项.md》2026-10-07 操作⑤的回退方案（用户 2026-10-29 拍板）：
- 保留弱类定向副本（含 mouth_open 图 ×3 _augF/_augH/_augB + 仅 eye_closed 图 ×1 _augF）
- 保留负样本翻转副本（误报防线既有投入）
- 排除操作⑤为多数类（face/eye_open/person-only）生成的 4003 张 _augF 翻转副本中的
  非 neg 部分（其中 363 张 neg_ 副本保留）
- 不动磁盘本体，仅产出清单（train_include.txt 供 ultralytics data.yaml 的 train 字段引用，
  排除清单留档备查）

manifest 边界依据台账：行 1~5326 为操作⑤之前的批次，行 5327~13332 为操作⑤
（4003 对 × 图片+标签 = 8006 行）。操作⑥移入 val/test 的 40 对 neg 副本因已不在
images/train 目录，扫描时自然跳过。

用法：
    python scripts/retrain_prep_build_list.py [--dataset <model_A 目录>] [--out <输出目录>]

产出（默认 outputs/retrain_prep/）：
    train_include.txt          训练用图片相对路径清单（ultralytics txt 格式）
    exclude_op5_majority.txt   被排除的操作⑤多数类副本（留档）
    stats_before_after.md      排除前后类别/框数对比与完整性自检结果
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
# manifest 中操作⑤之前的行数（台账口径：5326 行处截断）
PRE_OP5_MANIFEST_LINES = 5326


def is_image(name: str) -> bool:
    return Path(name).suffix.lower() in IMG_EXTS


def is_negative(stem: str) -> bool:
    """负样本命名纪律：全部带 neg_ 前缀（台账红线）。"""
    return stem.startswith("neg_")


def parse_label(path: Path) -> Counter:
    """解析 YOLO 标签，返回各类框数（空文件=负样本，返回空 Counter）。"""
    c: Counter = Counter()
    if not path.exists():
        return c
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cls = int(line.split()[0])
        c[cls] += 1
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(Path(__file__).resolve().parent.parent / "dataset" / "model_A"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs" / "retrain_prep"))
    args = ap.parse_args()

    root = Path(args.dataset)
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. 解析 manifest，取操作⑤批次的图片名 ----
    manifest = root / "train_aug_manifest.txt"
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 13332, f"manifest 行数 {len(lines)} ≠ 13332，台账口径已变，先复核再跑"
    op5_lines = lines[PRE_OP5_MANIFEST_LINES:]
    assert all("_augF" in l for l in op5_lines), "操作⑤批次含非 _augF 行，边界假设失效"
    op5_img_names = {os.path.basename(l) for l in op5_lines if is_image(l)}
    op5_neg = {n for n in op5_img_names if is_negative(Path(n).stem)}
    op5_majority = op5_img_names - op5_neg

    # ---- 2. 扫描 images/train，划分包含/排除 ----
    all_imgs = sorted(p.name for p in img_dir.iterdir() if is_image(p.name))
    include, excluded, missing_lbl = [], [], []
    for name in all_imgs:
        stem = Path(name).stem
        lbl = lbl_dir / f"{stem}.txt"
        if name in op5_majority:
            excluded.append(name)
            continue
        if not lbl.exists():
            missing_lbl.append(name)  # 有图无标=毒数据（台账红线），记录但不含入清单
            continue
        include.append(name)

    # ---- 3. 统计前后对比 ----
    def stats(names: list[str]) -> tuple[Counter, int]:
        c: Counter = Counter()
        neg = 0
        for n in names:
            if is_negative(Path(n).stem):
                neg += 1
            c += parse_label(lbl_dir / f"{Path(n).stem}.txt")
        return c, neg

    cnt_all, neg_all = stats(all_imgs)
    cnt_inc, neg_inc = stats(include)
    cnt_exc, _ = stats(excluded)

    def fmt(cnt: Counter) -> str:
        return " / ".join(f"{CLASS_NAMES[i]} {cnt.get(i, 0)}" for i in range(5))

    total_all = sum(cnt_all.values())
    total_inc = sum(cnt_inc.values())

    # ---- 4. 写产出文件 ----
    inc_list = out_dir / "train_include.txt"
    inc_list.write_text("\n".join(f"images/train/{n}" for n in include) + "\n", encoding="utf-8")
    exc_list = out_dir / "exclude_op5_majority.txt"
    exc_list.write_text("\n".join(f"images/train/{n}" for n in excluded) + "\n", encoding="utf-8")

    report = f"""# 模型 A 重训数据清单统计（2026-10-29 生成）

## 排除前后对比

| 口径 | 图数 | 框数 | 失衡(mouth_open:eye_open) | 负样本 |
|---|---|---|---|---|
| 排除前（全 train） | {len(all_imgs)} | {total_all} | 1:{cnt_all.get(3, 1) / max(cnt_all.get(2, 1), 1):.2f} | {neg_all} |
| 排除后（重训采用） | {len(include)} | {total_inc} | 1:{cnt_inc.get(3, 1) / max(cnt_inc.get(2, 1), 1):.2f} | {neg_inc} |
| 排除部分 | {len(excluded)} | {sum(cnt_exc.values())} | — | — |

## 排除后逐类框数（含副本口径）

| 类别 | 框数 |
|---|---|
""" + "\n".join(f"| {CLASS_NAMES[i]} | {cnt_inc.get(i, 0)} |" for i in range(5)) + f"""

## 自检结果

- manifest 13332 行 ✓，操作⑤批次 {len(op5_lines)} 行全为 _augF ✓
- 操作⑤多数类排除 {len(op5_majority)} 张（neg 副本保留 {len(op5_neg)} 张）
- 有图无标（未含入清单，须人工复核）：{len(missing_lbl)}{"（" + ", ".join(missing_lbl[:5]) + "…）" if missing_lbl else ""}
- 清单文件：train_include.txt（{len(include)} 行）/ exclude_op5_majority.txt（{len(excluded)} 行）
"""
    (out_dir / "stats_before_after.md").write_text(report, encoding="utf-8")

    print(report)
    if missing_lbl:
        print("⚠ 存在有图无标文件，先人工复核再开训", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
