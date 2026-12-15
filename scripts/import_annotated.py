"""把外部标注数据导入 model_a_train 的 train 集（自动化整理）。

功能：源文件夹（含 images/ 与 labels/ 子目录）中，只挑出**非 0KB** 的
标注文件，配对图片、校验格式与重名后，移动到
dataset/model_a_train/{images,labels}/<split>/（可用环境变量 FATIGUE_MODEL_A_TRAIN 覆盖）。
0KB 空标注对应的图片一律不动，留在源目录等人工标注。

安全设计：默认 dry-run 只预览，确认无误后加 --go 真正执行。

用法（fatigue 环境）:
  python scripts/import_annotated.py <源目录>            # 预览
  python scripts/import_annotated.py <源目录> --go       # 执行移动
源目录两种写法均可：
  .../daqdad                （自动向下找 dataset/images）
  .../daqdad/dataset        （直接含 images/）
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
TARGET_ROOT = Path(os.environ.get("FATIGUE_MODEL_A_TRAIN", PROJECT_DIR / "dataset" / "model_a_train"))
CLASSES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def locate_dataset(src: Path) -> tuple[Path, Path] | None:
    """定位 images/ 与 labels/ 目录；支持传父目录自动下钻一层。"""
    for base in (src, *(d for d in src.iterdir() if d.is_dir())) if src.is_dir() else ():
        if (base / "images").is_dir() and (base / "labels").is_dir():
            return base / "images", base / "labels"
    return None


def find_pair(img_dir: Path, stem: str) -> Path | None:
    for e in IMG_EXTS:
        p = img_dir / f"{stem}{e}"
        if p.exists():
            return p
    return None


def validate_label(path: Path) -> tuple[bool, str]:
    """YOLO 格式校验：每行 5 值、类别 0-4、坐标范围合法。"""
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                return False, f"第{ln}行有{len(parts)}个值"
            try:
                c, x, y, w, h = (float(v) for v in parts)
            except ValueError:
                return False, f"第{ln}行含非数字"
            if not (0 <= c < len(CLASSES)):
                return False, f"第{ln}行类别越界: {int(c)}"
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                return False, f"第{ln}行坐标越界"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="源数据目录（含 images/ labels/，或其父目录）")
    ap.add_argument("--go", action="store_true", help="真正执行移动（缺省仅预览）")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"],
                    help="导入到目标哪个 split（默认 train）")
    args = ap.parse_args()

    src = Path(args.src)
    loc = locate_dataset(src)
    if not loc:
        sys.exit(f"[错误] 在 {src} 下找不到 images/ 与 labels/ 子目录")
    img_dir, lbl_dir = loc
    dst_img = TARGET_ROOT / "images" / args.split
    dst_lbl = TARGET_ROOT / "labels" / args.split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    # 1) 挑非 0KB 标注
    labels = sorted(p for p in lbl_dir.glob("*.txt") if p.stat().st_size > 0)
    print(f"源目录: {img_dir.parent}")
    print(f"标注总数: {len(list(lbl_dir.glob('*.txt')))}  非0KB(待导入): {len(labels)}")

    per_class = {c: 0 for c in CLASSES}
    pairs, problems = [], []
    for lbl in labels:
        img = find_pair(img_dir, lbl.stem)
        if img is None:
            problems.append(f"[缺图] {lbl.name}")
            continue
        ok, msg = validate_label(lbl)
        if not ok:
            problems.append(f"[格式] {lbl.name}: {msg}")
            continue
        if (dst_img / img.name).exists() or (dst_lbl / lbl.name).exists():
            problems.append(f"[重名] {img.name} 目标已存在，跳过")
            continue
        with open(lbl, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    per_class[CLASSES[int(parts[0])]] += 1
        pairs.append((img, lbl))

    if problems:
        print(f"\n!! 发现 {len(problems)} 个问题（均不导入）:")
        for p in problems[:20]:
            print("  " + p)
        if len(problems) > 20:
            print(f"  ... 其余 {len(problems) - 20} 条略")

    print(f"\n可安全导入: {len(pairs)} 对，共 {sum(per_class.values())} 个框")
    for c, k in per_class.items():
        print(f"  {c}: {k}")
    if not pairs:
        print("没有可导入的数据。")
        return

    if not args.go:
        print(f"\n[预览模式] 未做任何改动。确认后追加 --go 执行移动。")
        for img, lbl in pairs[:5]:
            print(f"  将移动: {img.name} + {lbl.name}")
        return

    mi = ml = 0
    for img, lbl in pairs:
        img.rename(dst_img / img.name)
        lbl.rename(dst_lbl / lbl.name)
        mi += 1
        ml += 1

    # 复核
    n_img = len(list((TARGET_ROOT / "images" / args.split).iterdir()))
    n_lbl = len(list((TARGET_ROOT / "labels" / args.split).iterdir()))
    print(f"\n==== 已移动 images={mi} labels={ml} ====")
    print(f"目标 {args.split}: images={n_img} labels={n_lbl}"
          + ("  ✓ 配对一致" if n_img == n_lbl else "  ✗ 数量不一致，请检查！"))
    remain = len(list(lbl_dir.glob("*.txt")))
    print(f"源目录剩余: images={len(list(img_dir.iterdir()))} labels={remain}（应为空标注）")


if __name__ == "__main__":
    main()
