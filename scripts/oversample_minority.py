"""模型A训练集定向类别补偿：mouth_open 过采样 ×3、eye_closed(非mouth_open) ×1。

对含 mouth_open 的训练图生成 3 个增强副本：
  _augF 水平翻转(标签同步 cx->1-cx)
  _augH HSV色彩抖动(标签不变)
  _augB 水平运动模糊+压暗(模拟行车拍摄, 标签不变)
仅含 eye_closed 的图生成 1 个翻转副本。
生成清单写入 train_aug_manifest.txt 便于整体撤销。
用法: python scripts/oversample_minority.py [--rollback]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("FATIGUE_MODEL_A_TRAIN", PROJECT_DIR / "dataset" / "model_a_train"))
MANIFEST = ROOT / "train_aug_manifest.txt"
MOUTH_OPEN, EYE_CLOSED = 2, 1


def flip_img_label(img, lines):
    img = cv2.flip(img, 1)
    out = []
    for ln in lines:
        p = ln.split()
        p[1] = f"{1 - float(p[1]):.6f}"
        out.append(" ".join(p))
    return img, out


def hsv_aug(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = np.clip(hsv[:, :, 0] * 1.15 + 4, 0, 179)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.82, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def blur_aug(img):
    k = np.zeros((1, 15), np.float32)
    k[0, :] = 1 / 15
    out = cv2.filter2D(img, -1, k)
    return np.clip(out.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)


def classes_of(lbl: Path) -> set:
    if not lbl.exists() or lbl.stat().st_size == 0:
        return set()
    with open(lbl, encoding="utf-8") as f:
        return {int(t.split()[0]) for t in f if t.strip()}


def main() -> None:
    if "--rollback" in sys.argv:
        n = 0
        if MANIFEST.exists():
            for rel in MANIFEST.read_text().splitlines():
                p = ROOT / rel
                if p.exists():
                    p.unlink()
                    n += 1
            MANIFEST.unlink()
        print(f"撤销: 删除增强文件 {n} 个")
        return

    img_dir, lbl_dir = ROOT / "images" / "train", ROOT / "labels" / "train"
    made = []
    n_m, n_e = 0, 0
    for lbl in sorted(lbl_dir.glob("*.txt")):
        cls = classes_of(lbl)
        stem = lbl.stem
        has_m, has_e = MOUTH_OPEN in cls, EYE_CLOSED in cls
        if not has_m and not has_e:
            continue
        img_path = next((img_dir / f"{stem}{e}" for e in (".jpg", ".jpeg", ".png")
                         if (img_dir / f"{stem}{e}").exists()), None)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        with open(lbl, encoding="utf-8") as f:
            lines = [t.strip() for t in f if t.strip()]

        jobs = []
        if has_m:
            jobs += [("_augF", flip_img_label), ("_augH", hsv_aug), ("_augB", blur_aug)]
            n_m += 1
        elif has_e:
            jobs += [("_augF", flip_img_label)]
            n_e += 1

        for suffix, fn in jobs:
            out_img = img_dir / f"{stem}{suffix}.jpg"
            out_lbl = lbl_dir / f"{stem}{suffix}.txt"
            if out_img.exists() or out_lbl.exists():
                continue
            if fn is flip_img_label:
                aug_img, aug_lines = fn(img, lines)
            else:
                aug_img, aug_lines = fn(img), lines
            cv2.imwrite(str(out_img), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out_lbl.write_text("\n".join(aug_lines) + ("\n" if aug_lines else ""), encoding="utf-8")
            made += [f"images/train/{out_img.name}", f"labels/train/{out_lbl.name}"]

    MANIFEST.write_text("\n".join(made) + ("\n" if made else ""), encoding="utf-8")
    print(f"处理: 含mouth_open图片 {n_m} 张(×3副本)  仅eye_closed图片 {n_e} 张(×1副本)")
    print(f"生成文件: {len(made)} 个  清单: {MANIFEST}")
    print(f"train 图片: {len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.jpeg'))) + len(list(img_dir.glob('*.png')))}")


if __name__ == "__main__":
    main()
