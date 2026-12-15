"""检查模型A train 与 test 之间的重复图片。

两层检测：
1) MD5 精确重复：文件字节级完全相同（改了名也算）
2) dHash 感知哈希：重新压缩/缩放过的"看起来一样"的图（汉明距离阈值内）

输出跨集(train↔test)重复对列表。
用法: python scripts/dup_check_a.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("FATIGUE_MODEL_A_TRAIN", PROJECT_DIR / "dataset" / "model_a_train"))
EXTS = {".jpg", ".jpeg", ".png"}
SIZE = 16  # dHash 网格 16x16 = 128 bit
TH = 12    # 汉明距离阈值(128bit 下 12 约等于 9% 不同)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def dhash(p: Path) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (SIZE + 1, SIZE))
    bits = (img[:, 1:] > img[:, :-1]).flatten()
    return np.packbits(bits)


def load(split: str) -> dict:
    out = {}
    for p in sorted((ROOT / "images" / split).iterdir()):
        if p.suffix.lower() in EXTS:
            out[p.stem] = p
    return out


def main() -> None:
    train, test = load("train"), load("test")
    print(f"train: {len(train)}  test: {len(test)}")

    # 1) MD5 精确重复
    t_md5 = {md5(p): s for s, p in train.items()}
    exact = []
    for s, p in test.items():
        h = md5(p)
        if h in t_md5:
            exact.append((s, t_md5[h]))
    print(f"\n[MD5 精确重复] {len(exact)} 对")
    for a, b in exact[:20]:
        print(f"  test/{a}  <->  train/{b}")

    # 2) dHash 感知重复
    def hashes(d: dict) -> tuple[dict, list]:
        hs, stems = {}, []
        for s, p in d.items():
            h = dhash(p)
            if h is not None:
                hs[s] = h
                stems.append(s)
        return hs, stems

    th, ts = hashes(train)
    sh, ss = hashes(test)
    mat_t = np.stack([th[s] for s in ts])  # (N, 16) uint8
    mat_s = np.stack([sh[s] for s in ss])
    # 汉明距离: XOR 后按位计数, 向量化
    pairs = []
    for i, s in enumerate(ss):
        d = np.unpackbits(np.bitwise_xor(mat_s[i], mat_t), axis=1).sum(axis=1)
        for j in np.where(d <= TH)[0]:
            pairs.append((int(d[j]), s, ts[j]))
    pairs.sort()
    print(f"\n[dHash 近似重复] 阈值 {TH} bit, {len(pairs)} 对")
    for d, a, b in pairs[:30]:
        print(f"  距离{d:3d}  test/{a}  <->  train/{b}")
    if len(pairs) > 30:
        print(f"  ... 其余 {len(pairs) - 30} 对略")


if __name__ == "__main__":
    main()
