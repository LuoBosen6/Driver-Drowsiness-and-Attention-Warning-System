"""模型 A 重训前置：t1_/t2_ 自拍帧（10-16 操作⑧导入）与 val/test 的同源近重复扫描。

依据《训练注意事项.md》操作⑧的要求：「重训前建议对 t1_/t2_ 批次做一次与 val/test
的同源近重复扫描（延续评估集干净纪律）」。

方法（延续 10-07 泄漏清理的视觉口径并适配跨尺寸）：
- 全部图统一 imdecode（中文路径安全）→ 灰度 64×64 → 归一化 MAD（平均绝对差）
- 辅以 64 位 dHash 汉明距离做粗筛参考
- 判级：MAD < 15 强嫌疑（同源）；15~25 待人工复核；只报告不清除（删除/移动须用户确认）

用法：
    python scripts/retrain_leak_scan.py [--dataset <model_A 目录>] [--out <输出目录>]

产出：outputs/retrain_prep/leak_scan_t1t2.csv（按 MAD 升序）+ 控制台摘要
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png"}
SIZE = 64  # 归一化比较尺寸
STRONG, REVIEW = 15.0, 25.0


def load_gray64(path: Path) -> np.ndarray | None:
    """imdecode 读图（中文路径安全）→ 灰度 64×64 float32。失败返回 None。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)


def dhash64(g64: np.ndarray) -> int:
    """在 64×64 灰度上取 8×8 相邻差 dHash（比较 9×9 降采样）。"""
    small = cv2.resize(g64.astype(np.uint8), (9, 9), interpolation=cv2.INTER_AREA)
    h = 0
    for r in range(8):
        for c in range(8):
            h = (h << 1) | int(small[r, c] > small[r, c + 1])
    return h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(Path(__file__).resolve().parent.parent / "dataset" / "model_A"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs" / "retrain_prep"))
    args = ap.parse_args()

    root = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def list_imgs(d: Path) -> list[Path]:
        return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)

    queries = [p for p in list_imgs(root / "images" / "train")
               if Path(p).stem.startswith(("t1_", "t2_"))]
    targets = {**{"val": list_imgs(root / "images" / "val")},
               **{"test": list_imgs(root / "images" / "test")}}
    print(f"查询集 t1_/t2_ {len(queries)} 张；目标 val {len(targets['val'])} + test {len(targets['test'])}")

    q_vec, q_hash, q_ok = [], [], []
    for p in queries:
        g = load_gray64(p)
        if g is None:
            print(f"⚠ 无法解码(查询): {p.name}")
            continue
        q_vec.append(g)
        q_hash.append(dhash64(g))
        q_ok.append(p.name)
    Q = np.stack(q_vec)  # (n, 64, 64)

    rows = []
    for split, paths in targets.items():
        for p in paths:
            g = load_gray64(p)
            if g is None:
                print(f"⚠ 无法解码({split}): {p.name}")
                continue
            mad = np.abs(Q - g).mean(axis=(1, 2))  # 对全部查询并行
            j = int(np.argmin(mad))
            dh = bin(q_hash[j] ^ dhash64(g)).count("1")
            rows.append((mad[j], q_ok[j], split, p.name, dh))

    rows.sort(key=lambda r: r[0])
    with open(out_dir / "leak_scan_t1t2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["MAD", "t帧", "split", "对侧文件", "dHash汉明距"])
        w.writerows(rows)

    strong = [r for r in rows if r[0] < STRONG]
    review = [r for r in rows if STRONG <= r[0] < REVIEW]
    print(f"\n扫描完成：{len(rows)} 对比较（{len(queries)} 查询 × val/test 最相似对）")
    print(f"强嫌疑 MAD<{STRONG}: {len(strong)} 对；待复核 {STRONG}~{REVIEW}: {len(review)} 对")
    for r in rows[:10]:
        print(f"  MAD={r[0]:6.2f} hash={r[4]:2d}  {r[1]}  vs  {r[2]}/{r[3]}")
    return 1 if strong else 0


if __name__ == "__main__":
    sys.exit(main())
