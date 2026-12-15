"""NTHU-DDD 原始帧库瘦身：dHash 感知哈希去重。

数据集由视频抽帧而来，同一会话内相邻帧高度相似（18,000 张 / 863 MB）。
本脚本按视频会话分组，会话内按帧号顺序贪心保留：与该会话已保留帧的
最小汉明距离 >= 阈值 T 才保留。drowsy / notdrowsy 两类分别二分搜索 T，
使各类各保留约 target/2 张，维持 1:1 类别均衡。

默认 dry-run 只打印报告；--execute 才真正删除（要求同级存在
NTHU-DDD.zip 兜底）。drowsy 的 labelme json 跟随同名 jpg 一起删，
绝不产生孤儿标注。

用法:
    python scripts/dedup_nthu.py             # dry-run 预览
    python scripts/dedup_nthu.py --execute   # 实际删除
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("FATIGUE_NTHU_DIR", PROJECT_DIR / "dataset" / "NTHU-DDD"))
ZIP_BACKUP = Path(os.environ.get("FATIGUE_NTHU_ZIP", ROOT.with_name("NTHU-DDD.zip")))
CLASSES = ("drowsy", "notdrowsy")
EXTS = {".jpg", ".jpeg", ".png"}
SIZE = 16  # dHash 网格 16x16，与 dup_check_a.py 一致


def dhash(p: Path) -> np.ndarray | None:
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (SIZE + 1, SIZE))
    bits = (img[:, 1:] > img[:, :-1]).flatten()
    return np.packbits(bits)


def parse_session(stem: str) -> tuple[str, int]:
    """文件名 {subject}_{glasses}_{activity}_{frame}_{label} -> (会话前缀, 帧号)。"""
    parts = stem.rsplit("_", 2)
    if len(parts) == 3 and parts[1].isdigit():
        return parts[0], int(parts[1])
    return stem, 0


def load_class(cls: str) -> dict[str, list[tuple[int, Path, np.ndarray | None]]]:
    """返回 {会话: [(帧号, 路径, dHash), ...]}，会话内按帧号升序。"""
    sessions: dict[str, list[tuple[int, Path, np.ndarray | None]]] = {}
    files = sorted((ROOT / cls).iterdir())
    for i, p in enumerate(files):
        if p.suffix.lower() not in EXTS:
            continue
        sess, frame = parse_session(p.stem)
        if i % 2000 == 0:
            print(f"  {cls}: {i}/{len(files)}")
        sessions.setdefault(sess, []).append((frame, p, dhash(p)))
    for frames in sessions.values():
        frames.sort(key=lambda t: t[0])
    return sessions


def select(sessions: dict, th: int) -> set[Path]:
    """阈值 th 下按贪心策略返回保留集合：与同会话已保留帧最小距离 >= th。"""
    kept: set[Path] = set()
    for frames in sessions.values():
        kept_hashes: list[np.ndarray] = []
        for _, p, h in frames:
            if h is None:  # 读不出的图不删
                kept.add(p)
                continue
            if not kept_hashes:
                kept_hashes.append(h)
                kept.add(p)
                continue
            mat = np.stack(kept_hashes)
            dist = np.unpackbits(np.bitwise_xor(mat, h), axis=1).sum(axis=1)
            if int(dist.min()) >= th:
                kept_hashes.append(h)
                kept.add(p)
    return kept


def count_kept(sessions: dict, th: int) -> int:
    return len(select(sessions, th))


def find_threshold(sessions: dict, target: int) -> int:
    """二分搜索阈值，使保留数最接近 target。"""
    lo, hi, best_th, best_diff = 0, 8 * SIZE * SIZE, 0, 10**9
    while lo <= hi:
        mid = (lo + hi) // 2
        n = count_kept(sessions, mid)
        print(f"    T={mid:3d} -> 保留 {n}")
        if abs(n - target) < best_diff:
            best_th, best_diff = mid, abs(n - target)
        if n > target:
            lo = mid + 1
        else:
            hi = mid - 1
    return best_th


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser(description="NTHU-DDD dHash 去重瘦身")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--target", type=int, default=4500, help="目标总张数")
    ap.add_argument("--execute", action="store_true", help="实际删除（默认 dry-run）")
    args = ap.parse_args()
    ROOT = args.root

    sessions: dict[str, dict] = {}
    total_imgs = 0
    for cls in CLASSES:
        print(f"[计算 dHash] {cls}")
        sessions[cls] = load_class(cls)
        total_imgs += sum(len(v) for v in sessions[cls].values())

    doomed: list[Path] = []
    freed = 0
    for cls in CLASSES:
        total = sum(len(v) for v in sessions[cls].values())
        target = args.target // 2
        print(f"\n[二分阈值] {cls}: 共 {total} 张, 目标 {target}")
        th = find_threshold(sessions[cls], target)
        kept = select(sessions[cls], th)
        print(f"  最终阈值 {th}, 保留 {len(kept)} / {total}")
        for sess, frames in sorted(sessions[cls].items()):
            k = sum(1 for _, p, _ in frames if p in kept)
            print(f"    {sess}: {len(frames)} -> {k}")
        for sess_frames in sessions[cls].values():
            for _, p, _ in sess_frames:
                if p not in kept:
                    doomed.append(p)
                    freed += p.stat().st_size
                    j = p.with_suffix(".json")
                    if j.exists():
                        doomed.append(j)
                        freed += j.stat().st_size

    n_img = sum(1 for p in doomed if p.suffix.lower() in EXTS)
    n_json = len(doomed) - n_img
    print(f"\n[汇总] 删除 {n_img} 张图 + {n_json} 个 json, "
          f"释放 {freed / 1024 / 1024:.0f} MB, "
          f"剩余 {total_imgs - n_img} 张图")

    if not args.execute:
        print("\n[dry-run] 未删除任何文件。加 --execute 执行删除。")
        return

    if not ZIP_BACKUP.exists():
        raise SystemExit(f"兜底压缩包不存在, 拒绝执行: {ZIP_BACKUP}")
    for p in doomed:
        p.unlink()
    print(f"\n[完成] 已删除 {len(doomed)} 个文件")


if __name__ == "__main__":
    main()
