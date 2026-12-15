"""算法耗时基准：复现评审文档中引用的关键数字（暗光链路 / 滤波算子 / 自编码器）。

为什么需要这个脚本（2026-09-13 复测教训）：
    同一操作的耗时在**跨进程**测量里可差 4 倍——实测同一 NLM 调用，
    受环境扰动的一次进程里是 872ms，受控进程里是 220ms。原因之一是
    OpenCV 默认按机器核数开线程（本机 24 线程），耗时随机器负载漂移。
    评审中曾据一次不可复现的测量把 bilateral 方案误判为"不够用"。
    因此本脚本：① 强制固定 cv2.setNumThreads()；② 走真实生产代码路径，
    不用裸算子估算；③ 同一进程内做 A/B 对比。

用法（在项目根目录运行）：
    python scripts/bench_algo_timings.py                 # 默认 8 线程
    python scripts/bench_algo_timings.py --threads 1     # 单线程（最坏情况参考）
    python scripts/bench_algo_timings.py --threads 0     # 0 = 不限制 = 生产默认（噪声大）

输出分组：
    [1] 暗光/明亮链路    SceneAdaptPreprocessor.preprocess() —— 决定暗光帧率
    [2] 滤波算子拆解     NLM / bilateral / CLAHE —— 定位 [1] 的大头
    [3] 每帧小计算       灰度转换 / resize —— 微优化批次收益
    [4] INNO-2 自编码器  compute_anomaly_score() 完整路径（含裁剪+前向+EMA）

关于合成帧：NLM 的耗时与图像内容基本无关（实测灰度 std 0.0→85.3 时
耗时 220.0→224.9ms，波动 <2%），故用合成暗光帧测算是可接受的近似；
但**检出率**类结论必须用实拍素材，不能靠合成帧。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 项目根目录引导（保证从任意工作目录运行都能 import src 与读取 config.yaml）
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 合成帧尺寸与真实采集一致；暗光帧灰度均值 ≈44.5，落在 config 的暗光档（30~60）
FRAME_HW = (1080, 1920)
DARK_RANGE = (20, 70)
BRIGHT_RANGE = (90, 170)


def _bench(fn, repeats: int) -> tuple[float, float]:
    """返回 (min_ms, median_ms)。先预热一次排除首次分配开销。"""
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[0], samples[len(samples) // 2]


def _fmt(min_ms: float, med_ms: float) -> str:
    """统一输出格式，附带换算的帧率上限。"""
    cap = 1000.0 / min_ms if min_ms > 0 else float("inf")
    return f"min={min_ms:7.1f} ms  median={med_ms:7.1f} ms  → 上限 {cap:6.1f} fps"


def _section(title: str) -> None:
    print(f"\n--- {title} ---")


def main() -> int:
    parser = argparse.ArgumentParser(description="算法耗时基准（固定线程，可复跑）")
    parser.add_argument("--threads", type=int, default=8,
                        help="cv2 线程数；0 = 不限制（生产默认 24，噪声大）")
    parser.add_argument("--repeats", type=int, default=3,
                        help="每项重复次数（取 min 与 median）")
    args = parser.parse_args()

    cv2.setNumThreads(args.threads)

    import yaml
    from src.preprocess import SceneAdaptPreprocessor

    cfg = yaml.safe_load((_ROOT / "config.yaml").read_text(encoding="utf-8"))

    dark = np.random.randint(*DARK_RANGE, (*FRAME_HW, 3), dtype=np.uint8)
    bright = np.random.randint(*BRIGHT_RANGE, (*FRAME_HW, 3), dtype=np.uint8)
    dark_small = cv2.resize(dark, (640, 360), interpolation=cv2.INTER_AREA)

    print("=" * 68)
    print("算法耗时基准")
    print(f"  cv2 {cv2.__version__} | 线程数 = {args.threads} | 重复 {args.repeats} 次")
    print(f"  暗光帧灰度均值 = {cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY).mean():.1f}"
          f"  |  明亮帧 = {cv2.cvtColor(bright, cv2.COLOR_BGR2GRAY).mean():.1f}")
    print("=" * 68)

    pp = SceneAdaptPreprocessor(cfg)

    # ---- [1] 真实生产路径：决定暗光/明亮帧率 ----
    _section("[1] preprocess() 真实生产路径（评审 §2.4 / §4.1 引用）")
    for label, frame in (("明亮帧", bright), ("暗光帧", dark)):
        print(f"  {label} preprocess() : {_fmt(*_bench(lambda f=frame: pp.preprocess(f), args.repeats))}")
    print(f"  暗光帧 blur_score()  : {_fmt(*_bench(lambda: pp.blur_score(dark), args.repeats))}")

    # ---- [2] 滤波算子拆解：定位 [1] 的大头 ----
    _section("[2] 滤波算子拆解 @640x360（评审 §4.1 争议点）")
    nlm = lambda h: (lambda: cv2.fastNlMeansDenoisingColored(dark_small, None, h, h, 7, 21))
    print(f"  NLM h=2（暗光档）   : {_fmt(*_bench(nlm(2), args.repeats))}")
    print(f"  NLM h=5（极暗档）   : {_fmt(*_bench(nlm(5), args.repeats))}")
    for d, sigma in ((5, 30), (7, 50), (9, 75)):
        print(f"  bilateral d={d} σ={sigma:<2d}     : "
              f"{_fmt(*_bench(lambda d=d, s=sigma: cv2.bilateralFilter(dark_small, d, s, s), args.repeats))}")

    # [2b] 1-1 工作分辨率（960×540，与 Model A letterbox 输入同宽）
    dark_960 = cv2.resize(dark, (960, 540), interpolation=cv2.INTER_AREA)
    print(f"  bilateral @960x540 d=5 σ=30 : "
          f"{_fmt(*_bench(lambda: cv2.bilateralFilter(dark_960, 5, 30, 30), args.repeats))}")
    print(f"  bilateral @960x540 d=7 σ=50 : "
          f"{_fmt(*_bench(lambda: cv2.bilateralFilter(dark_960, 7, 50, 50), args.repeats))}")

    def _clahe_only_full() -> np.ndarray:
        """去降噪路线的全链路：缩到 640 → CLAHE → 放回原尺寸。"""
        s = cv2.resize(dark, (640, 360), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        c = cv2.createCLAHE(clipLimit=cfg["preprocessing"]["clahe_clip_dark"], tileGridSize=(8, 8))
        out = cv2.cvtColor(cv2.merge([c.apply(l), a, b]), cv2.COLOR_LAB2BGR)
        return cv2.resize(out, (FRAME_HW[1], FRAME_HW[0]), interpolation=cv2.INTER_LINEAR)

    print(f"  CLAHE-only 全链路   : {_fmt(*_bench(_clahe_only_full, args.repeats))}")

    # ---- [3] 微优化批次收益核实 ----
    _section("[3] 每帧小计算（评审 §2.5 / §4.3 微优化批次）")
    print(f"  cvtColor 1080p 灰度 : {_fmt(*_bench(lambda: cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY), args.repeats))}")
    print(f"  resize 640->1080p   : "
          f"{_fmt(*_bench(lambda: cv2.resize(dark_small, (FRAME_HW[1], FRAME_HW[0]),
                                            interpolation=cv2.INTER_LINEAR), args.repeats))}")

    # ---- [4] INNO-2 自编码器完整路径 ----
    _section("[4] INNO-2 compute_anomaly_score() 完整路径（评审 §4.2）")
    try:
        from src.baseline import BaselineCalibrator

        cal = BaselineCalibrator(cfg)
        if not cal.is_calibrated or cal._model is None:
            print("  [跳过] 基线未校准（models/baseline/ 缺 autoencoder.pth 或 stats.npy）")
        else:
            face = (800, 300, 1100, 600)
            mn, md = _bench(lambda: cal.compute_anomaly_score(bright, face), max(args.repeats, 10))
            print(f"  设备 = {cal._device}")
            print(f"  完整路径（裁剪+resize+前向+EMA）: {_fmt(mn, md)}")

        # P0-1 的算术复核：与图像无关，只取决于 stats.npy（务必用解析值，勿用合成帧！）
        # 合成随机帧不是人脸，AE 重建误差必然极大 → 异常分会被截顶到 1.0，
        # 用它验证 0.609 只会得出误导性的"1.0000"。
        if cal._stats is not None:
            mean, std = cal._stats["mean"], cal._stats["std"]
            thr = mean + cal.anomaly_std_multiplier * std
            a_norm = mean / thr
            print("\n  --- P0-1 算术复核（解析值，源自 stats.npy，与图像无关）---")
            print(f"  mean={mean:.4e}  std={std:.4e}  CV={std / mean:.3f}")
            print(f"  threshold = mean + {cal.anomaly_std_multiplier}σ = {thr:.4e}")
            print(f"  正常帧异常分 = mean/threshold = {a_norm:.4f}   ← 应为 0.609 而非 0")
            print(f"  perclos=0 时融合分上限 = {0.6 * a_norm:.3f}（anomaly 截顶 1.0 时为 0.600）"
                  f" → {'低于' if 0.6 * a_norm < 0.65 else '高于'} warn=0.65，故 perclos=0 时 WARNING/DANGER 均不可达")
            print(f"  独立触发 WARNING 的可行域边界：perclos≥0.0625 且 mse≥{thr / mean:.2f}×均值"
                  f"（此时 anomaly=1.0 截顶处）")
    except Exception as exc:  # 缺依赖/缺模型时不阻断其余测量
        print(f"  [跳过] {type(exc).__name__}: {exc}")

    print("\n注意：**亚 5ms 量级的数字落在本机测量噪声底之内**，不能用于决策。")
    print("     实测例：同一 1080p 灰度 cvtColor，不同进程下测得 0.3ms 与 1.8ms。")
    print("     微优化批次（§2.5/§4.3）应改为在运行中的 App 内 profile，而非靠微基准。")
    print("提示：跨进程比对同一操作可能差数倍，引用数字请注明线程数与测量进程。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
