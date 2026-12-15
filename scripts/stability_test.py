"""长时稳定性测试（W4 交付，对应国赛"系统稳定性"10 分项）。

无 GUI 挂机长跑：摄像头持续推理，定时记录 FPS / 进程内存 / GPU 显存 /
状态分布 / 异常。结束时输出 CSV 日志 + 汇总报告。

用法：
    python scripts/stability_test.py --duration 3600   # 1 小时（默认）
    python scripts/stability_test.py --duration 120    # 2 分钟快速验证
"""
import argparse
import csv
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import psutil

from src.config import load_config, validate_config
from src.detector import DualModelDetector
from src.preprocess import SceneAdaptPreprocessor
from src.temporal_engine import TemporalReasoningEngine, TemporalConfig
from src.geometry_verifier import GeometryVerifier, GeometryConfig
from src.fps_meter import FPSMeter
from src.platform_utils import safe_imwrite


def parse_args():
    p = argparse.ArgumentParser(description="长时稳定性测试")
    p.add_argument("--duration", type=float, default=3600.0, help="测试时长（秒）")
    p.add_argument("--interval", type=float, default=5.0, help="记录间隔（秒）")
    return p.parse_args()


def gpu_mem_mb(cached={"t": 0.0, "v": -1.0}) -> float:
    """nvidia-smi 查询本进程 GPU 显存（MB），失败/不可用返回 -1。

    注意：Windows WDDM 驱动模式下 nvidia-smi 通常列不出进程级显存
    （实测返回 -1），此列仅供参考；Linux/其他模式可用。
    结果缓存 30 秒，避免子进程调用拖慢主循环。
    """
    now = time.time()
    if now - cached["t"] < 30.0:
        return cached["v"]
    cached["t"] = now
    try:
        pid = os.getpid()
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == str(pid):
                cached["v"] = float(parts[1])
                return cached["v"]
    except Exception:
        pass
    cached["v"] = -1.0
    return cached["v"]


def main() -> int:
    args = parse_args()
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / f"stability_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "log.csv"

    import cv2
    import numpy as np

    config = load_config("config.yaml")
    validate_config(config)

    print(f"[STAB] 稳定性测试启动: 时长 {args.duration/60:.0f} 分钟, "
          f"记录间隔 {args.interval:.0f}s")
    print(f"[STAB] 日志目录: {out_dir}")

    # ---- 组件初始化（真实推理，无 GUI）----
    cap = cv2.VideoCapture(config["camera"]["device_id"], cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # 缓冲与 pipeline._configure_camera 保持一致（2026-09-28 实测教训：本脚本
    # 原独立硬编码 bufsize=1，单缓冲使采集与推理串行化，长跑 FPS 只有 ~9.2，
    # 而 GUI（bufsize=4 + read-drain）采集/推理重叠可到 ~15fps——口径不一致
    # 会让稳定性报告的 FPS 列失真）
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])
    cap.set(cv2.CAP_PROP_FPS, config["camera"]["fps"])
    assert cap.isOpened(), "摄像头打开失败"

    detector = DualModelDetector(config)
    assert detector.load_models(), "模型加载失败"
    detector.warmup(3)
    pre = SceneAdaptPreprocessor(config)
    temporal = TemporalReasoningEngine(TemporalConfig.from_config(config))
    geometry = GeometryVerifier(GeometryConfig.from_config(config))
    fps_meter = FPSMeter()

    proc = psutil.Process(os.getpid())
    state_counter = Counter()
    errors = []
    rss_first = proc.memory_info().rss / 1e6
    gpu_first = gpu_mem_mb()
    bright_min, bright_max = 999.0, 0.0

    t_start = time.time()
    last_record = 0.0
    frame_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "fps", "rss_mb", "gpu_mb", "brightness",
                         "state", "error_count"])
        try:
            while True:
                now = time.time()
                elapsed = now - t_start
                if elapsed >= args.duration:
                    break

                # read-drain 取最新帧（与 pipeline 一致）
                frame = None
                for _ in range(5):
                    t0 = time.perf_counter()
                    ret, img = cap.read()
                    dt = time.perf_counter() - t0
                    if not ret or img is None:
                        break
                    frame = img
                    if dt > 0.015:
                        break
                if frame is None:
                    errors.append(f"{elapsed:.0f}s: 取帧失败")
                    time.sleep(0.5)
                    continue

                try:
                    import cv2 as _cv2
                    gray = _cv2.cvtColor(frame, _cv2.COLOR_BGR2GRAY)
                    brightness = float(gray.mean())
                    processed = pre.preprocess(frame)
                    result = detector.detect_frame(processed, run_model_b=True)
                    geo_flags = geometry.verify(result, frame.shape, frame_step=1)
                    confs = result.get_scores()
                    state = temporal.update(
                        is_eye_closed=confs.get("eye_closed", 0) > 0.35,
                        is_mouth_open=confs.get("mouth_open", 0) > 0.35,
                        is_phone=(confs.get("phone", 0) > 0.20
                                  and geo_flags.get("phone", False)),
                        is_cigarette=(confs.get("cigarette", 0) > 0.20
                                      and geo_flags.get("cigarette", False)),
                        timestamp=now, fps=fps_meter.fps)
                    state_counter[state.name] += 1
                    bright_min = min(bright_min, brightness)
                    bright_max = max(bright_max, brightness)
                except Exception as e:
                    brightness = -1.0
                    errors.append(f"{elapsed:.0f}s: {type(e).__name__}: {e}")
                    traceback.print_exc()

                fps_meter.tick()
                frame_count += 1

                if now - last_record >= args.interval:
                    last_record = now
                    writer.writerow([
                        f"{elapsed:.1f}", f"{fps_meter.fps:.2f}",
                        f"{proc.memory_info().rss / 1e6:.1f}",
                        f"{gpu_mem_mb():.0f}", f"{brightness:.0f}",
                        temporal.state.name, len(errors)])
                    f.flush()

        except KeyboardInterrupt:
            print("[STAB] 用户中断")
        finally:
            cap.release()

    # ---- 汇总报告 ----
    elapsed = time.time() - t_start
    rss_last = proc.memory_info().rss / 1e6
    gpu_last = gpu_mem_mb()
    report = [
        "=" * 60,
        "长时稳定性测试报告",
        f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"实际运行: {elapsed/60:.1f} 分钟 ({frame_count} 帧推理)",
        f"平均 FPS: {frame_count / max(elapsed, 1):.2f}",
        f"内存 RSS: 起始 {rss_first:.0f}MB → 结束 {rss_last:.0f}MB "
        f"(增长 {rss_last - rss_first:+.0f}MB)",
        f"GPU 显存: 起始 {gpu_first:.0f}MB → 结束 {gpu_last:.0f}MB",
        f"状态分布: {dict(state_counter)}",
        f"画面亮度范围: {bright_min:.0f} ~ {bright_max:.0f}"
        f"（<60 走暗光增强分支，帧率会显著下降——答辩现场务必保证光照）",
        f"异常数: {len(errors)}",
    ]
    if errors:
        report.append("异常明细（前 10 条）:")
        report.extend(f"  - {e}" for e in errors[:10])
    verdict = "PASS" if not errors and (rss_last - rss_first) < 500 else \
              "FAIL（有异常或内存增长超限）"
    report.append(f"结论: {verdict}")
    report_text = "\n".join(report)
    (out_dir / "report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"[STAB] 报告与日志: {out_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
