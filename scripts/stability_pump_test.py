"""泵化架构长时稳定性测试（2026-10-01 新增，GUI 等价路径）。

与 stability_test.py 的区别：那个脚本**自带摄像头直读循环**，不经
DetectionPipeline——帧泵（_CameraPump，2026-09-30）不在其测试路径上。
本脚本驱动与 GUI 完全一致的链路：pipeline.start()（开源+泵+后台模型加载）
→ wait_models_ready → enable_detection → 循环 tick()，无渲染。

验证目标：
- 泵线程 + 主线程互斥（cap_lock）长时间无死锁/无异常
- 帧泵供给下 tick 持续出帧、FPS 稳定、内存无泄漏
- 状态机在有动作时正常升降级

用法：
    python scripts/stability_pump_test.py --duration 3600   # 1 小时
    python scripts/stability_pump_test.py --duration 60     # 快速冒烟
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
from src.pipeline import DetectionPipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="泵化架构长时稳定性（GUI 等价路径）")
    ap.add_argument("--duration", type=float, default=3600.0, help="测试时长（秒）")
    ap.add_argument("--interval", type=float, default=5.0, help="记录间隔（秒）")
    args = ap.parse_args()

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / f"stability_pump_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "log.csv"

    config = load_config("config.yaml")
    validate_config(config)

    print(f"[PUMP-STAB] 泵化稳定性启动: 时长 {args.duration/60:.0f} 分钟")
    print(f"[PUMP-STAB] 日志目录: {out_dir}")

    pipeline = DetectionPipeline(config)
    pipeline.on_frame = lambda *a, **k: None  # 无 GUI，吞掉帧回调
    pipeline.start()
    if not pipeline.wait_models_ready(timeout=120):
        print("[PUMP-STAB] 模型加载失败:", pipeline.startup_error)
        pipeline.stop()
        return 1
    if not pipeline.enable_detection():
        print("[PUMP-STAB] enable_detection 失败")
        pipeline.stop()
        return 1
    print(f"[PUMP-STAB] 模型就绪，泵存活={pipeline._pump.is_alive() if pipeline._pump else False}，进入检测")

    proc = psutil.Process(os.getpid())
    state_counter: Counter = Counter()
    errors = []
    none_ticks = 0
    rss_first = proc.memory_info().rss / 1e6
    frame_count = 0
    t_start = time.time()
    last_record = 0.0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "fps", "rss_mb", "state", "none_ticks",
                         "frame_count", "error_count"])
        try:
            while True:
                elapsed = time.time() - t_start
                if elapsed >= args.duration:
                    break
                try:
                    result = pipeline.tick()
                    if result is None:
                        none_ticks += 1
                    else:
                        frame_count += 1
                        _, state, _ = result
                        state_counter[state.name] += 1
                except Exception as e:
                    errors.append(f"{elapsed:.0f}s: {type(e).__name__}: {e}")
                    traceback.print_exc()
                # 与 GUI 检测态的 1ms 紧凑调度同节奏
                time.sleep(0.001)

                if time.time() - last_record >= args.interval:
                    last_record = time.time()
                    writer.writerow([
                        f"{elapsed:.1f}", f"{pipeline.fps_meter.fps:.2f}",
                        f"{proc.memory_info().rss / 1e6:.1f}",
                        pipeline._current_state.name,
                        none_ticks, frame_count, len(errors)])
                    f.flush()
        except KeyboardInterrupt:
            print("[PUMP-STAB] 用户中断")
        finally:
            pipeline.stop()

    # ---- 汇总（口径与 stability_test 一致） ----
    elapsed = time.time() - t_start
    rss_last = proc.memory_info().rss / 1e6
    pump_alive_after = pipeline._pump is not None  # stop() 后应已置 None
    report = [
        "=" * 60,
        "泵化架构（GUI 等价路径）长时稳定性报告",
        f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"实际运行: {elapsed/60:.1f} 分钟 (tick 出帧 {frame_count}, None 返回 {none_ticks})",
        f"平均 FPS(无渲染): {frame_count / max(elapsed, 1):.2f}",
        f"内存 RSS: 起始 {rss_first:.0f}MB → 结束 {rss_last:.0f}MB "
        f"(增长 {rss_last - rss_first:+.0f}MB)",
        f"状态分布: {dict(state_counter)}",
        f"泵已随 stop() 释放: {not pump_alive_after}",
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
    print(f"[PUMP-STAB] 报告与日志: {out_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
