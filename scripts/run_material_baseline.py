"""素材基线采集脚本：修前/修后对比的唯一口径。

用法:
    python scripts/run_material_baseline.py <video_path> --tag 修前

以生产管线（DetectionPipeline.run()）逐帧处理视频，采集每帧指标并汇总为 JSON，
输出到 outputs/baseline_runs/<tag>_<时间戳>/baseline.json。

仅在内存中覆盖 alarm.muted / physical_io.enabled（避免跑基线时出声、驱动继电器），
不改 config.yaml、不影响任何检测行为——修前修后必须用同一套本脚本采集。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)  # 与 run.py 一致：模型/输出相对路径从项目根解析

import cv2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="素材基线采集（修前/修后对比口径）")
    ap.add_argument("video", help="视频文件路径")
    ap.add_argument("--tag", default="baseline", help="标签（修前/修后）")
    ap.add_argument("--config", default="config.yaml", help="配置文件路径")
    ap.add_argument("--realtime", action="store_true",
                    help="按视频标称帧率限速回放（时间窗语义与真实驾驶一致；"
                         "修前修后状态分布对比必须同用此口径）")
    args = ap.parse_args()

    from src.config import load_config, validate_config
    from src.pipeline import DetectionPipeline

    config = load_config(args.config)
    validate_config(config)
    # 仅内存覆盖：不出声、不动继电器（不触碰任何算法行为）
    config["alarm"]["muted"] = True
    config["physical_io"]["enabled"] = False

    probe = cv2.VideoCapture(args.video)
    total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    probe.release()
    if total_frames <= 0:
        print(f"[BASELINE] 无法读取视频帧数: {args.video}")
        return 1

    pipeline = DetectionPipeline(config, video_source=args.video)
    records: list[dict] = []
    state_timeline: list[dict] = []
    alarm_level_frames: Counter = Counter()
    stop_flag = {"stopped": False}

    def on_frame(frame, result, state, metrics) -> None:
        if args.realtime:
            # 按标称帧率限速：第 i 帧应在 i/vid_fps 时刻处理完，不足则等待
            target = len(records) / vid_fps
            behind = target - (time.time() - t0)
            if behind > 0:
                time.sleep(behind)
        g = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
        counts: Counter = Counter()
        if result is not None:
            names = result.class_names
            for cid in result.class_ids:
                name = names[int(cid)] if 0 <= int(cid) < len(names) else "?"
                counts[name] += 1
        records.append({
            "i": len(records),
            "brightness": round(float(g.mean()), 1),
            "fps": round(float(metrics.get("fps", 0.0)), 2),
            "state": state.name if hasattr(state, "name") else str(state),
            "perclos": round(float(metrics.get("perclos", 0.0)), 4),
            "blink": round(float(metrics.get("blink_rate", 0.0)), 2),
            "anomaly": round(float(metrics.get("anomaly_score", 0.0)), 4),
            "blurred": bool(metrics.get("blurred", False)),
            "blur_score": float(metrics.get("blur_score", 0.0)),
            "inference_ms": round(float(metrics.get("inference_ms", 0.0)), 2),
            "counts": dict(counts),
        })
        if len(records) >= total_frames and not stop_flag["stopped"]:
            # 视频文件模式管线会循环回放——跑完一遍即停
            stop_flag["stopped"] = True
            pipeline.stop()

    def on_state_change(old, new) -> None:
        state_timeline.append({
            "t": round(time.time(), 2),
            "old": old.name if hasattr(old, "name") else str(old),
            "new": new.name if hasattr(new, "name") else str(new),
        })

    def on_alarm(level) -> None:
        name = level.name if hasattr(level, "name") else str(level)
        alarm_level_frames[name] += 1

    pipeline.on_frame = on_frame
    pipeline.on_state_change = on_state_change
    pipeline.on_alarm = on_alarm

    print(f"[BASELINE] 标签={args.tag} 视频={args.video} 总帧数={total_frames}")
    t0 = time.time()
    pipeline.run()
    wall_sec = time.time() - t0

    if not records:
        print("[BASELINE] 未采集到任何帧（管线启动失败？）")
        return 1

    # ---- 汇总 ----
    clear = [r for r in records if not r["blurred"]]
    n, n_blur = len(records), len(records) - len(clear)
    dark_rate = sum(1 for r in records if r["brightness"] < 60) / n

    def hit_rate(cls: str) -> float:
        if not clear:
            return 0.0
        return sum(1 for r in clear if r["counts"].get(cls, 0) > 0) / len(clear)

    fps_series = [r["fps"] for r in records[10:]] or [0.0]
    anomalies = [r["anomaly"] for r in records if r["anomaly"] > 0]
    state_frames: Counter = Counter(r["state"] for r in records)
    inno2_watch = {
        "frames_anomaly_gt0": len(anomalies),
        "mean_anomaly": round(sum(anomalies) / len(anomalies), 4) if anomalies else 0.0,
        "max_anomaly": round(max(anomalies), 4) if anomalies else 0.0,
        # 候选"融合独立升级"帧：有异常分、PERCLOS 低、但状态被抬到 WARNING 以上
        "frames_lifted_state_low_perclos": sum(
            1 for r in records
            if r["anomaly"] > 0 and r["perclos"] < 0.25
            and r["state"] in ("WARNING", "DANGER", "CRITICAL")
        ),
    }

    summary = {
        "tag": args.tag,
        "video": str(Path(args.video).resolve()),
        "wall_sec": round(wall_sec, 1),
        "device": pipeline.detector.device_type,
        "input_size_a": pipeline.detector.input_size_a,
        "input_size_b": pipeline.detector.input_size_b,
        "frames_total": n,
        "frames_blurred": n_blur,
        "dark_branch_rate": round(dark_rate, 3),
        "throughput_fps_mean": round(sum(fps_series) / len(fps_series), 2),
        "throughput_fps_median": round(sorted(fps_series)[len(fps_series) // 2], 2),
        "class_hit_rate_clear_frames": {
            cls: round(hit_rate(cls), 4)
            for cls in ("face", "person", "eye_closed", "eye_open", "mouth_open", "phone", "cigarette")
        },
        "eye_closed_double_box_rate": round(
            sum(1 for r in clear if r["counts"].get("eye_closed", 0) >= 2) / max(len(clear), 1), 4
        ),
        "state_frames": dict(state_frames),
        "state_transitions": state_timeline,
        "alarm_level_frames": dict(alarm_level_frames),  # 状态帧计数（声音已静音）
        "inno2_watch": inno2_watch,
    }

    out_dir = Path("outputs/baseline_runs") / f"{args.tag}_{time.strftime('%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline.json").write_text(
        json.dumps({"summary": summary, "frames": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[BASELINE] 完成: {n} 帧 / {wall_sec:.1f}s 墙钟, 吞吐 {summary['throughput_fps_mean']} fps")
    print(f"[BASELINE] 暗光分支触发率 {dark_rate*100:.0f}%, 模糊帧 {n_blur}, 设备 {summary['device']}")
    print(f"[BASELINE] 检出率(清晰帧): {json.dumps(summary['class_hit_rate_clear_frames'], ensure_ascii=False)}")
    print(f"[BASELINE] 状态分布: {json.dumps(summary['state_frames'], ensure_ascii=False)}")
    print(f"[BASELINE] INNO-2 观测: {json.dumps(inno2_watch, ensure_ascii=False)}")
    print(f"[BASELINE] 明细已写入 {out_dir / 'baseline.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
