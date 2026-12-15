"""实时链路诊断 v3：带预览窗口 + 原始置信度 + 亮度记录 + 样图保存。

用法（在摄像头前）：
    python scripts/diag_live.py                     # 四阶段全链路模式
    python scripts/diag_live.py --mode cigarette    # 香烟误检校准模式

四阶段模式时间轴（脚本会提示，预览窗口能看到自己）：
    0-10s   正常坐姿目视摄像头
    10-20s  闭眼（保持，别太快眨完）
    20-30s  睁眼，手机举到脸侧（贴脸使用姿势）
    30-40s  手机放腿上/桌面远处（画面内可见但远离脸）

香烟校准模式（cigarette_duration_sec=0 出现即报后，演示前必跑）：
    0-15s   空场景：正常坐姿，手上不拿任何东西（测误检）
    15-30s  持烟贴近脸部（真烟不点燃 / 电子烟 / 最接近的道具，测真检出）
    输出误检率 + 建议的 Model B conf_threshold。
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.config import load_config, validate_config
from src.detector import DualModelDetector
from src.geometry_verifier import GeometryVerifier, GeometryConfig
from src.preprocess import SceneAdaptPreprocessor
from src.temporal_engine import TemporalReasoningEngine, TemporalConfig
from src.fps_meter import FPSMeter

CIG_ALARM_THRESHOLD = 0.20  # Model B cigarette 正式检出阈值（config model_b.conf_threshold）


def parse_args():
    p = argparse.ArgumentParser(description="实时链路诊断")
    p.add_argument("--mode", choices=["full", "cigarette"], default="full",
                   help="full=四阶段全链路；cigarette=香烟误检校准")
    return p.parse_args()


MODES = {
    "full": {
        "duration": 40.0, "phase_sec": 10.0,
        "hints": ["正常坐姿", "闭眼保持", "手机举到脸侧", "手机放腿上/远处"],
        "title": "四阶段全链路（40 秒）",
    },
    "cigarette": {
        "duration": 30.0, "phase_sec": 15.0,
        "hints": ["空场景：手别拿任何东西（测误检）", "持烟贴近脸部（测真检出）"],
        "title": "香烟误检校准（30 秒）",
    },
}


def main():
    args = parse_args()
    mode = MODES[args.mode]

    config = load_config("config.yaml")
    validate_config(config)

    cap = cv2.VideoCapture(config["camera"]["device_id"], cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    assert cap.isOpened(), "摄像头打开失败"
    print(f"协商分辨率: {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
          f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}")

    detector = DualModelDetector(config)
    assert detector.load_models(), "模型加载失败"
    detector.warmup(3)
    # 诊断模式：放低置信度门槛到 0.05，看模型原始输出（正式阈值 A=0.30/B=0.20）
    detector.conf_a = 0.05
    detector.conf_b = 0.05
    pre = SceneAdaptPreprocessor(config)
    temporal = TemporalReasoningEngine(TemporalConfig.from_config(config))
    geometry = GeometryVerifier(GeometryConfig.from_config(config))
    fps_meter = FPSMeter()

    WIN = "diag_live (Q 退出)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 960, 540)

    print(f"\n=== {mode['title']}，预览窗口已打开，请确认能看到自己 ===")
    print(f"阶段 1/{len(mode['hints'])} [0-{mode['phase_sec']:.0f}s]  {mode['hints'][0]}\n")

    DURATION = mode["duration"]
    t_start = time.time()
    last_phase = 0
    last_report = 0.0
    eye_det_count = 0
    phone_frames = 0
    saved = False
    bright_min, bright_max = 999.0, 0.0
    # 香烟模式统计：每阶段的 cigarette 置信度序列（含低于正式阈值的原始值）
    cig_confs = {0: [], 1: []}
    state = None

    while True:
        now = time.time()
        elapsed = now - t_start
        if elapsed >= DURATION:
            break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("用户提前退出")
            break

        frame = None
        for _ in range(5):  # read-drain 取最新帧（与 pipeline 一致）
            t0 = time.perf_counter()
            ret, f = cap.read()
            dt = time.perf_counter() - t0
            if not ret or f is None:
                break
            frame = f
            if dt > 0.015:
                break
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = float(np.mean(gray))
        bright_min, bright_max = min(bright_min, bright), max(bright_max, bright)

        processed = pre.preprocess(frame)
        result = detector.detect_frame(processed, run_model_b=True)
        confs = result.get_scores()

        geo_flags = geometry.verify(result, frame.shape, frame_step=1)
        is_eye = confs.get("eye_closed", 0.0) > 0.35
        state = temporal.update(
            is_eye_closed=is_eye,
            is_mouth_open=confs.get("mouth_open", 0.0) > 0.35,
            is_phone=(confs.get("phone", 0.0) > 0.20 and geo_flags.get("phone", False)),
            is_cigarette=(confs.get("cigarette", 0.0) > CIG_ALARM_THRESHOLD),
            timestamp=now, fps=fps_meter.fps)
        fps_meter.tick()
        if is_eye:
            eye_det_count += 1
        if confs.get("phone", 0.0) > 0.20:
            phone_frames += 1

        phase = int(elapsed // mode["phase_sec"])
        phase = min(phase, len(mode["hints"]) - 1)
        if phase != last_phase:
            last_phase = phase
            print(f"\n--- 阶段 {phase+1}/{len(mode['hints'])} {mode['hints'][phase]} "
                  f"[{elapsed:.0f}s] ---")
        if args.mode == "cigarette":
            cig_confs[phase].append(confs.get("cigarette", 0.0))

        # 预览窗口叠加实时数据
        disp = frame.copy()
        line1 = (f"face={confs.get('face',0):.2f} eye={confs.get('eye_closed',0):.2f} "
                 f"mouth={confs.get('mouth_open',0):.2f} phone={confs.get('phone',0):.2f}")
        cig_str = f"cig={confs.get('cigarette', 0):.2f}"
        line2 = (f"{cig_str} bright={bright:.0f} fps={fps_meter.fps:.1f} "
                 f"{state.name}")
        cv2.putText(disp, line1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cig_color = (0, 0, 255) if confs.get("cigarette", 0) > CIG_ALARM_THRESHOLD else (0, 255, 255)
        cv2.putText(disp, line2, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cig_color, 2)
        # 画出低门槛下所有检出框（诊断视图）
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(disp, f"{det.class_name} {det.confidence:.2f}", (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(WIN, disp)

        if not saved and elapsed > 3:
            out = ROOT / "outputs" / "diag_sample_frame.jpg"
            out.parent.mkdir(exist_ok=True)
            from src.platform_utils import safe_imwrite
            safe_imwrite(out, frame)
            saved = True

        if now - last_report >= 1.0:
            last_report = now
            verd = ",".join(f"{k}:{v}" for k, v in geometry.last_verdicts.items()) or "-"
            eye_mark = "✓闭眼" if is_eye else "  睁"
            if args.mode == "cigarette":
                cig = confs.get("cigarette", 0.0)
                cig_mark = "🚬报警!" if cig > CIG_ALARM_THRESHOLD else "  无"
                print(f"[{elapsed:4.0f}s] fps={fps_meter.fps:4.1f} 亮度={bright:5.0f} | "
                      f"cigarette={cig:.2f}{cig_mark} phone={confs.get('phone',0):.2f} | "
                      f"{state.name}")
            else:
                print(f"[{elapsed:4.0f}s] fps={fps_meter.fps:4.1f} 亮度={bright:5.0f} | "
                      f"face={confs.get('face',0):.2f} eye_closed={confs.get('eye_closed',0):.2f}{eye_mark} "
                      f"mouth={confs.get('mouth_open',0):.2f} phone={confs.get('phone',0):.2f} | "
                      f"PERCLOS={temporal.perclos:.3f} 连续闭眼={temporal.consecutive_closed} "
                      f"{state.name} | verdict={verd}")

    cap.release()
    cv2.destroyAllWindows()

    print("\n=== 汇总 ===")
    print(f"画面亮度范围: {bright_min:.0f} ~ {bright_max:.0f}（<60 走暗光增强分支，<30 极暗）")

    if args.mode == "cigarette":
        def _stats(confs_list):
            if not confs_list:
                return None
            a = np.array(confs_list)
            return {
                "frames": len(a),
                "alarm": int((a > CIG_ALARM_THRESHOLD).sum()),
                "p50": float(np.percentile(a, 50)),
                "p95": float(np.percentile(a, 95)),
                "max": float(a.max()),
            }
        idle, smoke = _stats(cig_confs[0]), _stats(cig_confs[1])
        print(f"\n[空场景-误检] {idle['frames']} 帧 | 超过0.20报警线: {idle['alarm']} 帧 "
              f"({100*idle['alarm']/idle['frames']:.1f}%) | conf p50={idle['p50']:.2f} "
              f"p95={idle['p95']:.2f} max={idle['max']:.2f}")
        print(f"[持烟-真检出] {smoke['frames']} 帧 | 超过0.20报警线: {smoke['alarm']} 帧 "
              f"({100*smoke['alarm']/smoke['frames']:.1f}%) | conf p50={smoke['p50']:.2f} "
              f"p95={smoke['p95']:.2f}")
        print(f"\n判读（当前 model_b.conf_threshold=0.20，出现即报模式下超线即响铃）：")
        if idle["alarm"] == 0 and smoke["alarm"] / smoke["frames"] > 0.8:
            print("✅ 机位合格：空场景零误检、持烟稳定检出——可直接用于演示")
        elif idle["p95"] < smoke["p50"] and idle["p95"] > 0.20:
            sug = round((idle["p95"] + smoke["p50"]) / 2, 2)
            print(f"⚠ 空场景有虚警但可分离：建议把 config model_b.conf_threshold "
                  f"0.20 → {sug:.2f}（空场景 p95={idle['p95']:.2f} 与持烟 "
                  f"p50={smoke['p50']:.2f} 之间取中）后重跑本模式复验")
        elif idle["p95"] >= smoke["p50"]:
            print("❌ 空场景与持烟置信度重叠：当前机位/道具下模型分不开——"
                  "换更接近真烟的道具、调整距离光照后重试；仍重叠则演示时"
                  "不要用出现即报模式（改回 cigarette_duration_sec: 5.0 走几何验证）")
        else:
            print("⚠ 持烟检出率偏低（<80%）：换道具/调整持烟位置（贴近脸部、"
                  "与背景分离）后重试")
    else:
        print(f"闭眼帧数(eye_closed>0.35): {eye_det_count}")
        print(f"PERCLOS 峰值: {temporal.perclos:.3f} | 最终状态: {state.name}")
        print(f"phone>0.20 帧数: {phone_frames}")
        print(f"样图已保存: outputs/diag_sample_frame.jpg")
        print("\n判读：")
        print("· 预览里看不到自己/构图不对 → 调整位置重跑")
        print("· 亮度 <60 → 光线偏暗，暗光增强分支生效中；face 仍低则开灯/换角度")
        print("· face 全程 <0.3 但预览里明明有人脸 → 把样图给我，查模型适配")
        print("· eye_closed 有检出但 PERCLOS=0 → 闭眼时长或窗口问题，找我")


if __name__ == "__main__":
    main()
