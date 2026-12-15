#!/usr/bin/env python3
"""主驾驶锁定诊断：实时打印原始 person/face 检出与最终锚点，用于核对/调参。

用途：
- 国赛彩排前确认"系统锁的是主驾，不是副驾"；
- 若锁错，据此决定 config `models.multi_person_filter.driver_side`
  该填 right 还是 left（本脚本会同时给出两种策略的锚点，便于对照）。

用法:
    python scripts/diag_anchor.py                 # 摄像头 0，跑 20 秒
    python scripts/diag_anchor.py --seconds 30
    python scripts/diag_anchor.py --device 1
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, validate_config          # noqa: E402
from src.detector import DualModelDetector                    # noqa: E402
from src.platform_utils import get_camera_backend             # noqa: E402


def _fmt(cx, w):
    if cx is None:
        return "无"
    return f"{'右' if cx >= w / 2 else '左'}侧(cx={cx:.0f}, {cx / w * 100:.0f}%)"


def main() -> int:
    ap = argparse.ArgumentParser(description="主驾驶锁定诊断（person/face 检出与锚点）")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", type=int, default=None, help="摄像头编号（默认取 config）")
    ap.add_argument("--seconds", type=float, default=20.0, help="采样时长（秒）")
    ap.add_argument("--fps", type=float, default=2.0, help="采样帧率（默认 2 帧/秒）")
    args = ap.parse_args()

    config = load_config(args.config)
    validate_config(config)
    side_cfg = config["models"].get("multi_person_filter", {}).get("driver_side", "auto")
    device = args.device if args.device is not None else config["camera"]["device_id"]

    # 两份检测器：现配置 vs 强制 right，便于对照
    det_now = DualModelDetector(config)
    if not det_now.load_models():
        print("[ERROR] 模型加载失败")
        return 1
    cfg_r = load_config(args.config)
    cfg_r["models"]["multi_person_filter"]["driver_side"] = "right"
    det_r = DualModelDetector(cfg_r)
    det_r.load_models()

    cap = cv2.VideoCapture(device, get_camera_backend())
    if not cap.isOpened():
        print(f"[ERROR] 无法打开摄像头 #{device}（先跑 scripts/diag_devices.py 确认编号）")
        return 1
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera"]["height"])

    print(f"采样 {args.seconds:.0f}s @ {args.fps:.1f}fps | 当前 driver_side={side_cfg} | 画面中线=宽度/2")
    print("（请让主驾坐在位、副驾入镜；对照输出判断锚点是否落在主驾身上）\n")
    t0 = time.time()
    interval = 1.0 / max(args.fps, 0.1)
    n = 0
    while time.time() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        n += 1
        h, w = frame.shape[:2]
        raw = det_now._safe_infer(
            det_now._session_a, {det_now._input_name("a"): det_now._preprocess(frame, "a")})
        r = det_now._parse_yolov8_output(
            raw, det_now.model_a_classes, det_now.conf_a, det_now.iou_a, frame.shape)
        names = det_now.model_a_classes
        persons = [(float(r.boxes[i][0] + r.boxes[i][2]) / 2, float(r.scores[i]))
                   for i in range(len(r)) if names[int(r.class_ids[i])] == "person"]
        faces = [float(r.boxes[i][0] + r.boxes[i][2]) / 2
                 for i in range(len(r)) if names[int(r.class_ids[i])] == "face"]
        roi_now = det_now._postprocess_a(r, frame.shape).face_roi
        roi_r = det_r._postprocess_a(r, frame.shape).face_roi
        cx_now = None if roi_now is None else (roi_now[0] + roi_now[2]) / 2
        cx_r = None if roi_r is None else (roi_r[0] + roi_r[2]) / 2

        print(f"[{n:>3}] person " + (", ".join(
            f"{'右' if cx >= w/2 else '左'}({cx:.0f}, {s:.2f})" for cx, s in persons) or "无")
            + " | face " + (", ".join(f"{'右' if cx >= w/2 else '左'}({cx:.0f})" for cx in faces) or "无"))
        print(f"      锚点 face_roi:  当前配置[{side_cfg}]={_fmt(cx_now, w)}   "
              f"强制right={_fmt(cx_r, w)}")
        time.sleep(interval)

    cap.release()
    print("\n判读：若『当前配置』的锚点与主驾所在侧不符，就把 config 的 "
          "models.multi_person_filter.driver_side 改成对应侧（right/left）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
