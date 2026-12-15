#!/usr/bin/env python3
"""哈欠几何验证标定脚本（INNO-3 扩展，2026-10-07）。

回放视频 → 生产管线同口径（预处理 + detect_frame + INNO-3 行为几何 +
mouth 几何）→ 逐帧落 CSV，供阈值冻结依据（对照版计划书 §五）。

与生产管线的唯一偏差：不做模糊拒帧（标定片段为固定机位录制，糊帧罕见；
逐帧评估对标定更信息完整）。其余口径——分层 ROI、多人过滤、香烟即报
联动、mouth 判定语义——与 pipeline._process_frame 完全一致。

用法（WSL）：
    python scripts/diag_mouth_geometry.py <标定视频.mp4>
    python scripts/diag_mouth_geometry.py <video> --out outputs/mouth_calib.csv

判据（原 calibration/README.md 已随素材一并清理，内联于此）：
哈欠段确认占空比 ≥60% / 说话段 <1/3 / 低语段 <10% / 负样本段确认 ≈0。
录法：约 1 分钟分段素材——低语 10s / 哈欠 / 略张嘴 / 哈欠 ×2。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from src.geometry_verifier import (  # noqa: E402
    GeometryConfig,
    GeometryVerifier,
    MouthGeometryConfig,
    MouthGeometryVerifier,
)
from src.pipeline import DetectionPipeline  # noqa: E402  # _best_behavior_box 复用
from src.platform_utils import detect_backend  # noqa: E402
from src.preprocess import SceneAdaptPreprocessor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="哈欠几何验证标定（逐帧 CSV）")
    parser.add_argument("video", type=str, help="标定视频路径（分段录法与判据见本脚本 docstring）")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--out", type=str, default="outputs/mouth_geo_calib.csv",
                        help="CSV 输出路径（默认 outputs/mouth_geo_calib.csv）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数（0=全部）")
    return parser.parse_args()


def main() -> int:
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[CALIB] 视频不存在: {video_path}")
        return 1

    from src.config import load_config
    config = load_config(args.config)

    # 生产同口径组件
    from src.detector import DualModelDetector
    det = DualModelDetector(config)
    if not det.load_models():
        print("[CALIB] 模型加载失败")
        return 1
    det.warmup(2)
    backend = detect_backend()
    print(f"[CALIB] 推理后端: {backend.value}")

    preprocessor = SceneAdaptPreprocessor(config)
    geometry = GeometryVerifier(GeometryConfig.from_config(config))
    mouth_geo = MouthGeometryVerifier(MouthGeometryConfig.from_config(config))

    temporal_cfg_like = config.get("temporal", {})
    behavior_threshold = float(temporal_cfg_like.get("behavior_confidence_threshold", 0.35))
    cig_instant = float(temporal_cfg_like.get("cigarette_duration_sec", 5.0)) == 0.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[CALIB] 无法打开视频: {video_path}")
        return 1
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[CALIB] 视频: {video_path.name}  {total} 帧 @ {video_fps:.1f}fps")

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = [
        "frame_idx,t_sec,mouth_conf,mar,height_face_ratio,iou_cigarette,"
        "position_ok,verdict,confirmed,cigarette_smoking,cigarette_conf",
    ]

    # 判定统计（对照 docstring 内联判据手工分段用）
    verdict_counts = {"VERIFIED": 0, "PENDING": 0, "REJECTED": 0, "ABSENT": 0}
    confirmed_count = 0
    frame_idx = 0
    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break
        t_sec = frame_idx / video_fps  # 视频时间轴：absent_reset_sec 按录制时间计

        processed = preprocessor.preprocess(frame)
        result = det.detect_frame(processed, run_model_b=True)

        geo_flags = geometry.verify(result, frame.shape, fps=video_fps)
        cigarette_verified = geo_flags.get("cigarette", False)
        cig_near_face = geo_flags.get("cigarette_near_face", False)
        confs = result.get_scores()
        cigarette_conf = confs.get("cigarette", 0.0)
        mouth_conf = confs.get("mouth_open", 0.0)

        # 与 pipeline 的 is_cigarette 同口径（pipeline.py cig_instant 段）
        smoking = cigarette_conf > behavior_threshold and (
            cigarette_verified or (cig_instant and cig_near_face))

        mouth_flags = mouth_geo.verify(
            result, t_sec, video_fps,
            cigarette_smoking=smoking,
            cigarette_box=DetectionPipeline._best_behavior_box(result, "cigarette"),
        )
        confirmed = bool(mouth_flags.get("mouth_open", False))
        feat = mouth_geo.last_features.get("mouth_open", {})
        verdict = feat.get("verdict", "ABSENT")
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        confirmed_count += confirmed

        rows.append(
            f"{frame_idx},{t_sec:.3f},{mouth_conf:.3f},"
            f"{feat.get('mar', 0.0):.3f},{feat.get('height_face_ratio', 0.0):.3f},"
            f"{feat.get('iou_cigarette', 0.0):.4f},{feat.get('position_ok', '')},"
            f"{verdict},{int(confirmed)},{int(smoking)},{cigarette_conf:.3f}"
        )
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"[CALIB] {frame_idx}/{total} 帧…")

    cap.release()
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[CALIB] 完成：{frame_idx} 帧，耗时 {elapsed:.1f}s"
          f"（{frame_idx / max(elapsed, 1e-6):.1f} fps）")
    print(f"[CALIB] 判定分布: {verdict_counts}")
    print(f"[CALIB] 确认帧: {confirmed_count}（占空比 {confirmed_count / max(frame_idx, 1):.1%}）")
    print(f"[CALIB] CSV 已写入: {out_path}")
    print("[CALIB] 分段统计请按 docstring 内联判据的 ground-truth 时间段对 CSV 切片。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
