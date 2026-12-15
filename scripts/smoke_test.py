#!/usr/bin/env python3
"""
冒烟测试脚本。
生成 5 秒合成视频 → DetectionPipeline 打开 → 跑 30 帧 → 验证不崩溃。
用法:
    python scripts/smoke_test.py
"""
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# 确保项目根在 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ———— mock 掉重依赖（不加载真实模型/硬件） ————
import unittest.mock as mock

# 预注入 mock：pygame
_mock_pygame = mock.MagicMock()
_mock_sound = mock.MagicMock()
_mock_pygame.mixer.Sound.return_value = _mock_sound
sys.modules["pygame"] = _mock_pygame

# 预注入 mock：onnxruntime
_mock_ort = mock.MagicMock()
_mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
# 模拟一个能跑推理的 session
_mock_session = mock.MagicMock()
# Model A 输出格式: (1, 4+5, N) — 5 classes, 0 detections
_mock_session.get_inputs.return_value = [mock.MagicMock()]
_mock_session.get_inputs.return_value[0].shape = [1, 3, 960, 960]
_mock_session.get_inputs.return_value[0].name = "images"
_mock_session.run.return_value = [np.zeros((1, 9, 0), dtype=np.float32)]
_mock_ort.InferenceSession.return_value = _mock_session
# 同时 mock GraphOptimizationLevel
_mock_ort.GraphOptimizationLevel = mock.MagicMock()
_mock_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 1
sys.modules["onnxruntime"] = _mock_ort

# 预注入 mock：serial（physical_io 依赖）
_mock_serial = mock.MagicMock()
_mock_serial.Serial = mock.MagicMock
sys.modules["serial"] = _mock_serial
sys.modules["serial.tools"] = mock.MagicMock()
sys.modules["serial.tools.list_ports"] = mock.MagicMock()
sys.modules["serial.tools.list_ports"].comports = mock.MagicMock(return_value=[])

# ———— 生成合成视频 ————
def generate_synthetic_video(output_path: str, duration_sec: float = 5.0,
                             fps: int = 30, width: int = 640, height: int = 480):
    """生成一个画有移动矩形的合成视频文件。

    Args:
        output_path: 输出 .avi 文件路径。
        duration_sec: 视频时长（秒）。
        fps: 帧率。
        width, height: 分辨率。
    """
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    total_frames = int(duration_sec * fps)

    for i in range(total_frames):
        # 每帧画一个移动的矩形（模拟人脸）
        frame = np.ones((height, width, 3), dtype=np.uint8) * 128
        cx = int(width * 0.3 + width * 0.4 * i / total_frames)
        cy = int(height * 0.5)
        x1, y1 = cx - 60, cy - 80
        x2, y2 = cx + 60, cy + 80
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)
        cv2.putText(frame, f"Frame {i+1}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        writer.write(frame)

    writer.release()
    print(f"  合成视频已生成: {output_path} ({total_frames} 帧, {duration_sec}s)")


# ———— 主逻辑 ————
def main() -> int:
    """运行冒烟测试。

    Returns:
        0 = PASS, 1 = FAIL。
    """
    print("=" * 60)
    print("疲劳检测系统 冒烟测试 (Smoke Test)")
    print("=" * 60)

    passed = 0
    failed = 0

    # ---- 阶段1：生成合成视频 ----
    print("\n[1/3] 生成合成视频...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="fatigue_smoke_"))
    video_path = tmp_dir / "synthetic.avi"
    try:
        generate_synthetic_video(str(video_path))
        passed += 1
    except Exception as e:
        print(f"  FAIL: 视频生成失败: {e}")
        failed += 1
        return 1

    # ---- 阶段2：DetectionPipeline 打开视频源 ----
    print("\n[2/3] 初始化 DetectionPipeline...")
    try:
        from src.config import load_config
        from src.pipeline import DetectionPipeline

        config_path = PROJECT_ROOT / "config.yaml"
        config = load_config(str(config_path))
        pipeline = DetectionPipeline(config, video_source=str(video_path))
        print("  DetectionPipeline 创建成功")
        passed += 1
    except Exception as e:
        print(f"  FAIL: Pipeline 创建失败: {e}")
        failed += 1
        return 1

    # ---- 阶段3：跑 30 帧 ----
    print("\n[3/3] 运行 30 帧推理...")
    try:
        pipeline._open_source()
        pipeline.detector.load_models()
        pipeline._running = True
        pipeline._last_time = time.time()

        frame_count = 0
        states_seen = set()
        t0 = time.time()

        for _ in range(30):
            frame = pipeline._grab_frame()
            if frame is None:
                print("  WARN: _grab_frame() 返回 None")
                break
            pipeline._process_frame(frame)
            pipeline.fps_meter.tick()
            pipeline._frame_id += 1
            frame_count += 1
            states_seen.add(pipeline._current_state.name)

        elapsed = time.time() - t0

        # 验证
        assert frame_count == 30, f"帧计数错误: {frame_count} != 30"
        assert "NORMAL" in states_seen, f"未检测到 NORMAL 状态: {states_seen}"
        print(f"  帧计数: {frame_count}/30")
        print(f"  耗时: {elapsed:.1f}s ({frame_count/elapsed:.1f} fps)")
        print(f"  状态分布: {states_seen}")
        passed += 1
    except Exception as e:
        print(f"  FAIL: 推理过程异常: {e}")
        import traceback
        traceback.print_exc()
        failed += 1

    # ---- 清理 ----
    pipeline._cleanup()
    try:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    if failed == 0:
        print(f"  结果: PASS ({passed}/{passed + failed} 阶段通过)")
    else:
        print(f"  结果: FAIL ({failed} 阶段失败)")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
