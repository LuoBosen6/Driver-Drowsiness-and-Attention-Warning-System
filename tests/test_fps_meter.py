"""
FPSMeter 单元测试。
适配新版本 src/fps_meter.py 接口：tick() → float, fps 属性。
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.fps_meter import FPSMeter


class TestTick:
    """tick 测试。"""

    def test_fps_zero_initially(self):
        """初始 FPS 为 0。"""
        meter = FPSMeter()
        assert meter.fps == 0.0

    def test_tick_returns_fps(self):
        """tick() 返回当前 FPS。"""
        meter = FPSMeter(window_size=10)
        result = meter.tick()
        time.sleep(0.05)
        result = meter.tick()
        assert result > 0, f"两次 tick 后 fps 应 > 0, 实际 {result}"

    def test_fps_positive_after_ticks(self):
        """多次 tick 后 fps > 0。"""
        meter = FPSMeter(window_size=10)
        for _ in range(5):
            meter.tick()
            time.sleep(0.03)
        assert meter.fps > 0, f"fps={meter.fps}"


class TestFpsProperty:
    """fps 属性测试。"""

    def test_fps_updates_with_ticks(self):
        meter = FPSMeter(window_size=5)
        for _ in range(5):
            meter.tick()
            time.sleep(0.02)
        fps_after = meter.fps
        assert fps_after > 0
