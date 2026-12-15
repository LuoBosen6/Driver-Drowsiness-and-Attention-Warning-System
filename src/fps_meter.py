"""
FPS 统计模块（滑动窗口平均 FPS + 瞬时 FPS）。
从原 src/fps_meter.py 重构。
"""

from __future__ import annotations

import time
from collections import deque


class FPSMeter:
    """FPS 统计器。

    功能：
    - 滑动窗口平均 FPS
    - 瞬时 FPS
    """

    def __init__(self, window_size: int = 60, target_fps: float = 30.0):
        self._timestamps: deque[float] = deque(maxlen=window_size)
        self._window_size = window_size
        self._target_fps = target_fps
        self._current_fps: float = 0.0

    @property
    def fps(self) -> float:
        return self._current_fps

    def tick(self) -> float:
        """记录一帧并返回当前 FPS。

        Returns:
            滑动窗口平均 FPS。
        """
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 0:
                self._current_fps = (len(self._timestamps) - 1) / elapsed
        return self._current_fps
