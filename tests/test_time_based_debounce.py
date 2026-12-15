"""1-0 时间制去抖 —— R3 闭眼去抖帧率换算单测。

验证 DetectionPipeline._r3_required_frames：
required = max(2, round(eye_closed_debounce_sec × fps))，
30fps 下 = 2 帧（与原帧数制完全一致），高帧率自动加帧，低帧率 2 帧下限兜底。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import DetectionPipeline


class TestR3RequiredFrames:
    """R3 去抖所需连续帧数 = max(2, round(debounce_sec × fps))。"""

    @pytest.mark.parametrize("fps,expected", [
        (30.0, 2),   # 生产基准：与原"连续 2 帧"一致
        (25.0, 2),   # round(0.065×25)=2
        (60.0, 4),   # 高帧率加帧：round(0.065×60)=4
        (50.0, 3),   # round(0.065×50)=3（加强去抖）
        (10.0, 2),   # 低帧率下限兜底（换算值 1 < 2）
        (4.5, 2),    # 极低帧率下限兜底
        (0.0, 2),    # FPSMeter 未就绪 → 按 30fps 处理
    ])
    def test_required_frames(self, fps, expected):
        assert DetectionPipeline._r3_required_frames(fps, 0.065) == expected
