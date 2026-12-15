"""GUI 状态卡渲染测试（2026-09-18 用户反馈）。

1. 眨眼率行须位于 PERCLOS 与 模型A 之间；
2. 模型A/模型B 行短名形式一致（同一份双模型应显示为
   `yolo11m_fatigue` / `yolo11m_behavior`，原先 A 的角色词被后缀表吃掉）。

用 QT_QPA_PLATFORM=offscreen 离屏构造真实界面，不依赖显示器。
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_config():
    import yaml
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def window():
    from PySide6.QtWidgets import QApplication
    from src.gui import MonitoringWindow
    app = QApplication.instance() or QApplication(sys.argv)
    return MonitoringWindow(_load_config())


class TestStatusRowOrder:
    """状态卡行的顺序与内容。"""

    def test_blink_row_between_perclos_and_model_a(self, window):
        keys = list(window._status_rows.keys())
        assert "blink" in keys, f"应有眨眼率行，实得 {keys}"
        assert keys.index("perclos") < keys.index("blink") < keys.index("model_a"), (
            f"眨眼率应位于 PERCLOS 与 模型A 之间，实得顺序 {keys}"
        )

    def test_blink_row_label(self, window):
        # 状态卡行标签文字（QLabel 的文本是值，标签在布局里）——
        # 这里校验取值渲染：未满窗显示"测量中"，满窗显示数值
        from PySide6.QtCore import QObject
        window._blink_rate_valid = False
        window._update_metrics()
        assert window._status_rows["blink"].text() == "测量中"
        window._blink_rate_valid = True
        window._blink_rate = 12.5
        window._update_metrics()
        assert window._status_rows["blink"].text() == "12.5 次/分"

    def test_perclos_row_still_rendered(self, window):
        window._perclos = 0.317
        window._update_metrics()
        assert window._status_rows["perclos"].text() == "0.317"


class TestModelRowNaming:
    """模型A/模型B 行短名形式一致（用户反馈：原显示 yolo11m vs yolo11m_behavior）。"""

    @staticmethod
    def _short(path, enabled=True):
        from src.gui import MonitoringWindow
        return MonitoringWindow._short_model_name(path, enabled)

    def test_a_and_b_same_form(self):
        a = self._short(r"C:\p\models\Model_A\yolo11m_fatigue_fp16.onnx")
        b = self._short(r"C:\p\models\Model_B\yolo11m_behavior_fp16.onnx")
        assert a == "yolo11m_fatigue", f"模型A短名应为架构_角色，实得 {a}"
        assert b == "yolo11m_behavior", f"模型B短名应为架构_角色，实得 {b}"
        # 形式一致：都是 <架构>_<角色>
        assert a.split("_")[0] == b.split("_")[0]
        assert len(a.split("_")) == len(b.split("_")) == 2

    def test_old_naming_still_trimmed(self):
        """旧命名（v8 时代）同样只去扩展名，保留角色词。"""
        assert self._short(r"C:\p\models\yolov8m_fatigue.onnx") == "yolov8m_fatigue"
        # yolov8m_behavior_p2 = 19 字符 > 18 → 省略号截断（GUI 既有行为）
        assert self._short(r"C:\p\models\yolov8m_behavior_p2.onnx").startswith(
            "yolov8m_behavior")

    def test_disabled_uniform(self):
        assert self._short(None, enabled=False) == "未启用"
        assert self._short(r"C:\p\a.onnx", enabled=False) == "未启用"

    def test_long_name_ellipsised(self):
        out = self._short(r"C:\p\models\very_long_model_name_here_fp16.onnx")
        assert len(out) <= 18
        assert out.endswith("…")


class TestFpsRow:
    """实时帧率行（2026-09-30 复活 set_fps）：帧泵上线后端到端帧率需直读。"""

    def test_fps_row_renders_value(self, window):
        window.set_fps(14.7)
        window._update_metrics()
        assert window._status_rows["fps"].text() == "14.7 fps"

    def test_fps_row_placeholder_when_zero(self, window):
        window.set_fps(0.0)
        window._update_metrics()
        assert window._status_rows["fps"].text() == "--", (
            "无数据时应显示占位符而非 0.0（避免误读为卡死）"
        )


class TestVerdictRendering:
    """INNO-3 verdict 显示（2026-10-19 用户两轮拍板，最终口径）。

    行为框（phone/cigarette）：VER 绿框 / 非 VER（REJ 与 PEN）一律灰框
    标 REJ——「检测到但未确认使用」统一表态，保证消解证据可见（REJ 原
    条件「远且静」太窄 + 放置状态常检不出，导致灰框几乎不出现）。
    嘴框（mouth_open）：PENDING（SHAPE_FAIL 显示态）静默——说话压制
    无需框体提示。判定逻辑不动，verdict 数据仍随 Detection 传递。
    """

    @staticmethod
    def _render(window, verdict, class_name="cigarette"):
        import numpy as np
        from src.detector import DetectionResult
        frame = np.zeros((480, 640, 3), np.uint8)
        result = DetectionResult(
            boxes=np.array([[100.0, 100.0, 200.0, 200.0]]),
            scores=np.array([0.9]),
            class_ids=np.array([0]),
            class_names=[class_name],
            box_verdicts={0: verdict},
        )
        out = window.render_detections(frame, result, "NORMAL")
        return frame, out

    def test_behavior_pending_shown_as_rejected(self, window):
        """行为框 PEN 显示灰 REJ（未确认使用）——消解证据可见。"""
        original, out = self._render(window, "PENDING")
        import numpy as np
        assert not np.array_equal(original, out), (
            "行为框 PEN 应画灰框（对外统一 REJ 表态）"
        )

    def test_phone_pending_shown_as_rejected(self, window):
        original, out = self._render(window, "PENDING", class_name="phone")
        import numpy as np
        assert not np.array_equal(original, out), "phone 的 PEN 同样灰框显示"

    def test_mouth_pending_silent(self, window):
        """嘴框 SHAPE_FAIL 显示态（PENDING）静默（B3 朗读帧观感）。"""
        original, out = self._render(window, "PENDING", class_name="mouth_open")
        import numpy as np
        assert np.array_equal(original, out), "嘴框 PEN 应静默"

    def test_verified_still_drawn(self, window):
        original, out = self._render(window, "VERIFIED")
        import numpy as np
        assert not np.array_equal(original, out), "VER 仍须画绿框"

    def test_rejected_still_drawn(self, window):
        original, out = self._render(window, "REJECTED")
        import numpy as np
        assert not np.array_equal(original, out), "REJ 仍须画灰框"

    def test_no_verdict_still_drawn(self, window):
        """几何验证关闭（verdict 为空）时保留类别原色框——透传现行为。"""
        original, out = self._render(window, "")
        import numpy as np
        assert not np.array_equal(original, out), "无 verdict 时按类别色照常绘制"
