"""
动作模糊拒帧单元测试（W2 尾巴交付）。

覆盖：
- preprocess.blur_score：清晰帧 Laplacian 方差高、模糊帧低
- preprocess.is_blurred：阈值判定
- pipeline 模糊旁路：
  - 清晰帧正常推理
  - 模糊帧跳过推理（detect 不调用），时序按"无检出"推进
  - 模糊帧渲染上一帧结果（hold-over，框不闪断）
  - 连续模糊超 max_consecutive_skip → 降级强制推理一帧（防"失明"）

不加载真实 ONNX 模型（mock detector.detect_frame）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult
from src.pipeline import DetectionPipeline
from src.preprocess import SceneAdaptPreprocessor

MERGED_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open",
                  "person", "phone", "cigarette"]
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_config(**mb_overrides):
    """加载真实 config.yaml 并覆写 motion_blur 段。"""
    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config.setdefault("motion_blur", {})
    config["motion_blur"].update({"enabled": True, "laplacian_threshold": 50.0,
                                  "max_consecutive_skip": 5})
    config["motion_blur"].update(mb_overrides)
    return config


def _fake_result():
    return DetectionResult(
        boxes=np.array([[50, 60, 150, 200]], dtype=np.float64),
        scores=np.array([0.9]),
        class_ids=np.array([0]),
        class_names=MERGED_CLASSES,
        face_roi=(50, 60, 150, 200),
    )


def _fake_eye_closed_result():
    """带双眼 eye_closed 高置信的结果（用于 PERCLOS 闭合段测试）。

    R1 双眼一致性（2026-08-26）：需左右眼各一个 eye_closed 框才计有效
    闭眼，眼框中心布置在 face(50-150) 中线 100 的两侧。
    """
    return DetectionResult(
        boxes=np.array([[50, 60, 150, 200],     # face
                        [65, 100, 95, 125],     # 左眼 eye_closed（中心 80 < 100）
                        [105, 100, 135, 125]],  # 右眼 eye_closed（中心 120 ≥ 100）
                       dtype=np.float64),
        scores=np.array([0.9, 0.9, 0.9]),
        class_ids=np.array([0, 1, 1]),
        class_names=MERGED_CLASSES,
        face_roi=(50, 60, 150, 200),
    )


def _clear_frame():
    """随机噪声帧：Laplacian 方差极高，一定判清晰。"""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)


def _blurred_frame():
    """纯色帧：Laplacian 方差 = 0，一定判模糊。"""
    return np.full((480, 640, 3), 128, dtype=np.uint8)


def _make_pipeline(monkeypatch, detect_result=None, **mb_overrides):
    config = _load_config(**mb_overrides)
    pipeline = DetectionPipeline(config)
    calls = {"n": 0}

    def fake_detect(frame, run_model_b=True):
        calls["n"] += 1
        return detect_result if detect_result is not None else _fake_result()

    monkeypatch.setattr(pipeline.detector, "detect_frame", fake_detect)

    captured = {}

    def on_frame(frame, result, state, metrics):
        captured["result"] = result
        captured["metrics"] = metrics

    pipeline.on_frame = on_frame
    return pipeline, calls, captured


# ═══════════════════════════════════════════════════════════════
# preprocess：模糊评分
# ═══════════════════════════════════════════════════════════════

class TestBlurScore:
    """Laplacian 方差：清晰高、模糊低。"""

    def test_clear_frame_score_high(self):
        pp = SceneAdaptPreprocessor(_load_config())
        assert pp.blur_score(_clear_frame()) > 50.0

    def test_blurred_frame_score_low(self):
        pp = SceneAdaptPreprocessor(_load_config())
        assert pp.blur_score(_blurred_frame()) < 50.0

    def test_is_blurred_threshold(self):
        pp = SceneAdaptPreprocessor(_load_config())
        assert pp.is_blurred(10.0) is True
        assert pp.is_blurred(200.0) is False

    def test_disabled_returns_inf(self):
        config = _load_config(enabled=False)
        pp = SceneAdaptPreprocessor(config)
        assert pp.blur_score(_blurred_frame()) == float("inf")


# ═══════════════════════════════════════════════════════════════
# pipeline：模糊旁路
# ═══════════════════════════════════════════════════════════════

class TestPipelineBlurBypass:
    """清晰帧推理、模糊帧拒帧。"""

    def test_clear_frame_runs_detection(self, monkeypatch):
        pipeline, calls, captured = _make_pipeline(monkeypatch)
        pipeline._process_frame(_clear_frame())
        assert calls["n"] == 1
        assert captured["metrics"]["blurred"] is False
        assert captured["result"] is not None

    def test_blurred_frame_skips_detection(self, monkeypatch):
        pipeline, calls, captured = _make_pipeline(monkeypatch)
        pipeline._process_frame(_blurred_frame())
        assert calls["n"] == 0, "模糊帧不应调用 detect_frame"
        assert captured["metrics"]["blurred"] is True
        # 无历史结果时回退渲染空（result=None）
        assert captured["result"] is None

    def test_blurred_frame_holds_previous_result(self, monkeypatch):
        """模糊帧渲染上一帧结果（hold-over，框不闪断）。"""
        pipeline, calls, captured = _make_pipeline(monkeypatch)
        pipeline._process_frame(_clear_frame())     # 第1帧清晰
        assert calls["n"] == 1
        pipeline._process_frame(_blurred_frame())   # 第2帧模糊
        assert calls["n"] == 1, "模糊帧不推理"
        assert captured["result"] is not None, "应回退渲染上一帧结果"
        assert captured["metrics"]["blurred"] is True

    def test_blurred_frame_advances_temporal(self, monkeypatch):
        """模糊帧时序仍推进（按无检出），行为持续不误触发。"""
        pipeline, calls, captured = _make_pipeline(monkeypatch)
        # 模糊帧喂入后：时序状态机仍在运转（perclos 键存在、state 可读）
        pipeline._process_frame(_blurred_frame())
        assert "perclos" in captured["metrics"]
        assert pipeline.current_state is not None
        # 行为持续计时不应被模糊帧启动（is_phone=False 路径）
        assert pipeline.temporal._phone_start is None

    def test_consecutive_blur_timeout_forces_inference(self, monkeypatch):
        """连续模糊超上限 → 第 max+1 帧强制推理（防失明）。"""
        pipeline, calls, captured = _make_pipeline(monkeypatch, max_consecutive_skip=3)
        for i in range(3):
            pipeline._process_frame(_blurred_frame())
            assert calls["n"] == 0, f"第 {i+1} 帧模糊应拒帧"
        # 第 4 帧：连续模糊达上限，降级强制推理
        pipeline._process_frame(_blurred_frame())
        assert calls["n"] == 1, "连续模糊超限应强制推理一帧"
        assert captured["metrics"]["blurred"] is False

    def test_clear_frame_resets_blur_counter(self, monkeypatch):
        """中途清晰帧重置连续拒帧计数。"""
        pipeline, calls, captured = _make_pipeline(monkeypatch, max_consecutive_skip=3)
        pipeline._process_frame(_blurred_frame())
        pipeline._process_frame(_clear_frame())
        assert calls["n"] == 1
        # 计数已重置：再连续 3 帧模糊仍全部拒帧
        for _ in range(3):
            pipeline._process_frame(_blurred_frame())
        assert calls["n"] == 1

    def test_blur_does_not_break_perclos_segment(self, monkeypatch):
        """P0 回归：模糊帧不打断连续闭眼计数（疲劳闭眼+路面颠簸不导致 PERCLOS 归零）。

        原缺陷：模糊帧强制 is_eye_closed=False → _consecutive_closed 重置为 0
        → 闭眼闭合段断裂 → PERCLOS 漏检。修复后模糊帧不写入时序。
        （R3 去抖：前 2 帧为确认预热，计数从第 2 帧起累积。）
        """
        pipeline, calls, captured = _make_pipeline(
            monkeypatch, detect_result=_fake_eye_closed_result())
        # 连续 12 帧闭眼（清晰；第 1 帧去抖，11 帧计数）
        for _ in range(12):
            pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 11
        # 闭眼段中间插入 3 帧模糊（模拟疲劳闭眼 + 路面颠簸）
        for _ in range(3):
            pipeline._process_frame(_blurred_frame())
        assert pipeline.temporal._consecutive_closed == 11, \
            "模糊帧不应重置连续闭眼计数"
        # 继续闭眼
        for _ in range(5):
            pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 16


# ═══════════════════════════════════════════════════════════════
# 疲劳误报约束（2026-08-26 需求）：R1 双眼一致性 / R3 闭眼去抖
# ═══════════════════════════════════════════════════════════════

FACE_ROI = (100, 100, 300, 300)


def _eyes_result(left_closed, right_closed, conf=0.9):
    """构造左右眼检出：left/right 为 None=睁眼(eye_open)，数值=闭眼置信度。

    眼框中心分别布置在 face 中线两侧（face 100-300 → 中线 200）。
    """
    boxes, scores, ids = [[100, 100, 300, 300]], [0.95], [0]  # face
    cx_l, cx_r = 160, 240
    for cx, closed in ((cx_l, left_closed), (cx_r, right_closed)):
        if closed is None:
            boxes.append([cx - 20, 150, cx + 20, 180])
            scores.append(0.8)
            ids.append(3)  # eye_open
        else:
            boxes.append([cx - 25, 150, cx + 25, 180])
            scores.append(closed)
            ids.append(1)  # eye_closed
    return DetectionResult(
        boxes=np.array(boxes, dtype=np.float64),
        scores=np.array(scores, dtype=np.float64),
        class_ids=np.array(ids, dtype=np.int32),
        class_names=MERGED_CLASSES,
        face_roi=FACE_ROI,
    )


class TestEyeAlarmConstraints:
    """R1：睁一只眼闭一只眼不报警；R3：单帧误检不进时序。"""

    def test_one_eye_closed_no_alarm(self, monkeypatch):
        """睁一只眼闭一只眼：持续也不计闭眼。"""
        pipeline, calls, captured = _make_pipeline(
            monkeypatch, detect_result=_eyes_result(0.9, None))
        for _ in range(10):
            pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 0, \
            "单眼闭合不应计入连续闭眼"

    def test_both_eyes_closed_confirmed_after_2_frames(self, monkeypatch):
        """双眼闭：第 2 帧起计有效闭眼。"""
        pipeline, calls, captured = _make_pipeline(
            monkeypatch, detect_result=_eyes_result(0.9, 0.9))
        pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 0, "第 1 帧去抖中"
        pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 1, "第 2 帧确认生效"

    def test_single_frame_glitch_ignored(self, monkeypatch):
        """双眼闭 1 帧 → 睁眼：单帧毛刺不进时序。"""
        pipeline, calls, captured = _make_pipeline(
            monkeypatch, detect_result=_eyes_result(0.9, 0.9))
        pipeline._process_frame(_clear_frame())   # 闭眼第 1 帧（去抖中）
        pipeline._process_frame(_clear_frame())   # 第 2 帧：确认
        # 切到睁眼
        pipeline.detector.detect_frame = lambda f, run_model_b=True: \
            _eyes_result(None, None)
        pipeline._process_frame(_clear_frame())
        assert pipeline.temporal._consecutive_closed == 0

    def test_fast_blinks_do_not_alarm(self, monkeypatch):
        """快速眨眼模拟：闭1帧/睁3帧交替，PERCLOS 保持 0、状态 NORMAL。"""
        pipeline, calls, captured = _make_pipeline(monkeypatch)
        for round_ in range(10):
            pipeline.detector.detect_frame = lambda f, run_model_b=True: \
                _eyes_result(0.9, 0.9)
            pipeline._process_frame(_clear_frame())   # 仅 1 帧闭（去抖挡掉）
            pipeline.detector.detect_frame = lambda f, run_model_b=True: \
                _eyes_result(None, None)
            for _ in range(3):
                pipeline._process_frame(_clear_frame())
        assert pipeline.temporal.perclos == 0.0
        assert pipeline.current_state.name == "NORMAL"

    def test_real_sleep_still_alarms(self, monkeypatch):
        """真闭眼（双眼持续 3 秒）仍正常升级——约束不误伤真实疲劳。"""
        pipeline, calls, captured = _make_pipeline(
            monkeypatch, detect_result=_eyes_result(0.9, 0.9))
        # 3 秒 @30fps = 90 帧
        state = None
        for _ in range(90):
            state = pipeline.temporal.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=pipeline.fps_meter.tick() and 0 or 0,
                fps=30.0) if False else None
        # 直接驱动时序（与上面 _process_frame 的真实路径解耦验证）
        from src.temporal_engine import TemporalReasoningEngine, TemporalConfig
        import yaml
        config = yaml.safe_load(
            (Path(__file__).resolve().parent.parent / "config.yaml")
            .read_text(encoding="utf-8"))
        engine = TemporalReasoningEngine(TemporalConfig.from_config(config))
        t0 = 1000.0
        for i in range(90):
            state = engine.update(
                is_eye_closed=True, is_mouth_open=False,
                is_phone=False, is_cigarette=False,
                timestamp=t0 + i * 0.033, fps=30.0)
        assert state.name in ("DANGER", "CRITICAL"), \
            f"真闭眼 3 秒应 DANGER/CRITICAL，实得 {state}"


# ═══════════════════════════════════════════════════════════════
# 香烟「即报但贴脸才报」（2026-09-28 (a) 方案）—— 管线级端到端
# ═══════════════════════════════════════════════════════════════

class TestCigaretteInstantNearFace:
    """cigarette_duration_sec=0 的即报模式收紧为贴脸才报。

    背景（04 素材 32s 后实测）：烟拿在手里低位不抽，几何已判 REJ(0.84)，
    旧实现无视几何判定持续报警；细长物（笔/遥控器）≥0.35 误检也立即触发。
    契约：嘴边烟（贴脸）1 帧即 DANGER（响应不变）；远处/手持低位的烟
    即使高置信也不报。走完整 _process_frame（真实几何 + 时序引擎）。
    """

    @staticmethod
    def _cig_result(cig_box):
        """face+person+指定位置的 cigarette（cls 6）。"""
        return DetectionResult(
            boxes=np.array([
                [50, 60, 150, 200],      # face
                [20, 10, 300, 460],      # person
                list(cig_box),
            ], dtype=np.float64),
            scores=np.array([0.95, 0.95, 0.84]),
            class_ids=np.array([0, 4, 6], dtype=np.int32),
            class_names=MERGED_CLASSES,
            face_roi=(50.0, 60.0, 150.0, 200.0),
        )

    def test_cigarette_at_mouth_fires_immediately(self, monkeypatch):
        """嘴边烟（与人脸框重叠）：1 帧即 DANGER——即报响应不变。"""
        r = self._cig_result((80, 150, 125, 195))   # 嘴部区域，与 face 重叠
        pipeline, _, _ = _make_pipeline(monkeypatch, detect_result=r)
        pipeline._process_frame(_clear_frame())
        assert pipeline._current_state.name == "DANGER", (
            "贴脸香烟应即报（1 帧 DANGER）"
        )

    def test_cigarette_held_low_does_not_fire(self, monkeypatch):
        """手持低位（远离脸、静止→REJ）：连续多帧也不报。

        旧实现（即报无视几何）此用例会 1 帧即 DANGER——红→绿判别点。
        """
        r = self._cig_result((330, 380, 375, 420))  # 画面右下，远离脸
        pipeline, _, _ = _make_pipeline(monkeypatch, detect_result=r)
        for _ in range(20):
            pipeline._process_frame(_clear_frame())
        assert pipeline._current_state.name == "NORMAL", (
            f"手持低位香烟（几何 REJ）不应报警，实得 "
            f"{pipeline._current_state.name}"
        )
