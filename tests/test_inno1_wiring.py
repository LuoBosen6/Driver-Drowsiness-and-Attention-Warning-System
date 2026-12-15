"""
INNO-1 协同注意力规则 1/4/5 接线测试（P1 修复交付）。

覆盖 pipeline._process_frame 中自适应阈值对眼/嘴布尔化判定的实际影响：
- 规则1：手机使用（几何验证通过）→ 闭眼判定阈值上调（降低闭眼敏感度，
        低头看手机时 0.45 置信的闭眼不再计入 PERCLOS）
- 规则4：香烟使用（几何验证通过）+ 张嘴 → 张嘴判定阈值收紧
        （抽烟动作 0.45 置信的张嘴不再计入哈欠历史）
- 规则5：人脸低置信 → 眼阈值整体上浮（质量保护，0.36 置信闭眼不触发）

不加载真实 ONNX 模型（mock detector.detect_frame）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import DetectionResult
from src.pipeline import DetectionPipeline

MERGED_CLASSES = ["face", "eye_closed", "mouth_open", "eye_open",
                  "person", "phone", "cigarette"]
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# 类别索引（与 MERGED_CLASSES 一致）
FACE, EYE_CLOSED, MOUTH_OPEN, EYE_OPEN, PERSON, PHONE, CIGARETTE = range(7)

# 人脸 ROI 与行为框布置：phone/cigarette 中心到人脸中心距离 ≈ 0.57 倍人脸高度
# （< center_dist_face_ratio 1.2 → 几何判定 VERIFIED）
FACE_ROI = (100, 100, 300, 300)
NEAR_FACE_BOX = (230, 240, 330, 320)


def _load_config():
    import yaml
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config.setdefault("motion_blur", {})
    config["motion_blur"].update({"enabled": True, "laplacian_threshold": 50.0,
                                  "max_consecutive_skip": 5})
    # INNO-3 扩展（2026-10-07）：本文件验证 INNO-1 规则接线本身，与哈欠几何
    # 验证门正交——关闭之，保持「张嘴置信度过阈即计入历史」的原断言语义
    # （mouth 门的管线级行为由 tests/test_mouth_geometry.py 专测）。
    config.setdefault("geometry_verification", {})
    config["geometry_verification"].setdefault("mouth_open", {})
    config["geometry_verification"]["mouth_open"]["enabled"] = False
    return config


def _clear_frame():
    """随机噪声帧：Laplacian 方差极高，一定判清晰。"""
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)


def _result(boxes, scores, class_ids):
    """构造合并检测结果（face_roi 固定，供几何验证作参照）。"""
    return DetectionResult(
        boxes=np.array(boxes, dtype=np.float64),
        scores=np.array(scores, dtype=np.float64),
        class_ids=np.array(class_ids, dtype=np.int32),
        class_names=MERGED_CLASSES,
        face_roi=FACE_ROI,
    )


def _make_pipeline(monkeypatch, detect_result):
    pipeline = DetectionPipeline(_load_config())

    def fake_detect(frame, run_model_b=True):
        return detect_result

    monkeypatch.setattr(pipeline.detector, "detect_frame", fake_detect)
    return pipeline


def _with_both_eyes_closed(boxes, scores, class_ids, eye_conf):
    """在结果中追加双眼 eye_closed 框（R1 双眼一致性要求）。

    FACE_ROI=(100,100,300,300) 中线 200：左眼中心 160、右眼中心 240。
    其余 boxes 原样保留。
    """
    return _result(
        boxes=list(boxes) + [(140, 150, 180, 180), (220, 150, 260, 180)],
        scores=list(scores) + [eye_conf, eye_conf],
        class_ids=list(class_ids) + [EYE_CLOSED, EYE_CLOSED],
    )


def _run_frames(pipeline, n=6):
    for _ in range(n):
        pipeline._process_frame(_clear_frame())


# ═══════════════════════════════════════════════════════════════
# 规则1：手机使用 → 闭眼阈值上调
# ═══════════════════════════════════════════════════════════════

class TestRule1EyeThreshold:
    """手机几何验证通过后，0.45 置信的闭眼不再触发（阈值 0.35+0.18=0.53）。"""

    def test_phone_verified_suppresses_eye_closed(self, monkeypatch):
        result = _result(
            boxes=[FACE_ROI, (120, 120, 220, 200), NEAR_FACE_BOX],
            scores=[0.9, 0.45, 0.75],
            class_ids=[FACE, EYE_CLOSED, PHONE],
        )
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=6)
        # 帧1-2 手机未验证（adjust 被联动清零）→ 闭眼计入；
        # 帧3 起几何验证通过（min_verified_frames=3）→ 阈值 0.53 → 不触发 → 计数清零
        assert pipeline.temporal._consecutive_closed == 0, \
            "手机验证通过后，闭眼敏感度应降低（0.45 < 0.53 不再判闭眼）"

    def test_no_phone_eye_closed_counts(self, monkeypatch):
        """对照组：无手机时同一闭眼置信度正常计入（R3 去抖：6 帧得 5 帧计数）。"""
        result = _with_both_eyes_closed(
            [FACE_ROI], [0.9], [FACE], eye_conf=0.45)
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=6)
        assert pipeline.temporal._consecutive_closed == 5


# ═══════════════════════════════════════════════════════════════
# 规则4：香烟+张嘴 → 张嘴阈值收紧
# ═══════════════════════════════════════════════════════════════

class TestRule4MouthThreshold:
    """香烟验证通过后，0.45 置信的张嘴不再计入（阈值 0.35/0.70≈0.50）。"""

    def test_cigarette_verified_tightens_mouth(self, monkeypatch):
        result = _result(
            boxes=[FACE_ROI, (150, 220, 250, 280), NEAR_FACE_BOX],
            scores=[0.9, 0.45, 0.60],
            class_ids=[FACE, MOUTH_OPEN, CIGARETTE],
        )
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=6)
        # 帧1-2 未验证 → 张嘴计入；帧3 起收紧 → 不计入
        assert sum(m for _, m in pipeline.temporal._mouth_open_history) == 2, \
            "香烟验证通过后，张嘴判定应收紧（0.45 < 0.50 不再判张嘴）"

    def test_no_cigarette_mouth_counts(self, monkeypatch):
        """对照组：无香烟时同一张嘴置信度正常计入。"""
        result = _result(
            boxes=[FACE_ROI, (150, 220, 250, 280)],
            scores=[0.9, 0.45],
            class_ids=[FACE, MOUTH_OPEN],
        )
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=6)
        assert sum(m for _, m in pipeline.temporal._mouth_open_history) == 6


# ═══════════════════════════════════════════════════════════════
# 规则5：人脸低置信 → 眼阈值整体上浮
# ═══════════════════════════════════════════════════════════════

class TestRule5OverallModifier:
    """人脸置信度 0.30（< face_quality_threshold 0.40）→ 阈值 ×1.10。"""

    def test_low_face_quality_blocks_eye_closed(self, monkeypatch):
        result = _result(
            boxes=[FACE_ROI, (120, 120, 220, 200)],
            scores=[0.30, 0.36],
            class_ids=[FACE, EYE_CLOSED],
        )
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=2)
        # 阈值 ≈ 0.35×1.10 = 0.385 > 0.36 → 不触发
        assert pipeline.temporal._consecutive_closed == 0, \
            "人脸低置信时应触发质量保护（0.36 < 0.385 不判闭眼）"

    def test_high_face_quality_allows_eye_closed(self, monkeypatch):
        """对照组：人脸清晰时同一闭眼置信度正常触发（0.36 > 0.35）。

        R3 去抖：喂 3 帧，第 2 帧起计数 → 2 帧。
        """
        result = _with_both_eyes_closed(
            [FACE_ROI], [0.95], [FACE], eye_conf=0.36)
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=3)
        assert pipeline.temporal._consecutive_closed == 2


# ═══════════════════════════════════════════════════════════════
# 规则2：闭眼持续 → 手机灵敏度反馈（批次二接线，2026-09-16）
# ═══════════════════════════════════════════════════════════════

class TestRule2PhoneSensitivity:
    """规则2 有效旋钮接线：boost 生效时判定比较阈值临时下调（有下限）。

    评审勘误2：抬 NMS IoU 阈值改不了 get_scores() 的同类 max，对
    is_phone 恒无影响；有效旋钮是 is_phone 的判定比较阈值
    （behavior_confidence_threshold，boost 时 0.35→0.30 有下限）。
    """

    def test_boost_lowers_phone_threshold(self, monkeypatch):
        """双眼高置信闭眼 2s 后 boost 生效：0.32 置信（0.30~0.35 之间）
        的手机检出计入 is_phone → 行为计时启动。"""
        result = _with_both_eyes_closed(
            [FACE_ROI, NEAR_FACE_BOX], [0.9, 0.32], [FACE, PHONE], eye_conf=0.8)
        pipeline = _make_pipeline(monkeypatch, result)
        # 60 帧（30fps 基准 2s）激活规则2，第 61 帧起 boost 生效
        _run_frames(pipeline, n=65)
        assert pipeline.temporal._phone_start is not None, (
            "boost 生效后判定阈值 0.35→0.30，0.32 置信手机应计入 is_phone"
        )

    def test_without_boost_phone_below_threshold_ignored(self, monkeypatch):
        """对照组：无闭眼（规则2 不触发，仅注意力矩阵的微小贡献）时
        0.32 置信手机不计入 is_phone。"""
        result = _result(
            boxes=[FACE_ROI, NEAR_FACE_BOX],
            scores=[0.9, 0.32],
            class_ids=[FACE, PHONE],
        )
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=65)
        assert pipeline.temporal._phone_start is None, (
            "无 boost 时阈值保持 0.35，0.32 置信不应计入 is_phone"
        )


# ═══════════════════════════════════════════════════════════════
# INNO-1 报警升级 2s 迟滞（P1-6 修复，2026-09-16）
# ═══════════════════════════════════════════════════════════════

class TestEscalationLinger:
    """规则3 的 +1 升级量带 2s 迟滞：升级条件消失后不逐帧回落（防抖动）。

    无迟滞时手机离开画面下一帧即回落 → on_state_change 逐帧触发、
    状态显示在两级间抖动（评审 P1-6）。
    """

    def test_escalation_lingers_then_decays(self, monkeypatch):
        from src.temporal_engine import DriverState

        # 阶段1：贴脸手机（0.75 > 0.60）+ 双眼闭（0.8 > 0.35）
        # → 几何验证 3 帧通过后规则3 升级 → WARNING（基础状态仍 NORMAL：
        # 闭眼段 6 帧 < perclos 最短闭合段 15 帧，PERCLOS=0）
        result = _with_both_eyes_closed(
            [FACE_ROI, NEAR_FACE_BOX], [0.9, 0.75], [FACE, PHONE], eye_conf=0.8)
        pipeline = _make_pipeline(monkeypatch, result)
        _run_frames(pipeline, n=6)
        assert pipeline.current_state == DriverState.WARNING, \
            "手机+闭眼验证通过后应经规则3 升级为 WARNING"

        # 阶段2：手机与闭眼同时消失——升级条件没了，但 2s 迟滞内保持
        result2 = _result(boxes=[FACE_ROI], scores=[0.9], class_ids=[FACE])
        monkeypatch.setattr(
            pipeline.detector, "detect_frame",
            lambda frame, run_model_b=True: result2)
        pipeline._process_frame(_clear_frame())
        assert pipeline.current_state == DriverState.WARNING, \
            "2s 迟滞内不应回落（旧实现下一帧即回落 → 状态抖动）"

        # 阶段3：迟滞到期（模拟时间流逝）→ 回落 NORMAL
        pipeline._esc_linger_until = 0.0
        pipeline._process_frame(_clear_frame())
        assert pipeline.current_state == DriverState.NORMAL, \
            "迟滞到期后应回落 NORMAL"
