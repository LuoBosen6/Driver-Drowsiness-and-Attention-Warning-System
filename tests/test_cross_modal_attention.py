"""
协同注意力模块单元测试 (INNO-1)。
适配新版本 src/cross_modal_attention.py 接口：
  CrossModalAttention(AttentionConfig).compute_adaptive_thresholds(...)
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cross_modal_attention import AttentionConfig, CrossModalAttention


@pytest.fixture
def attention_config():
    """默认启用的注意力配置。"""
    return AttentionConfig(
        enabled=True,
        phone_threshold=0.60,
        eye_threshold=0.70,
        cig_threshold=0.50,
        eye_closed_modifier=0.18,
        phone_roi_expand=0.20,
        iou_modifier=0.10,
        alarm_escalation_enabled=True,
        face_quality_threshold=0.40,
        attention_weights={
            "face": {"eye_closed": 0.15, "mouth_open": 0.10, "phone": 0.10, "cigarette": 0.05},
            "eye_closed": {"face": 0.20, "mouth_open": 0.25, "phone": 0.15, "cigarette": 0.10},
            "mouth_open": {"face": 0.10, "eye_closed": 0.20, "phone": 0.05, "cigarette": 0.20},
            "phone": {"face": 0.05, "eye_closed": 0.15, "mouth_open": 0.05, "cigarette": 0.05},
            "cigarette": {"face": 0.05, "eye_closed": 0.05, "mouth_open": 0.10, "phone": 0.05},
        },
    )


class TestDisabled:
    """协同注意力关闭时返回默认参数。"""

    def test_disabled_returns_default_params(self):
        config = AttentionConfig(enabled=False)
        engine = CrossModalAttention(config)
        result = engine.compute_adaptive_thresholds(0.8, 0.4, 0.3, 0.8, 0.6)
        assert result["alarm_escalation"] == 0
        assert result["eye_closed_threshold_adjust"] == 0.0
        assert result["phone_sensitivity_boost"] == 0.0
        assert result["mouth_open_frame_modifier"] == 1.0
        assert result["overall_modifier"] == 1.0


class TestRule1PhoneEye:
    """规则1：phone_conf 高 → 降低闭眼敏感度。"""

    def test_phone_high_increases_eye_threshold(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # 手机置信度 > phone_threshold(0.60) → eye_closed_threshold_adjust > 0
        result = engine.compute_adaptive_thresholds(0.8, 0.3, 0.1, 0.75, 0.1)
        assert result["eye_closed_threshold_adjust"] >= 0.18, \
            f"Expected >= 0.18, got {result['eye_closed_threshold_adjust']}"

    def test_phone_low_no_adjust(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # 手机置信度低 → 不调整
        result = engine.compute_adaptive_thresholds(0.8, 0.3, 0.1, 0.30, 0.1)
        # 注意：注意力矩阵可能有轻微影响
        assert result["eye_closed_threshold_adjust"] < 0.18, \
            f"低手机置信度不应触发大量阈值提升, got {result['eye_closed_threshold_adjust']}"


class TestRule3AlarmEscalation:
    """规则3：手机 + 闭眼同时出现 → 报警升级。"""

    def test_phone_and_eye_closed_escalation(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # phone > 0.60 且 eye_closed > 0.35
        result = engine.compute_adaptive_thresholds(0.8, 0.40, 0.1, 0.75, 0.1)
        assert result["alarm_escalation"] == 1, \
            f"Expected escalation=1, got {result['alarm_escalation']}"

    def test_phone_only_no_escalation(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # phone 高但 eye_closed 低 → 不升级
        result = engine.compute_adaptive_thresholds(0.8, 0.10, 0.1, 0.75, 0.1)
        assert result["alarm_escalation"] == 0

    def test_escalation_disabled(self, attention_config):
        attention_config.alarm_escalation_enabled = False
        engine = CrossModalAttention(attention_config)
        result = engine.compute_adaptive_thresholds(0.8, 0.40, 0.1, 0.75, 0.1)
        assert result["alarm_escalation"] == 0


class TestRule5FaceQuality:
    """规则5：人脸置信度低 → 整体阈值提升。"""

    def test_low_face_quality_boosts_overall(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # face_conf < face_quality_threshold(0.40)
        result = engine.compute_adaptive_thresholds(0.30, 0.2, 0.1, 0.1, 0.1)
        assert result["overall_modifier"] > 1.0, \
            f"Expected > 1.0, got {result['overall_modifier']}"

    def test_high_face_quality_no_boost(self, attention_config):
        engine = CrossModalAttention(attention_config)
        result = engine.compute_adaptive_thresholds(0.80, 0.2, 0.1, 0.1, 0.1)
        assert result["overall_modifier"] == 1.0


class TestRule4CigMouth:
    """规则4：香烟 + 张嘴 → 减少张嘴判定帧数。"""

    def test_cig_and_mouth_open_reduces_frame_modifier(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # cig > 0.50 且 mouth_open > 0.35 → 规则4设置 0.70，注意力矩阵再乘 (1 - attn*0.15) ≈ 0.6948
        result = engine.compute_adaptive_thresholds(0.8, 0.2, 0.40, 0.1, 0.60)
        assert result["mouth_open_frame_modifier"] == pytest.approx(0.6948, abs=0.01), \
            f"Expected ~0.69, got {result['mouth_open_frame_modifier']}"


class TestAttentionActive:
    """attention_active 属性。"""

    def test_inactive_by_default(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # attention_active 反映上一帧的反馈状态；构造后首次调用前应为 False
        assert engine.attention_active is False

    def test_active_when_rules_trigger(self, attention_config):
        engine = CrossModalAttention(attention_config)
        # 触发规则3：手机 + 闭眼
        result = engine.compute_adaptive_thresholds(0.8, 0.40, 0.1, 0.75, 0.1)
        assert engine.attention_active is True
